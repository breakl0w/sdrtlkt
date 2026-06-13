#!/usr/bin/env python3
"""
TempestSDR Auto Frequency Scanner
Сканирует диапазон через rtl_power и находит кандидатов для TempestSDR.

Зависимости:
    pip install numpy scipy
    apt install rtl-sdr   # для rtl_power

Использование:
    python3 tempest_scan.py
    python3 tempest_scan.py --min-freq 50 --max-freq 500 --refresh 60 --lines 1125
"""

import subprocess
import tempfile
import argparse
import os
import sys
import numpy as np
from scipy.signal import find_peaks

# ─── Стандартные параметры мониторов ────────────────────────────────────────
COMMON_MODES = [
    # (refresh_rate, total_lines, label)
    (60,  1125, "1080p@60Hz"),
    (75,  1125, "1080p@75Hz"),
    (144, 1125, "1080p@144Hz"),
    (60,  806,  "720p@60Hz"),
    (75,  806,  "720p@75Hz"),
    (60,  1350, "2K@60Hz"),
    (60,  2250, "4K@60Hz"),
    (56,  628,  "VGA@56Hz"),
    (60,  628,  "VGA@60Hz"),
    (75,  667,  "VGA@75Hz"),
    (85,  667,  "VGA@85Hz"),
]

MAX_HARMONIC = 20  # сколько гармоник проверять


def generate_harmonics(refresh, lines, min_mhz, max_mhz):
    """Генерирует список гармоник для данного режима монитора."""
    base_hz = refresh * lines  # базовая частота в Гц
    harmonics = []
    for n in range(1, MAX_HARMONIC + 1):
        freq_mhz = (base_hz * n) / 1e6
        if min_mhz <= freq_mhz <= max_mhz:
            harmonics.append(freq_mhz)
    return harmonics


def run_rtl_power(min_mhz, max_mhz, step_khz=100, time_sec=10, gain=40):
    """Запускает rtl_power и возвращает путь к CSV-файлу."""
    outfile = tempfile.mktemp(suffix=".csv")
    cmd = [
        "rtl_power",
        "-f", f"{int(min_mhz*1e6)}:{int(max_mhz*1e6)}:{int(step_khz*1e3)}",
        "-g", str(gain),
        "-i", "1",       # интервал измерения
        "-e", f"{time_sec}s",
        outfile
    ]
    print(f"[*] Запускаю: {' '.join(cmd)}")
    print(f"[*] Сканирование {min_mhz}–{max_mhz} MHz, подожди {time_sec} сек...\n")
    try:
        subprocess.run(cmd, check=True, timeout=time_sec + 15)
    except FileNotFoundError:
        print("[!] rtl_power не найден! Установи: sudo apt install rtl-sdr")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"[!] rtl_power завершился с ошибкой: {e}")
        sys.exit(1)
    return outfile


def parse_rtl_power(csv_path):
    """Парсит CSV от rtl_power, возвращает (frequencies_mhz, power_db)."""
    freqs = []
    powers = []
    with open(csv_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            try:
                start_hz = float(parts[2])
                stop_hz  = float(parts[3])
                step_hz  = float(parts[4])
                vals = [float(x) for x in parts[6:] if x.strip()]
                if not vals:
                    continue
                for i, v in enumerate(vals):
                    f_hz = start_hz + step_hz * i
                    freqs.append(f_hz / 1e6)
                    powers.append(v)
            except (ValueError, IndexError):
                continue

    if not freqs:
        return np.array([]), np.array([])

    freqs  = np.array(freqs)
    powers = np.array(powers)

    # усреднение по одинаковым частотам
    unique_freqs = np.unique(freqs)
    avg_powers = np.array([powers[freqs == f].mean() for f in unique_freqs])
    return unique_freqs, avg_powers


def find_candidates(freqs, powers, min_mhz, max_mhz, top_n=50):
    """Находит пики мощности."""
    if len(powers) == 0:
        return []
    # нормализация
    threshold = np.percentile(powers, 80)
    peaks, props = find_peaks(powers, height=threshold, distance=5)
    candidates = sorted(
        [(freqs[p], powers[p]) for p in peaks],
        key=lambda x: -x[1]
    )
    return candidates[:top_n]


def match_to_modes(candidates, min_mhz, max_mhz, tolerance_mhz=0.5):
    """Сопоставляет найденные пики с гармониками стандартных режимов."""
    results = []

    for freq_mhz, power_db in candidates:
        matches = []
        for refresh, lines, label in COMMON_MODES:
            harmonics = generate_harmonics(refresh, lines, min_mhz, max_mhz)
            for n, h in enumerate(harmonics, 1):
                if abs(freq_mhz - h) <= tolerance_mhz:
                    matches.append({
                        "mode": label,
                        "harmonic": n,
                        "expected_mhz": h,
                        "refresh": refresh,
                        "lines": lines,
                    })
        results.append({
            "freq_mhz": freq_mhz,
            "power_db": power_db,
            "matches": matches,
        })

    return results


def print_results(results):
    """Красиво печатает результаты."""
    print("\n" + "="*65)
    print("  РЕЗУЛЬТАТЫ СКАНИРОВАНИЯ — кандидаты для TempestSDR")
    print("="*65)

    has_matches = [r for r in results if r["matches"]]
    no_matches  = [r for r in results if not r["matches"]]

    if has_matches:
        print("\n🎯 СОВПАДАЮТ С ГАРМОНИКАМИ МОНИТОРОВ (приоритет):\n")
        for r in has_matches:
            print(f"  📡 {r['freq_mhz']:.3f} MHz  |  {r['power_db']:.1f} dB")
            for m in r["matches"]:
                print(f"      └─ {m['mode']}, гармоника #{m['harmonic']} "
                      f"(ожид. {m['expected_mhz']:.3f} MHz)")
                print(f"         → TempestSDR: freq={r['freq_mhz']:.3f}MHz, "
                      f"fps={m['refresh']}, lines={m['lines']}")
            print()

    if no_matches:
        print("📶 ДРУГИЕ СИЛЬНЫЕ СИГНАЛЫ (могут быть нестандартные мониторы):\n")
        for r in no_matches[:10]:
            print(f"  {r['freq_mhz']:.3f} MHz  |  {r['power_db']:.1f} dB")

    print("\n" + "="*65)
    print("Подсказка: вводи freq в TempestSDR, подбирай fps и lines")
    print("="*65 + "\n")


def demo_mode(min_mhz, max_mhz):
    """Демо без реального SDR — просто показывает гармоники."""
    print("\n[DEMO] Генерирую гармоники для стандартных режимов:\n")
    for refresh, lines, label in COMMON_MODES:
        harmonics = generate_harmonics(refresh, lines, min_mhz, max_mhz)
        if harmonics:
            freqs_str = ", ".join(f"{h:.1f}" for h in harmonics[:6])
            if len(harmonics) > 6:
                freqs_str += f" ... (+{len(harmonics)-6})"
            print(f"  {label:15s}: {freqs_str} MHz")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Auto frequency scanner for TempestSDR"
    )
    parser.add_argument("--min-freq",  type=float, default=50,   help="Мин частота, МГц (default: 50)")
    parser.add_argument("--max-freq",  type=float, default=800,  help="Макс частота, МГц (default: 800)")
    parser.add_argument("--step",      type=float, default=100,  help="Шаг сканирования, кГц (default: 100)")
    parser.add_argument("--time",      type=int,   default=15,   help="Время сканирования, сек (default: 15)")
    parser.add_argument("--gain",      type=int,   default=40,   help="Усиление RTL-SDR (default: 40)")
    parser.add_argument("--tolerance", type=float, default=0.5,  help="Допуск совпадения, МГц (default: 0.5)")
    parser.add_argument("--demo",      action="store_true",       help="Демо режим без SDR")
    parser.add_argument("--csv",       type=str,   default=None, help="Использовать готовый CSV от rtl_power")
    args = parser.parse_args()

    print(f"\n🔍 TempestSDR Auto Scanner")
    print(f"   Диапазон: {args.min_freq}–{args.max_freq} MHz\n")

    if args.demo:
        demo_mode(args.min_freq, args.max_freq)
        return

    # получаем данные
    if args.csv:
        csv_path = args.csv
        print(f"[*] Читаю готовый CSV: {csv_path}")
    else:
        csv_path = run_rtl_power(
            args.min_freq, args.max_freq,
            step_khz=args.step,
            time_sec=args.time,
            gain=args.gain
        )

    freqs, powers = parse_rtl_power(csv_path)

    if len(freqs) == 0:
        print("[!] Не удалось распарсить данные из CSV")
        sys.exit(1)

    print(f"[*] Прочитано {len(freqs)} точек, ищу пики...")
    candidates = find_candidates(freqs, powers, args.min_freq, args.max_freq)
    print(f"[*] Найдено {len(candidates)} кандидатов, сопоставляю с режимами мониторов...")
    results = match_to_modes(candidates, args.min_freq, args.max_freq, args.tolerance)
    print_results(results)

    # чистим временный файл
    if not args.csv and os.path.exists(csv_path):
        os.unlink(csv_path)


if __name__ == "__main__":
    main()
