#!/usr/bin/env python3
"""
TempestSDR Auto Scanner для PlutoSDR (ADALM-PLUTO)
Использует математический подход: ищет частоты кратные refresh_rate × total_lines.

Зависимости:
    pip install numpy scipy adi pyadi-iio
    (PlutoSDR должен быть подключён по USB или сети)

Использование:
    python3 tempest_scan_pluto.py
    python3 tempest_scan_pluto.py --ip 192.168.2.1
    python3 tempest_scan_pluto.py --min-freq 50 --max-freq 1000 --demo
"""

import argparse
import sys
import time
import numpy as np
from scipy.signal import find_peaks, welch
from scipy.ndimage import uniform_filter1d

try:
    import adi
    HAS_ADI = True
except ImportError:
    HAS_ADI = False

# ─── Стандартные режимы мониторов ───────────────────────────────────────────
# (refresh_hz, total_lines, label)
# total_lines = active_lines + blanking (стандартные значения CVT/GTF/DMT)
MONITOR_MODES = [
    # 480p/VGA
    (60,  525,  "480p/VGA@60Hz"),
    (75,  600,  "480p/VGA@75Hz"),
    (85,  631,  "480p/VGA@85Hz"),
    # 720p
    (60,  750,  "720p@60Hz"),
    (75,  800,  "720p@75Hz"),
    (120, 750,  "720p@120Hz"),
    # 1080p — самый частый
    (50,  1125, "1080p@50Hz"),
    (60,  1125, "1080p@60Hz"),
    (75,  1125, "1080p@75Hz"),
    (100, 1125, "1080p@100Hz"),
    (120, 1125, "1080p@120Hz"),
    (144, 1125, "1080p@144Hz"),
    (165, 1125, "1080p@165Hz"),
    (240, 1125, "1080p@240Hz"),
    # 1440p / 2K
    (60,  1481, "1440p@60Hz"),
    (75,  1481, "1440p@75Hz"),
    (144, 1481, "1440p@144Hz"),
    (165, 1481, "1440p@165Hz"),
    # 4K
    (30,  2250, "4K@30Hz"),
    (60,  2250, "4K@60Hz"),
    (120, 2250, "4K@120Hz"),
    # HDMI cable harmonics (пиксельные частоты)
    # добавляем нестандартные часто встречающиеся pixel clocks в МГц
]

MAX_HARMONIC    = 30    # проверяем до 30-й гармоники
TOLERANCE_PPM   = 200   # допуск в PPM (±200 ppm ≈ ±0.02%)
CHUNK_BW_MHZ    = 20    # полоса одного измерения PlutoSDR, МГц
SAMPLE_RATE     = 20e6  # 20 MSPS
FFT_SIZE        = 1 << 16  # 65536 точек — хорошее разрешение
CAPTURES        = 8     # усреднение по 8 захватам на частоту
PLUTO_MIN_MHZ   = 70    # мин частота PlutoSDR
PLUTO_MAX_MHZ   = 6000  # макс частота PlutoSDR


# ─── Математика гармоник ─────────────────────────────────────────────────────

def get_all_harmonics(min_mhz, max_mhz):
    """
    Строим словарь: freq_hz -> список (режим, номер_гармоники)
    Это позволяет быстро сопоставить любой найденный пик.
    """
    harmonic_map = {}  # ключ: частота в Гц (округлённая), значение: список совпадений

    for refresh, lines, label in MONITOR_MODES:
        base_hz = refresh * lines  # пиксельная частота строчной развёртки
        for n in range(1, MAX_HARMONIC + 1):
            f_hz = base_hz * n
            f_mhz = f_hz / 1e6
            if f_mhz < min_mhz or f_mhz > max_mhz:
                continue
            # округляем до 1 кГц для группировки близких гармоник
            key = round(f_hz / 1000)
            if key not in harmonic_map:
                harmonic_map[key] = []
            harmonic_map[key].append({
                "mode": label,
                "harmonic": n,
                "freq_mhz": f_mhz,
                "refresh": refresh,
                "lines": lines,
                "base_khz": base_hz / 1000,
            })
    return harmonic_map


def find_matching_harmonics(freq_hz, harmonic_map, tolerance_ppm=TOLERANCE_PPM):
    """Ищет совпадения для данной частоты с учётом допуска."""
    key = round(freq_hz / 1000)
    matches = []
    # проверяем соседние ключи в радиусе tolerance
    radius = max(1, int(freq_hz * tolerance_ppm / 1e9))  # в кГц
    for dk in range(-radius, radius + 1):
        entries = harmonic_map.get(key + dk, [])
        for e in entries:
            delta_ppm = abs(freq_hz - e["freq_mhz"] * 1e6) / (e["freq_mhz"] * 1e6) * 1e6
            if delta_ppm <= tolerance_ppm:
                matches.append({**e, "delta_ppm": delta_ppm})
    return sorted(matches, key=lambda x: x["delta_ppm"])


# ─── PlutoSDR захват спектра ─────────────────────────────────────────────────

def pluto_capture_spectrum(sdr, center_hz, n_captures=CAPTURES):
    """
    Захватывает IQ, считает усреднённый PSD.
    Возвращает (freqs_hz, power_db).
    """
    sdr.rx_lo          = int(center_hz)
    sdr.rx_hardwaregain_chan0 = 60  # максимальное усиление для слабых сигналов

    # прогрев — пропускаем первые буферы
    for _ in range(3):
        _ = sdr.rx()

    psd_acc = None
    for _ in range(n_captures):
        samples = sdr.rx()
        if isinstance(samples, list):
            samples = samples[0]
        samples = samples.astype(np.complex64)
        # убираем DC-spike
        samples -= samples.mean()
        # Welch PSD — усредняет внутри захвата
        f, pxx = welch(samples, fs=SAMPLE_RATE, nperseg=FFT_SIZE // 4,
                       noverlap=FFT_SIZE // 8, return_onesided=False)
        if psd_acc is None:
            psd_acc = pxx
        else:
            psd_acc += pxx

    psd_avg = psd_acc / n_captures
    psd_db  = 10 * np.log10(psd_avg + 1e-20)

    # переводим freq в абсолютные Hz
    freqs_hz = np.fft.fftshift(f) + center_hz
    psd_db   = np.fft.fftshift(psd_db)

    return freqs_hz, psd_db


def connect_pluto(uri):
    if not HAS_ADI:
        print("[!] pyadi-iio не установлен: pip install pyadi-iio")
        sys.exit(1)
    print(f"[*] Подключаюсь к PlutoSDR: {uri}")
    try:
        sdr = adi.Pluto(uri=uri)
        sdr.sample_rate    = int(SAMPLE_RATE)
        sdr.rx_rf_bandwidth = int(SAMPLE_RATE * 0.9)
        sdr.rx_buffer_size = FFT_SIZE
        sdr.gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0   = 60
        print(f"[+] PlutoSDR подключён!")
        return sdr
    except Exception as e:
        print(f"[!] Не удалось подключиться: {e}")
        sys.exit(1)


# ─── Сканирование ────────────────────────────────────────────────────────────

def scan_range(sdr, min_mhz, max_mhz, overlap=0.1):
    """
    Сканирует диапазон кусками CHUNK_BW_MHZ с перекрытием overlap.
    Возвращает (freqs_hz[], power_db[]) — объединённый спектр.
    """
    step_mhz    = CHUNK_BW_MHZ * (1 - overlap)
    centers     = np.arange(
        min_mhz + CHUNK_BW_MHZ / 2,
        max_mhz - CHUNK_BW_MHZ / 2 + step_mhz,
        step_mhz
    )
    # ограничиваем возможностями PlutoSDR
    centers = centers[(centers >= PLUTO_MIN_MHZ + CHUNK_BW_MHZ / 2) &
                      (centers <= PLUTO_MAX_MHZ - CHUNK_BW_MHZ / 2)]

    all_freqs  = []
    all_powers = []

    total = len(centers)
    for i, center_mhz in enumerate(centers):
        pct = (i + 1) / total * 100
        print(f"\r  [{pct:5.1f}%] Сканирую {center_mhz:.1f} MHz ({i+1}/{total})...", end="", flush=True)

        try:
            freqs, pows = pluto_capture_spectrum(sdr, center_mhz * 1e6)
            # берём только центральные 80% чтобы избежать краевых эффектов
            margin = int(len(freqs) * 0.10)
            all_freqs.append(freqs[margin:-margin])
            all_powers.append(pows[margin:-margin])
        except Exception as e:
            print(f"\n[!] Ошибка на {center_mhz} MHz: {e}")

    print()  # новая строка

    if not all_freqs:
        return np.array([]), np.array([])

    freqs  = np.concatenate(all_freqs)
    powers = np.concatenate(all_powers)

    # сортируем и усредняем дубликаты
    sort_idx = np.argsort(freqs)
    freqs    = freqs[sort_idx]
    powers   = powers[sort_idx]

    return freqs, powers


# ─── Поиск пиков и сопоставление ─────────────────────────────────────────────

def extract_peaks(freqs, powers, noise_floor_percentile=75, min_distance_hz=200e3):
    """Находит пики выше шума."""
    if len(powers) == 0:
        return []

    # сглаживаем для устойчивого поиска
    smooth = uniform_filter1d(powers, size=5)
    noise  = np.percentile(smooth, noise_floor_percentile)
    thresh = noise + 3  # +3 dB над шумом

    freq_step = np.median(np.diff(freqs)) if len(freqs) > 1 else 1e3
    min_dist  = max(1, int(min_distance_hz / freq_step))

    peaks, props = find_peaks(smooth, height=thresh, distance=min_dist, prominence=2)

    result = [(freqs[p], powers[p], props["peak_heights"][i])
              for i, p in enumerate(peaks)]
    return sorted(result, key=lambda x: -x[1])  # по убыванию мощности


def analyze(freqs, powers, min_mhz, max_mhz):
    """Полный анализ: пики → гармоники → ранжирование."""
    print("[*] Строю карту гармоник...")
    harmonic_map = get_all_harmonics(min_mhz, max_mhz)
    print(f"    Режимов: {len(MONITOR_MODES)}, гармоник в диапазоне: {len(harmonic_map)}")

    print("[*] Ищу пики в спектре...")
    peaks = extract_peaks(freqs, powers)
    print(f"    Найдено пиков: {len(peaks)}")

    results = []
    for freq_hz, power_db, height in peaks:
        matches = find_matching_harmonics(freq_hz, harmonic_map)
        results.append({
            "freq_hz":  freq_hz,
            "freq_mhz": freq_hz / 1e6,
            "power_db": power_db,
            "matches":  matches,
        })

    # Считаем "счёт" для каждого режима монитора —
    # если несколько гармоник одного режима нашлись → это очень вероятный кандидат
    mode_score = {}
    for r in results:
        for m in r["matches"]:
            key = m["mode"]
            if key not in mode_score:
                mode_score[key] = {"count": 0, "freqs": [], "info": m}
            mode_score[key]["count"] += 1
            mode_score[key]["freqs"].append(r["freq_mhz"])

    return results, mode_score


# ─── Вывод результатов ───────────────────────────────────────────────────────

def print_results(results, mode_score, top_peaks=20):
    W = 68
    print("\n" + "=" * W)
    print("  АНАЛИЗ РЕЖИМОВ МОНИТОРА (по числу найденных гармоник)")
    print("=" * W)

    scored = sorted(mode_score.items(), key=lambda x: -x[1]["count"])
    if scored:
        print()
        for mode_name, data in scored[:10]:
            bar = "█" * min(data["count"], 20)
            freqs_str = ", ".join(f"{f:.1f}" for f in sorted(data["freqs"])[:5])
            info = data["info"]
            print(f"  {mode_name:20s}  [{bar:<20s}] {data['count']} гармоник")
            print(f"    Найдено на: {freqs_str} МГц")
            print(f"    → TempestSDR: fps={info['refresh']}, lines={info['lines']}")
            print()

    print("=" * W)
    print(f"  ТОП-{top_peaks} ПИКОВ МОЩНОСТИ")
    print("=" * W + "\n")

    matched   = [r for r in results if r["matches"]][:top_peaks]
    unmatched = [r for r in results if not r["matches"]][:10]

    if matched:
        print("  🎯 Пики совпадающие с гармониками мониторов:\n")
        for r in matched:
            m = r["matches"][0]  # лучшее совпадение
            print(f"  📡 {r['freq_mhz']:8.3f} MHz  |  {r['power_db']:+6.1f} dBFS")
            print(f"      Режим: {m['mode']}, гармоника #{m['harmonic']} "
                  f"(δ={m['delta_ppm']:.0f} ppm)")
            print(f"      → TempestSDR: freq={r['freq_mhz']:.3f}MHz  "
                  f"fps={m['refresh']}  lines={m['lines']}")
            if len(r["matches"]) > 1:
                others = ", ".join(x["mode"] for x in r["matches"][1:3])
                print(f"      (также: {others})")
            print()

    if unmatched:
        print("  📶 Сильные сигналы без совпадений (нестандартные режимы?):\n")
        for r in unmatched:
            print(f"    {r['freq_mhz']:8.3f} MHz  |  {r['power_db']:+6.1f} dBFS")
        print()

    print("=" * W)
    print("  Рекомендация: начни с режима у которого больше всего гармоник")
    print("=" * W + "\n")


# ─── Демо без железа ─────────────────────────────────────────────────────────

def demo(min_mhz, max_mhz):
    print(f"\n[DEMO] Гармоники стандартных режимов в диапазоне {min_mhz}–{max_mhz} МГц:\n")
    for refresh, lines, label in MONITOR_MODES:
        harmonics = []
        for n in range(1, MAX_HARMONIC + 1):
            f = refresh * lines * n / 1e6
            if min_mhz <= f <= max_mhz:
                harmonics.append(f"{f:.1f}")
        if harmonics:
            h_str = ", ".join(harmonics[:8])
            if len(harmonics) > 8:
                h_str += f"... (+{len(harmonics)-8})"
            print(f"  {label:22s}: {h_str} МГц")
    print()


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TempestSDR Auto Scanner для PlutoSDR")
    parser.add_argument("--ip",       default="ip:192.168.2.1",
                        help="URI PlutoSDR (default: ip:192.168.2.1, usb: usb:1.x.5)")
    parser.add_argument("--min-freq", type=float, default=50,   help="Мин МГц (default: 50)")
    parser.add_argument("--max-freq", type=float, default=800,  help="Макс МГц (default: 800)")
    parser.add_argument("--captures", type=int,   default=8,    help="Усредн. захватов на точку (default: 8)")
    parser.add_argument("--gain",     type=int,   default=60,   help="RX gain dB (default: 60)")
    parser.add_argument("--demo",     action="store_true",      help="Демо без SDR")
    parser.add_argument("--tolerance",type=float, default=200,  help="Допуск ppm (default: 200)")
    args = parser.parse_args()

    print(f"\n🔍 TempestSDR Auto Scanner [PlutoSDR Edition]")
    print(f"   Диапазон : {args.min_freq}–{args.max_freq} MHz")
    print(f"   Полоса   : {CHUNK_BW_MHZ} MHz / окно")
    print(f"   Захватов : {args.captures} на точку\n")

    if args.demo:
        demo(args.min_freq, args.max_freq)
        return

    sdr = connect_pluto(args.ip)
    CAPTURES_GLOBAL = args.captures

    n_chunks = int((args.max_freq - args.min_freq) / (CHUNK_BW_MHZ * 0.9)) + 1
    eta_sec  = n_chunks * args.captures * 0.3
    print(f"[*] Примерное время сканирования: {eta_sec:.0f} сек ({eta_sec/60:.1f} мин)\n")

    freqs, powers = scan_range(sdr, args.min_freq, args.max_freq)

    if len(freqs) == 0:
        print("[!] Нет данных после сканирования")
        sys.exit(1)

    print(f"[+] Получено {len(freqs):,} точек спектра\n")

    results, mode_score = analyze(freqs, powers, args.min_freq, args.max_freq)
    print_results(results, mode_score)


if __name__ == "__main__":
    main()
