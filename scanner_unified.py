#!/usr/bin/env python3
"""
scanner_unified.py — единый спектр-сканер для ANTSDR E200 / PlutoSDR (pyadi).

Заменяет зоопарк pluto_scanner_v*/scanner/scan*/ant_scan и т.п.
Фиксы относительно старых версий:
  • Коннект по URI к сетевому E200 (192.168.1.10), не дефолтный USB 192.168.2.1.
  • Реальный свип по span: rx_lo степпится по диапазону, спектр склеивается.
  • Детект по SNR над шумовым полом (median), а НЕ относительно пика кадра.
  • AGC slow_attack по умолчанию (без ручного клиппинга; см. gain-pitfall).
  • Нет бесконечных циклов, корректная очистка.

Примеры:
  PLUTO_URI=ip:192.168.1.10 ./scanner_unified.py --range 100 2
  ./scanner_unified.py --uri ip:192.168.1.10 --range 433.9 4 --range 868 8 --snr 12 --graph
  ./scanner_unified.py --range 144 6 --out found.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

try:
    import adi
except ImportError:
    sys.exit("[!] нет pyadi-iio: pip install pyadi-iio")

DEFAULT_URI = os.environ.get("PLUTO_URI", "ip:192.168.1.10")
FS_REF = 2 ** 11          # ~full-scale 12-бит AD9364 (для стабильного dBFS)
SEG_OVERLAP = 0.80        # берём центральные 80% каждого сегмента (края FFT — мусор)


# ─── SDR ────────────────────────────────────────────────────────────────────
def open_sdr(uri, sample_rate, buf, gain):
    sdr = adi.Pluto(uri=uri)
    sdr.sample_rate = int(sample_rate)
    sdr.rx_rf_bandwidth = int(sample_rate * 0.9)
    sdr.rx_buffer_size = int(buf)
    if gain is None:
        sdr.gain_control_mode_chan0 = "slow_attack"   # AGC — без клиппинга
    else:
        sdr.gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0 = float(min(gain, 71))  # 71 — потолок без клипа
    sdr.rx()  # прогрев/сброс первого (часто битого) буфера
    return sdr


def seg_psd(sdr, lo_hz, avg=2):
    """PSD одного сегмента на rx_lo=lo_hz. Возвращает (freqs_hz, power_dBFS)."""
    sdr.rx_lo = int(lo_hz)
    acc = None
    for _ in range(avg):
        x = sdr.rx()
        X = np.fft.fftshift(np.abs(np.fft.fft(x)) ** 2)
        acc = X if acc is None else acc + X
    psd = acc / avg
    power = 10 * np.log10(psd / (len(x) * FS_REF ** 2) + 1e-12)
    freqs = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / sdr.sample_rate)) + lo_hz
    return freqs, power


def sweep(sdr, center_mhz, span_mhz, avg=2):
    """Свип по center±span/2 со склейкой сегментов. Возвращает (freqs_mhz, power)."""
    sr = sdr.sample_rate
    span_hz = span_mhz * 1e6
    c_hz = center_mhz * 1e6
    if span_hz <= sr:
        f, p = seg_psd(sdr, c_hz, avg)
        return f / 1e6, p
    step = sr * SEG_OVERLAP
    los = np.arange(c_hz - span_hz / 2 + sr / 2, c_hz + span_hz / 2 - sr / 2 + step, step)
    fs_all, ps_all = [], []
    keep = SEG_OVERLAP  # доля центральной части сегмента
    for lo in los:
        f, p = seg_psd(sdr, lo, avg)
        n = len(f)
        a, b = int(n * (1 - keep) / 2), int(n * (1 + keep) / 2)
        fs_all.append(f[a:b]); ps_all.append(p[a:b])
    f = np.concatenate(fs_all); p = np.concatenate(ps_all)
    order = np.argsort(f)
    return f[order] / 1e6, p[order]


# ─── Анализ ───────────────────────────────────────────────────────────────────
def classify(freqs_mhz, power, idx):
    """Классификация по ширине полосы вокруг пика (−3 дБ)."""
    pk = power[idx]
    thr = pk - 3
    l = r = idx
    while l > 0 and power[l] > thr:
        l -= 1
    while r < len(power) - 1 and power[r] > thr:
        r += 1
    bw_khz = (freqs_mhz[r] - freqs_mhz[l]) * 1000
    region = power[max(0, l):r + 1]
    wiggle = int(np.sum(np.diff(np.sign(np.diff(region))) != 0)) if len(region) > 2 else 0
    if bw_khz < 25:
        t = "NBFM/CW"
    elif bw_khz < 200:
        t = "NarrowBand"
    elif bw_khz < 300:
        t = "WFM"
    elif bw_khz < 2000:
        t = "OFDM" if wiggle > 5 else "Digital"
    else:
        t = "Wideband"
    return {"type": t, "bw_khz": round(bw_khz, 1)}


def find_peaks(freqs_mhz, power, min_snr, min_sep_bins=10, top=30):
    """Пики по порогу = шумовой_пол + min_snr (абсолютно, не от пика кадра)."""
    noise = float(np.median(power))
    thr = noise + min_snr
    above = np.where(power > thr)[0]
    peaks = []
    if len(above) == 0:
        return peaks, noise
    group = [above[0]]
    for i in range(1, len(above)):
        if above[i] - above[i - 1] <= min_sep_bins:
            group.append(above[i])
        else:
            peaks.append(_mkpeak(freqs_mhz, power, group, noise))
            group = [above[i]]
    peaks.append(_mkpeak(freqs_mhz, power, group, noise))
    peaks.sort(key=lambda x: x["snr"], reverse=True)
    return peaks[:top], noise


def _mkpeak(freqs_mhz, power, group, noise):
    idx = group[int(np.argmax(power[group]))]
    return {
        "freq_mhz": round(float(freqs_mhz[idx]), 4),
        "power_dbfs": round(float(power[idx]), 1),
        "snr": round(float(power[idx] - noise), 1),
        **classify(freqs_mhz, power, idx),
    }


def ascii_spectrum(freqs_mhz, power, width=100, height=12):
    if len(freqs_mhz) < 2:
        return
    step = max(1, len(freqs_mhz) // width)
    p = power[::step]
    pn = p - p.min()
    if pn.max() > 0:
        pn = pn / pn.max() * height
    print("╔" + "═" * len(pn) + "╗")
    for row in range(height, 0, -1):
        print("║" + "".join("█" if v >= row else "▓" if v >= row - .4 else "▒" if v >= row - .7 else " " for v in pn) + "║")
    print("╚" + "═" * len(pn) + "╝")
    print(f" {freqs_mhz[0]:.2f} МГц{'':>{max(0, len(pn)-18)}}{freqs_mhz[-1]:.2f} МГц\n")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Единый спектр-сканер E200/Pluto")
    ap.add_argument("--uri", default=DEFAULT_URI, help=f"URI SDR (default {DEFAULT_URI})")
    ap.add_argument("--range", nargs=2, type=float, action="append", metavar=("CENTER", "SPAN"),
                    help="центр и ширина в МГц (можно несколько раз). default: 100 2")
    ap.add_argument("--rate", type=float, default=2.0, help="sample rate, Msps (default 2)")
    ap.add_argument("--snr", type=float, default=10.0, help="порог детекта над шумом, дБ (default 10)")
    ap.add_argument("--gain", type=float, default=None, help="ручной gain дБ (по умолч. AGC)")
    ap.add_argument("--avg", type=int, default=2, help="усреднений на сегмент (default 2)")
    ap.add_argument("--cycles", type=int, default=1, help="число проходов (стабильность)")
    ap.add_argument("--dwell", type=float, default=1.0, help="пауза между проходами, сек")
    ap.add_argument("--graph", action="store_true", help="ASCII-спектр")
    ap.add_argument("--out", default=None, help="сохранить найденное в JSON")
    args = ap.parse_args()

    ranges = args.range or [[100.0, 2.0]]
    sr = args.rate * 1e6

    print(f"[*] подключаюсь: {args.uri}")
    try:
        sdr = open_sdr(args.uri, sr, 2 ** 14, args.gain)
    except Exception as e:
        sys.exit(f"[!] SDR не открылся ({args.uri}): {e}\n    проверь питание/гигабит-линк и URI.")
    print(f"[*] sample_rate={sr/1e6:.1f} Msps, gain={'AGC' if args.gain is None else args.gain}")

    seen = {}        # freq_key -> peak
    stab = {}        # freq_key -> [hits, total]
    try:
        for cyc in range(args.cycles):
            if args.cycles > 1:
                print(f"\n── проход {cyc+1}/{args.cycles} ──")
            for center, span in ranges:
                print(f"\n📡 {center:.3f} ± {span/2:.2f} МГц")
                freqs, power = sweep(sdr, center, span, args.avg)
                peaks, noise = find_peaks(freqs, power, args.snr)
                if args.graph:
                    ascii_spectrum(freqs, power)
                print(f"   шумовой пол ~{noise:.1f} dBFS, пиков: {len(peaks)}")
                for pk in peaks:
                    k = f"{pk['freq_mhz']:.3f}"
                    stab.setdefault(k, [0, 0])
                    stab[k][1] += 1
                    stab[k][0] += 1
                    seen[k] = pk
                    print(f"   {pk['freq_mhz']:>10.3f} МГц | SNR {pk['snr']:>5.1f} dB "
                          f"| {pk['type']:<10} | BW {pk['bw_khz']} kHz")
            if cyc < args.cycles - 1:
                time.sleep(args.dwell)
    finally:
        try:
            del sdr
        except Exception:
            pass

    if seen:
        print(f"\n✓ итого уникальных: {len(seen)}")
        if args.out:
            rows = []
            for k, pk in sorted(seen.items(), key=lambda x: -x[1]["snr"]):
                hits, total = stab[k]
                rows.append({**pk, "stability_pct": round(hits / total * 100), "ts": datetime.now().isoformat()})
            with open(args.out, "w") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
            print(f"  сохранено → {args.out}")
    else:
        print("\n✗ ничего не найдено (подними --gain или опусти --snr)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋")
