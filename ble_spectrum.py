#!/usr/bin/env python3
"""
BLE спектр на PlutoSDR.

Смотрим рекламные каналы BLE (37/38/39) в реальном времени.
Видны GFSK пачки от всех окружающих BLE устройств.

Запуск:
  python3 ble_spectrum.py
  python3 ble_spectrum.py --channel 38   # только один канал
  python3 ble_spectrum.py --device ip:192.168.1.10
"""

import argparse
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import SoapySDR
from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32

BLE_CH = {37: 2402e6, 38: 2426e6, 39: 2480e6}
SAMPLE_RATE = 4e6    # 4 МГц — видим весь канал с запасом
FFT_SIZE    = 2048
HISTORY     = 300    # строк waterfall

spectrum  = np.full(FFT_SIZE, -100.0)
waterfall = np.full((HISTORY, FFT_SIZE), -100.0)
lock      = threading.Lock()
running   = True
cur_freq  = [2426e6]


def find_device(hint=None):
    candidates = []
    if hint:
        candidates.append(hint)
    candidates += ["usb:", "ip:192.168.2.1", "ip:pluto.local",
                   "ip:192.168.1.10", "ip:ant.local"]
    for uri in candidates:
        try:
            dev = SoapySDR.Device({'driver': 'plutosdr', 'uri': uri})
            print(f"  RX: {uri}  ({dev.getHardwareKey()})")
            return dev
        except Exception:
            continue
    devs = SoapySDR.Device.enumerate()
    if devs:
        dev = SoapySDR.Device(dict(devs[0]))
        return dev
    raise RuntimeError("SDR не найден")


def rx_thread(dev, channel_freq, multi):
    global running, spectrum, waterfall, cur_freq

    dev.setSampleRate(SOAPY_SDR_RX, 0, SAMPLE_RATE)
    dev.setGain(SOAPY_SDR_RX, 0, 50)

    stream = dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
    dev.activateStream(stream)

    buf = np.zeros(FFT_SIZE, dtype=np.complex64)
    win = np.hanning(FFT_SIZE).astype(np.float32)

    channels = list(BLE_CH.values()) if multi else [channel_freq]
    ch_idx = 0

    try:
        while running:
            freq = channels[ch_idx % len(channels)]
            dev.setFrequency(SOAPY_SDR_RX, 0, freq)
            cur_freq[0] = freq
            time.sleep(0.05)   # 50 мс на канал

            pos = 0
            while pos < FFT_SIZE and running:
                sr = dev.readStream(stream, [buf[pos:]], FFT_SIZE - pos,
                                    timeoutUs=1_000_000)
                if sr.ret > 0:
                    pos += sr.ret
                elif sr.ret < 0:
                    break

            if pos < FFT_SIZE:
                continue

            sig = buf - buf.mean()
            s = np.abs(np.fft.fftshift(np.fft.fft(sig * win)))
            s_db = 20 * np.log10(s / FFT_SIZE + 1e-9)

            with lock:
                spectrum[:] = s_db
                waterfall = np.roll(waterfall, 1, axis=0)
                waterfall[0] = s_db

            if multi:
                ch_idx += 1
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)


def main():
    global running

    parser = argparse.ArgumentParser(description='BLE спектр на PlutoSDR')
    parser.add_argument('--channel', type=int, choices=[37, 38, 39], default=None,
                        help='Канал (по умолч. ротация 37/38/39)')
    parser.add_argument('--device', default=None, help='URI устройства')
    args = parser.parse_args()

    multi = args.channel is None
    freq  = BLE_CH.get(args.channel, 2426e6)

    dev = find_device(args.device)

    t = threading.Thread(target=rx_thread, args=(dev, freq, multi), daemon=True)
    t.start()
    time.sleep(0.3)

    freq_axis = np.fft.fftshift(np.fft.fftfreq(FFT_SIZE, 1 / SAMPLE_RATE)) / 1e6

    fig, (ax_s, ax_w) = plt.subplots(2, 1, figsize=(12, 7),
                                      gridspec_kw={'height_ratios': [1, 2.5]})
    fig.patch.set_facecolor('#080808')
    for ax in (ax_s, ax_w):
        ax.set_facecolor('#080808')
        ax.tick_params(colors='#777')
        for sp in ax.spines.values():
            sp.set_color('#222')

    title = fig.suptitle('', color='#00ff88', fontsize=11)

    with lock:
        sp0 = spectrum.copy()
        wf0 = waterfall.copy()

    line, = ax_s.plot(freq_axis, sp0, color='#00ff88', lw=0.8)
    ax_s.set_xlim(freq_axis[0], freq_axis[-1])
    ax_s.set_ylim(-100, 0)
    ax_s.set_xlabel('Смещение от центра (МГц)', color='#777')
    ax_s.set_ylabel('дБ', color='#777')
    ax_s.grid(True, color='#151515', lw=0.5)

    # Метки GFSK полосы (±0.5 МГц — BLE 1 Мбит/с)
    for x in (-0.5, 0.5):
        ax_s.axvline(x, color='#ff6600', lw=0.7, ls='--', alpha=0.6)
    ax_s.axvline(0, color='#333', lw=0.8)

    img = ax_w.imshow(wf0, aspect='auto', origin='upper', cmap='inferno',
                      extent=[freq_axis[0], freq_axis[-1], 0, HISTORY],
                      vmin=-90, vmax=-20)
    ax_w.set_xlabel('Смещение (МГц)', color='#777')
    ax_w.set_ylabel('Время ↓', color='#777')
    plt.colorbar(img, ax=ax_w, label='дБ').ax.yaxis.label.set_color('#777')

    def update(_):
        with lock:
            sp = spectrum.copy()
            wf = waterfall.copy()
        f = cur_freq[0]
        ch_name = {v: k for k, v in BLE_CH.items()}.get(f, '?')
        title.set_text(
            f"BLE канал {ch_name} | {f/1e6:.0f} МГц  "
            f"{'(ротация 37→38→39)' if multi else ''}"
        )
        line.set_ydata(sp)
        p5, p95 = np.percentile(sp, 5), np.percentile(sp, 95)
        ax_s.set_ylim(p5 - 5, p95 + 15)
        img.set_data(wf)
        img.set_clim(p5, p95 + 20)
        return line, img, title

    def on_close(_):
        global running
        running = False

    fig.canvas.mpl_connect('close_event', on_close)
    ani = animation.FuncAnimation(fig, update, interval=80, blit=False)
    plt.tight_layout()
    plt.show()

    running = False
    t.join(timeout=2)
    print("Стоп.")


if __name__ == '__main__':
    main()
