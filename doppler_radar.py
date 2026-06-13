#!/usr/bin/env python3
"""
CW Doppler радар — не требует синхронизации между TX и RX.

Принцип:
  TX (PlutoSDR Nano) → несущая f0 → летит в воздух
  RX (ANTSDR E200)   → ловит прямую волну + отражения от движущихся целей
  Прямая волна = наш референс (она же и "забивает" DC)
  После удаления DC → FFT → скорость целей в м/с

Видно: машины, самолёты, людей в движении
Не видно: расстояние до цели (нет чирпа)

Запуск:
  python3 doppler_radar.py
  python3 doppler_radar.py --freq 2.4e9   # несущая
  python3 doppler_radar.py --freq 433e6   # 433 MHz (антенны лучше работают)
"""

import argparse
import threading
import time
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import SoapySDR
from SoapySDR import SOAPY_SDR_TX, SOAPY_SDR_RX, SOAPY_SDR_CF32

# ── Параметры ─────────────────────────────────────────────────────────────────
CENTER_FREQ  = 2.4e9    # несущая Hz
SAMPLE_RATE  = 2e6      # Hz
TX_GAIN      = 0        # dB аттенюация (0 = макс мощность)
RX_GAIN      = 50       # dB
FFT_SIZE     = 4096     # точек FFT → разрешение по скорости
HISTORY_ROWS = 200      # строк истории (waterfall)

# Скорость света → Doppler → скорость цели
# f_doppler = 2 * v * f0 / c  →  v = f_doppler * c / (2 * f0)
SPEED_SCALE  = 3e8 / (2 * CENTER_FREQ)   # м/с на Гц Doppler
FREQ_RES     = SAMPLE_RATE / FFT_SIZE    # Гц на бин
SPEED_RES    = FREQ_RES * SPEED_SCALE    # м/с на бин

# ── Глобальные буферы ─────────────────────────────────────────────────────────
spectrum     = np.zeros(FFT_SIZE)
waterfall    = np.zeros((HISTORY_ROWS, FFT_SIZE))
data_lock    = threading.Lock()
running      = True

KNOWN_URIS = [
    ('usb:',            'rx'),
    ('ip:192.168.2.1',  'rx'),
    ('ip:pluto.local',  'rx'),
    ('ip:192.168.1.10', 'tx'),
    ('ip:ant.local',    'tx'),
]

# ── Устройства ────────────────────────────────────────────────────────────────

def probe(uri):
    try:
        dev = SoapySDR.Device({'driver': 'plutosdr', 'uri': uri})
        hw  = dev.getHardwareKey()
        del dev
        return {'driver': 'plutosdr', 'uri': uri}, hw
    except Exception:
        return None, None


def find_devices():
    tx_args = rx_args = None
    for d in SoapySDR.Device.enumerate():
        d = dict(d)
        if 'usb' in d.get('uri', '') and tx_args is None:
            tx_args = d

    for uri, role in KNOWN_URIS:
        if 'usb' in uri:
            continue
        if role == 'tx' and tx_args:
            continue
        if role == 'rx' and rx_args:
            continue
        args, hw = probe(uri)
        if args is None:
            continue
        print(f"  [{role.upper()}] {uri}  ({hw})")
        if role == 'tx':
            tx_args = args
        else:
            rx_args = args
    return tx_args, rx_args


# ── TX: непрерывная несущая ───────────────────────────────────────────────────

def tx_thread(tx_args):
    global running
    dev = SoapySDR.Device(tx_args)
    dev.setSampleRate(SOAPY_SDR_TX, 0, SAMPLE_RATE)
    dev.setFrequency(SOAPY_SDR_TX, 0, CENTER_FREQ)
    dev.setGain(SOAPY_SDR_TX, 0, TX_GAIN)
    stream = dev.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)
    dev.activateStream(stream)

    # Чистая несущая: I=1, Q=0 → DC в baseband → f0 на воздухе
    buf = np.ones(4096, dtype=np.complex64)

    print("[TX] старт")
    try:
        while running:
            dev.writeStream(stream, [buf], len(buf))
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)
        print("[TX] стоп")


# ── RX: захват и обработка ────────────────────────────────────────────────────

def rx_thread(rx_args):
    global running, spectrum, waterfall

    dev = SoapySDR.Device(rx_args)
    dev.setSampleRate(SOAPY_SDR_RX, 0, SAMPLE_RATE)
    dev.setFrequency(SOAPY_SDR_RX, 0, CENTER_FREQ)
    try:
        dev.setGain(SOAPY_SDR_RX, 0, RX_GAIN)
    except Exception:
        pass
    stream = dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
    dev.activateStream(stream)

    buf = np.zeros(FFT_SIZE, dtype=np.complex64)
    # Экспоненциальное среднее для оценки DC (прямая волна)
    dc_avg = np.zeros(1, dtype=np.complex64)
    alpha  = 0.05   # скорость адаптации DC фильтра

    win = np.hanning(FFT_SIZE).astype(np.float32)

    print("[RX] старт")
    try:
        while running:
            pos = 0
            while pos < FFT_SIZE and running:
                sr = dev.readStream(stream, [buf[pos:]], FFT_SIZE - pos,
                                    timeoutUs=2_000_000)
                if sr.ret > 0:
                    pos += sr.ret
                elif sr.ret < 0:
                    time.sleep(0.005)

            if pos < FFT_SIZE:
                continue

            # Адаптивное удаление DC (прямая волна TX)
            dc_avg = (1 - alpha) * dc_avg + alpha * buf.mean()
            sig = buf - dc_avg

            # Hanning окно + FFT + dB
            s = np.abs(np.fft.fftshift(np.fft.fft(sig * win)))
            s_db = 20 * np.log10(s + 1e-9)

            with data_lock:
                spectrum[:] = s_db
                waterfall = np.roll(waterfall, 1, axis=0)
                waterfall[0] = s_db

    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)
        print("[RX] стоп")


# ── PPI Doppler (круговой дисплей РЛС) ───────────────────────────────────────

def run_ppi():
    global running

    N_ANGLES  = 360
    DECAY     = 0.93
    SWEEP_DEG = 3
    N_HALF    = FFT_SIZE // 2    # только положительные скорости (к нам)

    screen     = np.zeros((N_ANGLES, N_HALF), dtype=np.float32)
    sweep_ang  = [0]

    # Полярная сетка
    r  = np.linspace(0, 1, N_HALF)
    th = np.linspace(0, 2 * np.pi, N_ANGLES)
    R, TH = np.meshgrid(r, th)
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    max_speed = N_HALF * SPEED_RES  # м/с

    fig, ax = plt.subplots(figsize=(8, 8), facecolor='#000')
    ax.set_facecolor('#000')
    ax.set_aspect('equal')
    ax.axis('off')

    mesh = ax.pcolormesh(X, Y, screen, cmap='Greens',
                         vmin=0, vmax=1, shading='auto')

    # Кольца скорости
    rings = 4
    for i in range(1, rings + 1):
        r_n = i / rings
        c = plt.Circle((0,0), r_n, fill=False, color='#002800', lw=0.8, ls='--')
        ax.add_patch(c)
        spd = r_n * max_speed
        ax.text(r_n + 0.02, 0, f'{spd:.0f} м/с',
                color='#006600', fontsize=7, va='center')

    # Крест
    ax.plot([-0.015, 0.015], [0, 0], color='#003300', lw=1)
    ax.plot([0, 0], [-0.015, 0.015], color='#003300', lw=1)

    sweep_line, = ax.plot([0, 1], [0, 0], color='#00ff41', lw=2, alpha=0.85)

    title = ax.set_title('', color='#00ff41', fontsize=11, pad=10)

    def update_title():
        title.set_text(
            f"CW Doppler PPI  |  {CENTER_FREQ/1e9:.3f} GHz  |  "
            f"макс {max_speed:.0f} м/с  |  T — обычный вид"
        )

    update_title()

    want_normal = [False]

    def update(_frame):
        with data_lock:
            sp = spectrum.copy()

        # Только правая половина (положительные = к нам)
        half = sp[FFT_SIZE // 2:]
        mn, mx = half.min(), half.max()
        norm = (half - mn) / (mx - mn + 1e-9)

        screen[:] *= DECAY
        for off in range(-1, SWEEP_DEG + 1):
            a = (sweep_ang[0] + off) % N_ANGLES
            screen[a] = np.maximum(screen[a], norm)

        sweep_ang[0] = (sweep_ang[0] + SWEEP_DEG) % N_ANGLES
        mesh.set_array(screen.ravel())

        ang_rad = np.radians(sweep_ang[0])
        sweep_line.set_data([0, np.cos(ang_rad)], [0, np.sin(ang_rad)])
        return mesh, sweep_line

    def on_key(event):
        global running
        if event.key == 't':
            want_normal[0] = True
            plt.close(fig)

    def on_close(_):
        global running
        if not want_normal[0]:
            running = False

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', on_close)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)

    ani = animation.FuncAnimation(fig, update, interval=40, blit=True)
    plt.tight_layout(pad=0)
    plt.show()
    return want_normal[0]


# ── Обычный вид (спектр + waterfall) ─────────────────────────────────────────

def run_normal():
    global running

    freq_axis  = np.fft.fftshift(np.fft.fftfreq(FFT_SIZE, 1 / SAMPLE_RATE))
    speed_axis = freq_axis * SPEED_SCALE

    fig, (ax_spec, ax_wf) = plt.subplots(2, 1, figsize=(11, 7),
                                          gridspec_kw={'height_ratios': [1, 2]})
    fig.patch.set_facecolor('#0a0a0a')
    for ax in (ax_spec, ax_wf):
        ax.set_facecolor('#0a0a0a')
        ax.tick_params(colors='#888')
        for sp in ax.spines.values():
            sp.set_color('#222')

    fig.suptitle(
        f"CW Doppler  |  {CENTER_FREQ/1e9:.3f} GHz  |  P — PPI экран",
        color='#ccc', fontsize=11
    )

    with data_lock:
        sp0 = spectrum.copy()
        wf0 = waterfall.copy()

    line, = ax_spec.plot(speed_axis, sp0, color='#00ff88', lw=0.8)
    ax_spec.set_xlim(speed_axis[0], speed_axis[-1])
    ax_spec.set_ylim(-80, 0)
    ax_spec.set_xlabel('Скорость (м/с)  — к нам [+]  /  от нас [−]', color='#888')
    ax_spec.set_ylabel('дБ', color='#888')
    ax_spec.set_title('Doppler спектр', color='#aaa')
    ax_spec.axvline(0, color='#333', lw=0.8)
    ax_spec.grid(True, color='#1a1a1a', lw=0.5)

    img = ax_wf.imshow(
        wf0, aspect='auto', origin='upper', cmap='inferno',
        extent=[speed_axis[0], speed_axis[-1], 0, HISTORY_ROWS],
        vmin=-80, vmax=0
    )
    ax_wf.set_xlabel('Скорость (м/с)', color='#888')
    ax_wf.set_ylabel('Время →', color='#888')
    ax_wf.set_title('Waterfall (история)', color='#aaa')

    want_ppi = [False]

    def update(_frame):
        with data_lock:
            sp = spectrum.copy()
            wf = waterfall.copy()
        line.set_ydata(sp)
        img.set_data(wf)
        img.set_clim(sp.min(), sp.max())
        return line, img

    def on_key(event):
        if event.key == 'p':
            want_ppi[0] = True
            plt.close(fig)

    def on_close(_):
        global running
        if not want_ppi[0]:
            running = False

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', on_close)

    ani = animation.FuncAnimation(fig, update, interval=60, blit=False)
    plt.tight_layout()
    plt.show()
    return want_ppi[0]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global running, CENTER_FREQ, SPEED_SCALE

    parser = argparse.ArgumentParser(description='CW Doppler радар')
    parser.add_argument('--freq',    type=float, default=CENTER_FREQ,
                        help='Несущая Hz (напр. 433e6, 2.4e9)')
    parser.add_argument('--display', choices=['ppi', 'normal'], default='ppi')
    args = parser.parse_args()

    CENTER_FREQ  = args.freq
    SPEED_SCALE  = 3e8 / (2 * CENTER_FREQ)

    print(f"Несущая:  {CENTER_FREQ/1e6:.3f} МГц")
    print(f"λ:        {3e8/CENTER_FREQ*100:.1f} см")
    print(f"1 Гц Doppler = {SPEED_SCALE:.4f} м/с = {SPEED_SCALE*3.6:.3f} км/ч")
    print()

    tx_args, rx_args = find_devices()
    if not tx_args or not rx_args:
        print(f"\n[ERR] tx={tx_args}  rx={rx_args}")
        print("Нужно два устройства. Проверь подключение.")
        return

    print(f"\nTX: {tx_args}")
    print(f"RX: {rx_args}\n")

    t_tx = threading.Thread(target=tx_thread, args=(tx_args,), daemon=True)
    t_rx = threading.Thread(target=rx_thread, args=(rx_args,), daemon=True)

    t_tx.start()
    time.sleep(0.2)
    t_rx.start()
    time.sleep(0.3)   # дать накопиться первым данным

    display = args.display
    try:
        while running:
            if display == 'ppi':
                want_normal = run_ppi()
                display = 'normal' if want_normal else 'ppi'
                if not want_normal:
                    break
            else:
                want_ppi = run_normal()
                display = 'ppi' if want_ppi else 'normal'
                if not want_ppi:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        t_tx.join(timeout=2)
        t_rx.join(timeout=2)
        print("Стоп.")


if __name__ == '__main__':
    main()
