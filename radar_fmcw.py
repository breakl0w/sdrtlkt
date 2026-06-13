#!/usr/bin/env python3
"""
FMCW радар на SoapySDR.

Режимы:
  Бистатический  — TX: PlutoSDR Nano, RX: ANTSDR E200 (два девайса)
  Монстатический — TX+RX на одном девайсе (для теста без второго)

Запуск:
  python3 radar_fmcw.py                  # автодетект
  python3 radar_fmcw.py --mode mono      # один девайс
  python3 radar_fmcw.py --mode bi        # два девайса
  python3 radar_fmcw.py --freq 433e6     # другая несущая
"""

import argparse
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import SoapySDR
from SoapySDR import SOAPY_SDR_TX, SOAPY_SDR_RX, SOAPY_SDR_CF32

# ── Параметры радара ──────────────────────────────────────────────────────────
CENTER_FREQ    = 2.4e9    # несущая (Hz)
SAMPLE_RATE    = 2e6      # sample rate (Hz)
CHIRP_BW       = 10e6     # ширина свипа (Hz) — определяет разрешение по дальности
CHIRP_DURATION = 1e-3     # длительность чирпа (с)
TX_GAIN        = 0        # аттенюация TX в dB (0 = макс мощность для PlutoSDR)
RX_GAIN        = 40       # усиление RX в dB
NUM_CHIRPS     = 64       # чирпов на один кадр (для Doppler FFT)

SAMPLES_PER_CHIRP = int(SAMPLE_RATE * CHIRP_DURATION)
RANGE_RES_M       = 3e8 / (2 * CHIRP_BW)           # метров на бин
MAX_RANGE_M       = RANGE_RES_M * SAMPLES_PER_CHIRP / 2

print(f"Разрешение по дальности: {RANGE_RES_M:.1f} м")
print(f"Макс дальность:          {MAX_RANGE_M:.0f} м")
print(f"Семплов на чирп:         {SAMPLES_PER_CHIRP}")

# ── Глобальный буфер для графика ─────────────────────────────────────────────
range_profile   = np.zeros(SAMPLES_PER_CHIRP // 2)
doppler_map     = np.zeros((NUM_CHIRPS, SAMPLES_PER_CHIRP // 2))
data_lock       = threading.Lock()
running         = True
mti_enabled     = True   # переключается кнопкой M

# ── Утилиты ──────────────────────────────────────────────────────────────────

def make_chirp():
    """Линейный FMCW чирп (ЛЧМ)."""
    t = np.arange(SAMPLES_PER_CHIRP) / SAMPLE_RATE
    phase = np.pi * CHIRP_BW / CHIRP_DURATION * t ** 2
    return np.exp(1j * phase).astype(np.complex64)


KNOWN_URIS = [
    ('ip:192.168.2.1',  'rx'),   # PlutoSDR Nano
    ('ip:pluto.local',  'rx'),
    ('ip:192.168.1.10', 'tx'),   # ANTSDR E200
    ('ip:ant.local',    'tx'),
]

def probe_device(uri):
    try:
        args = {'driver': 'plutosdr', 'uri': uri}
        dev = SoapySDR.Device(args)
        hw = dev.getHardwareKey()
        del dev
        return args, hw
    except Exception:
        return None, None


def find_devices():
    """Ищет TX (PlutoSDR Nano) и RX (ANTSDR E200) — enumerate + прямые IP."""
    tx_args = rx_args = None

    # USB первым делом → PlutoSDR Nano
    for d in SoapySDR.Device.enumerate():
        d = dict(d)
        if 'usb' in d.get('uri', '') and tx_args is None:
            tx_args = d

    # Пробуем известные IP
    for uri, role in KNOWN_URIS:
        if role == 'tx' and tx_args is not None:
            continue
        if role == 'rx' and rx_args is not None:
            continue
        args, hw = probe_device(uri)
        if args is None:
            continue
        print(f"  Найден [{role.upper()}]: {uri} ({hw})")
        if role == 'tx':
            tx_args = args
        else:
            rx_args = args

    return tx_args, rx_args


def open_device(args_dict):
    dev = SoapySDR.Device(args_dict)
    return dev


def configure_tx(dev):
    dev.setSampleRate(SOAPY_SDR_TX, 0, SAMPLE_RATE)
    dev.setFrequency(SOAPY_SDR_TX, 0, CENTER_FREQ)
    dev.setBandwidth(SOAPY_SDR_TX, 0, CHIRP_BW * 1.5)
    dev.setGain(SOAPY_SDR_TX, 0, TX_GAIN)
    return dev.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)


def configure_rx(dev):
    dev.setSampleRate(SOAPY_SDR_RX, 0, SAMPLE_RATE)
    dev.setFrequency(SOAPY_SDR_RX, 0, CENTER_FREQ)
    dev.setBandwidth(SOAPY_SDR_RX, 0, CHIRP_BW * 1.5)
    dev.setGain(SOAPY_SDR_RX, 0, RX_GAIN)
    return dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)


def beat_signal(rx_samples, chirp_template):
    """Перемножаем принятый сигнал с сопряжённым шаблоном чирпа → beat."""
    return rx_samples * np.conj(chirp_template)


def range_fft(beat):
    """FFT по дальности — возвращает профиль амплитуды."""
    windowed = beat * np.hanning(len(beat))
    spectrum = np.abs(np.fft.fft(windowed))
    return spectrum[: len(spectrum) // 2]  # только положительные частоты


# ── Поток TX ─────────────────────────────────────────────────────────────────

def tx_thread(dev, stream, chirp):
    global running
    dev.activateStream(stream)
    buf = np.tile(chirp, 4).astype(np.complex64)  # 4 чирпа подряд для буфера
    try:
        while running:
            sr = dev.writeStream(stream, [buf], len(buf))
            if sr.ret < 0:
                print(f"[TX] ошибка writeStream: {sr.ret}")
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)


# ── Поток RX и обработка ─────────────────────────────────────────────────────

def rx_thread(dev, stream, chirp):
    global running, range_profile, doppler_map, mti_enabled

    dev.activateStream(stream)
    rx_buf       = np.zeros(SAMPLES_PER_CHIRP, dtype=np.complex64)
    prev_beat    = None
    chirp_buffer = []

    try:
        while running:
            sr = dev.readStream(stream, [rx_buf], SAMPLES_PER_CHIRP, timeoutUs=1_000_000)
            if sr.ret < 0:
                print(f"[RX] ошибка readStream: {sr.ret}")
                continue
            if sr.ret < SAMPLES_PER_CHIRP:
                continue

            beat = beat_signal(rx_buf[:SAMPLES_PER_CHIRP], chirp)

            if mti_enabled:
                # MTI: вычитаем предыдущий чирп — убирает статику и прямую волну
                processed = (beat - prev_beat) if prev_beat is not None else beat
            else:
                # Только DC убираем — видны и статичные объекты
                processed = beat - beat.mean()

            prev_beat = beat.copy()
            processed -= processed.mean()

            rprof = range_fft(processed)
            chirp_buffer.append(rprof)

            if len(chirp_buffer) >= NUM_CHIRPS:
                frame = np.array(chirp_buffer[-NUM_CHIRPS:])
                dmap  = np.abs(np.fft.fftshift(np.fft.fft(frame, axis=0), axes=0))
                with data_lock:
                    range_profile[:] = frame.mean(axis=0)
                    doppler_map[:]   = dmap
                chirp_buffer.clear()
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)


# ── PPI (классический круговой экран РЛС) ────────────────────────────────────

N_ANGLES    = 360          # градусов
DECAY       = 0.92         # скорость затухания sweep trace
SWEEP_STEP  = 3            # градусов за кадр
N_RBINS     = SAMPLES_PER_CHIRP // 2

# Подсветка всплесков: живёт ровно один оборот (120 кадров → затухание до ~0.1)
PEAK_THR   = 0.15
PEAK_DECAY = 0.981         # 0.981^120 ≈ 0.1

def run_ppi():
    global running, mti_enabled

    # Матрица sweep trace + отдельный glow для всплесков
    screen = np.zeros((N_ANGLES, N_RBINS), dtype=np.float32)
    glow   = np.zeros((N_ANGLES, N_RBINS), dtype=np.float32)
    sweep_angle = [0]

    # Полярная сетка для imshow через cartopy-совместимый трюк:
    # конвертируем полярные → декартовы через meshgrid
    r  = np.linspace(0, 1, N_RBINS)
    th = np.linspace(0, 2 * np.pi, N_ANGLES)
    R, TH = np.meshgrid(r, th)
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    max_range_km = min(MAX_RANGE_M, 1000) / 1000

    fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
    ax.set_facecolor('black')
    ax.set_aspect('equal')
    ax.axis('off')

    # Рисуем данные через pcolormesh в полярных координатах
    mesh = ax.pcolormesh(X, Y, screen,
                         cmap='Greens', vmin=0, vmax=1,
                         shading='auto')

    # Кольца дальности
    ring_count = 5
    for i in range(1, ring_count + 1):
        r_norm = i / ring_count
        circle = plt.Circle((0, 0), r_norm, fill=False,
                             color='#003300', lw=0.8, linestyle='--')
        ax.add_patch(circle)
        km = r_norm * max_range_km
        ax.text(0, r_norm + 0.02, f'{km:.0f} км',
                color='#00aa00', fontsize=7, ha='center', va='bottom')

    # Крестик в центре
    ax.plot([-0.02, 0.02], [0, 0], color='#004400', lw=1)
    ax.plot([0, 0], [-0.02, 0.02], color='#004400', lw=1)

    # Линия луча
    sweep_line, = ax.plot([0, 0], [0, 1], color='#00ff00', lw=1.5, alpha=0.9)

    # Заголовок
    title = ax.set_title('', color='#00ff00', fontsize=10, pad=8)

    mti_flag = [True]

    def update_title():
        mti_str = "MTI: ВКЛ" if mti_flag[0] else "MTI: ВЫКЛ"
        title.set_text(f"FMCW PPI  |  {mti_str}  |  M — MTI  |  T — обычный вид")

    update_title()

    def update(_frame):
        with data_lock:
            rp = range_profile[:N_RBINS].copy()

        # Нормализуем профиль дальности
        mx = rp.max()
        if mx > 1e-9:
            rp_norm = (rp / mx) ** 0.5   # гамма-коррекция для видимости слабых целей
        else:
            rp_norm = rp

        # Decay: sweep trace быстро, glow медленно (один оборот)
        screen[:] *= DECAY
        glow[:]   *= PEAK_DECAY

        # Записываем в текущий угол и соседние (ширина луча)
        for offset in range(-1, SWEEP_STEP + 1):
            a = (sweep_angle[0] + offset) % N_ANGLES
            screen[a] = np.maximum(screen[a], rp_norm)
            # Всплески выше порога — в glow (подсветка до следующего оборота)
            peak_mask = rp_norm > PEAK_THR
            glow[a][peak_mask] = np.maximum(glow[a][peak_mask], rp_norm[peak_mask])

        # Продвигаем луч
        sweep_angle[0] = (sweep_angle[0] + SWEEP_STEP) % N_ANGLES

        # Финальный кадр: sweep + glow, нормировано в [0,1]
        display = np.clip(screen + glow * 0.9, 0, 1)
        mesh.set_array(display.ravel())

        # Обновляем линию луча
        angle_rad = np.radians(sweep_angle[0])
        sweep_line.set_data([0, np.cos(angle_rad)], [0, np.sin(angle_rad)])

        return mesh, sweep_line

    def on_key(event):
        global mti_enabled, running
        if event.key == 'm':
            mti_enabled = not mti_enabled
            mti_flag[0] = mti_enabled
            update_title()
            fig.canvas.draw_idle()
        elif event.key == 't':
            running = False   # закрываем PPI, main запустит обычный вид
            plt.close(fig)

    def on_close(_evt):
        global running
        running = False

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', on_close)

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)

    ani = animation.FuncAnimation(fig, update, interval=50, blit=True)
    plt.tight_layout(pad=0)
    plt.show()


# ── Обычный график (Range + Doppler) ─────────────────────────────────────────

def run_plot():
    global running, mti_enabled

    fig, (ax_range, ax_doppler) = plt.subplots(2, 1, figsize=(10, 7))
    fig.patch.set_facecolor('#111')
    for ax in (ax_range, ax_doppler):
        ax.set_facecolor('#111')
        ax.tick_params(colors='#aaa')
        for spine in ax.spines.values():
            spine.set_color('#333')

    fig.suptitle("FMCW Radar  |  M — MTI  |  L — лог  |  P — PPI экран",
                 fontsize=11, color='#ccc')

    range_bins   = np.arange(SAMPLES_PER_CHIRP // 2) * RANGE_RES_M
    doppler_bins = np.linspace(-SAMPLE_RATE / 2, SAMPLE_RATE / 2, NUM_CHIRPS)

    line_range, = ax_range.plot(range_bins, range_profile, color='#00ff88', lw=1, label='текущий')
    line_peak,  = ax_range.plot(range_bins, range_profile, color='#ff9900', lw=0.8,
                                alpha=0.7, label='peak hold')
    ax_range.legend(fontsize=7, loc='upper right', framealpha=0.2,
                    labelcolor='white', facecolor='#111')
    ax_range.set_xlabel("Дальность (м)", color='#aaa')
    ax_range.set_ylabel("Амплитуда", color='#aaa')
    ax_range.set_xlim(0, min(MAX_RANGE_M, 1000))
    ax_range.grid(True, alpha=0.15, color='#444')

    peak_profile = np.full(SAMPLES_PER_CHIRP // 2, -60.0)

    img = ax_doppler.imshow(
        doppler_map.T, aspect='auto', origin='lower',
        extent=[doppler_bins[0], doppler_bins[-1], 0, min(MAX_RANGE_M, 1000)],
        cmap='inferno', vmin=0, vmax=1,
    )
    ax_doppler.set_xlabel("Доплер (Гц)  →  скорость", color='#aaa')
    ax_doppler.set_ylabel("Дальность (м)", color='#aaa')

    log_scale = [True]
    ppi_requested = [False]

    def update_title():
        mti_str = "MTI: ВКЛ" if mti_enabled else "MTI: ВЫКЛ"
        log_str = "лог" if log_scale[0] else "лин"
        ax_range.set_title(f"Профиль дальности  [{mti_str}] [{log_str}]", color='#ccc')
        ax_doppler.set_title("Range-Doppler", color='#ccc')

    update_title()

    def update(_frame):
        with data_lock:
            rp = range_profile.copy()
            dm = doppler_map.copy()

        if log_scale[0]:
            rp_plot = 20 * np.log10(rp / (rp.max() + 1e-9) + 1e-6)
            dm_plot = 20 * np.log10(dm / (dm.max() + 1e-9) + 1e-6)
            ax_range.set_ylim(-60, 0)
            img.set_clim(-60, 0)
        else:
            rp_plot = rp / (rp.max() + 1e-9)
            dm_plot = dm / (dm.max() + 1e-9)
            ax_range.set_ylim(0, 1.1)
            img.set_clim(0, 1)

        # Peak hold: медленное затухание + обновление максимума
        peak_profile[:] *= 0.993
        peak_profile[:] = np.maximum(peak_profile, rp_plot)

        line_range.set_ydata(rp_plot)
        line_peak.set_ydata(peak_profile)
        img.set_data(dm_plot.T)
        return line_range, line_peak, img

    def on_key(event):
        global mti_enabled
        if event.key == 'm':
            mti_enabled = not mti_enabled
            update_title()
            fig.canvas.draw_idle()
        elif event.key == 'l':
            log_scale[0] = not log_scale[0]
            update_title()
            fig.canvas.draw_idle()
        elif event.key == 'p':
            ppi_requested[0] = True
            plt.close(fig)

    def on_close(_evt):
        global running
        if not ppi_requested[0]:
            running = False

    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', on_close)

    ani = animation.FuncAnimation(fig, update, interval=150, blit=False)
    plt.tight_layout()
    plt.show()

    return ppi_requested[0]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    global running, CENTER_FREQ, CHIRP_BW

    parser = argparse.ArgumentParser(description="FMCW радар на SoapySDR")
    parser.add_argument('--mode',    choices=['auto', 'mono', 'bi'], default='auto')
    parser.add_argument('--freq',    type=float, default=CENTER_FREQ, help="Несущая (Hz)")
    parser.add_argument('--bw',      type=float, default=CHIRP_BW,    help="Полоса чирпа (Hz)")
    parser.add_argument('--display', choices=['normal', 'ppi'], default='ppi',
                        help="normal — Range+Doppler, ppi — круговой экран РЛС")
    args = parser.parse_args()

    CENTER_FREQ = args.freq
    CHIRP_BW    = args.bw

    chirp = make_chirp()

    tx_args, rx_args = find_devices()
    print(f"TX девайс: {tx_args}")
    print(f"RX девайс: {rx_args}")

    mode = args.mode
    if mode == 'auto':
        mode = 'bi' if (tx_args and rx_args) else 'mono'

    if mode == 'bi' and (not tx_args or not rx_args):
        print("[!] Бистатический режим требует два устройства. Найдено меньше. Переключаю в mono.")
        mode = 'mono'

    print(f"Режим: {mode.upper()}")

    if mode == 'mono':
        if not tx_args:
            print("[ERR] Не найдено ни одного SoapySDR устройства.")
            return

        dev = open_device(tx_args)
        tx_stream = configure_tx(dev)
        rx_stream = configure_rx(dev)

        t_tx = threading.Thread(target=tx_thread, args=(dev, tx_stream, chirp), daemon=True)
        t_rx = threading.Thread(target=rx_thread, args=(dev, rx_stream, chirp), daemon=True)

    else:  # bi
        tx_dev = open_device(tx_args)
        rx_dev = open_device(rx_args)

        tx_stream = configure_tx(tx_dev)
        rx_stream = configure_rx(rx_dev)

        t_tx = threading.Thread(target=tx_thread, args=(tx_dev, tx_stream, chirp), daemon=True)
        t_rx = threading.Thread(target=rx_thread, args=(rx_dev, rx_stream, chirp), daemon=True)

    t_tx.start()
    time.sleep(0.1)  # дать TX стартануть первым
    t_rx.start()

    try:
        display = args.display
        while running:
            if display == 'ppi':
                run_ppi()
                display = 'normal'   # T в PPI переключает на normal
            else:
                want_ppi = run_plot()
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
