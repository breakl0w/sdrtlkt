#!/usr/bin/env python3
"""
Пассивный FM радар.

Два PlutoSDR в отдельных процессах (обход ограничения libiio).
  Reference   — прямой FM сигнал от вышки
  Surveillance — та же вышка + отражения от целей

Запуск:
  python3 passive_radar.py --freq 98.0 --ref 0 --surv 1
  python3 passive_radar.py --list   # показать устройства
"""

import argparse
import multiprocessing as mp
import time
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import SoapySDR
from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32

# ── Параметры ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 2e6
N_RANGE     = 2048
N_SLOW      = 512
N_TOTAL     = N_RANGE * N_SLOW

RANGE_RES_M  = 3e8 / (2 * SAMPLE_RATE)
MAX_RANGE_KM = RANGE_RES_M * N_RANGE / 1000
DOPPLER_RES  = SAMPLE_RATE / (N_RANGE * N_SLOW)

RX_GAIN_REF  = 30
RX_GAIN_SURV = 40


# ── Процесс захвата ───────────────────────────────────────────────────────────

def capture_worker(dev_args, gain, fm_freq, queue, stop_evt, label):
    """Работает в отдельном процессе. Открывает SDR, шлёт блоки в queue."""
    import numpy as np
    import SoapySDR
    from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32

    try:
        dev = SoapySDR.Device(dev_args)
        dev.setSampleRate(SOAPY_SDR_RX, 0, SAMPLE_RATE)
        dev.setFrequency(SOAPY_SDR_RX, 0, fm_freq)
        try:
            dev.setBandwidth(SOAPY_SDR_RX, 0, SAMPLE_RATE * 0.8)
        except Exception:
            pass
        dev.setGain(SOAPY_SDR_RX, 0, gain)
        stream = dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
        dev.activateStream(stream)
        print(f"[{label}] запущен: {dev_args.get('label', dev_args.get('uri', '?'))}")
    except Exception as e:
        print(f"[{label}] ОШИБКА открытия: {e}")
        queue.put(None)
        return

    chunk = np.zeros(4096, dtype=np.complex64)
    buf   = np.zeros(N_TOTAL, dtype=np.complex64)

    try:
        while not stop_evt.is_set():
            pos = 0
            while pos < N_TOTAL and not stop_evt.is_set():
                need = min(4096, N_TOTAL - pos)
                sr = dev.readStream(stream, [chunk], need, timeoutUs=2_000_000)
                if sr.ret > 0:
                    buf[pos:pos + sr.ret] = chunk[:sr.ret]
                    pos += sr.ret
                elif sr.ret < 0:
                    time.sleep(0.005)

            if pos == N_TOTAL:
                try:
                    queue.put_nowait(buf.copy())
                except Exception:
                    pass   # очередь полна — пропускаем кадр
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)
        print(f"[{label}] остановлен.")


# ── CAF обработка ─────────────────────────────────────────────────────────────

def dpi_cancel(surv, ref):
    h = np.dot(surv, ref.conj()) / (np.dot(ref, ref.conj()) + 1e-12)
    return surv - h * ref


def compute_caf(ref_sig, surv_sig):
    surv_clean = dpi_cancel(surv_sig, ref_sig)

    ref_mat  = ref_sig.reshape(N_SLOW, N_RANGE)
    surv_mat = surv_clean.reshape(N_SLOW, N_RANGE)

    win = np.hanning(N_RANGE).astype(np.float32)
    ref_mat  = ref_mat  * win
    surv_mat = surv_mat * win

    S_ref  = np.fft.fft(ref_mat,  axis=1)
    S_surv = np.fft.fft(surv_mat, axis=1)
    cross  = S_surv * np.conj(S_ref)

    caf_full = np.fft.fftshift(np.fft.fft(cross, axis=0), axes=0)
    rd = np.abs(np.fft.ifft(caf_full, axis=1))[:, :N_RANGE // 2]

    rng = rd / (rd.max() + 1e-12)
    return 20 * np.log10(rng + 1e-9)


# ── Отображение ───────────────────────────────────────────────────────────────

def run_display(ref_q, surv_q, fm_freq_hz, stop_evt):
    caf_map = np.full((N_SLOW, N_RANGE // 2), -60.0)
    peak_map = np.full_like(caf_map, -60.0)

    range_axis  = np.linspace(0, MAX_RANGE_KM, N_RANGE // 2)
    speed_scale = 3e8 / (2 * fm_freq_hz)
    doppler_ax  = np.linspace(
        -N_SLOW // 2 * DOPPLER_RES,
         N_SLOW // 2 * DOPPLER_RES,
        N_SLOW
    )
    speed_axis = doppler_ax * speed_scale

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor('#0d0d0d')
    ax.set_facecolor('#0d0d0d')

    img = ax.imshow(
        caf_map, aspect='auto', origin='lower',
        extent=[0, MAX_RANGE_KM, speed_axis[0], speed_axis[-1]],
        cmap='inferno', vmin=-40, vmax=0, interpolation='bilinear',
    )
    # Peak-hold overlay (полупрозрачный)
    img_peak = ax.imshow(
        peak_map, aspect='auto', origin='lower',
        extent=[0, MAX_RANGE_KM, speed_axis[0], speed_axis[-1]],
        cmap='cool', vmin=-30, vmax=0, interpolation='bilinear',
        alpha=0.35,
    )

    ax.set_xlabel("Дальность (км)", color='white', fontsize=11)
    ax.set_ylabel("Скорость (м/с)", color='white', fontsize=11)
    ax.set_title(
        f"Пассивный радар | FM {fm_freq_hz/1e6:.1f} МГц | "
        f"шаг {RANGE_RES_M:.0f} м | Doppler {DOPPLER_RES:.1f} Гц",
        color='white', fontsize=11,
    )
    ax.tick_params(colors='white')
    ax.axhline(0, color='#444', lw=0.5)
    for sp in ax.spines.values():
        sp.set_color('#555')

    fig.colorbar(img, ax=ax, label='дБ').ax.yaxis.label.set_color('white')

    status = ax.text(0.01, 0.98, 'Ожидание данных...', transform=ax.transAxes,
                     color='#aaa', fontsize=9, va='top')

    ref_buf  = [None]
    surv_buf = [None]
    frames   = [0]

    def update(_frame):
        # Вычитываем последние доступные данные из очередей
        try:
            while True:
                ref_buf[0] = ref_q.get_nowait()
        except Exception:
            pass
        try:
            while True:
                surv_buf[0] = surv_q.get_nowait()
        except Exception:
            pass

        if ref_buf[0] is None or surv_buf[0] is None:
            return img, img_peak, status

        try:
            result = compute_caf(ref_buf[0], surv_buf[0])
        except Exception as e:
            status.set_text(f'CAF ошибка: {e}')
            return img, img_peak, status

        # Peak-hold: медленное затухание + максимум
        nonlocal peak_map
        peak_map = np.maximum(peak_map * 0.94, result)

        frames[0] += 1
        img.set_data(result)
        img.set_clim(result.min(), result.max())
        img_peak.set_data(peak_map)
        status.set_text(f'Кадров: {frames[0]}')
        return img, img_peak, status

    def on_close(_):
        stop_evt.set()

    fig.canvas.mpl_connect('close_event', on_close)
    ani = animation.FuncAnimation(fig, update, interval=500, blit=False)
    plt.tight_layout()
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def list_devices():
    devs = SoapySDR.Device.enumerate()
    print(f"\nНайдено SoapySDR устройств: {len(devs)}")
    for i, d in enumerate(devs):
        d = dict(d)
        print(f"  [{i}] {d.get('driver','')}  {d.get('label','')}  {d.get('uri','')}")
    return [dict(d) for d in devs]


def main():
    parser = argparse.ArgumentParser(description='Пассивный FM радар (multiprocessing)')
    parser.add_argument('--freq', type=float, default=98.0,
                        help='FM станция МГц (напр. 98.0)')
    parser.add_argument('--ref',  type=int, default=0,
                        help='Индекс reference устройства')
    parser.add_argument('--surv', type=int, default=1,
                        help='Индекс surveillance устройства')
    parser.add_argument('--list', action='store_true',
                        help='Показать устройства и выйти')
    parser.add_argument('--gain-ref',  type=float, default=RX_GAIN_REF)
    parser.add_argument('--gain-surv', type=float, default=RX_GAIN_SURV)
    args = parser.parse_args()

    fm_freq = args.freq * 1e6 if args.freq < 1e6 else args.freq

    print(f"Разрешение дальности: {RANGE_RES_M:.0f} м")
    print(f"Макс. дальность:      {MAX_RANGE_KM:.0f} км")
    print(f"Разрешение Doppler:   {DOPPLER_RES:.1f} Гц")

    devs = list_devices()
    if args.list or not devs:
        return

    if args.ref >= len(devs) or args.surv >= len(devs):
        print(f"[ERR] индекс вне диапазона (всего {len(devs)} устройств)")
        return

    print(f"\nReference    [{args.ref}]: {devs[args.ref].get('label','')}")
    print(f"Surveillance [{args.surv}]: {devs[args.surv].get('label','')}")
    print(f"FM станция: {fm_freq/1e6:.3f} МГц\n")

    ref_q  = mp.Queue(maxsize=3)
    surv_q = mp.Queue(maxsize=3)
    stop_evt = mp.Event()

    p_ref = mp.Process(
        target=capture_worker,
        args=(devs[args.ref], args.gain_ref, fm_freq, ref_q, stop_evt, 'REF '),
        daemon=True,
    )
    p_surv = mp.Process(
        target=capture_worker,
        args=(devs[args.surv], args.gain_surv, fm_freq, surv_q, stop_evt, 'SURV'),
        daemon=True,
    )

    p_ref.start()
    time.sleep(0.5)   # USB запускается первым
    p_surv.start()
    time.sleep(0.5)

    try:
        run_display(ref_q, surv_q, fm_freq, stop_evt)
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        p_ref.join(timeout=3)
        p_surv.join(timeout=3)
        print("Стоп.")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
