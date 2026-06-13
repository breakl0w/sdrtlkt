#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# floodair_v2.py — циклический джэммер v2 под PlutoNano
# Основа: gr-jammingSource + PlutoSDR (IIO)
#
# Фичи v2:
#   - Все 4 джэммера в цикле (Chirp, TDM, BOC, Aperiodic)
#   - Noise mode (простой шум)
#   - Sweep mode (качание частоты Pluto)
#   - Pulse mode (импульсный)
#   - Random hop (случайный порядок)
#   - Throttle перед Pluto (стабильность)
#   - Оптимизация буферов под PlutoNano
#
# Использование:
#   python3 floodair_v2.py [опции]
#
# Опции:
#   --freq FREQ         Частота, Гц (по умолч. 2.4e9)
#   --samp-rate SR      Частота дискретизации (по умолч. 2e6)
#   --gain GAIN         Аттенюация Pluto, 0..1 (0 = макс. мощность)
#   --pluto-ip IP       IP PlutoSDR (по умолч. 192.168.2.1)
#   --cycle-time T      Время на джэммер, сек (по умолч. 1.0)
#   --mode MODE         Режим: cycle, noise, sweep, pulse, random (по умолч. cycle)
#   --sweep-range R     Диапазон свипа, Гц (по умолч. 100e6)
#   --sweep-step S      Шаг свипа, Гц (по умолч. 1e6)
#   --pulse-width W     Ширина импульса, сек (по умолч. 0.1)
#   --pulse-gap G       Пауза между импульсами, сек (по умолч. 0.05)
#   --noise-type TYPE   Тип шума: gaussian, uniform (по умолч. gaussian)
#   --list              Список джэммеров
#   --help              Эта справка

import os
import sys
import time
import threading
import signal
import argparse
import random

import numpy as np
from gnuradio import gr
from gnuradio import blocks
from gnuradio import iio
from gnuradio import jammingSource
from gnuradio import analog

# Таблица EARFCN -> частота (МГц)
_EUTRA = [
    (0, 599, 2110.0, 0), (600, 1199, 1930.0, 600),
    (1200, 1949, 1805.0, 1200), (1950, 2399, 2110.0, 1950),
    (2400, 2649, 869.0, 2400), (2750, 3449, 2620.0, 2750),
    (3450, 3799, 925.0, 3450), (6150, 6449, 791.0, 6150),
    (9210, 9659, 2350.0, 9210), (37750, 38249, 2570.0, 37750)
]

def earfcn_to_hz(e):
    for lo, hi, fdl, noff in _EUTRA:
        if lo <= e <= hi:
            return (fdl + 0.1 * (e - noff)) * 1e6
    return None


class floodair_v2(gr.top_block):
    def __init__(self, opts):
        gr.top_block.__init__(self, "FloodAir v2")

        self.samp_rate = int(opts.samp_rate)
        self.freq = opts.freq
        self.gain = opts.gain
        self.cycle_time = opts.cycle_time
        self.mode = opts.mode
        self.running = True
        self.current_jammer = 0

        # --- Джэммеры ---

        # Chirp (complex)
        self.jammer_chirp = jammingSource.Chirp(
            samp_rate=float(self.samp_rate),
            min_freq=opts.chirp_min,
            max_freq=opts.chirp_max,
            period=opts.chirp_period
        )

        # BOC (float)
        self.jammer_boc = jammingSource.BOC(
            a=opts.boc_a,
            b=opts.boc_b,
            sampling_freq=float(self.samp_rate)
        )

        # AperiodicSpectrumMatched (int)
        self.jammer_aperiodic = jammingSource.AperiodicSpectrumMatched(
            samp_rate=float(self.samp_rate),
            chipRate=opts.aperiodic_chip
        )

        # TDMSingle (complex)
        self.jammer_tdm = jammingSource.TDMSingle(
            float(self.samp_rate),
            opts.tdm_freq,
            opts.tdm_period
        )

        # Noise source (для noise mode)
        if opts.noise_type == 'gaussian':
            self.noise_source = analog.noise_source_c(analog.GR_GAUSSIAN, 1.0, 0)
        else:
            self.noise_source = analog.noise_source_c(analog.GR_UNIFORM, 1.0, 0)

        # --- Гейты ---
        self.gate_chirp = blocks.multiply_const_vcc([0.0])
        self.gate_tdm = blocks.multiply_const_vcc([0.0])
        self.gate_boc = blocks.multiply_const_vff([0.0])
        self.gate_aperiodic = blocks.multiply_const_vff([0.0])
        self.gate_noise = blocks.multiply_const_vcc([0.0])

        # --- Конвертеры ---
        self.conv_aperiodic = blocks.int_to_float(1, 1)
        self.f2c_boc = blocks.float_to_complex(1)
        self.f2c_aperiodic = blocks.float_to_complex(1)
        self.const_zero_boc = blocks.null_source(gr.sizeof_float)
        self.const_zero_aperiodic = blocks.null_source(gr.sizeof_float)

        # --- Сумматор (5 входов: Chirp, TDM, BOC, Aperiodic, Noise) ---
        self.add = blocks.add_cc(1)

        # --- Throttle (обязателен для PlutoNano) ---
        self.throttle = blocks.throttle(gr.sizeof_gr_complex, self.samp_rate)

        # --- PlutoSDR sink ---
        self.pluto = iio.fmcomms2_sink_fc32(
            f'ip:{opts.pluto_ip}',
            [True, False],
            32768,
            False
        )
        self.pluto.set_len_tag_key('')
        self.pluto.set_bandwidth(int(min(self.samp_rate, 56000000)))
        self.pluto.set_frequency(self.freq)
        self.pluto.set_samplerate(self.samp_rate)
        self.pluto.set_attenuation(0, self.gain)
        self.pluto.set_filter_params('Auto', '', 0, 0)

        # --- Соединения ---

        # Chirp (complex) -> gate_chirp -> add[0]
        self.connect(self.jammer_chirp, self.gate_chirp, (self.add, 0))

        # TDM (complex) -> gate_tdm -> add[1]
        self.connect(self.jammer_tdm, self.gate_tdm, (self.add, 1))

        # BOC (float) -> gate_boc -> f2c_boc -> add[2]
        self.connect(self.jammer_boc, self.gate_boc, (self.f2c_boc, 0))
        self.connect(self.const_zero_boc, (self.f2c_boc, 1))
        self.connect((self.f2c_boc, 0), (self.add, 2))

        # Aperiodic (int) -> int_to_float -> gate_aperiodic -> f2c_aperiodic -> add[3]
        self.connect(self.jammer_aperiodic, self.conv_aperiodic, self.gate_aperiodic, (self.f2c_aperiodic, 0))
        self.connect(self.const_zero_aperiodic, (self.f2c_aperiodic, 1))
        self.connect((self.f2c_aperiodic, 0), (self.add, 3))

        # Noise (complex) -> gate_noise -> add[4]
        self.connect(self.noise_source, self.gate_noise, (self.add, 4))

        # Сумма -> throttle -> pluto
        self.connect(self.add, self.throttle, self.pluto)

        # --- Список джэммеров ---
        self.jammer_names = ['Chirp', 'TDM', 'BOC', 'Aperiodic', 'Noise']
        self.gates = [self.gate_chirp, self.gate_tdm, self.gate_boc,
                      self.gate_aperiodic, self.gate_noise]
        self.jammers = [self.jammer_chirp, self.jammer_tdm, self.jammer_boc,
                        self.jammer_aperiodic, self.noise_source]

    def set_active_jammer(self, idx):
        """Включить только один джэммер по индексу"""
        for i, gate in enumerate(self.gates):
            k = 1.0 if i == idx else 0.0
            if i in (0, 1, 4):  # complex gates (Chirp, TDM, Noise)
                gate.set_k([k])
            else:  # float gates (BOC, Aperiodic)
                gate.set_k([k])
        self.current_jammer = idx
        print(f"  -> Active: {self.jammer_names[idx]}")

    def set_freq(self, freq_hz):
        """Сменить частоту Pluto на лету"""
        self.freq = freq_hz
        self.pluto.set_frequency(freq_hz)
        print(f"  -> Freq: {freq_hz/1e6:.3f} MHz")

    def cycle_loop(self):
        """Циклический режим: по очереди"""
        idx = 0
        while self.running:
            self.set_active_jammer(idx)
            time.sleep(self.cycle_time)
            idx = (idx + 1) % 5

    def random_loop(self):
        """Random hop: случайный джэммер"""
        while self.running:
            idx = random.randint(0, 4)
            self.set_active_jammer(idx)
            time.sleep(self.cycle_time)

    def noise_loop(self):
        """Noise mode: только шум"""
        self.set_active_jammer(4)  # Noise
        while self.running:
            time.sleep(0.1)

    def sweep_loop(self, opts):
        """Sweep mode: качание частоты + шум"""
        self.set_active_jammer(4)  # Noise
        half_range = opts.sweep_range / 2
        while self.running:
            for f in np.arange(self.freq - half_range, self.freq + half_range, opts.sweep_step):
                if not self.running:
                    break
                self.set_freq(f)
                time.sleep(0.01)
            for f in np.arange(self.freq + half_range, self.freq - half_range, -opts.sweep_step):
                if not self.running:
                    break
                self.set_freq(f)
                time.sleep(0.01)

    def pulse_loop(self, opts):
        """Pulse mode: импульсный шум"""
        while self.running:
            self.set_active_jammer(4)  # Noise
            time.sleep(opts.pulse_width)
            self.set_active_jammer(-1)  # Всё выключено
            time.sleep(opts.pulse_gap)

    def stop(self):
        self.running = False
        super().stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description='FloodAir v2 — циклический джэммер под PlutoNano',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--earfcn', type=int, default=None,
                        help='LTE DL EARFCN -> авто-частота')
    parser.add_argument('--freq-mhz', type=float, default=None,
                        help='частота в МГц')
    parser.add_argument('--freq', type=float, default=2.4e9,
                        help='Частота PlutoSDR, Гц')
    parser.add_argument('--samp-rate', type=float, default=2e6,
                        help='Частота дискретизации')
    parser.add_argument('--gain', type=float, default=0.0,
                        help='Аттенюация Pluto TX (0 = макс. мощность)')
    parser.add_argument('--pluto-ip', type=str, default='192.168.2.1',
                        help='IP PlutoSDR')
    parser.add_argument('--cycle-time', type=float, default=1.0,
                        help='Время на один джэммер, сек')
    parser.add_argument('--mode', type=str, default='cycle',
                        choices=['cycle', 'noise', 'sweep', 'pulse', 'random'],
                        help='Режим работы')
    parser.add_argument('--sweep-range', type=float, default=100e6,
                        help='Диапазон свипа, Гц')
    parser.add_argument('--sweep-step', type=float, default=1e6,
                        help='Шаг свипа, Гц')
    parser.add_argument('--pulse-width', type=float, default=0.1,
                        help='Ширина импульса, сек')
    parser.add_argument('--pulse-gap', type=float, default=0.05,
                        help='Пауза между импульсами, сек')
    parser.add_argument('--noise-type', type=str, default='gaussian',
                        choices=['gaussian', 'uniform'],
                        help='Тип шума')

    # Параметры джэммеров
    parser.add_argument('--chirp-min', type=float, default=-1e6,
                        help='Chirp min_freq, Гц')
    parser.add_argument('--chirp-max', type=float, default=1e6,
                        help='Chirp max_freq, Гц')
    parser.add_argument('--chirp-period', type=float, default=0.5,
                        help='Chirp period, сек')
    parser.add_argument('--boc-a', type=int, default=1,
                        help='BOC a')
    parser.add_argument('--boc-b', type=int, default=1,
                        help='BOC b')
    parser.add_argument('--aperiodic-chip', type=float, default=1e6,
                        help='Aperiodic chipRate')
    parser.add_argument('--tdm-freq', type=str, default='1000',
                        help='TDMSingle частота (строка)')
    parser.add_argument('--tdm-period', type=float, default=0.5,
                        help='TDMSingle period, сек')
    parser.add_argument('--list', action='store_true',
                        help='Показать список джэммеров')
    return parser.parse_args()


def main():
    opts = parse_args()

    # Конвертация EARFCN / МГц
    if opts.earfcn is not None:
        _f = earfcn_to_hz(opts.earfcn)
        if _f is None:
            print('Unknown EARFCN', opts.earfcn)
            sys.exit(1)
        opts.freq = _f
        print(f'EARFCN {opts.earfcn} -> {_f/1e6:.1f} MHz')
    elif opts.freq_mhz is not None:
        opts.freq = opts.freq_mhz * 1e6

    if opts.list:
        print("=" * 60)
        print("FloodAir v2 — список блоков")
        print("=" * 60)
        print(f"  PlutoSDR: ip:{opts.pluto_ip}  freq:{opts.freq/1e6:.3f} MHz  "
              f"gain:{opts.gain}  rate:{opts.samp_rate/1e6:.1f} Msps")
        print(f"  Mode: {opts.mode}")
        print()
        print("  Джэммеры:")
        print(f"    0: Chirp     (complex)  min={opts.chirp_min/1e3:.0f} kHz  "
              f"max={opts.chirp_max/1e3:.0f} kHz  period={opts.chirp_period}s")
        print(f"    1: TDM       (complex)  freq='{opts.tdm_freq}'  period={opts.tdm_period}s")
        print(f"    2: BOC       (float)    a={opts.boc_a}  b={opts.boc_b}")
        print(f"    3: Aperiodic (int)      chipRate={opts.aperiodic_chip/1e6:.1f} MHz")
        print(f"    4: Noise     (complex)  type={opts.noise_type}")
        print()
        print("  Режимы:")
        print("    cycle  — циклическое переключение джэммеров")
        print("    noise  — только шум")
        print("    sweep  — шум + качание частоты")
        print("    pulse  — импульсный шум")
        print("    random — случайный джэммер")
        return

    print("=" * 60)
    print("FloodAir v2 — циклический джэммер под PlutoNano")
    print("=" * 60)
    print(f"  Pluto: {opts.pluto_ip}  freq={opts.freq/1e6:.3f} MHz  "
          f"gain={opts.gain}  rate={opts.samp_rate/1e6:.1f} Msps")
    print(f"  Mode: {opts.mode}")

    tb = floodair_v2(opts)

    def sig_handler(sig, frame):
        print("\nStopping...")
        tb.running = False
        tb.stop()
        tb.wait()
        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # Запуск режима
    if opts.mode == 'cycle':
        print("Cycle: Chirp -> TDM -> BOC -> Aperiodic -> Noise -> repeat")
        cycle_thread = threading.Thread(target=tb.cycle_loop, daemon=True)
    elif opts.mode == 'noise':
        print("Noise mode: только шум")
        cycle_thread = threading.Thread(target=tb.noise_loop, daemon=True)
    elif opts.mode == 'sweep':
        print(f"Sweep mode: {opts.freq/1e6:.0f} ± {opts.sweep_range/2e6:.0f} MHz")
        cycle_thread = threading.Thread(target=tb.sweep_loop, args=(opts,), daemon=True)
    elif opts.mode == 'pulse':
        print(f"Pulse mode: width={opts.pulse_width}s gap={opts.pulse_gap}s")
        cycle_thread = threading.Thread(target=tb.pulse_loop, args=(opts,), daemon=True)
    elif opts.mode == 'random':
        print("Random mode: случайный джэммер")
        cycle_thread = threading.Thread(target=tb.random_loop, daemon=True)

    cycle_thread.start()

    print("\nRunning. Press Ctrl+C to stop.\n")

    try:
        tb.start()
        while tb.running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        tb.running = False
        tb.stop()
        tb.wait()
        print("Done.")


if __name__ == '__main__':
    main()
