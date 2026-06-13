#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# floodair_uhd_v2.py — циклический джеммер на gr-jammingSource через UHD
# Выход: ANTSDR E200 в UHD-режиме (или любой USRP B2xx). addr=192.168.1.10
# Джеммеры: Chirp -> TDM -> BOC (Aperiodic выкинут — нет в jammingSource)
import sys, time, threading, signal, argparse
from gnuradio import gr, blocks, uhd
from gnuradio import jammingSource

# EARFCN (LTE DL) -> center freq Hz  [3GPP TS36.101]
_EUTRA=[(0,599,2110.0,0),(600,1199,1930.0,600),(1200,1949,1805.0,1200),(1950,2399,2110.0,1950),
        (2400,2649,869.0,2400),(2750,3449,2620.0,2750),(3450,3799,925.0,3450),
        (6150,6449,791.0,6150),(9210,9659,2350.0,9210),(37750,38249,2570.0,37750)]
def earfcn_to_hz(e):
    for lo,hi,fdl,noff in _EUTRA:
        if lo<=e<=hi: return (fdl+0.1*(e-noff))*1e6
    return None


class floodair_uhd(gr.top_block):
    def __init__(self, opts):
        gr.top_block.__init__(self, "FloodAir UHD v2")
        self.samp_rate = int(opts.samp_rate)
        self.freq = opts.freq
        self.gain = opts.gain
        self.cycle_time = opts.cycle_time

        # --- джеммеры (только Chirp, TDM, BOC) ---
        self.jammer_chirp = jammingSource.Chirp(samp_rate=float(self.samp_rate),
            min_freq=opts.chirp_min, max_freq=opts.chirp_max, period=opts.chirp_period)
        self.jammer_tdm = jammingSource.TDMSingle(float(self.samp_rate), opts.tdm_freq, opts.tdm_period)
        self.jammer_boc = jammingSource.BOC(a=opts.boc_a, b=opts.boc_b, sampling_freq=float(self.samp_rate))

        # --- гейты ---
        self.gate_chirp = blocks.multiply_const_vcc([0.0])
        self.gate_tdm = blocks.multiply_const_vcc([0.0])
        self.gate_boc = blocks.multiply_const_vff([0.0])
        self.f2c_boc = blocks.float_to_complex(1)
        self.const_zero_boc = blocks.null_source(gr.sizeof_float)
        self.add = blocks.add_cc(1)

        # --- UHD sink (ANTSDR UHD / B2xx) ---
        self.usrp = uhd.usrp_sink(opts.uhd_args, uhd.stream_args(cpu_format="fc32", channels=[0]))
        self.usrp.set_samp_rate(self.samp_rate)
        self.usrp.set_center_freq(self.freq, 0)
        self.usrp.set_gain(self.gain, 0)          # UHD TX gain в дБ
        try:
            self.usrp.set_antenna("TX/RX", 0)
            self.usrp.set_bandwidth(self.samp_rate, 0)
        except Exception:
            pass

        # --- соединения ---
        self.connect(self.jammer_chirp, self.gate_chirp, (self.add, 0))
        self.connect(self.jammer_tdm, self.gate_tdm, (self.add, 1))
        self.connect(self.jammer_boc, self.gate_boc, (self.f2c_boc, 0))
        self.connect(self.const_zero_boc, (self.f2c_boc, 1))
        self.connect((self.f2c_boc, 0), (self.add, 2))
        self.connect(self.add, self.usrp)         # без throttle: UHD сам тактует

        self.running = True
        self.jammer_names = ['Chirp', 'TDM', 'BOC']
        self.gates = [self.gate_chirp, self.gate_tdm, self.gate_boc]
        self.jammers = [self.jammer_chirp, self.jammer_tdm, self.jammer_boc]

    def set_active_jammer(self, idx):
        for i, g in enumerate(self.gates):
            g.set_k([1.0 if i == idx else 0.0])
        print(f"  -> Active: {self.jammer_names[idx]}")

    def cycle_loop(self):
        idx = 0
        while self.running:
            self.set_active_jammer(idx)
            time.sleep(self.cycle_time)
            idx = (idx + 1) % len(self.gates)

    def stop(self):
        self.running = False
        super().stop()


def parse_args():
    p = argparse.ArgumentParser(description='FloodAir UHD v2 — джеммер через UHD (ANTSDR E200 UHD / USRP B2xx)',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--earfcn', type=int, default=None, help='LTE DL EARFCN -> авто-частота')
    p.add_argument('--freq-mhz', type=float, default=None, help='частота в МГц (напр. 2638.8)')
    p.add_argument('--freq', type=float, default=1842.6e6, help='Несущая, Гц (1842.6e6 = DCS1800 ARFCN871 DL)')
    p.add_argument('--samp-rate', type=float, default=2e6, help='Частота дискретизации')
    p.add_argument('--gain', type=float, default=70.0, help='UHD TX gain, дБ (0..89.8)')
    p.add_argument('--uhd-args', type=str, default='addr=192.168.1.10', help='UHD device args (БЕЗ type=b200 — тип antsdr = ant)')
    p.add_argument('--cycle-time', type=float, default=1.0, help='Время на джеммер, сек')
    p.add_argument('--mode', type=str, default='cycle', choices=['cycle','chirp','tdm','boc'],
                   help='Режим: cycle (все по очереди) или один джеммер')
    p.add_argument('--list', action='store_true', help='Показать конфиг и список джеммеров')
    p.add_argument('--chirp-min', type=float, default=-1e6, help='Chirp min_freq, Гц')
    p.add_argument('--chirp-max', type=float, default=1e6, help='Chirp max_freq, Гц')
    p.add_argument('--chirp-period', type=float, default=0.5, help='Chirp period, сек')
    p.add_argument('--boc-a', type=int, default=1, help='BOC a')
    p.add_argument('--boc-b', type=int, default=1, help='BOC b')
    p.add_argument('--tdm-freq', type=str, default='1000', help='TDMSingle частота (строка)')
    p.add_argument('--tdm-period', type=float, default=0.5, help='TDMSingle period, сек')
    return p.parse_args()


def main():
    opts = parse_args()
    if opts.earfcn is not None:
        f=earfcn_to_hz(opts.earfcn)
        if f is None:
            print('Unknown EARFCN', opts.earfcn); sys.exit(1)
        opts.freq=f; print('EARFCN %d -> %.1f MHz'%(opts.earfcn,f/1e6))
    elif opts.freq_mhz is not None:
        opts.freq=opts.freq_mhz*1e6
    if opts.list:
        print(f"UHD: {opts.uhd_args}  freq={opts.freq/1e6:.3f} MHz  gain={opts.gain} dB  rate={opts.samp_rate/1e6:.1f} Msps")
        print("Джеммеры: Chirp, TDM, BOC")
        print("Режимы: --mode cycle|chirp|tdm|boc")
        return
    print("=" * 60)
    print("FloodAir UHD v2 — джеммер через ANTSDR (UHD)")
    print("=" * 60)
    print(f"  UHD: {opts.uhd_args}  freq={opts.freq/1e6:.3f} MHz  gain={opts.gain} dB  rate={opts.samp_rate/1e6:.1f} Msps")
    print(f"  Mode: {opts.mode}")
    tb = floodair_uhd(opts)

    def sig_handler(sig, frame):
        print("\nStopping..."); tb.running = False; tb.stop(); tb.wait(); sys.exit(0)
    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # Если выбран конкретный джеммер — сразу ставим его, не циклируем
    mode_map = {'chirp': 0, 'tdm': 1, 'boc': 2}
    if opts.mode != 'cycle':
        idx = mode_map[opts.mode]
        tb.set_active_jammer(idx)
        print(f"\nRunning {opts.mode} only. Ctrl+C to stop.\n")
    else:
        threading.Thread(target=tb.cycle_loop, daemon=True).start()
        print("\nRunning. Ctrl+C to stop. Cycle: Chirp -> TDM -> BOC\n")

    try:
        tb.start()
        while tb.running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        tb.running = False; tb.stop(); tb.wait(); print("Done.")


if __name__ == '__main__':
    main()
