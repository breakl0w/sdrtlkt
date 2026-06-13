#!/usr/bin/env python3
"""
WiFi Jammer for AntSDR E200 / PlutoSDR / ADALM-PLUTO (IIO).
Оптимизирован для глушения WiFi 2.4 ГГц.
Режимы: constant, sweep, random hop, full band, pulse.
Типы сигнала: sine, qpsk, noise, bpsk, 8psk, ook, fsk.

Примеры:
  sudo python3 wifi_jammer_iio.py -c 6
  sudo python3 wifi_jammer_iio.py -c 1-13 -m 2 -w 3 -g 89
  sudo python3 wifi_jammer_iio.py -c all -m 4 -w 3 -g 89
"""

import argparse
import sys
import time
import random
import math
import threading
import struct
import ctypes

try:
    import iio
except ImportError:
    print("[-] iio not installed. Install: pip install pylibiio")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("[-] numpy not installed. Install: pip install numpy")
    sys.exit(1)

# WiFi channels (2.4 GHz)
WIFI_CHANNELS = {
    1: 2412e6, 2: 2417e6, 3: 2422e6, 4: 2427e6,
    5: 2432e6, 6: 2437e6, 7: 2442e6, 8: 2447e6,
    9: 2452e6, 10: 2457e6, 11: 2462e6, 12: 2467e6, 13: 2472e6
}

# Waveform types
WAVEFORM_TYPES = {
    0: "sine",
    1: "qpsk",
    2: "bpsk",
    3: "noise",
    4: "8psk",
    5: "ook",
    6: "fsk"
}


def parse_channels(ch_str):
    """Parse channel string: '6', '1-13', '1,6,11', 'all'"""
    if ch_str.lower() == 'all':
        return list(WIFI_CHANNELS.keys())
    if '-' in ch_str:
        parts = ch_str.split('-')
        return list(range(int(parts[0]), int(parts[1]) + 1))
    if ',' in ch_str:
        return [int(c.strip()) for c in ch_str.split(',')]
    return [int(ch_str)]


def generate_samples(waveform_type, num_samples, sample_rate, freq=None):
    """Generate baseband samples for given waveform type."""
    if waveform_type == 0:  # sine
        t = np.arange(num_samples, dtype=np.float64) / sample_rate
        samples = np.exp(2j * np.pi * 1e6 * t)
    elif waveform_type == 1:  # qpsk
        symbols = np.array([1+1j, 1-1j, -1+1j, -1-1j], dtype=np.complex64)
        indices = np.arange(num_samples) % 4
        samples = symbols[indices]
    elif waveform_type == 2:  # bpsk
        samples = np.where(np.arange(num_samples) % 2 == 0, 1+0j, -1+0j).astype(np.complex64)
    elif waveform_type == 3:  # noise
        samples = (np.random.randn(num_samples) + 1j * np.random.randn(num_samples)) * 0.7
        samples = samples.astype(np.complex64)
    elif waveform_type == 4:  # 8psk
        angles = np.arange(num_samples) * np.pi / 4
        samples = np.cos(angles) + 1j * np.sin(angles)
        samples = samples.astype(np.complex64)
    elif waveform_type == 5:  # ook
        samples = np.where((np.arange(num_samples) // 100) % 2 == 0, 1+0j, 0+0j).astype(np.complex64)
    elif waveform_type == 6:  # fsk
        t = np.arange(num_samples, dtype=np.float64) / sample_rate
        freq_dev = np.where((t * 1000).astype(int) % 2 == 0, 500e3, -500e3)
        samples = np.exp(2j * np.pi * freq_dev * t)
        samples = samples.astype(np.complex64)
    else:
        samples = np.zeros(num_samples, dtype=np.complex64)
    
    # Normalize
    max_val = np.max(np.abs(samples)) or 1.0
    return samples / max_val


class WiFiJammerIIO:
    def __init__(self, args):
        self.args = args
        self.running = False
        self.ctx = None
        self.dev = None
        self.tx_chn = None
        self.tx_buf = None
        
        # Parse channels
        self.channels = parse_channels(args.channels)
        self.frequencies = [WIFI_CHANNELS[ch] for ch in self.channels]
        
        print(f"[*] WiFi Jammer for IIO (AntSDR/PlutoSDR)")
        print(f"[*] Channels: {self.channels}")
        print(f"[*] Frequencies: {[f/1e6:.1f for f in self.frequencies]} MHz")
        print(f"[*] Mode: {args.mode} ({['constant','sweep','random_hop','full_band','pulse'][args.mode]})")
        print(f"[*] Waveform: {args.waveform} ({WAVEFORM_TYPES.get(args.waveform, 'unknown')})")
        print(f"[*] Gain: {args.gain} dB")
        print(f"[*] Sample rate: {args.sample_rate/1e6:.1f} MHz")
        print(f"[*] Bandwidth: {args.bandwidth/1e6:.1f} MHz")
        print(f"[*] Pulse width: {args.pulse_width}s, gap: {args.pulse_gap}s")
        print()
    
    def init_iio(self):
        """Initialize IIO device."""
        print("[*] Initializing IIO device...")
        
        # Try to find device
        try:
            self.ctx = iio.Context()
        except Exception as e:
            print(f"[-] Failed to create IIO context: {e}")
            print("    Make sure AntSDR/PlutoSDR is connected via USB")
            sys.exit(1)
        
        # Find TX device
        devices = [d.name for d in self.ctx.devices]
        print(f"[*] Available devices: {devices}")
        
        # Try to find the TX device
        tx_dev_name = None
        for name in ['cf-ad9361-dds-core-lpc', 'cf-ad9361-lpc', 'ad9361-phy']:
            if name in devices:
                tx_dev_name = name
                break
        
        if not tx_dev_name:
            # Try to find any device with TX channels
            for d in self.ctx.devices:
                if d.name and 'ad9361' in d.name.lower():
                    tx_dev_name = d.name
                    break
        
        if not tx_dev_name:
            print(f"[-] No AD9361 device found. Devices: {devices}")
            sys.exit(1)
        
        print(f"[*] Using device: {tx_dev_name}")
        self.dev = self.ctx.find_device(tx_dev_name)
        
        # Find TX channel (voltage0)
        self.tx_chn = None
        for chn in self.dev.channels:
            if chn.id == 'voltage0' and chn.output:
                self.tx_chn = chn
                break
        
        if not self.tx_chn:
            print("[-] No TX channel found")
            sys.exit(1)
        
        # Enable channel
        self.tx_chn.enabled = True
        
        # Set sample rate
        try:
            phy_dev = self.ctx.find_device('ad9361-phy')
            if phy_dev:
                phy_dev.attrs['out_voltage_sampling_frequency'].value = str(int(self.args.sample_rate))
                print(f"[*] Set sample rate to {self.args.sample_rate/1e6:.1f} MHz")
        except Exception as e:
            print(f"[*] Could not set sample rate via phy: {e}")
        
        # Set bandwidth
        try:
            if phy_dev:
                phy_dev.attrs['out_voltage_rf_bandwidth'].value = str(int(self.args.bandwidth))
                print(f"[*] Set bandwidth to {self.args.bandwidth/1e6:.1f} MHz")
        except Exception as e:
            print(f"[*] Could not set bandwidth: {e}")
        
        # Set gain
        try:
            if phy_dev:
                phy_dev.attrs['out_voltage_hardwaregain'].value = str(self.args.gain)
                print(f"[*] Set gain to {self.args.gain} dB")
        except Exception as e:
            print(f"[*] Could not set gain: {e}")
        
        print()
    
    def set_frequency(self, freq):
        """Set TX frequency."""
        try:
            phy_dev = self.ctx.find_device('ad9361-phy')
            if phy_dev:
                phy_dev.attrs['out_voltage_lo_frequency'].value = str(int(freq))
        except Exception as e:
            print(f"[-] Failed to set frequency: {e}")
    
    def transmit_samples(self, samples):
        """Transmit samples via IIO buffer."""
        if self.tx_buf:
            del self.tx_buf
        
        # Convert complex64 to interleaved int16
        samples_scaled = samples * 2047  # Scale for 12-bit DAC
        interleaved = np.empty(len(samples) * 2, dtype=np.int16)
        interleaved[0::2] = np.real(samples_scaled).astype(np.int16)
        interleaved[1::2] = np.imag(samples_scaled).astype(np.int16)
        
        # Create buffer and push
        buf_size = len(interleaved)
        self.tx_buf = iio.Buffer(self.dev, buf_size, False)
        self.tx_buf.write(interleaved.tobytes())
        self.tx_buf.push()
    
    def jam_constant(self):
        """Constant jamming on single frequency."""
        freq = self.frequencies[0]
        print(f"[*] Constant jamming on {freq/1e6:.1f} MHz")
        self.set_frequency(freq)
        time.sleep(0.01)
        
        num_samples = int(self.args.sample_rate * 0.05)
        samples = generate_samples(self.args.waveform, num_samples, self.args.sample_rate, freq)
        
        while self.running:
            self.transmit_samples(samples)
    
    def jam_sweep(self):
        """Sweep through all frequencies."""
        print(f"[*] Sweep jamming")
        
        while self.running:
            for freq in self.frequencies:
                if not self.running:
                    break
                
                self.set_frequency(freq)
                time.sleep(self.args.tune_delay)
                
                num_samples = int(self.args.sample_rate * 0.05)
                samples = generate_samples(self.args.waveform, num_samples, self.args.sample_rate, freq)
                self.transmit_samples(samples)
    
    def jam_random_hop(self):
        """Random frequency hopping."""
        print(f"[*] Random hop jamming")
        
        while self.running:
            freq = random.choice(self.frequencies)
            self.set_frequency(freq)
            time.sleep(self.args.tune_delay)
            
            num_samples = int(self.args.sample_rate * 0.05)
            samples = generate_samples(self.args.waveform, num_samples, self.args.sample_rate, freq)
            self.transmit_samples(samples)
    
    def jam_full_band(self):
        """Full band jamming (center frequency with wide bandwidth)."""
        center_freq = 2450e6
        print(f"[*] Full band jamming at {center_freq/1e6:.1f} MHz")
        self.set_frequency(center_freq)
        time.sleep(0.01)
        
        num_samples = int(self.args.sample_rate * 0.05)
        samples = generate_samples(self.args.waveform, num_samples, self.args.sample_rate, center_freq)
        
        while self.running:
            self.transmit_samples(samples)
    
    def jam_pulse(self):
        """Pulse jamming — bursts with gaps."""
        print(f"[*] Pulse jamming")
        
        while self.running:
            for freq in self.frequencies:
                if not self.running:
                    break
                
                self.set_frequency(freq)
                time.sleep(self.args.tune_delay)
                
                # Pulse
                num_samples = int(self.args.sample_rate * self.args.pulse_width)
                samples = generate_samples(self.args.waveform, num_samples, self.args.sample_rate, freq)
                self.transmit_samples(samples)
                
                # Gap
                time.sleep(self.args.pulse_gap)
    
    def start(self):
        """Start jamming."""
        self.running = True
        self.init_iio()
        
        modes = {
            0: self.jam_constant,
            1: self.jam_sweep,
            2: self.jam_random_hop,
            3: self.jam_full_band,
            4: self.jam_pulse
        }
        
        jammer_thread = threading.Thread(target=modes[self.args.mode])
        jammer_thread.daemon = True
        jammer_thread.start()
        
        print("[*] Jamming started. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[*] Stopping...")
            self.running = False
            jammer_thread.join(timeout=2)
        
        self.cleanup()
    
    def cleanup(self):
        """Cleanup IIO."""
        if self.tx_buf:
            del self.tx_buf
        if self.ctx:
            del self.ctx
        print("[*] Done.")


def main():
    parser = argparse.ArgumentParser(
        description="WiFi Jammer for AntSDR E200 / PlutoSDR (IIO)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s -c 6                          # Jam channel 6
  %(prog)s -c 1-13 -m 2 -w 3 -g 89       # Sweep all channels with noise
  %(prog)s -c 1,6,11 -m 3 -w 3 -g 89     # Random hop on 1,6,11
  %(prog)s -c all -m 4 -w 3 -g 89        # Full band noise
  %(prog)s -c 6 -m 5 -w 3 --pulse-width 0.1 --pulse-gap 0.05  # Pulse
        """
    )
    
    parser.add_argument('-c', '--channels', default='6',
                        help='Channels: "6", "1-13", "1,6,11", "all" (default: 6)')
    parser.add_argument('-m', '--mode', type=int, default=0, choices=[0, 1, 2, 3, 4],
                        help='Mode: 0=constant, 1=sweep, 2=random_hop, 3=full_band, 4=pulse (default: 0)')
    parser.add_argument('-w', '--waveform', type=int, default=3, choices=[0, 1, 2, 3, 4, 5, 6],
                        help='Waveform: 0=sine, 1=qpsk, 2=bpsk, 3=noise, 4=8psk, 5=ook, 6=fsk (default: 3)')
    parser.add_argument('-g', '--gain', type=float, default=80,
                        help='TX gain in dB (default: 80)')
    parser.add_argument('-r', '--sample-rate', type=float, default=20e6,
                        help='Sample rate in Hz (default: 20e6)')
    parser.add_argument('-b', '--bandwidth', type=float, default=20e6,
                        help='Bandwidth in Hz (default: 20e6)')
    parser.add_argument('-t', '--tune-delay', type=float, default=0.001,
                        help='Tune delay in seconds (default: 0.001)')
    parser.add_argument('--pulse-width', type=float, default=0.1,
                        help='Pulse width in seconds (default: 0.1)')
    parser.add_argument('--pulse-gap', type=float, default=0.05,
                        help='Pulse gap in seconds (default: 0.05)')
    
    args = parser.parse_args()
    
    jammer = WiFiJammerIIO(args)
    jammer.start()


if __name__ == '__main__':
    main()
