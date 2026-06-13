#!/usr/bin/env python3
"""
Spectrum Scanner - сканирует диапазон, находит активные частоты
Сохраняет карту сигналов для дальнейшего анализа
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import json
import os
from rtlsdr import RtlSdr
import time

class SpectrumScanner:
    def __init__(self, start_freq, stop_freq, step=100e3, sample_rate=2.4e6, gain=40):
        """
        start_freq: начальная частота (Hz)
        stop_freq: конечная частота (Hz)
        step: шаг сканирования (Hz)
        """
        self.start_freq = start_freq
        self.stop_freq = stop_freq
        self.step = step
        self.sample_rate = sample_rate
        self.gain = gain
        
        # Результаты
        self.freq_map = {}
        self.active_freqs = []
        
        # SDR
        self.sdr = None
        
    def init_sdr(self):
        """Инициализация RTL-SDR"""
        try:
            self.sdr = RtlSdr()
            self.sdr.sample_rate = self.sample_rate
            self.sdr.gain = self.gain
            print(f"[+] RTL-SDR initialized")
            print(f"    Sample rate: {self.sample_rate/1e6:.1f} MHz")
            print(f"    Gain: {self.gain} dB")
            return True
        except Exception as e:
            print(f"[!] Failed to init SDR: {e}")
            return False
    
    def measure_power(self, freq, num_samples=256*1024):
        """Измерить мощность на частоте"""
        try:
            self.sdr.center_freq = freq
            time.sleep(0.01)  # Даём SDR настроиться
            
            samples = self.sdr.read_samples(num_samples)
            
            # FFT для определения пиковой мощности
            fft = np.fft.fft(samples)
            fft_shift = np.fft.fftshift(fft)
            power_db = 20 * np.log10(np.abs(fft_shift) + 1e-10)
            
            # Средняя и пиковая мощность
            avg_power = np.mean(power_db)
            peak_power = np.max(power_db)
            
            return avg_power, peak_power
            
        except Exception as e:
            print(f"[!] Error measuring {freq/1e6:.3f} MHz: {e}")
            return -100, -100
    
    def scan(self, threshold=-60):
        """
        Сканировать диапазон
        threshold: порог обнаружения сигнала (dBFS)
        """
        if not self.init_sdr():
            return
        
        print(f"\n{'='*70}")
        print(f"[*] SPECTRUM SCAN")
        print(f"{'='*70}")
        print(f"    Range: {self.start_freq/1e6:.3f} - {self.stop_freq/1e6:.3f} MHz")
        print(f"    Step: {self.step/1e3:.1f} kHz")
        print(f"    Threshold: {threshold} dBFS")
        
        freqs = np.arange(self.start_freq, self.stop_freq, self.step)
        total = len(freqs)
        
        print(f"    Total steps: {total}")
        print(f"\n[*] Scanning...")
        
        start_time = time.time()
        
        for i, freq in enumerate(freqs):
            # Progress bar
            progress = (i + 1) / total * 100
            print(f"\r    Progress: [{i+1}/{total}] {progress:.1f}% | {freq/1e6:.3f} MHz", end='')
            
            # Измеряем мощность
            avg_power, peak_power = self.measure_power(freq)
            
            # Сохраняем результат
            self.freq_map[freq] = {
                'avg_power': avg_power,
                'peak_power': peak_power,
                'active': peak_power > threshold
            }
            
            # Если активна - добавляем в список
            if peak_power > threshold:
                self.active_freqs.append({
                    'frequency': freq,
                    'avg_power': avg_power,
                    'peak_power': peak_power
                })
        
        print(f"\n\n[+] Scan completed in {time.time() - start_time:.1f} seconds")
        print(f"[+] Found {len(self.active_freqs)} active frequencies")
        
        self.sdr.close()
    
    def print_results(self):
        """Вывести найденные частоты"""
        if not self.active_freqs:
            print("[!] No active frequencies found")
            return
        
        print(f"\n{'='*70}")
        print(f"[*] ACTIVE FREQUENCIES")
        print(f"{'='*70}")
        print(f"{'Frequency (MHz)':<20} {'Avg Power (dB)':<20} {'Peak Power (dB)':<20}")
        print(f"{'-'*70}")
        
        # Сортируем по пиковой мощности
        sorted_freqs = sorted(self.active_freqs, key=lambda x: x['peak_power'], reverse=True)
        
        for item in sorted_freqs:
            freq_mhz = item['frequency'] / 1e6
            avg = item['avg_power']
            peak = item['peak_power']
            print(f"{freq_mhz:<20.4f} {avg:<20.2f} {peak:<20.2f}")
    
    def save_results(self, output_dir='./scan_results'):
        """Сохранить результаты"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # JSON с полными данными
        json_file = f"{output_dir}/scan_{timestamp}.json"
        data = {
            'scan_info': {
                'start_freq': self.start_freq,
                'stop_freq': self.stop_freq,
                'step': self.step,
                'timestamp': datetime.now().isoformat()
            },
            'active_frequencies': self.active_freqs,
            'full_map': {str(int(k)): v for k, v in self.freq_map.items()}
        }
        
        with open(json_file, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[+] Results saved: {json_file}")
        
        # График спектра
        self.plot_spectrum(f"{output_dir}/spectrum_{timestamp}.png")
        
        # Текстовый список активных частот
        txt_file = f"{output_dir}/active_freqs_{timestamp}.txt"
        with open(txt_file, 'w') as f:
            f.write(f"Spectrum Scan Results\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Range: {self.start_freq/1e6:.3f} - {self.stop_freq/1e6:.3f} MHz\n\n")
            f.write(f"Active Frequencies:\n")
            f.write(f"{'-'*60}\n")
            
            for item in sorted(self.active_freqs, key=lambda x: x['peak_power'], reverse=True):
                f.write(f"{item['frequency']/1e6:.4f} MHz - Peak: {item['peak_power']:.2f} dB\n")
        
        print(f"[+] Active frequencies list: {txt_file}")
    
    def plot_spectrum(self, filename):
        """Построить график спектра"""
        freqs = np.array(list(self.freq_map.keys())) / 1e6  # MHz
        powers = np.array([v['peak_power'] for v in self.freq_map.values()])
        
        plt.figure(figsize=(14, 6))
        plt.plot(freqs, powers, linewidth=0.5, color='cyan')
        plt.fill_between(freqs, powers, -100, alpha=0.3, color='blue')
        
        # Отмечаем активные частоты
        if self.active_freqs:
            active_f = [x['frequency']/1e6 for x in self.active_freqs]
            active_p = [x['peak_power'] for x in self.active_freqs]
            plt.scatter(active_f, active_p, color='red', s=50, zorder=5, label='Active')
        
        plt.xlabel('Frequency (MHz)', fontsize=12)
        plt.ylabel('Power (dBFS)', fontsize=12)
        plt.title(f'Spectrum Scan: {self.start_freq/1e6:.1f} - {self.stop_freq/1e6:.1f} MHz', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"[+] Spectrum plot saved: {filename}")

# ==================== ПРЕДУСТАНОВЛЕННЫЕ ДИАПАЗОНЫ ====================
PRESETS = {
    'vhf_police': {
        'start': 146e6,
        'stop': 174e6,
        'step': 12.5e3,
        'name': 'VHF Police/EMS'
    },
    'uhf_police': {
        'start': 450e6,
        'stop': 470e6,
        'step': 12.5e3,
        'name': 'UHF Police/EMS'
    },
    'aviation': {
        'start': 118e6,
        'stop': 137e6,
        'step': 25e3,
        'name': 'Aviation'
    },
    'pmr': {
        'start': 446e6,
        'stop': 446.2e6,
        'step': 6.25e3,
        'name': 'PMR446'
    },
    'ism_433': {
        'start': 433e6,
        'stop': 434.8e6,
        'step': 10e3,
        'name': 'ISM 433 MHz'
    },
    'full_scan': {
        'start': 24e6,
        'stop': 1766e6,
        'step': 1e6,
        'name': 'Full RTL-SDR Range (wide step)'
    }
}

# ==================== MAIN ====================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='RF Spectrum Scanner')
    parser.add_argument('--start', type=float, help='Start frequency (MHz)')
    parser.add_argument('--stop', type=float, help='Stop frequency (MHz)')
    parser.add_argument('--step', type=float, default=100, help='Step size (kHz)')
    parser.add_argument('--threshold', type=float, default=-60, help='Detection threshold (dBFS)')
    parser.add_argument('--preset', choices=list(PRESETS.keys()), help='Use preset range')
    parser.add_argument('--gain', type=float, default=40, help='SDR gain (dB)')
    parser.add_argument('--output', default='./scan_results', help='Output directory')
    
    args = parser.parse_args()
    
    # Используем preset или custom range
    if args.preset:
        preset = PRESETS[args.preset]
        print(f"[*] Using preset: {preset['name']}")
        start_freq = preset['start']
        stop_freq = preset['stop']
        step = preset['step']
    elif args.start and args.stop:
        start_freq = args.start * 1e6
        stop_freq = args.stop * 1e6
        step = args.step * 1e3
    else:
        print("[!] Either use --preset or specify --start and --stop")
        parser.print_help()
        exit(1)
    
    # Создаём сканер
    scanner = SpectrumScanner(
        start_freq=start_freq,
        stop_freq=stop_freq,
        step=step,
        gain=args.gain
    )
    
    # Сканируем
    scanner.scan(threshold=args.threshold)
    
    # Выводим результаты
    scanner.print_results()
    
    # Сохраняем
    scanner.save_results(output_dir=args.output)
    
    print(f"\n[*] Done! Check {args.output}/ for results")
