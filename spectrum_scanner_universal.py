#!/usr/bin/env python3
import numpy as np
import json
import os
import sys
import time
from datetime import datetime
from collections import defaultdict

# Попытаемся загрузить библиотеки
try:
    import adi
    PLUTO_AVAILABLE = True
except ImportError:
    PLUTO_AVAILABLE = False

try:
    from rtlsdr import RtlSdr
    RTL_AVAILABLE = True
except ImportError:
    RTL_AVAILABLE = False

try:
    import SoapySDR
    SOAPY_AVAILABLE = True
except ImportError:
    SOAPY_AVAILABLE = False

PROFILES_FILE = "scan_profiles.json"
FREQUENCIES_FILE = "frequencies.json"

def load_profiles():
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_profiles(profiles):
    with open(PROFILES_FILE, 'w') as f:
        json.dump(profiles, f, indent=2)

def load_frequencies():
    if os.path.exists(FREQUENCIES_FILE):
        with open(FREQUENCIES_FILE, 'r') as f:
            return json.load(f)
    return []

def save_frequencies(freqs):
    with open(FREQUENCIES_FILE, 'w') as f:
        json.dump(freqs, f, indent=2)

def create_default_profile():
    return {
        "ranges": [[100, 2.0]],
        "threshold": -40,
        "cycles": 1,
        "show_graph": True,
        "dwell_time": 2,
        "listen_time": 0,
        "filters": {
            "min_snr": 0,
            "min_power": -60,
            "signal_types": ["all"],
            "frequency_range": [0, 10000],
            "exclude_freqs": [],
            "min_stability_percent": 0
        }
    }

def classify_signal(freqs, power, peak_freq, peak_power):
    """Классифицировать сигнал"""
    peak_idx = np.argmin(np.abs(freqs - peak_freq))
    threshold = peak_power - 3
    
    left_idx = peak_idx
    while left_idx > 0 and power[left_idx] > threshold:
        left_idx -= 1
    
    right_idx = peak_idx
    while right_idx < len(power) - 1 and power[right_idx] > threshold:
        right_idx += 1
    
    bandwidth = freqs[right_idx] - freqs[left_idx]
    
    peak_region = power[max(0, left_idx):min(len(power), right_idx+1)]
    
    if len(peak_region) > 1:
        diff = np.diff(peak_region)
        sign_changes = np.sum(np.diff(np.sign(diff)) != 0)
    else:
        sign_changes = 0
    
    signal_power = peak_power
    noise_floor = np.median(power)
    snr = signal_power - noise_floor
    
    signal_type = "Unknown"
    
    if bandwidth < 0.025:
        signal_type = "FM"
    elif bandwidth < 0.15:
        signal_type = "Narrow Band"
    elif bandwidth < 0.3:
        signal_type = "WFM"
    elif bandwidth < 2:
        if sign_changes > 5:
            signal_type = "OFDM"
        else:
            signal_type = "Digital"
    else:
        signal_type = "Wideband"
    
    return {
        'type': signal_type,
        'bandwidth': bandwidth,
        'snr': snr,
        'details': f"BW: {bandwidth*1000:.1f} kHz"
    }

def find_peaks(freqs, power, threshold=-40, min_distance=10):
    """Найти пики в спектре"""
    peaks = []
    
    above_threshold = np.where(power > threshold)[0]
    
    if len(above_threshold) == 0:
        return peaks
    
    current_group = [above_threshold[0]]
    
    for i in range(1, len(above_threshold)):
        if above_threshold[i] - above_threshold[i-1] <= min_distance:
            current_group.append(above_threshold[i])
        else:
            max_idx = current_group[np.argmax(power[current_group])]
            peak_freq = freqs[max_idx]
            peak_power = power[max_idx]
            
            classification = classify_signal(freqs, power, peak_freq, peak_power)
            
            peaks.append({
                'freq': peak_freq,
                'power': peak_power,
                'classification': classification
            })
            current_group = [above_threshold[i]]
    
    if current_group:
        max_idx = current_group[np.argmax(power[current_group])]
        peak_freq = freqs[max_idx]
        peak_power = power[max_idx]
        classification = classify_signal(freqs, power, peak_freq, peak_power)
        
        peaks.append({
            'freq': peak_freq,
            'power': peak_power,
            'classification': classification
        })
    
    peaks.sort(key=lambda x: x['power'], reverse=True)
    return peaks[:20]

def should_add_signal(peak, filters):
    """Проверить должен ли сигнал быть добавлен"""
    reasons = []
    
    if peak['classification']['snr'] < filters['min_snr']:
        reasons.append(f"SNR {peak['classification']['snr']:.1f}dB < {filters['min_snr']}dB")
    
    if peak['power'] < filters['min_power']:
        reasons.append(f"Power {peak['power']:.1f}dB < {filters['min_power']}dB")
    
    freq_range = filters['frequency_range']
    if not (freq_range[0] <= peak['freq'] <= freq_range[1]):
        reasons.append(f"Freq out of range")
    
    if any(abs(peak['freq'] - excl) < 0.01 for excl in filters['exclude_freqs']):
        reasons.append(f"In blacklist")
    
    if filters['signal_types'] != ['all']:
        if peak['classification']['type'] not in filters['signal_types']:
            reasons.append(f"Type not allowed")
    
    return len(reasons) == 0, reasons

def print_spectrum_pixels(freqs, power, width=120, height=12):
    """ASCII график спектра"""
    if len(freqs) < 2:
        return
    
    power_norm = power - np.min(power)
    if np.max(power_norm) > 0:
        power_norm = power_norm / np.max(power_norm) * height
    
    step = max(1, len(freqs) // width)
    freqs_sparse = freqs[::step]
    power_sparse = power_norm[::step]
    
    print("╔" + "═" * width + "╗")
    for row in range(height, 0, -1):
        line_row = ""
        for p in power_sparse:
            if p >= row:
                line_row += "█"
            elif p >= row - 0.3:
                line_row += "▓"
            elif p >= row - 0.6:
                line_row += "▒"
            else:
                line_row += " "
        print(f"║{line_row}║")
    
    print("╚" + "═" * width + "╝")
    
    left_freq = f"{freqs[0]:.1f}"
    right_freq = f"{freqs[-1]:.1f}"
    spacing = " " * (width - len(left_freq) - len(right_freq) - 1)
    print(f" {left_freq}{spacing}{right_freq}\n")

def scan_with_rtlsdr(profile_name, profile):
    """Сканировать с RTL-SDR"""
    if not RTL_AVAILABLE:
        print("❌ rtl-sdr не установлен!")
        print("Установи: pip3 install pyrtlsdr")
        return []
    
    try:
        print(f"\n📡 Подключение к RTL-SDR...")
        sdr = RtlSdr()
        
        print(f"✓ RTL-SDR подключен")
        print(f"  Профиль: {profile_name}")
        print(f"  Диапазоны: {', '.join([f'{c:.0f}±{s/2:.1f}' for c, s in profile['ranges']])}")
        print()
        
        # RTL-SDR параметры
        sdr.sample_rate = int(2.4e6)  # RTL-SDR обычно 2.4 МГц
        sdr.gain = 'auto'
        
        signal_stability = defaultdict(lambda: {'count': 0, 'total': 0})
        all_peaks = defaultdict(dict)
        
        for cycle in range(profile['cycles']):
            if profile['cycles'] > 1:
                print(f"{'='*70}")
                print(f"  ЦИКЛ {cycle+1}/{profile['cycles']}")
                print(f"{'='*70}\n")
            
            for center, span in profile['ranges']:
                sdr.center_freq = int(center * 1e6)
                
                print(f"Сканирую {center:.1f}±{span/2:.1f} МГц...")
                
                # Захватываем
                samples = sdr.read_samples(int(2**14))
                
                # FFT
                fft = np.fft.fftshift(np.abs(np.fft.fft(samples)))
                fft_db = 20 * np.log10(fft / np.max(fft) + 1e-10)
                
                # Частоты
                freqs = np.fft.fftshift(np.fft.fftfreq(len(samples), 1/sdr.sample_rate))
                freqs_mhz = (freqs + sdr.center_freq) / 1e6
                
                # Пики
                peaks = find_peaks(freqs_mhz, fft_db, threshold=profile['threshold'])
                
                # График
                if profile['show_graph']:
                    print(f"Центр: {center:.1f} МГц")
                    print_spectrum_pixels(freqs_mhz, fft_db, width=120, height=10)
                
                # Применяем фильтры
                added = []
                skipped = []
                
                for peak in peaks:
                    freq_key = f"{peak['freq']:.2f}"
                    signal_stability[freq_key]['total'] += 1
                    
                    should_add, reasons = should_add_signal(peak, profile['filters'])
                    
                    if should_add:
                        signal_stability[freq_key]['count'] += 1
                        all_peaks[freq_key] = peak
                        added.append(peak)
                    else:
                        skipped.append((peak, reasons))
                
                # Вывод
                if added or skipped:
                    print("┌─────────────┬──────────┬──────────────┬─────────┬────────────┐")
                    print("│ Частота МГц │ Мощность │ Тип сигнала  │ SNR dB  │ Статус     │")
                    print("├─────────────┼──────────┼──────────────┼─────────┼────────────┤")
                    
                    for peak in added:
                        freq_str = f"{peak['freq']:.3f}".rjust(11)
                        power_str = f"{peak['power']:.1f}".rjust(8)
                        type_str = peak['classification']['type'].ljust(12)
                        snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                        print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │ ✓ ADDED    │")
                    
                    for peak, reasons in skipped:
                        freq_str = f"{peak['freq']:.3f}".rjust(11)
                        power_str = f"{peak['power']:.1f}".rjust(8)
                        type_str = peak['classification']['type'].ljust(12)
                        snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                        reason_str = reasons[0][:10].ljust(10)
                        print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │ ✗ {reason_str}│")
                    
                    print("└─────────────┴──────────┴──────────────┴─────────┴────────────┘\n")
                
                time.sleep(profile['dwell_time'])
        
        # Стабильность
        final_peaks = []
        for freq_key, peak in all_peaks.items():
            stability = (signal_stability[freq_key]['count'] / signal_stability[freq_key]['total'] * 100)
            
            if stability >= profile['filters']['min_stability_percent']:
                final_peaks.append(peak)
                print(f"✓ {freq_key} МГц: стабильность {stability:.0f}%")
            else:
                print(f"✗ {freq_key} МГц: стабильность {stability:.0f}%")
        
        sdr.close()
        return final_peaks
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return []

def scan_with_pluto(profile_name, profile):
    """Сканировать с Pluto (из исходного кода)"""
    if not PLUTO_AVAILABLE:
        print("❌ PyADI не установлен!")
        print("Установи: pip3 install pyadi-iio")
        return []
    
    try:
        print(f"\n📡 Подключение к Pluto...")
        sdr = adi.Pluto()
        
        print(f"✓ Pluto подключен")
        print(f"  Профиль: {profile_name}")
        print()
        
        sdr.sample_rate = int(2e6)
        sdr.rx_buffer_size = 2**14
        
        signal_stability = defaultdict(lambda: {'count': 0, 'total': 0})
        all_peaks = defaultdict(dict)
        
        for cycle in range(profile['cycles']):
            if profile['cycles'] > 1:
                print(f"{'='*70}")
                print(f"  ЦИКЛ {cycle+1}/{profile['cycles']}\n")
            
            for center, span in profile['ranges']:
                sdr.rx_lo = int(center * 1e6)
                
                print(f"Сканирую {center:.1f}±{span/2:.1f} МГц...")
                
                samples_all = []
                for i in range(2):
                    samples = sdr.rx()
                    samples_all.extend(samples)
                
                samples = np.array(samples_all)
                
                fft = np.fft.fftshift(np.abs(np.fft.fft(samples)))
                fft_db = 20 * np.log10(fft / np.max(fft) + 1e-10)
                
                freqs = np.fft.fftshift(np.fft.fftfreq(len(samples), 1/sdr.sample_rate))
                freqs_mhz = (freqs + sdr.rx_lo) / 1e6
                
                peaks = find_peaks(freqs_mhz, fft_db, threshold=profile['threshold'])
                
                if profile['show_graph']:
                    print(f"Центр: {center:.1f} МГц")
                    print_spectrum_pixels(freqs_mhz, fft_db, width=120, height=10)
                
                added = []
                skipped = []
                
                for peak in peaks:
                    freq_key = f"{peak['freq']:.2f}"
                    signal_stability[freq_key]['total'] += 1
                    
                    should_add, reasons = should_add_signal(peak, profile['filters'])
                    
                    if should_add:
                        signal_stability[freq_key]['count'] += 1
                        all_peaks[freq_key] = peak
                        added.append(peak)
                    else:
                        skipped.append((peak, reasons))
                
                if added or skipped:
                    print("┌─────────────┬──────────┬──────────────┬─────────┬────────────┐")
                    print("│ Частота МГц │ Мощность │ Тип сигнала  │ SNR dB  │ Статус     │")
                    print("├─────────────┼──────────┼──────────────┼─────────┼────────────┤")
                    
                    for peak in added:
                        freq_str = f"{peak['freq']:.3f}".rjust(11)
                        power_str = f"{peak['power']:.1f}".rjust(8)
                        type_str = peak['classification']['type'].ljust(12)
                        snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                        print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │ ✓ ADDED    │")
                    
                    for peak, reasons in skipped:
                        freq_str = f"{peak['freq']:.3f}".rjust(11)
                        power_str = f"{peak['power']:.1f}".rjust(8)
                        type_str = peak['classification']['type'].ljust(12)
                        snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                        reason_str = reasons[0][:10].ljust(10)
                        print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │ ✗ {reason_str}│")
                    
                    print("└─────────────┴──────────┴──────────────┴─────────┴────────────┘\n")
                
                time.sleep(profile['dwell_time'])
        
        final_peaks = []
        for freq_key, peak in all_peaks.items():
            stability = (signal_stability[freq_key]['count'] / signal_stability[freq_key]['total'] * 100)
            if stability >= profile['filters']['min_stability_percent']:
                final_peaks.append(peak)
                print(f"✓ {freq_key} МГц: стабильность {stability:.0f}%")
        
        return final_peaks
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return []

def create_profile_interactive():
    """Интерактивное создание профиля"""
    profile = create_default_profile()
    
    print("\n⚙️ Создание профиля")
    
    ranges_input = input("\nДиапазоны (center span, center span...) [100 2.0]: ").strip()
    if ranges_input:
        ranges = []
        for r in ranges_input.split(','):
            parts = r.strip().split()
            if len(parts) >= 2:
                ranges.append([float(parts[0]), float(parts[1])])
        profile['ranges'] = ranges
    
    profile['threshold'] = float(input("Порог (dB) [-40]: ").strip() or "-40")
    profile['cycles'] = int(input("Циклы [1]: ").strip() or "1")
    profile['show_graph'] = input("Графика? (y/n) [y]: ").strip().lower() != 'n'
    profile['dwell_time'] = float(input("Время между сканами (сек) [2]: ").strip() or "2")
    
    print("\n🔍 Фильтры:")
    profile['filters']['min_snr'] = float(input("Min SNR (dB) [0]: ").strip() or "0")
    profile['filters']['min_power'] = float(input("Min Power (dB) [-60]: ").strip() or "-60")
    
    freq_min = float(input("Диапазон (от) [0]: ").strip() or "0")
    freq_max = float(input("Диапазон (до) [10000]: ").strip() or "10000")
    profile['filters']['frequency_range'] = [freq_min, freq_max]
    
    types_input = input("Типы (FM,OFDM,Digital,WFM,all) [all]: ").strip() or "all"
    if types_input.lower() == 'all':
        profile['filters']['signal_types'] = ['all']
    else:
        profile['filters']['signal_types'] = [t.strip() for t in types_input.split(',')]
    
    exclude_input = input("Исключить частоты []: ").strip()
    if exclude_input:
        profile['filters']['exclude_freqs'] = [float(f.strip()) for f in exclude_input.split(',')]
    
    profile['filters']['min_stability_percent'] = float(input("Min стабильность (%) [0]: ").strip() or "0")
    
    return profile

def interactive_mode():
    """Интерактивный режим"""
    print("\n" + "="*70)
    print("  📡 Universal Spectrum Scanner v5.0")
    print("  RTL-SDR + Pluto + фильтры")
    print("="*70)
    
    profiles = load_profiles()
    freqs = load_frequencies()
    
    while True:
        print("\n📋 Команды:")
        print("  1 - Сканировать")
        print("  2 - Создать профиль")
        print("  3 - Редактировать профиль")
        print("  4 - Удалить профиль")
        print("  5 - Список профилей")
        print("  6 - Просмотр частот")
        print("  7 - Очистить")
        print("  q - Выход")
        
        cmd = input("\n> ").strip().lower()
        
        if cmd == 'q':
            break
        
        elif cmd == '1':
            if not profiles:
                print("❌ Нет профилей")
                continue
            
            print("\n📌 Профили:")
            for idx, name in enumerate(profiles.keys(), 1):
                print(f"  {idx}. {name}")
            
            try:
                idx = int(input("\nВыбор: ")) - 1
                profile_names = list(profiles.keys())
                if 0 <= idx < len(profile_names):
                    profile_name = profile_names[idx]
                    
                    print("\n🎙️ Выбери SDR:")
                    print("  1. RTL-SDR")
                    print("  2. Pluto")
                    
                    sdr_choice = input("\n> ").strip()
                    
                    if sdr_choice == '1':
                        peaks = scan_with_rtlsdr(profile_name, profiles[profile_name])
                    elif sdr_choice == '2':
                        peaks = scan_with_pluto(profile_name, profiles[profile_name])
                    else:
                        print("❌ Ошибка")
                        continue
                    
                    if peaks and input("\n+ Добавить? (y/n): ").lower() == 'y':
                        for peak in peaks:
                            freqs.append({
                                'frequency': peak['freq'],
                                'power': peak['power'],
                                'type': peak['classification']['type'],
                                'timestamp': datetime.now().isoformat()
                            })
                        save_frequencies(freqs)
                        print(f"✓ Добавлено {len(peaks)}")
            except ValueError:
                pass
        
        elif cmd == '2':
            name = input("Имя: ").strip()
            if name in profiles:
                print("❌ Существует")
                continue
            
            profile = create_profile_interactive()
            profiles[name] = profile
            save_profiles(profiles)
            print(f"✓ Создан '{name}'")
        
        elif cmd == '3':
            if not profiles:
                continue
            
            print("\nПрофили:")
            for idx, name in enumerate(profiles.keys(), 1):
                print(f"  {idx}. {name}")
            
            try:
                idx = int(input("Выбор: ")) - 1
                profile_names = list(profiles.keys())
                if 0 <= idx < len(profile_names):
                    profile_name = profile_names[idx]
                    profile = create_profile_interactive()
                    profiles[profile_name] = profile
                    save_profiles(profiles)
                    print(f"✓ Обновлен")
            except ValueError:
                pass
        
        elif cmd == '4':
            if not profiles:
                continue
            
            print("\nПрофили:")
            for idx, name in enumerate(profiles.keys(), 1):
                print(f"  {idx}. {name}")
            
            try:
                idx = int(input("Выбор: ")) - 1
                profile_names = list(profiles.keys())
                if 0 <= idx < len(profile_names):
                    del profiles[profile_names[idx]]
                    save_profiles(profiles)
                    print("✓ Удален")
            except ValueError:
                pass
        
        elif cmd == '5':
            if not profiles:
                print("Нет")
            else:
                for name, prof in profiles.items():
                    print(f"\n📍 {name}")
        
        elif cmd == '6':
            if not freqs:
                print("Нет")
            else:
                for f in sorted(freqs, key=lambda x: x['frequency']):
                    print(f"  {f['frequency']:.3f} МГц - {f.get('type', '-')}")
        
        elif cmd == '7':
            if freqs and input("Очистить? (y/n): ").lower() == 'y':
                freqs = []
                save_frequencies(freqs)
                print("✓")

if __name__ == '__main__':
    try:
        interactive_mode()
    except KeyboardInterrupt:
        print("\n👋")
