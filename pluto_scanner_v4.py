#!/usr/bin/env python3
import adi
import numpy as np
import json
import os
import sys
import time
from datetime import datetime
from collections import defaultdict

FREQUENCIES_FILE = "frequencies.json"
PROFILES_FILE = "profiles.json"

DEFAULT_PROFILES = {
    "fast": {
        "name": "Быстрое сканирование",
        "ranges": [[100, 2.0]],
        "threshold": -40,
        "cycles": 1,
        "show_graph": False,
        "listen_time": 0,
        "dwell_time": 1
    },
    "normal": {
        "name": "Нормальное сканирование",
        "ranges": [[100, 2.0], [145, 3.0]],
        "threshold": -40,
        "cycles": 1,
        "show_graph": True,
        "listen_time": 0,
        "dwell_time": 2
    },
    "careful": {
        "name": "Осторожное (со слушанием)",
        "ranges": [[100, 2.0]],
        "threshold": -40,
        "cycles": 1,
        "show_graph": True,
        "listen_time": 5,
        "dwell_time": 2
    }
}

def load_profiles():
    """Загрузить профили"""
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, 'r') as f:
            return json.load(f)
    return DEFAULT_PROFILES.copy()

def save_profiles(profiles):
    """Сохранить профили"""
    with open(PROFILES_FILE, 'w') as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)

def load_frequencies():
    """Загрузить сохраненные частоты"""
    if os.path.exists(FREQUENCIES_FILE):
        with open(FREQUENCIES_FILE, 'r') as f:
            return json.load(f)
    return []

def save_frequencies(freqs):
    """Сохранить частоты"""
    with open(FREQUENCIES_FILE, 'w') as f:
        json.dump(freqs, f, indent=2)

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
    details = ""
    
    if bandwidth < 0.025:
        signal_type = "📻 FM"
        details = f"{bandwidth*1000:.0f} kHz"
    elif bandwidth < 0.15:
        signal_type = "📞 NB"
        details = f"{bandwidth*1000:.0f} kHz"
    elif bandwidth < 0.3:
        signal_type = "🎙️ WFM"
        details = f"{bandwidth*1000:.0f} kHz"
    elif bandwidth < 2:
        if sign_changes > 5:
            signal_type = "📡 OFDM"
        else:
            signal_type = "📶 Digital"
        details = f"{bandwidth*1000:.0f} kHz"
    else:
        signal_type = "🌊 Wide"
        details = f"{bandwidth*1000:.0f} kHz"
    
    return {
        'type': signal_type,
        'bandwidth': bandwidth,
        'snr': snr,
        'details': details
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
    return peaks[:15]

def print_spectrum_pixels(freqs, power, width=120, height=12):
    """Вывести спектр пиксельной графикой"""
    if len(freqs) < 2:
        return
    
    power_norm = power - np.min(power)
    if np.max(power_norm) > 0:
        power_norm = power_norm / np.max(power_norm) * height
    
    step = max(1, len(freqs) // width)
    freqs_sparse = freqs[::step]
    power_sparse = power_norm[::step]
    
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
    print(f" {freqs[0]:.1f}".ljust(width + 5) + f"{freqs[-1]:.1f}\n")

def scan_with_profile(profile_name, profile_data, all_freqs):
    """Сканировать с профилем"""
    try:
        print(f"\n{'='*70}")
        print(f"  📡 Профиль: {profile_data['name']}")
        print(f"{'='*70}")
        
        sdr = adi.Pluto()
        sdr.sample_rate = int(2e6)
        sdr.rx_buffer_size = 2**14
        
        ranges = profile_data['ranges']
        threshold = profile_data['threshold']
        cycles = profile_data['cycles']
        show_graph = profile_data['show_graph']
        listen_time = profile_data['listen_time']
        dwell_time = profile_data['dwell_time']
        
        detected_peaks = defaultdict(dict)
        
        for cycle in range(cycles):
            if cycles > 1:
                print(f"\n🔄 ЦИКЛ {cycle+1}/{cycles}")
            
            for center, span in ranges:
                print(f"\n📍 Сканирую: {center:.1f} МГц ± {span/2:.1f}")
                
                sdr.rx_lo = int(center * 1e6)
                
                iteration = 0
                signal_tracker = {}
                
                # Сканируем этот диапазон
                while True:
                    iteration += 1
                    
                    samples_all = []
                    for i in range(2):
                        samples = sdr.rx()
                        samples_all.extend(samples)
                    
                    samples = np.array(samples_all)
                    fft = np.fft.fftshift(np.abs(np.fft.fft(samples)))
                    fft_db = 20 * np.log10(fft / np.max(fft) + 1e-10)
                    
                    freqs = np.fft.fftshift(np.fft.fftfreq(len(samples), 1/sdr.sample_rate))
                    freqs_mhz = (freqs + sdr.rx_lo) / 1e6
                    
                    peaks = find_peaks(freqs_mhz, fft_db, threshold=threshold)
                    
                    if show_graph and iteration <= 10:  # Показываем первые 10 итераций
                        print("\033[H\033[J")  # Clear
                        print(f"[{center:.1f}±{span/2:.1f}] Итерация {iteration}")
                        print("╔" + "═" * 120 + "╗")
                        print_spectrum_pixels(freqs_mhz, fft_db)
                    
                    # Отслеживаем сигналы
                    if listen_time > 0:
                        current_time = time.time()
                        
                        for peak in peaks:
                            freq_key = f"{peak['freq']:.2f}"
                            
                            if freq_key not in signal_tracker:
                                signal_tracker[freq_key] = {
                                    'first_seen': current_time,
                                    'peak_data': peak
                                }
                            else:
                                elapsed = current_time - signal_tracker[freq_key]['first_seen']
                                if elapsed >= listen_time:
                                    if freq_key not in detected_peaks:
                                        detected_peaks[freq_key] = peak
                                        print(f"✓ {peak['freq']:.3f} МГц ({elapsed:.1f}s)")
                                    del signal_tracker[freq_key]
                        
                        # Сбрасываем потерянные сигналы
                        to_remove = [k for k in signal_tracker.keys() 
                                    if k not in [f"{p['freq']:.2f}" for p in peaks]]
                        for k in to_remove:
                            del signal_tracker[k]
                    
                    else:
                        for peak in peaks:
                            freq_key = f"{peak['freq']:.2f}"
                            if freq_key not in detected_peaks:
                                detected_peaks[freq_key] = peak
                    
                    # Выход из цикла по количеству итераций
                    if iteration >= 5:
                        break
                    
                    time.sleep(dwell_time)
                
                time.sleep(1)
        
        # Вывод результатов
        if detected_peaks:
            print(f"\n{'='*70}")
            print(f"  ✓ НАЙДЕНО: {len(detected_peaks)} частот")
            print(f"{'='*70}")
            
            print("\n┌─────────────┬──────────┬──────────┬─────────┐")
            print("│ Частота МГц │ Мощность │ Тип      │ SNR dB  │")
            print("├─────────────┼──────────┼──────────┼─────────┤")
            
            for key in sorted(detected_peaks.keys()):
                peak = detected_peaks[key]
                freq_str = f"{peak['freq']:.3f}".rjust(11)
                power_str = f"{peak['power']:.1f}".rjust(8)
                type_str = peak['classification']['type'].ljust(8)
                snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │")
            
            print("└─────────────┴──────────┴──────────┴─────────┘")
            
            return list(detected_peaks.values())
        else:
            print("❌ Пиков не найдено")
            return []
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return []

def edit_profile(profile_name, profile_data, profiles):
    """Редактировать профиль"""
    print(f"\n✏️ Редактирование: {profile_name}")
    print(f"Текущие параметры:")
    print(f"  Диапазоны: {profile_data['ranges']}")
    print(f"  Threshold: {profile_data['threshold']} dB")
    print(f"  Циклы: {profile_data['cycles']}")
    print(f"  Графика: {'✓' if profile_data['show_graph'] else '✗'}")
    print(f"  Слушание: {profile_data['listen_time']}s")
    
    while True:
        print("\n  [1] Диапазоны")
        print("  [2] Threshold")
        print("  [3] Циклы")
        print("  [4] Графика")
        print("  [5] Время слушания")
        print("  [0] Готово")
        
        choice = input("  > ").strip()
        
        if choice == '0':
            break
        elif choice == '1':
            ranges_str = input("  Диапазоны (100 2, 145 3): ").strip()
            try:
                ranges = []
                for r in ranges_str.split(','):
                    parts = r.strip().split()
                    if len(parts) >= 2:
                        ranges.append([float(parts[0]), float(parts[1])])
                if ranges:
                    profile_data['ranges'] = ranges
            except ValueError:
                print("  ❌ Ошибка парсинга")
        elif choice == '2':
            try:
                profile_data['threshold'] = int(input("  Threshold (dB): ") or "-40")
            except ValueError:
                pass
        elif choice == '3':
            try:
                profile_data['cycles'] = int(input("  Циклы: ") or "1")
            except ValueError:
                pass
        elif choice == '4':
            profile_data['show_graph'] = input("  Графика? (y/n): ").lower() == 'y'
        elif choice == '5':
            try:
                profile_data['listen_time'] = int(input("  Слушание (сек): ") or "0")
            except ValueError:
                pass
    
    profiles[profile_name] = profile_data
    save_profiles(profiles)
    print("✓ Профиль сохранен")

def main_menu():
    """Главное меню"""
    print("\n" + "="*70)
    print("  📡 Pluto Spectrum Scanner v4.0 - С ПРОФИЛЯМИ")
    print("="*70)
    
    profiles = load_profiles()
    freqs = load_frequencies()
    
    while True:
        print("\n🎯 ПРОФИЛИ СКАНИРОВАНИЯ:")
        profile_list = list(profiles.keys())
        for idx, name in enumerate(profile_list, 1):
            p = profiles[name]
            ranges_str = ", ".join([f"{c}±{s/2:.1f}" for c, s in p['ranges']])
            print(f"  [{idx}] {name:15} - {p['name']}")
            print(f"      Диапазоны: {ranges_str}, Циклы: {p['cycles']}, Слушание: {p['listen_time']}s")
        
        print(f"\n  [N] Создать новый профиль")
        print(f"  [E] Редактировать профиль")
        print(f"  [D] Удалить профиль")
        print(f"  [L] Список частот ({len(freqs)})")
        print(f"  [Q] Выход")
        
        cmd = input("\n> ").strip()
        
        if cmd.lower() == 'q':
            break
        
        elif cmd.lower() == 'l':
            if not freqs:
                print("Список пуст")
            else:
                print("\n📊 Сохраненные частоты:")
                print("┌─────────────┬──────────┬──────────┬───────────────────────┐")
                print("│ Частота МГц │ Мощность │ Тип      │ Время                 │")
                print("├─────────────┼──────────┼──────────┼───────────────────────┤")
                
                for freq in sorted(freqs, key=lambda x: x['frequency']):
                    f = f"{freq['frequency']:.3f}".rjust(11)
                    p = f"{freq.get('power', 0):.1f}".rjust(8)
                    t = freq.get('type', '-').ljust(8)
                    tm = freq.get('timestamp', '-')[:16].ljust(21)
                    print(f"│ {f} │ {p} │ {t} │ {tm} │")
                
                print("└─────────────┴──────────┴──────────┴───────────────────────┘")
        
        elif cmd.lower() == 'n':
            name = input("Имя профиля: ").strip()
            if name in profiles:
                print("❌ Профиль уже существует")
                continue
            
            desc = input("Описание: ").strip()
            ranges_str = input("Диапазоны (100 2, 145 3): ").strip()
            
            try:
                ranges = []
                for r in ranges_str.split(','):
                    parts = r.strip().split()
                    if len(parts) >= 2:
                        ranges.append([float(parts[0]), float(parts[1])])
                
                new_profile = {
                    'name': desc or name,
                    'ranges': ranges,
                    'threshold': -40,
                    'cycles': 1,
                    'show_graph': True,
                    'listen_time': 0,
                    'dwell_time': 2
                }
                
                profiles[name] = new_profile
                save_profiles(profiles)
                print(f"✓ Профиль '{name}' создан")
            except ValueError:
                print("❌ Ошибка парсинга")
        
        elif cmd.lower() == 'e':
            name = input("Профиль для редактирования: ").strip()
            if name not in profiles:
                print("❌ Профиль не найден")
                continue
            
            edit_profile(name, profiles[name], profiles)
        
        elif cmd.lower() == 'd':
            name = input("Профиль для удаления: ").strip()
            if name not in profiles:
                print("❌ Профиль не найден")
                continue
            if name in DEFAULT_PROFILES:
                print("❌ Нельзя удалить встроенный профиль")
                continue
            
            del profiles[name]
            save_profiles(profiles)
            print(f"✓ Профиль '{name}' удален")
        
        else:
            try:
                idx = int(cmd) - 1
                if 0 <= idx < len(profile_list):
                    profile_name = profile_list[idx]
                    profile_data = profiles[profile_name]
                    
                    peaks = scan_with_profile(profile_name, profile_data, freqs)
                    
                    if peaks and input("\n+ Добавить в список? (y/n): ").lower() == 'y':
                        for peak in peaks:
                            freqs.append({
                                'frequency': peak['freq'],
                                'power': peak['power'],
                                'type': peak['classification']['type'],
                                'timestamp': datetime.now().isoformat()
                            })
                        save_frequencies(freqs)
                        print(f"✓ Добавлено {len(peaks)} частот")
            except (ValueError, IndexError):
                print("❌ Неверная команда")

if __name__ == '__main__':
    try:
        if len(sys.argv) > 1:
            # CLI режим
            profile_name = sys.argv[1]
            profiles = load_profiles()
            
            if profile_name not in profiles:
                print(f"❌ Профиль '{profile_name}' не найден")
                print(f"Доступные: {', '.join(profiles.keys())}")
                sys.exit(1)
            
            freqs = load_frequencies()
            peaks = scan_with_profile(profile_name, profiles[profile_name], freqs)
            
            if peaks:
                for peak in peaks:
                    freqs.append({
                        'frequency': peak['freq'],
                        'power': peak['power'],
                        'type': peak['classification']['type'],
                        'timestamp': datetime.now().isoformat()
                    })
                save_frequencies(freqs)
                print(f"\n✓ Добавлено {len(peaks)} частот")
        else:
            main_menu()
    except KeyboardInterrupt:
        print("\n\n👋 До свидания!")
