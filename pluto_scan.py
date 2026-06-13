#!/usr/bin/env python3
import adi
import numpy as np
import json
import os
import time
from datetime import datetime
from collections import defaultdict

FREQUENCIES_FILE = "frequencies.json"

def load_frequencies():
    """Загрузить сохраненные частоты"""
    if os.path.exists(FREQUENCIES_FILE):
        with open(FREQUENCIES_FILE, 'r') as f:
            return json.load(f)
    return []

def save_frequencies(freqs):
    """Сохранить частоты в файл"""
    with open(FREQUENCIES_FILE, 'w') as f:
        json.dump(freqs, f, indent=2)

def classify_signal(freqs, power, peak_freq, peak_power):
    """Классифицировать сигнал"""
    # Находим ширину полосы пика (на уровне -3дБ от максимума)
    peak_idx = np.argmin(np.abs(freqs - peak_freq))
    threshold = peak_power - 3
    
    # Ищем края пика
    left_idx = peak_idx
    while left_idx > 0 and power[left_idx] > threshold:
        left_idx -= 1
    
    right_idx = peak_idx
    while right_idx < len(power) - 1 and power[right_idx] > threshold:
        right_idx += 1
    
    bandwidth = freqs[right_idx] - freqs[left_idx]
    
    # Анализируем структуру спектра
    peak_region = power[max(0, left_idx):min(len(power), right_idx+1)]
    
    if len(peak_region) > 1:
        # Считаем количество локальных максимумов (для OFDM)
        diff = np.diff(peak_region)
        sign_changes = np.sum(np.diff(np.sign(diff)) != 0)
    else:
        sign_changes = 0
    
    # Анализируем динамический диапазон
    signal_power = peak_power
    noise_floor = np.median(power)
    snr = signal_power - noise_floor
    
    # Классификация
    signal_type = "Unknown"
    details = ""
    
    if bandwidth < 0.025:  # < 25 кГц
        signal_type = "📻 AM/FM Radio"
        details = f"BW: {bandwidth*1000:.1f} kHz"
    
    elif bandwidth < 0.15:  # < 150 кГц
        signal_type = "📞 Narrow Band"
        details = f"BW: {bandwidth*1000:.1f} kHz (PMR/DECT?)"
    
    elif bandwidth < 0.3:  # < 300 кГц
        signal_type = "🎙️ WFM Radio"
        details = f"BW: {bandwidth*1000:.1f} kHz"
    
    elif bandwidth < 2:  # < 2 МГц
        if sign_changes > 5:
            signal_type = "📡 OFDM Signal"
            details = f"BW: {bandwidth*1000:.1f} kHz, Subcarriers: ~{sign_changes}"
        else:
            signal_type = "📶 Digital Signal"
            details = f"BW: {bandwidth*1000:.1f} kHz"
    
    else:  # > 2 МГц
        if sign_changes > 10:
            signal_type = "📡 WiFi/BT"
            details = f"BW: {bandwidth*1000:.1f} kHz"
        else:
            signal_type = "🌊 Wideband Signal"
            details = f"BW: {bandwidth*1000:.1f} kHz"
    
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
            
            # Классифицируем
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

def print_spectrum_pixels(freqs, power, width=120, height=20):
    """Вывести спектр пиксельной графикой"""
    if len(freqs) < 2:
        return
    
    # Нормализуем
    power_norm = power - np.min(power)
    if np.max(power_norm) > 0:
        power_norm = power_norm / np.max(power_norm) * height
    
    # Прореживаем
    step = max(1, len(freqs) // width)
    freqs_sparse = freqs[::step]
    power_sparse = power_norm[::step]
    
    # Рисуем
    print("\n" + "╔" + "═" * width + "╗")
    
    for row in range(height, 0, -1):
        line = "║"
        for p in power_sparse:
            if p >= row:
                line += "█"
            elif p >= row - 0.3:
                line += "▓"
            elif p >= row - 0.6:
                line += "▒"
            else:
                line += " "
        line += "║"
        print(line)
    
    print("╚" + "═" * width + "╝")
    
    # Шкала частот
    left_freq = f"{freqs[0]:.1f}"
    right_freq = f"{freqs[-1]:.1f}"
    spacing = " " * (width - len(left_freq) - len(right_freq) - 1)
    print(f" {left_freq}{spacing}{right_freq}")

def scan_range(center_freq, span=2.0, threshold=-40, duration=None):
    """Сканировать спектр вокруг центральной частоты"""
    try:
        print(f"\n📡 Подключение к Pluto...")
        sdr = adi.Pluto()
        
        print(f"✓ Pluto подключен")
        print(f"  Center: {center_freq:.1f} МГц")
        print(f"  Span: {span:.1f} МГц ({center_freq - span/2:.1f} - {center_freq + span/2:.1f} МГц)")
        print(f"  Threshold: {threshold} dB")
        
        sdr.sample_rate = int(2e6)
        sdr.rx_buffer_size = 2**14
        sdr.rx_lo = int(center_freq * 1e6)
        
        start_time = time.time()
        
        while True:
            if duration and (time.time() - start_time) > duration:
                break
            
            print(f"\n🔄 Захватываю спектр...", end='', flush=True)
            
            samples_all = []
            for i in range(2):
                samples = sdr.rx()
                samples_all.extend(samples)
            
            print(" ✓")
            
            samples = np.array(samples_all)
            
            # FFT
            fft = np.fft.fftshift(np.abs(np.fft.fft(samples)))
            fft_db = 20 * np.log10(fft / np.max(fft) + 1e-10)
            
            # Частоты
            freqs = np.fft.fftshift(np.fft.fftfreq(len(samples), 1/sdr.sample_rate))
            freqs_mhz = (freqs + sdr.rx_lo) / 1e6
            
            # Находим пики
            peaks = find_peaks(freqs_mhz, fft_db, threshold=threshold)
            
            # Вывод графика
            print_spectrum_pixels(freqs_mhz, fft_db, width=120, height=15)
            
            # Вывод пиков с классификацией
            if peaks:
                print(f"\n🎯 Найдено пиков: {len(peaks)}")
                print("┌─────────────┬──────────┬──────────────────────┬─────────┐")
                print("│ Частота МГц │ Мощность │ Тип сигнала          │ SNR dB  │")
                print("├─────────────┼──────────┼──────────────────────┼─────────┤")
                
                for peak in peaks:
                    freq_str = f"{peak['freq']:.3f}".rjust(11)
                    power_str = f"{peak['power']:.1f}".rjust(8)
                    type_str = peak['classification']['type'].ljust(20)
                    snr_str = f"{peak['classification']['snr']:.1f}".rjust(7)
                    print(f"│ {freq_str} │ {power_str} │ {type_str} │ {snr_str} │")
                
                print("└─────────────┴──────────┴──────────────────────┴─────────┘")
                
                # Детали сигналов
                print("\n📊 Детали:")
                for peak in peaks[:5]:
                    print(f"  • {peak['freq']:.3f} МГц: {peak['classification']['type']}")
                    print(f"    └─ {peak['classification']['details']}")
            else:
                print(f"\n❌ Пиков не найдено выше {threshold} dB")
            
            return peaks
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return []

def interactive_mode():
    """Интерактивный режим"""
    print("\n" + "="*60)
    print("  📡 Pluto Spectrum Scanner v2.0")
    print("  С классификацией сигналов и циклическим сканированием")
    print("="*60)
    
    freqs = load_frequencies()
    
    while True:
        print("\n📋 Команды:")
        print("  1 - Сканировать один диапазон")
        print("  2 - Сканировать несколько диапазонов в цикле")
        print("  3 - Показать сохраненные частоты")
        print("  4 - Добавить частоту вручную")
        print("  5 - Удалить частоту")
        print("  6 - Экспортировать в trunk-recorder")
        print("  q - Выход")
        
        cmd = input("\n> ").strip().lower()
        
        if cmd == 'q':
            break
        
        elif cmd == '1':
            print("\n⚙️ Параметры сканирования:")
            center = input("Центр частоты (МГц) [100]: ").strip() or "100"
            span = input("Span (МГц) [2.0]: ").strip() or "2.0"
            threshold = input("Порог (dB) [-40]: ").strip() or "-40"
            
            try:
                peaks = scan_range(float(center), float(span), float(threshold))
                
                if peaks and input("\n+ Добавить найденные частоты в список? (y/n): ").lower() == 'y':
                    for peak in peaks:
                        freqs.append({
                            'frequency': peak['freq'],
                            'power': peak['power'],
                            'type': peak['classification']['type'],
                            'timestamp': datetime.now().isoformat()
                        })
                    save_frequencies(freqs)
                    print(f"✓ Добавлено {len(peaks)} частот")
            except ValueError:
                print("❌ Неверный ввод")
        
        elif cmd == '2':
            print("\n⚙️ Циклическое сканирование")
            print("Введи диапазоны в формате: 100 2.0, 150 3.0, 400 1.0")
            print("(center_freq span, center_freq span, ...)")
            
            ranges_input = input("\nДиапазоны: ").strip()
            
            try:
                ranges = []
                for r in ranges_input.split(','):
                    parts = r.strip().split()
                    if len(parts) >= 2:
                        ranges.append((float(parts[0]), float(parts[1])))
                
                if not ranges:
                    print("❌ Неверный формат")
                    continue
                
                threshold = input("Порог (dB) [-40]: ").strip() or "-40"
                cycles = input("Количество циклов [1]: ").strip() or "1"
                
                threshold = float(threshold)
                cycles = int(cycles)
                
                all_peaks = defaultdict(dict)
                
                for cycle in range(cycles):
                    if cycles > 1:
                        print(f"\n{'='*60}")
                        print(f"  ЦИКЛ {cycle+1}/{cycles}")
                        print(f"{'='*60}")
                    
                    for center, span in ranges:
                        peaks = scan_range(center, span, threshold)
                        
                        for peak in peaks:
                            key = f"{peak['freq']:.2f}"
                            all_peaks[key] = peak
                        
                        time.sleep(1)  # Пауза между диапазонами
                
                # Сохраняем все найденные
                if input("\n+ Добавить все найденные частоты в список? (y/n): ").lower() == 'y':
                    for key, peak in all_peaks.items():
                        freqs.append({
                            'frequency': peak['freq'],
                            'power': peak['power'],
                            'type': peak['classification']['type'],
                            'timestamp': datetime.now().isoformat()
                        })
                    save_frequencies(freqs)
                    print(f"✓ Добавлено {len(all_peaks)} уникальных частот")
            
            except ValueError as e:
                print(f"❌ Ошибка: {e}")
        
        elif cmd == '3':
            if not freqs:
                print("Список пуст")
            else:
                print("\n📊 Сохраненные частоты:")
                print("┌─────────────┬──────────┬──────────────────────┬───────────────────────┐")
                print("│ Частота МГц │ Мощность │ Тип сигнала          │ Время                 │")
                print("├─────────────┼──────────┼──────────────────────┼───────────────────────┤")
                
                for freq in sorted(freqs, key=lambda x: x['frequency']):
                    freq_str = f"{freq['frequency']:.3f}".rjust(11)
                    power_str = f"{freq.get('power', 0):.1f}".rjust(8)
                    type_str = freq.get('type', '-').ljust(20)
                    time_str = freq.get('timestamp', '-')[:16].ljust(21)
                    print(f"│ {freq_str} │ {power_str} │ {type_str} │ {time_str} │")
                
                print("└─────────────┴──────────┴──────────────────────┴───────────────────────┘")
        
        elif cmd == '4':
            freq_str = input("Частота (МГц): ").strip()
            note = input("Тип сигнала (опционально): ").strip()
            
            try:
                freqs.append({
                    'frequency': float(freq_str),
                    'type': note,
                    'timestamp': datetime.now().isoformat()
                })
                save_frequencies(freqs)
                print(f"✓ Добавлена частота {freq_str} МГц")
            except ValueError:
                print("❌ Неверная частота")
        
        elif cmd == '5':
            if not freqs:
                print("Список пуст")
                continue
            
            for idx, freq in enumerate(freqs):
                print(f"  {idx+1}. {freq['frequency']:.3f} МГц - {freq.get('type', '-')}")
            
            try:
                idx = int(input("Номер для удаления: ")) - 1
                if 0 <= idx < len(freqs):
                    removed = freqs.pop(idx)
                    save_frequencies(freqs)
                    print(f"✓ Удалена частота {removed['frequency']:.3f} МГц")
                else:
                    print("❌ Неверный номер")
            except ValueError:
                print("❌ Неверный ввод")
        
        elif cmd == '6':
            if not freqs:
                print("Список пуст")
                continue
            
            config_path = input("Путь к config.json [~/.trunk-recorder/config.json]: ").strip()
            if not config_path:
                config_path = os.path.expanduser("~/.trunk-recorder/config.json")
            
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                pluto_source = {
                    "driver": "osmosdr",
                    "device": "uri=usb:1.4.5",
                    "center": int(freqs[0]['frequency'] * 1e6),
                    "rate": 2400000,
                    "gain": 30,
                    "ppm": 0,
                    "squelch": -60,
                    "digitalRecorders": 3,
                    "analogRecorders": 4,
                    "analogLevels": 8
                }
                
                has_pluto = any(s.get('device', '').startswith('uri=') for s in config.get('sources', []))
                
                if not has_pluto:
                    if 'sources' not in config:
                        config['sources'] = []
                    config['sources'].append(pluto_source)
                    
                    with open(config_path, 'w') as f:
                        json.dump(config, f, indent=2)
                    print(f"✓ Добавлен Pluto source в {config_path}")
                else:
                    print("⚠ Pluto source уже есть в конфиге")
            
            except FileNotFoundError:
                print(f"❌ Файл не найден: {config_path}")
            except json.JSONDecodeError:
                print(f"❌ Ошибка парсинга JSON")

if __name__ == '__main__':
    try:
        interactive_mode()
    except KeyboardInterrupt:
        print("\n\n👋 До свидания!")
