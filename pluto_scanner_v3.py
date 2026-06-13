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
        signal_type = "📻 AM/FM Radio"
        details = f"BW: {bandwidth*1000:.1f} kHz"
    
    elif bandwidth < 0.15:
        signal_type = "📞 Narrow Band"
        details = f"BW: {bandwidth*1000:.1f} kHz (PMR/DECT?)"
    
    elif bandwidth < 0.3:
        signal_type = "🎙️ WFM Radio"
        details = f"BW: {bandwidth*1000:.1f} kHz"
    
    elif bandwidth < 2:
        if sign_changes > 5:
            signal_type = "📡 OFDM Signal"
            details = f"BW: {bandwidth*1000:.1f} kHz, Subcarriers: ~{sign_changes}"
        else:
            signal_type = "📶 Digital Signal"
            details = f"BW: {bandwidth*1000:.1f} kHz"
    
    else:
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

def print_spectrum_pixels(freqs, power, width=120, height=15):
    """Вывести спектр пиксельной графикой"""
    if len(freqs) < 2:
        return
    
    power_norm = power - np.min(power)
    if np.max(power_norm) > 0:
        power_norm = power_norm / np.max(power_norm) * height
    
    step = max(1, len(freqs) // width)
    freqs_sparse = freqs[::step]
    power_sparse = power_norm[::step]
    
    line = "║"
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

def scan_range_continuous(center_freq, span=2.0, threshold=-40, duration=None, 
                         show_graph=True, dwell_time=5, listen_time=0):
    """Сканировать спектр с опциональным временем слушания"""
    try:
        print(f"\n📡 Подключение к Pluto...")
        sdr = adi.Pluto()
        
        print(f"✓ Pluto подключен")
        print(f"  Center: {center_freq:.1f} МГц")
        print(f"  Span: {span:.1f} МГц ({center_freq - span/2:.1f} - {center_freq + span/2:.1f} МГц)")
        print(f"  Threshold: {threshold} dB")
        print(f"  Графика: {'✓ Вкл' if show_graph else '✗ Выкл'}")
        if listen_time > 0:
            print(f"  Время слушания сигнала: {listen_time}s")
        print()
        
        sdr.sample_rate = int(2e6)
        sdr.rx_buffer_size = 2**14
        sdr.rx_lo = int(center_freq * 1e6)
        
        start_time = time.time()
        signal_tracker = {}  # {freq: {first_seen: time, power: power, count: int}}
        detected_peaks = []
        
        iteration = 0
        
        while True:
            if duration and (time.time() - start_time) > duration:
                break
            
            iteration += 1
            
            samples_all = []
            for i in range(2):
                samples = sdr.rx()
                samples_all.extend(samples)
            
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
            if show_graph:
                print("\033[H\033[J")  # Clear screen
                print(f"[Итерация {iteration}] Center: {center_freq:.1f} МГц | Диапазон: {center_freq - span/2:.1f} - {center_freq + span/2:.1f}")
                print("╔" + "═" * 120 + "╗")
                print_spectrum_pixels(freqs_mhz, fft_db, width=120, height=12)
            
            # Отслеживаем сигналы для слушания
            if listen_time > 0:
                current_time = time.time()
                
                for peak in peaks:
                    freq_key = f"{peak['freq']:.2f}"
                    
                    if freq_key not in signal_tracker:
                        signal_tracker[freq_key] = {
                            'first_seen': current_time,
                            'power': peak['power'],
                            'count': 1,
                            'peak_data': peak
                        }
                    else:
                        signal_tracker[freq_key]['count'] += 1
                        signal_tracker[freq_key]['power'] = max(signal_tracker[freq_key]['power'], peak['power'])
                
                # Проверяем какие сигналы достаточно долго присутствуют
                to_remove = []
                for freq_key, data in signal_tracker.items():
                    elapsed = current_time - data['first_seen']
                    
                    if elapsed >= listen_time:
                        # Сигнал достаточно долго был
                        if freq_key not in [f"{p['freq']:.2f}" for p in detected_peaks]:
                            detected_peaks.append(data['peak_data'])
                            print(f"✓ ЗАПИСАН: {data['peak_data']['freq']:.3f} МГц (слушал {elapsed:.1f}s)")
                        to_remove.append(freq_key)
                    elif elapsed > 1 and freq_key not in [f"{p['freq']:.2f}" for p in peaks]:
                        # Сигнал исчез раньше чем listen_time
                        to_remove.append(freq_key)
                
                for freq_key in to_remove:
                    del signal_tracker[freq_key]
            
            # Вывод пиков
            if peaks and not show_graph:
                print(f"\n[Итерация {iteration}]")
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
            
            time.sleep(dwell_time)
        
        return detected_peaks if listen_time > 0 else []
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return []

def interactive_mode():
    """Интерактивный режим"""
    print("\n" + "="*70)
    print("  📡 Pluto Spectrum Scanner v3.0")
    print("  С графикой, циклическим сканированием и временем слушания")
    print("="*70)
    
    freqs = load_frequencies()
    
    while True:
        print("\n📋 Команды:")
        print("  1 - Сканировать один диапазон (быстро)")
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
            show_graph = input("Показывать графику? (y/n) [y]: ").strip().lower() != 'n'
            dwell = input("Время между сканами (сек) [2]: ").strip() or "2"
            listen = input("Время слушания сигнала (сек) [0 - выкл]: ").strip() or "0"
            
            try:
                peaks = scan_range_continuous(
                    float(center), 
                    float(span), 
                    float(threshold),
                    show_graph=show_graph,
                    dwell_time=float(dwell),
                    listen_time=float(listen)
                )
                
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
            except ValueError as e:
                print(f"❌ Неверный ввод: {e}")
        
        elif cmd == '2':
            print("\n⚙️ Циклическое сканирование")
            print("Введи диапазоны в формате: 100 2.0, 150 3.0, 400 1.0")
            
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
                cycles_input = input("Количество циклов [one-loop]: ").strip().lower()
                
                if cycles_input == 'one-loop' or cycles_input == '':
                    cycles = 1
                else:
                    cycles = int(cycles_input)
                
                show_graph = input("Показывать графику? (y/n) [y]: ").strip().lower() != 'n'
                dwell = input("Время между сканами (сек) [2]: ").strip() or "2"
                listen = input("Время слушания сигнала (сек) [0 - выкл]: ").strip() or "0"
                
                threshold = float(threshold)
                dwell = float(dwell)
                listen = float(listen)
                
                all_peaks = defaultdict(dict)
                
                for cycle in range(cycles):
                    if cycles > 1:
                        print(f"\n{'='*70}")
                        print(f"  ЦИКЛ {cycle+1}/{cycles}")
                        print(f"{'='*70}")
                    
                    for center, span in ranges:
                        peaks = scan_range_continuous(
                            center, span, threshold,
                            show_graph=show_graph,
                            dwell_time=dwell,
                            listen_time=listen
                        )
                        
                        for peak in peaks:
                            key = f"{peak['freq']:.2f}"
                            all_peaks[key] = peak
                        
                        time.sleep(1)
                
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
