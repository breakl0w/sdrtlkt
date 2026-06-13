#!/usr/bin/env python3
import adi
import numpy as np
import json
import os
import time
from datetime import datetime

# Файл для сохранения частот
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

def find_peaks(freqs, power, threshold=-40, min_distance=5):
    """Найти пики в спектре"""
    peaks = []
    
    # Находим точки выше порога
    above_threshold = np.where(power > threshold)[0]
    
    if len(above_threshold) == 0:
        return peaks
    
    # Группируем близкие пики
    current_group = [above_threshold[0]]
    
    for i in range(1, len(above_threshold)):
        if above_threshold[i] - above_threshold[i-1] <= min_distance:
            current_group.append(above_threshold[i])
        else:
            # Нашли группу - берем максимум
            max_idx = current_group[np.argmax(power[current_group])]
            peaks.append({
                'freq': freqs[max_idx],
                'power': power[max_idx]
            })
            current_group = [above_threshold[i]]
    
    # Последняя группа
    if current_group:
        max_idx = current_group[np.argmax(power[current_group])]
        peaks.append({
            'freq': freqs[max_idx],
            'power': power[max_idx]
        })
    
    # Сортируем по мощности
    peaks.sort(key=lambda x: x['power'], reverse=True)
    return peaks[:10]  # Топ 10

def print_spectrum_ascii(freqs, power, width=80, height=15):
    """Вывести спектр в виде ASCII графика"""
    if len(freqs) < 2:
        return
    
    # Нормализуем для вывода
    power_norm = power - np.min(power)
    if np.max(power_norm) > 0:
        power_norm = power_norm / np.max(power_norm) * height
    
    # Прореживаем для ширины терминала
    step = max(1, len(freqs) // width)
    freqs_sparse = freqs[::step]
    power_sparse = power_norm[::step]
    
    print("\n┌" + "─" * width + "┐")
    
    for row in range(height, 0, -1):
        line = "│"
        for p in power_sparse:
            if p >= row:
                line += "█"
            elif p >= row - 0.5:
                line += "▄"
            else:
                line += " "
        line += "│"
        print(line)
    
    print("└" + "─" * width + "┘")
    
    # Частоты в подписях
    print(f" {freqs[0]:.1f} МГц" + " " * (width - 20) + f"{freqs[-1]:.1f} МГц")

def scan_spectrum(center_freq, span=2.0, threshold=-40):
    """Сканировать спектр вокруг центральной частоты"""
    try:
        print(f"\n📡 Подключение к Pluto...")
        sdr = adi.Pluto()
        
        print(f"✓ Pluto подключен")
        print(f"  Center: {center_freq:.1f} МГц")
        print(f"  Span: {span:.1f} МГц")
        print(f"  Threshold: {threshold} dB")
        
        # Настройки
        sdr.sample_rate = int(2e6)
        sdr.rx_buffer_size = 2**14
        sdr.rx_lo = int(center_freq * 1e6)
        
        print(f"\n🔄 Захватываю спектр...")
        
        # Захватываем несколько буферов для усреднения
        samples_all = []
        for i in range(4):
            samples = sdr.rx()
            samples_all.extend(samples)
            print(f"  Буфер {i+1}/4...", end='\r')
        
        print(f"  Буфер 4/4... ✓")
        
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
        print_spectrum_ascii(freqs_mhz, fft_db, width=100, height=12)
        
        # Вывод пиков
        if peaks:
            print(f"\n🎯 Найдено пиков: {len(peaks)}")
            print("┌─────────────┬──────────┐")
            print("│ Частота МГц │ Мощность │")
            print("├─────────────┼──────────┤")
            
            for peak in peaks:
                freq_str = f"{peak['freq']:.3f}".rjust(11)
                power_str = f"{peak['power']:.1f}".rjust(8)
                print(f"│ {freq_str} │ {power_str} │")
            
            print("└─────────────┴──────────┘")
        else:
            print(f"\n❌ Пиков не найдено выше {threshold} dB")
        
        return peaks
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return []

def interactive_mode():
    """Интерактивный режим"""
    print("\n" + "="*50)
    print("  📡 Pluto Spectrum Scanner")
    print("="*50)
    
    freqs = load_frequencies()
    
    while True:
        print("\n📋 Команды:")
        print("  1 - Сканировать спектр")
        print("  2 - Показать сохраненные частоты")
        print("  3 - Добавить частоту вручную")
        print("  4 - Удалить частоту")
        print("  5 - Экспортировать в trunk-recorder")
        print("  q - Выход")
        
        cmd = input("\n> ").strip().lower()
        
        if cmd == 'q':
            break
        
        elif cmd == '1':
            center = input("Центр частоты (МГц) [100]: ").strip() or "100"
            span = input("Span (МГц) [2.0]: ").strip() or "2.0"
            threshold = input("Порог (dB) [-40]: ").strip() or "-40"
            
            try:
                peaks = scan_spectrum(
                    float(center),
                    float(span),
                    float(threshold)
                )
                
                if peaks and input("\n+ Добавить найденные частоты в список? (y/n): ").lower() == 'y':
                    for peak in peaks:
                        freqs.append({
                            'frequency': peak['freq'],
                            'power': peak['power'],
                            'timestamp': datetime.now().isoformat()
                        })
                    save_frequencies(freqs)
                    print(f"✓ Добавлено {len(peaks)} частот")
            except ValueError:
                print("❌ Неверный ввод")
        
        elif cmd == '2':
            if not freqs:
                print("Список пуст")
            else:
                print("\n📊 Сохраненные частоты:")
                print("┌─────────────┬──────────┬───────────────────────┐")
                print("│ Частота МГц │ Мощность │ Время                 │")
                print("├─────────────┼──────────┼───────────────────────┤")
                
                for freq in sorted(freqs, key=lambda x: x['frequency']):
                    freq_str = f"{freq['frequency']:.3f}".rjust(11)
                    power_str = f"{freq.get('power', 0):.1f}".rjust(8)
                    time_str = freq.get('timestamp', '-')[:19].ljust(21)
                    print(f"│ {freq_str} │ {power_str} │ {time_str} │")
                
                print("└─────────────┴──────────┴───────────────────────┘")
        
        elif cmd == '3':
            freq_str = input("Частота (МГц): ").strip()
            note = input("Заметка (опционально): ").strip()
            
            try:
                freqs.append({
                    'frequency': float(freq_str),
                    'note': note,
                    'timestamp': datetime.now().isoformat()
                })
                save_frequencies(freqs)
                print(f"✓ Добавлена частота {freq_str} МГц")
            except ValueError:
                print("❌ Неверная частота")
        
        elif cmd == '4':
            if not freqs:
                print("Список пуст")
                continue
            
            for idx, freq in enumerate(freqs):
                print(f"  {idx+1}. {freq['frequency']:.3f} МГц")
            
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
        
        elif cmd == '5':
            if not freqs:
                print("Список пуст")
                continue
            
            config_path = input("Путь к config.json [~/.trunk-recorder/config.json]: ").strip()
            if not config_path:
                config_path = os.path.expanduser("~/.trunk-recorder/config.json")
            
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                # Добавляем новый source для Pluto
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
                
                # Проверяем есть ли уже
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
