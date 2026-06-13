#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import time
import os
import sys
from datetime import datetime
import subprocess
import json

# Попробуем разные способы импорта
try:
    import adi
    HAVE_ADI = True
except ImportError:
    HAVE_ADI = False
    print("[!] pyadi-iio не установлен. Установите:")
    print("    pip install pyadi-iio")

# ================= ПРЯМОЙ ДОСТУП ЧЕРЕЗ IIO =================
def find_pluto_iio():
    """Поиск PlutoSDR через iio_info"""
    try:
        # Запускаем iio_info для поиска устройств
        result = subprocess.run(['iio_info', '-s'], 
                              capture_output=True, text=True)
        
        print("\n[*] Доступные IIO устройства:")
        lines = result.stdout.split('\n')
        
        pluto_devices = []
        for line in lines:
            if 'pluto' in line.lower() or '0456:b673' in line:
                pluto_devices.append(line.strip())
                print(f"  [✓] {line.strip()}")
            elif 'ip:' in line or 'usb:' in line:
                print(f"      {line.strip()}")
        
        if pluto_devices:
            # Извлекаем URI из строки
            for line in lines:
                if 'ip:pluto.local' in line:
                    return 'ip:pluto.local'
                elif 'ip:192.168.2.1' in line:
                    return 'ip:192.168.2.1'
                elif 'usb:' in line and 'pluto' in line.lower():
                    parts = line.split()
                    for part in parts:
                        if part.startswith('usb:'):
                            return part
        
        return None
        
    except FileNotFoundError:
        print("[!] iio_info не найден. Установите libiio-utils:")
        print("    sudo apt-get install libiio-utils")
        return None

def setup_pluto_interface():
    """Настройка сетевого интерфейса"""
    print("\n[*] Настройка интерфейса usb0...")
    
    # Поднимаем интерфейс
    subprocess.run(['sudo', 'ip', 'link', 'set', 'usb0', 'up'], 
                  capture_output=True)
    
    # Назначаем IP
    subprocess.run(['sudo', 'ip', 'addr', 'add', '192.168.2.10/24', 
                   'dev', 'usb0'], capture_output=True)
    
    # Проверяем доступность
    time.sleep(2)
    result = subprocess.run(['ping', '-c', '1', '-W', '1', '192.168.2.1'],
                          capture_output=True)
    
    if result.returncode == 0:
        print("[+] PlutoSDR доступен по сети")
        return True
    else:
        print("[-] PlutoSDR не отвечает")
        return False

# ================= ПРОФИЛИ СКАНИРОВАНИЯ =================
SCAN_PROFILES = {
    "bugs": {
        "name": "Поиск жучков/прослушки",
        "freq_start": 80e6,
        "freq_end": 6000e6,
        "step": 500e3,
        "threshold": -60,  # Фиксированный порог вместо калибровки
        "sample_rate": 2.5e6,
        "gain": 60,
        "description": "Обнаружение скрытых передатчиков",
        "bandwidth": 2.5e6
    },
    "cellular": {
        "name": "Сотовый диапазон",
        "freq_start": 700e6,
        "freq_end": 2700e6,
        "step": 1e6,
        "threshold": -65,
        "sample_rate": 10e6,
        "gain": 50,
        "description": "GSM/LTE/5G анализ",
        "bandwidth": 10e6
    }
}

LOG_DIR = "rf_scans"

# ================= УПРОЩЕННЫЙ КЛАСС ДЛЯ PLUTOSDR =================
class SimplePluto:
    """Упрощенный класс для работы с PlutoSDR через pyadi-iio"""
    
    def __init__(self):
        self.sdr = None
        self.connected = False
        
    def connect(self):
        """Подключение к PlutoSDR"""
        if not HAVE_ADI:
            print("[!] pyadi-iio не установлен")
            return False
        
        # Находим Pluto через iio_info
        pluto_uri = find_pluto_iio()
        
        if not pluto_uri:
            print("\n[*] Пробуем настроить интерфейс...")
            setup_pluto_interface()
            pluto_uri = 'ip:192.168.2.1'
        
        # Пробуем подключиться
        uris_to_try = [
            pluto_uri,
            'ip:192.168.2.1',
            'ip:pluto.local',
            'usb:3.8.5',
            'usb:'
        ]
        
        for uri in uris_to_try:
            if not uri:
                continue
                
            try:
                print(f"\n[*] Попытка подключения к {uri}...")
                self.sdr = adi.Pluto(uri)
                
                # Проверка чтения параметров
                _ = self.sdr.sample_rate
                
                print(f"[✓] Подключено к {uri}")
                self.connected = True
                return True
                
            except Exception as e:
                print(f"  → {str(e)[:100]}")
                continue
        
        return False
    
    def configure(self, sample_rate, frequency, gain, bandwidth):
        """Настройка параметров"""
        if not self.connected:
            return False
        
        try:
            # Устанавливаем параметры с проверкой
            self.sdr.sample_rate = int(sample_rate)
            print(f"  Sample rate: {self.sdr.sample_rate/1e6:.2f} МГц")
            
            self.sdr.rx_lo = int(frequency)
            print(f"  Частота: {self.sdr.rx_lo/1e6:.1f} МГц")
            
            self.sdr.rx_rf_bandwidth = int(bandwidth)
            print(f"  Полоса: {self.sdr.rx_rf_bandwidth/1e6:.1f} МГц")
            
            self.sdr.gain_control_mode_chan0 = "manual"
            self.sdr.rx_hardwaregain_chan0 = min(gain, 70)
            print(f"  Усиление: {self.sdr.rx_hardwaregain_chan0} dB")
            
            self.sdr.rx_buffer_size = 2**16  # 65536 сэмплов
            
            time.sleep(0.5)
            return True
            
        except Exception as e:
            print(f"[!] Ошибка настройки: {e}")
            return False
    
    def rx_samples(self):
        """Получение сэмплов"""
        if not self.connected:
            return None
        
        try:
            samples = self.sdr.rx()
            return samples
        except Exception as e:
            return None
    
    def close(self):
        """Закрытие"""
        if self.sdr:
            try:
                del self.sdr
            except:
                pass

# ================= ПРОСТОЙ СКАНЕР =================
class SimpleScanner:
    def __init__(self):
        self.pluto = None
        self.profile = None
        self.log_file = None
        
    def setup(self, profile_name):
        """Инициализация"""
        self.profile = SCAN_PROFILES[profile_name]
        
        print("\n" + "="*60)
        print(f" ПРОФИЛЬ: {self.profile['name']}")
        print("="*60)
        print(f"Описание: {self.profile['description']}")
        print(f"Диапазон: {self.profile['freq_start']/1e6:.0f}-{self.profile['freq_end']/1e6:.0f} МГц")
        print(f"Шаг: {self.profile['step']/1e3:.0f} кГц")
        print(f"Порог: {self.profile['threshold']} dBFS")
        
        # Создание плуто
        self.pluto = SimplePluto()
        
        # Подключение
        if not self.pluto.connect():
            print("\n[!] Не удалось подключиться к PlutoSDR")
            print("\nВозможные решения:")
            print("1. sudo ip link set usb0 up")
            print("2. sudo ip addr add 192.168.2.10/24 dev usb0")
            print("3. Перезагрузите PlutoSDR (отключите/подключите USB)")
            print("4. Проверьте: ping 192.168.2.1")
            return False
        
        # Настройка
        print("\n[*] Настройка PlutoSDR...")
        if not self.pluto.configure(
            self.profile['sample_rate'],
            self.profile['freq_start'],
            self.profile['gain'],
            self.profile['bandwidth']
        ):
            return False
        
        # Создание лога
        os.makedirs(LOG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(LOG_DIR, f"{profile_name}_{timestamp}.csv")
        
        with open(self.log_file, 'w') as f:
            f.write("Timestamp,Frequency_MHz,Power_dBFS\n")
        
        return True
    
    def scan_frequency(self, freq_mhz):
        """Сканирование одной частоты"""
        if not self.pluto or not self.pluto.connected:
            return None
        
        try:
            # Перестройка частоты
            self.pluto.sdr.rx_lo = int(freq_mhz * 1e6)
            time.sleep(0.01)
            
            # Получение сэмплов
            samples = self.pluto.rx_samples()
            if samples is None:
                return None
            
            # Расчет мощности
            power = np.mean(np.abs(samples)**2)
            power_db = 10 * np.log10(power + 1e-12)
            
            return power_db
            
        except Exception as e:
            return None
    
    def run(self):
        """Запуск сканирования"""
        print("\n" + "="*60)
        print(" СКАНИРОВАНИЕ")
        print("="*60)
        
        # Параметры
        start_freq = self.profile['freq_start'] / 1e6
        end_freq = self.profile['freq_end'] / 1e6
        step = self.profile['step'] / 1e6
        threshold = self.profile['threshold']
        
        current_freq = start_freq
        total_steps = int((end_freq - start_freq) / step)
        hits = 0
        start_time = time.time()
        
        try:
            while current_freq <= end_freq:
                # Прогресс
                step_num = int((current_freq - start_freq) / step)
                progress = (step_num / total_steps) * 100
                
                elapsed = time.time() - start_time
                if step_num > 0:
                    speed = step_num / elapsed
                    eta = (total_steps - step_num) / speed
                else:
                    speed = 0
                    eta = 0
                
                # Вывод прогресса
                bar = '█' * int(progress/4) + '░' * (25 - int(progress/4))
                print(f"\r\033[K[{bar}] {progress:.1f}% | "
                      f"{step_num}/{total_steps} | "
                      f"{current_freq:.1f} МГц | "
                      f"Найдено: {hits} | "
                      f"{speed:.1f} шаг/с | ETA: {eta:.0f}с",
                      end="", flush=True)
                
                # Сканирование
                power = self.scan_frequency(current_freq)
                
                if power and power > threshold:
                    hits += 1
                    print(f"\n\033[92m[!] СИГНАЛ: {current_freq:.3f} МГц | "
                          f"{power:.1f} dBFS\033[0m")
                    
                    # Запись в лог
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    with open(self.log_file, 'a') as f:
                        f.write(f"{timestamp},{current_freq:.6f},{power:.1f}\n")
                
                current_freq += step
                
        except KeyboardInterrupt:
            print("\n\n[!] Остановлено пользователем")
        
        # Итоги
        total_time = time.time() - start_time
        print(f"\n\n{'='*60}")
        print(" РЕЗУЛЬТАТЫ")
        print(f"{'='*60}")
        print(f"Время: {total_time:.1f}с")
        print(f"Просмотрено: {total_steps} частот")
        print(f"Найдено сигналов: {hits}")
        print(f"Лог: {self.log_file}")
        print("="*60)
    
    def close(self):
        """Закрытие"""
        if self.pluto:
            self.pluto.close()

# ================= ЗАПУСК =================
def main():
    print("""
╔════════════════════════════════════════════════════╗
║     PlutoSDR RF Scanner v4.3                      ║
║     Упрощенная версия для стабильной работы       ║
╚════════════════════════════════════════════════════╝
    """)
    
    # Проверка наличия pyadi-iio
    if not HAVE_ADI:
        print("\n[!] pyadi-iio не установлен. Установите:")
        print("    pip install pyadi-iio")
        print("\n    И установите libiio:")
        print("    sudo apt-get install libiio-dev libiio-utils")
        return
    
    # Меню
    print("\nДоступные профили:")
    profiles = list(SCAN_PROFILES.items())
    for i, (key, profile) in enumerate(profiles, 1):
        print(f"{i}. {profile['name']}")
        print(f"   {profile['description']}")
        print(f"   {profile['freq_start']/1e6:.0f}-{profile['freq_end']/1e6:.0f} МГц")
        print()
    
    print("0. Выход")
    
    try:
        choice = input("\nВыберите профиль: ")
        if choice == '0':
            return
        
        idx = int(choice) - 1
        if 0 <= idx < len(profiles):
            profile_name = profiles[idx][0]
        else:
            print("[!] Неверный выбор")
            return
    except:
        print("[!] Ошибка ввода")
        return
    
    # Создание и запуск сканера
    scanner = SimpleScanner()
    
    try:
        if scanner.setup(profile_name):
            scanner.run()
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        import traceback
        traceback.print_exc()
    finally:
        scanner.close()

if __name__ == "__main__":
    main()
