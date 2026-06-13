#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import adi
import time
import os
import sys
from datetime import datetime
from scipy import signal
import json

# ================= ПРОФИЛИ СКАНИРОВАНИЯ =================
SCAN_PROFILES = {
    "bugs": {
        "name": "Поиск жучков/прослушки",
        "freq_start": 80e6,
        "freq_end": 6000e6,
        "step": 500e3,
        "threshold_mult": 7,
        "sample_rate": 2.5e6,
        "gain": 50,
        "description": "Обнаружение скрытых передатчиков",
        "fft_size": 2048,
        "avg_samples": 5
    },
    "cellular": {
        "name": "Сотовый диапазон",
        "freq_start": 700e6,
        "freq_end": 2700e6,
        "step": 1e6,
        "threshold_mult": 5,
        "sample_rate": 10e6,
        "gain": 40,
        "description": "GSM/LTE/5G анализ",
        "fft_size": 2048,
        "avg_samples": 5
    },
    "tempest": {
        "name": "TEMPEST анализ",
        "freq_start": 50e6,
        "freq_end": 1500e6,
        "step": 250e3,
        "threshold_mult": 6,
        "sample_rate": 2.048e6,
        "gain": 45,
        "description": "Поиск побочных излучений",
        "fft_size": 1024,
        "avg_samples": 8
    }
}

BUFFER_SIZE = 256*1024
LOG_DIR = "rf_scans"

# ================= КЛАСС ДЛЯ РАБОТЫ С PLUTOSDR =================
class PlutoSDRController:
    """Контроллер для PlutoSDR"""
    
    # Проверенные работающие URI из вывода
    WORKING_URIS = [
        "ip:pluto.local",
        "ip:192.168.2.1",
        "usb:3.8.5",
        "pluto.local",
        "192.168.2.1",
    ]
    
    def __init__(self):
        self.sdr = None
        self.connected = False
        self.current_uri = None
        
    def connect(self):
        """Подключение к PlutoSDR"""
        print("\n[*] Поиск PlutoSDR...")
        
        # Пробуем все известные рабочие URI
        for uri in self.WORKING_URIS:
            try:
                print(f"  Пробую: {uri}")
                self.sdr = adi.Pluto(uri)
                
                # Проверяем соединение
                sample_rate = self.sdr.sample_rate
                print(f"  [✓] Подключено! Sample rate: {sample_rate/1e6:.1f} МГц")
                
                # Получаем информацию
                print(f"      Устройство: {self.sdr._ctx.name}")
                print(f"      URI: {uri}")
                
                self.connected = True
                self.current_uri = uri
                return True
                
            except Exception as e:
                print(f"      → {str(e)[:50]}")
                continue
        
        print("\n[!] Не удалось подключиться к PlutoSDR")
        return False
    
    def configure(self, sample_rate, frequency, gain):
        """Настройка параметров SDR"""
        if not self.connected or not self.sdr:
            return False
        
        try:
            # Настройка с проверкой
            print("\n[*] Настройка параметров:")
            
            # Sample rate
            self.sdr.sample_rate = int(sample_rate)
            actual_sr = self.sdr.sample_rate
            print(f"  Sample rate: {actual_sr/1e6:.2f} МГц")
            
            # Центральная частота
            self.sdr.rx_lo = int(frequency)
            print(f"  Частота: {self.sdr.rx_lo/1e6:.1f} МГц")
            
            # Полоса пропускания
            self.sdr.rx_rf_bandwidth = int(min(sample_rate, 20e6))
            print(f"  Полоса: {self.sdr.rx_rf_bandwidth/1e6:.1f} МГц")
            
            # Буфер
            self.sdr.rx_buffer_size = BUFFER_SIZE
            print(f"  Буфер: {self.sdr.rx_buffer_size} сэмплов")
            
            # Усиление
            self.sdr.gain_control_mode_chan0 = "manual"
            self.sdr.rx_hardwaregain_chan0 = min(gain, 70)
            print(f"  Усиление: {self.sdr.rx_hardwaregain_chan0} dB")
            
            time.sleep(0.5)
            return True
            
        except Exception as e:
            print(f"[!] Ошибка настройки: {e}")
            return False
    
    def scan_frequency(self, freq_hz):
        """Сканирование одной частоты"""
        if not self.connected or not self.sdr:
            return None
        
        try:
            # Перестройка частоты
            self.sdr.rx_lo = int(freq_hz)
            time.sleep(0.02)  # Ждем стабилизацию
            
            # Получаем сэмплы
            samples = self.sdr.rx()
            
            if samples is None or len(samples) == 0:
                return None
            
            # Анализ мощности
            power = np.mean(np.abs(samples)**2)
            power_db = 10 * np.log10(power + 1e-12)
            
            # Простой FFT анализ
            fft = np.abs(np.fft.fftshift(np.fft.fft(samples)))
            fft_db = 20 * np.log10(fft / len(samples) + 1e-12)
            
            # Поиск пика
            peak_idx = np.argmax(fft_db)
            peak_power = fft_db[peak_idx]
            
            # Расчет полосы по уровню -6dB
            threshold_6db = peak_power - 6
            above_threshold = fft_db > threshold_6db
            indices = np.where(above_threshold)[0]
            
            if len(indices) > 1:
                freq_resolution = self.sdr.sample_rate / len(samples)
                bandwidth = (indices[-1] - indices[0]) * freq_resolution
            else:
                bandwidth = 0
            
            return {
                'freq': freq_hz,
                'power_db': power_db,
                'peak_power': peak_power,
                'bandwidth': bandwidth,
                'samples': samples
            }
            
        except Exception as e:
            return None
    
    def close(self):
        """Закрытие соединения"""
        if self.sdr:
            try:
                del self.sdr
                self.connected = False
                print("[*] Соединение закрыто")
            except:
                pass

# ================= ОСНОВНОЙ КЛАСС СКАНЕРА =================
class PlutoScanner:
    def __init__(self):
        self.sdr = None
        self.profile = None
        self.log_file = None
        self.noise_level = -100  # Начальное значение
        
    def setup(self, profile_name="bugs"):
        """Инициализация с выбранным профилем"""
        if profile_name not in SCAN_PROFILES:
            raise ValueError(f"Профиль '{profile_name}' не найден!")
        
        self.profile = SCAN_PROFILES[profile_name]
        
        print("\n" + "="*60)
        print(f" ПРОФИЛЬ: {self.profile['name']}")
        print("="*60)
        print(f"Описание: {self.profile['description']}")
        print(f"Диапазон: {self.profile['freq_start']/1e6:.0f}-{self.profile['freq_end']/1e6:.0f} МГц")
        print(f"Шаг: {self.profile['step']/1e3:.0f} кГц")
        print(f"Sample rate: {self.profile['sample_rate']/1e6:.1f} МГц")
        
        # Создание контроллера
        self.sdr = PlutoSDRController()
        
        # Подключение
        if not self.sdr.connect():
            return False
        
        # Настройка параметров
        if not self.sdr.configure(
            self.profile['sample_rate'],
            self.profile['freq_start'],
            self.profile['gain']
        ):
            return False
        
        # Создание директории для логов
        os.makedirs(LOG_DIR, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(LOG_DIR, f"{profile_name}_{timestamp}.csv")
        
        return True
    
    def calibrate(self):
        """Быстрая калибровка"""
        print("\n[*] Калибровка...")
        
        # Измеряем шум на нескольких частотах
        freqs = [
            self.profile['freq_start'],
            (self.profile['freq_start'] + self.profile['freq_end']) / 2,
            self.profile['freq_end']
        ]
        
        powers = []
        for freq in freqs:
            result = self.sdr.scan_frequency(freq)
            if result:
                powers.append(result['power_db'])
                print(f"  {freq/1e6:.1f} МГц: {result['power_db']:.1f} dBFS")
        
        if powers:
            self.noise_level = np.median(powers)
            threshold = self.noise_level + self.profile['threshold_mult']
            
            print(f"\n[+] Шум: {self.noise_level:.1f} dBFS")
            print(f"[+] Порог: {threshold:.1f} dBFS")
            
            return threshold
        else:
            print("[!] Ошибка калибровки")
            return self.noise_level + self.profile['threshold_mult']
    
    def scan(self):
        """Запуск сканирования"""
        print("\n" + "="*60)
        print(" СКАНИРОВАНИЕ")
        print("="*60)
        
        # Калибровка
        threshold = self.calibrate()
        
        # Инициализация лога
        with open(self.log_file, 'w') as f:
            f.write("Timestamp,Frequency_MHz,Power_dBFS,Bandwidth_kHz\n")
        
        # Параметры сканирования
        current_freq = self.profile['freq_start']
        step = self.profile['step']
        end_freq = self.profile['freq_end']
        
        total_steps = int((end_freq - current_freq) / step)
        hits = 0
        start_time = time.time()
        
        try:
            while current_freq <= end_freq:
                # Прогресс
                step_num = int((current_freq - self.profile['freq_start']) / step)
                progress = (step_num / total_steps) * 100
                
                elapsed = time.time() - start_time
                if step_num > 0:
                    speed = step_num / elapsed
                    eta = (total_steps - step_num) / speed if speed > 0 else 0
                else:
                    speed = 0
                    eta = 0
                
                # Вывод прогресса
                bar = '█' * int(progress/4) + '░' * (25 - int(progress/4))
                print(f"\r\033[K[{bar}] {progress:.1f}% | "
                      f"{step_num}/{total_steps} | "
                      f"{current_freq/1e6:.1f} МГц | "
                      f"Найдено: {hits} | "
                      f"{speed:.1f} шаг/с | ETA: {eta:.0f}с",
                      end="", flush=True)
                
                # Сканирование
                result = self.sdr.scan_frequency(current_freq)
                
                if result and result['power_db'] > threshold:
                    hits += 1
                    freq_mhz = result['freq'] / 1e6
                    bandwidth_khz = result['bandwidth'] / 1e3
                    
                    # Вывод обнаружения
                    print(f"\n\033[92m[!] СИГНАЛ: {freq_mhz:.3f} МГц | "
                          f"{result['power_db']:.1f} dBFS | "
                          f"Полоса: {bandwidth_khz:.0f} кГц\033[0m")
                    
                    # Запись в лог
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    with open(self.log_file, 'a') as f:
                        f.write(f"{timestamp},{freq_mhz:.6f},"
                               f"{result['power_db']:.1f},{bandwidth_khz:.0f}\n")
                
                current_freq += step
                
        except KeyboardInterrupt:
            print("\n\n[!] Сканирование остановлено")
        
        # Статистика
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
        if self.sdr:
            self.sdr.close()

# ================= МЕНЮ =================
def show_menu():
    """Меню выбора профиля"""
    print("\n" + "="*60)
    print(" PlutoSDR RF Scanner v4.2")
    print("="*60)
    
    profiles = list(SCAN_PROFILES.items())
    for i, (key, profile) in enumerate(profiles, 1):
        print(f"{i}. {profile['name']}")
        print(f"   {profile['description']}")
        print(f"   {profile['freq_start']/1e6:.0f}-{profile['freq_end']/1e6:.0f} МГц")
        print()
    
    print("0. Выход")
    print("-"*60)
    
    while True:
        try:
            choice = input("Выберите профиль: ")
            if choice == '0':
                return None
            idx = int(choice) - 1
            if 0 <= idx < len(profiles):
                return profiles[idx][0]
        except:
            print("[!] Неверный выбор")

def main():
    print("""
╔════════════════════════════════════════════════════╗
║     PlutoSDR RF Scanner v4.2                      ║
║     Радиомониторинг и анализ сигналов             ║
╚════════════════════════════════════════════════════╝
    """)
    
    profile = show_menu()
    if not profile:
        return
    
    scanner = PlutoScanner()
    
    try:
        if scanner.setup(profile):
            scanner.scan()
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
    finally:
        scanner.close()

if __name__ == "__main__":
    main()
