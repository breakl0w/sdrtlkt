import numpy as np
import adi
import time
import os
import sys
from datetime import datetime
import json

# ================= ПРОФИЛИ СКАНИРОВАНИЯ =================
SCAN_PROFILES = {
    "tempest": {
        "name": "TEMPEST - Утечки от мониторов/компьютеров",
        "freq_start": 50e6,
        "freq_end": 1500e6,
        "step": 250e3,
        "threshold_mult": 5,
        "sample_rate": 2.048e6,
        "gain": 40,
        "description": "Поиск электромагнитных излучений от дисплеев и оборудования"
    },
    "bugs": {
        "name": "Поиск жучков/прослушки",
        "freq_start": 80e6,
        "freq_end": 6000e6,
        "step": 500e3,
        "threshold_mult": 7,
        "sample_rate": 2.5e6,
        "gain": 50,
        "description": "GSM/3G/4G/5G жучки, радиомикрофоны, скрытые камеры"
    },
    "wifi": {
        "name": "Wi-Fi/Bluetooth анализ",
        "freq_start": 2400e6,
        "freq_end": 2500e6,
        "step": 1e6,
        "threshold_mult": 4,
        "sample_rate": 20e6,
        "gain": 35,
        "description": "2.4 ГГц ISM диапазон - Wi-Fi, BT, IoT"
    },
    "wifi_5g": {
        "name": "Wi-Fi 5 GHz",
        "freq_start": 5150e6,
        "freq_end": 5850e6,
        "step": 5e6,
        "threshold_mult": 4,
        "sample_rate": 20e6,
        "gain": 40,
        "description": "5 ГГц Wi-Fi каналы"
    },
    "drones": {
        "name": "Поиск дронов",
        "freq_start": 900e6,
        "freq_end": 5800e6,
        "step": 2e6,
        "threshold_mult": 6,
        "sample_rate": 10e6,
        "gain": 45,
        "description": "Частоты FPV-дронов: 900MHz, 1.2/2.4/5.8 GHz"
    },
    "gsm": {
        "name": "GSM/LTE сети",
        "freq_start": 800e6,
        "freq_end": 2700e6,
        "step": 200e3,
        "threshold_mult": 5,
        "sample_rate": 10e6,
        "gain": 40,
        "description": "Сотовые сети: GSM 900/1800, 3G, LTE"
    },
    "radio": {
        "name": "FM/AM радио + авиация",
        "freq_start": 88e6,
        "freq_end": 140e6,
        "step": 100e3,
        "threshold_mult": 3,
        "sample_rate": 2e6,
        "gain": 30,
        "description": "FM вещание (88-108), авиация (108-137)"
    },
    "full": {
        "name": "Полное сканирование",
        "freq_start": 70e6,
        "freq_end": 6000e6,
        "step": 1e6,
        "threshold_mult": 6,
        "sample_rate": 10e6,
        "gain": 40,
        "description": "Весь доступный диапазон PlutoSDR"
    },
    "custom": {
        "name": "Пользовательский диапазон",
        "freq_start": 400e6,
        "freq_end": 500e6,
        "step": 100e3,
        "threshold_mult": 5,
        "sample_rate": 2e6,
        "gain": 35,
        "description": "Настраиваемый диапазон"
    }
}

# Глобальные настройки
BUFFER_SIZE = 256*1024
CALIBRATION_SAMPLES = 5
LOG_DIR = "rf_scans"
# ========================================================

class PlutoScanner:
    def __init__(self, uri="ip:192.168.1.10"):
        self.uri = uri
        self.sdr = None
        self.profile = None
        self.log_file = None
        
    def check_connection(self):
        """Проверка подключения к устройству"""
        print("[*] Проверка подключения...")
        
        # Пробуем разные URI
        uris_to_try = [
            self.uri,
            "ip:192.168.2.1",  # Альтернативный IP
            "usb:1.2.5",        # USB подключение
            "local:",            # Локальное устройство
        ]
        
        for test_uri in uris_to_try:
            try:
                print(f"  Пробую: {test_uri}")
                test_sdr = adi.Pluto(test_uri)
                print(f"  [+] Успешно подключился к {test_uri}")
                
                # Получаем информацию об устройстве
                print(f"  Устройство: {test_sdr._ctx.name}")
                print(f"  Уникальный ID: {test_sdr._ctx.attrs['hw_id']}")
                
                del test_sdr
                self.uri = test_uri
                return True
                
            except Exception as e:
                print(f"  [-] Ошибка: {e}")
                continue
        
        return False
    
    def setup(self, profile_name="tempest"):
        """Инициализация с выбранным профилем"""
        if profile_name not in SCAN_PROFILES:
            raise ValueError(f"Профиль '{profile_name}' не найден!")
        
        self.profile = SCAN_PROFILES[profile_name]
        
        print(f"\n[*] Загрузка профиля: {self.profile['name']}")
        print(f"[*] {self.profile['description']}")
        
        # Проверяем подключение
        if not self.check_connection():
            print("[!] Не удалось подключиться к PlutoSDR")
            print("[!] Проверьте:")
            print("    1. Подключен ли USB кабель")
            print("    2. Питание устройства (светодиод должен гореть)")
            print("    3. Драйверы (libiio, pyadi-iio)")
            print("    4. IP адрес (по умолчанию 192.168.1.10 или 192.168.2.1)")
            
            choice = input("\nХотите продолжить с эмуляцией? (y/n): ")
            if choice.lower() == 'y':
                print("[*] Запуск в режиме эмуляции (тестовые данные)")
                return self.setup_emulation(profile_name)
            else:
                sys.exit(1)
        
        print("[*] Подключение к PlutoSDR...")
        
        try:
            self.sdr = adi.Pluto(self.uri)
            
            # Проверяем, что устройство отвечает
            try:
                self.sdr.sample_rate
                print("[+] Устройство отвечает")
            except:
                print("[!] Устройство не отвечает на запросы")
                return self.setup_emulation(profile_name)
            
            # Настройка параметров
            self.sdr.sample_rate = int(self.profile['sample_rate'])
            print(f"  Sample rate установлен: {self.sdr.sample_rate/1e6:.2f} МГц")
            
            self.sdr.rx_lo = int(self.profile['freq_start'])
            print(f"  LO установлен: {self.sdr.rx_lo/1e6:.2f} МГц")
            
            self.sdr.rx_rf_bandwidth = int(min(self.profile['sample_rate'], 20e6))
            print(f"  RF bandwidth: {self.sdr.rx_rf_bandwidth/1e6:.2f} МГц")
            
            self.sdr.rx_buffer_size = BUFFER_SIZE
            print(f"  Buffer size: {self.sdr.rx_buffer_size}")
            
            self.sdr.gain_control_mode_chan0 = "manual"
            self.sdr.rx_hardwaregain_chan0 = self.profile['gain']
            print(f"  Gain: {self.sdr.rx_hardwaregain_chan0} dB")
            
            # Дополнительные настройки для Pluto+
            try:
                # Пытаемся включить все каналы если есть
                self.sdr._rx_channel.attrs["voltage0"].attrs["rf_port_select"].value = "A_BALANCED"
                print("[+] Включен балансный режим")
            except:
                pass
            
            print(f"\n[+] PlutoSDR успешно настроен:")
            print(f"    Диапазон: {self.profile['freq_start']/1e6:.1f} - {self.profile['freq_end']/1e6:.1f} МГц")
            print(f"    Шаг: {self.profile['step']/1e3:.1f} кГц")
            
            # Создаем директорию для логов
            os.makedirs(LOG_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = os.path.join(LOG_DIR, f"{profile_name}_{timestamp}.txt")
            
            return True
            
        except Exception as e:
            print(f"[!] Ошибка при настройке: {e}")
            import traceback
            traceback.print_exc()
            
            print("[!] Пробуем эмуляцию...")
            return self.setup_emulation(profile_name)
    
    def setup_emulation(self, profile_name):
        """Режим эмуляции для тестирования"""
        print("\n[*] Запуск в режиме ЭМУЛЯЦИИ")
        self.profile = SCAN_PROFILES[profile_name]
        self.emulation_mode = True
        
        os.makedirs(LOG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(LOG_DIR, f"{profile_name}_EMUL_{timestamp}.txt")
        
        print(f"[+] Эмуляция запущена. Лог: {self.log_file}")
        return True
    
    def scan_frequency(self, freq_hz):
        """Сканирование одной частоты"""
        if hasattr(self, 'emulation_mode') and self.emulation_mode:
            # Эмуляция данных
            time.sleep(0.01)
            # Генерируем случайные сигналы с некоторыми пиками
            noise = np.random.normal(-70, 5)
            if np.random.random() < 0.05:  # 5% шанс сигнала
                return noise + 20
            return noise
        
        try:
            self.sdr.rx_lo = int(freq_hz)
            time.sleep(0.02)  # Даем время PLL
            
            samples = self.sdr.rx()
            power = np.mean(np.abs(samples)**2)
            power_db = 10 * np.log10(power + 1e-12)
            
            return power_db
            
        except Exception as e:
            print(f"\n[!] Ошибка сканирования на {freq_hz/1e6:.3f} МГц: {e}")
            return -100  # Возвращаем очень низкий уровень при ошибке
    
    def scan_frequency_spectrum(self, freq_hz):
        """Сканирование с анализом спектра (FFT)"""
        if hasattr(self, 'emulation_mode') and self.emulation_mode:
            # Эмуляция данных
            time.sleep(0.02)
            # Создаем искусственный спектр
            spectrum_length = 1024
            noise_floor = -80
            spectrum = np.random.normal(noise_floor, 5, spectrum_length)
            
            # Добавляем случайный пик
            peak_idx = np.random.randint(0, spectrum_length)
            peak_power = noise_floor + 20 + np.random.normal(0, 3)
            spectrum[peak_idx] = peak_power
            
            peak_offset = (peak_idx - spectrum_length//2) * (self.profile['sample_rate'] / spectrum_length)
            peak_freq = freq_hz + peak_offset
            
            return {
                'max_power': peak_power,
                'mean_power': np.mean(spectrum),
                'peak_freq': peak_freq,
                'spectrum': spectrum
            }
        
        try:
            self.sdr.rx_lo = int(freq_hz)
            time.sleep(0.02)
            
            samples = self.sdr.rx()
            
            # FFT анализ
            fft = np.fft.fftshift(np.fft.fft(samples))
            power_spectrum = 20 * np.log10(np.abs(fft) + 1e-12)
            
            # Статистика по спектру
            max_power = np.max(power_spectrum)
            mean_power = np.mean(power_spectrum)
            peak_idx = np.argmax(power_spectrum)
            
            # Частота пика относительно центральной
            freq_resolution = self.profile['sample_rate'] / len(samples)
            peak_offset = (peak_idx - len(samples)//2) * freq_resolution
            peak_freq = freq_hz + peak_offset
            
            return {
                'max_power': max_power,
                'mean_power': mean_power,
                'peak_freq': peak_freq,
                'spectrum': power_spectrum
            }
            
        except Exception as e:
            print(f"\n[!] Ошибка FFT сканирования: {e}")
            return {
                'max_power': -100,
                'mean_power': -100,
                'peak_freq': freq_hz,
                'spectrum': np.array([-100])
            }
    
    def calibrate_noise(self):
        """Калибровка шума"""
        if hasattr(self, 'emulation_mode') and self.emulation_mode:
            print("[*] Эмуляция: калибровка шума")
            return -70, 5, -55
        
        print("[*] Калибровка уровня шума...")
        noise_levels = []
        
        freq_range = np.linspace(
            self.profile['freq_start'],
            min(self.profile['freq_start'] + 50e6, self.profile['freq_end']),  # Сканируем первые 50 МГц
            CALIBRATION_SAMPLES
        )
        
        for freq in freq_range:
            power = self.scan_frequency(freq)
            noise_levels.append(power)
            print(f"  {freq/1e6:.1f} МГц: {power:.1f} dBFS")
        
        if not noise_levels:
            print("[!] Ошибка калибровки, использую значения по умолчанию")
            return -70, 5, -55
        
        median_noise = np.median(noise_levels)
        std_noise = np.std(noise_levels)
        threshold = median_noise + self.profile['threshold_mult'] * std_noise
        
        print(f"[+] Медианный шум: {median_noise:.1f} dBFS")
        print(f"[+] Стандартное отклонение: {std_noise:.1f} dB")
        print(f"[+] Порог обнаружения: {threshold:.1f} dBFS")
        print("-" * 60)
        
        return median_noise, std_noise, threshold
    
    def save_hit(self, freq_hz, power_db, threshold, extra_info=""):
        """Сохранение обнаруженного сигнала"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        freq_mhz = freq_hz / 1e6
        delta = power_db - threshold
        
        line = f"{freq_mhz:.3f} МГц | {power_db:.1f} dBFS | +{delta:.1f} dB | {timestamp}"
        if extra_info:
            line += f" | {extra_info}"
        line += "\n"
        
        with open(self.log_file, 'a') as f:
            f.write(line)
        
        print(f"\n\033[92m[!] СИГНАЛ: {freq_mhz:.3f} МГц ({power_db:.1f} dBFS, +{delta:.1f} dB)\033[0m")
        if extra_info:
            print(f"    {extra_info}")
    
    def identify_signal(self, freq_hz, power_db):
        """Попытка идентификации типа сигнала по частоте"""
        freq_mhz = freq_hz / 1e6
        
        # Базы известных диапазонов
        if 88 <= freq_mhz <= 108:
            return "FM радио"
        elif 108 <= freq_mhz <= 137:
            return "Авиация VHF"
        elif 137 <= freq_mhz <= 138:
            return "Метеоспутники (NOAA)"
        elif 400 <= freq_mhz <= 470:
            return "UHF PMR/LPD/CB"
        elif 860 <= freq_mhz <= 960:
            return "GSM-900"
        elif 1710 <= freq_mhz <= 1880:
            return "GSM-1800/DCS"
        elif 1920 <= freq_mhz <= 2170:
            return "3G UMTS"
        elif 2400 <= freq_mhz <= 2483.5:
            return "Wi-Fi/Bluetooth 2.4G"
        elif 5150 <= freq_mhz <= 5850:
            return "Wi-Fi 5GHz"
        else:
            return "Неизвестный"
    
    def run_scan(self, use_fft=False):
        """Запуск сканирования"""
        print("=" * 60)
        mode_str = "ЭМУЛЯЦИЯ" if hasattr(self, 'emulation_mode') else "РЕАЛЬНЫЙ РЕЖИМ"
        print(f" RF SCANNER - {self.profile['name']} [{mode_str}]")
        print("=" * 60)
        
        # Калибровка
        noise_median, noise_std, threshold = self.calibrate_noise()
        
        # Сохранение метаданных
        with open(self.log_file, 'w') as f:
            f.write(f"# RF Scan - {self.profile['name']}\n")
            f.write(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Режим: {mode_str}\n")
            f.write(f"# Диапазон: {self.profile['freq_start']/1e6}-{self.profile['freq_end']/1e6} МГц\n")
            f.write(f"# Шаг: {self.profile['step']/1e3} кГц\n")
            f.write(f"# Порог: {threshold:.1f} dBFS\n")
            f.write(f"# " + "="*50 + "\n\n")
        
        # Сканирование
        hits = 0
        current_freq = self.profile['freq_start']
        total_steps = int((self.profile['freq_end'] - self.profile['freq_start']) / self.profile['step'])
        start_time = time.time()
        
        try:
            while current_freq <= self.profile['freq_end']:
                progress = (current_freq - self.profile['freq_start']) / \
                          (self.profile['freq_end'] - self.profile['freq_start']) * 100
                step_num = int((current_freq - self.profile['freq_start']) / self.profile['step'])
                elapsed = time.time() - start_time
                
                if step_num > 0:
                    eta_seconds = (elapsed / step_num) * (total_steps - step_num)
                    eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
                else:
                    eta_str = "расчет..."
                
                print(f"\rПрогресс: {progress:.1f}% [{step_num}/{total_steps}] | "
                      f"{current_freq/1e6:.3f} МГц | Найдено: {hits} | ETA: {eta_str}    ",
                      end="", flush=True)
                
                if use_fft:
                    result = self.scan_frequency_spectrum(current_freq)
                    power = result['max_power']
                    
                    if power > threshold:
                        signal_type = self.identify_signal(result['peak_freq'], power)
                        extra = f"Тип: {signal_type}, Пик: {result['peak_freq']/1e6:.3f} МГц"
                        self.save_hit(current_freq, power, threshold, extra)
                        hits += 1
                else:
                    power = self.scan_frequency(current_freq)
                    
                    if power > threshold:
                        signal_type = self.identify_signal(current_freq, power)
                        self.save_hit(current_freq, power, threshold, f"Тип: {signal_type}")
                        hits += 1
                
                current_freq += self.profile['step']
                
        except KeyboardInterrupt:
            print("\n\n[!] Сканирование прервано")
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"[+] Завершено за {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
        print(f"[+] Найдено сигналов: {hits}")
        print(f"[+] Лог: {self.log_file}")
        print("="*60)
    
    def close(self):
        """Очистка ресурсов"""
        if self.sdr and not hasattr(self, 'emulation_mode'):
            try:
                del self.sdr
                print("[*] Ресурсы освобождены")
            except:
                pass

def show_menu():
    """Меню выбора профиля"""
    print("\n" + "="*60)
    print(" PlutoSDR RF Scanner - Выберите режим сканирования:")
    print("="*60)
    
    profiles_list = list(SCAN_PROFILES.items())
    for i, (key, profile) in enumerate(profiles_list, 1):
        print(f"{i}. {profile['name']}")
        print(f"   {profile['description']}")
        print(f"   Диапазон: {profile['freq_start']/1e6:.0f}-{profile['freq_end']/1e6:.0f} МГц")
        print()
    
    while True:
        try:
            choice = input("Выберите профиль (1-{}): ".format(len(profiles_list)))
            idx = int(choice) - 1
            if 0 <= idx < len(profiles_list):
                return profiles_list[idx][0]
            else:
                print("[!] Неверный выбор")
        except (ValueError, KeyboardInterrupt):
            print("\n[!] Отмена")
            return None

def test_connection():
    """Тест подключения к PlutoSDR"""
    print("\n[*] Тест подключения к PlutoSDR...")
    
    try:
        # Пробуем разные URI
        uris = ["ip:192.168.1.10", "ip:192.168.2.1", "usb:"]
        
        for uri in uris:
            try:
                print(f"  Пробую {uri}...")
                sdr = adi.Pluto(uri)
                print(f"  [+] Успешно: {uri}")
                print(f"  Устройство: {sdr._ctx.name}")
                print(f"  Сэмпл рейт: {sdr.sample_rate}")
                del sdr
                return True
            except:
                continue
        
        print("[!] Не удалось подключиться ни по одному URI")
        return False
        
    except Exception as e:
        print(f"[!] Ошибка: {e}")
        return False

def main():
    print("""
╔═══════════════════════════════════════════════════════════╗
║          PlutoSDR Universal RF Scanner v2.0               ║
║  Многопрофильный сканер радиочастотного спектра          ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Сначала тестируем подключение
    if not test_connection():
        print("\n[!] ВНИМАНИЕ: Не удалось подключиться к PlutoSDR")
        print("    Возможные причины:")
        print("    1. Устройство не подключено по USB")
        print("    2. Не установлены драйверы")
        print("    3. Неправильный IP адрес")
        print("\n    Проверьте:")
        print("    - 'lsusb | grep Analog' - должно показывать устройство")
        print("    - 'iio_info -s' - должно показывать PlutoSDR")
        print("    - 'ping 192.168.1.10' - должен быть доступен")
        
        choice = input("\nПродолжить в режиме эмуляции? (y/n): ")
        if choice.lower() != 'y':
            return
    
    # Выбор профиля
    profile = show_menu()
    if not profile:
        return
    
    # Опции
    print("\nДополнительные опции:")
    print("1. Простое сканирование (быстрее)")
    print("2. С FFT-анализом (медленнее, но точнее)")
    
    try:
        mode = input("Режим (1/2, по умолчанию 1): ").strip() or "1"
        use_fft = (mode == "2")
    except KeyboardInterrupt:
        print("\n[!] Отмена")
        return
    
    # Настройка пользовательского диапазона
    if profile == "custom":
        try:
            start = float(input("Начальная частота (МГц): ")) * 1e6
            end = float(input("Конечная частота (МГц): ")) * 1e6
            step = float(input("Шаг сканирования (кГц): ")) * 1e3
            
            SCAN_PROFILES['custom']['freq_start'] = start
            SCAN_PROFILES['custom']['freq_end'] = end
            SCAN_PROFILES['custom']['step'] = step
        except (ValueError, KeyboardInterrupt):
            print("\n[!] Ошибка ввода")
            return
    
    # Запуск сканирования
    scanner = PlutoScanner()
    
    try:
        if scanner.setup(profile):
            scanner.run_scan(use_fft=use_fft)
    except KeyboardInterrupt:
        print("\n\n[!] Прерывание пользователя")
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        import traceback
        traceback.print_exc()
    finally:
        scanner.close()

if __name__ == "__main__":
    main()
