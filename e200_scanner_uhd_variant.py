import numpy as np
import uhd
import time
import os
from datetime import datetime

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
        "description": "Весь доступный диапазон E200 (70 МГц - 6 ГГц)"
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
BUFFER_SIZE = 256 * 1024
CALIBRATION_SAMPLES = 10
LOG_DIR = "rf_scans"

# E200 диапазон (AD9361): 70 МГц - 6 ГГц
E200_FREQ_MIN = 70e6
E200_FREQ_MAX = 6000e6
# ========================================================


class E200Scanner:
    def __init__(self, args="type=e200"):
        """
        args: строка аргументов UHD
          - встроенный E200:  "type=e200"
          - по IP (E310):     "addr=192.168.10.2"
          - по серийнику:     "serial=XXXXXXX"
        """
        self.args = args
        self.usrp = None
        self.streamer = None
        self.profile = None
        self.log_file = None
        self._stream_active = False

    # ------------------------------------------------------------------
    # Инициализация
    # ------------------------------------------------------------------
    def setup(self, profile_name="tempest"):
        if profile_name not in SCAN_PROFILES:
            raise ValueError(f"Профиль '{profile_name}' не найден!")

        self.profile = SCAN_PROFILES[profile_name]

        print(f"[*] Загрузка профиля: {self.profile['name']}")
        print(f"[*] {self.profile['description']}")
        print(f"[*] Подключение к USRP E200 ({self.args})...")

        try:
            self.usrp = uhd.usrp.MultiUSRP(self.args)
        except Exception as e:
            print(f"[!] Ошибка подключения: {e}")
            print("[!] Убедитесь, что uhd (python-uhd) установлен и устройство доступно")
            exit(1)

        # Проверка диапазона частот
        freq_start = max(self.profile['freq_start'], E200_FREQ_MIN)
        freq_end   = min(self.profile['freq_end'],   E200_FREQ_MAX)
        if freq_start > freq_end:
            print(f"[!] Диапазон {self.profile['freq_start']/1e6:.0f}-{self.profile['freq_end']/1e6:.0f} МГц "
                  f"выходит за пределы E200 (70-6000 МГц)")
            exit(1)
        self.profile = dict(self.profile)  # копия, чтобы не менять оригинал
        self.profile['freq_start'] = freq_start
        self.profile['freq_end']   = freq_end

        # Настройка канала 0
        self.usrp.set_rx_rate(self.profile['sample_rate'], 0)
        self.usrp.set_rx_gain(self.profile['gain'], 0)
        self.usrp.set_rx_bandwidth(self.profile['sample_rate'], 0)
        self.usrp.set_rx_antenna("RX2", 0)  # или "TX/RX"

        # Первоначальная настройка частоты
        self._tune(self.profile['freq_start'])

        # Создаём стример (формат: complex float32)
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = [0]
        self.streamer = self.usrp.get_rx_stream(stream_args)

        print(f"[+] USRP E200 подключен:")
        print(f"    Диапазон: {self.profile['freq_start']/1e6:.1f} - {self.profile['freq_end']/1e6:.1f} МГц")
        print(f"    Шаг: {self.profile['step']/1e3:.1f} кГц")
        print(f"    Sample rate: {self.usrp.get_rx_rate(0)/1e6:.3f} МГц")
        print(f"    Gain: {self.usrp.get_rx_gain(0):.1f} dB")

        # Создаём директорию логов
        os.makedirs(LOG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(LOG_DIR, f"{profile_name}_{timestamp}.txt")

    # ------------------------------------------------------------------
    # Внутренние хелперы
    # ------------------------------------------------------------------
    def _tune(self, freq_hz):
        """Перестройка частоты через tune_request."""
        tune_req = uhd.libpyuhd.types.tune_request(freq_hz)
        self.usrp.set_rx_freq(tune_req, 0)

    def _start_stream(self):
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        self.streamer.issue_stream_cmd(stream_cmd)
        self._stream_active = True

    def _stop_stream(self):
        if self._stream_active:
            stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
            self.streamer.issue_stream_cmd(stream_cmd)
            self._stream_active = False

    def _recv_samples(self, num_samples=None):
        """Принять num_samples сэмплов и вернуть как numpy-массив complex64."""
        if num_samples is None:
            num_samples = BUFFER_SIZE

        buf = np.zeros(num_samples, dtype=np.complex64)
        metadata = uhd.types.RXMetadata()
        received = 0
        max_samps_per_call = self.streamer.get_max_num_samps()

        while received < num_samples:
            to_recv = min(max_samps_per_call, num_samples - received)
            chunk = np.zeros(to_recv, dtype=np.complex64)
            n = self.streamer.recv(chunk, metadata, 3.0)
            if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
                break
            buf[received:received + n] = chunk[:n]
            received += n

        return buf[:received]

    # ------------------------------------------------------------------
    # Сканирование частот
    # ------------------------------------------------------------------
    def scan_frequency(self, freq_hz):
        """Простое сканирование — возвращает среднюю мощность в dBFS."""
        self._stop_stream()
        self._tune(freq_hz)
        time.sleep(0.05)          # пауза на перестройку LO
        self._start_stream()
        time.sleep(0.02)          # выброс переходного процесса

        samples = self._recv_samples(BUFFER_SIZE)
        power = np.mean(np.abs(samples) ** 2)
        return 10 * np.log10(power + 1e-12)

    def scan_frequency_spectrum(self, freq_hz):
        """FFT-сканирование — возвращает dict с подробной статистикой."""
        self._stop_stream()
        self._tune(freq_hz)
        time.sleep(0.05)
        self._start_stream()
        time.sleep(0.02)

        samples = self._recv_samples(BUFFER_SIZE)

        fft_data = np.fft.fftshift(np.fft.fft(samples))
        power_spectrum = 20 * np.log10(np.abs(fft_data) + 1e-12)

        max_power  = np.max(power_spectrum)
        mean_power = np.mean(power_spectrum)
        peak_idx   = np.argmax(power_spectrum)

        freq_resolution = self.usrp.get_rx_rate(0) / len(samples)
        peak_offset = (peak_idx - len(samples) // 2) * freq_resolution
        peak_freq   = freq_hz + peak_offset

        return {
            'max_power':  max_power,
            'mean_power': mean_power,
            'peak_freq':  peak_freq,
            'spectrum':   power_spectrum,
        }

    # ------------------------------------------------------------------
    # Калибровка
    # ------------------------------------------------------------------
    def calibrate_noise(self):
        print("[*] Калибровка уровня шума...")
        noise_levels = []

        freq_range = np.linspace(
            self.profile['freq_start'],
            self.profile['freq_end'],
            CALIBRATION_SAMPLES
        )

        for freq in freq_range:
            power = self.scan_frequency(freq)
            noise_levels.append(power)
            print(f"  {freq/1e6:.1f} МГц: {power:.1f} dBFS")

        median_noise = np.median(noise_levels)
        std_noise    = np.std(noise_levels)
        threshold    = median_noise + self.profile['threshold_mult'] * std_noise

        print(f"[+] Медианный шум: {median_noise:.1f} dBFS")
        print(f"[+] Стандартное отклонение: {std_noise:.1f} dB")
        print(f"[+] Порог обнаружения: {threshold:.1f} dBFS")
        print("-" * 60)

        return median_noise, std_noise, threshold

    # ------------------------------------------------------------------
    # Идентификация и логирование
    # ------------------------------------------------------------------
    def identify_signal(self, freq_hz, _power_db=None):
        f = freq_hz / 1e6
        if   88   <= f <= 108:    return "FM радио"
        elif 108  <= f <= 137:    return "Авиация VHF"
        elif 137  <= f <= 138:    return "Метеоспутники (NOAA)"
        elif 400  <= f <= 470:    return "UHF PMR/LPD/CB"
        elif 860  <= f <= 960:    return "GSM-900"
        elif 1710 <= f <= 1880:   return "GSM-1800/DCS"
        elif 1920 <= f <= 2170:   return "3G UMTS"
        elif 2400 <= f <= 2483.5: return "Wi-Fi/Bluetooth 2.4G"
        elif 5150 <= f <= 5850:   return "Wi-Fi 5GHz"
        else:                     return "Неизвестный"

    def save_hit(self, freq_hz, power_db, threshold, extra_info=""):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        freq_mhz  = freq_hz / 1e6
        delta     = power_db - threshold

        line = f"{freq_mhz:.3f} МГц | {power_db:.1f} dBFS | +{delta:.1f} dB | {timestamp}"
        if extra_info:
            line += f" | {extra_info}"
        line += "\n"

        with open(self.log_file, 'a') as f:
            f.write(line)

        print(f"\n\033[92m[!] СИГНАЛ: {freq_mhz:.3f} МГц ({power_db:.1f} dBFS, +{delta:.1f} dB)\033[0m")
        if extra_info:
            print(f"    {extra_info}")

    # ------------------------------------------------------------------
    # Основной цикл сканирования
    # ------------------------------------------------------------------
    def run_scan(self, use_fft=False):
        print("=" * 60)
        print(f" RF SCANNER (E200) - {self.profile['name']}")
        print("=" * 60)

        noise_median, noise_std, threshold = self.calibrate_noise()

        with open(self.log_file, 'w') as f:
            f.write(f"# RF Scan E200 - {self.profile['name']}\n")
            f.write(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Диапазон: {self.profile['freq_start']/1e6:.1f}-{self.profile['freq_end']/1e6:.1f} МГц\n")
            f.write(f"# Шаг: {self.profile['step']/1e3} кГц\n")
            f.write(f"# Sample rate: {self.usrp.get_rx_rate(0)/1e6:.3f} МГц\n")
            f.write(f"# Gain: {self.usrp.get_rx_gain(0):.1f} dB\n")
            f.write(f"# Порог: {threshold:.1f} dBFS\n")
            f.write(f"# {'='*50}\n\n")

        hits         = 0
        current_freq = self.profile['freq_start']
        total_steps  = int((self.profile['freq_end'] - self.profile['freq_start']) / self.profile['step'])
        start_time   = time.time()

        try:
            step_num = 0
            while current_freq <= self.profile['freq_end']:
                progress = (current_freq - self.profile['freq_start']) / \
                           (self.profile['freq_end'] - self.profile['freq_start']) * 100

                elapsed = time.time() - start_time
                if step_num > 0:
                    eta_sec = (elapsed / step_num) * (total_steps - step_num)
                    eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_sec))
                else:
                    eta_str = "расчёт..."

                print(f"\rПрогресс: {progress:.1f}% [{step_num}/{total_steps}] | "
                      f"{current_freq/1e6:.3f} МГц | Найдено: {hits} | ETA: {eta_str}    ",
                      end="", flush=True)

                if use_fft:
                    result = self.scan_frequency_spectrum(current_freq)
                    power  = result['max_power']
                    if power > threshold:
                        sig_type = self.identify_signal(result['peak_freq'])
                        extra    = f"Тип: {sig_type}, Пик: {result['peak_freq']/1e6:.3f} МГц"
                        self.save_hit(current_freq, power, threshold, extra)
                        hits += 1
                else:
                    power = self.scan_frequency(current_freq)
                    if power > threshold:
                        sig_type = self.identify_signal(current_freq)
                        self.save_hit(current_freq, power, threshold, f"Тип: {sig_type}")
                        hits += 1

                current_freq += self.profile['step']
                step_num     += 1

        except KeyboardInterrupt:
            print("\n\n[!] Сканирование прервано")

        finally:
            self._stop_stream()

        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"[+] Завершено за {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
        print(f"[+] Найдено сигналов: {hits}")
        print(f"[+] Лог: {self.log_file}")
        print("=" * 60)

    # ------------------------------------------------------------------
    def close(self):
        self._stop_stream()
        # MultiUSRP освобождается сборщиком мусора; явного close нет в UHD Python API


# ===========================
#  Меню
# ===========================
def show_menu():
    print("\n" + "=" * 60)
    print(" USRP E200 RF Scanner - Выберите режим сканирования:")
    print("=" * 60)

    profiles_list = list(SCAN_PROFILES.items())
    for i, (key, profile) in enumerate(profiles_list, 1):
        print(f"{i}. {profile['name']}")
        print(f"   {profile['description']}")
        print(f"   Диапазон: {profile['freq_start']/1e6:.0f}-{profile['freq_end']/1e6:.0f} МГц")
        print()

    while True:
        try:
            choice = input(f"Выберите профиль (1-{len(profiles_list)}): ")
            idx = int(choice) - 1
            if 0 <= idx < len(profiles_list):
                return profiles_list[idx][0]
            print("[!] Неверный выбор")
        except (ValueError, KeyboardInterrupt):
            print("\n[!] Отмена")
            exit(0)


# ===========================
#  Точка входа
# ===========================
def main():
    print("""
╔═══════════════════════════════════════════════════════════╗
║       USRP E200 Universal RF Scanner v2.0                 ║
║   Многопрофильный сканер радиочастотного спектра         ║
║   AD9361 | 70 МГц - 6 ГГц | UHD Python API              ║
╚═══════════════════════════════════════════════════════════╝
    """)

    # Аргументы подключения к устройству
    print("Аргументы подключения:")
    print("  1. Встроенный E200/E310          (type=e200)")
    print("  2. По IP (E310 по сети)          (addr=192.168.10.2)")
    print("  3. Свой аргумент UHD")
    try:
        dev_choice = input("Выберите (1/2/3, по умолчанию 1): ").strip() or "1"
        if dev_choice == "2":
            ip = input("IP адрес устройства: ").strip()
            device_args = f"addr={ip}"
        elif dev_choice == "3":
            device_args = input("Аргументы UHD: ").strip()
        else:
            device_args = "type=e200"
    except KeyboardInterrupt:
        print("\n[!] Отмена")
        return

    profile = show_menu()

    print("\nДополнительные опции:")
    print("  1. Простое сканирование (быстрее)")
    print("  2. С FFT-анализом (медленнее, но точнее)")
    try:
        mode    = input("Режим (1/2, по умолчанию 1): ").strip() or "1"
        use_fft = (mode == "2")
    except KeyboardInterrupt:
        print("\n[!] Отмена")
        return

    if profile == "custom":
        try:
            start = float(input("Начальная частота (МГц): ")) * 1e6
            end   = float(input("Конечная частота (МГц): ")) * 1e6
            step  = float(input("Шаг сканирования (кГц): ")) * 1e3
            SCAN_PROFILES['custom']['freq_start'] = start
            SCAN_PROFILES['custom']['freq_end']   = end
            SCAN_PROFILES['custom']['step']       = step
        except (ValueError, KeyboardInterrupt):
            print("\n[!] Ошибка ввода")
            return

    scanner = E200Scanner(args=device_args)
    try:
        scanner.setup(profile)
        scanner.run_scan(use_fft=use_fft)
    finally:
        scanner.close()


if __name__ == "__main__":
    main()
