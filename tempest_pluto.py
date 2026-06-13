import numpy as np
import adi
import time
import os
from datetime import datetime

# ================= НАСТРОЙКИ =================
FREQ_START = 325e6      # 325 МГц (минимум для Pluto)
FREQ_END = 1500e6       # 1.5 ГГц (можно до 3.8 ГГц, но для TEMPEST обычно достаточно)
STEP_HZ = 250e3         # Шаг сканирования (250 кГц)
THRESHOLD_MULTIPLIER = 5 # Чувствительность
SAMPLE_RATE = 2.048e6   # Частота дискретизации (Pluto поддерживает до 61.44 MHz)
RX_GAIN = 30            # Усиление приемника (0-73 dB для Pluto)
BUFFER_SIZE = 256*1024  # Размер буфера (степень 2)

LOG_FILE = "tempest_pluto_frequencies.txt"
CALIBRATION_SAMPLES = 10
# =============================================

def setup_pluto(uri="ip:192.168.1.10"):
    """Инициализация PlutoSDR"""
    try:
        print("[*] Подключение к PlutoSDR...")
        sdr = adi.Pluto(uri)
        
        # Настройка RX (приемник)
        sdr.sample_rate = int(SAMPLE_RATE)
        sdr.rx_lo = int(FREQ_START)  # Локальный осциллятор
        sdr.rx_rf_bandwidth = int(SAMPLE_RATE)  # Полоса пропускания
        sdr.rx_buffer_size = BUFFER_SIZE
        sdr.gain_control_mode_chan0 = "manual"  # Ручной режим усиления
        sdr.rx_hardwaregain_chan0 = RX_GAIN  # Установка усиления
        
        print(f"[+] PlutoSDR инициализирован:")
        print(f"    Sample rate: {sdr.sample_rate/1e6} МГц")
        print(f"    RX Gain: {sdr.rx_hardwaregain_chan0} dB")
        print(f"    Buffer: {sdr.rx_buffer_size} samples")
        print(f"    URI: {uri}")
        
        return sdr
    except Exception as e:
        print(f"[!] Ошибка подключения к PlutoSDR: {e}")
        print("[!] Проверьте:")
        print("    - PlutoSDR подключен по USB")
        print("    - Установлен pyadi-iio: pip install pyadi-iio")
        print("    - Правильный URI (по умолчанию ip:192.168.2.1)")
        exit(1)

def scan_frequency(sdr, freq_hz):
    """Сканирует одну точку и возвращает среднюю мощность сигнала"""
    sdr.rx_lo = int(freq_hz)
    time.sleep(0.02)  # Pluto нужно чуть больше времени на перестройку
    
    # Читаем IQ-данные (комплексные сэмплы)
    samples = sdr.rx()
    
    # Вычисляем мощность сигнала (для комплексных данных)
    power = np.mean(np.abs(samples)**2)
    power_db = 10 * np.log10(power + 1e-12)
    
    return power_db

def calibrate_noise_floor(sdr, num_samples=CALIBRATION_SAMPLES):
    """Калибровка: измеряет средний уровень шума"""
    print("[*] Калибровка уровня шума...")
    noise_levels = []
    
    freq_range = np.linspace(FREQ_START, FREQ_END, num_samples)
    
    for freq in freq_range:
        power = scan_frequency(sdr, freq)
        noise_levels.append(power)
        print(f"  {freq/1e6:.1f} МГц: {power:.1f} dBFS")
    
    median_noise = np.median(noise_levels)
    std_noise = np.std(noise_levels)
    
    print(f"[+] Медианный шум: {median_noise:.1f} dBFS")
    print(f"[+] Стандартное отклонение: {std_noise:.1f} dB")
    print(f"[+] Порог обнаружения: {median_noise + THRESHOLD_MULTIPLIER * std_noise:.1f} dBFS")
    print("-" * 60)
    
    return median_noise, std_noise

def save_hit(freq_hz, power_db, threshold, filename=LOG_FILE):
    """Сохраняет найденную частоту в файл"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    freq_mhz = freq_hz / 1e6
    delta = power_db - threshold
    
    line = f"{freq_mhz:.3f} МГц | {power_db:.1f} dBFS | +{delta:.1f} dB выше порога | {timestamp}\n"
    
    with open(filename, 'a') as f:
        f.write(line)
    
    print(f"\n\033[92m[!] СИГНАЛ: {freq_mhz:.3f} МГц ({power_db:.1f} dBFS, +{delta:.1f} dB)\033[0m")

def main():
    print("=" * 60)
    print(" TEMPEST PLUTO SCANNER - Поиск электромагнитных излучений ")
    print("=" * 60)
    print(f"[*] Диапазон: {FREQ_START/1e6:.0f} - {FREQ_END/1e6:.0f} МГц")
    print(f"[*] Шаг: {STEP_HZ/1e3:.0f} кГц")
    print(f"[*] Чувствительность: {THRESHOLD_MULTIPLIER}σ")
    print(f"[*] RX Gain: {RX_GAIN} dB")
    print(f"[*] Лог: {LOG_FILE}")
    print("-" * 60)

    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    # Можно указать другой URI: "ip:pluto.local" или "usb:1.2.5"
    sdr = setup_pluto()
    
    try:
        # Калибровка
        noise_median, noise_std = calibrate_noise_floor(sdr)
        threshold = noise_median + THRESHOLD_MULTIPLIER * noise_std
        
        # Сохраняем параметры в лог
        with open(LOG_FILE, 'w') as f:
            f.write(f"# TEMPEST Scan (PlutoSDR) {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Диапазон: {FREQ_START/1e6}-{FREQ_END/1e6} МГц, Шаг: {STEP_HZ/1e3} кГц\n")
            f.write(f"# RX Gain: {RX_GAIN} dB, Sample Rate: {SAMPLE_RATE/1e6} MHz\n")
            f.write(f"# Порог: {threshold:.1f} dBFS (медиана {noise_median:.1f} + {THRESHOLD_MULTIPLIER}σ)\n")
            f.write(f"# " + "="*50 + "\n\n")
        
        # Сканирование
        hits = 0
        current_freq = FREQ_START
        total_steps = int((FREQ_END - FREQ_START) / STEP_HZ)
        start_time = time.time()
        
        while current_freq <= FREQ_END:
            progress = (current_freq - FREQ_START) / (FREQ_END - FREQ_START) * 100
            step_num = int((current_freq - FREQ_START) / STEP_HZ)
            elapsed = time.time() - start_time
            
            # Оценка оставшегося времени
            if step_num > 0:
                eta_seconds = (elapsed / step_num) * (total_steps - step_num)
                eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            else:
                eta_str = "расчет..."
            
            print(f"\rПрогресс: {progress:.1f}% [{step_num}/{total_steps}] | "
                  f"{current_freq/1e6:.3f} МГц | Найдено: {hits} | ETA: {eta_str}", 
                  end="", flush=True)
            
            power = scan_frequency(sdr, current_freq)
            
            if power > threshold:
                save_hit(current_freq, power, threshold)
                hits += 1
            
            current_freq += STEP_HZ
            
    except KeyboardInterrupt:
        print("\n\n[!] Сканирование прервано пользователем")
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # PlutoSDR очистка
        del sdr
        print(f"\n{'='*60}")
        print(f"[+] Завершено. Найдено сигналов: {hits}")
        print(f"[+] Результаты в: {LOG_FILE}")
        print("="*60)

if __name__ == "__main__":
    main()
