import numpy as np
from rtlsdr import RtlSdr
import time
import os
from datetime import datetime

# ================= НАСТРОЙКИ =================
FREQ_START = 50e6
FREQ_END = 800e6
STEP_HZ = 250e3
THRESHOLD_MULTIPLIER = 5
SAMPLE_RATE = 1.024e6
GAIN = 'auto'
LOG_FILE = "tempest_frequencies.txt"
CALIBRATION_SAMPLES = 10  # Количество точек для калибровки шума
# =============================================

def setup_sdr():
    """Инициализация SDR"""
    try:
        sdr = RtlSdr()
        sdr.sample_rate = SAMPLE_RATE
        sdr.center_freq = FREQ_START
        sdr.gain = GAIN
        print(f"[+] SDR инициализирован. Sample rate: {sdr.sample_rate/1e6} МГц, Gain: {sdr.gain}")
        return sdr
    except Exception as e:
        print(f"[!] Ошибка инициализации SDR: {e}")
        print("[!] Убедитесь, что RTL-SDR подключен и драйверы установлены")
        exit(1)

def scan_frequency(sdr, freq_hz):
    """Сканирует одну точку и возвращает среднюю мощность сигнала"""
    sdr.center_freq = int(freq_hz)
    time.sleep(0.01)
    
    samples = sdr.read_samples(256*1024)
    power = np.mean(np.abs(samples)**2)
    power_db = 10 * np.log10(power + 1e-12)
    return power_db

def calibrate_noise_floor(sdr, num_samples=CALIBRATION_SAMPLES):
    """Калибровка: измеряет средний уровень шума"""
    print("[*] Калибровка уровня шума...")
    noise_levels = []
    
    # Измеряем шум в случайных точках диапазона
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
    print("-" * 50)
    
    return median_noise, std_noise

def save_hit(freq_hz, power_db, threshold, filename=LOG_FILE):
    """Сохраняет найденную частоту в файл"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    freq_mhz = freq_hz / 1e6
    delta = power_db - threshold
    
    line = f"{freq_mhz:.3f} МГц | {power_db:.1f} dBFS | +{delta:.1f} dB выше порога | {timestamp}\n"
    
    with open(filename, 'a') as f:
        f.write(line)
    
    # Очищаем строку прогресса и выводим находку
    print(f"\n\033[92m[!] СИГНАЛ: {freq_mhz:.3f} МГц ({power_db:.1f} dBFS, +{delta:.1f} dB)\033[0m")

def main():
    print("=" * 60)
    print(" TEMPEST SDR SCANNER - Поиск электромагнитных излучений ")
    print("=" * 60)
    print(f"[*] Диапазон: {FREQ_START/1e6:.0f} - {FREQ_END/1e6:.0f} МГц")
    print(f"[*] Шаг: {STEP_HZ/1e3:.0f} кГц")
    print(f"[*] Чувствительность: {THRESHOLD_MULTIPLIER}σ")
    print(f"[*] Лог: {LOG_FILE}")
    print("-" * 60)

    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    sdr = setup_sdr()
    
    try:
        # Калибровка
        noise_median, noise_std = calibrate_noise_floor(sdr)
        threshold = noise_median + THRESHOLD_MULTIPLIER * noise_std
        
        # Сохраняем параметры в лог
        with open(LOG_FILE, 'w') as f:
            f.write(f"# TEMPEST Scan {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Диапазон: {FREQ_START/1e6}-{FREQ_END/1e6} МГц, Шаг: {STEP_HZ/1e3} кГц\n")
            f.write(f"# Порог: {threshold:.1f} dBFS (медиана {noise_median:.1f} + {THRESHOLD_MULTIPLIER}σ)\n")
            f.write(f"# " + "="*50 + "\n\n")
        
        # Сканирование
        hits = 0
        current_freq = FREQ_START
        total_steps = int((FREQ_END - FREQ_START) / STEP_HZ)
        
        while current_freq <= FREQ_END:
            progress = (current_freq - FREQ_START) / (FREQ_END - FREQ_START) * 100
            step_num = int((current_freq - FREQ_START) / STEP_HZ)
            
            print(f"\rПрогресс: {progress:.1f}% [{step_num}/{total_steps}] | "
                  f"{current_freq/1e6:.3f} МГц | Найдено: {hits}", end="", flush=True)
            
            power = scan_frequency(sdr, current_freq)
            
            if power > threshold:
                save_hit(current_freq, power, threshold)
                hits += 1
            
            current_freq += STEP_HZ
            
    except KeyboardInterrupt:
        print("\n\n[!] Сканирование прервано пользователем")
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
    finally:
        sdr.close()
        print(f"\n{'='*60}")
        print(f"[+] Завершено. Найдено сигналов: {hits}")
        print(f"[+] Результаты в: {LOG_FILE}")
        print("="*60)

if __name__ == "__main__":
    main()
