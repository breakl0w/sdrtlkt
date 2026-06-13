#!/usr/bin/env python3
"""
Unified SDR Scanner v2.1
Combines: ant_scan, pluto_scan, scanner, scannnn, universal_rf_scanner,
          tempest_pluto, e200_scanner, spectrum
Hardware: ADALM-Pluto / ANTSDR E200 / RTL-SDR / Emulator
"""

import sys
import os
import time
import json
import shutil
import numpy as np
from datetime import datetime
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# HARDWARE AVAILABILITY
# ──────────────────────────────────────────────────────────────────────────────

try:
    import adi
    PLUTO_AVAILABLE = True
except ImportError:
    PLUTO_AVAILABLE = False

try:
    import rtlsdr as _rtlsdr_mod
    RTL_AVAILABLE = True
except ImportError:
    RTL_AVAILABLE = False

# ──────────────────────────────────────────────────────────────────────────────
# TERMINAL COLORS
# ──────────────────────────────────────────────────────────────────────────────

class C:
    RED     = '\033[91m'
    GREEN   = '\033[92m'
    YELLOW  = '\033[93m'
    BLUE    = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN    = '\033[96m'
    WHITE   = '\033[97m'
    BOLD    = '\033[1m'
    DIM     = '\033[2m'
    RESET   = '\033[0m'

# ──────────────────────────────────────────────────────────────────────────────
# SCAN PROFILES
# Each range = (start_hz, stop_hz, step_hz)
# signal_types = {(f_start, f_end): "label"}
# ──────────────────────────────────────────────────────────────────────────────

PROFILES = {
    "tempest": {
        "name": "TEMPEST — Излучения мониторов и компьютеров",
        "desc": "Ловит VDU/HDMI/DVI электромагнитные утечки",
        "ranges": [(50e6, 1500e6, 250e3)],
        "threshold_mult": 5.0,
        "sample_rate": 2.4e6,
        "gain": 40,
        "color": C.GREEN,
        "signal_types": {
            (50e6,  100e6):  "FM Radio / Low VHF",
            (100e6, 300e6):  "VHF — Aircraft / TEMPEST zone",
            (300e6, 600e6):  "UHF — DECT / TEMPEST zone",
            (600e6, 900e6):  "GSM 850/900 / TEMPEST HF",
            (900e6, 1200e6): "GSM 1800 / TEMPEST overtone",
            (1200e6,1500e6): "Microwave / TEMPEST harmonic",
        }
    },
    "bugs": {
        "name": "Жучки и прослушка — RF Bug Detection",
        "desc": "Скрытые радиопередатчики, видеожучки, GPS трекеры",
        "ranges": [
            (88e6,  108e6,  100e3),
            (300e6, 500e6,  100e3),
            (900e6, 950e6,  200e3),
            (1200e6,1300e6, 200e3),
            (2400e6,2500e6, 500e3),
        ],
        "threshold_mult": 6.0,
        "sample_rate": 2.4e6,
        "gain": 50,
        "color": C.RED,
        "signal_types": {
            (88e6,   108e6):  "FM жучок (FM диапазон)",
            (300e6,  500e6):  "UHF жучок / PMR446",
            (900e6,  950e6):  "900 МГц жучок / GSM",
            (1200e6, 1300e6): "1.2 ГГц видеожучок / WiFi камера",
            (2400e6, 2500e6): "2.4 ГГц жучок / WiFi камера",
        }
    },
    "wifi_24": {
        "name": "Wi-Fi 2.4 GHz — каналы 1–14",
        "desc": "Точки доступа, клиенты, IoT устройства",
        "ranges": [(2400e6, 2500e6, 5e6)],
        "threshold_mult": 3.0,
        "sample_rate": 10e6,
        "gain": 30,
        "color": C.CYAN,
        "signal_types": {
            (2400e6, 2415e6): "CH 1 (2412 МГц)",
            (2415e6, 2435e6): "CH 2–5",
            (2435e6, 2455e6): "CH 6–9",
            (2455e6, 2480e6): "CH 10–13",
            (2480e6, 2500e6): "CH 14 (Japan)",
        }
    },
    "wifi_5": {
        "name": "Wi-Fi 5 GHz — каналы 36–165",
        "desc": "5G Wi-Fi точки, роутеры, AC/AX",
        "ranges": [(5150e6, 5850e6, 20e6)],
        "threshold_mult": 3.0,
        "sample_rate": 20e6,
        "gain": 35,
        "color": C.CYAN,
        "signal_types": {
            (5150e6, 5350e6): "UNII-1/2 CH 36–64",
            (5470e6, 5725e6): "UNII-2 Extended CH 100–140",
            (5725e6, 5850e6): "UNII-3 CH 149–165",
        }
    },
    "drones": {
        "name": "Дроны / UAV Detection",
        "desc": "Управление и FPV видео: DJI, ExpressLRS, Crossfire",
        "ranges": [
            (433e6,  434e6,  50e3),
            (868e6,  869e6,  50e3),
            (900e6,  930e6,  200e3),
            (2400e6, 2500e6, 1e6),
            (5725e6, 5875e6, 5e6),
        ],
        "threshold_mult": 4.0,
        "sample_rate": 5e6,
        "gain": 40,
        "color": C.YELLOW,
        "signal_types": {
            (433e6,  435e6):  "433 МГц RC (DJI/FrSky/FlySky)",
            (868e6,  870e6):  "868 МГц ExpressLRS / ELRS (EU)",
            (900e6,  930e6):  "900 МГц TBS Crossfire (US)",
            (2400e6, 2500e6): "2.4 ГГц DJI OcuSync / O3",
            (5725e6, 5875e6): "5.8 ГГц FPV видео",
        }
    },
    "gsm_lte": {
        "name": "GSM / LTE — Сотовые сети 2G/3G/4G",
        "desc": "Вышки, IMSI-катчеры, сигнал операторов",
        "ranges": [
            (700e6,  800e6,  200e3),
            (820e6,  900e6,  200e3),
            (935e6,  960e6,  200e3),
            (1800e6, 1880e6, 200e3),
            (2100e6, 2170e6, 200e3),
            (2620e6, 2690e6, 200e3),
        ],
        "threshold_mult": 3.0,
        "sample_rate": 5e6,
        "gain": 40,
        "color": C.BLUE,
        "signal_types": {
            (700e6,  800e6):  "LTE Band 28/12 (700 МГц)",
            (820e6,  900e6):  "GSM-850 / LTE Band 5",
            (935e6,  960e6):  "GSM-900 DL",
            (1800e6, 1880e6): "GSM-1800 DL / LTE Band 3",
            (2100e6, 2170e6): "UMTS/LTE Band 1 (2100 МГц)",
            (2620e6, 2690e6): "LTE Band 7 (2600 МГц)",
        }
    },
    "aviation": {
        "name": "Авиация — Airband + ADS-B",
        "desc": "Переговоры диспетчеров, трекинг самолётов",
        "ranges": [
            (108e6, 137e6,  25e3),
            (1089e6, 1091e6, 1e6),
        ],
        "threshold_mult": 3.5,
        "sample_rate": 2.4e6,
        "gain": 40,
        "color": C.MAGENTA,
        "signal_types": {
            (108e6,  118e6):  "VOR/ILS Навигация",
            (118e6,  137e6):  "Airband AM Голос (пилоты/диспетчеры)",
            (1089e6, 1091e6): "ADS-B 1090 МГц (ID самолётов)",
        }
    },
    "marine": {
        "name": "Морской VHF — Суда и береговая охрана",
        "desc": "Каналы 6–88, аварийный CH16 (156.8 МГц)",
        "ranges": [(156e6, 174e6, 25e3)],
        "threshold_mult": 3.5,
        "sample_rate": 2.4e6,
        "gain": 40,
        "color": C.BLUE,
        "signal_types": {
            (156e6, 157e6): "CH 6–16 (SOS: 156.8 МГц)",
            (157e6, 162e6): "CH 17–28",
            (162e6, 174e6): "CH 60–88 / NOAA погода",
        }
    },
    "radio": {
        "name": "AM/FM — Эфирное радиовещание",
        "desc": "FM 87.5–108 МГц вещательные станции",
        "ranges": [(87.5e6, 108e6, 100e3)],
        "threshold_mult": 2.0,
        "sample_rate": 2.4e6,
        "gain": 20,
        "color": C.WHITE,
        "signal_types": {
            (87.5e6, 108e6): "FM Radio",
        }
    },
    "full": {
        "name": "Полный диапазон — 325 МГц до 3.8 ГГц",
        "desc": "Широкополосный обзор всего рабочего диапазона PlutoSDR",
        "ranges": [(325e6, 3800e6, 5e6)],
        "threshold_mult": 4.0,
        "sample_rate": 10e6,
        "gain": 40,
        "color": C.WHITE,
        "signal_types": {}
    },
    "custom": {
        "name": "Свой диапазон — задать вручную",
        "desc": "Произвольный диапазон с любыми параметрами",
        "ranges": [],
        "threshold_mult": 4.0,
        "sample_rate": 5e6,
        "gain": 40,
        "color": C.WHITE,
        "signal_types": {}
    },
    "dsd_russia": {
        "name": "DMR/TETRA Россия — Цифровое радио РФ",
        "desc": "DMR (4FSK) + TETRA + NXDN в диапазонах РФ. Классификатор модуляции.",
        "ranges": [
            (136e6,  174e6,  12.5e3),
            (330e6,  336e6,  25e3),
            (380e6,  400e6,  25e3),
            (403e6,  420e6,  12.5e3),
            (433.075e6, 434.775e6, 25e3),
            (446.006e6, 446.194e6, 12.5e3),
            (450e6,  470e6,  12.5e3),
        ],
        "threshold_mult": 4.0,
        "sample_rate": 2.4e6,
        "gain": 40,
        "color": C.MAGENTA,
        "signal_types": {
            (136e6,  174e6):  "VHF Бизнес (ЖКХ/охрана/коммунал.)",
            (151.725e6, 156e6): "РЖД VHF (машинисты)",
            (330e6,  336e6):  "РЖД UHF (маневровые)",
            (380e6,  400e6):  "TETRA (МВД/МЧС/ФСО)",
            (403e6,  420e6):  "UHF Бизнес (охрана/пром.)",
            (433.075e6, 434.775e6): "LPD 433 (рации)",
            (446.006e6, 446.194e6): "PMR 446 (портативки)",
            (450e6,  470e6):  "UHF Бизнес (ЖКХ/охрана)",
        }
    },
}

MENU_ITEMS = [
    ("1", "tempest",    "TEMPEST",           "Излучения мониторов/ПК"),
    ("2", "bugs",       "Жучки/Прослушка",   "Скрытые передатчики"),
    ("3", "wifi_24",    "Wi-Fi 2.4 GHz",     "Каналы 1-14"),
    ("4", "wifi_5",     "Wi-Fi 5 GHz",       "Каналы 36-165"),
    ("5", "drones",     "Дроны / UAV",       "433/868/900+2.4/5.8 ГГц"),
    ("6", "gsm_lte",    "GSM / LTE",         "2G/3G/4G сети"),
    ("7", "aviation",   "Авиация",           "Airband + ADS-B 1090"),
    ("8", "marine",     "Морской VHF",       "156-174 МГц"),
    ("9", "radio",      "AM/FM Радио",       "87.5-108 МГц"),
    ("A", "full",       "Полный диапазон",   "325 МГц — 3.8 ГГц"),
    ("D", "dsd_russia", "DMR/TETRA Россия",  "Цифровое радио РФ"),
    ("C", "custom",     "Свой диапазон",     "Задать вручную"),
]

# ──────────────────────────────────────────────────────────────────────────────
# HARDWARE DRIVERS
# ──────────────────────────────────────────────────────────────────────────────

PLUTO_URIS = [
    "ip:192.168.2.1",
    "ip:192.168.1.10",
    "ip:192.168.1.1",
    "ip:pluto.local",
    "usb:",
]

class PlutoDriver:
    """ADALM-Pluto / ANTSDR E200 via pyadi-iio"""
    name = "PlutoSDR/ANTSDR"
    freq_min = 325e6
    freq_max = 3.8e9

    def __init__(self, uri=None):
        self._dev = None
        self.uri = uri
        self.connected = False

    def connect(self, freq=433e6, sample_rate=5e6, gain=40):
        uris = [self.uri] if self.uri else PLUTO_URIS
        for uri in uris:
            try:
                dev = adi.Pluto(uri=uri)
                dev.rx_lo = int(freq)
                dev.sample_rate = int(sample_rate)
                dev.rx_rf_bandwidth = int(min(sample_rate * 0.8, 20e6))
                dev.rx_hardwaregain_chan0 = int(gain)
                dev.rx_buffer_size = 4096
                dev.gain_control_mode_chan0 = "manual"
                self._dev = dev
                self.uri = uri
                self.connected = True
                return True
            except Exception:
                continue
        return False

    def tune(self, freq, gain=None):
        if not self._dev:
            return
        self._dev.rx_lo = int(np.clip(freq, self.freq_min, self.freq_max))
        if gain is not None:
            self._dev.rx_hardwaregain_chan0 = int(gain)

    def samples(self, n=4096):
        if not self._dev:
            return None
        try:
            self._dev.rx_buffer_size = n
            return self._dev.rx()
        except Exception:
            return None

    def close(self):
        self._dev = None
        self.connected = False


class RtlDriver:
    """RTL-SDR via pyrtlsdr"""
    name = "RTL-SDR"
    freq_min = 25e6
    freq_max = 1.75e9

    def __init__(self):
        self._dev = None
        self.connected = False

    def connect(self, freq=100e6, sample_rate=2.4e6, gain=40):
        try:
            dev = _rtlsdr_mod.RtlSdr()
            dev.sample_rate = sample_rate
            dev.center_freq = freq
            dev.gain = gain
            self._dev = dev
            self.connected = True
            return True
        except Exception:
            return False

    def tune(self, freq, gain=None):
        if not self._dev:
            return
        self._dev.center_freq = int(np.clip(freq, self.freq_min, self.freq_max))
        if gain is not None:
            self._dev.gain = gain

    def samples(self, n=4096):
        if not self._dev:
            return None
        try:
            return self._dev.read_samples(n)
        except Exception:
            return None

    def close(self):
        if self._dev:
            try:
                self._dev.close()
            except Exception:
                pass
        self.connected = False


class EmulatorDriver:
    """Fake SDR — тест без железа. Генерирует реалистичные TEMPEST гармоники."""
    name = "Эмулятор"
    freq_min = 0
    freq_max = 6e9
    connected = True

    # Гармоники пиксельных часов 1920×1080@60 (148.5 МГц) — типичный TEMPEST
    _PIXEL_CLOCK = 148.5e6
    TEMPEST_HARMONICS = [148.5e6 * n for n in range(1, 10)]
    # Обычные сигналы
    OTHER_SIGS = [433.92e6, 868.0e6, 100.5e6, 1090e6, 96.0e6]
    # Известные помехи (GSM/FM) — должны фильтроваться
    INTERFERENCE = [937.8e6, 950.2e6, 97.4e6, 101.5e6]

    def __init__(self):
        self._freq = 100e6
        self._sample_rate = 2.4e6

    def connect(self, **_):
        return True

    def tune(self, freq, gain=None):
        self._freq = freq

    def samples(self, n=4096):
        sr = self._sample_rate
        noise = (np.random.randn(n) + 1j * np.random.randn(n)) * 0.008
        t = np.arange(n) / sr
        for sf in self.TEMPEST_HARMONICS:
            if abs(sf - self._freq) < sr * 0.6:
                amp = 0.35 / (1 + abs(sf - self.TEMPEST_HARMONICS[0]) / self._PIXEL_CLOCK)
                noise += amp * np.exp(2j * np.pi * (sf - self._freq) * t)
        for sf in self.OTHER_SIGS + self.INTERFERENCE:
            if abs(sf - self._freq) < sr * 0.6:
                noise += 0.55 * np.exp(2j * np.pi * (sf - self._freq) * t)
        return noise

    def close(self):
        pass

# ──────────────────────────────────────────────────────────────────────────────
# DSP HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def power_dbfs(samples):
    return 20 * np.log10(np.mean(np.abs(samples)) + 1e-12)

def fft_peaks(samples, sample_rate, center_freq, n_fft=2048, n_avg=3):
    """Average multiple FFTs and return peaks above noise floor"""
    n = min(len(samples) // n_avg, n_fft)
    if n < 64:
        return [], -80.0
    window = np.hanning(n)
    spectra = []
    for i in range(n_avg):
        chunk = samples[i * n: (i + 1) * n]
        if len(chunk) < n:
            break
        spec = np.abs(np.fft.fftshift(np.fft.fft(chunk * window, n=n))) / n
        spectra.append(spec)
    if not spectra:
        return [], -80.0
    avg = 20 * np.log10(np.mean(spectra, axis=0) + 1e-12)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sample_rate)) + center_freq
    noise = np.percentile(avg, 25)
    thr = noise + 8.0
    peaks = []
    for i in range(1, len(avg) - 1):
        if avg[i] > thr and avg[i] > avg[i-1] and avg[i] > avg[i+1]:
            peaks.append((freqs[i], float(avg[i])))
    return peaks, float(noise)

def measure_noise_floor(drv, freq_range, n_points=8):
    """Measure noise floor across a frequency range"""
    start, stop = freq_range
    pts = np.linspace(start, stop, n_points)
    powers = []
    for f in pts:
        drv.tune(f)
        time.sleep(0.04)
        s = drv.samples(2048)
        if s is not None:
            powers.append(power_dbfs(s))
    if powers:
        return float(np.percentile(powers, 20))
    return -80.0

def identify(freq_hz, signal_types):
    for (lo, hi), label in signal_types.items():
        if lo <= freq_hz <= hi:
            return label
    return "Неизвестный сигнал"

# ──────────────────────────────────────────────────────────────────────────────
# TEMPEST ENGINE
# ──────────────────────────────────────────────────────────────────────────────

# Известные пиксельные часы мониторов (Гц) → название источника
PIXEL_CLOCKS = [
    (25.175e6, "640×480@60"),
    (31.5e6,   "640×480@75"),
    (40.0e6,   "800×600@60"),
    (65.0e6,   "1024×768@60"),
    (74.25e6,  "1280×720@60 HD"),
    (108.0e6,  "1280×1024@60"),
    (148.5e6,  "1920×1080@60 FHD"),
    (162.0e6,  "1280×1024@75"),
    (185.625e6,"1920×1080@75"),
    (193.25e6, "1600×1200@60"),
    (241.5e6,  "2560×1440@60 QHD"),
    (297.0e6,  "3840×2160@30 4K"),
    (533.25e6, "3840×2160@60 4K"),
]

# Диапазоны известных помех — исключаем из TEMPEST результатов
EXCLUSION_ZONES = [
    (87.5e6,   108.0e6,  "FM Radio"),
    (108.0e6,  118.0e6,  "Aviation NAV"),
    (118.0e6,  137.0e6,  "Aviation Voice"),
    (156.0e6,  174.0e6,  "Marine VHF"),
    (380.0e6,  400.0e6,  "TETRA"),
    (450.0e6,  470.0e6,  "PMR/LMR"),
    (933.0e6,  960.0e6,  "GSM-900 DL"),
    (1805e6,   1880e6,   "GSM-1800 DL"),
    (1880e6,   1900e6,   "DECT"),
    (2110e6,   2170e6,   "UMTS DL"),
    (2400e6,   2500e6,   "WiFi 2.4G"),
    (2620e6,   2690e6,   "LTE 2.6G DL"),
    (5150e6,   5875e6,   "WiFi 5G"),
]


def _is_excluded(freq_hz):
    for lo, hi, name in EXCLUSION_ZONES:
        if lo <= freq_hz <= hi:
            return True, name
    return False, None


def _tempest_fft_step(drv, freq, sample_rate, gain, n_fft=4096, n_avg=4):
    """
    FFT-замер одного шага: возвращает пики выше локального шума + сам шум.
    Использует усреднение n_avg спектров для устойчивости.
    Возвращает [(freq_hz, power_db, bandwidth_hz), ...], noise_floor_db
    """
    drv.tune(freq, gain)
    time.sleep(0.03)
    raw = drv.samples(n_fft * n_avg)
    if raw is None or len(raw) < n_fft:
        return [], -80.0

    win = np.hanning(n_fft)
    specs = []
    for i in range(n_avg):
        chunk = raw[i * n_fft: (i + 1) * n_fft]
        if len(chunk) < n_fft:
            break
        s = np.abs(np.fft.fftshift(np.fft.fft(chunk * win, n=n_fft))) / n_fft
        specs.append(s)
    if not specs:
        return [], -80.0

    avg = 20 * np.log10(np.mean(specs, axis=0) + 1e-12)
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / sample_rate)) + freq

    # Адаптивный порог: 20-й перцентиль + 10 дБ
    local_noise = float(np.percentile(avg, 20))
    thr = local_noise + 10.0

    peaks = []
    for i in range(3, len(avg) - 3):
        if avg[i] <= thr:
            continue
        if not (avg[i] > avg[i-1] > avg[i-2] and avg[i] > avg[i+1] > avg[i+2]):
            continue
        excluded, _ = _is_excluded(float(freqs[i]))
        if excluded:
            continue
        # Ширина полосы по уровню -3 дБ
        thr3 = avg[i] - 3.0
        li, ri = i, i
        while li > 0 and avg[li] > thr3:
            li -= 1
        while ri < len(avg) - 1 and avg[ri] > thr3:
            ri += 1
        bw = max(float(freqs[ri] - freqs[li]), sample_rate / n_fft)
        peaks.append((float(freqs[i]), float(avg[i]), bw))

    return peaks, local_noise


def _find_harmonic_groups(freqs_hz, tol_hz=400e3):
    """
    Ищет гармонические ряды среди набора частот.
    1) По известным пиксельным часам
    2) По неизвестным основным частотам (brute-force пар)
    Возвращает список групп, отсортированных по уверенности.
    """
    groups = []
    freqs = sorted(set(freqs_hz))

    # ── Поиск по известным пиксельным часам ──────────────────────────────────
    for base_hz, src_name in PIXEL_CLOCKS:
        matched = []
        for n in range(1, 22):
            harmonic = base_hz * n
            if harmonic > 4e9:
                break
            for f in freqs:
                if abs(f - harmonic) <= tol_hz:
                    matched.append((n, f, harmonic))
                    break
        if len(matched) >= 2:
            groups.append({
                "base_mhz": round(base_hz / 1e6, 4),
                "source":   src_name,
                "harmonics": matched,
                "count":    len(matched),
                "score":    len(matched) * 12 + sum(n for n, _, _ in matched),
                "known":    True,
            })

    # ── Поиск по неизвестным основным частотам ────────────────────────────────
    if len(freqs) < 100:
        for i, f1 in enumerate(freqs):
            for f2 in freqs[i + 1:]:
                spacing = f2 - f1
                if spacing < 8e6 or spacing > 600e6:
                    continue
                matched = []
                for fn in freqs:
                    ratio = (fn - f1) / spacing
                    r = round(ratio)
                    if r >= 1 and abs(ratio - r) < 0.04:
                        matched.append((r, fn, f1 + spacing * r))
                if len(matched) >= 3:
                    # Не дублируем уже найденное
                    already = any(
                        abs(g["base_mhz"] * 1e6 - f1) < tol_hz
                        for g in groups
                    )
                    if not already:
                        groups.append({
                            "base_mhz": round(f1 / 1e6, 4),
                            "source":   f"Неизвестн. ({spacing/1e6:.2f} МГц шаг)",
                            "harmonics": sorted(set(matched), key=lambda x: x[0]),
                            "count":    len(set(m[1] for m in matched)),
                            "score":    len(matched) * 8,
                            "known":    False,
                        })

    groups.sort(key=lambda x: -x["score"])
    return groups


def _tempest_confidence(freq_hz, power_db, noise_db, bw_hz, harm_count):
    """Оценка уверенности в том, что сигнал — TEMPEST (0–100)."""
    score = 0
    snr = power_db - noise_db

    # SNR (0–30 очков)
    score += min(30, snr * 1.2)

    # Узкополосность: TEMPEST гармоники < 300 кГц
    if bw_hz < 150e3:
        score += 30
    elif bw_hz < 400e3:
        score += 20
    elif bw_hz < 800e3:
        score += 10
    elif bw_hz < 2e6:
        score += 3

    # Совпадение с гармоническим рядом (0–30 очков)
    score += min(30, harm_count * 10)

    # Диапазон 100–1000 МГц — наиболее вероятная зона TEMPEST
    if 100e6 <= freq_hz <= 1000e6:
        score += 10

    return min(100, int(score))


def run_tempest_scan(drv, hw_type, output_dir):
    """
    Продвинутый TEMPEST сканер:
    - FFT на каждом шаге (4096 точек, усреднение ×4)
    - Адаптивный локальный порог шума на каждой частоте
    - Исключение GSM/FM/WiFi/DECT зон
    - Многопроходное сканирование для фильтрации нестабильных сигналов
    - Детектор гармонических рядов (известные пиксельные часы + авто)
    - Оценка уверенности по 100-балльной шкале
    """
    color = C.GREEN
    SR = 2.4e6    # Полоса захвата на шаг
    STEP = 1.5e6  # Шаг (< SR → 60% перекрытие)
    GAIN = 50
    N_PASSES = 2  # Проходов для фильтра стабильности

    freq_start = max(drv.freq_min, 50e6)
    freq_end   = min(drv.freq_max, 1500e6)
    n_steps    = int((freq_end - freq_start) / STEP) + 1

    clear()
    print(BANNER)
    section("TEMPEST SCAN — Анализ электромагнитных излучений", color)
    print(f"""
  {C.DIM}Ищет: HDMI/DVI/VGA/DisplayPort утечки, излучения пиксельных часов
  Алгоритм: FFT + гармонический анализ + фильтрация помех{C.RESET}

  Железо    : {drv.name}
  Диапазон  : {freq_start/1e6:.0f}–{freq_end/1e6:.0f} МГц
  Шаг/полоса: {STEP/1e6:.1f} / {SR/1e6:.1f} МГц (60% перекрытие)
  Проходов  : {N_PASSES}  |  Шагов: {n_steps} × {N_PASSES} = {n_steps * N_PASSES}
  Исключено : {len(EXCLUSION_ZONES)} зон помех (GSM/FM/WiFi/DECT...)
""")

    # ── 1. Калибровка ─────────────────────────────────────────────────────────
    print(f"  {C.YELLOW}[1/3] Калибровка шумового пола...{C.RESET}", end="", flush=True)
    drv.tune(freq_start, GAIN)
    time.sleep(0.3)
    noise_ref = measure_noise_floor(drv, (freq_start, freq_end), n_points=14)
    global_thr = noise_ref + 14.0
    print(f" {C.GREEN}ОК{C.RESET}  шум={noise_ref:.1f} dBFS  порог={global_thr:.1f} dBFS\n")

    # ── 2. Многопроходное сканирование ────────────────────────────────────────
    print(f"  {C.YELLOW}[2/3] Сканирование ({N_PASSES} прохода)...{C.RESET}\n")
    all_pass_hits: list[list] = []
    t0 = time.time()

    try:
        for pass_num in range(N_PASSES):
            pass_hits: list[dict] = []
            freq = freq_start
            step_i = 0

            while freq <= freq_end:
                step_i += 1
                done = pass_num * n_steps + step_i
                total = N_PASSES * n_steps
                pct = done / total
                elapsed = time.time() - t0
                eta = int(elapsed / pct * (1 - pct)) if pct > 1e-3 else 0
                bw = 26
                bar = '█' * int(pct * bw) + '░' * (bw - int(pct * bw))
                print(f"\r  [{bar}] {pct*100:.1f}%  П{pass_num+1}/{N_PASSES}  "
                      f"{freq/1e6:>7.1f} МГц  ETA:{eta}s   ",
                      end="", flush=True)

                try:
                    peaks, local_noise = _tempest_fft_step(
                        drv, freq, SR, GAIN, n_fft=4096, n_avg=4
                    )
                    for (fp, pp, bp) in peaks:
                        if pp > global_thr:
                            pass_hits.append({"f": fp, "p": pp, "n": local_noise, "b": bp})
                except Exception:
                    pass

                freq += STEP

            all_pass_hits.append(pass_hits)
    except KeyboardInterrupt:
        print(f"\n  {C.YELLOW}Прервано{C.RESET}")
        if not all_pass_hits:
            input(f"\n  {C.DIM}Enter...{C.RESET}")
            return

    # ── 3. Фильтр стабильности + дедупликация ────────────────────────────────
    print(f"\n\n  {C.YELLOW}[3/3] Анализ гармоник и оценка...{C.RESET}", end="", flush=True)

    TOL = 350e3
    buckets: dict[float, dict] = {}
    for ph in all_pass_hits:
        for h in ph:
            key = None
            for k in buckets:
                if abs(h["f"] - k) <= TOL:
                    key = k
                    break
            if key is None:
                buckets[h["f"]] = {"f": h["f"], "p": h["p"], "n": h["n"],
                                   "b": h["b"], "cnt": 1}
            else:
                c = buckets[key]
                c["cnt"] += 1
                c["p"] = max(c["p"], h["p"])
                c["b"] = min(c["b"], h["b"])

    # Оставляем только стабильные (видны в ≥60% проходов)
    min_cnt = max(1, int(N_PASSES * 0.6))
    stable = [c for c in buckets.values() if c["cnt"] >= min_cnt]

    # ── 4. Гармонический анализ ───────────────────────────────────────────────
    freq_list = [c["f"] for c in stable]
    harm_groups = _find_harmonic_groups(freq_list)

    # freq → (гармоник в ряду, название источника)
    harm_map: dict[float, tuple[int, str]] = {}
    for grp in harm_groups:
        for _, f_meas, _ in grp["harmonics"]:
            best = min(freq_list, key=lambda x: abs(x - f_meas), default=None)
            if best is not None:
                prev = harm_map.get(best, (0, ""))
                if grp["count"] > prev[0]:
                    harm_map[best] = (grp["count"], grp["source"])

    # ── 5. Финальные очки и вывод ─────────────────────────────────────────────
    hits = []
    for c in stable:
        f = c["f"]
        h_cnt, h_src = harm_map.get(f, (0, None))
        conf = _tempest_confidence(f, c["p"], c["n"], c["b"], h_cnt)
        if h_src:
            label = f"TEMPEST [{h_src}]  гармоник:{h_cnt}"
        else:
            label = identify(f, PROFILES["tempest"]["signal_types"])
        hits.append({
            "freq_mhz":      round(f / 1e6, 4),
            "power_dbfs":    round(c["p"], 2),
            "snr_db":        round(c["p"] - c["n"], 2),
            "bandwidth_khz": round(c["b"] / 1e3, 1),
            "confidence":    conf,
            "type":          label,
            "harmonic_of":   h_src,
            "time":          datetime.now().isoformat(timespec="seconds"),
        })
    hits.sort(key=lambda x: -x["confidence"])

    print(f" {C.GREEN}ОК{C.RESET}")

    # ── Отображение ────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n  {'─'*62}")
    print(f"  {C.BOLD}Готово:{C.RESET} {n_steps * N_PASSES} измерений  {elapsed:.0f} сек")
    print(f"  {C.BOLD}Кандидатов TEMPEST:{C.RESET} {color}{C.BOLD}{len(hits)}{C.RESET}")

    if harm_groups:
        print(f"\n  {C.BOLD}Обнаруженные источники излучений:{C.RESET}")
        for g in harm_groups[:6]:
            known_mark = "✓" if g.get("known") else "?"
            print(f"  {color}  {known_mark} {g['source']:<28}"
                  f"  base={g['base_mhz']:.3f} МГц  гармоник:{g['count']}{C.RESET}")

    if hits:
        print(f"\n  {C.BOLD}Сигналы (по уверенности):{C.RESET}")
        print(f"  {'МГц':>9}  {'Уверенность':20}  {'SNR':>6}  {'Полоса':>7}  Тип")
        print(f"  {'─'*58}")
        for h in hits[:15]:
            cf = h["confidence"]
            col = C.RED if cf >= 70 else C.YELLOW if cf >= 40 else color
            blen = int(cf / 100 * 18)
            cbar = '█' * blen + '░' * (18 - blen)
            print(f"  {col}{h['freq_mhz']:>9.3f}  [{cbar}]{cf:>3}%"
                  f"  {h['snr_db']:>5.1f}дБ  {h['bandwidth_khz']:>6.0f}кГц"
                  f"  {h['type']}{C.RESET}")

    # ── Сохранение ────────────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(output_dir).mkdir(exist_ok=True)
    txt_path  = Path(output_dir) / f"tempest_{ts}.txt"
    json_path = Path(output_dir) / f"tempest_{ts}.json"

    with open(txt_path, "w", encoding="utf-8") as fw:
        fw.write(f"TEMPEST SCAN  {ts}  Железо: {hw_type}\n")
        fw.write(f"Шум: {noise_ref:.1f} dBFS  Порог: {global_thr:.1f} dBFS\n")
        fw.write("─" * 80 + "\n")
        fw.write(f"{'МГц':>12}  {'SNR':>6}  {'BW_кГц':>8}  {'Conf%':>6}  Тип\n")
        fw.write("─" * 80 + "\n")
        for h in hits:
            fw.write(f"{h['freq_mhz']:>12.4f}  {h['snr_db']:>6.1f}"
                     f"  {h['bandwidth_khz']:>8.0f}  {h['confidence']:>6}  {h['type']}\n")
        if harm_groups:
            fw.write("\n─── Источники (гармонические ряды) ───\n")
            for g in harm_groups:
                fw.write(f"\n  {g['source']}  base={g['base_mhz']:.4f} МГц:\n")
                for n, fm, _ in g["harmonics"]:
                    fw.write(f"    N={n:>2}: {fm/1e6:.4f} МГц\n")

    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump({
            "profile": "tempest",
            "hardware": hw_type,
            "timestamp": ts,
            "noise_dbfs": round(noise_ref, 2),
            "threshold_dbfs": round(global_thr, 2),
            "passes": N_PASSES,
            "elapsed_s": round(elapsed, 1),
            "hits": hits,
            "harmonic_sources": harm_groups,
        }, fw, indent=2, ensure_ascii=False)

    print(f"\n  Файлы: {txt_path.name}  |  {json_path.name}")
    input(f"\n  {C.DIM}Enter для продолжения...{C.RESET}")


# ──────────────────────────────────────────────────────────────────────────────
# DSD RUSSIA ENGINE
# Детектор цифрового радио РФ: DMR (4FSK), TETRA (DQPSK), NXDN
# Алгоритм: Welch PSD → детекция каналов → классификатор модуляции
# Источник вдохновения: SDR-Scanner (дипломная работа МФТИ)
# ──────────────────────────────────────────────────────────────────────────────

# Символьные ставки и признаки протоколов
_DMR_SYMBOL_RATE  = 4800     # Bd  (4FSK)
_TETRA_SYMBOL_RATE = 18000   # Bd  (DQPSK, π/4)
_NXDN_SYMBOL_RATE  = 2400    # Bd  (4FSK)

# Пороги классификатора (можно настраивать)
_MOD_SNR_MIN      = 6.0      # dB  — минимум чтобы классифицировать
_ENV_DIGITAL_MAX  = 0.35     # нормированное СКО огибающей → цифра имеет стабильную огибающую
_HIST_PEAK_MIN    = 0.25     # минимальная высота пика гистограммы (доля от макс.)


def _welch_psd(samples, n_fft=2048, overlap=0.5):
    """Welch PSD с перекрытием окон. Возвращает (power_array, step) где power в dB."""
    n = len(samples)
    step = int(n_fft * (1.0 - overlap))
    if step < 1:
        step = 1
    win = np.hanning(n_fft)
    win_power = np.sum(win ** 2)
    spectra = []
    i = 0
    while i + n_fft <= n:
        seg = samples[i: i + n_fft]
        s = np.abs(np.fft.fftshift(np.fft.fft(seg * win, n=n_fft))) ** 2 / win_power
        spectra.append(s)
        i += step
    if not spectra:
        return np.full(n_fft, -100.0), step
    avg = np.mean(spectra, axis=0)
    return 10 * np.log10(avg + 1e-30), step


def _detect_channels_welch(drv, freq_center, sample_rate, gain,
                            channel_spacing, snr_thr=8.0,
                            n_samples=65536, n_fft=2048):
    """
    Детектирует активные каналы через Welch PSD.
    Возвращает список (freq_hz, snr_db, power_db).
    """
    drv.tune(freq_center, gain)
    time.sleep(0.06)
    raw = drv.samples(n_samples)
    if raw is None or len(raw) < n_fft:
        return []

    psd_db, _ = _welch_psd(raw, n_fft=n_fft, overlap=0.5)
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / sample_rate)) + freq_center

    noise = float(np.percentile(psd_db, 25))   # шумовой пол (Welch-устойчивый)
    thr   = noise + snr_thr

    # Snap пиков к сетке каналов
    ch_bins = int(round(channel_spacing / (sample_rate / n_fft)))
    ch_bins = max(1, ch_bins)

    hits = []
    i = ch_bins
    while i < n_fft - ch_bins:
        if psd_db[i] < thr:
            i += 1
            continue
        # Локальный максимум в окне ±ch_bins/2
        lo = max(0, i - ch_bins // 2)
        hi = min(n_fft, i + ch_bins // 2 + 1)
        if psd_db[i] != np.max(psd_db[lo:hi]):
            i += 1
            continue
        snr = float(psd_db[i]) - noise
        hits.append((float(freqs[i]), snr, float(psd_db[i])))
        i += ch_bins   # пропускаем ширину канала

    return hits


def _classify_modulation(drv, freq_hz, sample_rate=240_000, gain=40, n_samples=48_000):
    """
    Классификатор модуляции для обнаруженного канала.
    Возвращает (тип, уверенность_0_100, bw_khz, dict_метрик).

    Методология:
    - Огибающая: std/mean → цифровые протоколы имеют постоянную огибающую
    - Гистограмма мгновенной частоты: 4 пика → DMR/NXDN (4FSK)
    - Полоса -20dB: DMR ~12.5 кГц, TETRA ~25 кГц, NFM ~12.5-25 кГц
    - Автокорреляция: период = 1/symbol_rate → оценка символьной скорости
    """
    drv.tune(freq_hz, gain)
    time.sleep(0.05)
    raw = drv.samples(n_samples)
    if raw is None or len(raw) < 2048:
        return "UNKNOWN", 0, 0.0, {}

    # ── Огибающая ─────────────────────────────────────────────────────────────
    env = np.abs(raw)
    env_mean = float(np.mean(env)) + 1e-12
    env_std  = float(np.std(env))
    env_var  = env_std / env_mean          # ~0 → постоянная огибающая (цифра)

    # ── Мгновенная частота ────────────────────────────────────────────────────
    inst_phase = np.unwrap(np.angle(raw))
    inst_freq  = np.diff(inst_phase) * sample_rate / (2 * np.pi)  # Гц

    # Убираем выбросы (5–95 перцентиль)
    p5,  p95 = np.percentile(inst_freq, [5, 95])
    freq_trim = inst_freq[(inst_freq >= p5) & (inst_freq <= p95)]
    if len(freq_trim) < 512:
        return "UNKNOWN", 0, 0.0, {}

    freq_range = float(p95 - p5)   # полный размах девиации

    # Гистограмма мгновенной частоты (64 бина)
    hist, edges = np.histogram(freq_trim, bins=64)
    hist_norm = hist / (hist.max() + 1e-12)

    # Найти пики гистограммы
    peaks_mask = ((hist_norm[1:-1] > hist_norm[:-2]) &
                  (hist_norm[1:-1] > hist_norm[2:]) &
                  (hist_norm[1:-1] > _HIST_PEAK_MIN))
    n_peaks = int(np.sum(peaks_mask))
    peak_idx = np.where(peaks_mask)[0] + 1

    # ── Ширина полосы (-20dB от пика) ─────────────────────────────────────────
    n_fft = 2048
    win   = np.hanning(n_fft)
    spec  = np.abs(np.fft.fftshift(np.fft.fft(raw[:n_fft] * win))) ** 2
    spec_db = 10 * np.log10(spec / (spec.max() + 1e-30) + 1e-30)
    bw_bins = int(np.sum(spec_db > -20.0))
    bw_hz   = bw_bins * sample_rate / n_fft

    # ── Оценка символьной скорости через автокорреляцию IF ───────────────────
    # DMR: 4800 Bd → один символ = sample_rate / 4800 сэмплов
    sym_rate_dmr  = _DMR_SYMBOL_RATE
    sym_rate_tetra = _TETRA_SYMBOL_RATE
    sym_rate_nxdn  = _NXDN_SYMBOL_RATE

    def _acf_peak(sig, sym_rate):
        """Нормированная автокорреляция на лаге = 1 символ."""
        lag = max(1, int(round(sample_rate / sym_rate)))
        if lag >= len(sig) // 2:
            return 0.0
        a = sig[:len(sig) - lag]
        b = sig[lag:]
        num = float(np.mean(a * b))
        den = float(np.sqrt(np.var(a) * np.var(b))) + 1e-12
        return num / den

    acf_dmr   = _acf_peak(freq_trim, sym_rate_dmr)
    acf_tetra = _acf_peak(freq_trim, sym_rate_tetra)
    acf_nxdn  = _acf_peak(freq_trim, sym_rate_nxdn)

    metrics = {
        "env_var":    round(env_var, 3),
        "n_peaks":    n_peaks,
        "bw_hz":      round(bw_hz),
        "freq_range": round(freq_range),
        "acf_dmr":    round(acf_dmr, 3),
        "acf_tetra":  round(acf_tetra, 3),
        "acf_nxdn":   round(acf_nxdn, 3),
    }

    # ── Скоринг ────────────────────────────────────────────────────────────────
    #   DMR (4FSK): 4 пика, BW ~12.5 кГц, постоянная огибающая, acf_dmr высокий
    dmr_score = 0
    if n_peaks == 4:
        dmr_score += 40
    elif n_peaks == 3:
        dmr_score += 15
    if env_var < _ENV_DIGITAL_MAX:
        dmr_score += 20
    if 8e3 <= bw_hz <= 18e3:
        dmr_score += 15
    if acf_dmr > 0.15:
        dmr_score += min(25, int(acf_dmr * 80))
    # Пики около ±600 и ±1800 Гц (DMR стандарт ETSI TS 102 361)
    if n_peaks == 4 and len(peak_idx) == 4:
        bin_w = (edges[-1] - edges[0]) / 64
        fp = edges[peak_idx] + bin_w / 2
        diffs = np.abs(np.diff(sorted(fp)))
        if np.all(diffs < 1600) and np.all(diffs > 400):
            dmr_score += 10

    #   NXDN (4FSK, 2400 Bd): похожи на DMR но уже (6.25 кГц)
    nxdn_score = 0
    if n_peaks == 4:
        nxdn_score += 30
    if env_var < _ENV_DIGITAL_MAX:
        nxdn_score += 20
    if 4e3 <= bw_hz <= 9e3:
        nxdn_score += 20
    if acf_nxdn > 0.15:
        nxdn_score += min(25, int(acf_nxdn * 80))

    #   TETRA (DQPSK): 25 кГц BW, постоянная огибающая, пики не явные (DQPSK ≠ FSK)
    tetra_score = 0
    if env_var < _ENV_DIGITAL_MAX:
        tetra_score += 25
    if 18e3 <= bw_hz <= 35e3:
        tetra_score += 25
    if acf_tetra > 0.10:
        tetra_score += min(30, int(acf_tetra * 80))
    if n_peaks <= 2:
        tetra_score += 10   # DQPSK даёт менее чёткие пики в IF гистограмме

    #   NFM/аналог: переменная огибающая, 1-2 "горбатых" пика
    nfm_score = 0
    if env_var >= _ENV_DIGITAL_MAX:
        nfm_score += 40
    if n_peaks <= 2:
        nfm_score += 20
    if 10e3 <= bw_hz <= 30e3:
        nfm_score += 15
    if acf_dmr < 0.1 and acf_tetra < 0.1:
        nfm_score += 10

    scores = [("DMR",  dmr_score), ("NXDN", nxdn_score),
              ("TETRA", tetra_score), ("NFM",  nfm_score)]
    best_type, best_score = max(scores, key=lambda x: x[1])

    # Уверенность = разница между лучшим и вторым кандидатом
    scores_sorted = sorted(scores, key=lambda x: -x[1])
    confidence = min(100, best_score)
    if len(scores_sorted) >= 2:
        gap = scores_sorted[0][1] - scores_sorted[1][1]
        if gap < 10:
            confidence = max(0, confidence - 15)   # неоднозначно

    return best_type, confidence, round(bw_hz / 1e3, 1), metrics


def _dsd_label(freq_hz, signal_types):
    for (lo, hi), label in signal_types.items():
        if lo <= freq_hz <= hi:
            return label
    return "Неизвестный диапазон"


def _check_dsd_tools():
    """Проверяет наличие внешних DSD декодеров."""
    tools = {}
    for t in ("dsd", "dsd-fme", "op25", "multimon-ng"):
        tools[t] = shutil.which(t) is not None
    return tools


def run_dsd_scan(drv, hw_type, output_dir):
    """
    DSD/Цифровое радио Россия:
    1) Welch PSD sweep по диапазонам РФ (PMR446, LPD433, бизнес VHF/UHF, TETRA, РЖД)
    2) Для каждого активного канала — классификатор модуляции (DMR/TETRA/NXDN/NFM)
    3) Сохранение результатов + команды для внешних декодеров
    """
    color  = C.MAGENTA
    profile = PROFILES["dsd_russia"]
    SR      = 2.4e6
    GAIN    = 40
    SNR_THR = 7.0          # минимум SNR чтобы считать канал активным
    CLASS_SR = 2.4e6       # sample_rate для классификатора — совпадает с железом

    clear()
    print(BANNER)
    section("DSD RUSSIA — Детектор цифрового радио РФ", color)

    dsd_tools = _check_dsd_tools()
    tools_str = "  ".join(
        f"{C.GREEN}{t}{C.RESET}" if ok else f"{C.DIM}{t}{C.RESET}"
        for t, ok in dsd_tools.items()
    )
    print(f"""
  {C.DIM}Протоколы: DMR (4FSK · 4800 Bd) · TETRA (DQPSK · 18000 Bd) · NXDN (4FSK · 2400 Bd)
  Диапазоны: VHF 136-174, РЖД 330-336, TETRA 380-400, UHF 403-470, PMR 446, LPD 433{C.RESET}

  Железо     : {drv.name}
  DSD утилиты: {tools_str}
  Диапазонов : {len(profile["ranges"])}
""")

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(output_dir).mkdir(exist_ok=True)

    all_hits  = []   # все обнаруженные активные каналы
    all_class = []   # каналы с классификацией

    t0 = time.time()

    try:
        for band_idx, (f_start, f_end, ch_spacing) in enumerate(profile["ranges"]):
            # Ограничить диапазон возможностями железа
            f_start = max(drv.freq_min, f_start)
            f_end   = min(drv.freq_max, f_end)
            if f_start >= f_end:
                continue

            band_label = _dsd_label((f_start + f_end) / 2, profile["signal_types"])
            print(f"\n  {color}[{band_idx+1}/{len(profile['ranges'])}]"
                  f" {f_start/1e6:.3f}–{f_end/1e6:.3f} МГц  {band_label}{C.RESET}")

            # Строим список центров окон свипа
            band_width = f_end - f_start
            if band_width <= SR:
                # Узкий диапазон (PMR446, LPD433) — одно окно по центру
                sweep_centers = [(f_start + f_end) / 2]
            else:
                sweep_centers = []
                f = f_start + SR / 2
                while f <= f_end - SR / 2 + 1:
                    sweep_centers.append(min(f, f_end - SR / 2))
                    f += SR * 0.7   # 30% перекрытие

            for f_center in sweep_centers:
                print(f"\r    Welch PSD  {f_center/1e6:.2f} МГц ...   ", end="", flush=True)

                channels = _detect_channels_welch(
                    drv, f_center, SR, GAIN, ch_spacing,
                    snr_thr=SNR_THR, n_samples=65536, n_fft=2048
                )
                for (ch_freq, snr, pwr) in channels:
                    if f_start <= ch_freq <= f_end:
                        lbl = _dsd_label(ch_freq, profile["signal_types"])
                        all_hits.append({
                            "freq_mhz": round(ch_freq / 1e6, 4),
                            "snr_db":   round(snr, 1),
                            "power_db": round(pwr, 1),
                            "band":     lbl,
                        })
                        snr_col = C.RED if snr > 20 else C.YELLOW if snr > 12 else color
                        print(f"\n    {snr_col}► {ch_freq/1e6:.4f} МГц  SNR:{snr:.1f}дБ  {lbl}{C.RESET}")

        print()

        if not all_hits:
            print(f"\n  {C.DIM}Активных каналов не найдено. "
                  f"Попробуй повысить усиление или выйти на улицу.{C.RESET}")
            input(f"\n  {C.DIM}Enter...{C.RESET}")
            return

        # ── Классификация модуляции ────────────────────────────────────────────
        print(f"\n  {C.YELLOW}[2/2] Классификация модуляции "
              f"({len(all_hits)} каналов)...{C.RESET}\n")

        unique_freqs = sorted({h["freq_mhz"] for h in all_hits})

        for fi, fmhz in enumerate(unique_freqs):
            print(f"\r    [{fi+1}/{len(unique_freqs)}]  {fmhz:.4f} МГц ...   ",
                  end="", flush=True)
            try:
                mod, conf, bw_khz, metrics = _classify_modulation(
                    drv, fmhz * 1e6, sample_rate=CLASS_SR, gain=GAIN + 10
                )
            except Exception:
                mod, conf, bw_khz, metrics = "ERR", 0, 0.0, {}

            snr = next((h["snr_db"] for h in all_hits if h["freq_mhz"] == fmhz), 0)
            band = next((h["band"] for h in all_hits if h["freq_mhz"] == fmhz), "")

            color_mod = (C.RED   if mod in ("DMR", "TETRA") else
                         C.YELLOW if mod == "NXDN" else C.GREEN)
            conf_bar  = '█' * int(conf / 100 * 16) + '░' * (16 - int(conf / 100 * 16))

            print(f"\n    {color_mod}{fmhz:.4f} МГц  [{conf_bar}]{conf:>3}%  "
                  f"{mod:<6}  BW:{bw_khz:.1f}кГц  SNR:{snr:.1f}дБ"
                  f"  {C.DIM}{band}{C.RESET}")

            entry = {
                "freq_mhz":    fmhz,
                "modulation":  mod,
                "confidence":  conf,
                "bw_khz":      bw_khz,
                "snr_db":      snr,
                "band":        band,
                "metrics":     metrics,
                "time":        datetime.now().isoformat(timespec="seconds"),
            }
            all_class.append(entry)

    except KeyboardInterrupt:
        print(f"\n  {C.YELLOW}Прервано{C.RESET}")

    elapsed = time.time() - t0

    # ── Итог ──────────────────────────────────────────────────────────────────
    digital_hits = [c for c in all_class if c["modulation"] in ("DMR","TETRA","NXDN")]
    print(f"\n  {'─'*64}")
    print(f"  {C.BOLD}Готово:{C.RESET}  {elapsed:.0f} сек  |  "
          f"каналов: {len(all_hits)}  |  "
          f"цифровых: {color}{C.BOLD}{len(digital_hits)}{C.RESET}")

    if digital_hits:
        print(f"\n  {C.BOLD}Цифровые каналы:{C.RESET}")
        for c in sorted(digital_hits, key=lambda x: -x["confidence"]):
            col = C.RED if c["modulation"] == "TETRA" else C.MAGENTA
            print(f"  {col}  {c['freq_mhz']:.4f} МГц  "
                  f"{c['modulation']:<6}  {c['confidence']:>3}%  BW:{c['bw_khz']:.1f}кГц  "
                  f"{c['band']}{C.RESET}")

        # Подсказки для декодирования
        print(f"\n  {C.BOLD}Команды для декодирования:{C.RESET}")
        for c in digital_hits[:3]:
            fmhz = c["freq_mhz"]
            if c["modulation"] == "DMR" and dsd_tools.get("dsd"):
                print(f"  {C.DIM}rtl_fm -f {fmhz:.4f}M -s 48k -g 40 -p 0 | "
                      f"dsd -i - -o /dev/null{C.RESET}")
            elif c["modulation"] == "DMR" and dsd_tools.get("dsd-fme"):
                print(f"  {C.DIM}rtl_fm -f {fmhz:.4f}M -s 48k -g 40 | "
                      f"dsd-fme -i - -m dmr{C.RESET}")
            elif c["modulation"] == "TETRA":
                print(f"  {C.DIM}# TETRA: используй gr-osmocom + osmotetra "
                      f"на {fmhz:.4f} МГц{C.RESET}")
            elif c["modulation"] == "NXDN":
                print(f"  {C.DIM}rtl_fm -f {fmhz:.4f}M -s 12.5k -g 40 | "
                      f"dsd -i - -o /dev/null -fi{C.RESET}")

    # ── Сохранение ────────────────────────────────────────────────────────────
    json_path = Path(output_dir) / f"dsd_russia_{ts}.json"
    txt_path  = Path(output_dir) / f"dsd_russia_{ts}.txt"

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({
            "profile":       "dsd_russia",
            "hardware":      hw_type,
            "timestamp":     ts,
            "elapsed_s":     round(elapsed, 1),
            "total_channels": len(all_hits),
            "digital_channels": len(digital_hits),
            "channels":      all_class,
        }, jf, indent=2, ensure_ascii=False)

    with open(txt_path, "w", encoding="utf-8") as fw:
        fw.write(f"DSD RUSSIA SCAN  {ts}  Железо: {hw_type}\n")
        fw.write("─" * 80 + "\n")
        fw.write(f"{'МГц':>12}  {'Мод.':>6}  {'Увер.':>5}  {'BW_кГц':>7}  "
                 f"{'SNR_дБ':>7}  Диапазон\n")
        fw.write("─" * 80 + "\n")
        for c in sorted(all_class, key=lambda x: x["freq_mhz"]):
            fw.write(f"{c['freq_mhz']:>12.4f}  {c['modulation']:>6}  "
                     f"{c['confidence']:>4}%  {c['bw_khz']:>7.1f}  "
                     f"{c['snr_db']:>7.1f}  {c['band']}\n")

    print(f"\n  Файлы: {txt_path.name}  |  {json_path.name}")
    input(f"\n  {C.DIM}Enter для продолжения...{C.RESET}")


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────

def clear():
    os.system("clear")

BANNER = f"""{C.CYAN}{C.BOLD}
╔══════════════════════════════════════════════════════════════╗
║          SDR SCANNER  v2.2  —  Unified RF Detector          ║
║     PlutoSDR / ANTSDR / RTL-SDR          by unified-sdr     ║
╚══════════════════════════════════════════════════════════════╝{C.RESET}"""

def section(title, color=C.YELLOW):
    print(f"\n{color}{C.BOLD}{'─'*64}\n  {title}\n{'─'*64}{C.RESET}")

def powerbar(power_db, noise_floor, width=40):
    norm = max(0.0, min(1.0, (power_db - noise_floor) / 40.0))
    filled = int(norm * width)
    return '█' * filled + '░' * (width - filled)

def print_hit(freq_hz, power_db, noise_floor, label, color):
    bar = powerbar(power_db, noise_floor)
    snr = power_db - noise_floor
    mhz = freq_hz / 1e6
    print(f"{color}  {mhz:>10.3f} MHz  {bar}  {power_db:>6.1f} dBFS  SNR:{snr:>5.1f} dB  {label}{C.RESET}")

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM PROFILE WIZARD
# ──────────────────────────────────────────────────────────────────────────────

def configure_custom():
    clear()
    print(BANNER)
    section("СВОЙ ДИАПАЗОН")
    try:
        start = float(input(f"\n  Начало (МГц): ")) * 1e6
        stop  = float(input(f"  Конец  (МГц): ")) * 1e6
        step  = float(input(f"  Шаг    (кГц) [{C.DIM}200{C.RESET}]: ").strip() or "200") * 1e3
        gain  = int(  input(f"  Усиление dB  [{C.DIM}40{C.RESET}]: ").strip() or "40")
        mult  = float(input(f"  Порог (×шум) [{C.DIM}4.0{C.RESET}]: ").strip() or "4.0")
        if start >= stop:
            raise ValueError("start >= stop")
        p = PROFILES["custom"].copy()
        p["ranges"] = [(start, stop, step)]
        p["gain"] = gain
        p["threshold_mult"] = mult
        p["name"] = f"Custom {start/1e6:.1f}–{stop/1e6:.1f} МГц"
        p["signal_types"] = {}
        return p
    except (ValueError, KeyboardInterrupt):
        print(f"\n  {C.RED}Отмена{C.RESET}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# SCAN ENGINE
# ──────────────────────────────────────────────────────────────────────────────

def run_scan(drv, hw_type, profile_key, output_dir):
    if profile_key == "tempest":
        run_tempest_scan(drv, hw_type, output_dir)
        return
    if profile_key == "dsd_russia":
        run_dsd_scan(drv, hw_type, output_dir)
        return
    if profile_key == "custom":
        profile = configure_custom()
        if profile is None:
            return
    else:
        profile = dict(PROFILES[profile_key])

    # Clamp to hardware limits
    new_ranges = []
    for (s, e, st) in profile["ranges"]:
        cs = max(drv.freq_min, s)
        ce = min(drv.freq_max, e)
        if cs < ce:
            new_ranges.append((cs, ce, st))
    if not new_ranges:
        clear()
        print(BANNER)
        print(f"\n  {C.RED}Этот диапазон недоступен для {drv.name}{C.RESET}")
        print(f"  Диапазон железа: {drv.freq_min/1e6:.0f}–{drv.freq_max/1e6:.0f} МГц")
        input(f"\n  {C.DIM}Enter...{C.RESET}")
        return
    profile["ranges"] = new_ranges

    color = profile["color"]
    total_steps = sum(int((e - s) / st) + 1 for s, e, st in profile["ranges"])

    clear()
    print(BANNER)
    section(f"СКАНИРУЮ: {profile['name']}", color)
    print(f"\n  {C.DIM}{profile['desc']}{C.RESET}")
    print(f"\n  Железо  : {drv.name}")
    print(f"  Шагов   : {total_steps}")
    print(f"  Папка   : {output_dir}/\n")

    # Noise calibration
    print(f"  {C.YELLOW}Калибровка шумового пола...{C.RESET}", end="", flush=True)
    try:
        drv.tune(profile["ranges"][0][0], profile["gain"])
        time.sleep(0.2)
        noise_floor = measure_noise_floor(drv, (profile["ranges"][0][0], profile["ranges"][-1][1]))
    except Exception:
        noise_floor = -80.0
    threshold = noise_floor + 20 * np.log10(profile["threshold_mult"])
    print(f" {C.GREEN}ОК{C.RESET}  шум={noise_floor:.1f} dBFS  порог={threshold:.1f} dBFS\n")

    # Output setup
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(output_dir).mkdir(exist_ok=True)
    txt_path  = Path(output_dir) / f"{profile_key}_{ts}.txt"
    json_path = Path(output_dir) / f"{profile_key}_{ts}.json"

    hits = []
    step_num = 0
    t0 = time.time()

    try:
        with open(txt_path, "w") as fout:
            fout.write(f"SDR Scanner — {profile['name']}\n")
            fout.write(f"Время: {ts}  Железо: {hw_type}\n")
            fout.write(f"Шум: {noise_floor:.1f} dBFS  Порог: {threshold:.1f} dBFS\n")
            fout.write("─" * 72 + "\n")

            for (s, e, st) in profile["ranges"]:
                freq = s
                while freq <= e:
                    step_num += 1

                    try:
                        drv.tune(freq, profile["gain"])
                        time.sleep(0.025)
                        raw = drv.samples(4096)
                    except KeyboardInterrupt:
                        raise
                    except Exception:
                        freq += st
                        continue

                    if raw is None:
                        freq += st
                        continue

                    pwr = power_dbfs(raw)
                    elapsed = time.time() - t0
                    pct = step_num / total_steps
                    eta = int(elapsed / pct * (1 - pct)) if pct > 1e-3 else 0
                    bw = 30
                    bar = '█' * int(pct * bw) + '░' * (bw - int(pct * bw))
                    print(f"\r  [{bar}] {pct*100:.1f}%  {freq/1e6:.2f} МГц  ETA:{eta}s   ",
                          end="", flush=True)

                    if pwr > threshold:
                        label = identify(freq, profile["signal_types"])
                        print()
                        print_hit(freq, pwr, noise_floor, label, color)
                        hit = {
                            "freq_mhz":   round(freq / 1e6, 4),
                            "power_dbfs": round(pwr, 2),
                            "snr_db":     round(pwr - noise_floor, 2),
                            "type":       label,
                            "time":       datetime.now().isoformat(timespec="seconds"),
                        }
                        hits.append(hit)
                        fout.write(
                            f"{hit['time']}  {hit['freq_mhz']:>10.4f} МГц  "
                            f"{hit['power_dbfs']:>6.2f} dBFS  SNR:{hit['snr_db']:>5.1f} dB  "
                            f"{hit['type']}\n"
                        )
                        fout.flush()

                    freq += st

    except KeyboardInterrupt:
        print(f"\n\n  {C.YELLOW}Прервано{C.RESET}")

    elapsed = time.time() - t0
    print(f"\n\n  {'─'*60}")
    print(f"  {C.BOLD}Готово:{C.RESET} {step_num}/{total_steps} шагов  {elapsed:.0f} сек")
    print(f"  {C.BOLD}Сигналов найдено:{C.RESET} {color}{C.BOLD}{len(hits)}{C.RESET}")
    print(f"  Файлы: {txt_path.name}  |  {json_path.name}")

    if hits:
        print(f"\n  {C.BOLD}Топ-10 по SNR:{C.RESET}")
        for h in sorted(hits, key=lambda x: x["snr_db"], reverse=True)[:10]:
            print(f"  {color}  {h['freq_mhz']:.3f} МГц  SNR:{h['snr_db']:.1f} dB  {h['type']}{C.RESET}")

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({
            "profile":   profile_key,
            "hardware":  hw_type,
            "timestamp": ts,
            "noise_dbfs":    noise_floor,
            "threshold_dbfs": threshold,
            "total_steps": total_steps,
            "elapsed_s":   round(elapsed, 1),
            "hits":        hits,
        }, jf, indent=2, ensure_ascii=False)

    input(f"\n  {C.DIM}Enter для продолжения...{C.RESET}")

# ──────────────────────────────────────────────────────────────────────────────
# RESULTS BROWSER
# ──────────────────────────────────────────────────────────────────────────────

def browse_results(output_dir):
    clear()
    print(BANNER)
    section("ИСТОРИЯ СКАНИРОВАНИЙ")
    p = Path(output_dir)
    if not p.exists():
        print(f"\n  {C.DIM}Папка {output_dir}/ пуста{C.RESET}")
        input(f"\n  {C.DIM}Enter...{C.RESET}")
        return
    files = sorted(p.glob("*.json"), reverse=True)[:15]
    if not files:
        print(f"\n  {C.DIM}Нет сохранённых результатов{C.RESET}")
        input(f"\n  {C.DIM}Enter...{C.RESET}")
        return
    for i, f in enumerate(files, 1):
        try:
            d = json.loads(f.read_text())
            n = len(d.get("hits") or d.get("channels", []))
            ts = d.get("timestamp", "?")
            hw = d.get("hardware", "?")
            pr = d.get("profile", "?")
            col = C.GREEN if n else C.DIM
            print(f"  {C.GREEN}[{i:>2}]{C.RESET} {ts}  {pr:<12}  {hw:<12}  "
                  f"{col}{C.BOLD}{n} сигн.{C.RESET}")
        except Exception:
            print(f"  {C.DIM}[{i:>2}] {f.name}{C.RESET}")
    choice = input(f"\n  {C.CYAN}Номер для просмотра (Enter = назад):{C.RESET} ").strip()
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(files):
            _show_result(files[idx])

def _show_result(path):
    try:
        d = json.loads(path.read_text())
    except Exception as e:
        print(f"{C.RED}Ошибка: {e}{C.RESET}")
        input()
        return
    clear()
    print(BANNER)
    section(f"Результат: {path.name}")
    print(f"  Профиль : {d.get('profile')}   Железо: {d.get('hardware')}")
    print(f"  Шум     : {d.get('noise_dbfs', 0):.1f} dBFS   "
          f"Порог: {d.get('threshold_dbfs', 0):.1f} dBFS")
    print(f"  Шагов   : {d.get('total_steps')}   Время: {d.get('elapsed_s')} сек")
    hits = d.get("hits", [])
    print(f"\n  {C.BOLD}Сигналов: {len(hits)}{C.RESET}\n")
    for h in hits:
        snr = h.get("snr_db", 0)
        col = C.RED if snr > 20 else C.YELLOW if snr > 10 else C.GREEN
        print(f"  {col}  {h['freq_mhz']:.4f} МГц  "
              f"SNR:{snr:.1f} dB  {h.get('type', '')}{C.RESET}")
    input(f"\n  {C.DIM}Enter...{C.RESET}")

# ──────────────────────────────────────────────────────────────────────────────
# HARDWARE SELECTION
# ──────────────────────────────────────────────────────────────────────────────

def select_hardware():
    clear()
    print(BANNER)
    section("ВЫБОР ЖЕЛЕЗА")
    print()
    pluto_ok = f"{C.GREEN}✓ pyadi-iio доступен{C.RESET}" if PLUTO_AVAILABLE else f"{C.DIM}✗ pyadi-iio не найден{C.RESET}"
    rtl_ok   = f"{C.GREEN}✓ pyrtlsdr доступен{C.RESET}"  if RTL_AVAILABLE   else f"{C.DIM}✗ pyrtlsdr не найден{C.RESET}"

    print(f"  {C.GREEN}[1]{C.RESET} ADALM-Pluto / ANTSDR E200     {pluto_ok}")
    print(f"  {C.GREEN}[2]{C.RESET} RTL-SDR                       {rtl_ok}")
    print(f"  {C.GREEN}[3]{C.RESET} Эмулятор                      (тест без железа)")
    print(f"  {C.RED}[0]{C.RESET} Выход")

    while True:
        choice = input(f"\n{C.CYAN}Выбор:{C.RESET} ").strip()
        if choice == "0":
            sys.exit(0)

        elif choice == "1":
            if not PLUTO_AVAILABLE:
                print(f"  {C.RED}Установи: pip install pyadi-iio{C.RESET}")
                continue
            uri_input = input(f"  IP PlutoSDR [{C.DIM}Enter = авто{C.RESET}]: ").strip()
            uri = f"ip:{uri_input}" if uri_input else None
            drv = PlutoDriver(uri=uri)
            print(f"  {C.YELLOW}Подключаюсь...{C.RESET}", end="", flush=True)
            if drv.connect():
                print(f" {C.GREEN}✓ {drv.uri}{C.RESET}")
                time.sleep(0.8)
                return drv, "pluto"
            print(f" {C.RED}✗ Не могу подключиться{C.RESET}")
            print(f"  {C.DIM}Проверь USB/сеть и IP адрес{C.RESET}")

        elif choice == "2":
            if not RTL_AVAILABLE:
                print(f"  {C.RED}Установи: pip install pyrtlsdr{C.RESET}")
                continue
            drv = RtlDriver()
            print(f"  {C.YELLOW}Подключаюсь...{C.RESET}", end="", flush=True)
            if drv.connect():
                print(f" {C.GREEN}✓ RTL-SDR{C.RESET}")
                time.sleep(0.8)
                return drv, "rtl"
            print(f" {C.RED}✗ RTL-SDR не найден{C.RESET}")
            print(f"  {C.DIM}Проверь USB (lsusb | grep RTL){C.RESET}")

        elif choice == "3":
            drv = EmulatorDriver()
            drv.connect()
            return drv, "emulator"

# ──────────────────────────────────────────────────────────────────────────────
# MAIN MENU
# ──────────────────────────────────────────────────────────────────────────────

def main_menu(drv, hw_type, output_dir):
    key_map = {k: p for k, p, _, _ in MENU_ITEMS}
    while True:
        clear()
        print(BANNER)
        hw_color  = C.GREEN if drv.connected else C.RED
        hw_status = "ПОДКЛЮЧЕНО" if drv.connected else "НЕТ СВЯЗИ"
        print(f"\n  Железо: {hw_color}{C.BOLD}{drv.name} — {hw_status}{C.RESET}")
        print(f"  Диапазон: {drv.freq_min/1e6:.0f} – {drv.freq_max/1e6:.0f} МГц")
        print(f"  Результаты: ./{output_dir}/")

        section("ЧТО ИЩЕМ?")
        for key, _, name, desc in MENU_ITEMS:
            print(f"  {C.GREEN}[{key}]{C.RESET} {name:<22} {C.DIM}{desc}{C.RESET}")
        print()
        print(f"  {C.YELLOW}[R]{C.RESET} История сканирований")
        print(f"  {C.RED}[Q]{C.RESET} Выход")

        choice = input(f"\n{C.CYAN}Что ищем?{C.RESET} ").strip().upper()

        if choice == "Q":
            print(f"\n{C.CYAN}Пока!{C.RESET}\n")
            drv.close()
            sys.exit(0)
        elif choice == "R":
            browse_results(output_dir)
        elif choice in key_map:
            run_scan(drv, hw_type, key_map[choice], output_dir)

# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    output_dir = "rf_scans"
    args = sys.argv[1:]

    if "-h" in args or "--help" in args:
        print(f"Использование: {sys.argv[0]} [опции]")
        print("  --no-hw           эмулятор (без железа)")
        print("  --output <DIR>    папка для результатов (default: rf_scans/)")
        print("  --uri <URI>       URI PlutoSDR (напр. ip:192.168.2.1)")
        sys.exit(0)

    if "--output" in args:
        idx = args.index("--output")
        output_dir = args[idx + 1]

    if "--no-hw" in args:
        drv, hw_type = EmulatorDriver(), "emulator"
        drv.connect()
    else:
        drv, hw_type = select_hardware()

    main_menu(drv, hw_type, output_dir)


if __name__ == "__main__":
    main()
