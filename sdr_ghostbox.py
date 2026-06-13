#!/usr/bin/env python3
"""
SDR Ghost Box / Spirit Box
Быстрый sweep по частотам, FM demod, VAD-детектор речи, запись артефактов.
Поддерживает RTL-SDR и AntSDR E200 через SoapySDR.
"""

import numpy as np
import sounddevice as sd
import scipy.signal as signal
import argparse
import os
import socket
import time
import wave
import threading
import subprocess
import queue
from datetime import datetime
from collections import deque

try:
    import SoapySDR
    from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
    SOAPY_AVAILABLE = True
except ImportError:
    SOAPY_AVAILABLE = False
    print("[!] SoapySDR не найден, используем симуляцию")

try:
    import webrtcvad
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False
    print("[!] webrtcvad не найден (pip install webrtcvad-wheels), fallback на RMS")

# ─── Параметры по умолчанию ───────────────────────────────────────────────────
SAMPLE_RATE     = 2.4e6     # Hz SDR
AUDIO_RATE      = 16000     # Hz аудио — webrtcvad требует 8/16/32 kHz
DWELL_TIME      = 0.3       # сек на частоту
AUDIO_CHUNK     = 1024
ARTIFACT_THRESH = 0.015     # fallback RMS порог (без VAD)
ARTIFACT_DIR    = "artifacts"

# VAD: webrtcvad работает на фреймах 10/20/30 мс
VAD_FRAME_MS    = 20        # мс на фрейм
VAD_FRAME_SAMP  = int(AUDIO_RATE * VAD_FRAME_MS / 1000)  # = 320 сэмплов
# Сколько фреймов подряд с речью = "артефакт" (240мс = 12 фреймов по 20мс)
VAD_SPEECH_FRAMES_TRIGGER = 12
# Сколько тихих фреймов завершают артефакт
VAD_SILENCE_FRAMES_END    = 20   # 400мс тишины = конец сегмента
# Минимальная длина артефакта в секундах
VAD_MIN_DURATION  = 0.8
# Буфер "пре-записи" (фреймов до срабатывания VAD)
VAD_PRE_ROLL      = 5
# Спектральный порог: голос/шум ratio ниже этого = FM-шум без несущей → не кормим VAD
# 1.5 = голос на 50% сильнее высокочастотного шума → возможна речь
VAD_SPECTRAL_GATE = 1.5

# ─── DSD ──────────────────────────────────────────────────────────────────────
# dsd принимает 8kHz 16-bit mono signed PCM через stdin:
#   dsd -i - -o /dev/null -w decoded.wav
# dsd-fme (форк с лучшей поддержкой DMR):
#   dsd-fme -i - -o - | ...
DSD_AUDIO_RATE   = 8000     # dsd требует именно 8kHz
# Детектор цифры: у цифрового сигнала низкая вариация огибающей RMS
# (несущая почти постоянная), у аналога — высокая (голосовая модуляция)
DSD_VAR_THRESH   = 0.15     # если CV (коэф вариации) < порога → цифра

# ─── Диапазоны ────────────────────────────────────────────────────────────────
# (name, start_MHz, end_MHz, step_kHz, modulation, description)
BANDS = {
    # ── вещание ──────────────────────────────────────────────────────────────
    'fm':        ('FM вещание',         88.0,  108.0,  200.0, 'wfm'),
    'sw1':       ('КВ 49м (5.9-6.2)',    5.9,    6.2,    5.0, 'am'),
    'sw2':       ('КВ 25м (11.6-12.1)', 11.6,   12.1,    5.0, 'am'),
    'sw3':       ('КВ 16м (17.5-17.9)', 17.5,   17.9,    5.0, 'am'),

    # ── авиация ──────────────────────────────────────────────────────────────
    'airband':   ('Авиа VHF AM',       118.0,  137.0,   25.0, 'am'),

    # ── морской/речной ───────────────────────────────────────────────────────
    'marine':    ('Морской VHF',       156.0,  174.0,   25.0, 'nfm'),

    # ── CB/27МГц ─────────────────────────────────────────────────────────────
    'cb':        ('CB 27 МГц',          26.9,   27.4,   10.0, 'am'),

    # ── PMR/LPD/любительский ─────────────────────────────────────────────────
    'lpd':       ('LPD 433 МГц',       433.075, 434.775, 25.0, 'nfm'),
    'pmr':       ('PMR446',            446.0,  446.2,    12.5, 'nfm'),
    'ham2m':     ('Любит. 2м',         144.0,  146.0,   12.5, 'nfm'),
    'ham70cm':   ('Любит. 70см',       430.0,  440.0,   25.0, 'nfm'),

    # ── спецслужбы/транспорт ─────────────────────────────────────────────────
    'railru':    ('ЖД диспетчеры',     151.7,  156.0,   25.0, 'nfm'),
    'mun':       ('Муниципальные',     146.0,  156.0,   12.5, 'nfm'),
    'mun450':    ('Муниципальные UHF', 450.0,  470.0,   25.0, 'nfm'),

    # ── МВД / Полиция (Москва и область) ─────────────────────────────────────
    # Диапазоны для пассивного мониторинга (приём)
    'mvd_vhf':   ('МВД VHF (дежурные)',  148.0,  149.0,  12.5, 'nfm'),
    'mvd_vhf2':  ('МВД VHF-2 (171-173)', 171.0,  173.0,  12.5, 'nfm'),
    'mvd_uhf':   ('МВД UHF (ДПС/ОВД)',   450.0,  463.0,  12.5, 'nfm'),

    # ── МЧС / Пожарные ───────────────────────────────────────────────────────
    'mchs':      ('МЧС / Пожарные',      151.0,  156.0,  12.5, 'nfm'),

    # ── Скорая помощь ─────────────────────────────────────────────────────────
    'med':       ('Скорая помощь',        164.0,  166.0,  12.5, 'nfm'),

    # ── NOAA/метео ───────────────────────────────────────────────────────────
    'noaa':      ('NOAA Weather',      162.4,  162.55,  25.0, 'nfm'),

    # ── полная прогулка ───────────────────────────────────────────────────────
    'vhf':       ('VHF всё подряд',    118.0,  174.0,   25.0, 'nfm'),
    'uhf':       ('UHF всё подряд',    400.0,  470.0,   25.0, 'nfm'),
}


# ─── Multi-mode Demodulator ───────────────────────────────────────────────────
class MultiModeDemod:
    """
    Поддерживает: wfm (широкий FM), nfm (узкий FM), am
    Автоматически перенастраивается при смене mode.
    """
    def __init__(self, sample_rate: float, audio_rate: int):
        self.sample_rate = sample_rate
        self.audio_rate  = audio_rate
        self._mode       = None
        self._init_mode('wfm')

    def _init_mode(self, mode: str):
        if mode == self._mode:
            return
        self._mode = mode
        sr, ar = self.sample_rate, self.audio_rate
        self.decimation = int(round(sr / ar))
        self._dec_steps = self._factor_steps(self.decimation)

        if mode in ('wfm', 'nfm'):
            # De-emphasis: 50мкс для WFM (РФ/OIRT стандарт), 25мкс для NFM
            tau   = 50e-6 if mode == 'wfm' else 25e-6
            alpha = 1.0 / (1.0 + tau * ar)
            self.de_b  = [alpha]
            self.de_a  = [1.0, -(1.0 - alpha)]
            self.de_zi = [0.0]

            # NFM: предфильтр ±8 кГц перед демодуляцией
            if mode == 'nfm':
                cutoff = 8000 / (sr / 2)
                self.pre_b, self.pre_a = signal.butter(5, cutoff, btype='low')
                self.pre_zi = signal.lfilter_zi(self.pre_b, self.pre_a)
            else:
                self.pre_b = self.pre_a = self.pre_zi = None

        elif mode == 'am':
            # AM: ФНЧ 4 кГц после огибающей
            cutoff = 4000 / (ar / 2)
            self.am_b, self.am_a = signal.butter(4, cutoff, btype='low')
            self.am_zi = signal.lfilter_zi(self.am_b, self.am_a)

    @staticmethod
    def _factor_steps(n: int, maxf: int = 10) -> list:
        """Множители ≤ maxf, произведение точно = n.
        Старый `dec//step` терял коэффициент: 150 децимировался как ÷100
        (10, потом 15//10=1) → аудио выходило 24кГц вместо 16кГц (в 1.5× медленнее)."""
        if n <= 1:
            return []
        primes, m, d = [], n, 2
        while m > 1:
            while m % d == 0:
                primes.append(d); m //= d
            d += 1
            if d * d > m and m > 1:
                primes.append(m); break
        steps, cur = [], 1
        for p in primes:
            if p > maxf:
                if cur > 1: steps.append(cur); cur = 1
                steps.append(p)
            elif cur * p <= maxf:
                cur *= p
            else:
                steps.append(cur); cur = p
        if cur > 1:
            steps.append(cur)
        return steps

    def _decimate(self, x: np.ndarray) -> np.ndarray:
        for step in self._dec_steps:
            x = signal.decimate(x, step, zero_phase=True)
        return x

    def demod(self, iq: np.ndarray, mode: str = 'wfm'):
        """
        Returns (audio, raw_rms, sig_metric, fm_raw):
          audio    — post-AGC + post-de-emphasis, for playback / VAD
          raw_rms  — pre-AGC RMS (FM discriminator units, milliradians)
          sig_metric — voice/noise spectral ratio (pre-de-emphasis)
          fm_raw   — post-AGC but pre-de-emphasis, for DSD decoding (no LPF distortion)
        """
        self._init_mode(mode)

        if mode in ('wfm', 'nfm'):
            # Предфильтр для NFM
            if mode == 'nfm' and self.pre_b is not None:
                iq, self.pre_zi = signal.lfilter(
                    self.pre_b, self.pre_a, iq, zi=self.pre_zi)

            # FM дискриминатор
            fm = np.angle(iq[1:] * np.conj(iq[:-1]))
            fm = self._decimate(fm)

            # Спектральный метрик ПЕРЕД де-эмфазисом: шум плоский, голос — нет.
            # После де-эмфазиса НЧ искусственно усиливаются → метрик бессмысленен.
            sig_metric = self._spectral_metric(fm)

            # raw_rms до де-эмфазиса и AGC (в радианах/сэмпл)
            raw_rms = float(np.sqrt(np.mean(fm ** 2)))

            # AGC на pre-de-emphasis сигнал → fm_raw для DSD
            if raw_rms > 1e-6:
                fm_raw = fm / (raw_rms * 12 + 1e-9) * 0.7
            else:
                fm_raw = fm.copy()
            fm_raw = np.clip(fm_raw, -0.95, 0.95).astype(np.float32)

            # De-emphasis для аудио воспроизведения
            fm, self.de_zi = signal.lfilter(
                self.de_b, self.de_a, fm, zi=self.de_zi)

        elif mode == 'am':
            # Огибающая
            env = np.abs(iq)
            env = self._decimate(env)
            # Убираем DC
            env -= np.mean(env)
            # ФНЧ
            fm, self.am_zi = signal.lfilter(
                self.am_b, self.am_a, env, zi=self.am_zi)
            sig_metric = self._spectral_metric(fm)
            raw_rms = float(np.sqrt(np.mean(fm ** 2)))
            fm_raw = fm.copy()
        else:
            fm = np.zeros(len(iq) // self.decimation, dtype=np.float32)
            sig_metric = 0.0
            raw_rms = 0.0
            fm_raw = fm.copy()

        # AGC: нормализуем по raw_rms для воспроизведения и VAD
        # raw_rms уже вычислен в каждой ветке выше (до де-эмфазиса для FM)
        if raw_rms > 1e-6:
            fm = fm / (raw_rms * 12 + 1e-9) * 0.7   # целевой RMS ~0.058
        fm = np.clip(fm, -0.95, 0.95)

        return fm.astype(np.float32), raw_rms, sig_metric, fm_raw

    def _spectral_metric(self, audio: np.ndarray) -> float:
        """Отношение энергии 300-3000 Гц к 3500-8000 Гц.
        Голос: > 1.5. FM-шум без несущей: ~1.0."""
        n = min(len(audio), 2048)
        if n < 64:
            return 0.0
        spec  = np.abs(np.fft.rfft(audio[:n])) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / AUDIO_RATE)
        v = (freqs >= 300)  & (freqs <= 3000)
        h = (freqs >= 3500) & (freqs <= 8000)
        v_pwr = float(np.mean(spec[v])) if v.sum() > 0 else 0.0
        h_pwr = float(np.mean(spec[h])) if h.sum() > 0 else 1e-9
        return v_pwr / (h_pwr + 1e-9)


# ─── VAD Engine ───────────────────────────────────────────────────────────────
class VADEngine:
    """
    Обёртка над webrtcvad с состоянием.
    Принимает float32 аудио кусками, накапливает фреймы,
    возвращает списки сегментов речи как только они завершены.
    
    Агрессивность (0-3): 0 = мягкий, 3 = жёсткий (меньше ложных срабатываний)
    """
    def __init__(self, aggressiveness: int = 2, audio_rate: int = AUDIO_RATE):
        self.audio_rate   = audio_rate
        self.frame_samp   = VAD_FRAME_SAMP
        self.pre_roll     = VAD_PRE_ROLL

        if VAD_AVAILABLE:
            self.vad = webrtcvad.Vad(aggressiveness)
        else:
            self.vad = None

        self._reset_state()

    def _reset_state(self):
        self.ring_buf     = deque(maxlen=self.pre_roll)   # пре-ролл фреймов
        self.voiced_buf   = []                             # текущий сегмент речи
        self.speech_count = 0
        self.silence_count= 0
        self.in_speech    = False
        self._leftover    = np.array([], dtype=np.float32)

    def _is_speech(self, frame_f32: np.ndarray) -> bool:
        """Проверяет один фрейм (VAD_FRAME_SAMP сэмплов)"""
        if self.vad is None:
            # Fallback: простой RMS порог
            return float(np.sqrt(np.mean(frame_f32**2))) > ARTIFACT_THRESH

        # webrtcvad требует int16 bytes
        pcm = np.clip(frame_f32 * 32767, -32768, 32767).astype(np.int16)
        try:
            return self.vad.is_speech(pcm.tobytes(), self.audio_rate)
        except Exception:
            return False

    def feed(self, audio: np.ndarray, freq_hz: float) -> list:
        """
        Принимает float32 сэмплы, возвращает список завершённых сегментов:
        [{'audio': np.ndarray, 'freq': float, 'duration': float}, ...]
        """
        # Склеиваем с остатком предыдущего вызова
        buf = np.concatenate([self._leftover, audio])
        results = []

        pos = 0
        while pos + self.frame_samp <= len(buf):
            frame = buf[pos:pos + self.frame_samp]
            pos  += self.frame_samp
            is_s  = self._is_speech(frame)

            if not self.in_speech:
                self.ring_buf.append(frame)
                if is_s:
                    self.speech_count += 1
                else:
                    self.speech_count = max(0, self.speech_count - 1)

                if self.speech_count >= VAD_SPEECH_FRAMES_TRIGGER:
                    # Начало речи — включаем пре-ролл
                    self.in_speech    = True
                    self.silence_count = 0
                    self.voiced_buf   = list(self.ring_buf)
                    print(f"\r  [🎙] Речь на {freq_hz/1e6:.3f} MHz            ", flush=True)
            else:
                self.voiced_buf.append(frame)
                if not is_s:
                    self.silence_count += 1
                else:
                    self.silence_count = 0

                if self.silence_count >= VAD_SILENCE_FRAMES_END:
                    # Конец сегмента
                    segment = np.concatenate(self.voiced_buf)
                    duration = len(segment) / self.audio_rate
                    if duration >= VAD_MIN_DURATION:
                        results.append({
                            'audio':    segment,
                            'freq':     freq_hz,
                            'duration': duration,
                        })
                    self.in_speech    = False
                    self.speech_count = 0
                    self.silence_count= 0
                    self.voiced_buf   = []
                    self.ring_buf.clear()

        self._leftover = buf[pos:]
        return results

    def flush(self, freq_hz: float) -> list:
        """Принудительно завершить текущий открытый сегмент (смена частоты)"""
        results = []
        if self.in_speech and self.voiced_buf:
            segment  = np.concatenate(self.voiced_buf)
            duration = len(segment) / self.audio_rate
            if duration >= VAD_MIN_DURATION:
                results.append({
                    'audio':    segment,
                    'freq':     freq_hz,
                    'duration': duration,
                })
        self._reset_state()
        return results


# ─── Artifact Recorder ────────────────────────────────────────────────────────
class ArtifactRecorder:
    def __init__(self, out_dir: str, audio_rate: int):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir    = out_dir
        self.audio_rate = audio_rate
        self.count      = 0
        self.total_dur  = 0.0

    def save(self, segment: dict) -> str:
        self.count    += 1
        self.total_dur += segment['duration']
        ts   = datetime.now().strftime("%H%M%S_%f")[:11]
        mhz  = segment['freq'] / 1e6
        dur  = segment['duration']
        name = f"{self.out_dir}/ghost_{ts}_{mhz:.3f}MHz_{dur:.2f}s_{self.count:04d}.wav"

        audio = segment['audio']
        with wave.open(name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.audio_rate)
            pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
            wf.writeframes(pcm.tobytes())

        rms = float(np.sqrt(np.mean(audio**2)))
        print(f"\n  [👻] Артефакт #{self.count}: {mhz:.3f} MHz  "
              f"{dur:.2f}с  rms={rms:.4f}  → {name}")
        return name



# ─── Детектор типа сигнала ─────────────────────────────────────────────────────
def classify_signal(audio: np.ndarray, rms: float, var_thresh: float = DSD_VAR_THRESH) -> str:
    """
    Грубая классификация: 'analog', 'digital', 'noise'
    Метод: коэффициент вариации (CV) огибающей амплитуды.

    rms = raw FM-дискриминатор (после децимации, в рад/сэмпл):
      Нет несущей (шум):    rms ≈ 0.17  (случайные фазы)
      NFM сигнал (2.5kHz):  rms ≈ 0.005 (маленькие фазовые изменения)
      DMR (±1.8kHz):        rms ≈ 0.003

    Gate: rms > 0.05 → нет несущей → 'noise'.
    """
    if rms > 0.05:     # нет несущей — случайные фазы FM-дискриминатора
        return 'noise'
    # Огибающая через скользящее RMS (окно 20мс), audio уже после AGC
    win = max(int(AUDIO_RATE * 0.02), 1)
    envelope = np.array([
        np.sqrt(np.mean(audio[i:i+win]**2))
        for i in range(0, len(audio) - win, win // 2)
    ])
    if len(envelope) < 4:
        return 'analog'
    mean_env = float(np.mean(envelope))
    if mean_env < 1e-6:
        return 'noise'
    cv = float(np.std(envelope)) / mean_env
    return 'digital' if cv < var_thresh else 'analog'


# ─── DSD Pipe ──────────────────────────────────────────────────────────────────
class DSDPipe:
    """
    dsd  (оригинал): stdin 8kHz 16-bit PCM  →  -i -
    dsd-fme         : TCP сокет 16kHz 16-bit →  -i tcp:127.0.0.1:<port>

    Автоопределение по имени бинарника: 'fme' в имени → режим TCP.
    """
    _TCP_PORT_BASE = 7350   # будем перебирать 7350-7360 если занят

    def __init__(self, dsd_bin: str = 'dsd', out_dir: str = 'artifacts',
                 verbose: bool = False):
        self.dsd_bin  = dsd_bin
        self.out_dir  = out_dir
        self.verbose  = verbose
        self.proc     = None
        self._lock    = threading.Lock()
        self.available = self._check()
        self._is_fme  = 'fme' in dsd_bin.lower()
        # TCP mode state (dsd-fme)
        self._tcp_srv  = None
        self._tcp_conn = None
        self._tcp_port = None

    def _check(self) -> bool:
        try:
            subprocess.run([self.dsd_bin, '--help'],
                           capture_output=True, timeout=2)
            return True
        except (FileNotFoundError, PermissionError, OSError,
                subprocess.TimeoutExpired):
            return False

    def _free_port(self) -> int:
        import socket
        for port in range(self._TCP_PORT_BASE, self._TCP_PORT_BASE + 10):
            try:
                s = socket.socket()
                s.bind(('127.0.0.1', port))
                s.close()
                return port
            except OSError:
                continue
        return self._TCP_PORT_BASE

    def _accept_thread(self):
        """Ждём подключения dsd-fme к нашему TCP серверу."""
        try:
            self._tcp_srv.settimeout(4.0)
            conn, _ = self._tcp_srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._tcp_conn = conn
        except Exception:
            pass

    def _log_thread_fn(self):
        try:
            for line in self.proc.stdout:
                txt = line.decode('utf-8', errors='replace').strip()
                if txt:
                    print(f"\n  [DSD] {txt}")
        except Exception:
            pass

    def open(self, freq_hz: float):
        if not self.available:
            return
        self.close()
        os.makedirs(self.out_dir, exist_ok=True)
        ts  = datetime.now().strftime("%H%M%S")
        mhz = freq_hz / 1e6
        wav_out = f"{self.out_dir}/dsd_{ts}_{mhz:.3f}MHz.wav"

        try:
            if self._is_fme:
                # ── dsd-fme: TCP сокет ─────────────────────────────────────
                import socket
                port = self._free_port()
                self._tcp_port = port
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(('127.0.0.1', port))
                srv.listen(1)
                self._tcp_srv = srv

                # Запускаем dsd-fme — оно подключится к нашему TCP серверу
                cmd = [
                    self.dsd_bin,
                    '-i', f'tcp:127.0.0.1:{port}',
                    '-w', wav_out,   # synthesized speech (FDMA: P25/NXDN/...)
                    '-6', wav_out.replace('.wav', '_raw.wav'),  # raw 48k (DMR/TDMA)
                    '-o', 'null',    # не воспроизводить (работает без PulseAudio)
                ]
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE if self.verbose else subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                # Принимаем подключение в отдельном треде
                threading.Thread(target=self._accept_thread, daemon=True).start()
                if self.verbose:
                    threading.Thread(target=self._log_thread_fn, daemon=True).start()
                print(f"\n  [📻] dsd-fme TCP:{port}  {mhz:.3f} MHz → {wav_out}")
            else:
                # ── dsd: stdin 8kHz PCM ───────────────────────────────────
                cmd = [self.dsd_bin, '-i', '-', '-n', '-w', wav_out]
                if not self.verbose:
                    cmd.append('-q')
                self.proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                threading.Thread(target=self._log_thread_fn, daemon=True).start()
                print(f"\n  [📻] dsd stdin  {mhz:.3f} MHz → {wav_out}")
        except Exception as e:
            print(f"\n  [!] DSD не запустился: {e}")
            self.proc = None

    def feed(self, audio_16k: np.ndarray):
        if not self.is_open:
            return
        if self._is_fme:
            # TCP: dsd-fme ожидает 48kHz 16-bit signed mono (формат SDR++)
            # Ресэмплируем 16kHz → 48kHz (×3)
            with self._lock:
                conn = self._tcp_conn
            if conn is None:
                return
            audio_48k = signal.resample_poly(audio_16k, 3, 1).astype(np.float32)
            pcm = np.clip(audio_48k * 32767, -32768, 32767).astype(np.int16)
            try:
                conn.sendall(pcm.tobytes())
            except Exception:
                with self._lock:
                    self._tcp_conn = None
        else:
            # stdin: ресэмпл 16kHz → 8kHz для dsd
            audio_8k = signal.resample_poly(audio_16k, 1, 2).astype(np.float32)
            pcm = np.clip(audio_8k * 32767, -32768, 32767).astype(np.int16)
            try:
                with self._lock:
                    self.proc.stdin.write(pcm.tobytes())
                    self.proc.stdin.flush()
            except BrokenPipeError:
                pass

    @property
    def is_open(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self):
        with self._lock:
            conn = self._tcp_conn
            self._tcp_conn = None
        if conn:
            try:
                conn.close()
            except Exception:
                pass
        if self._tcp_srv:
            try:
                self._tcp_srv.close()
            except Exception:
                pass
            self._tcp_srv = None
        if self.proc:
            try:
                if not self._is_fme and self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None


# ─── SDR Backend ──────────────────────────────────────────────────────────────
class SDRDevice:
    def __init__(self, driver="rtlsdr", sample_rate=SAMPLE_RATE, gain=40, uri=None):
        self.driver      = driver
        self.sample_rate = sample_rate
        self.gain        = gain
        self.uri         = uri
        self.sdr         = None
        self.stream      = None

    def open(self):
        if not SOAPY_AVAILABLE:
            print("[~] Режим симуляции (SoapySDR не найден)")
            return False
        try:
            args = dict(driver=self.driver)
            if self.uri:
                # Парсим доп. параметры: "driver=plutosdr,uri=ip:ant.local"
                for part in self.uri.split(","):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        args[k.strip()] = v.strip()
            self.sdr = SoapySDR.Device(args)
            self.sdr.setSampleRate(SOAPY_SDR_RX, 0, self.sample_rate)
            # AGC по дефолту в SoapyPlutoSDR — без этого setGain() игнорируется,
            # AD9364 остаётся в slow_attack и клиппит на бёрстах.
            try:
                self.sdr.setGainMode(SOAPY_SDR_RX, 0, False)
            except Exception:
                pass
            self.sdr.setGain(SOAPY_SDR_RX, 0, self.gain)
            self.stream = self.sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
            self.sdr.activateStream(self.stream)
            print(f"[+] SDR открыт: driver={self.driver}, gain={self.gain}dB")
            return True
        except Exception as e:
            print(f"[!] Ошибка открытия SDR: {e}")
            return False

    def set_freq(self, freq_hz: float):
        if self.sdr:
            self.sdr.setFrequency(SOAPY_SDR_RX, 0, freq_hz)
            # Сбрасываем переходный процесс: тюнер перестраивается ~20-30мс
            n_settle = int(SAMPLE_RATE * 0.03)
            discard  = np.zeros(n_settle, dtype=np.complex64)
            self.sdr.readStream(self.stream, [discard], n_settle, timeoutUs=200_000)

    def read_samples(self, n_samples: int) -> np.ndarray:
        if self.sdr is None:
            return self._simulate(n_samples)
        # readStream отдаёт не больше одного буфера драйвера за вызов —
        # дочитываем в цикле, иначе длина чанка плавает от вызова к вызову
        buf = np.zeros(n_samples, dtype=np.complex64)
        got = 0
        while got < n_samples:
            sr = self.sdr.readStream(self.stream, [buf[got:]],
                                     n_samples - got, timeoutUs=500000)
            if sr.ret <= 0:
                break
            got += sr.ret
        return buf[:got] if got > 0 else buf

    def _simulate(self, n: int) -> np.ndarray:
        """Симуляция: белый шум + случайный 'голос' иногда"""
        t   = np.linspace(0, n / self.sample_rate, n)
        sig = (np.random.randn(n) + 1j * np.random.randn(n)) * 0.1
        # Иногда добавляем "сигнал"
        if np.random.random() < 0.3:
            f_dev = np.random.uniform(-50e3, 50e3)
            tone  = np.exp(2j * np.pi * f_dev * t)
            am    = 0.5 + 0.5 * np.sin(2 * np.pi * 400 * t)  # 400 Гц тон
            sig  += am * tone * 0.5
        return sig.astype(np.complex64)

    def close(self):
        if self.sdr and self.stream:
            self.sdr.deactivateStream(self.stream)
            self.sdr.closeStream(self.stream)


# ─── Ghost Box Scanner ────────────────────────────────────────────────────────
class GhostBox:
    def __init__(self, args):
        self.args     = args
        self.sdr      = SDRDevice(driver=args.driver, gain=args.gain, uri=args.uri)
        self.demod    = MultiModeDemod(SAMPLE_RATE, AUDIO_RATE)
        self.vad      = VADEngine(aggressiveness=args.vad_mode)
        self.recorder = ArtifactRecorder(ARTIFACT_DIR, AUDIO_RATE)
        if args.dsd:
            self.dsd = DSDPipe(dsd_bin=args.dsd_bin, out_dir=ARTIFACT_DIR,
                               verbose=args.dsd_verbose)
            if self.dsd.available:
                print(f"[*] DSD: {args.dsd_bin} найден, TCP 48kHz режим (DMR/P25/NXDN)")
            else:
                print(f"[!] DSD: '{args.dsd_bin}' не найден — DSD отключён")
                print(f"    Установи: sudo apt install dsd-fme  или укажи --dsd-bin /path/to/dsd-fme")
        else:
            self.dsd = None
        self.audio_q  = queue.Queue(maxsize=16)
        self.audio_out_rate = AUDIO_RATE   # фактическая частота аудиовыхода (см. _try_audio_stream)
        # Сквелч: ФНЧ ±100кГц для on-channel мощности + самокалибрующийся пол
        self._sq_b, self._sq_a = signal.butter(4, 100e3 / (SAMPLE_RATE / 2))
        self._sq_hist = deque(maxlen=100)
        self._squelch_open = True
        self.running  = False
        self.freq_list = self._build_freqs()
        self.freq_idx  = 0
        self.artifacts = []

    def _build_freqs(self) -> list:
        a      = self.args
        result = []

        band_keys = [b.strip() for b in a.band.split(',')] if a.band else []

        if band_keys:
            for key in band_keys:
                key = key.lower()
                if key not in BANDS:
                    print(f"[!] Неизвестный диапазон '{key}', пропускаем")
                    print(f"    Доступные: {', '.join(BANDS.keys())}")
                    continue
                desc, start, end, step, mod = BANDS[key]
                freqs = np.arange(start * 1e6, end * 1e6, step * 1e3)
                for f in freqs:
                    result.append((float(f), mod))
                print(f"[*] + {desc:<28} {start:.1f}–{end:.1f} МГц  "
                      f"шаг={step:.1f}кГц  мод={mod.upper()}  ({len(freqs)} частот)")
        else:
            # Ручной диапазон
            mod   = a.modulation
            start = a.freq_start * 1e6
            end   = a.freq_end   * 1e6
            step  = a.freq_step  * 1e3
            freqs = np.arange(start, end, step)
            for f in freqs:
                result.append((float(f), mod))
            print(f"[*] Ручной: {start/1e6:.1f}–{end/1e6:.1f} МГц  "
                  f"шаг={step/1e3:.0f}кГц  мод={mod.upper()}  ({len(freqs)} частот)")

        if not result:
            print("[!] Нет частот! Проверь параметры.")
            exit(1)

        if a.scan_mode == 'random':
            np.random.shuffle(result)

        print(f"[*] Итого: {len(result)} частот")
        print(f"[*] VAD: {'webrtcvad агрессивность=' + str(a.vad_mode) if VAD_AVAILABLE else 'RMS fallback'}")
        return result

    def _audio_callback(self, outdata, frames, time_info, status):
        try:
            chunk = self.audio_q.get_nowait()
            if len(chunk) < frames:
                chunk = np.pad(chunk, (0, frames - len(chunk)))
            outdata[:, 0] = chunk[:frames]
        except queue.Empty:
            outdata[:] = 0

    def _next_idx(self):
        """Возвращает следующий индекс частоты с учётом bounce/random/forward."""
        a = self.args
        if a.scan_mode == 'random':
            return np.random.randint(0, len(self.freq_list))

        if a.scan_mode == 'bounce':
            next_idx = self.freq_idx + self._bounce_dir
            if next_idx >= len(self.freq_list):
                self._bounce_dir = -1
                next_idx = len(self.freq_list) - 2
            elif next_idx < 0:
                self._bounce_dir = 1
                next_idx = 1
            return next_idx

        # forward (default)
        return (self.freq_idx + 1) % len(self.freq_list)

    @staticmethod
    def _reverb(audio: np.ndarray, mix: float = 0.22) -> np.ndarray:
        """Comb-filter reverb для атмосферы ghost box."""
        delays = [1847, 2251, 2657, 3271]   # сэмплы при 16 кГц
        gains  = [0.38, 0.30, 0.24, 0.18]
        out = np.zeros_like(audio)
        for d, g in zip(delays, gains):
            if d < len(audio):
                out[d:] += audio[:-d] * g
        return (audio * (1.0 - mix) + out * mix).astype(np.float32)

    def _push_audio(self, audio: np.ndarray):
        """Кладём аудио в очередь с crossfade на границах частот."""
        if not hasattr(self, '_prev_tail'):
            self._prev_tail = np.zeros(0, dtype=np.float32)

        # Fade-in: плавный вход из предыдущего чанка.
        # Длина чанков может различаться (короткие чтения SDR),
        # поэтому фейдим не больше, чем длина сохранённого хвоста.
        audio = audio.copy()
        n = min(256, len(audio) // 4, len(self._prev_tail))
        if n > 0:
            fade_in  = np.linspace(0.0, 1.0, n, dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
            audio[:n] = audio[:n] * fade_in + self._prev_tail[:n] * fade_out
        tail = min(256, len(audio) // 4)
        self._prev_tail = audio[len(audio) - tail:].copy()

        # Reverb
        if self.args.reverb:
            audio = self._reverb(audio, mix=self.args.reverb_mix)

        # Ресемплинг под фактическую частоту выхода (ALSA мог не дать 16 кГц)
        if self.audio_out_rate != AUDIO_RATE:
            g = int(np.gcd(self.audio_out_rate, AUDIO_RATE))
            audio = signal.resample_poly(
                audio, self.audio_out_rate // g, AUDIO_RATE // g).astype(np.float32)

        for i in range(0, len(audio), AUDIO_CHUNK):
            chunk = audio[i:i + AUDIO_CHUNK]
            if len(chunk) < AUDIO_CHUNK:
                chunk = np.pad(chunk, (0, AUDIO_CHUNK - len(chunk)))
            try:
                self.audio_q.put_nowait(chunk)
            except queue.Full:
                pass

    def _update_squelch(self, iq: np.ndarray) -> bool:
        """On-channel мощность (±100кГц) vs самокалибрующийся пол.
        False → канал-шум, на воспроизведение идёт тишина (а не громкий AGC-шум)."""
        if self.args.squelch <= 0:
            self._squelch_open = True
            return True
        iqf = signal.lfilter(self._sq_b, self._sq_a, iq)
        cpow_db = 10.0 * np.log10(float(np.mean(np.abs(iqf) ** 2)) + 1e-12)
        self._sq_hist.append(cpow_db)
        if len(self._sq_hist) < 12:
            self._squelch_open = True            # ещё калибруем пол
            return True
        floor_db = float(np.percentile(self._sq_hist, 20))
        self._squelch_open = cpow_db > floor_db + self.args.squelch
        return self._squelch_open

    def _process_vad(self, audio: np.ndarray, freq: float, sig_metric: float = 0.0):
        """Скармливаем аудио VAD, сохраняем готовые сегменты.
        sig_metric < VAD_SPECTRAL_GATE → это FM-шум, кормим VAD тишиной чтобы не было ложняков.
        """
        if self.args.no_vad:
            return
        if sig_metric < VAD_SPECTRAL_GATE:
            # Шум без несущей — кормим VAD тишиной, не реальным FM-шумом
            silence = np.zeros_like(audio)
            self.vad.feed(silence, freq)
            return
        for seg in self.vad.feed(audio, freq):
            path = self.recorder.save(seg)
            self.artifacts.append({**seg, 'file': path})

    def _try_audio_stream(self):
        if getattr(self.args, 'no_audio', False):
            return None
        for rate in (AUDIO_RATE, 48000, 44100):
            try:
                s = sd.OutputStream(
                    samplerate=rate, channels=1,
                    dtype='float32', blocksize=AUDIO_CHUNK,
                    callback=self._audio_callback)
                self.audio_out_rate = rate
                if rate != AUDIO_RATE:
                    print(f"[!] Аудио: {AUDIO_RATE}Hz недоступен, используем {rate}Hz (с ресемплингом)")
                return s
            except Exception:
                continue
        print("[!] Аудиовыход недоступен, продолжаем без звука")
        return None

    def run(self):
        self.running   = True
        self._bounce_dir = 1   # +1 вперёд, -1 назад
        self.sdr.open()

        stream = self._try_audio_stream()

        a = self.args
        use_vad  = not a.no_vad
        vad_str  = ("ВЫКЛ (только RMS)" if a.no_vad
                    else f"webrtcvad aggr={a.vad_mode}" if VAD_AVAILABLE
                    else "RMS fallback")
        det_str  = f"rms≥{a.rms_thresh:.3f}→hold {a.hold_dwell*1000:.0f}ms"
        print(f"\n{'='*65}")
        print(f"  👻  SDR GHOST BOX  |  VAD: {vad_str}")
        print(f"  scan={a.scan_mode}  dwell={a.dwell*1000:.0f}ms  {det_str}")
        det_mode = "только RMS" if a.no_vad else ("RMS+VAD (гибрид)" if VAD_AVAILABLE else "только RMS")
        print(f"  Детектор: {det_mode}")
        print(f"{'='*65}")
        print(f"  Ctrl+C для остановки\n")

        def _main_loop():
            try:
                while self.running:
                    freq, mod = self.freq_list[self.freq_idx]
                    self.sdr.set_freq(freq)

                    n_probe    = int(SAMPLE_RATE * a.dwell)
                    hold_chunk = max(a.dwell, 0.05)
                    hold_max   = a.hold_dwell
                    hold_spent = 0.0
                    quiet_count = 0
                    audio      = None
                    fm_raw     = None
                    raw_rms    = 0.0
                    sig_metric = 0.0

                    # ── Основной цикл на частоте ──────────────────────────────
                    dsd_opened_here = False   # открывали ли DSD на этой частоте
                    while hold_spent < hold_max and self.running:
                        n_samp    = int(SAMPLE_RATE * hold_chunk)
                        iq        = self.sdr.read_samples(n_samp)
                        audio, raw_rms, sig_metric, fm_raw = self.demod.demod(iq, mode=mod)

                        sq_open = self._update_squelch(iq)
                        self._push_audio(audio if sq_open else np.zeros_like(audio))
                        hold_spent += hold_chunk

                        # ── DSD: проверяем тип сигнала каждый чанк ───────────
                        if self.dsd and self.dsd.available:
                            sig_type = classify_signal(audio, raw_rms, a.dsd_var)
                            if sig_type == 'digital':
                                if not self.dsd.is_open:
                                    print(f"\n  [DIG] {freq/1e6:.3f} MHz → dsd-fme", flush=True)
                                    self.dsd.open(freq)
                                    dsd_opened_here = True
                                    time.sleep(0.3)  # ждём TCP подключения dsd-fme

                        if self.dsd and self.dsd.is_open:
                            # Кормим DSD pre-de-emphasis сигналом (FSK символы не искажены LPF)
                            self.dsd.feed(fm_raw)
                        else:
                            self._process_vad(audio, freq, sig_metric)

                        # ── Решение: оставаться или уйти ─────────────────────
                        if self.dsd and self.dsd.is_open:
                            # Цифра: держимся по спектральному метрику
                            # (для DMR/P25 sig_metric может быть ниже порога — даём больше шансов)
                            if sig_metric < VAD_SPECTRAL_GATE * 0.5:
                                quiet_count += 1
                                if quiet_count >= 8:   # 8 × 80мс = 640мс тишины → уходим
                                    break
                            else:
                                quiet_count = 0
                        elif a.no_vad:
                            if raw_rms > a.rms_thresh * 10:
                                quiet_count += 1
                                if quiet_count >= 2:
                                    break
                            else:
                                quiet_count = 0
                        else:
                            # Аналог: VAD решает
                            if self.vad.in_speech:
                                quiet_count = 0
                            else:
                                quiet_count += 1
                                if hold_spent > hold_chunk and quiet_count >= 2:
                                    break

                    # ── Закрываем DSD если открыт ─────────────────────────────
                    if self.dsd and self.dsd.is_open:
                        self.dsd.close()

                    # ── Сохраняем открытый VAD сегмент ───────────────────────
                    if not a.no_vad:
                        for seg in self.vad.flush(freq):
                            path = self.recorder.save(seg)
                            self.artifacts.append({**seg, 'file': path})

                    # ── Статус ────────────────────────────────────────────────
                    if audio is not None:
                        bar_len  = int(min(sig_metric / 3.0, 1.0) * 22)
                        bar      = '█' * min(bar_len, 22)
                        gate_ok  = sig_metric >= VAD_SPECTRAL_GATE
                        vad_mark = "    " if a.no_vad else ("[🎙]" if self.vad.in_speech else "    ")
                        gate_sym = "SIG" if gate_ok else "   "
                        sq_sym   = "🔇" if (a.squelch > 0 and not self._squelch_open) else "  "
                        mode_sym = {'bounce': '↕', 'random': '?', 'forward': '→'}.get(a.scan_mode, '→')
                        print(f"\r  {vad_mark}{gate_sym}{sq_sym} {mode_sym} {freq/1e6:8.3f} MHz {mod.upper():<3}"
                              f"  [{bar:<22}] sig={sig_metric:.2f}", end='', flush=True)

                    # ── Переходим к следующей частоте ─────────────────────────
                    self.freq_idx = self._next_idx()

            except KeyboardInterrupt:
                pass

        if stream:
            with stream:
                _main_loop()
        else:
            _main_loop()

        self.sdr.close()
        self._summary()

    def _summary(self):
        print(f"\n\n{'='*60}")
        print(f"  Сессия завершена.")
        print(f"  Артефактов: {self.recorder.count}  "
              f"суммарно: {self.recorder.total_dur:.1f}с")
        for a in self.artifacts[-10:]:
            print(f"  {a['freq']/1e6:.3f} MHz  {a['duration']:.2f}с  {a['file']}")
        print(f"{'='*60}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="SDR Ghost Box 👻 — гибридный RMS+VAD детектор",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--driver",      default="rtlsdr",
                   help="SoapySDR driver (rtlsdr / plutosdr / uhd)")
    p.add_argument("--band",        default="",
                   help="Пресет диапазона или список через запятую.\n"
                        "Пример: --band airband  или  --band fm,airband,pmr\n"
                        "Используй --list-bands чтобы увидеть все.")
    p.add_argument("--list-bands",  action="store_true",
                   help="Показать все доступные диапазоны и выйти")
    p.add_argument("--freq-start",  type=float, default=88.0,
                   help="Начало диапазона, МГц (если --band не задан)")
    p.add_argument("--freq-end",    type=float, default=108.0,
                   help="Конец диапазона, МГц")
    p.add_argument("--freq-step",   type=float, default=200.0,
                   help="Шаг, кГц")
    p.add_argument("--modulation",  default="wfm",
                   choices=["wfm", "nfm", "am"],
                   help="Модуляция для ручного диапазона (wfm/nfm/am)")

    p.add_argument("--uri",         default=None,
                   help="SoapySDR URI для ANTSDR: driver=plutosdr,uri=ip:ant.local")
    p.add_argument("--dwell",       type=float, default=0.10,
                   help="Зондирующее время на частоту, сек (default: 0.10 = 100мс)")
    p.add_argument("--reverb",      action="store_true", default=True,
                   help="Reverb-эффект (включён по умолчанию)")
    p.add_argument("--no-reverb",   dest="reverb", action="store_false",
                   help="Отключить reverb")
    p.add_argument("--reverb-mix",  type=float, default=0.22,
                   help="Доля reverb в миксе 0.0–1.0 (default: 0.22)")
    p.add_argument("--hold-dwell",  type=float, default=3.0,
                   help="Макс. время удержания при сигнале RMS, сек (default: 3.0)")
    p.add_argument("--rms-thresh",  type=float, default=0.02,
                   help="Порог RMS для перехода в hold-режим (default: 0.02)")
    p.add_argument("--rms-confirm", type=int,   default=2,
                   help="Сколько захватов подряд должны быть выше порога (default: 2)\n"
                        "1 = без подтверждения (старое поведение, пикает на шум)\n"
                        "2 = один пик игнорируется (рекомендуется)\n"
                        "3 = параноидальный режим")
    p.add_argument("--scan-mode",   default="bounce",
                   choices=["forward", "bounce", "random"],
                   help="Режим сканирования:\n"
                        "  forward — линейно вперёд\n"
                        "  bounce  — туда-обратно как маятник (default)\n"
                        "  random  — случайный порядок")
    p.add_argument("--gain",        type=float, default=30.0,
                   help="Усиление SDR, дБ (>~35 даёт перегруз на сильном FM)")
    p.add_argument("--squelch",     type=float, default=6.0,
                   help="Сквелч: dB над самокалибрующимся полом, чтобы открыть звук "
                        "(шумовые каналы молчат). 0 = выкл")
    p.add_argument("--vad-mode",    type=int,   default=3,
                   choices=[0, 1, 2, 3],
                   help="webrtcvad агрессивность: 0=мягкий, 3=жёсткий")
    p.add_argument("--no-vad",      action="store_true",
                   help="Отключить VAD — запись только по RMS hold")
    p.add_argument("--no-audio",    action="store_true",
                   help="Не воспроизводить аудио (при запуске от root или без звука)")
    p.add_argument("--dsd",         action="store_true",
                   help="Включить DSD декодирование цифровых сигналов (P25/DMR/D-STAR)")
    p.add_argument("--dsd-bin",     default="dsd-fme",
                   help="Путь к бинарнику dsd/dsd-fme (default: dsd-fme)")
    p.add_argument("--dsd-verbose", action="store_true",
                   help="Подробный вывод dsd (ASCII-арт и т.д.)")
    p.add_argument("--dsd-var",     type=float, default=DSD_VAR_THRESH,
                   help=f"Порог CV для детектора цифры (default: {DSD_VAR_THRESH})\n"
                        "Меньше = строже (меньше ложных срабатываний на шум)")
    # --random оставляем как алиас для совместимости
    p.add_argument("--random",      action="store_true",
                   help=argparse.SUPPRESS)
    args = p.parse_args()

    # Обратная совместимость
    if args.random:
        args.scan_mode = 'random'

    if args.list_bands:
        print(f"\n  {'Ключ':<12} {'Описание':<30} {'МГц':<22} {'Мод'}")
        print(f"  {'-'*72}")
        for key, (desc, start, end, step, mod) in BANDS.items():
            print(f"  {key:<12} {desc:<30} {start:.1f}–{end:.1f:<16} {mod.upper()}")
        print()
        return

    box = GhostBox(args)
    box.run()

if __name__ == "__main__":
    main()
