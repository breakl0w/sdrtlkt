#!/usr/bin/env python3
"""
DSD Scanner — нормальный сканер с squelch и DSD декодированием.
Крутит частоты, при открытии squelch останавливается и пишет в dsd-fme.

Использование:
    python3 dsd_scanner.py --band mvd_uhf
    python3 dsd_scanner.py --band mvd_uhf,mvd_vhf,railru
    python3 dsd_scanner.py --freq 452.5 --mode nfm

Зависимости:
    pip install SoapySDR numpy scipy sounddevice
    sudo apt install dsd   # или собрать dsd-fme
"""

import numpy as np
import scipy.signal as signal
import sounddevice as sd
import argparse
import subprocess
import threading
import queue
import os
import wave
import time
from datetime import datetime
from collections import deque

try:
    import SoapySDR
    from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
    SOAPY_AVAILABLE = True
except ImportError:
    SOAPY_AVAILABLE = False
    print("[!] SoapySDR не найден — симуляция")

# ─── Константы ────────────────────────────────────────────────────────────────
SDR_RATE    = 2.4e6
AUDIO_RATE  = 48000       # для аудио воспроизведения
DSD_RATE    = 8000        # dsd требует 8kHz 16-bit PCM
CHUNK       = 4096
OUT_DIR     = "scanner_out"

# ─── Диапазоны ────────────────────────────────────────────────────────────────
BANDS = {
    'mvd_uhf':  ('МВД UHF ДПС/ОВД',    450.0,  463.0, 12.5, 'nfm'),
    'mvd_vhf':  ('МВД VHF дежурные',   148.0,  149.0, 12.5, 'nfm'),
    'mvd_vhf2': ('МВД VHF-2 171-173',  171.0,  173.0, 12.5, 'nfm'),
    'mchs':     ('МЧС / Пожарные',     151.0,  156.0, 12.5, 'nfm'),
    'med':      ('Скорая помощь',       164.0,  166.0, 12.5, 'nfm'),
    'railru':   ('ЖД диспетчеры',      151.7,  156.0, 25.0, 'nfm'),
    'airband':  ('Авиа VHF AM',        118.0,  137.0, 25.0, 'am'),
    'marine':   ('Морской VHF',        156.0,  174.0, 25.0, 'nfm'),
    'pmr':      ('PMR446',             446.0,  446.2, 12.5, 'nfm'),
    'lpd':      ('LPD 433',           433.075, 434.775, 25.0, 'nfm'),
    'ham2m':    ('Любит. 2м',          144.0,  146.0, 12.5, 'nfm'),
    'ham70cm':  ('Любит. 70см',        430.0,  440.0, 25.0, 'nfm'),
    'cb':       ('CB 27 МГц',           26.9,   27.4, 10.0, 'am'),
    'fm':       ('FM вещание',          88.0,  108.0,200.0, 'wfm'),
    'vhf':      ('VHF всё',            118.0,  174.0, 25.0, 'nfm'),
    'uhf':      ('UHF всё',            400.0,  470.0, 25.0, 'nfm'),
}

# ─── Demodulator ──────────────────────────────────────────────────────────────
class Demod:
    def __init__(self, sdr_rate: float, audio_rate: int):
        self.sdr_rate   = sdr_rate
        self.audio_rate = audio_rate
        self._mode      = None
        self._init('nfm')

    def _init(self, mode: str):
        if mode == self._mode:
            return
        self._mode = mode
        sr, ar = self.sdr_rate, self.audio_rate
        self.dec = int(sr / ar)

        if mode in ('nfm', 'wfm'):
            tau = 25e-6 if mode == 'nfm' else 75e-6
            a   = 1.0 / (1.0 + tau * ar)
            self.de_b, self.de_a = [a], [1.0, -(1.0 - a)]
            self.de_zi = [0.0]
            if mode == 'nfm':
                cut = 8000 / (sr / 2)
                self.pre_b, self.pre_a = signal.butter(5, cut, 'low')
                self.pre_zi = signal.lfilter_zi(self.pre_b, self.pre_a)
            else:
                self.pre_b = self.pre_a = self.pre_zi = None
        elif mode == 'am':
            cut = 4000 / (ar / 2)
            self.am_b, self.am_a = signal.butter(4, cut, 'low')
            self.am_zi = signal.lfilter_zi(self.am_b, self.am_a)

    def run(self, iq: np.ndarray, mode: str):
        """Returns (audio_normalized, signal_metric).
        signal_metric = voice-band / noise-band power ratio (computed PRE de-emphasis).
        >1.5 reliably indicates a signal (voice or digital).
        """
        self._init(mode)
        if mode in ('nfm', 'wfm'):
            if mode == 'nfm' and self.pre_b is not None:
                iq, self.pre_zi = signal.lfilter(self.pre_b, self.pre_a, iq, zi=self.pre_zi)
            fm = np.angle(iq[1:] * np.conj(iq[:-1]))
            dec = self.dec
            while dec > 1:
                step = min(dec, 10)
                fm = signal.decimate(fm, step, zero_phase=True)
                dec //= step
            # Метрик ДО де-эмфазиса: после LPF шум «выглядит» как сигнал (ложные срабатывания)
            metric = self._spectral_metric(fm)
            fm, self.de_zi = signal.lfilter(self.de_b, self.de_a, fm, zi=self.de_zi)
        elif mode == 'am':
            env = np.abs(iq)
            dec = self.dec
            while dec > 1:
                step = min(dec, 10)
                env = signal.decimate(env, step, zero_phase=True)
                dec //= step
            env -= np.mean(env)
            fm, self.am_zi = signal.lfilter(self.am_b, self.am_a, env, zi=self.am_zi)
            metric = self._spectral_metric(fm)
        else:
            return np.zeros(len(iq) // self.dec, dtype=np.float32), 0.0

        # Normalize for playback (RMS-based, not peak — peak is brittle with spikes)
        rms = float(np.sqrt(np.mean(fm ** 2)))
        if rms > 1e-9:
            fm = fm / (rms * 12) * 0.7
        fm = np.clip(fm, -0.95, 0.95)
        return fm.astype(np.float32), metric

    def _spectral_metric(self, audio: np.ndarray) -> float:
        n = min(len(audio), 2048)
        if n < 64:
            return 0.0
        spec = np.abs(np.fft.rfft(audio[:n])) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / self.audio_rate)
        v_mask = (freqs >= 300) & (freqs <= 3500)   # voice / digital signal band
        n_mask = (freqs >= 4500) & (freqs <= 8000)  # noise reference band
        v_pwr = float(np.mean(spec[v_mask])) if v_mask.sum() > 0 else 0.0
        n_pwr = float(np.mean(spec[n_mask])) if n_mask.sum() > 0 else 1e-9
        return v_pwr / (n_pwr + 1e-9)


# ─── SDR Device ───────────────────────────────────────────────────────────────
class SDRDevice:
    def __init__(self, driver: str, gain: float):
        self.driver = driver
        self.gain   = gain
        self.sdr    = None
        self.stream = None

    def open(self):
        if not SOAPY_AVAILABLE:
            print("[~] Симуляция (SoapySDR не найден)")
            return
        try:
            # E200/UHD требует addr+name → допускаем полную строку Soapy-args
            # ("driver=uhd,addr=192.168.1.10,name=ANTSDR-E200"); иначе как раньше.
            if '=' in self.driver:
                _dev = dict(kv.split('=', 1) for kv in self.driver.split(',') if '=' in kv)
            else:
                _dev = dict(driver=self.driver)
            self.sdr = SoapySDR.Device(_dev)
            self.sdr.setSampleRate(SOAPY_SDR_RX, 0, SDR_RATE)
            # AGC по дефолту в SoapyPlutoSDR — без этого setGain() игнорируется,
            # AD9364 остаётся в slow_attack и клиппит на бёрстах.
            try:
                self.sdr.setGainMode(SOAPY_SDR_RX, 0, False)
            except Exception:
                pass
            self.sdr.setGain(SOAPY_SDR_RX, 0, self.gain)
            self.stream = self.sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
            self.sdr.activateStream(self.stream)
            print(f"[+] SDR: driver={self.driver} gain={self.gain}dB")
        except Exception as e:
            print(f"[!] SDR не открылся ({e}), симуляция")
            self.sdr = None

    def tune(self, freq_hz: float):
        if self.sdr:
            self.sdr.setFrequency(SOAPY_SDR_RX, 0, freq_hz)

    def read(self, n: int) -> np.ndarray:
        if not self.sdr:
            return self._sim(n)
        buf = np.zeros(n, dtype=np.complex64)
        sr  = self.sdr.readStream(self.stream, [buf], n, timeoutUs=500000)
        return buf[:sr.ret] if sr.ret > 0 else buf

    def _sim(self, n: int) -> np.ndarray:
        t = np.linspace(0, n / SDR_RATE, n)
        s = (np.random.randn(n) + 1j * np.random.randn(n)) * 0.05
        if np.random.random() < 0.2:
            s += 0.4 * np.exp(2j * np.pi * 5e3 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 300 * t))
        return s.astype(np.complex64)

    def close(self):
        if self.sdr and self.stream:
            self.sdr.deactivateStream(self.stream)
            self.sdr.closeStream(self.stream)


# ─── DSD Pipe ─────────────────────────────────────────────────────────────────
import socket as _socket

class DSDPipe:
    """
    dsd      (оригинал): stdin 8kHz 16-bit PCM  (-i -)
    dsd-fme             : TCP 48kHz 16-bit PCM  (-i tcp:127.0.0.1:PORT)

    Автоопределение по имени: 'fme' в имени → TCP режим.
    """
    _TCP_PORT_BASE = 7350

    def __init__(self, dsd_bin: str, out_dir: str):
        self.dsd_bin  = dsd_bin
        self.out_dir  = out_dir
        self.proc     = None
        self._lock    = threading.Lock()
        self._is_fme  = 'fme' in dsd_bin.lower()
        self._tcp_srv  = None
        self._tcp_conn = None

    def available(self) -> bool:
        try:
            subprocess.run([self.dsd_bin, '--help'],
                           capture_output=True, timeout=2)
            return True
        except (FileNotFoundError, PermissionError, OSError,
                subprocess.TimeoutExpired):
            return False

    def _free_port(self) -> int:
        for port in range(self._TCP_PORT_BASE, self._TCP_PORT_BASE + 10):
            try:
                s = _socket.socket()
                s.bind(('127.0.0.1', port))
                s.close()
                return port
            except OSError:
                continue
        return self._TCP_PORT_BASE

    def _accept_thread(self):
        try:
            self._tcp_srv.settimeout(4.0)
            conn, _ = self._tcp_srv.accept()
            conn.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
            with self._lock:
                self._tcp_conn = conn
        except Exception:
            pass

    def open(self, freq_hz: float) -> str:
        self.close()
        os.makedirs(self.out_dir, exist_ok=True)
        ts      = datetime.now().strftime("%H%M%S")
        mhz     = freq_hz / 1e6
        wav_out = f"{self.out_dir}/dsd_{ts}_{mhz:.4f}MHz.wav"

        try:
            if self._is_fme:
                # TCP режим: Python — сервер, dsd-fme — клиент
                port = self._free_port()
                srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
                srv.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
                srv.bind(('127.0.0.1', port))
                srv.listen(1)
                self._tcp_srv = srv

                cmd = [
                    self.dsd_bin,
                    '-i', f'tcp:127.0.0.1:{port}',
                    '-w', wav_out,
                    '-6', wav_out.replace('.wav', '_raw.wav'),
                    '-o', 'null',
                ]
                self.proc = subprocess.Popen(cmd,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                threading.Thread(target=self._accept_thread, daemon=True).start()
                time.sleep(0.3)  # ждём TCP подключения
            else:
                # Оригинальный dsd: stdin 8kHz
                cmd = [self.dsd_bin, '-i', '-', '-n', '-w', wav_out, '-q']
                self.proc = subprocess.Popen(cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            return wav_out
        except (FileNotFoundError, OSError) as e:
            print(f"\n  [!] DSD не запустился: {e}")
            self.proc = None
            return ''

    def feed(self, audio: np.ndarray):
        """float32 audio → PCM → dsd/dsd-fme.
        audio уже при AUDIO_RATE (48kHz) — dsd-fme принимает как есть.
        Для оригинального dsd (8kHz): децимируем 48→8kHz.
        """
        if not self.proc or self.proc.poll() is not None:
            return
        if self._is_fme:
            with self._lock:
                conn = self._tcp_conn
            if conn is None:
                return
            pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
            try:
                conn.sendall(pcm.tobytes())
            except Exception:
                with self._lock:
                    self._tcp_conn = None
        else:
            audio_8k = signal.decimate(audio.astype(np.float64), 6, zero_phase=True)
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
            try: conn.close()
            except Exception: pass
        if self._tcp_srv:
            try: self._tcp_srv.close()
            except Exception: pass
            self._tcp_srv = None
        if self.proc:
            try:
                if not self._is_fme and self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None


# ─── Scanner ──────────────────────────────────────────────────────────────────
class Scanner:
    """
    Нормальный сканер:
    - Крутит список частот
    - При squelch open (RMS > порог N раз подряд) — останавливается
    - Пишет аудио в dsd-fme и/или WAV
    - Squelch tail: ещё M секунд после пропадания сигнала
    - Потом едет дальше
    """
    def __init__(self, args):
        self.args    = args
        self.sdr     = SDRDevice(args.driver, args.gain)
        self.demod   = Demod(SDR_RATE, AUDIO_RATE)
        self.dsd     = DSDPipe(args.dsd_bin, OUT_DIR) if args.dsd else None
        self.audio_q = queue.Queue(maxsize=32)
        self.freqs   = self._build_freqs()
        self.idx     = 0
        self.stats   = {'heard': 0, 'total_time': 0.0}
        os.makedirs(OUT_DIR, exist_ok=True)

    def _build_freqs(self) -> list:
        """Возвращает [(freq_hz, mode, label), ...]"""
        result = []
        a = self.args

        # Явно заданные частоты через --freq
        for f in (a.freq or []):
            result.append((f * 1e6, a.mode, f"{f:.4f}MHz"))

        # Диапазоны
        for key in [b.strip() for b in (a.band or '').split(',') if b.strip()]:
            if key not in BANDS:
                print(f"[!] Неизвестный диапазон: {key}")
                continue
            desc, start, end, step, mod = BANDS[key]
            freqs = np.arange(start * 1e6, end * 1e6, step * 1e3)
            for f in freqs:
                result.append((float(f), mod, f"{f/1e6:.4f}"))
            print(f"[+] {desc}: {len(freqs)} частот  ({mod.upper()})")

        if not result:
            print("[!] Нет частот. Укажи --band или --freq.")
            exit(1)

        print(f"[*] Итого: {len(result)} частот  |  squelch={a.squelch:.3f}  "
              f"tail={a.tail:.1f}s  step={a.step*1000:.0f}ms")
        if self.dsd:
            ok = self.dsd.available()
            print(f"[*] DSD: {'✓ ' + a.dsd_bin if ok else '✗ не найден — только WAV'}")
        return result

    def _audio_cb(self, outdata, frames, t, status):
        try:
            chunk = self.audio_q.get_nowait()
            if len(chunk) < frames:
                chunk = np.pad(chunk, (0, frames - len(chunk)))
            outdata[:, 0] = chunk[:frames]
        except queue.Empty:
            outdata[:] = 0

    def _push(self, audio: np.ndarray):
        for i in range(0, len(audio), CHUNK):
            c = audio[i:i+CHUNK]
            if len(c) < CHUNK:
                c = np.pad(c, (0, CHUNK - len(c)))
            try:
                self.audio_q.put_nowait(c)
            except queue.Full:
                pass

    def _rms(self, audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio ** 2)))

    def _try_audio_stream(self):
        if getattr(self.args, 'no_audio', False):
            return None
        try:
            stream = sd.OutputStream(
                samplerate=AUDIO_RATE, channels=1,
                dtype='float32', blocksize=CHUNK,
                callback=self._audio_cb
            )
            return stream
        except Exception as e:
            print(f"[!] Аудиовыход недоступен ({e}), продолжаем без звука")
            return None

    def _wav_open(self, freq_hz: float) -> tuple:
        ts   = datetime.now().strftime("%H%M%S")
        name = f"{OUT_DIR}/scan_{ts}_{freq_hz/1e6:.4f}MHz.wav"
        wf   = wave.open(name, 'w')
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_RATE)
        return wf, name

    def _wav_write(self, wf, audio: np.ndarray):
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())

    def run(self):
        self.sdr.open()
        n_probe  = int(SDR_RATE * self.args.step)
        squelch  = self.args.squelch
        stream   = self._try_audio_stream()

        print(f"\n{'='*60}")
        print(f"  DSD SCANNER")
        print(f"  squelch={squelch:.2f}  tail={self.args.tail:.1f}s  "
              f"step={self.args.step*1000:.0f}ms")
        print(f"  record={'scanner_out/' if self.args.record else 'OFF (add --record)'}")
        print(f"{'='*60}\n  Ctrl+C для остановки\n")

        def _scan_loop():
            try:
                while True:
                    freq, mode, label = self.freqs[self.idx % len(self.freqs)]
                    self.idx += 1

                    self.sdr.tune(freq)
                    iq            = self.sdr.read(n_probe)
                    audio, metric = self.demod.run(iq, mode)

                    bar = '█' * min(int(metric * 4), 20)
                    print(f"\r  {freq/1e6:9.4f} MHz {mode.upper():<3}  "
                          f"[{bar:<20}] sig={metric:.2f}", end='', flush=True)

                    if metric < squelch:
                        continue

                    # ── Подтверждение ─────────────────────────────────────
                    confirmed = 1
                    for _ in range(self.args.confirm - 1):
                        iq2            = self.sdr.read(n_probe)
                        audio2, met2   = self.demod.run(iq2, mode)
                        self._push(audio2)
                        if met2 >= squelch:
                            confirmed += 1
                        else:
                            break

                    if confirmed < self.args.confirm:
                        continue

                    # ── Squelch open ───────────────────────────────────────
                    self.stats['heard'] += 1
                    t_start   = time.time()
                    tail_left = 0.0
                    wf, wname = (self._wav_open(freq)
                                 if self.args.record else (None, ''))

                    if self.dsd:
                        dsd_out = self.dsd.open(freq)
                        print(f"\n  [>] {freq/1e6:.4f} MHz  #{self.stats['heard']}"
                              f"{'  -> ' + dsd_out if dsd_out else ''}")
                    else:
                        print(f"\n  [>] {freq/1e6:.4f} MHz  #{self.stats['heard']}"
                              f"{'  -> ' + wname if wname else '  (no --record)'}")

                    self._push(audio)
                    if wf:
                        self._wav_write(wf, audio)
                    if self.dsd:
                        self.dsd.feed(audio)

                    # ── Держим частоту: squelch tail ──────────────────────
                    while True:
                        iq_h              = self.sdr.read(n_probe)
                        audio_h, metric_h = self.demod.run(iq_h, mode)

                        self._push(audio_h)
                        if wf:
                            self._wav_write(wf, audio_h)
                        if self.dsd:
                            self.dsd.feed(audio_h)

                        elapsed = time.time() - t_start
                        bar_h   = '█' * min(int(metric_h * 4), 20)
                        print(f"\r  [>] {freq/1e6:.4f} MHz  "
                              f"[{bar_h:<20}] sig={metric_h:.2f}  {elapsed:.1f}s",
                              end='', flush=True)

                        if metric_h >= squelch:
                            tail_left = self.args.tail
                        else:
                            tail_left -= self.args.step
                            if tail_left <= 0:
                                break

                        if elapsed > self.args.max_hold:
                            print(f"\n  [!] max-hold {self.args.max_hold}s")
                            break

                    dur = time.time() - t_start
                    self.stats['total_time'] += dur
                    if wf:
                        wf.close()
                    if self.dsd:
                        self.dsd.close()
                    print(f"\n  [#] {freq/1e6:.4f} MHz  {dur:.1f}s")

            except KeyboardInterrupt:
                pass

        if stream:
            with stream:
                _scan_loop()
        else:
            _scan_loop()

        self.sdr.close()
        self._summary()

    def _summary(self):
        print(f"\n\n{'='*60}")
        print(f"  Сессия завершена.")
        print(f"  Поймано передач: {self.stats['heard']}")
        print(f"  Суммарно эфира:  {self.stats['total_time']:.1f}с")
        print(f"  Записи:          {OUT_DIR}/")
        print(f"{'='*60}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="DSD Scanner 📡",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--driver",    default="rtlsdr",
                   help="SoapySDR driver (rtlsdr / plutosdr / uhd)")
    p.add_argument("--band",      default="",
                   help="Диапазон(ы) через запятую: mvd_uhf,mvd_vhf,railru\n"
                        "python3 dsd_scanner.py --list-bands")
    p.add_argument("--freq",      type=float, nargs='+',
                   help="Конкретные частоты в МГц: --freq 452.5 462.4 148.1")
    p.add_argument("--mode",      default="nfm",
                   choices=["nfm", "wfm", "am"],
                   help="Модуляция для --freq (default: nfm)")
    p.add_argument("--list-bands", action="store_true",
                   help="Показать все диапазоны")

    p.add_argument("--squelch",   type=float, default=1.5,
                   help="Спектральный порог squelch: отношение голос/шум (default: 1.5)\n"
                        "1.5 = голос на 50%% сильнее шума → открываем squelch\n"
                        "Выше = строже, ниже = чувствительнее")
    p.add_argument("--confirm",   type=int,   default=2,
                   help="Подтверждений до открытия squelch (default: 2)")
    p.add_argument("--tail",      type=float, default=1.5,
                   help="Squelch tail — сколько секунд держать после пропадания (default: 1.5)")
    p.add_argument("--step",      type=float, default=0.1,
                   help="Время на частоту при сканировании, сек (default: 0.1)")
    p.add_argument("--max-hold",  type=float, default=60.0,
                   help="Максимум секунд на одной частоте (default: 60)")
    p.add_argument("--gain",      type=float, default=40.0,
                   help="Усиление SDR, дБ")

    p.add_argument("--dsd",       action="store_true",
                   help="Пустить аудио через dsd/dsd-fme")
    p.add_argument("--dsd-bin",   default="dsd-fme",
                   help="Путь к dsd/dsd-fme (default: dsd-fme)")
    p.add_argument("--record",    action="store_true",
                   help="Записывать WAV каждой передачи в scanner_out/\n"
                        "БЕЗ --record файлы не пишутся даже если папка есть!")
    p.add_argument("--no-audio",  action="store_true",
                   help="Не воспроизводить аудио (полезно при запуске от root\n"
                        "или когда sounddevice недоступен)")

    args = p.parse_args()

    if args.list_bands:
        print(f"\n  {'Ключ':<12} {'Описание':<28} {'МГц':<22} {'Мод'}")
        print(f"  {'-'*68}")
        for k, (desc, s, e, st, m) in BANDS.items():
            print(f"  {k:<12} {desc:<28} {s:.1f}–{e:.1f:<14} {m.upper()}")
        print()
        return

    if not args.band and not args.freq:
        p.print_help()
        return

    Scanner(args).run()

if __name__ == "__main__":
    main()
