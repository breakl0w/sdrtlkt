#!/usr/bin/env python3
"""Проверяем что RX принимает сигнал и TX передаёт."""
import numpy as np
import SoapySDR
from SoapySDR import SOAPY_SDR_TX, SOAPY_SDR_RX, SOAPY_SDR_CF32

FREQ = 433e6                                                                                                                                               
RATE = 2e6
N    = 8192

def open_rx(args, gain=50):
    dev = SoapySDR.Device(args)
    dev.setSampleRate(SOAPY_SDR_RX, 0, RATE)
    dev.setFrequency(SOAPY_SDR_RX, 0, FREQ)
    dev.setGain(SOAPY_SDR_RX, 0, gain)
    s = dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
    dev.activateStream(s)
    return dev, s

def capture(dev, stream, n=N):
    buf = np.zeros(n, dtype=np.complex64)
    pos = 0
    while pos < n:
        sr = dev.readStream(stream, [buf[pos:]], n - pos, timeoutUs=3_000_000)
        if sr.ret > 0:
            pos += sr.ret
    return buf

def power_dbm(sig):
    return 10 * np.log10(np.mean(np.abs(sig)**2) + 1e-12)

def open_tx(args):
    dev = SoapySDR.Device(args)
    dev.setSampleRate(SOAPY_SDR_TX, 0, RATE)
    dev.setFrequency(SOAPY_SDR_TX, 0, FREQ)
    dev.setGain(SOAPY_SDR_TX, 0, 0)
    s = dev.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)
    dev.activateStream(s)
    return dev, s

print("=== SDR диагностика ===\n")

# 1. Все устройства
devs = SoapySDR.Device.enumerate()
print(f"Найдено устройств: {len(devs)}")
for i, d in enumerate(devs):
    print(f"  [{i}] {dict(d)}")

# 2. Открываем ANTSDR E200 как RX
print("\n--- RX (ANTSDR E200 @ 192.168.1.10) ---")
try:
    rx_args = {'driver': 'plutosdr', 'uri': 'ip:192.168.1.10'}
    rx_dev, rx_stream = open_rx(rx_args, gain=50)

    # Захват без TX
    sig_no_tx = capture(rx_dev, rx_stream)
    pwr_no_tx = power_dbm(sig_no_tx)
    print(f"Мощность без TX:  {pwr_no_tx:.1f} дБ  (шум floor)")

except Exception as e:
    print(f"[ERR] RX не открылся: {e}")
    exit(1)

# 3. Открываем PlutoSDR Nano как TX
print("\n--- TX (PlutoSDR Nano, USB) ---")
try:
    # Попробуем найти USB PlutoSDR
    tx_args = None
    for d in devs:
        d = dict(d)
        if 'usb' in d.get('uri', ''):
            tx_args = d
            break
    if tx_args is None:
        tx_args = {'driver': 'plutosdr', 'uri': 'ip:192.168.2.1'}

    tx_dev, tx_stream = open_tx(tx_args)
    print(f"TX запущен: {tx_args}")

    # Шлём несущую непрерывно пока идёт захват
    carrier = np.ones(4096, dtype=np.complex64)
    import threading, time

    def keep_tx():
        for _ in range(500):
            if not running_tx[0]:
                break
            tx_dev.writeStream(tx_stream, [carrier], len(carrier))

    running_tx = [True]
    t = threading.Thread(target=keep_tx, daemon=True)
    t.start()
    time.sleep(0.2)

    sig_with_tx = capture(rx_dev, rx_stream)
    running_tx[0] = False
    t.join(timeout=1)
    pwr_with_tx = power_dbm(sig_with_tx)
    print(f"Мощность с TX:    {pwr_with_tx:.1f} дБ")
    print(f"Разница:          {pwr_with_tx - pwr_no_tx:+.1f} дБ  (должна быть > 10 дБ если TX слышно)")

except Exception as e:
    print(f"[ERR] TX: {e}")

# 4. Спектр
print("\n--- Спектр RX (топ-5 пиков) ---")
try:
    sig = capture(rx_dev, rx_stream)
    sig -= sig.mean()
    spec = np.abs(np.fft.fftshift(np.fft.fft(sig)))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(sig), 1/RATE))

    top5 = np.argsort(spec)[-5:][::-1]
    for i in top5:
        print(f"  {freqs[i]:+8.0f} Гц  →  {20*np.log10(spec[i]+1e-9):6.1f} дБ")

except Exception as e:
    print(f"[ERR] Спектр: {e}")

print("\nГотово.")
