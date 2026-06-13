#!/usr/bin/env python3
"""
BLE Advertising Beacon на PlutoSDR/ANTSDR.

Передаёт корректные BLE ADV_NONCONN_IND пакеты:
  - Каналы 37 (2402 МГц), 38 (2426 МГц), 39 (2480 МГц)
  - Модуляция GFSK, BT=0.5, девиация 250 кГц, 1 Мбит/с
  - CRC-24 и whitening по BLE spec

Проверка: телефон + nRF Connect / BLE Scanner

Запуск:
  python3 ble_beacon.py
  python3 ble_beacon.py --name "MyRadar" --interval 0.1
  python3 ble_beacon.py --device ip:192.168.1.10
"""

import argparse
import struct
import time

import numpy as np
import SoapySDR
from SoapySDR import SOAPY_SDR_TX, SOAPY_SDR_CF32

# ── BLE константы ─────────────────────────────────────────────────────────────
BLE_ADV_AA      = 0x8E89BED6   # advertising access address
BLE_CRC_INIT    = 0x555555
BLE_CHANNELS    = {37: 2402e6, 38: 2426e6, 39: 2480e6}

# ── RF параметры ──────────────────────────────────────────────────────────────
SYMBOL_RATE     = 1e6           # 1 Мбит/с
SAMPLE_RATE     = 4e6           # 4 Мсэмпл/с (4 сэмпла на символ)
SPS             = 4             # samples per symbol
GFSK_BT        = 0.5
GFSK_DEV       = 250e3         # девиация 250 кГц
PLL_SETTLE_S    = 0.002         # 2 мс на перестройку PLL

# ── BLE CRC-24 ────────────────────────────────────────────────────────────────
def ble_crc(data: bytes, init: int = BLE_CRC_INIT) -> int:
    """CRC-24, polynomial x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1"""
    crc = init
    for byte in data:
        for i in range(8):
            fb = ((crc >> 23) & 1) ^ ((byte >> i) & 1)
            crc = (crc << 1) & 0xFFFFFF
            if fb:
                crc ^= 0x00065B
    return crc

# ── BLE Whitening ─────────────────────────────────────────────────────────────
def ble_whiten(data: bytes, channel: int) -> bytes:
    """LFSR whitening, polynomial x^7 + x^4 + 1, init = channel | 0x40"""
    lfsr = channel | 0x40
    out = bytearray()
    for byte in data:
        w = 0
        for i in range(8):
            bit = (byte >> i) & 1
            w |= (bit ^ (lfsr & 1)) << i
            fb = (lfsr & 1) ^ ((lfsr >> 3) & 1)
            lfsr = (lfsr >> 1) | (fb << 6)
        out.append(w)
    return bytes(out)

# ── BLE ADV_NONCONN_IND PDU ───────────────────────────────────────────────────
def build_adv_packet(mac: str, name: str) -> bytes:
    """Строит PDU + CRC (без преамбулы и access address)."""
    mac_b = bytes.fromhex(mac.replace(':', ''))[::-1]   # little-endian

    # AD structures
    ad = bytearray()
    ad += bytes([0x02, 0x01, 0x06])                      # Flags: LE General Discoverable
    name_b = name.encode('utf-8')[:20]
    ad += bytes([len(name_b) + 1, 0x09]) + name_b        # Complete Local Name

    # PDU: type=ADV_NONCONN_IND(0x02), TxAdd=1(random MAC)
    header = bytes([0x02 | (1 << 6), 6 + len(ad)])
    pdu = header + mac_b + bytes(ad)

    crc_v = ble_crc(pdu)
    crc_b = bytes([crc_v & 0xFF, (crc_v >> 8) & 0xFF, (crc_v >> 16) & 0xFF])
    return pdu + crc_b

# ── Пакет → биты (LSB first per byte) ────────────────────────────────────────
def to_bits(data: bytes):
    bits = []
    for byte in data:
        for i in range(8):
            bits.append((byte >> i) & 1)
    return bits

# ── GFSK модуляция ────────────────────────────────────────────────────────────
def gaussian_kernel(bt: float, sps: int) -> np.ndarray:
    ntaps = 4 * sps + 1
    t = np.arange(-(ntaps // 2), ntaps // 2 + 1) / sps
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    h = np.exp(-0.5 * (t / sigma) ** 2)
    return (h / h.sum()).astype(np.float32)

def gfsk_modulate(bits, sps: int, deviation: float, fs: float, bt: float) -> np.ndarray:
    symbols = np.array([1.0 if b else -1.0 for b in bits], dtype=np.float32)
    up = np.repeat(symbols, sps)
    h = gaussian_kernel(bt, sps)
    filtered = np.convolve(up, h, mode='same')
    phase = np.cumsum(filtered) * (2 * np.pi * deviation / fs)
    return np.exp(1j * phase).astype(np.complex64)

# ── Генерация IQ для одного BLE канала ───────────────────────────────────────
def make_packet_iq(channel: int, mac: str, name: str) -> np.ndarray:
    # Преамбула: LSB access address = 0 → 0x55 (01010101)
    preamble = 0x55 if (BLE_ADV_AA & 1) == 0 else 0xAA

    raw = build_adv_packet(mac, name)
    whitened = ble_whiten(raw, channel)

    frame = bytes([preamble]) + struct.pack('<I', BLE_ADV_AA) + whitened
    bits = to_bits(frame)
    iq = gfsk_modulate(bits, SPS, GFSK_DEV, SAMPLE_RATE, GFSK_BT)

    guard = np.zeros(int(SAMPLE_RATE * 0.0002), dtype=np.complex64)  # 200 мкс тишины
    return np.concatenate([guard, iq, guard])

# ── Открыть TX устройство ─────────────────────────────────────────────────────
def open_tx(uri_hint: str = None):
    candidates = []
    if uri_hint:
        candidates.append(uri_hint)
    candidates += ["usb:", "ip:192.168.2.1", "ip:pluto.local",
                   "ip:192.168.1.10", "ip:ant.local"]

    for uri in candidates:
        try:
            dev = SoapySDR.Device({'driver': 'plutosdr', 'uri': uri})
            print(f"  TX: {uri}  ({dev.getHardwareKey()})")
            return dev
        except Exception:
            continue

    # fallback: любое enumerate
    devs = SoapySDR.Device.enumerate()
    if devs:
        dev = SoapySDR.Device(dict(devs[0]))
        print(f"  TX: {dict(devs[0]).get('uri','?')}")
        return dev

    raise RuntimeError("SDR устройство не найдено")

# ── TX блок данных через SoapySDR ─────────────────────────────────────────────
def tx_iq(stream, dev, iq: np.ndarray):
    pos = 0
    while pos < len(iq):
        chunk = min(4096, len(iq) - pos)
        sr = dev.writeStream(stream, [iq[pos:pos + chunk]], chunk,
                             timeoutUs=2_000_000)
        if sr.ret > 0:
            pos += sr.ret

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='BLE Beacon на PlutoSDR')
    parser.add_argument('--name',     default='PlutoSDR Beacon', help='Имя в BLE')
    parser.add_argument('--mac',      default='DE:AD:BE:EF:CA:FE', help='Random MAC')
    parser.add_argument('--gain',     type=float, default=0.0,  help='TX gain dB')
    parser.add_argument('--interval', type=float, default=0.1,  help='Adv интервал (с)')
    parser.add_argument('--device',   default=None, help='URI устройства')
    parser.add_argument('--channel',  type=int, default=None, choices=[37,38,39],
                        help='Только один канал (по умолч. все 3)')
    args = parser.parse_args()

    channels = [args.channel] if args.channel else [37, 38, 39]

    print(f"\nBLE Beacon")
    print(f"  Имя:      {args.name}")
    print(f"  MAC:      {args.mac}")
    print(f"  Каналы:   {channels}")
    print(f"  Интервал: {args.interval*1000:.0f} мс")
    print()

    # Генерируем IQ заранее
    print("Генерируем пакеты...")
    packets = {}
    for ch in channels:
        iq = make_packet_iq(ch, args.mac, args.name)
        packets[ch] = iq
        dur_us = len(iq) / SAMPLE_RATE * 1e6
        print(f"  Канал {ch} ({BLE_CHANNELS[ch]/1e6:.0f} МГц): "
              f"{len(iq)} сэмплов = {dur_us:.0f} мкс")

    print()
    dev = open_tx(args.device)
    dev.setSampleRate(SOAPY_SDR_TX, 0, SAMPLE_RATE)
    dev.setGain(SOAPY_SDR_TX, 0, args.gain)

    stream = dev.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)
    dev.activateStream(stream)

    print("\nСтарт! Открой nRF Connect на телефоне → Scanner")
    print(f"Должно появиться устройство: '{args.name}'")
    print("Ctrl+C для остановки\n")

    sent = 0
    try:
        while True:
            for ch in channels:
                dev.setFrequency(SOAPY_SDR_TX, 0, BLE_CHANNELS[ch])
                time.sleep(PLL_SETTLE_S)
                tx_iq(stream, dev, packets[ch])

            sent += len(channels)
            if sent % 30 == 0:
                print(f"  Пакетов отправлено: {sent}", end='\r')

            time.sleep(max(0, args.interval - len(channels) * PLL_SETTLE_S))

    except KeyboardInterrupt:
        print(f"\n\nОтправлено пакетов: {sent}")
    finally:
        dev.deactivateStream(stream)
        dev.closeStream(stream)
        print("Стоп.")

if __name__ == '__main__':
    main()
