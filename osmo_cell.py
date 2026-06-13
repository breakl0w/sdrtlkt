#!/usr/bin/env python3
"""
osmo cell — лаунч-оркестратор своей GSM-соты (Osmocom CNI + osmo-trx-uhd на ANTSDR E200).

Не генерит конфиги — использует готовые из /etc/osmocom/. Поднимает 7 демонов
по порядку (ядро → радио), health-check, аккуратный teardown.

⚠️ ЮРИДИКА: osmo-trx/bts ПЕРЕДАЮТ на сотовых частотах. Только лаба:
   Faraday-бокс + свои программируемые SIM + свой телефон + минимальная мощность.
   Открытый эфир / чужие абоненты (IMSI-catcher) — незаконно.

    sudo ./osmo_cell.py --dry-run     # проверить готовность, НЕ передавать
    sudo ./osmo_cell.py --up          # поднять соту (спросит подтверждение)
    sudo ./osmo_cell.py --status
    sudo ./osmo_cell.py --stop
"""
import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

CFG_DIR = Path("/etc/osmocom")
RUN_DIR = Path("/tmp/osmo-cell")
E200_ADDR = "192.168.1.10"        # E200 в UHD/B210-режиме (см. osmo-trx.cfg)

# Порядок: ядро поднимается ДО радио (BTS цепляется к BSC по Abis, к TRX по UDP).
# (имя, конфиг, VTY-порт для health-check, передаёт_ли_RF)
DAEMONS = [
    ("osmo-stp",      "osmo-stp.cfg",      4239, False),
    ("osmo-hlr",      "osmo-hlr.cfg",      4258, False),
    ("osmo-mgw",      "osmo-mgw.cfg",      4243, False),
    ("osmo-msc",      "osmo-msc.cfg",      4254, False),
    ("osmo-bsc",      "osmo-bsc.cfg",      4242, False),
    ("osmo-trx-uhd",  "osmo-trx.cfg",      4236, True),    # ← RF
    ("osmo-bts-trx",  "osmo-bts-trx.cfg",  4241, True),    # ← RF
]

C = {"g": "\033[32m", "r": "\033[31m", "y": "\033[33m", "c": "\033[36m", "d": "\033[2m", "0": "\033[0m"}


def log(msg, col="0"):
    print(f"{C.get(col,'')}{msg}{C['0']}", flush=True)


def resolve(name):
    return shutil.which(name) or shutil.which(name, path="/usr/local/bin:/usr/bin")


def find_pysim():
    """pySim-prog.py из PATH или из клона (~/pysim)."""
    p = resolve("pySim-prog.py")
    if p:
        return p
    for d in (Path.home() / "pysim", Path("/home/yurcev/pysim"), Path("/opt/pysim")):
        f = d / "pySim-prog.py"
        if f.exists():
            return str(f)
    return None


def vty_up(port, timeout=0.5):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def check_readiness():
    """Проверка готовности без передачи. Возвращает True если можно стартовать."""
    ok = True
    log("\n── Готовность ─────────────────────────────", "c")
    for name, cfg, _, _ in DAEMONS:
        b = resolve(name)
        c = (CFG_DIR / cfg).exists()
        mark = f"{C['g']}✓{C['0']}" if (b and c) else f"{C['r']}✗{C['0']}"
        log(f"  {mark} {name:14} bin={'да' if b else 'НЕТ'}  cfg={cfg if c else 'НЕТ'}")
        ok = ok and bool(b) and c
    # E200 в UHD?
    e200 = False
    if resolve("uhd_find_devices"):
        try:
            r = subprocess.run(["uhd_find_devices", f"--args=addr={E200_ADDR}"],
                               capture_output=True, text=True, timeout=8)
            e200 = "No UHD" not in (r.stdout + r.stderr) and "0 devices" not in (r.stdout + r.stderr) \
                   and ("Device Address" in r.stdout or "serial" in r.stdout.lower())
        except (subprocess.TimeoutExpired, OSError):
            e200 = False
    log(f"  {'✓' if e200 else '✗'} ANTSDR E200 @ {E200_ADDR} (UHD): {'найден' if e200 else 'НЕ найден — нужен для TRX'}",
        "g" if e200 else "y")
    # pySim + ридер (для прописки IMSI/Ki/OPc в SIM и HLR)
    pysim = find_pysim()
    log(f"  {'✓' if pysim else '!'} pySim: {pysim or 'НЕТ — клонируй osmocom/pysim'}",
        "g" if pysim else "y")
    reader = False
    if resolve("opensc-tool"):
        try:
            r = subprocess.run(["opensc-tool", "--list-readers"],
                               capture_output=True, text=True, timeout=5)
            reader = "No smart card readers" not in (r.stdout + r.stderr)
        except (subprocess.TimeoutExpired, OSError):
            reader = False
    pcscd = subprocess.run(["pgrep", "-x", "pcscd"], capture_output=True).returncode == 0
    log(f"  {'✓' if reader else '!'} SIM-ридер: {'карта/ридер виден' if reader else 'не вижу (воткни ридер с картой)'}"
        f"  (pcscd {'жив' if pcscd else 'не запущен'})", "g" if reader else "y")
    return ok, e200


def tune_sysctl():
    """UHD-стрим требует больших сокет-буферов (иначе underrun)."""
    for k in ("net.core.rmem_max", "net.core.wmem_max"):
        subprocess.run(["sysctl", "-w", f"{k}=2500000"], capture_output=True)


def confirm_tx():
    log("\n" + "═" * 60, "r")
    log("  ⚠️  СЕЙЧАС ПОЙДЁТ ПЕРЕДАЧА НА СОТОВЫХ ЧАСТОТАХ", "r")
    log("  Подтверждаешь ЛАБОРАТОРНЫЕ условия?", "r")
    log("    • Faraday-бокс / экран  • свои SIM  • свой телефон  • мин. мощность", "y")
    log("═" * 60, "r")
    try:
        ans = input("  Набери LAB чтобы продолжить: ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans == "LAB"


def start(daemon):
    name, cfg, port, _ = daemon
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    binp = resolve(name)
    logf = open(RUN_DIR / f"{name}.log", "w")
    proc = subprocess.Popen([binp, "-c", str(CFG_DIR / cfg)],
                            stdout=logf, stderr=subprocess.STDOUT)
    (RUN_DIR / f"{name}.pid").write_text(str(proc.pid))
    # health: пережил 2с и (если есть VTY) порт слушает
    for _ in range(8):
        time.sleep(0.25)
        if proc.poll() is not None:
            tail = (RUN_DIR / f"{name}.log").read_text().splitlines()[-6:]
            log(f"  ✗ {name} упал (код {proc.returncode}):", "r")
            for ln in tail:
                log(f"      {ln}", "d")
            return False
    up = vty_up(port)
    log(f"  ✓ {name:14} pid={proc.pid}  vty:{port} {'слушает' if up else '(нет ответа, но жив)'}",
        "g" if up else "y")
    return True


def cmd_up(args):
    if os.geteuid() != 0:
        log("⚠️  Не root. Демонам и sysctl нужен sudo: sudo ./osmo_cell.py --up", "y")
    ready, e200 = check_readiness()
    if not ready:
        log("\n✗ Не хватает бинарей/конфигов — старт отменён.", "r")
        return 1
    if not e200:
        log("\n✗ E200 в UHD не найден — TRX не поднять. Проверь boot-свитч (SD), addr, питание.", "r")
        return 1
    if not args.yes_lab and not confirm_tx():
        log("Отменено (не подтверждено LAB).", "y")
        return 1
    log("\n── sysctl tuning ──", "c"); tune_sysctl()
    log("\n── Подъём соты ───────────────────────────", "c")
    started = []
    for d in DAEMONS:
        if not start(d):
            log("\n✗ Сбой — откатываю уже поднятое.", "r")
            stop_all()
            return 1
        started.append(d[0])
        time.sleep(0.6)
    log("\n✅ Сота поднята. Демоны: " + ", ".join(started), "g")
    log("   Телефон → attach. HLR VTY :4258 (subscriber create), BSC :4242.", "d")
    log("   Остановить: sudo ./osmo_cell.py --stop", "d")
    return 0


def stop_all():
    if not RUN_DIR.exists():
        log("Нет запущенной соты (нет /tmp/osmo-cell).", "y"); return 0
    for name, _, _, _ in reversed(DAEMONS):       # радио гасим первым
        pidf = RUN_DIR / f"{name}.pid"
        if not pidf.exists():
            continue
        try:
            pid = int(pidf.read_text())
            os.kill(pid, signal.SIGTERM)
            for _ in range(12):
                time.sleep(0.25)
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
            else:
                os.kill(pid, signal.SIGKILL)
            log(f"  ✓ остановлен {name} (pid {pid})", "g")
        except (ValueError, OSError):
            log(f"  · {name} уже не работает", "d")
        pidf.unlink(missing_ok=True)
    return 0


def cmd_status(args):
    log("── Статус соты ───────────────────────────", "c")
    any_up = False
    for name, _, port, _ in DAEMONS:
        pidf = RUN_DIR / f"{name}.pid"
        alive = False
        if pidf.exists():
            try:
                os.kill(int(pidf.read_text()), 0); alive = True
            except (ValueError, OSError):
                alive = False
        any_up = any_up or alive
        mark = f"{C['g']}● up  {C['0']}" if alive else f"{C['d']}○ down{C['0']}"
        vty = "vty✓" if (alive and vty_up(port)) else ""
        log(f"  {mark} {name:14} {vty}")
    if not any_up:
        log("  (сота не поднята)", "d")
    return 0


def main():
    p = argparse.ArgumentParser(description="Лаунч-оркестратор GSM-соты (Osmocom + osmo-trx-uhd)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--up", action="store_true", help="поднять соту (по умолчанию)")
    g.add_argument("--stop", action="store_true", help="остановить все демоны")
    g.add_argument("--status", action="store_true", help="статус демонов")
    g.add_argument("--dry-run", action="store_true", help="проверить готовность, НЕ передавать")
    p.add_argument("--yes-lab", action="store_true", help="пропустить интерактивное LAB-подтверждение")
    args = p.parse_args()

    if args.dry_run:
        ready, e200 = check_readiness()
        log("\nDry-run: ничего не запущено, передачи нет.", "c")
        return 0 if ready else 1
    if args.stop:
        return stop_all()
    if args.status:
        return cmd_status(args)
    return cmd_up(args)   # default


if __name__ == "__main__":
    sys.exit(main())
