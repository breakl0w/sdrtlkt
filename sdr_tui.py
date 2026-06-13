#!/usr/bin/env python3
"""
SDR CONSOLE — лаунчер SDR-скриптов как пульт радиоразведки.

Дизайн (interface-design): не «список», а приёмная консоль.
  • фосфор по near-black — ночная работа со спектром
  • категория скрипта = энергия из карты водопада:
        RX (пассив)  — cyan   (холодная энергия)
        ANALYZE      — амбер   (радар/tempest/пассив-радар)
        CELL         — зелёный (GSM/osmo)
        TX/JAMMER    — magenta (горячая энергия, опасно)
  • выбранная строка — янтарный VFO-маркер, как настроенная частота
  • запуск через suspend(): скрипт получает настоящий терминал и Ctrl+C

    pip install --break-system-packages textual
    ./sdr_tui.py
"""
import ast
import os
import subprocess
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Input, Label, Static

HERE = Path(__file__).resolve().parent
SELF = Path(__file__).name

# ── Карта водопада: категория → (метка, глиф, цвет) ───────────────────────────
CAT_RX      = ("RX",      "▼", "#34d3ee")   # холодная — пассивный приём
CAT_CELL    = ("CELL",    "◆", "#3ee07a")   # зелёный — сотовое/GSM/osmo
CAT_ANALYZE = ("ANALYZE", "◈", "#ffb000")   # янтарь — радар/tempest/анализ
CAT_TX      = ("TX",      "▲", "#ff8a3d")   # оранжевый — легальная передача
CAT_JAM     = ("JAM",     "✷", "#ff3b6b")   # magenta — джаммеры (самая горячая)
CAT_TOOL    = ("TOOL",    "·", "#6b8b7e")   # прочее

TXT_PRIMARY = "#d7e7df"   # мягкий фосфор-белый
TXT_DIM     = "#6b8b7e"   # описания
TXT_MUTED   = "#3f5a50"   # разделители/метаданные
AMBER       = "#ffb000"


def categorize(name: str, desc: str):
    s = (name + " " + desc).lower()
    # джаммеры/глушилки — самое горячее
    if any(k in s for k in ("jammer", "jamming", "flood", "jam ", "_jam", "глуш")):
        return CAT_JAM
    # легальная передача: dvbt, микрофон, beacon, transmitter, *_tx
    if any(k in s for k in ("dvbt", "dvb-t", "_tx", "mic_tx", "uhf_mic", "_mic", "beacon",
                            "transmitter", "rhcp", "передач", "микрофон")):
        return CAT_TX
    if any(k in s for k in ("grgsm", "gsm", "osmo", "imsi", "cell")):
        return CAT_CELL
    if any(k in s for k in ("tempest", "passive_radar", "radar", "doppler", "fmcw")):
        return CAT_ANALYZE
    if any(k in s for k in ("scan", "ghost", "dsd", "spectrum", "ble", "check", "inspect")):
        return CAT_RX
    return CAT_TOOL


def hardware(name: str) -> str:
    n = name.lower()
    if "pluto" in n or "iio" in n:    return "PLUTO"
    if "e200" in n or "antsdr" in n:  return "ANTSDR"
    if "uhd" in n:                    return "USRP"
    if "rtl" in n or "ghost" in n or "dsd" in n: return "RTL"
    return ""


def describe(path: Path) -> str:
    try:
        src = path.read_text(errors="ignore")
    except OSError:
        return ""
    try:
        doc = ast.get_docstring(ast.parse(src))
        if doc:
            for line in doc.splitlines():
                if line.strip():
                    return line.strip()
    except SyntaxError:
        pass
    for line in src.splitlines()[:15]:
        s = line.strip()
        if s.startswith("#!") or not s:
            continue
        if s.startswith("#"):
            text = s.lstrip("#").strip()
            low = text.lower()
            if text and "coding:" not in low and "-*-" not in text and not low.startswith(("vim:", "type:")):
                return text
        else:
            break
    return ""


def discover():
    rows = []
    for p in sorted(HERE.glob("*.py")):
        if p.name == SELF or p.name.startswith("_"):
            continue
        desc = describe(p)
        rows.append((p.name, desc, categorize(p.name, desc), hardware(p.name)))
    # порядок групп = холодно→горячо: RX → CELL → ANALYZE → TX → JAM → TOOL
    order = {CAT_RX: 0, CAT_CELL: 1, CAT_ANALYZE: 2, CAT_TX: 3, CAT_JAM: 4, CAT_TOOL: 5}
    rows.sort(key=lambda r: (order[r[2]], r[0]))
    return rows


class ArgsScreen(ModalScreen):
    BINDINGS = [Binding("escape", "cancel", "Отмена")]

    def __init__(self, script: str, color: str):
        super().__init__()
        self.script = script
        self.color = color

    def compose(self) -> ComposeResult:
        with Vertical(id="argbox"):
            yield Static(Text(f"▶ {self.script}", style=f"bold {self.color}"), id="argtitle")
            yield Static("аргументы запуска", id="arghint")
            with Horizontal(id="argline"):
                yield Label(Text(">", style=f"bold {AMBER}"))
                yield Input(placeholder="--help   ·   --band fm --squelch 6", id="argin")

    def on_mount(self) -> None:
        self.query_one("#argin", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class SDRConsole(App):
    CSS = """
    Screen { background: #070b0e; }

    #banner { height: 1; padding: 0 1; background: #070b0e; }
    #legend { height: 1; padding: 0 1; color: #3f5a50; }

    #tuner { height: 1; padding: 0 1; background: #0b1318; }
    #tuner Label { color: #ffb000; text-style: bold; }
    #tuner Input {
        border: none; background: #0b1318; color: #d7e7df; height: 1; padding: 0 1;
    }
    #tuner Input:focus { background: #0e1a20; }

    DataTable { background: #070b0e; color: #d7e7df; border: none; }
    DataTable > .datatable--header {
        background: #070b0e; color: #3f5a50; text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #2a2206; color: #ffd479; text-style: bold;
    }
    DataTable > .datatable--hover { background: #0e1a20; }

    #argbox {
        width: 70%; height: auto; margin: 6 8; padding: 1 2;
        background: #0e151b; border: round #ffb000;
    }
    #arghint { color: #3f5a50; margin-bottom: 1; }
    #argline { height: 1; }
    #argline Label { padding: 0 1 0 0; }
    #argbox Input { border: none; background: #0b1318; color: #d7e7df; height: 1; padding: 0 1; }

    Footer { background: #0b1318; }
    """
    BINDINGS = [
        Binding("enter", "run", "Запустить"),
        Binding("slash", "focus_filter", "Фильтр"),
        Binding("ctrl+r", "refresh", "Обновить"),
        Binding("escape", "clear_filter", "Сброс"),
        Binding("ctrl+c,q", "quit", "Выход"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield Static(id="legend")
        with Horizontal(id="tuner"):
            yield Label("◢◤")
            yield Input(placeholder="настройка: имя · band · hw  (esc — сброс)", id="filter")
        table = DataTable(id="list", cursor_type="row", zebra_stripes=False)
        table.show_cursor = True
        yield table
        yield Footer()

    def on_mount(self) -> None:
        self.title = "SDR CONSOLE"
        self.rows = discover()
        t = self.query_one("#list", DataTable)
        t.add_column("", width=1)
        t.add_column(Text("СКРИПТ", style=TXT_MUTED), width=30)
        t.add_column(Text("ОПИСАНИЕ", style=TXT_MUTED), width=46)
        t.add_column(Text("HW", style=TXT_MUTED), width=7)
        self._banner()
        self._legend()
        self._fill("")
        t.focus()

    def _banner(self) -> None:
        n = len(self.rows)
        b = Text()
        b.append("◢◤ SDR CONSOLE", style="bold #6ee7a8")
        b.append("   │   ", style=TXT_MUTED)
        b.append(f"{n} модулей", style=TXT_DIM)
        b.append("   │   ", style=TXT_MUTED)
        b.append(str(HERE), style=TXT_MUTED)
        self.query_one("#banner", Static).update(b)

    def _legend(self) -> None:
        leg = Text()
        for (lbl, glyph, color) in (CAT_RX, CAT_CELL, CAT_ANALYZE, CAT_TX, CAT_JAM):
            leg.append(f"{glyph} {lbl}  ", style=color)
        leg.append("  холодно→горячо", style=TXT_MUTED)
        self.query_one("#legend", Static).update(leg)

    def _fill(self, flt: str) -> None:
        t = self.query_one("#list", DataTable)
        t.clear()
        self._index = []
        flt = flt.lower()
        for name, desc, cat, hw in self.rows:
            lbl, glyph, color = cat
            if flt and not any(flt in x.lower() for x in (name, desc, lbl, hw)):
                continue
            t.add_row(
                Text(glyph, style=color),
                Text(name, style=f"bold {color}"),
                Text(desc or "—", style=TXT_DIM),
                Text(hw, style=TXT_MUTED),
            )
            self._index.append((name, color))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter":
            self._fill(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "filter":
            self.query_one("#list", DataTable).focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_run()

    def action_focus_filter(self) -> None:
        self.query_one("#filter", Input).focus()

    def action_clear_filter(self) -> None:
        self.query_one("#filter", Input).value = ""
        self.query_one("#list", DataTable).focus()

    def action_refresh(self) -> None:
        self.rows = discover()
        self._banner()
        self._fill(self.query_one("#filter", Input).value)

    def action_run(self) -> None:
        t = self.query_one("#list", DataTable)
        if not self._index or t.cursor_row is None or t.cursor_row >= len(self._index):
            return
        name, color = self._index[t.cursor_row]
        self.push_screen(ArgsScreen(name, color), self._launch)

    def _launch(self, args) -> None:
        if args is None:
            return
        t = self.query_one("#list", DataTable)
        name, _ = self._index[t.cursor_row]
        argv = ["python3", str(HERE / name)] + args.split()
        with self.suspend():
            os.system("clear")
            print(f"$ {' '.join(argv)}\n")
            try:
                subprocess.run(argv, cwd=HERE)
            except KeyboardInterrupt:
                pass
            input("\n[console] скрипт завершён — Enter чтобы вернуться…")


if __name__ == "__main__":
    SDRConsole().run()
