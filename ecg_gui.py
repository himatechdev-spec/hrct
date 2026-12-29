#!/usr/bin/env python3
"""
BLE ECG Monitor — PyQt6 desktop GUI
Three-panel layout: Devices | GATT tree + ECG waveform | Notification log.
All BLE operations run in a background asyncio thread; Qt signals
carry results back to the main thread (zero manual locking needed).
"""

import sys
import asyncio
import threading
import collections
import struct
import argparse
from datetime import datetime
from typing import Optional

# ── dependency gate ───────────────────────────────────────────────────────────
for _mod, _pip in [("PyQt6.QtWidgets", "PyQt6"), ("bleak", "bleak"),
                   ("numpy", "numpy"), ("matplotlib", "matplotlib")]:
    try:
        __import__(_mod)
    except ImportError:
        print(f"Missing: pip install {_pip}")
        sys.exit(1)

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem,
    QTextEdit, QPushButton, QLabel, QToolBar, QDialog, QFormLayout,
    QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QDialogButtonBox,
    QMessageBox, QGroupBox, QSizePolicy, QAbstractItemView, QHeaderView,
    QStatusBar, QButtonGroup,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QSize
from PyQt6.QtGui import QFont, QColor, QAction

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from bleak import BleakScanner, BleakClient
from bleak.backends.characteristic import BleakGATTCharacteristic

# ── GATT UUID name table ──────────────────────────────────────────────────────
_UUID_NAMES = {
    "00001800": "Generic Access",     "00001801": "Generic Attribute",
    "0000180a": "Device Information", "0000180d": "Heart Rate",
    "0000180f": "Battery",            "00001805": "Current Time Svc",
    "00002a00": "Device Name",        "00002a01": "Appearance",
    "00002a19": "Battery Level",      "00002a23": "System ID",
    "00002a24": "Model Number",       "00002a25": "Serial Number",
    "00002a26": "Firmware Rev",       "00002a27": "Hardware Rev",
    "00002a29": "Manufacturer",       "00002a37": "HR Measurement",
    "00002a38": "Body Sensor Loc",    "00002902": "CCCD",
    "00002a2b": "Current Time",       "00002a0f": "Local Time Info",
    # Custom ECG service (base 47EA____-419A-4C2B-9F57-3C6CBF5C7E21)
    "47ea0001": "ECG Service",
    "47ea0002": "ECG Control",
    "47ea0003": "ECG Data",
}

# CTS Current Time characteristic
_CTS_UUID = "00002a2b-0000-1000-8000-00805f9b34fb"

# Custom ECG service UUIDs from ble.c
ECG_SVC_UUID  = "47ea0001-419a-4c2b-9f57-3c6cbf5c7e21"
ECG_CTRL_UUID = "47ea0002-419a-4c2b-9f57-3c6cbf5c7e21"
ECG_DATA_UUID = "47ea0003-419a-4c2b-9f57-3c6cbf5c7e21"

def gatt_name(uuid: str) -> str:
    return _UUID_NAMES.get(uuid.lower().replace("-", "")[:8], uuid[:8] + "…")


# ── ECG decoders ─────────────────────────────────────────────────────────────

class ECGPacketDecoder:
    """Decodes the custom BLE ECG packet from ble.c:
       [seq:u16 LE][ch_mask:u8][n_per_ch:u8][int16 LE samples, interleaved by channel]

    ch_mask bit N = channel N present (ch0 = LSB).
    Interleaving: [t0_ch0][t0_ch1]…[t1_ch0][t1_ch1]…
    """
    HDR = 4  # bytes

    def __init__(self, channel: int = 0):
        self.channel = channel   # which channel to plot (0 = first/only)
        self.n_ch    = 0         # channel count from last packet
        self.drops   = 0         # cumulative lost packets
        self._last_seq: Optional[int] = None

    def reset(self):
        self._last_seq = None
        self.drops = 0
        self.n_ch  = 0

    def _parse_header(self, data: bytearray):
        """Return (channels_list, n_per_ch, payload) or ([], 0, b'') on error."""
        seq      = struct.unpack_from("<H", data, 0)[0]
        ch_mask  = data[2]
        n_per_ch = data[3]
        if self._last_seq is not None:
            self.drops += (seq - self._last_seq - 1) & 0xFFFF
        self._last_seq = seq
        channels = [i for i in range(8) if ch_mask & (1 << i)]
        self.n_ch = len(channels)
        payload = data[self.HDR:]
        if self.n_ch == 0 or n_per_ch == 0:
            return [], 0, payload
        if len(payload) < self.n_ch * n_per_ch * 2:
            return [], 0, payload   # truncated
        return channels, n_per_ch, payload

    def decode(self, data: bytearray) -> list[float]:
        """Decode single channel (self.channel) — kept for backward compat."""
        if len(data) < self.HDR:
            return []
        channels, n_per_ch, payload = self._parse_header(data)
        if not channels:
            return []
        ch_idx = channels.index(self.channel) if self.channel in channels else 0
        return [
            float(struct.unpack_from("<h", payload, (f * self.n_ch + ch_idx) * 2)[0])
            for f in range(n_per_ch)
        ]

    def decode_all(self, data: bytearray) -> list[list[float]]:
        """Decode every channel; returns list[ch_index] of sample lists.
        Index in the returned list matches channel position in ch_mask order."""
        if len(data) < self.HDR:
            return []
        channels, n_per_ch, payload = self._parse_header(data)
        if not channels:
            return []
        return [
            [float(struct.unpack_from("<h", payload,
                                      (f * self.n_ch + ci) * 2)[0])
             for f in range(n_per_ch)]
            for ci in range(self.n_ch)
        ]


class ECGDecoder:
    FORMATS = {
        "int8":    ("b", 1), "uint8":   ("B", 1),
        "int16":   ("h", 2), "uint16":  ("H", 2),
        "int32":   ("i", 4), "uint32":  ("I", 4),
        "float32": ("f", 4),
    }

    def __init__(self, fmt="int16", offset=0, scale=1.0):
        self.fmt, self.offset, self.scale = fmt, offset, scale
        ch, self._sz = self.FORMATS[fmt]
        self._pack = f"<{{n}}{ch}"

    def decode(self, data: bytearray) -> list[float]:
        d = data[self.offset:]
        n = len(d) // self._sz
        return [float(v) * self.scale
                for v in struct.unpack_from(self._pack.format(n=n), d)] if n else []


# ── Qt signals (defined in a QObject so they can cross threads safely) ────────
class BLESignals(QObject):
    scan_done      = pyqtSignal(list)          # list[(BLEDevice, AdvData)]
    connected      = pyqtSignal(str)           # device label
    disconnected   = pyqtSignal()
    services_ready = pyqtSignal(object)        # BleakGATTServiceCollection
    notification   = pyqtSignal(str, str, bytes)  # uuid, readable name, raw bytes
    ecg_samples    = pyqtSignal(list)          # list[float]
    ecg_info       = pyqtSignal(str)          # waveform overlay label
    error          = pyqtSignal(str)
    status_msg     = pyqtSignal(str)


# ── BLE manager ───────────────────────────────────────────────────────────────
class BLEManager:
    """Asyncio loop runs in a daemon thread; all public methods are sync."""

    def __init__(self, sig: BLESignals):
        self._sig = sig
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self.client: Optional[BleakClient] = None
        self._active: set[str] = set()

    def _run(self, coro, timeout=30):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def _thread(self, fn):
        threading.Thread(target=fn, daemon=True).start()

    # ── public API (called from Qt main thread; offloads work to threads) ─────

    def scan(self, duration=5.0):
        def _work():
            try:
                self._sig.status_msg.emit(f"Scanning {duration:.0f} s…")
                raw = self._run(
                    BleakScanner.discover(timeout=duration, return_adv=True),
                    timeout=duration + 5
                )
                pairs = sorted(raw.values(), key=lambda p: p[1].rssi or -120, reverse=True)
                self._sig.scan_done.emit(pairs)
            except Exception as e:
                self._sig.error.emit(f"Scan error: {e}")
            finally:
                self._sig.status_msg.emit("Ready")
        self._thread(_work)

    def connect(self, device):
        def _work():
            try:
                self._sig.status_msg.emit(f"Connecting…")
                c = BleakClient(device, disconnected_callback=self._on_disc)
                self._run(c.connect(), timeout=20)
                self.client = c
                self._sig.connected.emit(device.name or str(device.address))
                self._sig.services_ready.emit(c.services)
            except Exception as e:
                self._sig.error.emit(f"Connect failed: {e}")
                self._sig.status_msg.emit("Ready")
        self._thread(_work)

    def disconnect(self):
        def _work():
            self._active.clear()
            if self.client:
                try:
                    self._run(self.client.disconnect(), timeout=10)
                except Exception:
                    pass
                self.client = None
            self._sig.disconnected.emit()
        self._thread(_work)

    def read(self, uuid: str) -> bytearray:
        return self._run(self.client.read_gatt_char(uuid))

    def write(self, uuid: str, data: bytes, response=True):
        self._run(self.client.write_gatt_char(uuid, data, response=response))

    def subscribe(self, uuid: str, cb):
        self._run(self.client.start_notify(uuid, cb))
        self._active.add(uuid.lower())

    def unsubscribe(self, uuid: str):
        self._run(self.client.stop_notify(uuid))
        self._active.discard(uuid.lower())

    def _on_disc(self, _):
        self._active.clear()
        self.client = None
        self._sig.disconnected.emit()

    def shutdown(self):
        """Synchronously disconnect BLE and stop the event loop.
        Must be called before Python starts finalizing (i.e. from closeEvent).
        Prevents the pthread_exit-on-GCD-thread crash that occurs when
        CoreBluetooth delivers a notification while the interpreter is tearing
        down and take_gil() calls PyThread_exit_thread() on a GCD workqueue
        thread that was not created by pthread_create()."""
        if self.client:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self.client.disconnect(), self._loop)
                future.result(timeout=5)
            except Exception:
                pass
        self.client = None
        self._active.clear()
        # Stop the loop so no further callbacks can reach Python code
        # during interpreter finalization.
        self._loop.call_soon_threadsafe(self._loop.stop)


# ── Embedded ECG waveform (multi-channel, self-adaptive) ─────────────────────
class ECGCanvas(FigureCanvas):
    _BG   = "#0d1117"
    _GRID = "#2d4263"
    _CH_COLORS = ["#30d158", "#0a84ff", "#ff9f0a", "#ff375f", "#bf5af2", "#32ade6"]
    _CH_NAMES  = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
    _GRID_T = 0.200   # vertical grid spacing: 200 ms
    _GRID_Y = 500     # horizontal grid spacing: 500 µV

    def __init__(self, sample_rate=250, window_sec=2, parent=None):
        self._sr      = sample_rate
        self._winsec  = window_sec
        self._win_n   = sample_rate * window_sec
        self._t       = np.linspace(0, window_sec, self._win_n)

        self._n_ch        = 0
        self._axs:   list = []
        self._lines: list = []
        self._bufs:  list = []
        self._pkpk_texts: list = []
        self._total  = 0
        self._pending: collections.deque = collections.deque()

        self._fig = Figure(facecolor=self._BG)
        super().__init__(self._fig)
        self.setParent(parent)

        # Figure-level info text — survives axis rebuilds
        self._info_text = self._fig.text(
            0.01, 0.003, "Waiting for ECG data…",
            color="#8b949e", fontsize=8, va="bottom")

        self._setup_axes(1)   # placeholder single channel

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)   # 25 fps

    # ── Axis management ───────────────────────────────────────────────────────

    def _setup_axes(self, n_ch: int):
        """Rebuild figure subplots for n_ch channels (called on main thread)."""
        # Save info text content before clearing
        saved_label = self._info_text.get_text() if hasattr(self, "_info_text") else ""

        self._fig.clear()

        # Recreate info text after clear()
        self._info_text = self._fig.text(
            0.01, 0.003, saved_label,
            color="#8b949e", fontsize=8, va="bottom")

        self._n_ch        = n_ch
        self._axs         = []
        self._lines       = []
        self._pkpk_texts  = []
        self._bufs        = [np.zeros(self._win_n, dtype=np.float32)
                             for _ in range(n_ch)]

        for i in range(n_ch):
            ax = self._fig.add_subplot(n_ch, 1, i + 1)
            ax.set_facecolor(self._BG)
            for sp in ax.spines.values():
                sp.set_edgecolor(self._GRID)
                sp.set_linewidth(0.8)
            # y-axis: show µV tick labels; x-axis: no numbers, no tick marks
            ax.tick_params(axis="y", colors="#8b949e", labelsize=7)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
            ax.set_xlim(0, self._winsec)
            ax.set_ylim(-1000, 1000)   # sensible default until data arrives
            # Horizontal grid every 500 µV
            ax.yaxis.set_major_locator(MultipleLocator(self._GRID_Y))
            # Vertical grid positions are set dynamically in _tick; start empty
            ax.set_xticks([])
            ax.grid(True, which="major", color=self._GRID, linewidth=0.8, alpha=1.0)

            color = self._CH_COLORS[i % len(self._CH_COLORS)]
            name  = self._CH_NAMES[i] if i < len(self._CH_NAMES) else f"Ch{i}"
            ax.set_ylabel(f"{name}\n(µV)", color=color, fontsize=8,
                          rotation=0, labelpad=28)

            # Pk-pk annotation — top-right corner, updated each tick
            txt = ax.text(0.99, 0.95, "", transform=ax.transAxes,
                          color=color, fontsize=7, ha="right", va="top")
            self._pkpk_texts.append(txt)

            (line,) = ax.plot(self._t, self._bufs[i], color=color, lw=0.8)
            self._axs.append(ax)
            self._lines.append(line)

        self._fig.subplots_adjust(left=0.13, right=0.99,
                                   top=0.99,  bottom=0.04,
                                   hspace=0.10)
        self.draw_idle()

    # ── Public slots ──────────────────────────────────────────────────────────

    def push(self, channel_samples: list):
        """Slot — receives list[list[float]], one inner list per channel."""
        if channel_samples:
            self._pending.append(channel_samples)

    def update_label(self, text: str):
        """Slot — overwrite the figure-level info text."""
        self._info_text.set_text(text)
        self.draw_idle()

    def reset(self, sample_rate: int, window_sec: int = 2):
        self._sr     = sample_rate
        self._winsec = window_sec
        self._win_n  = sample_rate * window_sec
        self._t      = np.linspace(0, window_sec, self._win_n)
        self._total  = 0
        self._bufs   = [np.zeros(self._win_n, dtype=np.float32)
                        for _ in range(self._n_ch)]
        for i, ax in enumerate(self._axs):
            ax.set_xlim(0, window_sec)
            self._lines[i].set_xdata(self._t)
            self._lines[i].set_ydata(self._bufs[i])
            if i < len(self._pkpk_texts):
                self._pkpk_texts[i].set_text("")
        self.draw_idle()

    # ── Animation tick ────────────────────────────────────────────────────────

    def _tick(self):
        try:
            self._do_tick()
        except Exception:
            import traceback
            traceback.print_exc()   # log to terminal; do NOT crash the process

    def _do_tick(self):
        if not self._pending:
            return

        batches = list(self._pending)
        self._pending.clear()

        # Determine channel count from latest batch
        n_ch = max((len(b) for b in batches), default=0)
        if n_ch == 0:
            return
        if n_ch != self._n_ch:
            self._setup_axes(n_ch)

        # Accumulate samples per channel across all queued batches
        per_ch: list[list[float]] = [[] for _ in range(n_ch)]
        for batch in batches:
            for ci in range(min(len(batch), n_ch)):
                per_ch[ci].extend(batch[ci])

        # Pass 1: update buffers and per-channel pk-pk labels
        any_update = False
        for ci in range(n_ch):
            new = per_ch[ci]
            if not new:
                continue
            # Clamp to buffer length — a delayed tick can accumulate more
            # samples than the ring buffer holds, causing a shape mismatch.
            n = min(len(new), self._win_n)
            new = new[-n:]
            self._bufs[ci] = np.roll(self._bufs[ci], -n)
            self._bufs[ci][-n:] = new
            self._lines[ci].set_ydata(self._bufs[ci])
            lo_i = float(self._bufs[ci].min())
            hi_i = float(self._bufs[ci].max())
            if ci < len(self._pkpk_texts):
                self._pkpk_texts[ci].set_text(f"pk-pk  {hi_i - lo_i:.0f} µV")
            any_update = True

        if any_update:
            # Pass 2: shared Y scale — half-span driven by the widest channel.
            # Each channel is centred on its own midpoint so all signals stay
            # visible, but every subplot uses the same µV/division.
            ranges = [(float(b.min()), float(b.max())) for b in self._bufs]
            max_pkpk = max(hi - lo for lo, hi in ranges)
            half_span = max(1.0, max_pkpk * 0.54)   # 0.54 = 0.5 × 1.08 (8% pad)
            for ci, (lo_i, hi_i) in enumerate(ranges):
                mid = (lo_i + hi_i) / 2.0
                self._axs[ci].set_ylim(mid - half_span, mid + half_span)

            self._total += len(per_ch[0])

            # Move vertical grid lines with the waveform.
            # Real-world grid lines sit at multiples of _GRID_T seconds.
            # Position = k * _GRID_T - (t_now - winsec)
            t_now = self._total / self._sr
            k_lo = int(np.ceil((t_now - self._winsec) / self._GRID_T))
            k_hi = int(np.floor(t_now / self._GRID_T))
            xticks = [
                k * self._GRID_T - t_now + self._winsec
                for k in range(k_lo, k_hi + 1)
            ]
            xticks = [x for x in xticks if 0.0 <= x <= self._winsec]
            for ax in self._axs:
                ax.set_xticks(xticks)

            self.draw_idle()


# ── Dialogs ───────────────────────────────────────────────────────────────────
class WriteDialog(QDialog):
    def __init__(self, char_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Write — {char_name}")
        self.setMinimumWidth(380)
        lay = QFormLayout(self)
        self._edit = QLineEdit()
        self._edit.setPlaceholderText("hex bytes, e.g.  01 02 03")
        lay.addRow("Payload (hex):", self._edit)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    def payload(self) -> Optional[bytes]:
        try:
            return bytes.fromhex(self._edit.text().replace(" ", ""))
        except ValueError:
            return None


class ECGSettingsDialog(QDialog):
    def __init__(self, ecg_uuid, decoder: ECGDecoder,
                 pkt_decoder: "ECGPacketDecoder", sample_rate: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ECG Settings")
        self.setMinimumWidth(420)
        lay = QFormLayout(self)

        self._uuid = QLineEdit(ecg_uuid or "")
        self._uuid.setPlaceholderText("xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx")
        lay.addRow("Data characteristic UUID:", self._uuid)

        # ── Custom packet decoder settings (used when UUID = ECG_DATA_UUID) ──
        sep = QLabel("─── Custom packet format (47EA0003) ───")
        sep.setStyleSheet("color: #58a6ff; font-size: 10px;")
        lay.addRow(sep)

        self._channel = QSpinBox()
        self._channel.setRange(0, 7)
        self._channel.setValue(pkt_decoder.channel)
        self._channel.setToolTip("Which ADC channel to display (0 = first / only)")
        lay.addRow("Display channel:", self._channel)

        self._sr = QSpinBox()
        self._sr.setRange(1, 10000)
        self._sr.setValue(sample_rate)
        lay.addRow("Sample rate (Hz):", self._sr)

        # ── Generic decoder settings (used for other UUIDs) ───────────────────
        sep2 = QLabel("─── Generic format (other UUIDs) ───")
        sep2.setStyleSheet("color: #58a6ff; font-size: 10px;")
        lay.addRow(sep2)

        self._fmt = QComboBox()
        for f in ECGDecoder.FORMATS:
            self._fmt.addItem(f)
        self._fmt.setCurrentText(decoder.fmt)
        lay.addRow("Sample word format:", self._fmt)

        self._offset = QSpinBox()
        self._offset.setRange(0, 64)
        self._offset.setValue(decoder.offset)
        lay.addRow("Header offset (bytes):", self._offset)

        self._scale = QDoubleSpinBox()
        self._scale.setDecimals(6)
        self._scale.setRange(1e-9, 1e6)
        self._scale.setValue(decoder.scale)
        lay.addRow("Scale factor:", self._scale)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    @property
    def ecg_uuid(self) -> Optional[str]:
        v = self._uuid.text().strip()
        return v or None

    @property
    def channel(self) -> int:
        return self._channel.value()

    @property
    def decoder(self) -> ECGDecoder:
        return ECGDecoder(self._fmt.currentText(),
                         self._offset.value(), self._scale.value())

    @property
    def sample_rate(self) -> int:
        return self._sr.value()


# ── Dark stylesheet ───────────────────────────────────────────────────────────
_QSS = """
QMainWindow, QWidget, QDialog { background: #0d1117; color: #c9d1d9; }

QGroupBox {
    border: 1px solid #30363d; border-radius: 4px;
    margin-top: 10px; padding-top: 6px;
    font-weight: bold; color: #8b949e; font-size: 11px;
}
QGroupBox::title { subcontrol-origin: margin; left: 8px; top: -1px; }

QListWidget, QTreeWidget, QTextEdit,
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #161b22; color: #c9d1d9;
    border: 1px solid #30363d; border-radius: 3px;
    selection-background-color: #1f6feb;
}
QListWidget::item { padding: 4px 6px; }
QListWidget::item:selected, QTreeWidget::item:selected {
    background: #1f6feb; color: white;
}
QListWidget::item:hover, QTreeWidget::item:hover { background: #21262d; }
QTreeWidget::item { padding: 3px 0; }

QHeaderView::section {
    background: #161b22; color: #8b949e;
    border: none; border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d; padding: 4px 6px;
}

QPushButton {
    background: #21262d; color: #c9d1d9;
    border: 1px solid #30363d; border-radius: 4px;
    padding: 4px 10px; min-width: 28px;
}
QPushButton:hover   { background: #30363d; }
QPushButton:pressed { background: #0d419d; }
QPushButton:checked { background: #1f6feb; color: white; border-color: #388bfd; }
QPushButton:disabled { color: #484f58; border-color: #21262d; }

QPushButton#ecg_btn {
    color: #3fb950; border-color: #238636;
}
QPushButton#ecg_btn:checked {
    background: #1a3a1a; color: #3fb950; border-color: #3fb950;
}

QToolBar {
    background: #161b22; border-bottom: 1px solid #30363d;
    spacing: 4px; padding: 4px 8px;
}
QSplitter::handle { background: #30363d; width: 1px; height: 1px; }
QScrollBar:vertical, QScrollBar:horizontal { background: #0d1117; width: 8px; height: 8px; }
QScrollBar::handle { background: #30363d; border-radius: 3px; min-height: 20px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QStatusBar { background: #161b22; color: #8b949e; border-top: 1px solid #30363d; }
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView { background: #161b22; color: #c9d1d9; border: 1px solid #30363d; }
QDialogButtonBox QPushButton { min-width: 70px; }
"""


# ── Main window ───────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):

    def __init__(self, args):
        super().__init__()
        self.setWindowTitle("BLE ECG Monitor")
        self.resize(1280, 780)

        # State
        self._devices: list            = []
        self._selected_dev             = None
        # Default to the known custom ECG data UUID; user can override via args or Settings
        self._ecg_uuid: Optional[str]  = getattr(args, "ecg_uuid", None) or ECG_DATA_UUID
        self._decoder   = ECGDecoder(
            fmt    = getattr(args, "ecg_format", "int16"),
            offset = getattr(args, "ecg_offset", 0),
            scale  = getattr(args, "ecg_scale",  1.0),
        )
        self._pkt_decoder = ECGPacketDecoder(channel=0)   # for the custom packet format
        self._sample_rate: int         = getattr(args, "sample_rate", 250)
        self._char_items:  dict[str, QTreeWidgetItem] = {}   # uuid.lower() → item
        self._notify_btns: dict[str, QPushButton]     = {}   # uuid.lower() → btn

        # BLE
        self._sig = BLESignals()
        self._ble = BLEManager(self._sig)

        self._build_ui()
        self._wire_signals()
        self._set_connected(False)

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        # Disconnect BLE and stop the asyncio loop *before* Qt destroys the
        # window and before Python's interpreter finalizer runs.  Without this,
        # CoreBluetooth can deliver a notification on a GCD workqueue thread
        # after _Py_Finalize has started; take_gil() then calls
        # PyThread_exit_thread() → pthread_exit() on a non-pthread thread,
        # which is illegal and causes EXC_BAD_INSTRUCTION / SIGILL.
        self._ble.shutdown()
        super().closeEvent(event)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Toolbar ──────────────────────────────────────────────────────────
        tb = QToolBar(self)
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(tb)

        self._btn_scan  = QPushButton("▶  Scan")
        self._btn_scan.setToolTip("Scan for BLE devices (5 s)")
        self._btn_conn  = QPushButton("⚡  Connect")
        self._btn_conn.setEnabled(False)
        self._btn_disc  = QPushButton("✕  Disconnect")
        self._btn_disc.setEnabled(False)
        self._btn_ecg   = QPushButton("⚙  ECG Settings")

        self._lbl_status = QLabel("●  Idle")
        self._lbl_status.setStyleSheet("color: #8b949e; padding: 0 14px;")

        for w in (self._btn_scan, self._btn_conn, self._btn_disc, self._btn_ecg):
            tb.addWidget(w)
        _spacer = QWidget()
        _spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(_spacer)
        tb.addWidget(self._lbl_status)

        # ── Central area ─────────────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(0)

        # Outer horizontal split: [devices]  |  [gatt + ecg / log]
        outer = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(outer)

        # ── Device list ───────────────────────────────────────────────────────
        dev_box = QGroupBox("Devices")
        dev_lay = QVBoxLayout(dev_box)
        dev_lay.setContentsMargins(4, 14, 4, 4)
        self._dev_list = QListWidget()
        self._dev_list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self._dev_list.setMinimumWidth(190)
        self._dev_list.setMaximumWidth(250)
        dev_lay.addWidget(self._dev_list)
        outer.addWidget(dev_box)

        # ── ECG waveform — centre panel, full height ──────────────────────────
        ecg_box = QGroupBox("ECG Waveform")
        ecg_lay = QVBoxLayout(ecg_box)
        ecg_lay.setContentsMargins(4, 6, 4, 2)
        ecg_lay.setSpacing(2)

        # Time-span selector row
        span_row = QHBoxLayout()
        span_row.setContentsMargins(0, 0, 0, 0)
        span_row.setSpacing(4)
        span_row.addStretch()
        span_lbl = QLabel("Span:")
        span_lbl.setStyleSheet("color: #8b949e; font-size: 10px;")
        span_row.addWidget(span_lbl)
        self._span_grp = QButtonGroup(self)
        self._span_grp.setExclusive(True)
        for sec in (2, 4, 8):
            btn = QPushButton(f"{sec} s")
            btn.setCheckable(True)
            btn.setFixedWidth(40)
            btn.setFixedHeight(20)
            btn.setChecked(sec == 2)
            self._span_grp.addButton(btn, sec)
            span_row.addWidget(btn)
        _div_ms = int(ECGCanvas._GRID_T * 1000)
        div_lbl = QLabel(f"div: {_div_ms} ms")
        div_lbl.setStyleSheet(
            "color: #8b949e; font-size: 10px; padding-left: 10px;")
        span_row.addWidget(div_lbl)
        ecg_lay.addLayout(span_row)

        self._ecg = ECGCanvas(self._sample_rate, parent=ecg_box)
        ecg_lay.addWidget(self._ecg, 1)   # stretch=1: canvas takes all remaining height
        ecg_box.setMinimumWidth(320)
        outer.addWidget(ecg_box)

        # ── Right: vertical split  [GATT tree] / [notification log] ──────────
        right_v = QSplitter(Qt.Orientation.Vertical)

        # GATT tree (top)
        gatt_box = QGroupBox("GATT Services")
        gatt_lay = QVBoxLayout(gatt_box)
        gatt_lay.setContentsMargins(4, 14, 4, 4)
        self._tree = QTreeWidget()
        self._tree.setColumnCount(4)
        self._tree.setHeaderLabels(["Name", "UUID", "Properties", "Actions"])
        hdr = self._tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(3, 140)
        self._tree.setAlternatingRowColors(False)
        self._tree.setUniformRowHeights(False)
        gatt_lay.addWidget(self._tree)
        right_v.addWidget(gatt_box)

        # Notification log (bottom)
        log_box = QGroupBox("Notification Log")
        log_lay = QVBoxLayout(log_box)
        log_lay.setContentsMargins(4, 14, 4, 4)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(QFont("Menlo,Monaco,Courier New", 10))
        log_lay.addWidget(self._log)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 2, 0, 0)
        self._btn_mute  = QPushButton("Mute")
        self._btn_mute.setCheckable(True)
        self._btn_mute.setFixedWidth(60)
        self._btn_clear = QPushButton("Clear")
        self._btn_clear.setFixedWidth(56)
        ctrl_row.addStretch()
        ctrl_row.addWidget(self._btn_mute)
        ctrl_row.addWidget(self._btn_clear)
        log_lay.addLayout(ctrl_row)

        right_v.addWidget(log_box)
        right_v.setStretchFactor(0, 1)   # GATT tree grows
        right_v.setStretchFactor(1, 0)   # log stays compact

        outer.addWidget(right_v)

        # Outer stretch: devices fixed, ECG large, GATT+log medium
        outer.setStretchFactor(0, 0)
        outer.setStretchFactor(1, 2)
        outer.setStretchFactor(2, 1)

        # Status bar
        self._sb = QStatusBar()
        self.setStatusBar(self._sb)
        self._sb.showMessage("Ready — click Scan to discover devices")

    # ── Signal wiring ─────────────────────────────────────────────────────────

    def _wire_signals(self):
        self._btn_scan.clicked.connect(self._on_scan)
        self._btn_conn.clicked.connect(self._on_connect)
        self._btn_disc.clicked.connect(self._on_disconnect)
        self._btn_ecg.clicked.connect(self._on_ecg_settings)
        self._btn_clear.clicked.connect(self._log.clear)
        self._span_grp.idClicked.connect(self._on_span_changed)
        self._dev_list.itemSelectionChanged.connect(self._on_dev_selected)

        self._sig.scan_done.connect(self._on_scan_done)
        self._sig.connected.connect(self._on_connected)
        self._sig.disconnected.connect(self._on_disconnected)
        self._sig.services_ready.connect(self._populate_tree)
        self._sig.notification.connect(self._on_notification)
        self._sig.ecg_samples.connect(self._ecg.push)
        self._sig.ecg_info.connect(self._ecg.update_label)
        self._sig.error.connect(
            lambda msg: QMessageBox.critical(self, "Error", msg))
        self._sig.status_msg.connect(self._sb.showMessage)

    # ── ECG span toggle ───────────────────────────────────────────────────────

    def _on_span_changed(self, sec: int):
        self._ecg.reset(self._sample_rate, sec)

    # ── Scan ──────────────────────────────────────────────────────────────────

    def _on_scan(self):
        self._btn_scan.setEnabled(False)
        self._dev_list.clear()
        self._devices.clear()
        self._ble.scan(duration=5.0)
        QTimer.singleShot(7000, lambda: self._btn_scan.setEnabled(True))

    def _on_scan_done(self, pairs: list):
        self._devices = pairs
        self._dev_list.clear()
        self._btn_scan.setEnabled(True)
        for dev, adv in pairs:
            rssi = adv.rssi or -120
            name = dev.name or "Unknown"
            rssi_color = ("#3fb950" if rssi > -65 else
                          "#d29922" if rssi > -80 else "#f85149")

            # Two-line widget: bold name on top, muted address+RSSI below
            w = QWidget()
            w.setStyleSheet("background: transparent;")
            wlay = QVBoxLayout(w)
            wlay.setContentsMargins(6, 4, 6, 4)
            wlay.setSpacing(1)

            lbl_name = QLabel(name)
            lbl_name.setStyleSheet(
                "color: #e6edf3; font-size: 13px; font-weight: bold;")

            lbl_detail = QLabel(f"{str(dev.address)[:22]}   {rssi} dBm")
            lbl_detail.setStyleSheet(
                f"color: {rssi_color}; font-size: 10px;"
                f"font-family: 'Menlo','Monaco','Courier New';")

            wlay.addWidget(lbl_name)
            wlay.addWidget(lbl_detail)

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, dev)
            item.setSizeHint(w.sizeHint())
            self._dev_list.addItem(item)
            self._dev_list.setItemWidget(item, w)

        self._sb.showMessage(f"Found {len(pairs)} device(s)")

    def _on_dev_selected(self):
        sel = self._dev_list.selectedItems()
        self._selected_dev = sel[0].data(Qt.ItemDataRole.UserRole) if sel else None
        self._btn_conn.setEnabled(bool(sel) and not self._ble.client)

    # ── Connect / disconnect ──────────────────────────────────────────────────

    def _on_connect(self):
        if self._selected_dev:
            self._btn_conn.setEnabled(False)
            self._ble.connect(self._selected_dev)

    def _on_connected(self, label: str):
        self._set_connected(True)
        self._lbl_status.setText(f"●  {label}")
        self._lbl_status.setStyleSheet(
            "color: #3fb950; padding: 0 14px; font-weight: bold;")
        self._sb.showMessage(f"Connected to {label}")

    def _on_disconnect(self):
        self._btn_disc.setEnabled(False)
        self._ble.disconnect()

    def _on_disconnected(self):
        self._set_connected(False)
        self._tree.clear()
        self._char_items.clear()
        self._notify_btns.clear()
        self._lbl_status.setText("●  Idle")
        self._lbl_status.setStyleSheet("color: #8b949e; padding: 0 14px;")
        self._sb.showMessage("Disconnected")

    def _set_connected(self, yes: bool):
        self._btn_scan.setEnabled(not yes)
        self._btn_conn.setEnabled(False)
        self._btn_disc.setEnabled(yes)

    # ── GATT tree ─────────────────────────────────────────────────────────────

    def _populate_tree(self, services):
        self._tree.clear()
        self._char_items.clear()
        self._notify_btns.clear()

        for svc in services:
            svc_item = QTreeWidgetItem(self._tree)
            svc_item.setFirstColumnSpanned(True)
            svc_label = f"  {gatt_name(svc.uuid)}  —  {svc.uuid}"
            svc_item.setText(0, svc_label)
            font = QFont()
            font.setBold(True)
            svc_item.setFont(0, font)
            svc_item.setForeground(0, QColor("#58a6ff"))
            svc_item.setBackground(0, QColor("#161b22"))

            for char in svc.characteristics:
                ch = QTreeWidgetItem(svc_item)
                is_ecg = (self._ecg_uuid and
                          char.uuid.lower() == self._ecg_uuid.lower())
                name = ("★ " if is_ecg else "") + gatt_name(char.uuid)
                ch.setText(0, name)
                ch.setText(1, char.uuid[:8] + "…")
                ch.setText(2, "  ".join(char.properties))
                ch.setData(0, Qt.ItemDataRole.UserRole, char.uuid)
                if is_ecg:
                    ch.setForeground(0, QColor("#3fb950"))

                self._char_items[char.uuid.lower()] = ch
                self._tree.setItemWidget(ch, 3, self._action_widget(char))

            svc_item.setExpanded(True)

        # After tree is rendered, auto-subscribe and sync time
        QTimer.singleShot(200, self._auto_subscribe_all)
        QTimer.singleShot(400, self._sync_cts_time)

    def _action_widget(self, char) -> QWidget:
        """Inline Read / Write / Notify buttons for one characteristic."""
        w = QWidget()
        w.setStyleSheet("background: transparent;")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(3, 1, 3, 1)
        lay.setSpacing(4)
        uuid = char.uuid
        props = char.properties
        is_ecg = (self._ecg_uuid and uuid.lower() == self._ecg_uuid.lower())

        if "read" in props:
            b = QPushButton("R")
            b.setToolTip("Read value")
            b.setFixedWidth(28)
            b.clicked.connect(lambda _, u=uuid: self._do_read(u))
            lay.addWidget(b)

        if any(p in props for p in ("write", "write-without-response")):
            b = QPushButton("W")
            b.setToolTip("Write value")
            b.setFixedWidth(28)
            b.clicked.connect(lambda _, u=uuid, c=char: self._do_write(u, c))
            lay.addWidget(b)

        if any(p in props for p in ("notify", "indicate")):
            if is_ecg:
                b = QPushButton("ECG ▶")
                b.setObjectName("ecg_btn")
                b.setToolTip("Toggle ECG stream → waveform")
            else:
                b = QPushButton("N")
                b.setFixedWidth(28)
                b.setToolTip("Toggle notifications")
            b.setCheckable(True)
            b.clicked.connect(
                lambda checked, u=uuid, btn=b, ecg=is_ecg:
                    self._do_toggle_notify(u, btn, checked, ecg)
            )
            self._notify_btns[uuid.lower()] = b
            lay.addWidget(b)

        lay.addStretch()
        return w

    # ── Characteristic actions ────────────────────────────────────────────────

    def _do_read(self, uuid: str):
        def _work():
            try:
                data = self._ble.read(uuid)
                self._sig.notification.emit(uuid, gatt_name(uuid), bytes(data))
                item = self._char_items.get(uuid.lower())
                if item:
                    item.setText(2, data.hex(" "))
            except Exception as e:
                self._sig.error.emit(f"Read error: {e}")
        threading.Thread(target=_work, daemon=True).start()

    def _do_write(self, uuid: str, char):
        dlg = WriteDialog(gatt_name(uuid), self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        payload = dlg.payload()
        if payload is None:
            QMessageBox.warning(self, "Bad input", "Could not parse hex bytes.")
            return
        no_rsp = ("write-without-response" in char.properties
                  and "write" not in char.properties)
        def _work():
            try:
                self._ble.write(uuid, payload, response=not no_rsp)
                self._sig.status_msg.emit(
                    f"Written {payload.hex(' ')} → {gatt_name(uuid)}")
            except Exception as e:
                self._sig.error.emit(f"Write error: {e}")
        threading.Thread(target=_work, daemon=True).start()

    def _do_toggle_notify(self, uuid: str, btn: QPushButton,
                          checked: bool, is_ecg: bool):
        if checked:
            if is_ecg:
                self._pkt_decoder.reset()   # fresh sequence / drop counters
            cb = self._make_ecg_cb() if is_ecg else self._make_notify_cb(uuid)
            def _sub():
                try:
                    self._ble.subscribe(uuid, cb)
                    if is_ecg:
                        # Write 0x01 to ECG Control to start the sample stream.
                        # Resolve response mode from the characteristic's actual
                        # properties — using response=False on a write-only char
                        # silently fails in bleak 3.x and leaves firmware in an
                        # undefined state.
                        ctrl = (self._ble.client.services
                                .get_characteristic(ECG_CTRL_UUID)
                                if self._ble.client else None)
                        if ctrl is not None:
                            needs_rsp = "write" in ctrl.properties
                            try:
                                self._ble.write(ECG_CTRL_UUID, b'\x01',
                                                response=needs_rsp)
                            except Exception as e:
                                self._sig.error.emit(
                                    f"ECG start command failed: {e}")
                    QTimer.singleShot(0, lambda: btn.setText(
                        "ECG ■" if is_ecg else "N ●"))
                except Exception as e:
                    self._sig.error.emit(f"Subscribe error: {e}")
                    QTimer.singleShot(0, lambda: btn.setChecked(False))
            threading.Thread(target=_sub, daemon=True).start()
        else:
            def _unsub():
                try:
                    if is_ecg:
                        # Write 0x00 to ECG Control to stop the sample stream.
                        ctrl = (self._ble.client.services
                                .get_characteristic(ECG_CTRL_UUID)
                                if self._ble.client else None)
                        if ctrl is not None:
                            needs_rsp = "write" in ctrl.properties
                            try:
                                self._ble.write(ECG_CTRL_UUID, b'\x00',
                                                response=needs_rsp)
                            except Exception as e:
                                self._sig.error.emit(
                                    f"ECG stop command failed: {e}")
                    self._ble.unsubscribe(uuid)
                    QTimer.singleShot(0, lambda: btn.setText(
                        "ECG ▶" if is_ecg else "N"))
                except Exception as e:
                    self._sig.error.emit(f"Unsubscribe error: {e}")
            threading.Thread(target=_unsub, daemon=True).start()

    def _make_notify_cb(self, uuid: str):
        def cb(char: BleakGATTCharacteristic, data: bytearray):
            self._sig.notification.emit(
                str(char.uuid), gatt_name(str(char.uuid)), bytes(data))
        return cb

    def _make_ecg_cb(self):
        """Return a BLE notify callback that decodes the custom ECG packet."""
        is_custom = (self._ecg_uuid and
                     self._ecg_uuid.lower() == ECG_DATA_UUID)
        if is_custom:
            dec = self._pkt_decoder
            sr  = self._sample_rate
            sig = self._sig
            _pkt_n = [0]
            def cb(char: BleakGATTCharacteristic, data: bytearray):
                ch_data = dec.decode_all(data)          # list[list[float]]
                if ch_data:
                    sig.ecg_samples.emit(ch_data)
                _pkt_n[0] += 1
                if _pkt_n[0] % 8 == 0:   # refresh label ~8 packets
                    n_ch = dec.n_ch or len(ch_data) or "?"
                    sig.ecg_info.emit(
                        f"{n_ch} ch   drops: {dec.drops}   {sr} Hz"
                    )
        else:
            # Generic decoder path (user-specified UUID with known format)
            dec = self._decoder
            sig = self._sig
            def cb(char: BleakGATTCharacteristic, data: bytearray):
                samples = dec.decode(data)
                if samples:
                    sig.ecg_samples.emit([samples])     # wrap → list[list[float]]
        return cb

    # ── Auto-subscribe on connect ─────────────────────────────────────────────

    def _auto_subscribe_all(self):
        """Subscribe to every notifiable characteristic immediately after connect."""
        if not self._ble.client:
            return
        services = self._ble.client.services

        def _work():
            count = 0
            for svc in services:
                for char in svc.characteristics:
                    if not any(p in char.properties for p in ("notify", "indicate")):
                        continue
                    uuid = char.uuid
                    # ECG data stream requires an explicit control write — skip here
                    if uuid.lower() == ECG_DATA_UUID:
                        continue
                    is_ecg = (self._ecg_uuid and
                              uuid.lower() == self._ecg_uuid.lower())
                    cb = (self._make_ecg_cb() if is_ecg
                          else self._make_notify_cb(uuid))
                    try:
                        self._ble.subscribe(uuid, cb)
                        count += 1
                        btn = self._notify_btns.get(uuid.lower())
                        if btn:
                            lbl = "ECG ■" if is_ecg else "N ●"
                            QTimer.singleShot(
                                0, lambda b=btn, l=lbl:
                                (b.setChecked(True), b.setText(l)))
                    except Exception:
                        pass  # characteristic declined subscription
            self._sig.status_msg.emit(
                f"Auto-subscribed to {count} characteristic(s)")

        threading.Thread(target=_work, daemon=True).start()

    # ── CTS time sync ─────────────────────────────────────────────────────────

    def _sync_cts_time(self):
        """Write current system time to the BLE Current Time characteristic (0x2A2B)."""
        if not self._ble.client:
            return

        def _work():
            try:
                services = self._ble.client.services
                cts = services.get_characteristic(_CTS_UUID)
                if cts is None:
                    return  # Device has no CTS — silently skip
                if not any(p in cts.properties
                           for p in ("write", "write-without-response")):
                    return
                now = datetime.now()
                # CTS Current Time format: year(u16) month day hour min sec
                #                          day_of_week fractions256 adjust_reason
                payload = struct.pack(
                    "<HBBBBBBBB",
                    now.year, now.month, now.day,
                    now.hour, now.minute, now.second,
                    now.isoweekday(),  # 1=Monday … 7=Sunday
                    0,                 # fractions256
                    0,                 # adjust reason (manual)
                )
                self._ble.write(_CTS_UUID, payload,
                                response="write" in cts.properties)
                ts_str = now.strftime("%Y-%m-%d %H:%M:%S")
                self._sig.status_msg.emit(f"CTS synced → {ts_str}")
                self._sig.notification.emit(
                    _CTS_UUID, "Current Time (synced)", payload)
            except Exception as e:
                self._sig.status_msg.emit(f"CTS sync failed: {e}")

        threading.Thread(target=_work, daemon=True).start()

    # ── Notification log ──────────────────────────────────────────────────────

    def _on_notification(self, uuid: str, name: str, data: bytes):
        if self._btn_mute.isChecked():
            return
        ts  = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        hex_str = data.hex(" ")
        hint = self._decode_hint(uuid, data)
        html = (
            f'<span style="color:#8b949e">{ts}</span>&nbsp;'
            f'<span style="color:#f0883e;font-weight:bold">{name}</span>&nbsp;'
            f'<span style="color:#3fb950">{hex_str}</span>'
            + (f'&nbsp;<span style="color:#79c0ff">{hint}</span>' if hint else "")
        )
        self._log.append(html)
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())

        # Update tree value preview in column 2
        item = self._char_items.get(uuid.lower())
        if item:
            item.setText(2, hint or hex_str[:24])

    @staticmethod
    def _decode_hint(uuid: str, data: bytes) -> str:
        key = uuid.lower().replace("-", "")[:8]
        if key == "00002a37" and len(data) >= 2:    # Heart Rate Measurement
            hr = struct.unpack_from("<H" if data[0] & 1 else "B", data, 1)[0]
            return f"&#9829; {hr} BPM"
        if key == "00002a19" and len(data) >= 1:    # Battery Level
            return f"BAT {data[0]} %"
        if key == "00002a2b" and len(data) >= 7:    # Current Time
            yr, mo, dy, hh, mm, ss = struct.unpack_from("<HBBBBB", data)
            return f"{yr}-{mo:02d}-{dy:02d} {hh:02d}:{mm:02d}:{ss:02d}"
        if len(data) == 1:
            return f"= {data[0]}"
        if len(data) == 2:
            return f"= {struct.unpack_from('<H', data)[0]}"
        return ""

    # ── ECG settings ──────────────────────────────────────────────────────────

    def _on_ecg_settings(self):
        dlg = ECGSettingsDialog(
            self._ecg_uuid, self._decoder, self._pkt_decoder,
            self._sample_rate, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._ecg_uuid              = dlg.ecg_uuid
        self._decoder               = dlg.decoder
        self._pkt_decoder.channel   = dlg.channel
        self._sample_rate           = dlg.sample_rate
        self._ecg.reset(self._sample_rate)
        # Refresh tree to re-star the new ECG characteristic
        if self._ble.client:
            self._populate_tree(self._ble.client.services)
        self._sb.showMessage(
            f"ECG: {self._ecg_uuid or '—'}  "
            f"ch={self._pkt_decoder.channel}  {self._sample_rate} Hz")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="BLE ECG Monitor — GUI")
    p.add_argument("--ecg-uuid",    metavar="UUID", default=None)
    p.add_argument("--ecg-format",  default="int16", choices=list(ECGDecoder.FORMATS))
    p.add_argument("--ecg-offset",  type=int,   default=0)
    p.add_argument("--ecg-scale",   type=float, default=1.0)
    p.add_argument("--sample-rate", type=int,   default=250)
    args = p.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(_QSS)
    win = MainWindow(args)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
