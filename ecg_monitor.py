#!/usr/bin/env python3
"""
BLE ECG Monitor — nRF Connect-style test tool
Scans, connects, browses GATT services, and streams ECG waveform in real-time.

Usage:
  python3 ecg_monitor.py [--ecg-uuid <UUID>] [--ecg-format int16] [--sample-rate 250]

ECG notification data is decoded with configurable format (int8/int16/int32/float32)
and optionally skips a header prefix (--ecg-offset N bytes).
"""

import asyncio
import collections
import threading
import queue
import sys
import struct
import argparse
from datetime import datetime
from typing import Optional

try:
    from bleak import BleakScanner, BleakClient
    from bleak.backends.characteristic import BleakGATTCharacteristic
except ImportError:
    print("bleak not found — run: pip install bleak")
    sys.exit(1)

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.prompt import Prompt
    from rich.text import Text
except ImportError:
    print("rich not found — run: pip install rich")
    sys.exit(1)

try:
    import numpy as np
    import matplotlib
    matplotlib.use("macosx")  # native Cocoa backend, must be main thread
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

console = Console()

# ── Standard GATT UUID names ──────────────────────────────────────────────────

_GATT_NAMES: dict[str, str] = {
    "00001800": "Generic Access",
    "00001801": "Generic Attribute",
    "0000180a": "Device Information",
    "0000180d": "Heart Rate",
    "0000180f": "Battery",
    "00002a00": "Device Name",
    "00002a01": "Appearance",
    "00002a19": "Battery Level",
    "00002a23": "System ID",
    "00002a24": "Model Number",
    "00002a25": "Serial Number",
    "00002a26": "Firmware Revision",
    "00002a27": "Hardware Revision",
    "00002a29": "Manufacturer Name",
    "00002a37": "Heart Rate Measurement",
    "00002a38": "Body Sensor Location",
    "00002902": "CCCD",
}


def gatt_name(uuid: str) -> str:
    key = uuid.lower().replace("-", "")[:8]
    return _GATT_NAMES.get(key, uuid)


# ── ECG Decoder ───────────────────────────────────────────────────────────────

class ECGDecoder:
    """Decodes raw bytes from a BLE notification into float samples."""

    _FORMATS: dict[str, tuple[str, int]] = {
        "int8":    ("b", 1),
        "uint8":   ("B", 1),
        "int16":   ("h", 2),
        "uint16":  ("H", 2),
        "int32":   ("i", 4),
        "uint32":  ("I", 4),
        "float32": ("f", 4),
    }

    def __init__(self, fmt: str = "int16", offset: int = 0, scale: float = 1.0):
        self.fmt = fmt
        self.offset = offset
        self.scale = scale
        char, self._size = self._FORMATS[fmt]
        self._pack = f"<{{n}}{char}"

    def decode(self, data: bytearray) -> list[float]:
        payload = data[self.offset:]
        n = len(payload) // self._size
        if n == 0:
            return []
        samples = struct.unpack_from(self._pack.format(n=n), payload, 0)
        return [float(s) * self.scale for s in samples]

    @staticmethod
    def decode_heart_rate(data: bytearray) -> Optional[int]:
        """Standard Heart Rate Measurement (0x2A37) decoder."""
        if len(data) < 2:
            return None
        hr16 = data[0] & 0x01
        return struct.unpack_from("<H" if hr16 else "B", data, 1)[0]


# ── BLE Manager ───────────────────────────────────────────────────────────────

class BLEManager:
    """
    Runs an asyncio event loop in a daemon thread.
    All BLE operations are submitted to it from the main thread via run().
    """

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self.client: Optional[BleakClient] = None
        self._active_notifies: set[str] = set()
        self.on_disconnect: Optional[callable] = None

    def run(self, coro, timeout: float = 30.0):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    # ── Scanning ─────────────────────────────────────────────────────────────

    def scan(self, duration: float = 5.0) -> list[tuple]:
        """Returns list of (BLEDevice, AdvertisementData) sorted by RSSI."""
        return self.run(self._scan(duration), timeout=duration + 5)

    async def _scan(self, duration: float):
        raw = await BleakScanner.discover(timeout=duration, return_adv=True)
        pairs = list(raw.values())  # list of (BLEDevice, AdvertisementData)
        return sorted(pairs, key=lambda p: (p[1].rssi or -120), reverse=True)

    # ── Connection ────────────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self.client is not None and self.client.is_connected

    def connect(self, device) -> bool:
        return self.run(self._connect(device), timeout=20)

    async def _connect(self, device):
        self.client = BleakClient(device, disconnected_callback=self._on_disc)
        await self.client.connect()
        return True

    def disconnect(self):
        if self.client:
            try:
                self.run(self.client.disconnect(), timeout=10)
            except Exception:
                pass
        self.client = None
        self._active_notifies.clear()

    def _on_disc(self, _client):
        self._active_notifies.clear()
        console.print("\n[bold red]⚡ Device disconnected[/bold red]")
        if self.on_disconnect:
            self.on_disconnect()

    # ── GATT operations ───────────────────────────────────────────────────────

    @property
    def services(self):
        return self.client.services if self.client else None

    def read(self, uuid: str) -> bytearray:
        return self.run(self.client.read_gatt_char(uuid))

    def write(self, uuid: str, data: bytes, response: bool = True):
        self.run(self.client.write_gatt_char(uuid, data, response=response))

    def subscribe(self, uuid: str, callback):
        self.run(self.client.start_notify(uuid, callback))
        self._active_notifies.add(uuid.lower())

    def unsubscribe(self, uuid: str):
        self.run(self.client.stop_notify(uuid))
        self._active_notifies.discard(uuid.lower())

    def unsubscribe_all(self):
        for uuid in list(self._active_notifies):
            try:
                self.run(self.client.stop_notify(uuid))
            except Exception:
                pass
        self._active_notifies.clear()


# ── ECG Plotter ───────────────────────────────────────────────────────────────

class ECGPlotter:
    """Real-time scrolling ECG waveform using matplotlib FuncAnimation (main thread)."""

    BG = "#0d1117"
    FG = "#30d158"
    GRID = "#1c2333"

    def __init__(self, q: queue.Queue, sample_rate: int, window_sec: int, title: str):
        self._q = q
        self._sr = sample_rate
        self._buf = np.zeros(sample_rate * window_sec, dtype=np.float32)
        self._t = np.linspace(0, window_sec, len(self._buf))
        self._total = 0
        self._title = title

    def _build_fig(self):
        fig, ax = plt.subplots(figsize=(13, 3.5))
        fig.patch.set_facecolor(self.BG)
        ax.set_facecolor(self.BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(self.GRID)
        ax.tick_params(colors="#8b949e")
        ax.set_xlabel("Time (s)", color="#8b949e", fontsize=9)
        ax.set_ylabel("ADC", color="#8b949e", fontsize=9)
        ax.set_title(self._title, color="#c9d1d9", fontsize=10, pad=8)
        ax.set_xlim(0, self._t[-1])
        ax.grid(True, color=self.GRID, linewidth=0.6)
        (line,) = ax.plot(self._t, self._buf, color=self.FG, linewidth=0.9, antialiased=True)
        info = ax.text(0.01, 0.93, "", transform=ax.transAxes,
                       color="#8b949e", fontsize=8, va="top")
        fig.tight_layout(pad=1.2)
        return fig, ax, line, info

    def _update(self, _frame):
        new: list[float] = []
        try:
            while True:
                new.extend(self._q.get_nowait())
        except queue.Empty:
            pass

        if new:
            n = len(new)
            self._buf = np.roll(self._buf, -n)
            self._buf[-n:] = new
            self._total += n
            self._line.set_ydata(self._buf)
            lo, hi = self._buf.min(), self._buf.max()
            pad = max(1.0, (hi - lo) * 0.08)
            self._ax.set_ylim(lo - pad, hi + pad)
            self._info.set_text(
                f"samples: {self._total}   rate: {self._sr} Hz   "
                f"format: {self._title.split('fmt:')[-1].strip() if 'fmt:' in self._title else '—'}"
            )
        return self._line, self._info

    def start(self):
        """Block main thread, animating until the user closes the window."""
        fig, self._ax, self._line, self._info = self._build_fig()
        ani = animation.FuncAnimation(
            fig, self._update, interval=40, blit=True, cache_frame_data=False
        )
        plt.show()
        _ = ani  # keep reference alive


# ── Rich UI helpers ───────────────────────────────────────────────────────────

def _rssi_color(rssi: Optional[int]) -> str:
    if rssi is None:
        return "dim"
    if rssi > -65:
        return "green"
    if rssi > -80:
        return "yellow"
    return "red"


def show_devices(devices: list[tuple]):
    t = Table(title="BLE Devices", header_style="bold cyan", show_lines=False)
    t.add_column("#", width=3, justify="right", style="dim")
    t.add_column("Name", style="bold white")
    t.add_column("Address")
    t.add_column("RSSI", justify="right", width=9)
    t.add_column("Adv Services / Mfr")

    for i, (dev, adv) in enumerate(devices, 1):
        name = dev.name or "[dim]—[/dim]"
        rssi = adv.rssi
        rssi_str = f"[{_rssi_color(rssi)}]{rssi} dBm[/{_rssi_color(rssi)}]"
        extra_parts = []
        if adv.manufacturer_data:
            cids = list(adv.manufacturer_data)
            extra_parts.append("MFR:" + ",".join(f"0x{c:04X}" for c in cids[:2]))
        if adv.service_uuids:
            extra_parts.append(" ".join(u[:8] + "…" for u in list(adv.service_uuids)[:2]))
        t.add_row(str(i), name, str(dev.address), rssi_str, "  ".join(extra_parts) or "—")

    console.print(t)


def show_services(services, ecg_uuid: Optional[str] = None):
    console.print()
    for svc in services:
        sname = gatt_name(svc.uuid)
        console.print(f"[bold cyan]▸ Service[/bold cyan]  {sname}  [dim]{svc.uuid}[/dim]")

        t = Table(box=None, padding=(0, 3), show_header=True, header_style="dim")
        t.add_column("Characteristic")
        t.add_column("UUID", style="dim")
        t.add_column("Properties")
        t.add_column("Handle", justify="right", style="dim", width=7)

        for ch in svc.characteristics:
            cname = gatt_name(ch.uuid)
            props = " | ".join(ch.properties)
            is_ecg = ecg_uuid and ch.uuid.lower() == ecg_uuid.lower()
            if is_ecg:
                cname = f"[bold green]{cname} ★ECG★[/bold green]"
                props = f"[green]{props}[/green]"
            t.add_row(cname, ch.uuid, props, str(ch.handle))

        console.print(t)


def show_value(label: str, data: bytearray):
    hex_str = data.hex(" ")
    lines = [f"  hex   : [green]{hex_str}[/green]"]
    # try UTF-8
    try:
        s = data.decode("utf-8", errors="strict")
        if s.isprintable():
            lines.append(f"  utf-8 : [cyan]{s}[/cyan]")
    except UnicodeDecodeError:
        pass
    # numeric interpretations
    if len(data) >= 1:
        lines.append(f"  uint8 : [yellow]{data[0]}[/yellow]")
    if len(data) >= 2:
        lines.append(f"  int16 : [yellow]{struct.unpack_from('<h', data)[0]}[/yellow]  "
                     f"uint16: [yellow]{struct.unpack_from('<H', data)[0]}[/yellow]")
    if len(data) >= 4:
        lines.append(f"  int32 : [yellow]{struct.unpack_from('<i', data)[0]}[/yellow]  "
                     f"float32: [yellow]{struct.unpack_from('<f', data)[0]:.4f}[/yellow]")
    console.print(f"[bold]{label}[/bold]")
    for ln in lines:
        console.print(ln)


# ── CLI argument parser ───────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="BLE ECG Monitor — nRF Connect-style GATT browser + ECG plotter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic scan / browse (no ECG UUID yet)
  python3 ecg_monitor.py

  # Pre-configure ECG characteristic (custom UUID, int16 LE, 256 Hz)
  python3 ecg_monitor.py --ecg-uuid 12345678-1234-1234-1234-1234567890ab \\
                          --ecg-format int16 --sample-rate 256

  # Skip 2-byte header, scale raw ADC to millivolts
  python3 ecg_monitor.py --ecg-uuid <UUID> --ecg-offset 2 --ecg-scale 0.001
""")
    p.add_argument("--ecg-uuid", metavar="UUID",
                   help="Characteristic UUID carrying raw ECG samples")
    p.add_argument("--ecg-format", default="int16",
                   choices=list(ECGDecoder._FORMATS),
                   help="Sample word format (default: int16)")
    p.add_argument("--ecg-offset", type=int, default=0, metavar="N",
                   help="Skip first N bytes (protocol header) per notification")
    p.add_argument("--ecg-scale", type=float, default=1.0, metavar="F",
                   help="Multiply every sample by F (unit conversion)")
    p.add_argument("--sample-rate", type=int, default=250, metavar="HZ",
                   help="Nominal ECG sample rate in Hz (time axis only, default: 250)")
    p.add_argument("--scan-time", type=float, default=5.0, metavar="S",
                   help="BLE scan duration in seconds (default: 5.0)")
    return p


# ── Main flow ─────────────────────────────────────────────────────────────────

def run_device_session(ble: BLEManager, ecg_uuid: Optional[str],
                       decoder: ECGDecoder, sample_rate: int):
    """Interactive GATT browser for a connected device. Returns when disconnected."""
    services = ble.services
    data_q: queue.Queue = queue.Queue()

    # Mute flag and ring buffer shared with notification callbacks (GIL-safe bool/deque).
    muted = [False]
    notify_buf: collections.deque = collections.deque(maxlen=50)

    console.print("\n[bold]── Device menu ──────────────────────────────────[/bold]")

    while ble.connected:
        mute_label = (
            f"[cyan]m[/cyan]  [bold yellow]unmute[/bold yellow] notifications  "
            f"[dim]({len(notify_buf)} buffered)[/dim]"
            if muted[0] else
            "[cyan]m[/cyan]  mute notifications"
        )
        console.print(
            "\n  [cyan]s[/cyan]  show services & characteristics"
            "\n  [cyan]r[/cyan]  read characteristic"
            "\n  [cyan]w[/cyan]  write characteristic"
            "\n  [cyan]n[/cyan]  toggle notification (raw hex log)"
            f"\n  {mute_label}"
        )
        if ecg_uuid:
            console.print(f"  [cyan]e[/cyan]  stream ECG waveform  "
                          f"[dim]({ecg_uuid[:8]}… | {decoder.fmt} | {sample_rate} Hz)[/dim]")
        else:
            console.print("  [cyan]e[/cyan]  stream ECG waveform  [dim](ECG UUID not set)[/dim]")
        console.print("  [cyan]u[/cyan]  set / change ECG UUID & format")
        console.print("  [cyan]d[/cyan]  disconnect")

        try:
            choice = Prompt.ask("Choice", choices=["s", "r", "w", "n", "m", "e", "u", "d"])
        except (KeyboardInterrupt, EOFError):
            choice = "d"

        if choice == "d":
            ble.unsubscribe_all()
            ble.disconnect()
            console.print("[yellow]Disconnected.[/yellow]")
            break

        elif choice == "s":
            show_services(services, ecg_uuid=ecg_uuid)

        elif choice == "r":
            uuid = Prompt.ask("Characteristic UUID")
            try:
                data = ble.read(uuid)
                show_value(gatt_name(uuid), data)
            except Exception as e:
                console.print(f"[red]Read error: {e}[/red]")

        elif choice == "w":
            uuid = Prompt.ask("Characteristic UUID")
            raw = Prompt.ask("Hex bytes to write (e.g. 01 02 03)")
            try:
                payload = bytes.fromhex(raw.replace(" ", ""))
                ble.write(uuid, payload)
                console.print(f"[green]Written {payload.hex(' ')}[/green]")
            except Exception as e:
                console.print(f"[red]Write error: {e}[/red]")

        elif choice == "n":
            uuid = Prompt.ask("Characteristic UUID")
            if uuid.lower() in ble._active_notifies:
                try:
                    ble.unsubscribe(uuid)
                    console.print(f"[yellow]Unsubscribed from {gatt_name(uuid)}[/yellow]")
                except Exception as e:
                    console.print(f"[red]{e}[/red]")
            else:
                def _notify_cb(char: BleakGATTCharacteristic, data: bytearray,
                               _uuid=uuid, _muted=muted, _buf=notify_buf):
                    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    line = (
                        f"  [dim]{ts}[/dim]  [yellow]{gatt_name(_uuid)}[/yellow]  "
                        f"[green]{data.hex(' ')}[/green]  "
                        f"[dim]({len(data)} B)[/dim]"
                    )
                    _buf.append(line)
                    if not _muted[0]:
                        console.print(line)
                try:
                    ble.subscribe(uuid, _notify_cb)
                    console.print(f"[green]Subscribed — notifications will appear here.[/green]")
                    console.print("[dim]'n' again to unsubscribe  |  'm' to mute/unmute[/dim]")
                except Exception as e:
                    console.print(f"[red]{e}[/red]")

        elif choice == "m":
            muted[0] = not muted[0]
            if muted[0]:
                console.print("[yellow]Notifications muted — output buffered silently (last 50 kept).[/yellow]")
            else:
                console.print(f"[green]Notifications unmuted.[/green]")
                if notify_buf:
                    show = Prompt.ask(
                        f"Replay last {min(len(notify_buf), 10)} buffered lines?",
                        choices=["y", "n"], default="y"
                    )
                    if show == "y":
                        for line in list(notify_buf)[-10:]:
                            console.print(line)

        elif choice == "u":
            ecg_uuid = Prompt.ask("ECG characteristic UUID (blank = keep current)",
                                  default=ecg_uuid or "")
            ecg_uuid = ecg_uuid.strip() or None
            fmt = Prompt.ask("Sample format", choices=list(ECGDecoder._FORMATS),
                             default=decoder.fmt)
            offset = int(Prompt.ask("Header offset bytes", default=str(decoder.offset)))
            scale = float(Prompt.ask("Scale factor", default=str(decoder.scale)))
            decoder = ECGDecoder(fmt=fmt, offset=offset, scale=scale)
            if ecg_uuid:
                console.print(f"[green]ECG UUID set: {ecg_uuid}  fmt={fmt} offset={offset} scale={scale}[/green]")

        elif choice == "e":
            if not ecg_uuid:
                console.print("[yellow]Set ECG UUID first (option 'u').[/yellow]")
                continue
            if not HAS_PLOT:
                console.print("[red]matplotlib/numpy not installed.[/red]")
                continue

            # drain stale data
            while not data_q.empty():
                data_q.get_nowait()

            def _ecg_cb(char: BleakGATTCharacteristic, raw: bytearray,
                        _dec=decoder, _q=data_q):
                samples = _dec.decode(raw)
                if samples:
                    _q.put(samples)

            try:
                ble.subscribe(ecg_uuid, _ecg_cb)
                console.print(
                    f"[bold green]ECG stream active[/bold green]  "
                    f"[dim]close the plot window to stop[/dim]"
                )
                plotter = ECGPlotter(
                    data_q,
                    sample_rate=sample_rate,
                    window_sec=10,
                    title=(
                        f"ECG — {ecg_uuid[:8]}…  |  {sample_rate} Hz  |  "
                        f"fmt: {decoder.fmt}  scale: {decoder.scale}"
                    ),
                )
                plotter.start()  # blocks until window is closed
                ble.unsubscribe(ecg_uuid)
                console.print("[yellow]ECG stream stopped.[/yellow]")
            except Exception as e:
                console.print(f"[red]ECG error: {e}[/red]")

    return ecg_uuid, decoder  # pass back any changes made in session


def main():
    parser = build_parser()
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold cyan]BLE ECG Monitor[/bold cyan]\n"
        "[dim]GATT browser + real-time waveform plotter[/dim]",
        border_style="cyan",
    ))

    if not HAS_PLOT:
        console.print("[yellow]⚠ matplotlib/numpy missing — waveform disabled.[/yellow]")

    ble = BLEManager()
    ecg_uuid: Optional[str] = args.ecg_uuid
    decoder = ECGDecoder(fmt=args.ecg_format, offset=args.ecg_offset, scale=args.ecg_scale)

    while True:
        console.print(
            "\n[bold]── Main menu ────────────────────────────────────[/bold]"
            "\n  [cyan]1[/cyan]  scan for devices"
            "\n  [cyan]q[/cyan]  quit"
        )
        if ecg_uuid:
            console.print(f"  [dim]ECG UUID: {ecg_uuid}  fmt: {decoder.fmt}[/dim]")

        try:
            choice = Prompt.ask("Choice", choices=["1", "q"], default="1")
        except (KeyboardInterrupt, EOFError):
            break

        if choice == "q":
            break

        # Scan
        console.print(f"\n[bold]Scanning {args.scan_time:.0f} s…[/bold]")
        with console.status("[green]Scanning…", spinner="dots"):
            try:
                devices = ble.scan(duration=args.scan_time)
            except Exception as e:
                console.print(f"[red]Scan failed: {e}[/red]")
                console.print("[dim]Tip: make sure Bluetooth is on and the app has permission.[/dim]")
                continue

        if not devices:
            console.print("[yellow]No devices found.[/yellow]")
            continue

        show_devices(devices)

        try:
            pick = Prompt.ask(
                f"Connect to device # (1–{len(devices)})  or [bold]r[/bold] to rescan",
                default="r",
            )
        except (KeyboardInterrupt, EOFError):
            break

        if pick.strip().lower() == "r":
            continue

        try:
            idx = int(pick) - 1
            assert 0 <= idx < len(devices)
        except (ValueError, AssertionError):
            console.print("[red]Invalid selection.[/red]")
            continue

        target_dev, target_adv = devices[idx]
        label = target_dev.name or str(target_dev.address)
        console.print(f"\n[bold]Connecting to {label}…[/bold]")

        with console.status("[green]Connecting…", spinner="dots"):
            try:
                ble.connect(target_dev)
            except Exception as e:
                console.print(f"[red]Connection failed: {e}[/red]")
                continue

        console.print(f"[bold green]Connected to {label}[/bold green]")
        ecg_uuid, decoder = run_device_session(ble, ecg_uuid, decoder, args.sample_rate)

    console.print("\n[bold cyan]Bye![/bold cyan]")


if __name__ == "__main__":
    main()
