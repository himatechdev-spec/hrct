# hrct

BLE ECG monitor: scans for Bluetooth Low Energy devices, browses their GATT
services, and plots ECG data in real time. Comes with a desktop GUI
(`ecg_gui.py`) and a terminal version (`ecg_monitor.py`).

## Setup

Requires Python 3.12 or newer and a Bluetooth adapter. Developed on macOS with
Python 3.13.

```bash
git clone https://github.com/himatechdev-spec/hrct.git
cd hrct
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On macOS, allow Bluetooth access for your terminal app if prompted (System
Settings → Privacy & Security → Bluetooth).

## Run

```bash
./run_monitor.sh          # GUI
./run_monitor.sh --cli    # terminal version
```

If you know your device's ECG characteristic, pass it in:

```bash
./run_monitor.sh --ecg-uuid <UUID> --ecg-format int16 --sample-rate 256
```

Use `--help` (or `--cli --help`) to see all options.
