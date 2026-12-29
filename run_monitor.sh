#!/usr/bin/env bash
# Run the BLE ECG monitor (GUI by default, --cli for the terminal version).
# Examples:
#   ./run_monitor.sh
#   ./run_monitor.sh --ecg-uuid 12345678-... --ecg-format int16 --sample-rate 256
#   ./run_monitor.sh --cli   (terminal/rich version)
set -e
cd "$(dirname "$0")"
if [[ "$1" == "--cli" ]]; then
    shift
    exec .venv/bin/python3 ecg_monitor.py "$@"
else
    exec .venv/bin/python3 ecg_gui.py "$@"
fi
