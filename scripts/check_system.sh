#!/usr/bin/env bash
set -euo pipefail

echo "=== SleepEnergyMO System Check (no sudo) ==="
echo "Date: $(date -Iseconds)"
echo "Host: $(hostname)"
echo "User: $(whoami)"
echo ""

echo "--- 1. NVIDIA GPU / Persistence Mode / VRAM ---"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,persistence_mode,memory.total,memory.used,memory.free,driver_version --format=csv
    pm="$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
    if [[ "$pm" != "Enabled" ]]; then
        echo "[FIX] Persistence mode is '$pm'. To enable (requires sudo):"
        echo "      sudo nvidia-smi -pm 1"
    fi
else
    echo "[WARN] nvidia-smi not found."
fi
echo ""

echo "--- 2. Sleep / Suspend / Hibernate Targets ---"
for target in sleep.target suspend.target hibernate.target hybrid-sleep.target; do
    state="$(systemctl is-enabled "$target" 2>&1 || true)"
    printf "  %-22s %s\n" "$target" "$state"
    if [[ "$state" != "masked" && "$state" != "disabled" ]]; then
        echo "  [FIX] sudo systemctl mask $target"
    fi
done
echo ""

echo "--- 3. Disk Space (/data and /) ---"
df -h /data /
echo ""

echo "--- 4. ARM Cross-Compiler (arm-none-eabi-gcc) ---"
if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
    arm-none-eabi-gcc --version | head -n 1
else
    echo "[MISSING] arm-none-eabi-gcc not found."
    echo "[FIX] sudo apt-get update && sudo apt-get install -y gcc-arm-none-eabi binutils-arm-none-eabi libnewlib-arm-none-eabi"
fi
echo ""

echo "--- 5. Python Virtual Environment ---"
VENV_ACTIVATE="/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv/bin/activate"
if [[ -f "$VENV_ACTIVATE" ]]; then
    echo "[OK] Found venv: $VENV_ACTIVATE"
else
    echo "[MISSING] venv not found at $VENV_ACTIVATE"
fi
echo ""

echo "=== End System Check ==="
