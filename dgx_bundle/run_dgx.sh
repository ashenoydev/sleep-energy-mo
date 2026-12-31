#!/usr/bin/env bash
# Single-command runner executed INSIDE the DGX A100 Docker container.
# Mount expected: /workspace/SleepEnergyMO/{code,data,results,logs}
set -euo pipefail

MOUNT_ROOT="${MOUNT_ROOT:-/workspace/SleepEnergyMO}"
CODE_DIR="${MOUNT_ROOT}/code/dgx_bundle"
DATA_NPZ="${MOUNT_ROOT}/data/dreamt_raw_64hz_f16.npz"
RESULTS_DIR="${MOUNT_ROOT}/results"
LOG_DIR="${MOUNT_ROOT}/logs"
LOG_FILE="${LOG_DIR}/train_raw_sota.log"

mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"

echo "[$(date +%H:%M:%S)] === SleepEnergyMO Phase 5B DGX Runner ==="
echo "[$(date +%H:%M:%S)] Verifying pinned GPU visibility (nvidia-smi):"
nvidia-smi

# Fail fast if more than 1 physical/MIG GPU is unexpectedly exposed
GPU_COUNT=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l | tr -d ' ')
echo "[$(date +%H:%M:%S)] Visible GPUs/MIG slices: ${GPU_COUNT}"
if [[ "${GPU_COUNT}" -lt 1 ]]; then
  echo "ERROR: No GPU visible inside container!" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Fix root-container file ownership on exit (even on interrupt/error)
fix_ownership() {
  local owner
  owner=$(stat -c '%u:%g' "${MOUNT_ROOT}")
  echo "[$(date +%H:%M:%S)] Restoring ownership ${owner} on results/ and logs/..."
  chown -R "${owner}" "${RESULTS_DIR}" "${LOG_DIR}" || true
}
trap fix_ownership EXIT

echo "[$(date +%H:%M:%S)] Launching train_raw_sota.py -> ${LOG_FILE}"
python3 -u "${CODE_DIR}/train_raw_sota.py" \
  --npz-path "${DATA_NPZ}" \
  --energy-constants "${CODE_DIR}/energy_constants.json" \
  --out-dir "${RESULTS_DIR}" \
  --log-dir "${LOG_DIR}" \
  --verify-causality \
  --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --lr "${LR:-1e-3}" \
  --weight-decay "${WEIGHT_DECAY:-1e-2}" \
  --dropout "${DROPOUT:-0.25}" \
  --patience "${PATIENCE:-12}" \
  --num-workers "${NUM_WORKERS:-4}" \
  "$@" 2>&1 | tee -a "${LOG_FILE}"

echo "[$(date +%H:%M:%S)] Phase 5B complete. Artifacts in ${RESULTS_DIR}"
