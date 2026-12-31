#!/usr/bin/env bash
# Single-command runner executed INSIDE the DGX A100 Docker container for v2.3 fair DL parity.
# Keeps v1.5 results/ intact by writing exclusively to results_v2/ and logs_v2/.
#
# Neighbor-safe host launch template (pick an IDLE GPU from {0, 1, 2, 4}; NEVER GPU 3, NEVER --gpus all):
#   IDLE_GPU=0  # verify with `nvidia-smi` first!
#   docker run --rm -it \
#     --gpus "\"device=${IDLE_GPU}\"" \
#     --cpus="16" --memory="64g" --shm-size=16g \
#     --dns 8.8.8.8 --dns 172.18.61.222 \
#     -v /home/adithyam25-27/SleepEnergyMO:/workspace/SleepEnergyMO \
#     nvcr.io/nvidia/pytorch:25.04-py3 \
#     bash /workspace/SleepEnergyMO/code/dgx_bundle/run_dgx_v2.sh
#
# Mount expected: /workspace/SleepEnergyMO/{code,data,results_v2,logs_v2}
set -euo pipefail

MOUNT_ROOT="${MOUNT_ROOT:-/workspace/SleepEnergyMO}"
CODE_DIR="${MOUNT_ROOT}/code/dgx_bundle"
DATA_NPZ="${MOUNT_ROOT}/data/dreamt_raw_64hz_f16.npz"
RESULTS_DIR="${MOUNT_ROOT}/results_v2"
LOG_DIR="${MOUNT_ROOT}/logs_v2"
LOG_FILE="${LOG_DIR}/train_raw_sota_v2.log"

mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"

echo "[$(date +%H:%M:%S)] === SleepEnergyMO v2.3 Fair DL Parity DGX Runner ==="
echo "[$(date +%H:%M:%S)] Verifying pinned GPU visibility (nvidia-smi):"
nvidia-smi

# Fail fast if no GPU is visible inside container
GPU_COUNT=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l | tr -d ' ')
echo "[$(date +%H:%M:%S)] Visible GPUs/MIG slices: ${GPU_COUNT}"
if [[ "${GPU_COUNT}" -lt 1 ]]; then
  echo "ERROR: No GPU visible inside container!" >&2
  exit 1
fi
if [[ "${GPU_COUNT}" -gt 1 ]]; then
  echo "WARNING: Expected 1 pinned GPU for neighbor-safe execution; saw ${GPU_COUNT}." >&2
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Cap DataLoader workers <= 8 for shared DGX neighbor safety
WORKERS="${NUM_WORKERS:-4}"
if [[ "${WORKERS}" -gt 8 ]]; then
  WORKERS=8
fi

# Fix root-container file ownership on exit (even on interrupt/error)
fix_ownership() {
  local owner
  owner=$(stat -c '%u:%g' "${MOUNT_ROOT}")
  echo "[$(date +%H:%M:%S)] Restoring ownership ${owner} on results_v2/ and logs_v2/..."
  chown -R "${owner}" "${RESULTS_DIR}" "${LOG_DIR}" || true
}
trap fix_ownership EXIT

echo "[$(date +%H:%M:%S)] Launching train_raw_sota.py --mode v2_fair -> ${LOG_FILE}"
python3 -u "${CODE_DIR}/train_raw_sota.py" \
  --mode v2_fair \
  --npz-path "${DATA_NPZ}" \
  --energy-constants "${CODE_DIR}/energy_constants.json" \
  --out-dir "${RESULTS_DIR}" \
  --log-dir "${LOG_DIR}" \
  --verify-causality \
  --loss "${LOSS:-auto}" \
  --focal-gamma "${FOCAL_GAMMA:-2.0}" \
  --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --lr "${LR:-1e-3}" \
  --weight-decay "${WEIGHT_DECAY:-1e-2}" \
  --dropout "${DROPOUT:-0.25}" \
  --patience "${PATIENCE:-12}" \
  --num-workers "${WORKERS}" \
  "$@" 2>&1 | tee -a "${LOG_FILE}"

echo "[$(date +%H:%M:%S)] v2.3 Fair DL Parity complete. Artifacts in ${RESULTS_DIR}"
