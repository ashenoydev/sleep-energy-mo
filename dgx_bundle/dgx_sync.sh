#!/usr/bin/env bash
# Helper script for syncing Phase 5B bundle, data, and compact results with DGX.
# SECURITY: Never stores, prompts for, or hardcodes any SSH password.
# Uses standard SSH keys or interactive ssh authentication.
set -euo pipefail

LOCAL_CODE_DIR="/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO"
LOCAL_DATA_DIR="/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO"
LOCAL_OUTPUT_DIR="/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO"
LOCAL_DGX_RESULTS="${LOCAL_CODE_DIR}/dgx_results"

REMOTE_HOST="${DGX_HOST:-adithyam25-27@172.18.33.4}"
REMOTE_ROOT="${DGX_ROOT:-/home/adithyam25-27/SleepEnergyMO}"

MODE="${1:-}"
if [[ -z "${MODE}" ]]; then
  echo "Usage: $0 {init_remote|push_code|push_data|pull_results|mirror_light}" >&2
  exit 1
fi

case "${MODE}" in
  init_remote)
    echo "[dgx_sync] Creating strict chmod 700 directories on ${REMOTE_HOST}:${REMOTE_ROOT}"
    ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_ROOT}'/{code,data,results,logs} && chmod 700 '${REMOTE_ROOT}' '${REMOTE_ROOT}'/{code,data,results,logs} && ls -ld '${REMOTE_ROOT}' '${REMOTE_ROOT}'/{code,data,results,logs}"
    ;;

  push_code)
    echo "[dgx_sync] Pushing code bundle (excluding .git, .venv, __pycache__, .env, dgx_results)..."
    rsync -avz --info=progress2 --human-readable \
      --exclude='.git' \
      --exclude='.venv' \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      --exclude='.env' \
      --exclude='dgx_results' \
      --exclude='.stignore' \
      "${LOCAL_CODE_DIR}/dgx_bundle" \
      "${REMOTE_HOST}:${REMOTE_ROOT}/code/"
    ;;

  push_data)
    NPZ="${LOCAL_DATA_DIR}/dgx_export/dreamt_raw_64hz_f16.npz"
    SHA="${NPZ}.sha256"
    if [[ ! -f "${NPZ}" ]]; then
      echo "ERROR: Missing ${NPZ}" >&2
      exit 1
    fi
    echo "[dgx_sync] Pushing raw 64 Hz bundle + SHA256 sidecar..."
    rsync -avz --info=progress2 --human-readable \
      "${NPZ}" "${SHA}" \
      "${REMOTE_HOST}:${REMOTE_ROOT}/data/"
    ;;

  pull_results)
    mkdir -p "${LOCAL_DGX_RESULTS}"
    echo "[dgx_sync] Pulling remote results/ -> ${LOCAL_DGX_RESULTS}/"
    rsync -avz --info=progress2 --human-readable \
      "${REMOTE_HOST}:${REMOTE_ROOT}/results/" \
      "${LOCAL_DGX_RESULTS}/"
    ;;

  mirror_light)
    DEST="${LOCAL_OUTPUT_DIR}/dl_baselines"
    mkdir -p "${DEST}"
    echo "[dgx_sync] Mirroring compact artifacts ONLY -> ${DEST}/"
    for fname in oof_preds_dgx.parquet metrics_dgx.json flops_dgx.json; do
      src="${LOCAL_DGX_RESULTS}/${fname}"
      if [[ ! -f "${src}" ]]; then
        echo "ERROR: Missing ${src} — run '$0 pull_results' first." >&2
        exit 1
      fi
      cp -v "${src}" "${DEST}/${fname}"
    done
    ;;

  *)
    echo "Unknown mode: ${MODE}" >&2
    echo "Usage: $0 {init_remote|push_code|push_data|pull_results|mirror_light}" >&2
    exit 1
    ;;
esac
