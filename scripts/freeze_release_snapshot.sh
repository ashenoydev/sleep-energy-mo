#!/usr/bin/env bash
set -euo pipefail

# Freeze a lightweight, immutable release snapshot (NO heavy Parquets/checkpoints).
# Usage: bash scripts/freeze_release_snapshot.sh <VERSION>

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/freeze_release_snapshot.sh <VERSION>" >&2
  exit 1
fi

VERSION="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${CODE_DIR}/.env" ]]; then
  # Read only OUTPUT_DIR safely without executing arbitrary code
  OUTPUT_DIR="$(grep -E '^OUTPUT_DIR=' "${CODE_DIR}/.env" | head -n1 | cut -d'=' -f2- | tr -d '"' | tr -d "'")"
fi
OUTPUT_DIR="${OUTPUT_DIR:-/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO}"

SNAP_DIR="${OUTPUT_DIR}/releases/${VERSION}"
if [[ -e "${SNAP_DIR}" ]]; then
  echo "Refusing to overwrite existing snapshot: ${SNAP_DIR}" >&2
  exit 1
fi

mkdir -p "${SNAP_DIR}/stats" "${SNAP_DIR}/figures" "${SNAP_DIR}/tables"

# Copy lightweight outputs only
cp -a "${OUTPUT_DIR}/stats/." "${SNAP_DIR}/stats/"
cp -a "${OUTPUT_DIR}/figures/." "${SNAP_DIR}/figures/"
cp -a "${OUTPUT_DIR}/tables/." "${SNAP_DIR}/tables/"
cp -a "${CODE_DIR}/docs/PROJECT_STATE.md" "${SNAP_DIR}/PROJECT_STATE.md"

git -C "${CODE_DIR}" rev-parse HEAD > "${SNAP_DIR}/git_commit.txt"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "${SNAP_DIR}/frozen_at_utc.txt"

# Generate SHA256 manifest of all snapshot files
(
  cd "${SNAP_DIR}"
  find . -type f ! -name 'manifest.sha256' | sort | xargs sha256sum > manifest.sha256
)

FILE_COUNT="$(find "${SNAP_DIR}" -type f | wc -l)"
SNAP_SIZE="$(du -sh "${SNAP_DIR}" | awk '{print $1}')"
echo "Snapshot frozen: ${SNAP_DIR} (${FILE_COUNT} files, ${SNAP_SIZE})"
