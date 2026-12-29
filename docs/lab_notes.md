# Lab Notes — SleepEnergyMO

## Environment & Sync Boundaries
- **CODE_DIR** (laptop, PC1, PC2): `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO`
- **OUTPUT_DIR** (light outputs; laptop, PC1, PC2): `/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO`
- **DATA_DIR** (heavy caches; PC1–PC2 only): `/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO`
- **SCRATCH_DIR** (local only, unsynced): `/data/shenoy_workspace/scratch/SleepEnergyMO`
- **DREAMT_DIR**: `/data/shenoy_workspace/Syncthing/Heavy_Data/dreamt`
- **MESA_DIR**: `/data/shenoy_workspace/Syncthing/Heavy_Data/mesa-data`
- **DGX_RESULTS_DIR**: `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/dgx_results`

## Syncthing Troubleshooting
- `.stignore` in `CODE_DIR`, `OUTPUT_DIR`, and `DATA_DIR` excludes `.git/`, `.venv/`, `__pycache__/`, `*.pyc`, `.env`, and `*.tmp`.
- Never allow `.git/` or `.env` to sync across machines — concurrent writes corrupt Git index objects and leak machine-specific paths.
- Avoid writing large files (>10 MB) directly into synced folders. Use `src/utils/io_atomic.py` to write to `SCRATCH_DIR`, `fsync`, and `shutil.move()` into `DATA_DIR` or `OUTPUT_DIR`.
- If Syncthing reports a sync conflict (`*.sync-conflict-*`), inspect timestamps and remove stale duplicates before running experiments.

## `.env` & Python Virtual Environment Notes
- Copy `.env.example` to `.env` on each machine and set absolute paths. Never commit `.env` or add tokens/passwords.
- Phase 0 observation (2026-12-29): `/data/envs/shenoy/ai_env/bin/activate` was NOT found on this lab PC; `~/.bashrc`'s `activate_ai()` currently creates/activates `.venv` inside `$PWD`.
- Do not mix system Python packages with the project venv. Install dependencies after activating the intended environment inside `tmux`.

## Chrome Remote Desktop (CRD) & Headless Lab PC Notes
- Run long jobs inside `tmux` (`tmux new -s sleep`) so CRD disconnects do not kill processes.
- Check GPU persistence mode and sleep/suspend targets via `bash scripts/check_system.sh`.
- If `nvidia-smi` persistence mode is disabled, run `sudo nvidia-smi -pm 1`.
- If sleep/suspend/hibernate targets are enabled, mask them with `sudo systemctl mask <target>`.
- Note: Intel UHD 770 drives display; RTX 4070 SUPER (12 GB) is for compute (capped at 0.85 VRAM fraction via `configure_gpu_memory`).
