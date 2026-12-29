# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 0 (Workspace & Scaffold Closeout)** — COMPLETE (2026-12-29, tagged `phase0`)

## Verified Key Numbers
- **Venv**: `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv/bin/activate` (`Python 3.14.4`)
- **Dependencies**: Full ML/PyTorch/signal stack installed in `.venv` and frozen in `requirements.txt` (user-verified `Imports OK | CUDA: True` on RTX 4070 SUPER)
- **`MAX_WORKERS` cap**: `16` (enforced in `.env` and `src/utils/paths.py::cap_workers`, forbids `<= 0` / `-1`)
- **GPU**: `NVIDIA GeForce RTX 4070 SUPER`, `12282 MiB` total / `11054 MiB` free, driver `620.85.02`, CUDA `True`
- **`nvidia-smi` persistence mode**: `Enabled`
- **Sleep targets**: `sleep.target`, `suspend.target`, `hibernate.target`, `hybrid-sleep.target` all `masked`
- **Disk free**: `/data` `680G` free (22% used of `916G`); `/` `59G` free (33% used of `92G`)
- **`arm-none-eabi-gcc`**: Not installed (`no`)
- **`pytest tests/test_env_and_atomic_io.py`**: `5 passed, 0 skipped` (user-verified after full stack install)

## Deviations From Plan
- Project uses `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv/bin/activate` instead of `/data/envs/$USER/ai_env/bin/activate`.
- `arm-none-eabi-gcc` is not installed yet (needed for later C-export/MCU benchmarking).

## Resolved Quirks / Env Notes
- `.venv/` lives inside `CODE_DIR` and is ignored by both `.stignore` and `.gitignore`.
- `.env` is present locally and excluded by `.gitignore` and `.stignore` (no tokens/credentials stored).
- `.stignore` verified in `CODE_DIR`, `OUTPUT_DIR`, and `DATA_DIR` (excludes `.git/`, `.venv/`, `__pycache__/`, `*.pyc`, `.env`, `*.tmp`).
- Git remote `origin` set to `https://github.com/ashenoydev/sleep-energy-mo.git` on branch `main` (no token in URL).
- Energy/MCU datasheet constants marked `ASSUMPTION`; board power measurements marked `PENDING`.

## Key Artifacts For Next Phase
- Rules & CLI: `GEMINI.md`, `main.py`, `requirements.txt`
- Core utils: `src/utils/paths.py`, `src/utils/io_atomic.py`, `src/utils/seeding.py`, `src/utils/logging_utils.py`
- Configs: `configs/data.yaml`, `configs/energy.yaml`, `configs/search.yaml`, `configs/cascade.yaml`, `configs/full_pipeline.yaml`, `configs/mcu_profiles/nrf52840.yaml`, `configs/mcu_profiles/apollo4.yaml`
- Scripts & tests: `scripts/setup_workspace.py`, `scripts/check_system.sh`, `tests/fixtures/synthetic_sleep.py`, `tests/test_env_and_atomic_io.py`
- Docs: `docs/lab_notes.md`, `docs/PHASE_STATE.md`, plus scaffold docs under `docs/`
