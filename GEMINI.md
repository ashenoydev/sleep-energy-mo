# SleepEnergyMO — GEMINI.md (Hard Rules)

1. **No Fabrication & No Secrets**: Never fabricate results, measurements, citations, literature hits, or dataset properties. Mark unverified datasheet constants as `ASSUMPTION` and unmeasured board power as `PENDING`. Never request, store, write, or log SSH passwords, Git PATs, or credentials in repo files, scripts, `.env`, or logs.
2. **Zero Data Leakage**: All splits, scalers, imputers, calibrators, selectors, and cascade thresholds are strictly subject-grouped and fitted on training subjects only.
3. **Workspace & Sync Boundaries** (load via `python-dotenv` + `pathlib` from `.env`; never hardcode paths in Python):
   - `CODE_DIR` (laptop, PC1, PC2): `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO`
   - `OUTPUT_DIR` (light outputs; laptop, PC1, PC2): `/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO`
   - `DATA_DIR` (heavy caches; PC1–PC2 only): `/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO`
   - `SCRATCH_DIR` (local only, unsynced): `/data/shenoy_workspace/scratch/SleepEnergyMO`
   - `DREAMT_DIR` (DREAMT v2.2.0 64 Hz): `/data/shenoy_workspace/Syncthing/Heavy_Data/dreamt`
   - `MESA_DIR` (MESA; actigraphy ready, PSG downloading): `/data/shenoy_workspace/Syncthing/Heavy_Data/mesa-data`
   - `DGX_RESULTS_DIR` (DGX pull destination): `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/dgx_results`
4. **Hardware Caps** (i7-12700 12c/20t, 64 GB RAM, RTX 4070 SUPER 12 GB, 1 TB SATA `/data`, 256 GB NVMe `/`):
   - Cap CPU pools (`joblib`, `multiprocessing`, `DataLoader`, LightGBM) at `max_workers <= 16`. Never use `n_jobs=-1`.
   - Cap PyTorch VRAM at ~10.0–10.5 GB via `torch.cuda.set_per_process_memory_fraction(0.85)`.
5. **Atomic Write Safeguard**: Write any file >10 MB (Parquet, `.pt`, archives, large CSVs) to `SCRATCH_DIR` first, `fsync`, then move via `shutil.move()` to `DATA_DIR` or `OUTPUT_DIR`.
6. **Execution Environment**:
   - Agent shell: `source /data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv/bin/activate` (no aliases). `.venv/` lives inside `CODE_DIR` and must stay ignored by both `.stignore` and `.gitignore`. Do not create a new venv; report missing `pip` commands.
   - User handoff: instruct user to run `activate_ai` inside `tmux`.
7. **Anti-Quota-Burn Rule**: Do not run full 100-subject extraction, full optimization, or multi-epoch DL training directly. Every script must expose `--smoke-test` (<30 s, separate `smoke_test` subfolder). Read referenced `@file` paths directly. Verify only with `pytest` and `--smoke-test`, then stop with a structured `HANDOFF`.
8. **Git Commit Gate**: Never run `git commit` or `git push` automatically. Show `git status`, propose a commit message, and wait for `"commit"`.
9. **Checkpoint Output Rule**: End every milestone handoff with a single compact `PASTE_TO_REVIEWER` block (<32 lines, no raw logs/CSV dumps) containing: `pytest` summary, smoke-test key numbers (runtime, peak RAM/VRAM, key metric/count, output path), exact full-run `tmux` command + est. runtime, 1-line post-run compact JSON summary command, and `git status --short` + proposed commit message.
10. **Versioned Milestone Governance (NO Flat Phase Sprawl)**:
    - **Before planning or editing**, read `@docs/PROJECT_STATE.md` and `@docs/ROADMAP.md` first (do NOT treat legacy `@docs/PHASE_STATE.md` as active state).
    - **NEVER invent flat `"Phase 9, 10, …, 22"` numbering.** Every new task must map to a semantic version (`v1.0.0` frozen, `v2.x` / `v2.0.0` freeze for DREAMT scientific upgrades, `v3.0`–`v3.1` / `v3.0.0` for 100% NSRR MESA external validation & artifact freeze).
    - New methods, baselines, or ablations require an RFC in `docs/rfcs/` (copy `docs/rfcs/TEMPLATE.md`) on branch `feat/v2.x-<slug>`, `exp/v2.x-<slug>`, or `feat/v3.0-<slug>`.
    - Every `v2.x` / `v3.x` change must pass `pytest tests/` and log a **before-vs-after metric diff against frozen `v1.0.0`** (`OUTPUT_DIR/releases/v1.0.0/`) in `CHANGELOG.md`.
