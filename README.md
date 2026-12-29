# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Status
- **Phase 0 (Workspace & Scaffold)**: Complete (tagged `phase0`, commit `6a63f82`).
- **Phase 1 (`verify_data` — Phase-Aligned DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits)**: Complete (tagged `phase1`, commit `f250474`).
- Feature extraction, Pareto fronts, hardware power measurements, and cross-dataset evaluations are **`PENDING`**.
- Unverified sensor/MCU datasheet constants in `configs/energy.yaml` and `configs/mcu_profiles/*.yaml` are explicitly marked **`ASSUMPTION`**.

## Hard Rules & Design Guardrails
See [GEMINI.md](GEMINI.md) and [docs/PHASE_STATE.md](docs/PHASE_STATE.md). Key invariants:
1. **No Fabrication & No Secrets**: Never fabricate metrics/citations or store tokens/passwords in repo files, `.env`, or logs.
2. **Zero Data Leakage**: All splits, scalers, imputers, calibrators, selectors, and cascade thresholds are subject-grouped and fitted on training subjects only.
3. **Hardware Caps**: CPU pools capped at `MAX_WORKERS <= 16` (no `n_jobs=-1`); PyTorch VRAM capped at `0.85` fraction (~10.2 GB on RTX 4070 SUPER 12 GB).
4. **Atomic Writes**: Write files >10 MB to `SCRATCH_DIR` first, `fsync`, then `shutil.move()` into `DATA_DIR` or `OUTPUT_DIR` via `src/utils/io_atomic.py`.
5. **Smoke-Test First**: Every stage exposes `--smoke-test` (<30 s, isolated `smoke_test/` subfolder).

## Repository Layout
```text
SleepEnergyMO/
├── main.py                      # Pipeline CLI (--stage, --config, --smoke-test)
├── configs/
│   ├── data.yaml                # DREAMT v2.2.0 / MESA config, equity bins & nested CV splits
│   ├── splits/                  # DREAMT split meta summary (dreamt_split_meta.json)
│   ├── energy.yaml              # Sensor power model placeholders (ASSUMPTION/PENDING)
│   ├── search.yaml              # Multi-objective NSGA-II search config
│   ├── cascade.yaml             # Causal adaptive sensing cascade config
│   ├── full_pipeline.yaml       # Combined pipeline config
│   └── mcu_profiles/            # nRF52840 & Apollo4 profiles (ASSUMPTION/PENDING)
├── src/
│   ├── utils/                   # paths.py, io_atomic.py, seeding.py, logging_utils.py
│   ├── audit/                   # label_maps.py, dreamt_audit.py, make_splits.py (Phase 1)
│   ├── features/                # (Planned) Epoch feature extraction
│   ├── energy/                  # (Planned) Analytical energy modeling
│   ├── models/                  # (Planned) Tabular & deep learning models
│   ├── search/                  # (Planned) Multi-objective feature selection
│   ├── cascade/                 # (Planned) Adaptive sensing cascade
│   └── eval/                    # (Planned) Metrics, calibration, C export, reporting
├── scripts/
│   ├── setup_workspace.py       # Creates workspace subfolders and .stignore files
│   └── check_system.sh          # Checks GPU persistence, sleep targets, disk, ARM GCC, .venv
├── tests/
│   ├── fixtures/synthetic_sleep.py  # Deterministic DREAMT (64 Hz) & MESA fixtures
│   ├── test_env_and_atomic_io.py    # Phase 0 verification tests
│   ├── test_alignment.py            # Phase 1 phase-offset, P-stripping & label map tests
│   └── test_leakage.py              # Phase 1 nested CV zero-leakage tests
├── docs/                        # PHASE_STATE.md, lab_notes.md, and scaffold documentation
├── dgx_bundle/                  # Offload bundle staging
└── artifact/                    # Manuscript/thesis artifact outputs
```

## Workspace & Sync Boundaries
Configure absolute paths in `.env` (copy from `.env.example`; never commit `.env`):
- `CODE_DIR`: synced repo root (laptop, PC1, PC2) — `.venv/` stays ignored by both `.stignore` and `.gitignore`
- `OUTPUT_DIR`: light outputs (synced laptop, PC1, PC2)
- `DATA_DIR`: heavy caches (synced PC1–PC2 only)
- `SCRATCH_DIR`: local-only unsynced staging directory
- `DREAMT_DIR`: DREAMT v2.2.0 (64 Hz) dataset root
- `MESA_DIR`: MESA dataset root (actigraphy ready; PSG downloading)
- `DGX_RESULTS_DIR`: local pull destination for DGX outputs
- `MAX_WORKERS`: `16`

## Quick Start (Phase 0 Verification)
```bash
# 1. Configure environment file
cp .env.example .env

# 2. Activate virtual environment inside tmux
tmux new -s sleep
activate_ai   # activates /data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv

# 3. Create subfolders and .stignore files
python scripts/setup_workspace.py

# 4. Run system & environment checks
bash scripts/check_system.sh
pytest -v tests/test_env_and_atomic_io.py
```

## CLI Stages
`main.py` accepts `--stage {verify_data,features,energy,optimize,cascade,c_export,dl_local,report,mesa_audit,mesa_extract,mesa_eval,all} --config <yaml> [--smoke-test] [--subjects N]` and logs config hash, seed, git hash, Python version, worker cap, GPU memory cap, and resolved output paths.

```bash
# Phase 1 smoke test (2 subjects, isolated smoke_test/ output)
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2

# Phase 1 full audit & nested CV split generation (run inside tmux)
python3 main.py --stage verify_data --config configs/data.yaml

# Phase 1 unit tests
pytest -v tests/test_alignment.py tests/test_leakage.py
```

## Phase 1: Verified DREAMT v2.2.0 Audit & Nested CV Splits
See [docs/PHASE_STATE.md](docs/PHASE_STATE.md) and [docs/label_mapping.md](docs/label_mapping.md) for full details.

- **Cohort**: `100` clinical apnea-lab patients (`data_64Hz/*_whole_df.csv`, 64 Hz, 30 s epochs = `1,920` samples/epoch, ACC scale `1/64 g`). Runtime: `14.71 s` (`max_workers=16`, no silent imputation, `P` never mapped to Wake).
- **PSG Phase-Offset Alignment**: `96/100` subjects exhibit non-zero PSG epoch phase offsets (`first_non_p_sample % 1920`). Aligning slicing to this per-subject offset reduced mixed epochs from `12,816` down to `233` (`97/100` subjects have `0` mixed epochs).
- **Epoch Counts**: `105,957` raw aligned epochs − `25,705` leading `P` − `63` interior `Missing` = **`80,189` valid nocturnal epochs**.
- **Stage Distributions**:
  - `secondary_5class`: `W=20,144`, `N1=8,836`, `N2=40,092`, `N3=2,704`, `R=8,413`
  - `primary_4class`: `Wake=20,144`, `Light(N1+N2)=48,928`, `Deep(N3)=2,704`, `REM=8,413`
  - `secondary_3class`: `Wake=20,144`, `NREM(N1+N2+N3)=51,632`, `REM=8,413`
- **N3 Sparsity & Demographics**: `51/100` subjects have `N3 > 0`; `33/100` have `N3 > 10` epochs. `participant_info.csv` has `100` rows with `0` missing expected columns (`AHI/age/sex` available `100/100`; `0/100` subjects have missing signal samples).
- **Flagged Subjects (`S027`, `S048`, `S077`)**: The sole `3/100` subjects with internal PSG epoch-grid discontinuities (`n_unique_transition_mods=2`, `233` total mixed epochs: `120` / `53` / `60`). All three have `0.0%` missingness and `0.0%` BVP/EDA/TEMP flatlining, with notable ACC flatlining on `S048` (`Y=20.6%`) and `S077` (`Y=19.0%`).
- **Frozen Nested CV Splits**: Outer `5`-fold × Inner `3`-fold `StratifiedGroupKFold` (`seed=42`, grouped by `subject_id`, stratified by `ahi_quartile_x_n3`, `5` severe OSA `AHI>=30` per outer test fold). Descriptive SE/WASO terciles are stored strictly as metadata.
  - Manifest: `OUTPUT_DIR/splits/dreamt_cv_splits.json` (SHA256 `6b0000a34da3c40f022a9458e30e523e52df2e7241d941de8e41337e240fc675`, canonical `manifest_sha256` `e3e7ab41664103dfe26c1268a264553f08228c0fb88691b1ac85e5196ff3e694`)
  - Compact summary: `configs/splits/dreamt_split_meta.json`

## Notes
- `arm-none-eabi-gcc` is not yet installed on the lab PC (needed in later C-export/MCU phases).
- See [docs/lab_notes.md](docs/lab_notes.md) for Syncthing, `.env`, `.venv`, and Chrome Remote Desktop notes.
