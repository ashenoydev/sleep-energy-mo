# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Status
- **Phase 0 (Workspace & Scaffold)**: Complete (tagged `phase0`, commit `6a63f82`).
- **Phase 1 (`verify_data` — DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits)**: Complete (tagged `phase1`, commit `f250474`).
  - Verified `100` clinical apnea-lab patients (`105,957` aligned raw 30 s epochs → `25,705` leading `P` stripped, `63` interior `Missing` excluded, `80,189` valid nocturnal epochs; `0` silent imputation).
  - Phase-offset alignment (`first_non_p_sample % 1920`) reduced mixed-stage epochs from `12,816` to `233` (`97/100` subjects have `0` mixed epochs; `S027`, `S048`, `S077` are the sole 3 with internal grid discontinuities).
  - 4-class totals: `Wake=20,144`, `Light(N1+N2)=48,928`, `Deep(N3)=2,704`, `REM=8,413` (`51/100` subjects with `N3 > 0`, `33/100` with `N3 > 10`).
  - Frozen `5×3` `StratifiedGroupKFold` manifest (`seed=42`, `ahi_quartile_x_n3`, `5` severe OSA `AHI>=30` per outer test fold; `manifest_sha256`: `e3e7ab41664103dfe26c1268a264553f08228c0fb88691b1ac85e5196ff3e694`).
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
│   ├── data.yaml                # DREAMT v2.2.0 / MESA config & subject-grouped splits
│   ├── energy.yaml              # Sensor power model placeholders (ASSUMPTION/PENDING)
│   ├── search.yaml              # Multi-objective NSGA-II search config
│   ├── cascade.yaml             # Causal adaptive sensing cascade config
│   ├── full_pipeline.yaml       # Combined pipeline config
│   ├── splits/                  # Compact nested CV split metadata (dreamt_split_meta.json)
│   └── mcu_profiles/            # nRF52840 & Apollo4 profiles (ASSUMPTION/PENDING)
├── src/
│   ├── utils/                   # paths.py, io_atomic.py, seeding.py, logging_utils.py
│   ├── audit/                   # label_maps.py, dreamt_audit.py, make_splits.py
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
│   ├── test_alignment.py            # Phase 1 alignment, P-strip, label map & phase-offset tests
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
# Phase 1 verification & full audit (inside tmux with activate_ai)
pytest -v tests/test_alignment.py tests/test_leakage.py
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2
python3 main.py --stage verify_data --config configs/data.yaml
```

## Notes
- `arm-none-eabi-gcc` is not yet installed on the lab PC (needed in later C-export/MCU phases).
- See [docs/lab_notes.md](docs/lab_notes.md) for Syncthing, `.env`, `.venv`, and Chrome Remote Desktop notes.
