# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Status
- **Phase 0 (Workspace & Scaffold)**: Complete (tagged `phase0`, commit `6a63f82`).
- **Phase 1 (`verify_data` — Phase-Aligned DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits)**: Complete (tagged `phase1`, commit `f250474`).
- Empirical modeling results, Pareto fronts, hardware power measurements, and cross-dataset evaluations are **`PENDING`**.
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
│   ├── splits/
│   │   └── dreamt_split_meta.json # Compact nested CV split summary & checksum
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
│   ├── fixtures/synthetic_sleep.py  # Deterministic DREAMT (64 Hz, phase-offset) & MESA fixtures
│   ├── test_env_and_atomic_io.py    # Phase 0 verification tests
│   ├── test_alignment.py            # Phase 1 alignment, P-strip, label-map & signal-health tests
│   └── test_leakage.py              # Phase 1 nested CV zero-leakage & determinism tests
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

## Phase 1: DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits (`verify_data`)
Phase 1 audits the **100 clinical apnea-lab patients** in DREAMT v2.2.0 (`data_64Hz/*_whole_df.csv`, 64 Hz, 30 s epochs = 1,920 samples/epoch, ACC scale `1/64 g`; `index.html` inside `data_64Hz/` is ignored).

### Key Modules & Artifacts
- [`configs/data.yaml`](configs/data.yaml): Dataset geometry, stage-handling policy, signal-health bounds, flagged subjects (`S027`, `S048`, `S077`), clinical equity bins (`AHI` edges `[0, 5, 15, 30, inf]`, `age` edges `[0, 45, 60, inf]`), nested CV config, and 3/4/5-class label maps.
- [`src/audit/label_maps.py`](src/audit/label_maps.py) & [`docs/label_mapping.md`](docs/label_mapping.md):
  - `primary_4class`: `W->0` (Wake), `N1/N2->1` (Light), `N3->2` (Deep), `R->3` (REM)
  - `secondary_3class`: `W->0` (Wake), `N1/N2/N3->1` (NREM), `R->2` (REM)
  - `secondary_5class`: `W->0`, `N1->1`, `N2->2`, `N3->3`, `R->4`
  - Explicitly rejects `P` (Preparation), `Missing`, `NaN`, and unknown tokens — **`P` is never mapped to Wake**.
- [`src/audit/dreamt_audit.py`](src/audit/dreamt_audit.py): Auto-detects 64 Hz CSVs, parses `participant_info.csv` (`100` rows, `0` missing columns: `SID`, `AGE`, `GENDER`, `BMI`, `OAHI`, `AHI`, `Mean_SaO2`, `Arousal Index`, `MEDICAL_HISTORY`, `Sleep_Disorders`), applies **phase-offset epoch alignment**, strips contiguous leading `P`/`Missing` epochs while preserving nocturnal `W`, computes PSG reference metrics (`TST`, `SE`, `WASO`, `SOL`, `REM%`, `N3%`) and raw signal health (`BVP`, `ACC_X/Y/Z`, `EDA`, `TEMP` missingness/flatline/saturation with **no silent imputation**), and writes atomically via `SCRATCH_DIR`.
- [`src/audit/make_splits.py`](src/audit/make_splits.py): Generates deterministic **Outer 5-Fold × Inner 3-Fold `StratifiedGroupKFold`** splits grouped strictly by `subject_id` (`seed=42`), stratified by `ahi_quartile_x_n3` (with fallback to `SE + N3-presence` strata). Cohort descriptive `SE`/`WASO` terciles are recorded strictly as metadata.
- **Outputs**:
  - `OUTPUT_DIR/audit/dreamt_audit_summary.json` & `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`
  - `OUTPUT_DIR/splits/dreamt_cv_splits.json` (`37,068` bytes; file SHA256 `6b0000a34da3c40f022a9458e30e523e52df2e7241d941de8e41337e240fc675`; manifest SHA256 `e3e7ab41664103dfe26c1268a264553f08228c0fb88691b1ac85e5196ff3e694`)
  - [`configs/splits/dreamt_split_meta.json`](configs/splits/dreamt_split_meta.json)

### Key Finding: Per-Subject PSG Epoch Phase Offset
In DREAMT v2.2.0, sample index `0` is not aligned to 30-second PSG epoch boundaries for `96/100` subjects. Aligning each subject to `psg_epoch_offset_samples = first_non_p_sample % 1920` (fallback: mode of stage-change indices modulo `1920`) reduced mixed-stage epochs from **`12,816 → 233`**, leaving **`97/100` subjects with `0` mixed epochs**. The sole 3 subjects with internal PSG epoch-grid discontinuities (`n_unique_transition_mods=2`) are the already-flagged subjects `S027`, `S048`, and `S077`.

### Verified Phase 1 Cohort Counts (Runtime: `14.71 s` @ `max_workers=16`)
| Metric | Value |
|---|---|
| Subjects audited | `100` (`AHI`/`age`/`sex` non-null: `100/100`) |
| Subjects with non-zero phase offset | `96/100` |
| Subjects with missing/NaN signal samples | `0/100` |
| Total aligned raw epochs (1,920 samples) | `105,957` |
| Leading `P` epochs stripped | `25,705` (`leading_Missing=0`) |
| Interior `Missing` epochs excluded | `63` (`interior_P=0`) |
| Valid nocturnal epochs | `80,189` |
| Mixed epochs remaining | `233` (`S027`: `120`, `S048`: `53`, `S077`: `60`) |
| `5-class` native totals | `W=20,144`, `N1=8,836`, `N2=40,092`, `N3=2,704`, `R=8,413` |
| `4-class` totals | `Wake=20,144`, `Light=48,928`, `Deep(N3)=2,704`, `REM=8,413` |
| `3-class` totals | `Wake=20,144`, `NREM=51,632`, `REM=8,413` |
| N3 sparsity | `51/100` subjects (`>0` epochs), `33/100` subjects (`>10` epochs) |

### Flagged Subject Audits
All 3 flagged subjects have `0.0%` signal missingness and `0.0%` flatline in `BVP`/`EDA`/`TEMP`:
- **`S027`**: `offset=1280`, `mixed=120`, `valid=811`, `lead_P=315`, `AHI=8.0`, `F/63`, `SE=45.3%`, `WASO=181m`, `N3=3`, `R=0`, `ACC` flatline `1.8–3.1%`
- **`S048`**: `offset=1344`, `mixed=53`, `valid=825`, `lead_P=270`, `AHI=7.0`, `F/45`, `SE=92.2%`, `WASO=14m`, `N3=0`, `R=183`, `ACC` flatline `9.2–20.6%` (`Y=20.6%`)
- **`S077`**: `offset=1280`, `mixed=60`, `valid=815`, `lead_P=313`, `AHI=6.0`, `F/57`, `SE=96.7%`, `WASO=13m`, `N3=1`, `R=150`, `ACC` flatline `2.5–19.0%` (`Y=19.0%`)

### Nested CV Split Summary
- Strategy: `ahi_quartile_x_n3` on outer 5 folds and all 5 inner 3-fold splits (`5` severe OSA `AHI>=30` subjects per outer test fold; `test_has_n3_count`: `9, 11, 10, 11, 10`).
- Cohort descriptive metadata only (recomputed inside training folds during modeling): `SE` terciles `[70.34, 85.13]%`, `WASO` terciles `[37.0, 80.0]m`.

### Running Phase 1 & Tests
```bash
# Unit tests (6 passed in 1.12s)
pytest tests/test_alignment.py tests/test_leakage.py -v

# Smoke test (2 subjects, writes to OUTPUT_DIR/smoke_test/)
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2

# Full 100-subject audit & frozen nested CV splits (run inside tmux)
tmux new -s verify_data
activate_ai
python3 main.py --stage verify_data --config configs/data.yaml
```

## CLI Stages
`main.py` accepts `--stage {verify_data,features,energy,optimize,cascade,c_export,dl_local,report,mesa_audit,mesa_extract,mesa_eval,all} --config <yaml> [--smoke-test] [--subjects N]` and logs config hash, seed, git hash, Python version, worker cap, GPU memory cap, and resolved output paths.

```bash
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2
```

## Notes
- `arm-none-eabi-gcc` is not yet installed on the lab PC (needed in later C-export/MCU phases).
- See [docs/lab_notes.md](docs/lab_notes.md) for Syncthing, `.env`, `.venv`, and Chrome Remote Desktop notes.
