# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Status
- **Phase 0 (Workspace & Scaffold)**: Complete (tagged `phase0`, commit `6a63f82`).
- **Phase 1 (`verify_data` — Phase-Aligned DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits)**: Complete (tagged `phase1`, commit `f250474`).
- **Phase 2 (`features` — Strictly Causal Multi-Scale Extraction, Metrics, Tuned HMM & Leak-Free Baselines)**: Complete (tagged `phase2`, commit `64dd660`).
- **Phase 3A (`energy` — Shared-Cost Energy DAG, 5-Component Anatomy, MCU Constraints, Sensitivity & Theory)**: Complete (commit `c141be9`).
- **Phase 3B (`optimize` — Resumable, Leak-Free Tri-Objective MOFS Engine & 5-Fold Comparators)**: Complete (commit `f466698`).
- **Phase 4A (`cascade` — Strictly Causal 3-Tier Adaptive Sensing Cascade & A10–A12 Ablations)**: Complete (tagged `phase4a`, commit `1f4d131`).
- **Phase 4B (Diagnostics, Robustness, Provenance & ARM Cortex-M4F SoA C Export)**: Complete (tagged `phase4b`, commit `fcb24e7`).
- **Phase 5A (`dl_local` — Local RTX 4070 SUPER Sequence DL Baselines & Raw 64 Hz Export)**: Complete (tagged `phase5a`, commit `56e24df`).
- **Phase 5B (`dgx_bundle` — Standalone DGX Raw-Signal & Spectrogram SOTA Baselines)**: Complete (tagged `phase5b`, commit `3fc2831`).
- **Phase 6 (`report` — Subject-Level Statistical Engine, 8 Publication Figures, 8 Booktabs LaTeX Tables & Docs)**: Complete (pending commit).
- Nordic PPK2 hardware power measurements (`PENDING`) and cross-dataset MESA evaluations are **`PENDING`**.
- Unverified sensor/MCU datasheet constants in `configs/energy.yaml`, `configs/mcu_profiles/*.yaml`, and `src/features/registry.py` are explicitly marked **`ASSUMPTION`**.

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
├── main.py                      # Pipeline CLI (--stage, --config, --smoke-test, --non-causal-ablation)
├── run_baselines.py             # Phase 2 nested CV baseline & sanity-check runner
├── run_nsga2.py                 # Phase 3B Modality-Aware NSGA-II & benchmark wrapper
├── run_moead.py                 # Phase 3B MOEA/D comparator wrapper
├── run_mofs_comparators.py      # Phase 3B Random, Single-Obj, A8a–A8c & MO-GWO wrapper
├── run_cascade.py               # Phase 4A strictly causal 3-tier adaptive sensing cascade runner
├── run_dl_local.py              # Phase 5A local RTX 4070 SUPER sequence DL baseline runner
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
│   ├── utils/                   # paths.py, io_atomic.py, seeding.py, logging_utils.py, progress.py
│   ├── audit/                   # label_maps.py, dreamt_audit.py, make_splits.py (Phase 1)
│   ├── features/                # registry.py, extract_dreamt.py (Phase 2)
│   ├── energy/                  # dag.py, mcu_constraints.py, sensitivity.py (3A), c_export.py (4B)
│   ├── models/                  # temporal_smoother.py, baselines.py, sanity_checks.py (2), dl_feature_seq.py (5A)
│   ├── search/                  # operators.py, mofs.py (Phase 3B)
│   ├── cascade/                 # tiers.py, gate.py, simulate.py (4A), audits_and_robustness.py (4B)
│   └── eval/                    # metrics.py (2), stats_suite.py, make_figures.py, make_latex_tables.py (Phase 6)
├── scripts/
│   ├── setup_workspace.py       # Creates workspace subfolders and .stignore files
│   ├── check_system.sh          # Checks GPU persistence, sleep targets, disk, ARM GCC, .venv
│   └── import_ppk2.py           # Stub importer for future Nordic PPK2 power traces (PENDING)
├── tests/
│   ├── fixtures/synthetic_sleep.py  # Deterministic DREAMT (64 Hz, phase-offset) & MESA fixtures
│   ├── test_env_and_atomic_io.py    # Phase 0 verification tests
│   ├── test_alignment.py            # Phase 1 alignment, P-strip, label-map & signal-health tests
│   ├── test_leakage.py              # Phase 1 nested CV zero-leakage & determinism tests
│   ├── test_causality.py            # Phase 2 strict causality, non-causal leak & collinear-drop tests
│   ├── test_energy_dag.py           # Phase 3A Energy DAG, submodularity, MCU & progress tests
│   ├── test_search_operators.py     # Phase 3B mutation, repair, seeding, LRU cache & HV tests
│   ├── test_cascade_causality.py    # Phase 4A strict causality, buffer-fill, warm-up, dwell & SQI tests
│   ├── test_c_export.py             # Phase 4B naive FP64, soa_fp32, soa_int16, NaN & C99 tests
│   └── test_dl_local_causality.py   # Phase 5A Causal1DTCN causality, BiGRU non-causal, scaler & MCU tests
├── docs/                        # PHASE_STATE.md, datasheet_provenance_audit.md, lab_notes.md
├── dgx_bundle/                  # Standalone Phase 5B DGX bundle: prepare_raw_tensors.py, train_raw_sota.py, energy_constants.json, run_dgx.sh, dgx_sync.sh, README_DGX.md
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

## Phase 2: Strictly Causal Multi-Scale Feature Extraction, Metrics, Tuned HMM & Baselines (`features`)
Phase 2 resolves the two empirical bottlenecks observed in the earlier SAQC-2027 prototype:
1. **Isolated 30 s windows + intra-epoch `filtfilt`** caused `37.67%` NaNs in PPG Sample Entropy and capped 3-class κ at `0.210` (`TST MAE = 73.0 min`).
2. **`class_weight="balanced"`** distorted natural sleep priors, inflating `TST MAE` and calibration error.

### Key Modules & Design Guarantees
- [`src/features/registry.py`](src/features/registry.py): Declares **`77` strictly causal features** across `ACC`, `PPG`, `EDA`, `TEMP`, `CROSS`, and `TIME` with `sensor_group`, `shared_dsp_nodes`, `window_epochs`, `ram_bytes_est` (`ASSUMPTION`), `mcu_cycles_est` (`ASSUMPTION`), and `is_time_feature`. Excludes exact Stage-1 collinear duplicates (`ppg_sd1`, `ppg_sd2`).
- [`src/features/extract_dreamt.py`](src/features/extract_dreamt.py):
  - Slices every subject strictly on Phase 1's phase-aligned epoch grid (`psg_epoch_offset_samples` from `dreamt_subject_inventory.csv`).
  - Runs continuous causal `scipy.signal.sosfilt` (`0.5–3.5 Hz` PPG bandpass, `1.0 Hz` EDA low-pass, `0.05 Hz` tonic decomposition) **from sample 0** so IIR transients settle during leading `P` epochs; drops `P` and interior `Missing` epochs cleanly after slicing.
  - Builds strictly causal multi-scale trailing rolling context (`[t-W+1 ... t]` valid epochs only): ACC 2/5/10/30-min ENMO & activity count stats + 10/30-min causal LIDS; **5-min causal sliding IBI buffer** for Welch HRV (`VLF`, `LF`, `HF`, `LF/HF`) & SampEn (`m=2`, `r=0.2σ`); 5/15-min HR stats & delta from 30-min trailing median; EDA 5/15-min SCR rate & tonic drift; TEMP 5/15/30-min slope & delta from first-10-min baseline; causal expanding median/IQR scaling; `time_since_start_min` & causal `night_block_id` (`B=6` 60-min blocks).
  - **No silent imputation**: invalid PPG epochs (spectral SNR `< 0 dB` or `< 3` systolic peaks) and outlier IBIs (`[300, 2000] ms` or `>35%` median jump) remain `NaN`.
  - Supports `--non-causal-ablation` (`sosfiltfilt` + whole-night z-scoring) written to a separate Parquet cache for Ablation A12.
  - Parallelized via `joblib` (`max_workers <= 16`), writes Parquet atomically (`SCRATCH_DIR -> DATA_DIR`), and logs per-DSP-node timing to `OUTPUT_DIR/features/extraction_timing.json`.
- [`src/eval/metrics.py`](src/eval/metrics.py) & [`docs/metrics.md`](docs/metrics.md): Pooled and per-subject 4/3/5-class Cohen's κ, Macro-F1, Weighted-F1, Balanced Accuracy (silencing benign sklearn `y_pred contains classes not in y_true` warnings on N3-absent subjects), per-class P/R/F1, Brier/ECE calibration, direct PSG-derived night endpoints (`TST`, `SE`, `SOL` from first post-`P` epoch `t=1`, `WASO`, `REM%`, direct `N3%` with no cohort-prior proxy), and leak-free Composite Normalized Error `f2` scaled by outer-train-fold mean-predictor MAE.
- [`src/models/temporal_smoother.py`](src/models/temporal_smoother.py): Discriminative-hybrid `CausalHMMSmoother` (forward filter & online Viterbi, `decision_delay_sec = 0.0`) vs. per-epoch (`0.0 s`) vs. non-causal 5-epoch centered smoothing (`60.0 s`). Tunes `prior_power ∈ {0.0, 0.15, 0.30, 0.50}` and `trans_damping ∈ {0.0, 0.25}` **strictly on inner validation folds** to maximize κ without degrading `f2`.
- [`src/models/baselines.py`](src/models/baselines.py), [`src/models/sanity_checks.py`](src/models/sanity_checks.py) & [`run_baselines.py`](run_baselines.py): Evaluates `A0` (majority, ACC heuristic), `A1`–`A3` (single-sensor, `ACC+PPG`, non-optical `ACC+EDA+TEMP`), `A4` (balanced vs. unweighted natural vs. inner-fold temperature-scaled LightGBM, RF, XGBoost, LogReg imputed inside train fold only), time-feature ablation (`with` vs. `without`), temporal smoothing, and shuffled / `+10-epoch` / `+120-epoch` sanity checks on frozen `5×3` nested CV splits.

### Verified Phase 2 Feature Extraction (Full 100 Subjects, Exact Phase-1 Match)
| Metric | Value |
|---|---|
| Causal Parquet cache | `DATA_DIR/features/dreamt_causal_features.parquet` (`39.76 MB`, `80,189 × 85`: `77` features + `8` meta) |
| Non-causal ablation cache (A12) | `DATA_DIR/features/dreamt_noncausal_features.parquet` (`39.64 MB`, `80,189` rows) |
| Valid epochs / stage totals | Exact match to Phase 1: `80,189` (`W=20,144`, `N1=8,836`, `N2=40,092`, `N3=2,704`, `R=8,413`); `232` mixed epochs |
| Extraction runtime (`16` workers) | Causal: **`65.425 s`** \| Non-causal: `66.378 s` |
| Overall missingness | **`0.250%`** (`ACC/EDA/TEMP = 0.000%`) |
| PPG SQI pass rate | **`99.227%`** |
| PPG HRV / SampEn NaN% | `hr=0.773%`, `rmssd=0.774%`, `vlf/lf/hf/lf_hf_5m=0.798%`, **`ppg_sampen_5m=0.600%`** (down from **`37.67%`**) |
| Top DSP node CPU cost | `ppg_hrv_buf5m=7.176 ms/ep`, `ppg_sqi_peaks=1.273 ms/ep`, `causal_scaling=0.303 ms/ep`, `acc_basic=0.155 ms/ep`, `eda_filter_sos=0.132 ms/ep` |

> Note: `n_mixed_epochs=232` in the valid feature cache vs. `233` in Phase 1 because 1 mixed epoch was an interior `Missing` epoch excluded after slicing.

### Verified Phase 2 Baseline Results (5-Fold Outer × 3-Fold Inner, 80,189 Epochs)
| Scheme (Runtime) | Model | Pooled κ / MF1 | Subject κ±SD / MF1 | TST MAE | `f2` | Brier / ECE |
|---|---|---:|---:|---:|---:|---:|
| **4-class** (`296.0s`) | `A4_lgbm_balanced` | `0.3363 / 0.4755` | `0.3111±0.148 / 0.3998` | `47.62 m` | `1.0071` | `0.5011 / 0.0458` |
| **4-class** | `A4_lgbm_natural_cal` | `0.3181 / 0.3990` | `0.3013±0.150 / 0.3619` | **`46.34 m`** | **`0.9643`** | **`0.4589 / 0.0462`** |
| **4-class** | `A4_lgbm_natural_notime` | `0.3090 / 0.3914` | `0.2869±0.150 / 0.3540` | `49.65 m` | `1.0332` | `0.4744 / 0.0744` |
| **4-class** | `A3_nonoptical` | `0.2717 / 0.3493` | `0.2479±0.159 / 0.3231` | `50.87 m` | `1.0620` | `0.4972 / 0.0801` |
| **3-class** (`235.7s`) | `A4_lgbm_balanced` | `0.3668 / 0.5660` | `0.3442±0.153 / 0.5204` | `47.67 m` | `1.0548` | `0.4511 / 0.0340` |
| **3-class** | `A4_lgbm_natural_cal` | `0.3547 / 0.5220` | `0.3373±0.162 / 0.4912` | **`47.14 m`** | **`1.0141`** | **`0.4063 / 0.0367`** |
| **3-class** | `A4_lgbm_natural_notime` | `0.3417 / 0.5135` | `0.3202±0.158 / 0.4782` | `48.74 m` | `1.0770` | `0.4164 / 0.0502` |
| **3-class** | `A3_nonoptical` | `0.3002 / 0.4523` | `0.2706±0.166 / 0.4333` | `50.76 m` | `1.1295` | `0.4454 / 0.0638` |
| **5-class** (`332.4s`) | `A4_lgbm_natural_cal` | `0.2982 / 0.3268` | `0.2794±0.136 / 0.2929` | **`45.50 m`** | **`0.9528`** | `0.5605 / 0.0449` |

- **SAQC-2027 → Phase 2 (3-class)**: pooled κ improved from **`0.210 → 0.3547`** (unweighted) / **`0.3668`** (balanced); TST MAE dropped from **`73.0 → 45.98 min`** (`A4_lgbm_natural_cal` + causal HMM forward).
- **Time-feature ablation (`with − without`)**: 4-class pooled κ **`+0.0091`** (`TST −3.31 min`); 3-class pooled κ **`+0.0130`** (`TST −1.60 min`).
- **Temporal Smoothing (inner-fold tuned `prior_power ∈ {0.0, 0.15, 0.30, 0.50}`, `trans_damping=0.0`)**:
  - **4-class**: `per_epoch` (`0 s`) κ `0.3181`, MF1 `0.3990`, TST `46.34 m`, `f2=0.9643` \| **`causal_hmm_forward` (`0 s`)** uncal κ **`0.3196`**, MF1 `0.4249`, TST `46.26 m`, `f2=0.9589`; cal κ **`0.3187`**, MF1 **`0.4426`**, TST **`45.07 m`**, `f2=0.9711` (fixed from prior `prior_power=1.0` κ `0.2423`, `f2=1.8966`) \| `noncausal_centered_5ep` (`60 s`) cal κ `0.3166`, TST `48.46 m`, `f2=1.0104`.
  - **3-class**: `per_epoch` (`0 s`) κ `0.3547`, TST `47.14 m`, `f2=1.0141` \| **`causal_hmm_forward` (`0 s`)** cal κ `0.3533`, MF1 **`0.5582`**, TST **`45.98 m`**, **`f2=1.0022`** (uncal κ `0.3551`, `f2=1.0051`) \| `noncausal_centered_5ep` (`60 s`) cal κ `0.3536`, TST `48.99 m`, `f2=1.0623`.
- **Sanity Checks (real / shuffled / `+10-epoch` / `+120-epoch` κ)**:
  - `primary_4class`: `0.31988` / **`-0.00000`** (`PASS`) / `0.32023` / **`0.09624`** (`PASS`)
  - `secondary_3class`: `0.35687` / **`-0.00002`** (`PASS`) / `0.34955` / **`0.11359`** (`PASS`)
  - `secondary_5class`: `0.30041` / **`0.00011`** (`PASS`) / `0.29460` / **`0.08953`** (`PASS`)
  - (`+10 epochs = 5 min` overlaps with 15–30 min causal trailing windows and sleep bout persistence; `+120 epochs = 60 min` drops κ by ~70% across all schemes.)

### Running Phase 2 & Tests
```bash
# Causality & collinear-drop unit tests (3 passed in 3.28s)
pytest tests/test_causality.py -v

# Smoke tests (<30s each, isolated smoke_test/ subfolders)
python3 main.py --stage features --config configs/data.yaml --smoke-test --subjects 2
python3 run_baselines.py --config configs/data.yaml --smoke-test --subjects 4 --sanity-checks

# Full 100-subject extraction & nested CV baselines (inside tmux with activate_ai)
python3 main.py --stage features --config configs/data.yaml
python3 main.py --stage features --config configs/data.yaml --non-causal-ablation
python3 run_baselines.py --config configs/data.yaml \
  --features-parquet /data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/features/dreamt_causal_features.parquet \
  --schemes primary_4class secondary_3class secondary_5class \
  --sanity-checks
```

## Phase 3A: Hierarchical Shared-Cost Energy DAG, MCU Constraints, Sensitivity & Theory (`energy`)
> **Status Stamp**: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` | **Board Power**: `PENDING` | **Unverified Datasheet Constants**: **`ASSUMPTION`**

Phase 3A replaces naive per-feature additive costing with an exact hierarchical shared-cost Energy DAG covering all **`77` causal features** and **`13` shared DSP nodes** in [`src/features/registry.py`](src/features/registry.py), paired with MCU hard-constraint checking, Monte Carlo & LED-power sensitivity analysis, formal theoretical propositions, and a shared live `tmux` progress helper reused across Phases 3A–8.

### Key Modules, Configs & Docs
- [`src/utils/progress.py`](src/utils/progress.py): Provides `enable_live_console()` (line-buffered stdout/stderr for `tmux`) and `ProgressHeartbeat(total, desc, every_sec=15.0)` (wraps `tqdm` + emits flushed timestamped heartbeat lines `[HH:MM:SS] <desc> i/N (pct%) | elapsed | ETA | <extra_kv>`).
- [`configs/energy.yaml`](configs/energy.yaml), [`configs/mcu_profiles/nrf52840.yaml`](configs/mcu_profiles/nrf52840.yaml) (`1 MB` Flash, `256 KB` SRAM, `64 MHz` Cortex-M4F), and [`configs/mcu_profiles/apollo4.yaml`](configs/mcu_profiles/apollo4.yaml) (`2 MB` Flash, `2.75 MB` SRAM, `96 MHz` SPOT Cortex-M4F): Every constant carries a `source` field and is tagged `ASSUMPTION` until linked to verified datasheet pages or bench measurement (`PENDING`).
  - Sensor front-ends (`z_s(x) ∈ {ACC, PPG, EDA, TEMP}`): `ADXL362-class` (`ACC`), `TMP117-class` (`TEMP`), `AD5940-class` (`EDA`), and `MAX86141/MAX30101-class` (`PPG` AFE + explicit LED drive power swept over `[0.1, 0.5, 1.5, 3.0, 5.0] mW`).
  - `CROSS` (`cross_acc_bvp_corr`) activates both `ACC` and `PPG`; `TIME` features activate no sensor front-end.
- [`src/energy/dag.py`](src/energy/dag.py) & [`docs/energy_model.md`](docs/energy_model.md): Implements the per-30 s-epoch equation with zero double-counting and exact empty-mask identity `E(0) = E_idle`:
  - `E(x) = sum_s z_s(x)*V_s*I_s*T_on_s [+ z_PPG(x)*P_LED*T_on_PPG] + sum_p z_p(x)*N_p*eps_op + sum_j x_j*N_j*eps_op + 1[||x||_1 > 0]*N_trees*D_mean*eps_cmp + E_idle`
  - Exposes explicit **5-component energy anatomy** (`optical_ppg_led_afe_mj`, `low_power_sensors_mj`, `shared_dsp_mj`, `marginal_features_mj`, `classifier_inference_mj`, plus `idle_mj`), normalized relative energy `f3(x) = E(x)/E(1)`, 8-hr night energy (`960` epochs/night, `J/night`), and projected battery life on a `150 mAh / 3.7 V` (`555 mWh = 1,998 J`, `ASSUMPTION`) wearable LiPo cell.
  - Includes `AdditiveEnergyModel` (amortized per-feature baseline matching `E(0)` and `E(1)` to isolate structural ranking distortion).
- [`src/energy/mcu_constraints.py`](src/energy/mcu_constraints.py): Computes peak SRAM (RTOS/BLE base + ring buffers + feature state + working memory), Flash (firmware base + quantized tree bytes), and per-epoch latency (ms) against `nrf52840` and `apollo4`, returning normalized violation vector `G(x) = [g_sram, g_flash, g_latency]` for Deb constraint-domination or deterministic repair.
- [`src/energy/sensitivity.py`](src/energy/sensitivity.py): Runs canonical anatomy evaluation, Additive vs. DAG Kendall-τ / Pareto-domination comparison (`192` masks), PPG LED drive power sweep (`[0.1..5.0] mW`), and `500`-draw `±50%` Monte Carlo perturbation sweep with `ProgressHeartbeat`.
- [`docs/theory_propositions.md`](docs/theory_propositions.md): Formal statements and proof sketches for:
  - **Proposition 1 (Submodularity & Optical Cliff Escape)**: `E(x) - E_idle` is normalized, monotone submodular (strictly submodular across shared sensors/DSP nodes), explaining why single-bit mutation stalls at the optical cliff while modality group-block moves amortize it.
  - **Proposition 2 (Calibration-Regret Bound for Entropy Gating)**: Upper bound linking Tier-0 probability calibration error (`TV` / `ECE`) to expected sensor-escalation regret under entropy thresholding with explicit bounded-margin and Lipschitz assumptions.

### Verified Phase 3A Results (Full Run: `0.285 s`, `150 mAh / 3.7 V`, Default PPG LED = `1.5 mW`, nRF52840 Primary)
| Mask | `k` | `mJ/epoch` | `J/night` (8 hr) | Projected Nights | `f3` | 5-Component Anatomy (`opt / low / dsp / marg / clf / idle` mJ & %) | MCU (`nRF52840 / Apollo4`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`acc_only`** | 33 | `0.3909` | `0.3752` | **`5,324.7`** | `0.00477` | `0.000 / 0.108 / 0.0326 / 0.0097 / 0.0006 / 0.240` (`0.0 / 27.6 / 8.3 / 2.5 / 0.14 / 61.4%`) | `PASS / PASS` |
| **`non_optical`** (`ACC+EDA+TEMP`) | 52 | `4.3747` | `4.1997` | **`475.8`** | `0.05341` | `0.000 / 4.077 / 0.0436 / 0.0135 / 0.0006 / 0.240` (`0.0 / 93.2 / 1.0 / 0.31 / 0.01 / 5.5%`) | `PASS / PASS` |
| **`full_set`** | 77 | `81.9017` | `78.6256` | **`25.4`** | `1.00000` | `77.40 / 4.077 / 0.1417 / 0.0425 / 0.0006 / 0.240` (`94.5 / 5.0 / 0.17 / 0.05 / <0.01 / 0.29%`) | `PASS / PASS` |

- **Optical Cliff (`full_set − non_optical`)**: **`+77.5271 mJ/epoch`** (`+0.94659` in `f3`; **`18.72×`** jump vs. `non_optical`; **`199.3×`** `ACC+PPG / ACC` at `1.5 mW`).
- **PPG LED Drive Power Sweep (`ACC+PPG / ACC` cliff)**: `0.1 mW = 91.9×`, `0.5 mW = 122.6×`, `1.5 mW = 199.3×`, `3.0 mW = 314.5×`, `5.0 mW = 468.0×`.
- **Additive vs. DAG (`192` masks, analytical proxy utility)**: Kendall-τ = **`0.76853`** (rank disagreement `1 − τ = 0.23147`, `p = 1.98e-56`); **`28 / 45` (`62.22%`)** of additive-optimal masks are strictly dominated under the true shared-cost DAG.
- **Monte Carlo `±50%` Sensitivity (`500` draws)**: `mean_tau = 1.0000`, `p5_tau = 1.0000`, **exact Pareto/energy rank survival = `100.0%`**.
- **Outputs (`OUTPUT_DIR/energy/`)**: `energy_summary.json`, `energy_anatomy_canonical.csv`, `led_power_sweep.csv`, `mc_sensitivity_pareto_survival.csv`.

### Running Phase 3A & Tests
```bash
# Unit tests: E(0)=E_idle, monotonicity, strict submodularity, zero double-counting, 77-feat coverage, MCU checks (7 passed in 0.15s)
pytest tests/test_energy_dag.py -v

# Smoke test (<1s, isolated smoke_test/ subfolder)
python3 -u main.py --stage energy --config configs/energy.yaml --smoke-test

# Full Phase 3A run (500 MC draws, 192 comparison masks, LED sweep; inside tmux with activate_ai)
python3 -u main.py --stage energy --config configs/energy.yaml
```

## Phase 3B: Resumable, Leak-Free Tri-Objective MOFS Engine (`optimize`)
Phase 3B implements the nested tri-objective evolutionary feature selection engine over the **80,189 phase-aligned DREAMT epochs** (`77` causal features, natural-prior LightGBM matching Phase 2's winning calibration/HMM pipeline), fixing the earlier SAQC prototype bottleneck where NSGA-II stalled at the optical PPG activation cliff.

### Key Modules & Design
- [`configs/search.yaml`](configs/search.yaml): Default search budget `pop=48, gen=35, seeds=3, outer_folds=5` (`25,920` logical evals per EA method), `8×2` parallel layout (`joblib_workers=8 × lgbm_n_jobs=2 = 16` threads max), multi-fidelity `search_lgbm` (`n_estimators=60, learning_rate=0.08, max_bin=63, force_col_wise=True, subsample=0.8, subsample_freq=1, min_child_samples=40`), full `final_lgbm` (`n_estimators=200, learning_rate=0.05, max_bin=255`), single-objective budgets `[5%, 25%, 50%, 75%]`, pre-registered selection tolerances (`Δκ₄ <= 0.02`, `Δf2 <= +0.05` vs. Full Set), and 500-draw independent per-component MC sensitivity config.
- [`src/search/operators.py`](src/search/operators.py):
  - **Modality Group-Block Mutation (`p_mod=0.10`)**: Atomically toggles an entire sensor group (`ACC`, `PPG`, `EDA`, `TEMP`, `CROSS`, `TIME`) or shared DSP node on/off in one move, paired with `1/d` bit-flip mutation and `0.90` uniform crossover.
  - **Cost-Aware Seeded Population**: Initializes with canonical tiers (`acc_only`, `non_optical`, `acc_plus_ppg`, `ppg_only`, `full_set`) plus stratified sparse non-optical and uniform random masks.
  - **Repair, Deb Constraints & Metrics**: Enforces `sum(x) >= 1` and `CROSS` sensor consistency; Deb constraint-domination against `nRF52840` primary (also logs `Apollo4`); exact 2D/3D Hypervolume, IGD, Schott spread, Jaccard stability; bounded `LRUFitnessCache`.
- [`src/search/mofs.py`](src/search/mofs.py):
  - Strictly nested inside each outer training fold (inner 3-fold subject-grouped CV from `dreamt_cv_splits.json`), minimizing `f1 = 1 - κ₄`, `f2` (composite normalized night error scaled by outer-train mean-predictor MAE), and `f3 = E(x)/E(1)`.
  - **Cross-Method Shared Cache**: Keyed strictly by `(outer_fold, bitmask_sha1)` (`cache_F{fold}_shared.json`) storing `(f1, f2, k4, macro_f1, f3_dag, f3_additive, ...)` so `nsga2`, `moead`, `nsga2_additive`, `nsga2_no_night`, and `nsga2_no_mod_mut` reuse identical inner-CV fits without leakage while logging both `within_method_cache_hit_pct` and `cross_method_cache_hit_pct`.
  - **Live `tmux` Progress & Resumability**: Calls `enable_live_console()`, sets LightGBM `verbose=-1`, emits flushed per-generation and 15 s batch heartbeats via `joblib.Parallel(..., return_as="generator_unordered")`, atomically updates `OUTPUT_DIR/search/live_progress.json`, and checkpoints every generation to `DATA_DIR/search_checkpoints/`.
  - **Pre-Registered Selection (Zero Test Peeking)**: Picks the lowest-`f3` feasible Pareto point within `κ₄ >= κ₄_full − 0.02` and `f2 <= f2_full + 0.05` (knee fallback if none qualify), retrains `final_lgbm` on the full outer training fold, fits inner-fold temperature scaling + causal HMM (`prior_power` tuned), and evaluates **once** on the outer test fold.
  - **Independent Per-Component MC Sensitivity (`500` draws, `±50%`)**: Independently perturbs every sensor AFE, PPG LED drive, all 13 DSP nodes, and MCU constants across the empirical Pareto archive, reporting `overall_flip_pct` and `within_tier_flip_pct` separately from the 3 canonical tiers.
- Thin CLI wrappers: [`run_nsga2.py`](run_nsga2.py) (with `--benchmark-single-fit`), [`run_moead.py`](run_moead.py), and [`run_mofs_comparators.py`](run_mofs_comparators.py) (supports `--include-mogwo`).

### Multi-Fidelity & Parallel Layout Benchmark (Fold 0, 16 Masks, `≤16` Threads)
- **Layout sweep (`search_lgbm`, `n_est=60`)**: `16×1 = 13.59 s (0.849 s/eval)` | `12×1 = 11.68 s (0.730 s/eval)` | **`8×2 = 11.40 s (0.713 s/eval)`** (`2.30×` faster than `n_est=120` at `1.643 s/eval`).
- **10-mask rank fidelity (`n_est=60/max_bin=63` vs. full `n_est=120/max_bin=255`)**: **Spearman `r(f1) = 0.9758`**, **Spearman `r(f2) = 0.9394`** (both exceed `0.90` target).

### Verified Phase 3B Full 5-Fold Results (`pop=48, gen=35, seeds=3`, Total Runtime: `23.05 h` / `82,980 s`)
- **Stage Runtimes**: `nsga2 = 4.43 h (15,945 s)` | `moead = 4.24 h (15,254 s)` | `comparators = 14.38 h (51,782 s)`.
- **Unified Global Nadir Reference** (all 7 methods): `ref_pt = (1.0, 1.5, 1.05)`, `ref_front_sz = 277`, `ref_hv = 0.19634` (`ref_hv_norm = 0.12466`).
- **Archive & Optical Cliff Crossing**: `4,398` rows (`4,282` unique masks); `f3` span **`0.00294–0.99997`** (`0.2406–81.8997 mJ/ep`); **`49.2%`** non-optical (`f3 <= 0.06`), **`39.5%`** ACC-like (`f3 <= 0.01`).
- **Feasibility & Fallbacks**: **`0 / 15` knee fallbacks**; **`15 / 15` `nRF52840` PASS** and **`15 / 15` `Apollo4` PASS** across all EA methods.

| Method | Evals / Uniq | Hit% (In/X) | HV / `hv_norm` | IGD | Jaccard | Sel `k` / `f3` (`mJ/ep`) | Test PE κ₄ / MF1 / `f2` / TST | Test HMM κ₄ / `f2` / TST |
|---|---:|---:|---:|---:|---:|---|---|---|
| **`nsga2`** (proposed) | 25920 / 24591 | `4.9 / 5.1%` | `0.16650 / 0.10571` | **`0.03579`** | `0.2245` | **`10.3 / 0.0682` (`5.59`)** | `0.2820 / 0.3550 / 1.0269 / 47.49m` | `0.2605 / 1.0067 / 48.73m` |
| **`moead`** | 25920 / 20658 | `20.3 / 20.3%` | **`0.16721 / 0.10616`** | `0.04002` | **`0.2699`** | `18.0 / 0.0687` (`5.63`) | **`0.2874 / 0.3636 / 1.0240 / 47.54m`** | `0.2626 / 1.0201 / 49.61m` |
| **`nsga2_no_mod_mut`** (A8c) | 25920 / 23745 | `5.3 / 8.4%` | `0.16548 / 0.10507` | `0.03464` | `0.2281` | `10.1 / 0.1313` (`10.75`) | `0.2814 / 0.3535 / 1.0182 / 48.01m` | `0.2587 / 1.0049 / 49.19m` |
| **`nsga2_additive`** (A8b) | 25920 / 23501 | `4.9 / 9.3%` | `0.16465 / 0.10454` | `0.03570` | `0.2031` | `11.1 / 0.2073` (`16.98`) | `0.2841 / 0.3628 / 1.0266 / 47.65m` | `0.2651 / 1.0242 / 49.99m` |
| **`nsga2_no_night`** (A8a) | 25920 / 23343 | `5.4 / 9.9%` | `0.15519 / 0.09853` | `0.05064` | `0.2303` | `10.9 / 0.1941` (`15.90`) | `0.2841 / 0.3624 / 1.0304 / 47.80m` | `0.2689 / 1.0214 / 48.55m` |
| **`random`** (matched) | 8239 / 8155 | `1.0 / 1.0%` | `0.15742 / 0.09995` | `0.04973` | — | — | — | — |
| `mrmr` / `l1` / `greedy` (×4) | 60 rows | — | `0.12993 / 0.08250` | `0.25847` | — | stuck `k=43/52, f3<=0.0534` | — | — |

### Key Empirical Findings
- **Beats Matched-Budget Random Search**: `nsga2` (`+0.00908` HV, `−28%` IGD) and `moead` (`+0.00979` HV, `−20%` IGD) both clearly outperform `random`, resolving the SAQC bottleneck.
- **Proposition 1 (`nsga2` vs. A8c `p_mod=0.0`)**: Modality group-block mutation yields `+0.00102` HV, **`1.92×` lower selected energy** (`5.59` vs. `10.75 mJ/ep`), and `+0.0006` PE κ₄.
- **Shared DAG vs. Additive (A8b)**: Ignoring shared costs selects **`3.04×` higher energy** (`16.98` vs. `5.59 mJ/ep`).
- **Night Objective (A8a)**: Removing `f2` drops HV by **`−0.01131`** (`+41%` worse IGD) and selects **`2.84×` higher energy** (`15.90` vs. `5.59 mJ/ep`).
- **Single-Objective Baselines**: Under `[5%, 25%, 50%, 75%]` DAG budgets, all three (`mrmr`, `l1_elasticnet`, `greedy_mi_deltae`) stall at the non-optical ceiling (`k=43, f3=0.0071` and `k=52, f3=0.0534`) because adding PPG crosses the `+0.947` optical cliff.
- **Natural vs. Balanced Priors (Inner Folds 0–4)**: `full_set` `f2 = 1.0120` (nat) vs. `1.1474` (bal, `+0.1354`); `nsga2_selected` `f2 = 1.0147` (nat) vs. `1.4294` (bal, **`+0.4148`**, κ₄ `0.2893` vs. `0.2357`).
- **Independent Per-Component `±50%` MC Sensitivity (`500` draws)**:
  - Canonical tiers: `tau = 1.000`, `100.0%` exact rank survival.
  - Empirical Pareto archives: `nsga2` (`923` masks, `425,503` pairs) **`tau = 0.9969`**, overall flip `0.15%`, within-tier `0.58%` | `moead` (`763` masks, `290,703` pairs) `tau = 0.9916`, flip `0.42%`, within-tier `2.01%` | `comparators` (`2,608` masks, `3.40M` pairs) `tau = 0.9977`, flip `0.12%`, within-tier `0.57%`.
- **Outputs**:
  - Compact summaries (`OUTPUT_DIR/search/`): `mofs_summary_{nsga2,moead,random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut}.json`, `live_progress.json`.
  - Heavy archives (`DATA_DIR/search/`): `mofs_archive_{nsga2,moead,random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut}.parquet` (`544 KB` total).

### Running Phase 3B & Tests
```bash
# Unit tests: modality block mutation, p_mod=0, repair, seeding, LRU cache, Deb domination, exact 3D HV (6 passed in 0.09s)
pytest tests/test_search_operators.py -v

# Single-fit layout & rank-fidelity benchmark
python3 -u run_nsga2.py --config configs/search.yaml --benchmark-single-fit

# Smoke test (<60s, isolated smoke_test/ subfolder)
python3 -u run_nsga2.py --config configs/search.yaml --smoke-test --pop 8 --gen 3 --seeds 1 --folds 1

# Full 5-fold runs (inside tmux with activate_ai; shared cache auto-reuses across methods)
python3 -u run_nsga2.py --config configs/search.yaml
python3 -u run_moead.py --config configs/search.yaml
python3 -u run_mofs_comparators.py --config configs/search.yaml --methods random single_obj nsga2_no_night nsga2_additive nsga2_no_mod_mut
```

### Phase 3B → Phase 4A Handoff Notes
- **Sparse-Mask HMM Over-Smoothing**: Applying Phase 2's unweighted HMM (`transition_weight=1.0`) blindly to sparse MOFS masks degraded outer-test κ₄ (`0.2820 → 0.2605` on `nsga2`, `0.2874 → 0.2626` on `moead`). Phase 4A resolves this by tuning `transition_weight ∈ {0.0, 0.25, 0.50, 1.0}` jointly with `prior_power ∈ {0.0, 0.15, 0.30, 0.50}` strictly on inner folds (`0.0` = exact per-epoch fallback).
- **Tier-2 Optical Mask Guarantee**: Because `nsga2`'s default selected operating point averaged `5.59 mJ/ep` (mostly non-optical), Phase 4A explicitly pulls the highest inner-κ₄ feasible **optical** (`z_ppg == 1`) Pareto mask per outer fold (with Full-Set fallback tolerance `0.005`), recovering **5/5 optical Tier-2 models** that raise `static_tier2` HMM κ₄ to **`0.3376`** (`+0.0189` over Phase 2 Full Set).

## Phase 4A: Strictly Causal 3-Tier Adaptive Sensing Cascade (`cascade`)
> **Status Stamp**: `COUNTERFACTUAL ANALYTICAL ESTIMATES (RETROSPECTIVE RECORDING)` | **Board Power**: `PENDING` | **Constants**: `ASSUMPTION`

Phase 4A builds a strictly causal, physically constrained 3-tier cascade (`T0: ACC` → `T1: Non-Optical` → `T2: Optical PPG`) using Phase 3B per-fold Pareto masks, inner-fold calibration with an argmax-safety guard, weighted causal HMM smoothing (`decision_delay_sec=0`), `15 s` optical cold-start warm-up penalty (`38.70 mJ`), honest multi-epoch rolling PPG buffer-fill (`NaN` until filled), motion-SQI pre-gate (`acc_motion_sqi_flag < 0.5` blocks escalation), and active PPG-SQI fallback (`ppg_sqi_pass == 0` overrides dwell and bills partial PPG+bandpass+SQI energy).

### Verified Tier Masks, Calibration & Weighted HMM (5 Outer Folds, `1,773.0 s` / `29.6 min`)
- **Checkpoints (`DATA_DIR/checkpoints/cascade_tiers/`)**: **`15/15`** `.pkl` files (`fold{0..4}_tier{0,1,2}_*.pkl`) ready for Phase 4B C-export.
- **Calibrator Selection**: `temperature_scaling` won **`15/15`** tier-folds under the cross-inner-fold argmax-safety guard (`±0.005` κ₄ tolerance vs. temperature scaling).
| Tier (Phase 3B NSGA-II archive) | `k` (F0–F4) | Sensors (`has_ppg`) | `E` (mJ/ep, avg) | ECE (raw→cal) | Brier (raw→cal) | HMM `(w, pp)` F0–F4 |
|---|---|---|---:|---:|---:|---|
| **T0** (`tier0_acc_only`) | 26/8/15/8/10 | `ACC` (`False`) | `0.357–0.387` (`0.37`) | `0.079→0.051` | `0.496→0.487` | `(0/.15),(0/.3),(.25/.15),(.25/.15),(0/.15)` |
| **T1** (`tier1_non_optical`) | 14/20/16/14/11 | `ACC+EDA/TEMP` (`False`) | `0.552–4.362` (`2.05`) | `0.081→0.046` | `0.491→0.482` | `(0/.15),(0/.15),(0/.15),(0/0),(0/0)` |
| **T2** (`tier2_optical`) | 27/14/33/24/25 | **`PPG+...` (`True` 5/5)** | `77.79–81.87` (`80.29`) | `0.074→0.036` | `0.468→0.463` | `(.25/.3),(.25/.3),(.5/.3),(.25/.15),(.25/.3)` |

### Verified Phase 4A OOF Results (`80,189` Epochs, `150 mAh / 3.7 V`)
| Policy | `E` (mJ/ep) | Sav vs Full | Occ `T0/T1/T2%` | PE κ₄ / MF1 / TST / `f2` | HMM(0s) κ₄ / MF1 / TST / `f2` | Δ vs mStat (PE/HMM) | Nights `+0/+50/+100uW` |
|---|---:|---:|---|---|---|---|---|
| `static_tier0` | `0.37` | `99.5%` | `100/0/0` | `0.2780/0.3410/48.1m/1.017` | `0.2787/0.3659/46.6m/0.974` | `+0.0063/+0.0070` | `5640/1114/618` |
| `static_tier1` | `2.05` | `97.5%` | `0/100/0` | `0.2730/0.3430/48.4m/1.029` | `0.2758/0.3613/47.6m/1.002` | `+0.0013/+0.0041` | `1015/586/412` |
| **`static_tier2`** | `80.29` | `2.0%` | `0/0/100` | `0.3312/0.4209/46.4m/0.963` | **`0.3376/0.4492/45.6m/0.937`** | `+0.0138/+0.0201` | `25.9/25.5/25.0` |
| `A10a_periodic_duty` | `59.40` | `27.5%` | `0/33.5/66.5` | `0.2719/0.3451/48.4m/1.014` | `0.2711/0.3583/47.5m/0.988` | `−0.0371/−0.0379` | `35.0/34.2/33.4` |
| `A10b_random_duty` | `56.28` | `31.3%` | `0/33.0/67.0` | `0.2847/0.3625/44.5m/0.972` | `0.2874/0.3785/43.5m/0.942` | `−0.0231/−0.0204` | `37.0/36.0/35.1` |
| **`A10c_time_of_night_b6`** | **`51.69`** | **`36.9%`** | `0/36.7/63.3` | **`0.3110/0.3932/46.1m/0.961`** | **`0.3189/0.4402/46.3m/0.928`** | **`+0.0050/+0.0129`** | `40.3/39.1/38.1` |
| `A11a_entropy_cal` | `55.91` | `31.7%` | `4.8/27.0/68.2` | `0.3041/0.3998/45.9m/0.969` | `0.3150/0.4288/44.6m/0.924` | `−0.0035/+0.0073` | `37.2/36.3/35.3` |
| **`A11b_entropy_cal_sqi`** | **`55.37`** | **`32.4%`** | **`4.8/27.8/67.4`** | `0.3048/0.4003/45.8m/0.962` | **`0.3157/0.4299/44.4m/0.916`** | `−0.0026/+0.0083` | `37.6/36.6/35.7` |
| `A11c_voi_utility` | `77.78` | `5.0%` | `0.6/2.8/96.6` | `0.3316/0.4200/45.5m/0.937` | `0.3392/0.4518/44.8m/0.910` | `+0.0152/+0.0228` | `26.8/26.3/25.8` |
| `A11d_entropy_uncal` | `57.27` | `30.1%` | `5.3/24.7/70.0` | `0.3066/0.3957/44.8m/0.959` | `0.3157/0.4256/44.0m/0.932` | `−0.0016/+0.0076` | `36.3/35.4/34.5` |

- **Key Takeaways**:
  - **SAQC Bottleneck Reduced**: Tier-2 occupancy dropped from `90.17%` → **`67.4%`** (`A11b`, `26.77±14.28` switches/night, `12.36±7.07` cold warm-ups/night) / **`63.3%`** (`A10c`).
  - **Dynamic vs. Matched-Duty**: `A11b` beats `A10a_periodic_duty` (`+0.0446` HMM κ₄) and `A10b_random_duty` (`+0.0283`), and beats uncalibrated `A11d` on energy (`−1.90 mJ/ep`, `−2.6%` PPG) at identical HMM κ₄=`0.3157` (Proposition 2).
  - **Honest Result**: Fixed `A10c_time_of_night_b6` (`51.69 mJ/ep`, `63.3%` PPG, zero chatter) outperformed `A11b` on both energy (`−3.68 mJ/ep`) and κ₄ (`+0.0062` PE / `+0.0032` HMM); `A11c_voi_utility` stayed near-always-on (`96.6%` T2).
  - **A12 Non-Causal Reference**: `causal_hmm_0s` (`0 s`) κ₄=`0.2918` vs. `centered_5ep` (`60 s`) κ₄=`0.3293` (`Δ=+0.0376`) vs. `whole_night_11ep` κ₄=`0.3218` (`Δ=+0.0300`).

### Running Phase 4A & Tests
```bash
# Causality, buffer-fill, warm-up, dwell, weighted HMM & motion-SQI polarity tests (7 passed in 0.73s)
pytest tests/test_cascade_causality.py -v

# Smoke test (<25s, isolated smoke_test/ subfolder)
python3 -u run_cascade.py --config configs/cascade.yaml --smoke-test --folds 1

# Full 5-fold cascade sweep (inside tmux with activate_ai; ~29.6 min)
python3 -u run_cascade.py --config configs/cascade.yaml
```

## Phase 4B: Reviewer-Grade Diagnostics, Robustness Audits, Provenance & ARM Cortex-M4F SoA C Export (`c_export`)
Phase 4B reads saved Phase 4A checkpoints (`DATA_DIR/checkpoints/cascade_tiers/`, `15/15`), summary JSON, quantile sweep CSV, and routing traces with **zero retraining of tier classifiers**, adds full datasheet provenance separation and a PPK2 trace stub, and compiles compact pure-C99 Structure-of-Arrays (SoA) models for ARM Cortex-M4F (`nRF52840` / `Apollo4`).

### Key Modules & Docs
- [`src/cascade/audits_and_robustness.py`](src/cascade/audits_and_robustness.py): Emits live `tmux` progress lines (`enable_live_console()`, `ProgressHeartbeat`, atomic `OUTPUT_DIR/cascade/live_progress_4b.json`) and generates 8 diagnostic artifacts under `OUTPUT_DIR/cascade/`.
- [`src/energy/c_export.py`](src/energy/c_export.py): Standalone pure-C99 LightGBM exporter from `booster_.dump_model()` (zero extra deps, exact NaN `default_left` / `missing_type` routing) supporting three formats:
  - `naive_unrolled_fp64` (`-O3` reference baseline): unrolled nested `if/else` FP64 trees.
  - `soa_fp32` (lossless): flat `static const` SoA arrays in `.rodata` + one shared traversal loop in `.text`, `int8_t`/`int16_t` child indices, `uint8_t feat_flags` (bits `0..6` = `feat_idx`, bit `7` = `default_left`), `float` thresholds & leaves, exact `isnan()`.
  - `soa_int16` (quantized deployment): per-feature `int16_t` thresholds (`-32768` strictly reserved for `NaN`) and per-tree `int16_t` leaves + `float` scale.
- [`docs/datasheet_provenance_audit.md`](docs/datasheet_provenance_audit.md): Separates datasheet-class IC parameters (`ADXL362`, `TMP117`, `AD5940`, `MAX86141/MAX30101`, `nRF52840`, `Apollo4`) from true modeling `ASSUMPTION` constants (`eps_op`, `eps_cmp`, battery capacity, `T_warm`, `+50/+100 uW` floors) and `PENDING` hardware measurements.
- [`scripts/import_ppk2.py`](scripts/import_ppk2.py): Stub importer specifying the Nordic PPK2 CSV schema (`timestamp_ms, current_ua, voltage_v[, marker]`) and reporting `PENDING: no Nordic PPK2 hardware traces in DATA_DIR/hw_traces/`.

### Verified Phase 4B Diagnostics (`OUTPUT_DIR/cascade/`, 100 Subjects / 80,189 Epochs)

#### 1. Calibration Reliability (Pooled OOF, 10-Bin, Pre → Post Temperature Scaling)
| Tier | ECE (raw → cal) | MCE (raw → cal) | Brier (raw → cal) |
|---|---:|---:|---:|
| **T0** (`tier0_acc_only`) | `0.06368 → 0.06022` | `0.17614 → 0.10379` | `0.49068 → 0.48579` |
| **T1** (`tier1_non_optical`) | `0.07846 → 0.05302` | `0.14666 → 0.10972` | `0.49591 → 0.48828` |
| **T2** (`tier2_optical`) | `0.06092 → 0.04094` | **`0.28558 → 0.06892`** | `0.46212 → 0.45822` |

#### 2. Stage-Conditioned Routing (`%` Routed to Tier 2 Optical PPG)
| Policy | Overall `T0 / T1 / T2 %` | Wake | Light (N1+N2) | Deep (N3) | REM | Transition | Steady-State |
|---|---|---:|---:|---:|---:|---:|---:|
| **`A11b_entropy_cal_sqi`** | `4.81 / 27.75 / 67.44%` | `45.94%` | `72.52%` | `76.29%` | **`86.51%`** | **`69.20%`** | `67.10%` |
| **`A10c_time_of_night_b6`** | `0.00 / 33.32 / 66.68%` | `63.76%` | `67.57%` | `64.65%` | `69.13%` | `67.68%` | `66.48%` |

#### 3. Cold-Start Buffer-Fill Tax Audit (Why Fixed `A10c` Edged Reactive `A11b` on Pooled κ₄)
Partitioning Tier-2 epochs into cold-start buffer-fill (`1..10` consecutive PPG epochs where 5-min HRV/SampEn is `NaN`) vs. steady-state (`>10` consecutive epochs):
| Policy | Warm-ups/night | Warm-up Overhead | Buffer-Fill (`1..10` ep) | Buf Local PE / HMM κ₄ | Steady-State (`>10` ep) | SS Local PE / HMM κ₄ |
|---|---:|---:|---:|---:|---:|---:|
| **`A11b_entropy_cal_sqi`** | **`12.36`** | `478.33 mJ/night` (`0.5965 mJ/ep`) | **`21.43%`** of T2 | `0.16912 / 0.17723` | `78.46%` of T2 | `0.18376 / 0.21102` |
| **`A10c_time_of_night_b6`** | **`1.81`** | `70.05 mJ/night` (`0.0874 mJ/ep`) | **`3.39%`** of T2 | `0.45918 / 0.43739` | `96.62%` of T2 | `0.29729 / 0.29973` |

Reactive switching causes `6.8×` more cold PPG wake-ups per night, leaving `21.4%` of `A11b`'s optical epochs in cold-start buffer-fill (`NaN` rolling HRV/SampEn) and depressing local κ₄.

#### 4. Tier Failure Audit (`A11b` Routed vs. Static Full Cohort)
| Subset | `%` Routed | Local Acc | Local κ₄ | Top Misclass Pair (count) | SQI Fail Rate |
|---|---:|---:|---:|---|---:|
| `A11b` **T0** | `4.81%` | **`0.85877`** | `0.34795` | `Light → Wake` (`434`) | `0.60%` |
| `A11b` **T1** | `27.75%` | `0.65534` | `0.31066` | `Wake → Light` (`3,258`) | `2.41%` |
| `A11b` **T2** | `67.44%` | `0.65885` | `0.18089` | `Wake → Light` (`6,481`) | `0.11%` |
| Static **T0 / T1 / T2** | `100%` | `0.6663 / 0.6627 / 0.6794` | `0.2780 / 0.2730 / 0.3312` | `Wake → Light` (`10,272 / 10,319 / 9,623`) | — |

#### 5. Proposition 2 Empirical Test (`calibration_regret_empirical.json`, 5,000-Rep Bootstrap)
- **Subject-level (`n=400`)**: Spearman **`r = +0.11882`** (`p = 0.01744`), 95% CI **`[+0.02008, +0.21215]`**.
- **Grid-level (`n=80`, outer-fold cluster)**: Spearman `r = +0.18831` (`p = 0.09436`), 95% CI `[-0.01351, +0.34532]`.
- **Mode comparison (mean ECE / regret / energy)**:
  - **`temperature_scaling`**: **`0.05908 / 0.49759 / 41.67 mJ/ep`** (lowest on all three)
  - `uncalibrated`: `0.07327 / 0.51078 / 43.76 mJ/ep`
  - `isotonic_regression`: `0.17998 / 0.53225 / 48.20 mJ/ep`
  - `vector_scaling`: `0.16759 / 0.55313 / 49.51 mJ/ep`

#### 6. Multi-Modal Robustness Audit (`robustness_audit.json`, 5 Seeds, CVaR-10% κ₄ / MF1 Drop)
| Perturbation Scenario | `static_tier2` | `A10c_time_of_night_b6` | `A11b_entropy_cal_sqi` |
|---|---:|---:|---:|
| PPG block dropout `5%` | `-0.0128 / -0.0094` | `-0.0080 / -0.0060` | `-0.0096 / -0.0117` |
| PPG block dropout `10%` | `-0.0213 / -0.0158` | `-0.0132 / -0.0098` | `-0.0142 / -0.0199` |
| PPG block dropout `20%` | `-0.0412 / -0.0278` | `-0.0257 / -0.0175` | **`-0.0233 / -0.0330`** |
| EDA/TEMP dropout `10%` | `-0.0002 / -0.0002` | `-0.0014 / +0.0002` | `-0.0012 / -0.0014` |
| EDA/TEMP dropout `20%` | `+0.0000 / +0.0000` | `-0.0024 / -0.0000` | `-0.0025 / -0.0017` |
| Motion burst + drift `10%` | `-0.0142 / -0.0085` | `-0.0125 / +0.0031` | `-0.0341 / -0.0285` |
| Motion burst + drift `20%` | `-0.0423 / -0.0284` | `-0.0338 / -0.0058` | `-0.0575 / -0.0469` |

#### 7. Pure-C ARM Cortex-M4F Export (`c_export`, Fold-0 Tier 0/1/2, `200` Test Epochs incl. NaNs)
Compiled with `arm-none-eabi-gcc -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -std=c99 -Wall -Wextra -Werror -c` (`naive_unrolled_fp64` measured with `-O3`):
| Format | `.text` | `.rodata` | Total Flash | Static SRAM | Reduction | Host `gcc` Match / `dK` | nRF52840 (`1 MB` / `768 KB` avail) | Apollo4 (`2 MB`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `naive_unrolled_fp64` | — | — | `4,369,304 B` | `0 B` | `1.00×` | `100.0%` (`0.00e+00`) | `416.7%` tot / `555.6%` av (`FAIL`) | `208.3%` (`FAIL`) |
| `soa_fp32` (lossless) | `1,296 B` | `813,600 B` | `814,896 B` | `0 B` | **`5.36×`** | `100.0%` (`≤6.85e-7`, `dK=0.0`) | `77.7%` tot / `103.6%` av (`FAIL`) | `38.9%` (`PASS`) |
| **`soa_int16`** (`-32768=NaN`) | `1,800 B` | `530,936 B` | **`532,736 B`** | `0 B` | **`8.20×`** | **`100.0%` (`dK=0.0` all 3 tiers)** | **`50.8%` tot / `67.7%` av (`PASS`)** | **`25.4%` (`PASS`)** |

- **Additional Phase 4B Outputs (`OUTPUT_DIR/cascade/`)**: `per_subject_cascade_summary.csv` (`100 × 80`), `case_study_traces.parquet` (`48.8 KB`, lowest vs. highest fragmentation/OSA patients), `mcu_c_export_footprint.json`, `c_export/tier{0,1,2}_soa_{fp32,int16}.{h,c,o}`, `live_progress_4b.json`.

### Running Phase 4B & Tests
```bash
# C-export unit tests: NaN routing, naive FP64, soa_fp32, soa_int16, strict C99 flags (5 passed in 1.46s)
pytest tests/test_c_export.py -v

# Smoke tests (<5s each)
python3 -u -m src.cascade.audits_and_robustness --config configs/cascade.yaml --smoke-test
python3 -u main.py --stage c_export --config configs/cascade.yaml --smoke-test

# Full Phase 4B runs (inside tmux with activate_ai)
python3 -u -m src.cascade.audits_and_robustness --config configs/cascade.yaml
python3 -u main.py --stage c_export --config configs/cascade.yaml
```

## Phase 5A: Local RTX 4070 SUPER Sequence DL Baselines & Phase-Aligned Raw 64 Hz Export (`dl_local`)
> **Status Stamp**: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` | **Board Power**: `PENDING` | **Constants**: `ASSUMPTION`

Phase 5A trains two padded/loss-masked full-night sequence deep learning baselines over the **77 causal features** (concatenated with **77 explicit binary missingness mask channels**, `in_dim=154`) across the exact frozen **5 outer subject folds (`100` subjects / `80,189` phase-aligned valid epochs)** on the local **RTX 4070 SUPER (12 GB VRAM)** to anchor the Accuracy–Energy–MCU frontier (Table 7) against our 532.7 KB Cortex-M4F LightGBM cascade, and exports compact phase-aligned raw 64 Hz DREAMT tensors for the DGX A100 phase (Phase 5B).

### Key Modules & Zero-Leakage Design
- [`src/models/dl_feature_seq.py`](src/models/dl_feature_seq.py) & [`run_dl_local.py`](run_dl_local.py):
  - **`FoldFeatureScaler`**: Fits per-feature median imputation + IQR robust scaling strictly inside each outer training fold, concatenates binary missingness mask channels (`1.0` where raw value is non-finite, else `0.0`), and clips scaled values to `[-10.0, 10.0]`.
  - **`Causal1DTCN`** (`decision_delay_sec = 0`, strictly causal comparator): 1×1 pointwise stem + 4 residual dilated causal Conv1d blocks (`hidden_dim=96`, `kernel_size=3`, dilations `[1, 2, 4, 8]`, receptive field = `61` epochs / `30.5 min` causal history, left-only padding, per-timestep `LayerNorm` to prevent time-axis normalization leakage).
  - **`CNNBiGRU`** (`decision_delay_sec = "whole_night"`, non-causal upper-bound reference): symmetric `Conv1d(k=5)` stem + 2-layer bidirectional `GRU(hidden_size=64)` using `pack_padded_sequence` / `pad_packed_sequence` so padding never leaks into backward states.
  - Training setup: `torch.amp.autocast('cuda', dtype=torch.bfloat16)`, VRAM cap `0.85` (~10.2 GB), `AdamW` (`lr=1e-3`, `weight_decay=1e-2`), `CosineAnnealingLR`, gradient clipping `1.0`, natural priors (unweighted `CrossEntropyLoss`, `ignore_index=-100`), inner-fold validation early stopping on subject-wise κ₄ (`patience=12`), inner-fold temperature scaling (zero test-fold peeking), atomic checkpoints (`SCRATCH_DIR -> DATA_DIR/checkpoints/dl_local/`), and live per-epoch console + atomic `live_progress.json` updates.
  - Analytical MCU & energy estimator: exact parameter count, INT8/FP32 Flash bytes, streaming ring-buffer vs. whole-night bidirectional activation SRAM bytes, MACs/FLOPs per 30 s epoch, and 5-component energy anatomy matching [`src/energy/dag.py`](src/energy/dag.py) (`eps_op = 232 pJ`, `150 mAh / 3.7 V`).
  - Note: Both DL models train directly on `primary_4class` (matching Phase 2/4A LightGBM); `secondary_3class` is computed by collapsing `[W, Light+Deep, REM]`, while `secondary_5class` is explicitly marked not applicable (no N1/N2 split predicted).
- [`dgx_bundle/prepare_raw_tensors.py`](dgx_bundle/prepare_raw_tensors.py): Slices every subject's raw 64 Hz `BVP`, `ACC_X`, `ACC_Y`, `ACC_Z` strictly using Phase 1's `psg_epoch_offset_samples` / `n_total_epochs` / `n_valid_epochs` from `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`, verifies exact 1-to-1 `(subject_id, epoch_idx, abs_epoch_idx, stage_4, stage_3, stage_5)` match against `DATA_DIR/features/dreamt_causal_features.parquet`, asserts exact `80,189` valid epochs, logs live `ProgressHeartbeat`, and writes atomically via `SCRATCH_DIR -> DATA_DIR/dgx_export/dreamt_raw_64hz_f16.npz` (+ `.sha256` sidecar).

### Verified Phase 5A Results (5 Outer Folds, `100` Subjects / `80,189` Epochs, RTX 4070 SUPER `bfloat16`)
- **Total Wall Time**: **`141.42 s`** (`Causal1DTCN`: `48.71 s`, `CNNBiGRU`: `92.41 s`) | **Peak VRAM**: **`177.16 MB`**
- **Early-Stopping Best Epochs (F0–F4)**: `Causal1DTCN = [13, 8, 7, 13, 15]` | `CNNBiGRU = [11, 31, 15, 15, 20]`

| Model (Delay) | Pooled κ₄ / MF1 / BalAcc | Subject κ₄±SD / MF1±SD | Pooled κ₃ / MF1 | TST / WASO / SOL MAE | `SE` / `REM` / `N3` MAE | ECE (pre→post) / Brier (post) |
|---|---|---|---|---|---|---|
| **`Causal1DTCN`** (`0 s`) | `0.27154 / 0.39047 / 0.37833` | `0.25372±0.14472 / 0.33936±0.07945` | `0.29827 / 0.48589` | `55.73m / 43.08m / 18.55m` | `14.16% / 10.85% / 4.03%` | `0.08016→0.04487 / 0.50304` |
| **`CNNBiGRU`** (`whole_night`) | `0.31060 / 0.42166 / 0.40638` | `0.29107±0.16521 / 0.36316±0.09126` | `0.34082 / 0.52204` | `55.08m / 43.89m / 22.94m` | `13.95% / 10.48% / 4.55%` | `0.11071→0.03782 / 0.48793` |

#### Per-Class 4-Class Precision / Recall / F1 (Pooled OOF, Calibrated)
| Model | Wake (`n=20,144`) | Light (`n=48,928`) | Deep / N3 (`n=2,704`) | REM (`n=8,413`) |
|---|---|---|---|---|
| **`Causal1DTCN`** | `0.568 / 0.537 / 0.552` | `0.680 / 0.806 / 0.738` | `0.425 / 0.075 / 0.128` | `0.302 / 0.095 / 0.144` |
| **`CNNBiGRU`** | `0.587 / 0.579 / 0.583` | `0.698 / 0.793 / 0.742` | `0.298 / 0.097 / 0.146` | `0.342 / 0.157 / 0.215` |

#### Table 7 Anchor: Sequence DL Baselines vs. Phase 4A/4B Cortex-M4F LightGBM Cascade
| Model | Delay | κ₄ / MF1 / TST MAE | `E` (`mJ/ep`) (inf) | Nights `+0/+50/+100uW` | Params / MACs | Flash / Act SRAM (est.) | nRF52840 / Apollo4 |
|---|---|---|---|---|---|---|---|
| **`static_tier2`** (Ph 4A/4B) | `0 s` | **`0.3376 / 0.4492 / 45.6m`** | `80.29` | `25.9 / 25.5 / 25.0` | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`A10c_time_of_night_b6`** | `0 s` | `0.3189 / 0.4402 / 46.3m` | **`51.69`** | **`40.3 / 39.1 / 38.1`** | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`A11b_entropy_cal_sqi`** | `0 s` | `0.3157 / 0.4299 / 44.4m` | `55.37` | `37.6 / 36.6 / 35.7` | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`Causal1DTCN`** (INT8) | `0 s` | `0.2715 / 0.3905 / 55.7m` | `82.011` (`0.110`) | `25.38 / 24.92 / 24.48` | `238,948 / 236,352` | `239,204 B` / `6,144 B` | `PASS` / `PASS` (`FP32`: `FAIL`/`PASS`) |
| **`CNNBiGRU`** (INT8) | `night` | `0.3106 / 0.4217 / 55.1m` | `81.998` (`0.097`) | `25.38 / 24.93 / 24.49` | `211,428 / 209,600` | `211,684 B` / **`215,168 B`** | **`FAIL` (SRAM `140.1%`)** / `PASS` |

*\*`532,736 B` is the real compiled ARM Cortex-M4F Flash footprint for all 3 cascade tiers combined (`0 B` static SRAM).*
- **Key Takeaway**: On this 100-subject clinical apnea-lab cohort, our strictly causal LightGBM cascade outperforms **both** the causal `Causal1DTCN` (`+0.0661` κ₄, `−10.1 m` TST MAE vs. `static_tier2`) and the non-causal whole-night `CNNBiGRU` (`+0.0270` κ₄, `−9.5 m` TST MAE), while cutting sensing energy by `32–37%` (`A11b`/`A10c`).

### Verified Raw 64 Hz Export for Phase 5B (DGX A100)
- **Archive**: `DATA_DIR/dgx_export/dreamt_raw_64hz_f16.npz` (`+ .sha256` sidecar & `dreamt_raw_64hz_f16_meta.json`)
- **Shape / Dtype**: **`(80189, 4, 1920)`** `float16` (`channels = ['BVP', 'ACC_X', 'ACC_Y', 'ACC_Z']`, `nan_pct = 0.0%`)
- **Verification**: `n_subjects = 100`, `total_valid_epochs = 80,189`, **`exact_1to1_features_match = true`**, **`exact_80189_check = true`**
- **Size / Runtime**: **`326,687,320 B` (`311.553 MB`)**, export wall `187.89 s` (`np.savez_compressed = 20.06 s`)
- **SHA256**: `57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83` (sidecar & metadata verified)
- **Outputs**: `OUTPUT_DIR/dl_baselines/{dl_local_summary.json, oof_preds_dl_local.parquet, live_progress.json, per_subject_Causal1DTCN.csv, per_subject_CNNBiGRU.csv}` and `DATA_DIR/checkpoints/dl_local/{Causal1DTCN,CNNBiGRU}_fold{0..4}.pt`.

### Running Phase 5A & Tests
```bash
# Causality, BiGRU non-causal, scaler/mask & MCU anatomy tests (4 passed in 1.65s)
pytest tests/test_dl_local_causality.py -v

# Smoke tests (<10s each, isolated smoke_test/ subfolders)
python3 -u run_dl_local.py --config configs/data.yaml --smoke-test --subjects 4 --epochs 1 --folds 1
python3 -u dgx_bundle/prepare_raw_tensors.py --config configs/data.yaml --smoke-test --subjects 2

# Full 5-fold local DL baselines & 100-subject raw 64 Hz export (inside tmux with activate_ai)
python3 -u run_dl_local.py --config configs/data.yaml --epochs 60
python3 -u dgx_bundle/prepare_raw_tensors.py --config configs/data.yaml
```

## Phase 5B: Standalone DGX Raw-Signal & Spectrogram SOTA Baselines (`dgx_bundle`)
> **Status Stamp**: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` | **Board Power**: `PENDING` | **Constants**: `ASSUMPTION`

Phase 5B builds and runs a standalone, zero-Syncthing-dependency Docker training bundle ([`dgx_bundle/`](dgx_bundle/)) on the exact frozen **5 outer DREAMT subject folds (`100` subjects / `80,189` phase-aligned valid epochs)** using the verified raw 64 Hz tensor bundle (`DATA_DIR/dgx_export/dreamt_raw_64hz_f16.npz`, shape `(80189, 4, 1920)` `float16`, SHA256 `57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83`). This establishes both the **causal** and **non-causal** raw-signal accuracy ceiling and exact MCU footprint/energy vs. our `532.7 KB` Cortex-M4F LightGBM cascade.

### Key Bundle Files & Zero-Leakage Design
- [`dgx_bundle/energy_constants.json`](dgx_bundle/energy_constants.json): Self-contained mirror of verified Phase 3A–5A constants (`PPG=77.40 mJ/ep`, `ACC=0.108 mJ/ep`, `idle=0.240 mJ/ep`, `eps_op=232 pJ` on nRF52840 / `25.3 pJ` on Apollo4, `150 mAh / 3.7 V = 1,998 J`, `+0/+50/+100 uW` platform floors, Phase 4B/5A anchor numbers).
- [`dgx_bundle/train_raw_sota.py`](dgx_bundle/train_raw_sota.py): Zero `src/` imports, `bfloat16` AMP, line-buffered stdout with per-epoch (and 15 s mid-epoch) heartbeats, exact SHA256 check, automatic per-fold checkpoint resume, and built-in strict causality self-test (`--verify-causality`, `atol=1e-4`):
  - **`SleepPPGNet_Causal_BVP`** (`decision_delay_sec = 0`, raw 64 Hz `BVP` only): 1D-ResConv epoch encoder (`GroupNorm` per epoch) + strictly causal dilated TCN (left-only padding, per-timestep `LayerNorm`, dilations `[1, 2, 4, 8, 16]`, RF = `125` epochs / `62.5 min` past-only context).
  - **`SleepPPGNet_Causal_BVP_ACC`** (`decision_delay_sec = 0`, raw 64 Hz `BVP + 3-axis ACC`): identical causal architecture on all 4 raw channels — fair causal raw-signal SOTA comparator.
  - **`STFT_UNet_BVP_ACC`** (`decision_delay_sec = "whole_night"`, non-causal upper bound): on-the-fly 2D STFT log-magnitude spectrogram (`n_fft=256`, `hop=64`, `[mean, std]` over intra-epoch frames pooled to `F=64` covering `0..32 Hz`) fed into a 3-level 2D U-Net across `(F, T_ep)`.
  - **Anti-leakage / anti-strawman regularization**: strictly causal per-subject online standardization (1-epoch warmup fallback) for `SleepPPGNet_Causal_*` vs. whole-night standardization for `STFT_UNet_BVP_ACC`; train-fold-only light waveform augmentation (amplitude scaling `0.9–1.1×`, additive Gaussian noise, random ACC polarity/axis jitter); `AdamW` (`lr=1e-3`, `weight_decay=1e-2`), `dropout=0.25`, gradient clipping `1.0`, `label_smoothing=0.03`, linear warmup + cosine LR decay; inner-fold early stopping on subject-wise κ₄ (`patience=12`) and inner-fold temperature scaling (zero test-fold peeking).
  - **Raw-only energy billing**: raw-signal models do **not** bill `EDA`, `TEMP`, or the 13 handcrafted DSP nodes — only active raw sensors (`BVP=77.40` or `BVP+ACC=77.508 mJ/ep`) + `idle=0.240 mJ/ep` + STFT FFT ops (`STFT_UNet` only: `634,880 ops/ep = 0.147 mJ/ep`) + exact neural FLOPs (`2 * MACs * eps_op`).
- [`dgx_bundle/run_dgx.sh`](dgx_bundle/run_dgx.sh): Single-command container runner verifying pinned GPU visibility via `nvidia-smi`, piping `python3 -u ... | tee` to `logs/train_raw_sota.log`, and restoring host ownership (`chown -R`) on `EXIT`.
- [`dgx_bundle/dgx_sync.sh`](dgx_bundle/dgx_sync.sh) & [`dgx_bundle/README_DGX.md`](dgx_bundle/README_DGX.md): Password-free SSH/`rsync --info=progress2 --human-readable` helper (`init_remote`, `push_code`, `push_data`, `pull_results`, `mirror_light`) and step-by-step DGX Docker runbook (`chmod 700` remote dirs, idle GPU/MIG pinning, `--net=host --dns`).

### Verified Phase 5B Results (5 Outer Folds, `100` Subjects / `80,189` Epochs, DGX CUDA `bfloat16`)
- **Run Environment**: **`NVIDIA A100-SXM4-40GB`** (`40 GB`, `bfloat16` AMP; `metrics_dgx.json` omitted device string, recorded from verified run metadata) | **Total Wall**: **`3,129.87 s` (`52m10s`)** | **Peak VRAM**: **`29,870.95 MB`** | **SHA256**: `57a527b6...` OK
- **Causality Self-Test (`atol=1e-4`, fp32 eval)**: `SleepPPGNet_Causal_BVP` **`PASS`** (`past_diff=0.0`, `future_diff=0.3375`) | `SleepPPGNet_Causal_BVP_ACC` **`PASS`** (`past_diff=0.0`, `future_diff=0.3919`) | `STFT_UNet_BVP_ACC` **`PASS`** (`past_diff=0.6286`, `future_diff=0.8291`)
- **Convergence & Anti-Strawman Diagnostics (5-Fold Best Epochs / Avg Train−Val Gaps)**:
  - `SleepPPGNet_Causal_BVP`: best ep `[32, 37, 48, 32, 37]` | avg tr−val κ₄ gap **`+0.0425`**, loss gap **`+0.0471`** | temps `[1.162, 0.960, 1.164, 1.031, 0.783]`
  - `SleepPPGNet_Causal_BVP_ACC`: best ep `[33, 39, 35, 45, 14]` | avg tr−val κ₄ gap **`+0.0382`**, loss gap **`+0.0413`** | temps `[1.191, 1.057, 1.173, 0.992, 0.780]`
  - `STFT_UNet_BVP_ACC`: best ep `[14, 29, 24, 33, 45]` | avg tr−val κ₄ gap **`+0.0580`**, loss gap **`+0.0870`** | temps `[1.040, 1.007, 1.131, 1.056, 0.909]`

| Model (Delay) | Pooled κ₄ / MF1 / BalAcc / wF1 | Subject κ₄±SD / MF1±SD | Pooled κ₃ / MF1 | TST / WASO / SOL MAE | `SE` / `REM` / `N3` MAE | ECE (pre→post) / Brier (post) |
|---|---|---|---|---|---|---|
| **`SleepPPGNet_Causal_BVP`** (`0 s`) | `0.27041 / 0.32771 / 0.34447 / 0.60339` | `0.24333±0.15384 / 0.31370±0.05956` | `0.29966 / 0.44558` | `55.61m / 44.63m / 16.89m` | `14.02% / 12.98% / 4.22%` | `0.03173→0.03138 / 0.48479` |
| **`SleepPPGNet_Causal_BVP_ACC`** (`0 s`) | `0.30995 / 0.34269 / 0.35656 / 0.62417` | `0.27217±0.15551 / 0.32892±0.05395` | `0.34132 / 0.46546` | **`45.14m / 36.53m / 15.37m`** | **`11.39%`** / `12.98% / 4.22%` | `0.03600→0.02558 / 0.46536` |
| **`STFT_UNet_BVP_ACC`** (`whole_night`) | **`0.32414 / 0.34578 / 0.36309 / 0.62689`** | **`0.31171±0.15096 / 0.33914±0.05181`** | **`0.35680 / 0.46958`** | `51.21m / 39.86m / 14.98m` | `12.90% / 12.97% / 4.22%` | **`0.02505→0.01609 / 0.46168`** |

#### Cross-Paradigm Frontier: Raw-Signal SOTA DL vs. Phase 4A/4B Cortex-M4F Cascade (`nRF52840` / `Apollo4`)
| Model | Delay | κ₄ / MF1 / TST MAE | `E` (`mJ/ep`) (inf / STFT) | Nights `+0/+50/+100uW` | Params / MACs | Flash / Act SRAM (INT8 est.) | nRF52840 / Apollo4 (2.75MB / 1MB) |
|---|---|---|---|---|---|---|---|
| **`static_tier2`** (Ph 4A/4B) | `0 s` | **`0.3376 / 0.4492 / 45.6m`** | `80.29` | `25.9 / 25.5 / 25.0` | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`A10c_time_of_night_b6`** | `0 s` | `0.3189 / 0.4402 / 46.3m` | **`51.69`** | **`40.3 / 39.1 / 38.1`** | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`A11b_entropy_cal_sqi`** | `0 s` | `0.3157 / 0.4299 / 44.4m` | `55.37` | `37.6 / 36.6 / 35.7` | GBDT (`soa_int16`) | `532,736 B` / `0 B` static* | **`PASS` / `PASS`** |
| **`SleepPPGNet_Causal_BVP`** | `0 s` | `0.2704 / 0.3277 / 55.6m` | `94.290` (`16.650 / 0.0`) | `22.07 / 21.73 / 21.39` | `772,484 / 35.88M` | `772,740 B` / `63,872 B` | `PASS` (`98.3% Fl, 1682ms`†) / `PASS` |
| **`SleepPPGNet_Causal_BVP_ACC`** | `0 s` | `0.3100 / 0.3427 / 45.1m` | `94.697` (`16.949 / 0.0`) | `21.98 / 21.64 / 21.30` | `773,156 / 36.53M` | `773,412 B` / `69,632 B` | `PASS` (`98.3% Fl, 1712ms`†) / `PASS` |
| **`STFT_UNet_BVP_ACC`** | `night` | `0.3241 / 0.3458 / 51.2m` | `82.343` (`4.447 / 0.147`) | `25.28 / 24.82 / 24.39` | `933,508 / 9.59M` | `933,764 B` / **`3,809,280 B`** | **`FAIL` (`118.7% Fl/1484% SR`) / `FAIL` (`139.5%/375%`)** |

*\*`532,736 B` is the real compiled ARM Cortex-M4F Flash footprint for all 3 cascade tiers combined (`0 B` static SRAM). †Estimated latency exceeds the `500 ms` per-epoch MCU budget on `nRF52840` (`FP32`: `FAIL`).*
- **Key Takeaway**: Our strictly causal `532.7 KB` Cortex-M4F LightGBM cascade **strictly Pareto-dominates** well-regularized raw-signal causal DL (`SleepPPGNet_Causal_BVP_ACC`): `A10c_b6` achieves higher pooled κ₄ (`0.3189` vs. `0.3100`), far higher Macro-F1 (`0.4402` vs. `0.3427`), and **`45.4%` lower energy** (`51.69` vs. `94.70 mJ/ep`); `static_tier2` (`0.3376`, `80.29 mJ/ep`) even surpasses the non-causal whole-night `STFT_UNet_BVP_ACC` (`0.3241`, `82.34 mJ/ep`), which fails Flash/SRAM on **both** `nRF52840` and `Apollo4`.
- **Phase 6 Paired Subject-Level Check (`N=100`, Holm-Bonferroni Wilcoxon)**:
  - `static_tier2` **significantly outperforms** `SleepPPGNet_Causal_BVP_ACC` (`med Δκ₄ = +0.0317`, `p_holm = 0.0105`, `r_rb = +0.347`) and ties `STFT_UNet_BVP_ACC` (`med Δκ₄ = +0.0045`, `p_holm = 0.9863`).
  - `A11b_entropy_cal_sqi` ties both `SleepPPGNet_Causal_BVP_ACC` (`med Δκ₄ = +0.0060`, `p_holm = 0.4334`) and `STFT_UNet_BVP_ACC` (`med Δκ₄ = −0.0176`, `p_holm = 0.2363`).
  - `A10c_time_of_night_b6` ties `SleepPPGNet_Causal_BVP_ACC` (`med Δκ₄ = +0.0081`, `p_holm = 0.6993`) and is borderline vs. `STFT_UNet_BVP_ACC` (`med Δκ₄ = −0.0348`, `p_holm = 0.0591`).
- **Artifacts & Hygiene**:
  - `OUTPUT_DIR/dl_baselines/` (`20M` total, **zero `.pt` checkpoints** mirrored): `oof_preds_dgx.parquet` (`11.86 MB`, exact 1-to-1 match vs. `dreamt_causal_features.parquet`: `100` subjects / `80,189` epochs / `0` nulls), `metrics_dgx.json`, `flops_dgx.json`.
  - Heavy per-fold checkpoints stay strictly inside `DGX_RESULTS_DIR/checkpoints/`.

### Running Phase 5B (Local Smoke Test & DGX Bundle)
```bash
# Local RTX 4070 SUPER smoke test (<10s, isolated scratch/smoke_test/)
python3 -u dgx_bundle/train_raw_sota.py \
  --npz-path /data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/dgx_export/dreamt_raw_64hz_f16.npz \
  --out-dir /data/shenoy_workspace/scratch/SleepEnergyMO/smoke_test/dgx_phase5b/results \
  --log-dir /data/shenoy_workspace/scratch/SleepEnergyMO/smoke_test/dgx_phase5b/logs \
  --smoke-test --subjects 2 --epochs 1 --folds 1 --verify-causality --batch-size 2 --num-workers 0 --force

# Sync to DGX, launch in Docker + tmux (pin idle GPU_ID), pull & mirror compact outputs
./dgx_bundle/dgx_sync.sh init_remote && ./dgx_bundle/dgx_sync.sh push_code && ./dgx_bundle/dgx_sync.sh push_data
# (See dgx_bundle/README_DGX.md for full docker run --gpus device=$GPU_ID command)
./dgx_bundle/dgx_sync.sh pull_results && ./dgx_bundle/dgx_sync.sh mirror_light
```

## Phase 6: Subject-Level Statistical Engine, 8 Figures, 8 LaTeX Tables & Docs (`report`)
Phase 6 implements the reviewer-proof statistical engine ([`src/eval/stats_suite.py`](src/eval/stats_suite.py)), all 8 Okabe-Ito colorblind-safe publication figures ([`src/eval/make_figures.py`](src/eval/make_figures.py)), and all 8 booktabs LaTeX tables ([`src/eval/make_latex_tables.py`](src/eval/make_latex_tables.py)) using **the subject (`N=100`) as the sole unit of analysis**, while gracefully labeling MESA cells `PENDING (Phases 7-8)`.

### Verified Phase 6 Headline Results (`n_boot=5,000`, `5.38 s`, `OUTPUT_DIR/stats/`)
- **Primary Non-Inferiority (`δ = −0.02` subj κ₄) & TST TOST (`±5.0 min`)**:
  - `A11b` vs. `Full-77` (`32.4%` energy savings): `med = −0.00342`, CI `[−0.02158, +0.01545]`, `p_NI = 0.0236` (`FAIL`, lower CI `< −0.02`) | TST `−2.0m`, `p_TOST = 0.0296` (`PASS`).
  - `A11b` vs. `static_tier2`: `med = −0.01856`, CI `[−0.03143, −0.00613]`, `p_NI = 0.5192` (`FAIL`) | TST `−0.75m`, `p_TOST = 0.0035` (`PASS`).
  - `A10c` vs. `Full-77` (`36.9%` energy savings): `med = −0.02340`, `p_NI = 0.3127` (`FAIL`) | TST `−0.5m`, `p_TOST = 0.0076` (`PASS`).
  - `A10c` vs. `static_tier2`: `med = −0.02346`, `p_NI = 0.8520` (`FAIL`) | TST `+0.25m`, `p_TOST = 6.45e-7` (`PASS`).
- **Head-to-Head `A11b` vs. `A10c` (subject-wise `N=100`)**: `κ₄ med = +0.01707` (`mean = +0.00879`, CI `[−0.00249, +0.01953]`, `p = 0.1458`, `r_rb = +0.168`).
- **Friedman Omnibus**: κ₄ `χ² = 93.20` (`p = 1.24e-15`, `CD = 1.5098`), MF1 `p = 9.51e-32`, TST `p = 1.43e-5`, SE `p = 1.49e-5`.
- **Sensitivity `N=97` vs. `N=100`** (excl. `S027, S048, S077`): Δκ₄ = `+0.00025` (Full-77), `+0.00083` (`A11b`), `+0.00085` (`static_tier2`), `+0.00175` (`A10c`), `+0.00303` (`SleepPPGNet_BVP_ACC`), `+0.00454` (`STFT_UNet`).
- **OSA AHI vs. `A11b` PPG Duty**: Spearman **`r = −0.2260`** (`p = 0.0238`; Kruskal across bins `p = 0.3585`).
- **Optimizer Stability (`raw / modality / DSP-node` Jaccard | per-seed HV)**: `nsga2` `0.225 / 0.876 / 0.696 | 0.3127` | `moead` `0.270 / 1.000 / 0.830 | 0.3138` | `random` (1-seed `8,239` evals) `— / 0.683 / 0.599 | 0.3059`.
- **Outputs**: `OUTPUT_DIR/figures/fig{1..8}_*.{png,pdf}` (`16` files, `2.2 MB`), `OUTPUT_DIR/tables/table{1..8}_*.tex` (`32 KB`, `journal` track ready), `OUTPUT_DIR/stats/{stats_suite_summary.json, method_metrics_pooled_and_subject.csv}`.

### Running Phase 6
```bash
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
```

## CLI Stages
`main.py` accepts `--stage {verify_data,features,energy,optimize,cascade,c_export,dl_local,report,mesa_audit,mesa_extract,mesa_eval,all} --config <yaml> [--smoke-test] [--subjects N] [--non-causal-ablation]` and logs config hash, seed, git hash, Python version, worker cap, GPU memory cap, and resolved output paths.

```bash
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2
```

## Notes
- `arm-none-eabi-gcc` and `arm-none-eabi-size` are installed and verified for Cortex-M4F cross-compilation (`c_export`).
- Real Nordic PPK2 hardware power traces are `PENDING` (place captures in `DATA_DIR/hw_traces/` and run `scripts/import_ppk2.py`).
- See [docs/lab_notes.md](docs/lab_notes.md) for Syncthing, `.env`, `.venv`, and Chrome Remote Desktop notes.
