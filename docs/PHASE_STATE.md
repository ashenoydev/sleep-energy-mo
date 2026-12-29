# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 2 (`features` — Causal Multi-Scale Extraction, Metrics, Tuned HMM & Baselines)** — COMPLETE (2026-12-29, pending commit)
- Prior: **Phase 1 (`verify_data`, DREAMT v2.2.0 Audit & Nested CV Splits)** | **Phase 0 (Scaffold, tagged `phase0`)**

## Verified Environment & Phase 1 Anchor
- **Venv**: `CODE_DIR/.venv/bin/activate` (`Python 3.14.4`, `CUDA: True`, `RTX 4070 SUPER`, VRAM frac `0.85`, `MAX_WORKERS=16`)
- **Phase 1 Anchor**: `100` subj, `96/100` non-zero PSG epoch offset, `80,189` valid epochs (`W=20,144, N1=8,836, N2=40,092, N3=2,704, R=8,413`, `mixed=233`), `5×3` `StratifiedGroupKFold` (`dreamt_cv_splits.json` SHA256 `6b0000a3...`, manifest `e3e7ab41...`)

## Verified Phase 2 Feature Extraction (Full 100 Subjects, Exact Phase-1 Match)
- **Causal cache**: `DATA_DIR/features/dreamt_causal_features.parquet` (`39.76 MB`, `80,189×85`: `77` causal features + `8` meta; `100` subj; exact Phase-1 stage totals; `232` mixed epochs) | Runtime: **`65.425 s`** (`16` workers)
- **Non-causal ablation cache (A12)**: `dreamt_noncausal_features.parquet` (`39.64 MB`, `80,189` rows) | Runtime: `66.378 s`
- **Missingness (vs. Stage-1 `37.67%` SampEn NaN)**: Overall `0.250%` | `ppg_sqi_pass=99.227%` | `ppg_hr=0.773%`, `ppg_rmssd=0.774%`, `ppg_vlf/lf/hf/lf_hf_5m=0.798%`, **`ppg_sampen_5m=0.600%`** (`ACC/EDA/TEMP=0.000%`)
- **Top DSP node CPU cost**: `ppg_hrv_buf5m=7.176 ms/ep`, `ppg_sqi_peaks=1.273 ms/ep`, `causal_scaling=0.303 ms/ep`, `acc_basic=0.155 ms/ep`, `eda_filter_sos=0.132 ms/ep`

## Verified Phase 2 Baselines (5-Fold Outer × 3-Fold Inner, 80,189 Epochs)
**Stage-1 → Phase 2 (3-class)**: pooled κ `0.210 → 0.3547` (unweighted) / `0.3668` (balanced); TST MAE `73.0 → 45.98 m` (cal+HMM_fwd).

| Scheme | Model | Pool κ / MF1 | Subj κ±SD / MF1 | TST MAE | `f2` | Brier / ECE |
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

- **Temporal Smoothing (inner-fold tuned `prior_power ∈ {0, 0.15, 0.3, 0.5}`, `trans_damping=0.0`)**:
  - **4-class**: `per_epoch(0s)` κ `0.3181`, MF1 `0.3990`, TST `46.34 m`, `f2=0.9643` | **`causal_hmm_fwd(0s)` uncal κ `0.3196`, MF1 `0.4249`, TST `46.26 m`, `f2=0.9589`**; cal κ **`0.3187`**, MF1 **`0.4426`**, TST **`45.07 m`**, `f2=0.9711` | `centered5(60s)` cal κ `0.3166`, TST `48.46 m`, `f2=1.0104`
  - **3-class**: `per_epoch(0s)` κ `0.3547`, TST `47.14 m`, `f2=1.0141` | **`causal_hmm_fwd(0s)` cal κ `0.3533`, MF1 `0.5582`, TST `45.98 m`, `f2=1.0022`** (uncal κ `0.3551`, `f2=1.0051`) | `centered5(60s)` cal κ `0.3536`, TST `48.99 m`, `f2=1.0623`
- **Sanity Checks (real / shuffled / `+10ep` / `+120ep` κ)**:
  - `4c`: `0.31988 / -0.00000 / 0.32023 / 0.09624` | `3c`: `0.35687 / -0.00002 / 0.34955 / 0.11359` | `5c`: `0.30041 / 0.00011 / 0.29460 / 0.08953`
- **Time-feature delta (`with − without`)**: 4c pool κ `+0.0091` (TST `−3.31 m`); 3c pool κ `+0.0130` (TST `−1.60 m`).

## Deviations & Patches Applied
- `n_mixed_epochs=232` in valid cache vs `233` in Phase 1 (1 mixed epoch was interior `Missing`, excluded after slicing).
- Patched HMM `prior_power` (`1.0 →` inner-fold tuned `{0.0, 0.15, 0.30, 0.50}`), fixing `cal+hmm_fwd` 4c κ (`0.2423 → 0.3187`) & `f2` (`1.8966 → 0.9711`).
- Added `+120-epoch` (60-min) shift check (drops κ by ~70%); silenced benign sklearn `UserWarning` in `balanced_accuracy_score`.
- Restored `docs/README_PHASE1.md`. **Unit tests**: `pytest tests/test_causality.py` → `3 passed in 3.28s`. MCU constants=`ASSUMPTION`; board power=`PENDING`.

## Key Artifacts
- Code/Docs: `src/features/{registry,extract_dreamt}.py`, `src/eval/metrics.py`, `src/models/{temporal_smoother,baselines,sanity_checks}.py`, `run_baselines.py`, `docs/metrics.md`, `tests/test_causality.py`
- Heavy caches (`DATA_DIR/features/`): `dreamt_causal_features.parquet` (`39.76 MB`), `dreamt_noncausal_features.parquet` (`39.64 MB`)
- Summaries (`OUTPUT_DIR/`): `features/extraction_{timing,summary}.json`, `baselines/{baseline_summary,sanity_checks,oof_predictions}_{primary_4class,secondary_3class,secondary_5class}.*`
