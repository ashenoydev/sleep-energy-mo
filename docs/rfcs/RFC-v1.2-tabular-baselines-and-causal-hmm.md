# RFC-v1.2: Tabular Baselines, Calibration, and Strictly Causal Forward-Only HMM

## 1. Header Metadata
- **RFC ID:** `RFC-v1.2`
- **Version:** `v1.2` (retroactive engineering record for legacy `phase2` modeling & smoothing)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase2` (`64dd660`), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-29` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Epoch-by-epoch (point-estimate) tabular classifiers ignore physiological sleep-stage persistence, producing physiologically implausible rapid transitions. Conversely, standard Viterbi or bidirectional smoothing requires future epochs (`>0 s` delay), violating real-time wearable causality.
- **Research Question / Hypothesis:** Establish a leak-free, calibrated, strictly causal (`0 s` lookahead) `Full-77` LightGBM + forward-only HMM baseline and verify whether non-causal smoothing or elapsed-time leakage inflates apparent performance.
- **Explicit Non-Goals:** No feature selection (`v1.3`), no dynamic tier switching (`v1.4`), no deep learning (`v1.5`), and no MESA evaluation (`v3.1`).

## 3. Methods & Technical Specification
- **Classifier:** 5-fold subject-grouped LightGBM trained on all `77` strictly causal features (`Full-77`, `81.90 mJ/ep` full subsystem cost). Natural vs. balanced class-prior comparison verified during inner CV.
- **Probability Calibration:** Inner-fold temperature scaling fitted strictly on training subjects to minimize NLL before temporal smoothing.
- **Strictly Causal Temporal Smoother (`src/models/temporal_smoother.py`):** Forward-only HMM filtering using transition matrices estimated strictly from training-fold PSG sequences (`0 s` algorithmic lookahead).
- **Sanity Checks & Ablations (`src/models/sanity_checks.py`):** Elapsed-time (`time_since_start_min`) shortcut check and `A12_noncausal` bidirectional/future-peeking upper-bound ablation to quantify the exact price of strict causality.
- **Metrics (`src/eval/metrics.py`):** Pooled Cohen's κ₄, subject-mean κ₄ (± SD), Macro-F1 (MF1), TST MAE (min), ECE, and SE/SOL/WASO agreement.

## 4. What Changed
- **Modules:** `src/models/baselines.py`, `src/models/temporal_smoother.py`, `src/models/sanity_checks.py`, `src/eval/metrics.py`.
- **Artifacts:** `OUTPUT_DIR/baselines/` (summary JSONs & metrics), saved fold checkpoints reused later by `v1.4` and `v2.1`.
- **Docs:** `docs/metrics.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why LightGBM over deep models as primary baseline:** Fast training on CPU, native missing-value handling for residual `0.250%` missingness, strong tabular sample efficiency at `N=100`, and direct pure-C99 MCU exportability (`v1.4`).
- **Why forward-only HMM over Viterbi / Bi-GRU smoothing:** Real-time wearable staging and dynamic sensor scheduling (`v1.4`) require causal probability posteriors at epoch `t` without future lookahead (`delay = 0 s`).
- **Why inner-fold temperature scaling:** Preserves ranking while producing calibrated posteriors suitable for both HMM emission likelihoods and entropy-based cascade escalation gates.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Potential leakage if transition matrix or temperature `T` fitted on outer OOF | Fitting smoothers/calibrators post-hoc peeks at test subjects | Strictly nested fitting inside each outer training fold | Zero-leakage assertions in `tests/` |
| Risk of `time_since_start_min` acting as an unflagged shortcut | Strong sleep-cycle prior correlated with elapsed clock time | Added explicit `time_since_start_min` and `A12_noncausal` sanity checks | Documented in `src/models/sanity_checks.py` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric (`Full-77`, `81.90 mJ/ep`) | Point-Estimate (PE) | Causal Forward-Only HMM (`0 s`) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Pooled κ₄ | `0.3181` | **`0.3187`** | `+0.0006` | `docs/PROJECT_STATE.md` / `CHANGELOG.md` |
| Subject κ₄ (mean ± SD) | — | **`0.2985 ± 0.1565`** | — | `stats_suite_summary.json` |
| Macro-F1 (MF1) | — | **`0.4426`** | — | `docs/PROJECT_STATE.md` |
| TST MAE (min) | `46.34` | **`45.07`** | **`-1.27 m`** | `docs/PROJECT_STATE.md` |
| Calibration ECE (PE) | **`0.0462`** | — | Calibrated | `docs/PROJECT_STATE.md` |
| ICC(2,1) TST / SE | — | **`0.5639` / `0.4607`** | — | `stats_suite_summary.json` |

## 8. Honest Limitations, Negative Results & Handoff
- **Night-Level Clinical Accuracy:** Even with all 77 features and causal HMM smoothing, `Full-77` achieves `TST MAE = 45.07 m` (`ICC = 0.5639`, `LoA = [-117.3, 148.0] m`), confirming that wearable staging provides **sleep-trend estimation**, not clinical-grade PSG replacement.
- **No Sensor Cost Optimization Yet:** `Full-77` keeps optical PPG and all DSP nodes continuously active (`81.90 mJ/ep`).
- **Handoff to `v1.3`:** Calibrated, leak-free `Full-77` baseline (`κ₄=0.3187`, `MF1=0.4426`, `TST=45.07 m`, `81.90 mJ/ep`) anchors the energy/accuracy frontier for DAG-aware multi-objective feature selection.
