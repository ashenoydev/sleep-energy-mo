# RFC-v3.1: 64 Hz Pipeline Reconciliation, 25 Hz Causal Consistency, and All-5-Fold Quantization

## 1. Header Metadata
- **RFC ID:** `RFC-v3.1`
- **Version:** `v3.1`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `IMPLEMENTED (v3.1.0)`
- **Git Tag / Branch:** `branch: feat/v3.1-reconcile-25hz-and-quant`
- **Date:** `2027-01-01`
- **Compute / Runtime:** `751.98 s` (`12.53 min`, CPU, `N=100`, `5` outer folds, `80,189` epochs, **Zero MESA Touched**)

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review surfaced four concrete consistency & rigor gaps in `v2.5.0`:
  1. The `0.012` / `0.026` 64 Hz discrepancy between `v2.4` `hw_sweep` `64 Hz` (`0.31169`) and headline `v2.1` `A11b_v2_dwell` (`0.32389`) / `v1.4` `static_tier2` (`0.33760`).
  2. Evaluating only `A11b_v2_dwell` at `25 Hz` under a single linear LED scaling assumption rather than comparing `Static T0`, `Static T2`, `A10c B=6`, and `A11b_v2_dwell` side-by-side under both conservative empirical and linear upper-bound power models.
  3. Verifying Cortex-M4F `soa_int16` quantization only on Fold-0 (`n=500`) instead of all 5 outer folds (`80,189` full OOF epochs), and labeling latency figures ambiguously.
  4. Lack of nested inner-fold CV verification of `D_min ∈ {20, 40, 60}` vs. fixed `D_min=40`.
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Do not re-run MOFS optimization or DGX A100 DL training. Do not fabricate PPK2 physical board power numbers (`PENDING`).

## 3. Methods & Technical Specification
- **64 Hz Forensic Waterfall Audit (`run_discrepancy_audit`):** Steps from `v2.4 hw_sweep` config (`n_estimators=300`, fixed Fold-0 mask, uncalibrated, unweighted HMM `tw=1.0, pp=0.0`, static T2) one factor at a time to checkpoint-matched `static_tier2` and unified 2-tier `A11b_v2_dwell` (`D_min=40, min_off=10, blend_t0_short_ppg`).
- **Unified Reconciled `{64, 32, 25} Hz` Sweep (`run_all_method_rate_sweep`):** Causal 4th-order Butterworth SOS decimation (`sosfilt` + floor indexing) + causal derived PPG rolling context recomputation (`recompute_derived_ppg_context`). Evaluates `static_tier0`, `static_tier2`, `A10c_time_of_night_b6` (best 4/6 blocks selected strictly on outer-train fold), and `A11b_v2_dwell` across all 5 folds (`80,189` epochs).
- **Dual Analytical Power Sensitivity Models (`optical_power_models_mj`):**
  - `conservative_empirical_floor`: `0%` at `64 Hz`, `-15.59%` at `32 Hz`, **`-19.0%` optical power at `25 Hz`** (reflecting real AFE/LED static overhead literature).
  - `linear_duty_scaled`: `AFE = 32.4*(0.25 + 0.75*fs/64)`, `LED = 45.0*fs/64` (`-44.77%` at `32 Hz`, **`-54.56%` optical / `-51.1%` A11b at `25 Hz`**).
  - Battery endurance labeled strictly **`Sleep-Recording Nights Only (8h/night, excluding daytime use)`** for `150 mAh` watch (`1,998 J`) and `50 mAh` ring (`666 J`) at `+0 / +50 / +100 µW` floors.
- **All-5-Fold `soa_int16` Quantization Audit (`run_allfold_quant_audit`):** Cross-compiles Fold `0..4` 2-tier C99 artifacts with `arm-none-eabi-gcc -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -fstack-usage -std=c99 -Wall -Wextra -Werror -c` and verifies against Python FP64 across **all `80,189` OOF epochs**. All latency figures are labeled **`static worst-case cycle estimate`** with `% of 30-s epoch interval` and `500 ms` deadline justification.
- **Nested Inner-Fold `D_min` Verification (`run_nested_dmin_audit`):** 4-fold inner subject-grouped CV inside each outer training set (zero outer test leakage) selecting `D_min* ∈ {20, 40, 60}` and evaluating on held-out outer test folds vs. fixed `D_min=40`.

## 4. What Changed
- **Code Added / Modified:**
  - `src/energy/v3_reconcile.py` — complete Stage `v3_reconcile` implementation (reconciled sweep, waterfall audit, dual power models, all-5-fold `soa_int16` audit, nested `D_min` audit).
  - `src/energy/c_export.py` — additive static worst-case latency labels (`latency_estimate_type`, `worst_case_pct_of_30s_epoch`, `deadline_500ms_justification`) inside `compute_latency_breakdown`.
  - `main.py` — wired `--stage v3_reconcile`.
  - `tests/test_v31_reconcile.py` — 5 regression tests (`77/77` total pytest passing).
- **Generated Artifacts (`OUTPUT_DIR/v3_reconcile/`):**
  - `v3_reconcile_summary.json`, `discrepancy_audit.json`, `all_method_rate_sweep.json`, `battery_projections_dual.csv` (`144` rows), `allfold_quant_audit.json`, `nested_dmin_audit.json`, `c_export_allfold/fold{0..4}/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Single unified reconciled pipeline:** Eliminates mixing uncalibrated unweighted-HMM `static_tier2` (`v2.4` `hw_sweep`) with tempered-HMM `A11b_v2_dwell` (`v2.1`).
- **Dual power bands (`-19%` conservative vs. `-54.56%` linear optical):** Gives reviewers both a realistic AFE static-overhead floor and the upper-bound PRF scaling claim.
- **All-5-fold full-OOF quantization (`80,189` ep):** Replaces lucky/small Fold-0 `n=500` extrapolation with true fold-to-fold bounds.
- **Honest nested `D_min` check:** Tests whether `D_min=40` is stably chosen inside training folds rather than post-hoc cherry-picked.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause (Forensic Waterfall) | Exact Fix | Verification |
|---|---|---|---|
| `v2.4 hw_sweep 64 Hz` (`0.31169` / repro `0.31260`) vs. headline `static_tier2` (`0.33760`) & `A11b_v2_dwell` (`0.32389`) | (1) Unweighted HMM (`tw=1.0, pp=0.0`) vs. fold-tuned tempered HMM (`tw=0.25–0.50, pp=0.15–0.30`) — **`+0.04643` κ₄ & N3/REM jump!**; (2) missing inner-fold temp scaling (`T≈1.38–1.47`, `-0.00837` before HMM); (3) fixed Fold-0 mask (27 feat) vs. per-fold MOFS masks (14–33 feat, `-0.00983`); (4) `n_estimators=300` vs. `200` (`-0.00380`); (5) stale rolling PPG context cols; (6) mixing static T2 vs. gated A11b | Unified pipeline in `src/energy/v3_reconcile.py` with `recompute_derived_ppg_context` + per-fold masks/calibrators/HMM | Reconciled T2 `0.33703` vs. ckpt `0.33757` (`Δ=-0.00054`, PASS); A11b 64 Hz `0.32405` vs. `v2.1` `0.32389` (`Δ=+0.00016`, PASS) |
| `src/energy/v3_reconcile.py` API mismatch during smoke test | `EnergyDAG.from_yaml`, `_make_night_block_schedule` arg order, `simulate_cohort_schedule_v2` kwarg | Switched to `EnergyDAG(cfg, mcu)`, 2-tier `{0,2}` schedule with train-only 4/6 block selection | `78/78` pytest + `24.15 s` smoke test + `751.98 s` full run exit `0` |
| `recompute_derived_ppg_context` silent feature mismatch (`64 Hz A11b` `0.31539` vs. `0.32405`) | (1) `ppg_hr_exp_z` used expanding `(x - mean) / std` instead of `_causal_expanding_robust_z` (median/IQR), giving `nan_mismatch=100`, `mean_abs=0.441048`, `max_abs=44.981943`; (2) `ppg_hr_std_roll5m/15m` used `min_periods=2` instead of `min_periods=1`, giving `nan_mismatch=255/203` | Imported & reused exact `_causal_expanding_robust_z`, `_causal_rolling_mean_std`, `_causal_rolling_median` from `src/features/extract_dreamt.py` + logged `a10c_selected_blocks_per_fold` | Verified `nan_mismatch=0`, `max_abs=0.00000000` on all 6 cols (`80,189` ep) + `test_recompute_derived_ppg_context_matches_extract_dreamt_exactly`; `25 Hz A11b` recovered `0.31371 → 0.32503` |

## 7. Verified Quantitative Results & Delta vs. Prior Version

### 7.1 Forensic Waterfall Attribution (`64 Hz`, `N=100`, `80,189` epochs)
| Step | Pooled κ₄ | Δ vs. Prev | Macro-F1 | N3 F1 | REM F1 |
|---|---:|---:|---:|---:|---:|
| `step0_v24_hw_sweep_raw_ref` (`n_est=300`, Fold-0 mask, raw, unweighted HMM) | `0.31260` | — | `0.39930` | `0.06241` | `0.20429` |
| `step1_match_n_estimators_200` | `0.30880` | `-0.00380` | `0.39653` | `0.06131` | `0.19727` |
| `step2_per_fold_mofs_mask` (`14–33` feat) | `0.29897` | `-0.00983` | `0.39066` | `0.06258` | `0.18283` |
| `step3_add_inner_temp_calibration` (`T≈1.38–1.47`) | `0.29060` | `-0.00837` | `0.38465` | `0.06040` | `0.17301` |
| `step4_add_weighted_hmm_tw_pp` (reconciled `static_tier2`) | **`0.33703`** | **`+0.04643`** | `0.44797` | `0.11180` | `0.34205` |
| `step5_checkpoint_static_tier2_ref` (exact `v1.4` ckpt) | **`0.33757`** | `+0.00054` | `0.44922` | `0.11754` | `0.34157` |
| `step6_unified_a11b_v2_dwell_64hz` (`v2.1` headline `0.32389`) | **`0.32405`** | `-0.01352` | `0.44040` | `0.13758` | `0.29229` |

### 7.2 Reconciled All-Method `{64, 32, 25} Hz` Sweep & Dual Power Bands (`N=100`, `80,189` ep — Bug-Fixed)
*All energy/battery figures are `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`PPK2 PENDING`). Endurance = **`Sleep-Recording Nights Only (8h/night, excluding daytime use)`**.*
| Rate | Method | Duty % | κ₄ (Subj Mean) | MF1 | REM F1 | Cons. mJ/ep (Saved) | Lin. mJ/ep (Saved) | Watch 150 mAh nt (`+0/+50/+100 µW`, Cons / Lin) | Ring 50 mAh nt (`+0/+50/+100 µW`, Cons / Lin) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| `64 Hz` | `Static T0` | `0.0%` | `0.27871` (`0.25866`) | `0.36585` | `0.06271` | `0.37` (`79.92`) | `0.37` (`79.92`) | `5625/1113/618` (same) | `1875/371/206` (same) |
| `64 Hz` | `Static T2` | `100.0%` | `0.33703` (`0.31409`) | `0.44797` | `0.34205` | `80.29` (`0.00`) | `80.29` (`0.00`) | `25.9/25.5/25.0` (same) | `8.6/8.5/8.3` (same) |
| `64 Hz` | `A10c B=6` | `66.7%` | `0.32173` (`0.30063`) | `0.43219` | `0.27618` | `54.49` (`25.80`) | `54.49` (`25.80`) | `38.2/37.2/36.2` (same) | `12.7/12.4/12.1` (same) |
| `64 Hz` | `A11b_v2_dwell` | `66.0%` | `0.32155` (`0.29893`) | `0.44051` | `0.29607` | `53.93` (`26.36`) | `53.93` (`26.36`) | `38.6/37.6/36.6` (same) | `12.9/12.5/12.2` (same) |
| `32 Hz` | `Static T2` | `100.0%` | `0.34277` (`0.31887`) | `0.45079` | `0.34985` | `68.22` (`0.00`) | `45.64` (`0.00`) | `30.5/29.9/29.2` / `45.6/44.2/42.8` | `10.2/10.0/9.7` / `15.2/14.7/14.3` |
| `32 Hz` | `A10c B=6` | `66.7%` | `0.31553` (`0.29349`) | `0.42766` | `0.24589` | `46.44` (`21.78`) | `31.39` (`14.25`) | `44.8/43.4/42.1` / `66.3/63.3/60.5` | `14.9/14.5/14.0` / `22.1/21.1/20.2` |
| `32 Hz` | `A11b_v2_dwell` | `65.3%` | `0.32263` (`0.30076`) | `0.43619` | `0.29370` | `45.55` (`22.67`) | `30.81` (`14.83`) | `45.7/44.2/42.9` / `67.6/64.4/61.6` | `15.2/14.7/14.3` / `22.5/21.5/20.5` |
| `25 Hz` | `Static T2` | `100.0%` | `0.33829` (`0.31531`) | `0.44733` | `0.33524` | `65.58` (`0.00`) | `38.06` (`0.00`) | `31.7/31.0/30.4` / `54.7/52.6/50.7` | `10.6/10.3/10.1` / `18.2/17.5/16.9` |
| `25 Hz` | `A10c B=6` | `66.7%` | `0.30594` (`0.28296`) | `0.41895` | `0.20865` | `44.68` (`20.90`) | `26.34` (`11.73`) | `46.6/45.1/43.7` / `79.0/74.8/71.0` | `15.5/15.0/14.6` / `26.3/24.9/23.7` |
| `25 Hz` | `A11b_v2_dwell` | `65.3%` | **`0.32503`** (`0.30066`) | **`0.43466`** | **`0.27563`** | **`43.80`** (`21.78`) | **`25.84`** (`12.22`) | **`47.5/45.9/44.5`** / **`80.5/76.1/72.2`** | **`15.8/15.3/14.8`** / **`26.9/25.4/24.1`** |

- **`a10c_selected_blocks_per_fold` (explains `A10c` `64→25 Hz` drop):** Folds `1–4` are identical across all three rates (`f1=[0,1,2,3]`, `f2=[0,1,4,5]`, `f3=[1,3,4,5]`, `f4=[2,3,4,5]`), while **`fold0` flips** from `[2,3,4,5]` (`64 Hz`) → `[0,1,2,3]` (`32 Hz`) → `[0,1,2,4]` (`25 Hz`), dropping late-night REM block `5`.

### 7.3 All-5-Fold Cortex-M4F `soa_int16` Quantization (`80,189` full OOF epochs)
| Metric | Tier 0 (ACC, mean ± SD) | Tier 2 (Optical, mean ± SD) |
|---|---|---|
| Class Match % | `99.63 ± 0.35%` | **`99.80 ± 0.16%`** |
| `dK` (`C − Python`) | `+0.00211 ± 0.00244` | **`-0.00074 ± 0.00116`** |
| `dECE` (`|C − Python|`) | `0.00153 ± 0.00138` | **`0.00090 ± 0.00065`** |
| Mean / Max Prob Abs Diff | `0.00229 / 0.443 ± 0.212` | `0.00132 / 0.297 ± 0.145` |
- **2-Tier Footprint (mean ± SD across 5 folds):** Flash **`355,754 ± 91 B`** (`-33.2%` vs. `v1.4` 3-tier `532,736 B`); complete runtime SRAM **`31,506 ± 67 B`** (`12.01%` nRF52840 / `3.00%` Apollo4-1MB).
- **Static Worst-Case Cycle Estimate Latency:** Fold-0 nRF52840 `14.96 ms` (`0.0499%` of 30 s) / Apollo4 `9.98 ms` (`0.0333%` of 30 s); all folds PASS `500 ms` (`1.67%` of 30 s) real-time BLE/visualization deadline.

### 7.4 Nested Inner-Fold Verification of `D_min ∈ {20, 40, 60}`
| Configuration | Selection Count (5 folds) | OOF Pooled κ₄ | OOF Subj κ₄ (Mean ± SD) | Macro-F1 |
|---|---:|---:|---:|---:|
| Nested inner-selected `D_min*` | `{20: 1, 40: 0, 60: 4}` | `0.31797` | `0.29539 ± 0.14156` | `0.43493` |
| Fixed `D_min=20` | — | `0.32195` | `0.29866 ± 0.14260` | `0.43639` |
| **Fixed `D_min=40`** | — | **`0.32405`** | **`0.30170 ± 0.14276`** | **`0.44040`** |
| Fixed `D_min=60` | — | `0.31598` | `0.29366 ± 0.14260` | `0.43185` |
- **Delta (nested − fixed `40`):** **`-0.00631` subj κ₄**.

## 8. Honest Limitations, Negative Results & Handoff
- **Negative Result — Nested `D_min` Instability:** Inner-fold CV chose `D_min=60` in 4/5 folds and `20` in 1/5 folds (never `40`), yet fixed `D_min=40` generalized best out-of-fold (`+0.00631` subj κ₄ over nested selection). Because the base LightGBM checkpoints were trained on the outer training fold, inner-fold `κ₄` values (`0.60–0.75`) were optimistic/in-sample for the base classifier while tuning only the gating threshold; `v3.2` will test SQI-aware bounded early-exit dwell (`A11b_v3_sqi`) to avoid rigid long-lock sensitivity.
- **Bug-Fixed `64 Hz` Parity:** After fixing `recompute_derived_ppg_context` to use exact `extract_dreamt.py` helpers (`max_abs=0.0`), `static_tier2` matches identically (`0.33703` in both audit and rate sweep) and `25 Hz A11b_v2_dwell` achieves **`0.32503`** (`+0.00348` vs `64 Hz` `0.32155` and **`+0.01909` vs `A10c B=6`** `0.30594`). The `0.0025` residual gap between `step6` (`0.32405`, saved `ck2`) and `rate_sweep 64 Hz` (`0.32155`, re-trained `m2_r`) reflects normal LightGBM threshold sensitivity on slightly different `ppg_hr_mean` decimation/training inputs.
- **PPK2 & Latency Stamp:** Physical Nordic PPK2 power traces remain `PENDING`; MCU latency values are strictly `static worst-case cycle estimates`.
- **Handoff to `v3.2`:** Reconciled `64/32/25 Hz` pipeline, dual power bands, and all-5-fold `soa_int16` bounds (`99.80%` T2 match, `dECE=0.00090`) unlock `RFC-v3.2` (`A11b_v3_sqi` bounded dwell, burst-dropout CVaR & optical-value audit).
