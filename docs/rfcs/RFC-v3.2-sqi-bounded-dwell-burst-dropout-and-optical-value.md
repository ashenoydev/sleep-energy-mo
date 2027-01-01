# RFC-v3.2: SQI-Aware Bounded Dwell, Burst-Dropout Robustness, and Optical Value Audit

## 1. Header Metadata
- **RFC ID:** `RFC-v3.2`
- **Version:** `v3.2`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `IMPLEMENTED (v3.2.0)`
- **Git Tag / Branch:** `branch: feat/v3.2-sqi-dwell-and-optical-value`
- **Date:** `2027-01-01`
- **Artifact Root:** `OUTPUT_DIR/v3_cascade_robust/v32_summary.json` (`330.84 s`, `N=100`, `80,189` epochs, `5` outer folds, `n_boot=5,000`, `mesa_touched=False`)

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review flagged two weaknesses in `v2.1` / `v2.5.0`: (1) `A11b_v2_dwell` (`52.46–53.37 mJ/ep`, κ₄=`0.32405`) is a near-tie against the simpler fixed clock schedule `A10c_time_of_night_b6` (`53.73 mJ/ep`, κ₄=`0.31908`) with no formal paired hypothesis test, and (2) unconditional `D_min=40` dwell locking traps the optical sensor ON through corrupted PPG segments (`-0.10778` CVaR-10% under `20% motion+drift` in `v2.1`).
- **Research Question / Hypothesis:** Introducing a **strictly causal SQI-aware bounded dwell controller (`A11b_v3_sqi`)** — allowing early safety release inside `D_min=40` after `K_bad` consecutive bad-SQI/motion epochs with standard `min_off=10` cooldown — preserves clean-night κ₄ parity while reducing energy and improving robustness under realistic contiguous burst-shaped PPG dropout.
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Do not tune `tau_sqi` or `K_bad` on outer test folds or on the outer stress suite; reserve NSRR MESA (`v4.2`) as the decisive cross-cohort test.

## 3. Methods & Technical Specification
- **Controller (`A11b_v3_sqi`, [`src/cascade/v3_sqi_dwell.py`](../../src/cascade/v3_sqi_dwell.py)):** Strictly causal (`0 s` lookahead) 2-tier `ACC -> PPG` policy keeping `D_min=40`, `min_off=10`, and `blend_t0_short_ppg`. While in Tier 2, audits `bad_sqi[t] = (not ppg_sqi_pass[t]) or (ppg_sqi_snr_db[t] < tau_sqi) or motion_artifact[t]`. When `consec_bad_sqi >= K_bad` (even inside `D_min=40`), triggers an early safety release at `t+1` back to Tier-0 ACC with `min_off=10` cooldown.
- **Inner-Fold Parameter Selection (`ZERO` Outer-Fold Leakage):** `(K_bad, tau_sqi)` chosen strictly on outer-train subjects across `K_bad ∈ {2, 3, 4}` and `tau_sqi` training quantiles `{0.01, 0.02, 0.05, 0.10}` via 4-fold inner CV using a training-only 20% burst-dropout proxy, maximizing `0.5 * clean_k4 + 0.5 * burst_proxy_k4` subject to `clean_k4 >= baseline_clean_k4 - 0.003`.
  - Selected per fold: `F0: (K=2, τ=18.524 dB)`, `F1: (K=2, τ=18.024 dB)`, `F2: (K=3, τ=18.310 dB)`, `F3: (K=2, τ=0.479 dB)`, `F4: (K=2, τ=0.549 dB)`.
- **Expanded Corruption Stress Suite (`5% / 10% / 20%`, `N=100` independent subjects):** Evaluates `static_tier2`, `A10c_time_of_night_b6`, `periodic_B60`, `A11b_v2_dwell`, and `A11b_v3_sqi` under:
  1. i.i.d. PPG dropout (`5%, 10%, 20%`)
  2. Contiguous burst-shaped PPG dropout (`10..30` epochs = `5–15 min` bursts at `5%, 10%, 20%`)
  3. Contiguous motion + baseline drift (`5%, 10%, 20%`)
  4. **25 Hz Reconciled Dropout Check:** Reuses bug-fixed `recompute_derived_ppg_context` from [`src/energy/v3_reconcile.py`](../../src/energy/v3_reconcile.py) under clean, `20%` burst dropout, and `20%` motion+drift.
- **Formal Paired Verdict & Stratified Optical Value:** Paired `N=100` Wilcoxon signed-rank + `5,000`-rep subject bootstrap 95% CI on `k4`, `MF1`, `REM F1`, `mJ/ep`, and `20%` burst-dropout `delta k4` / `CVaR-10%`. Per-stage F1 (`Wake/Light/Deep/REM`) + `k4` comparing `static_tier0` vs `A11b_v3_sqi` vs `static_tier2`, stratified by **AHI severity bin (`<5, 5–15, 15–30, ≥30`)** and **subject-mean `ppg_sqi_snr_db` tertiles (`t1=23.951, t2=27.146 dB`)**.

## 4. What Changed
- **Code Added:**
  - [`src/cascade/v3_sqi_dwell.py`](../../src/cascade/v3_sqi_dwell.py): `simulate_subject_v3_sqi_dwell`, `simulate_cohort_v3_sqi_dwell`, `select_sqi_dwell_params_inner_cv`, deterministic `make_iid_dropout_mask` / `make_burst_dropout_mask`, `apply_corruption_to_df`, `run_25hz_dropout_check`, `compute_paired_verdicts`, `compute_stratified_optical_value`, and `run_v3_cascade_robust_stage`.
  - [`tests/test_v32_sqi_dwell.py`](../../tests/test_v32_sqi_dwell.py): 6 unit tests covering strict causality, early safety release inside `D_min=40` + `min_off=10` cooldown, clean-signal equivalence vs `A11b_v2_dwell`, burst-mask determinism, inner-fold isolation, and honest near-tie verdict formatting.
- **Code Modified:**
  - [`main.py`](../../main.py): Registered `--stage v3_cascade_robust`.
- **Generated Artifacts:** `OUTPUT_DIR/v3_cascade_robust/v32_summary.json`, `DATA_DIR/v3_cascade_robust/oof_v32.parquet` (atomic write).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why early SQI release inside `D_min=40` instead of removing `D_min`:** Removing `D_min` re-introduces warm-up thrashing (`v2.1` nested `D_min` also showed fixed `D_min=40` wins clean `k4`). Keeping `D_min=40` for clean nights while granting an explicit causal fail-safe exit on sustained bad SQI preserves ultradian amortization when the signal is trustworthy and cuts wasted LED power + corrupted blending when it fails.
- **Why test both i.i.d. AND 5–15 min burst dropout:** Real wrist sensor slip and movement artifacts occur in contiguous multi-minute bursts, not isolated 30 s spikes. Testing both separates reactive-gate sensitivity to single-epoch noise from its true advantage on realistic sensor-slip bursts.
- **Alternatives Rejected:** Oracle/non-causal SQI gating; tuning `tau_sqi` on outer test folds or on MESA (forbidden).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Smoke-test `tau_sqi` jumped to `q10=18.359 dB` on 2-subject fold | Small smoke fold had no clean feasible point within `-0.003` of baseline | Retained strict feasibility penalty `-0.5` so full 80-subj train folds evaluate cleanly (`F3/F4` naturally selected `0.48/0.55 dB`, `F0-F2` selected `18.0-18.5 dB`) | Verified in `tests/test_v32_sqi_dwell.py::test_inner_fold_sqi_selection_isolation` + full 5-fold run |
| Cross-fold `tau_sqi` bimodal spread (`0.48–18.52 dB`) | Inner-fold proxy rewards higher `tau_sqi` on burst-corrupted subsets in folds where clean `k4` stays within `-0.003` | Disclosed honestly in Section 8; consider pooling or constraining `tau_sqi` to a single locked threshold before MESA `v4.2` | Recorded in `v32_summary.json::inner_fold_sqi_selection` |

## 7. Verified Quantitative Results & Delta vs. Prior Version

### 7.1 Clean 64 Hz Cohort Performance (`N=100`, `80,189` epochs, 5-fold CV)
| Policy | Pooled `κ₄` | Subj `κ₄` (mean±SD) | `MF1` | `W / L / D / R` F1 | `mJ/ep` | Duty / wu / rel |
|---|---:|---:|---:|---:|---:|---|
| `static_tier0` | `0.27871` | `0.25866±0.15526` | `0.36585` | `0.579 / 0.751 / 0.070 / 0.063` | `0.369` | `0.0% / 0.00 / —` |
| `static_tier2` | `0.33757` | `0.31361±0.15584` | `0.44922` | `0.589 / 0.749 / 0.118 / 0.342` | `80.286` | `100.0% / 1.00 / —` |
| `A10c_time_of_night_b6` | `0.31908` | `0.29655±0.15419` | `0.43267` | `0.589 / 0.746 / 0.135 / 0.261` | `53.732` | `66.68% / 1.61 / —` |
| `periodic_B60` | `0.30570` | `0.28396±0.14115` | `0.42174` | `0.583 / 0.744 / 0.145 / 0.215` | `49.891` | `61.45% / 8.56 / —` |
| `A11b_v2_dwell` | `0.32405` | `0.30170±0.14348` | `0.44040` | `0.584 / 0.748 / 0.138 / 0.292` | `53.373` | `65.65% / 8.73 / —` |
| **`A11b_v3_sqi`** | **`0.32408`** | `0.30087±0.14565` | **`0.44042`** | `0.587 / 0.748 / 0.149 / 0.278` | **`50.255`** | `61.52% / 11.05 / 3.15` |

### 7.2 Expanded Stress Suite (`N=100`, Subject `mean Δκ₄ / CVaR-10%`)
| Scenario | `static_tier2` | `A10c B=6` | `periodic_B60` | `A11b_v2_dwell` | **`A11b_v3_sqi`** (`rel/nt`) |
|---|---:|---:|---:|---:|---:|
| `iid_drop 5%` | `-0.00786 / -0.03433` | `-0.00727 / -0.02714` | `-0.00357 / -0.01959` | `-0.02676 / -0.17732` | `-0.02625 / -0.17304` (`4.08`) |
| `iid_drop 10%` | `-0.01767 / -0.06127` | `-0.01417 / -0.04532` | `-0.00857 / -0.03608` | `-0.03765 / -0.20637` | `-0.03514 / -0.20536` (`6.36`) |
| `iid_drop 20%` | `-0.03541 / -0.11615` | `-0.02694 / -0.08124` | `-0.01726 / -0.06338` | `-0.03923 / -0.23024` | `-0.03729 / -0.22481` (`13.26`) |
| `burst_drop 5%` | `-0.01640 / -0.06263` | `-0.00962 / -0.05126` | `-0.00816 / -0.04622` | `-0.00449 / -0.06469` | **`-0.00293 / -0.05633`** (`5.71`) |
| `burst_drop 10%` | `-0.03456 / -0.10553` | `-0.02788 / -0.09133` | `-0.01718 / -0.06753` | `-0.01153 / -0.09509` | **`-0.01220`** `/ -0.10152` (`7.97`) |
| **`burst_drop 20%`** | `-0.04481 / -0.16084` | `-0.03364 / -0.13664` | `-0.02159 / -0.08538` | `-0.01766 / -0.14688` | **`-0.01615 / -0.13527`** (`12.06`) |
| `mot+drift 5%` | `-0.00521 / -0.03687` | `-0.00300 / -0.03147` | `-0.00443 / -0.03521` | `-0.00416 / -0.06967` | **`-0.00242`** `/ -0.05709` (`4.01`) |
| `mot+drift 10%` | `-0.00701 / -0.06252` | `-0.00472 / -0.05463` | `-0.00236 / -0.03721` | `-0.00921 / -0.08947` | `-0.00823 / -0.08755` (`4.75`) |
| `mot+drift 20%` | `-0.01526 / -0.08650` | `-0.01047 / -0.06789` | `-0.00946 / -0.07225` | `-0.01455 / -0.12749` | `-0.01573 / -0.12139` (`5.71`) |

### 7.3 Reconciled `25 Hz` Dropout Stability Check
| Scenario (`25 Hz`) | `static_tier2` | `A10c B=6` | `A11b_v2_dwell` | **`A11b_v3_sqi`** |
|---|---:|---:|---:|---:|
| Clean `κ₄` (duty / cons / lin mJ) | `0.33829` (`100% / 65.58 / 38.06`) | `0.30594` (`66.7% / 44.68 / 26.33`) | `0.32503` (`65.2% / 43.75 / 25.81`) | **`0.32245`** (`61.7% / 41.59 / 24.60`) |
| `burst 20%` `κ₄` (`dK / CVaR`, duty) | `0.31346` (`-0.0272 / -0.1209`, `100%`) | `0.29216` (`-0.0148 / -0.0845`, `66.7%`) | `0.30446` (`-0.0188 / -0.1436`, `62.3%`) | **`0.30807`** (`-0.0125 / -0.1350`, **`50.9%`**) |
| `mot+drift 20%` `κ₄` (`dK / CVaR`, duty) | `0.32581` (`-0.0141 / -0.0700`, `100%`) | `0.29937` (`-0.0082 / -0.0613`, `66.7%`) | `0.30300` (`-0.0210 / -0.1446`, `57.4%`) | **`0.30379`** (`-0.0180 / -0.1208`, **`49.7%`**) |

### 7.4 Formal Paired Verdicts (`N=100`, Wilcoxon + 5,000-rep Bootstrap 95% CI)
| Contrast | Subject `κ₄` Δ (95% CI, `p`) | `REM F1` Δ (95% CI, `p`) | `mJ/ep` Δ (95% CI, `p`) | `burst 20%` `Δκ₄` / `CVaR-10%` |
|---|---|---|---|---|
| **`A11b_v3_sqi − A10c`** | `+0.00432` (`[-0.00707,+0.01613]`, `p=0.5315`) | `-0.00119` (`[-0.02600,+0.02292]`, `p=0.8545`) | **`-3.651`** (`[-5.906,-1.487]`, **`p=0.0226`**) | **`+0.01749` (`p=0.0058`)** / `+0.00136` |
| `A11b_v2_dwell − A10c` | `+0.00516` (`[-0.00669,+0.01740]`, `p=0.3604`) | `+0.00767` (`[-0.01868,+0.03285]`, `p=0.3024`) | `-0.465` (`[-2.418,+1.367]`, `p=0.6254`) | `+0.01598` (`p=0.0087`) / `-0.01024` |
| `A11b_v3_sqi − A11b_v2_dwell` | `-0.00084` (`[-0.00577,+0.00363]`, `p=0.2487`) | `-0.00886` (`[-0.02101,-0.00024]`, `p=0.0356`) | **`-3.186`** (`[-4.742,-1.888]`, **`p<1e-6`**) | `+0.00151` (`p=0.7891`) / `+0.01160` |

### 7.5 Stratified Marginal Value of Optical PPG (Subject-Mean `REM F1` & `κ₄`)
- **By SQI tertile (`t1=23.951, t2=27.146 dB`):**
  - `low_sqi` (`n=34`): `REM` `T0=0.0580 → v3=0.1415 → T2=0.1896` (`v3−T0=+0.0835, p=0.0087`); `κ₄` `0.2738 → 0.2824 → 0.2822` (near-zero net `κ₄` gain!).
  - `mid_sqi` (`n=33`): `REM` `T0=0.0328 → v3=0.2098 → T2=0.2611` (`+0.1770, p<1e-4`); `κ₄` `0.2747 → 0.3439 → 0.3640`.
  - `high_sqi` (`n=33`): `REM` `T0=0.0338 → v3=0.2209 → T2=0.2644` (`+0.1871, p=0.0002`); `κ₄` `0.2270 → 0.2769 → 0.2955`.
- **By AHI bin:**
  - `normal_lt5` (`n=26`): `REM` `0.0357 → 0.2056 → 0.2402` (`+0.1699, p=0.0006`); `κ₄` `0.2674 → 0.3155 → 0.3282`.
  - `mild_5_15` (`n=25`): `REM` `0.0709 → 0.1946 → 0.2399` (`+0.1238, p=0.0123`); `κ₄` `0.2272 → 0.2722 → 0.2809`.
  - `moderate_15_30` (`n=24`): `REM` `0.0434 → 0.2474 → 0.2986` (`+0.2040, p=0.0007`); `κ₄` `0.2740 → 0.3407 → 0.3510`.
  - `severe_ge30` (`n=25`): `REM` `0.0171 → 0.1151 → 0.1752` (`+0.0979, p=0.0004`); `κ₄` `0.2664 → 0.2761 → 0.2953`.

## 8. Honest Limitations, Negative Results & Handoff
- **Honest Near-Tie Verdict on Clean 64 Hz DREAMT:** On homogeneous clean 64 Hz DREAMT nights, `A11b_v3_sqi` does **NOT** significantly separate from fixed clock `A10c_time_of_night_b6` on subject `κ₄` (`+0.00432`, `p=0.5315`), `MF1` (`+0.00011`, `p=0.7793`), or `REM F1` (`-0.00119`, `p=0.8545`). Its verified clean-night advantage is **`-3.65 mJ/ep` lower energy** (`p=0.0226`), and its verified robustness advantage is **halving `20%` burst-dropout mean `Δκ₄`** (`-0.01615` vs `-0.03364`, `p=0.0058`) with `CVaR-10%` parity (`-0.13527` vs `-0.13664`, `+0.01160` better than `A11b_v2_dwell`).
- **Honest Trade-Offs & Negative Results:**
  - Under **i.i.d.** single-epoch dropout (`5/10/20%`), fixed schedules (`periodic_B60`, `A10c`) strongly outperform reactive gating on `CVaR-10%` (`-0.063 / -0.081` vs `-0.225`) because isolated dropouts trigger repeated early exits & cooldowns.
  - Compared to `A11b_v2_dwell`, `A11b_v3_sqi` trades `-0.00886` subject `REM F1` (`p=0.0356`) for `-3.19 mJ/ep` (`p<1e-6`) and `+0.01160` burst-20% `CVaR-10%` recovery.
  - Per-fold `tau_sqi` exhibited bimodal spread (`0.48–18.52 dB`); locking a single cross-cohort `tau_sqi` rule should be finalized in `v3.4` before MESA `v4.2`.
- **Handoff to `v3.3` & `v3.4`:** Proceed to [`RFC-v3.3`](RFC-v3.3-dl-sanity-audit-and-offline-reference.md) (`dgx_bundle` sanity audit + non-causal offline reference), then lock the `A11b_v3_sqi` vs `A10c` hypothesis at `v3.4.0` before unsealing NSRR MESA (`v4.1`–`v4.2`).
