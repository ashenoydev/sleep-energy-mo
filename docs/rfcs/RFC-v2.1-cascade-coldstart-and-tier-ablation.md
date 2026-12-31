# RFC-v2.1: Cascade Cold-Start Mitigation, 2-Tier vs. 3-Tier Ablation, and Matched-Energy Duty-Cycle Curves

## 1. Header Metadata
- **RFC ID:** `RFC-v2.1` (migrated from legacy `RFC-001`; note `src/cascade/v2_policies.py:3` docstring retains `RFC-001` reference untouched)
- **Version:** `v2.1` (`tag: v2.1.0`)
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: v2.1.0` (`d9cd41c`) / `feat/v2.1-cascade-upgrade` (`d8e3038`)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Frozen `v1.0.0` (`docs/releases/v1.md`) exposed three core cascade weaknesses:
  1. **Cold-start HRV buffer-fill tax (`21.43%` T2 epochs, `12.36` wu/nt):** Frequent reactive wake-ups pay `E_warmup = 38.70 mJ` and feed NaN rolling HRV features during epochs `1..10` post-wake into a steady-state LightGBM model.
  2. **Tier-1 value question (`static_tier1=0.2758` vs. `static_tier0=0.2787`):** Non-optical EDA+TEMP gave no static gain on DREAMT. A controlled 2-tier vs. 3-tier ablation determines whether simplifying to `ACC → PPG` is statistically justified (and maps 1-to-1 to MESA's Movement+Cardiac schema in `v3.1`).
  3. **Single-point comparison limitation:** Comparing `A11b` vs. `A10c` at one duty point is insufficient; matched-energy Pareto curves across `10%..90%` PPG duty are required against `periodic_B60`, `periodic_B12`, and `random_bernoulli`.
- **Explicit Non-Goals:** MESA is untouched; `v1.0.0` frozen snapshot is not modified.

## 3. Methods & Technical Specification
- **Cold-Start Mitigation Suite (`src/cascade/v2_policies.py`):**
  - Minimum PPG on-time dwell lock (`D_min ∈ {20, 40, 60}`) + cooldown (`min_off = 10`) enforced with `assert_min_ppg_bout_length`.
  - Causal 60 s short-window PPG feature fallback (`blend_t0_short_ppg`) using the steady-state Tier-2 checkpoint vs. a 20% random-masked cold-start LightGBM (`masked_t2_lgbm`).
- **Controlled Tier-1 Ablation (`tier1_ablation.json`):** Strictly paired `N=100` Wilcoxon test comparing 3-tier (`ACC → ACC+EDA+TEMP → PPG`) vs. 2-tier (`ACC → PPG`) vs. trigger-only Tier-1.
- **Additional Causal Policies:** Warm-up-aware VOI (`A11c_v2_voi_warmup`), transition-aware gate (`A11e_v2_transition`, `α=0.35`), and drift-resilient MAD Motion-SQI gate.
- **CV Protocol & Compute:** Strictly subject-grouped nested 5-fold CV (`tr ∩ te = 0` verified across all 5 folds for `A10c`). CPU LightGBM + NumPy (`max_workers <= 16`, `<4 GB` RAM, `0 GB` VRAM); `--curves-only` refresh took **`886.68 s`** (`63` curve rows).

## 4. What Changed
- **Added / Modified:** `src/cascade/v2_policies.py`, `tests/test_cascade_v2.py`, `main.py --stage cascade_v2` (with `--curves-only` and `--folds`).
- **Generated Artifacts:** `OUTPUT_DIR/cascade_v2/{v2_cascade_summary.json, duty_cycle_curves.csv, tier1_ablation.json, coldstart_ablation.json, per_subject_v2_cascade.csv}` and `DATA_DIR/cascade_v2/oof_preds_cascade_v2.parquet` (atomic write via `SCRATCH_DIR`).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why `blend_t0_short_ppg` over `masked_t2_lgbm`:** Training with a 20% NaN HRV mask degraded confidence calibration and increased switching chatter (`0.30419` at `D_min=20`); blending steady-state T2 with Tier-0 / short-window PPG preserved calibration.
- **Why `D_min = 40` (20 min) over `20` or `60`:** Balances ultradian bout persistence against adaptive agility — clearly peaking on κ₄, MF1, TST, and energy at the `60%` target.
- **Why `SIMPLIFY_2TIER`:** Drops EDA+TEMP sensor hardware cost and aligns 1-to-1 with MESA Movement+Cardiac (`v3.1`) while actually improving paired subject κ₄ (`p = 0.036244`).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Initial 81-row curve run showed massive chatter (`49.49` wu/nt, **`94.92%`** buffer-fill) and poor κ₄ | Curves accidentally used underperforming `masked_t2_lgbm` backend without dwell lock | Added `--curves-only` refresh on **`2tier + blend_t0_short_ppg`** + **`D_min=40, min_off=10`** + `assert_min_ppg_bout_length` | `A11b_v2_dwell`: **`16.55%` buf, `8.64` wu/nt, `κ₄=0.32389`** (`886.68 s`, `63` rows) |
| `A10c` jump vs. `v1.0.0` (`0.3189 → 0.3233`) prompted leakage audit | 4/6 blocks = `66.7%` duty (`53.7 mJ`) vs `v1.0.0` `63.3%` (`51.7 mJ`) + stronger 2-tier ACC fallback | Ran explicit `a10c_zero_leakage_audit` verifying every outer fold | `max_train_test_subject_overlap = 0`, HMM delay `0.0 s` |
| End-of-night truncated bout (`min_ppg_bout_seen = 1`) in `v2_cascade_summary.json` | Night boundary can terminate an active PPG bout before `D_min=40` | Explicit boundary-aware check in `assert_min_ppg_bout_length` | `tests/test_cascade_v2.py` (`49` tests passing) |

## 7. Verified Quantitative Results & Delta vs. Prior Version (`v1.0.0`)
### Matched-Energy Duty-Cycle Curves (`60%` Target, `2-tier + blend_t0_short_ppg`, `D_min=40, min_off=10`)
| Policy | Energy (mJ/ep) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (m) | Buf-Fill | Wake-ups/nt | 20% Motion+Drift CVaR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v1.0.0 A11b` (3T Ref)** | `55.37` | `0.31570` | `0.29220` | `0.42990` | `44.44` | `21.43%` | `12.36` | `-0.05750` |
| **`A11b_v2_dwell` (2T Best)** | **`52.46`** (`-2.91`) | **`0.32389`** (`+0.00819`) | **`0.30161`** (`+0.00941`) | **`0.43228`** | `45.12` | **`16.55%`** (`-4.88 pp`) | **`8.64`** (`-30.1%`) | `-0.10778` |
| `A10c_time_of_night_b6` | `53.71` | `0.32331` | `0.30133` | `0.42808` | **`43.91`** | **`3.37%`** | **`1.80`** | `-0.05184` |
| `A11e_v2_transition` (α=`0.35`) | `53.18` | `0.32217` | `0.29985` | `0.42403` | `45.24` | `19.72%` | `10.47` | `-0.10209` |
| `A11c_v2_voi_warmup` | **`49.58`** | `0.31163` | `0.28876` | `0.41406` | `46.30` | `16.77%` | `8.28` | `-0.10596` |
| `periodic_B60` (30-min) | `49.87` | `0.30628` | `0.28387` | `0.41365` | `44.81` | `17.34%` | `8.56` | `-0.05244` |
| `periodic_B12` (6-min) | `50.47` | `0.29009` | `0.26671` | `0.38752` | `45.86` | `83.43%` | `40.57` | `-0.02928` |
| `random_bernoulli` (5-seed) | `57.57` | `0.28627` | `0.26386` | `0.38408` | `46.75` | `99.43%` | `193.15` | **`-0.01456`** |

- **2-Tier vs. 3-Tier Verdict (`tier1_ablation.json`):** **`SIMPLIFY_2TIER`** (`3T - 2T` mean Δsubj κ₄=`-0.00473`, median=`-0.00549`, Wilcoxon **`p = 0.036244`**, ΔE=`+0.1742 mJ/ep`).
- **Dwell Sweep @ 60%:** `D_min=20`: `0.32044` (`53.34 mJ`, `10.74` wu, `20.00%` buf) | **`D_min=40`: `0.32389` (`52.46 mJ`, `8.64` wu, `16.55%` buf)** | `D_min=60`: `0.31609` (`52.75 mJ`, `7.39` wu, `14.09%` buf).
- **Drift-Resilient Motion-SQI (`50%` duty, 2T):** `raw = -0.04764` vs. `drift_mad_v2 = -0.04739` (`+0.00025`).

## 8. Honest Limitations, Negative Results & Handoff
- **Synthetic Motion+Drift CVaR Trade-Off:** Dwell-locked reactive `A11b_v2_dwell` beats `A10c` on κ₄ and energy (`52.46` vs. `53.71 mJ`), but pays a steeper synthetic `20% motion+drift` CVaR-10% (`-0.10778`) vs. deterministic `A10c` (`-0.05184`) and `periodic_B60` (`-0.05244`) because dwell locks can trap the policy inside an artifacted segment.
- **Negative Result Retained:** `masked_t2_lgbm` degraded calibration/chatter (`0.30419` @ `D_min=20`) and was rejected.
- **Handoff to `v2.2`:** 2-tier `ACC → PPG` + `blend_t0_short_ppg` + `D_min=40` establishes the canonical dynamic cascade. Next: equalize MOFS budgets and add CAFS/classical comparators (`RFC-v2.2`).
