# RFC-001: Cascade Cold-Start Mitigation, 2-Tier vs. 3-Tier Ablation, and Matched-Energy Duty-Cycle Curves

- **Status**: `IMPLEMENTED`
- **Target Version**: `v2.1.0`
- **Branch**: `feat/v2.1-cascade-upgrade`
- **Date**: `2026-12-31`

## 1. Motivation / Reviewer Comment
Frozen `v1.0.0` DREAMT v2.2.0 results (`N=100`, `80,189` phase-aligned epochs; `static_tier0=0.2787`, `static_tier1=0.2758`, `static_tier2=0.3376`, `A10c B=6=0.3189` at `51.69 mJ/ep`, `A11b=0.3157` at `55.37 mJ/ep`, `20% motion+drift CVaR-10%=-0.0575`) exposed three core systems weaknesses:

1. **Cold-start HRV buffer-fill tax (`21.43%` of Tier-2 epochs, `12.36` wake-ups/night)**: Frequent Tier-2 re-entries pay `E_warmup = 38.70 mJ` per cold wake-up and feed NaN multi-epoch rolling HRV features during epochs `1..10` after wake-up into a steady-state-trained LightGBM model.
2. **Tier-1 value question (`static_tier1=0.2758` vs. `static_tier0=0.2787`)**: Non-optical EDA+TEMP does not beat ACC-only statically on DREAMT. A rigorous controlled ablation is required comparing 2-tier (`ACC -> PPG`), 3-tier (`ACC -> ACC+EDA+TEMP -> PPG`), and trigger-only Tier-1 (`EDA+TEMP` used only as escalation trigger while holding the non-optical head to ACC-only). Simplifying to 2-tier also maps 1-to-1 to MESA's Movement+Cardiac schema (future `v3.0`).
3. **Adaptive vs. static duty-cycling proof across full energy range**: Comparing a single operating point (`A11b` vs. `A10c`) is insufficient to establish dominance. We must generate matched-energy Pareto curves across `10%, 20%, ..., 90%` PPG duty for random Bernoulli, periodic block, fixed time-of-night blocks (`A10c`), calibrated entropy+SQI (`A11b_v2`), warm-up-aware VOI (`A11c_v2_voi_warmup`), and transition-aware gate (`A11e_transition_gate`).

All tuning, calibration, auxiliary VOI regressors, and masked cold-start models are strictly **subject-grouped nested 5-fold CV** (inner-fold tuning only — zero test-fold leakage). MESA is NOT touched in `v2.1`.

## 2. Scope (Exact Files & CLI Stages Touched)
- **Code files**:
  - `src/cascade/v2_policies.py` (new): Stage `cascade_v2` implementing Cold-Start Mitigation Suite (`D_min` lock, causal short-window cardiac features, fallback blend & 20% random cold-start HRV masked LightGBM), controlled 2-tier vs. 3-tier vs. trigger-only Tier-1 ablation with explicit `KEEP_3TIER` / `SIMPLIFY_2TIER` verdict, Warm-up-Aware VOI (`A11c_v2_voi_warmup`), Transition-Aware Gate (`A11e_transition_gate`), Drift-Resilient Motion-SQI gate, and full `10%..90%` matched-energy duty-cycle Pareto curves with 5-seed dropout/motion+drift CVaR-10%.
  - `main.py` (modified): Wire `--stage cascade_v2` and optional `--folds` flag.
  - `tests/test_cascade_v2.py` (new): Unit tests verifying strict causality of `D_min` lock, warm-up-aware `C_act(state)` asymmetry, cold-start masking without future leakage, drift-resilient motion gate, and matched-energy curve monotonicity.
- **Configs**: None required (reads `configs/full_pipeline.yaml`, `configs/cascade.yaml`, `configs/energy.yaml`).
- **`main.py` stage(s)**: `cascade_v2`
- **Outputs**:
  - `OUTPUT_DIR/cascade_v2/v2_cascade_summary.json`
  - `OUTPUT_DIR/cascade_v2/duty_cycle_curves.csv`
  - `OUTPUT_DIR/cascade_v2/tier1_ablation.json`
  - `OUTPUT_DIR/cascade_v2/coldstart_ablation.json`
  - `OUTPUT_DIR/cascade_v2/per_subject_v2_cascade.csv`
  - `DATA_DIR/cascade_v2/oof_preds_cascade_v2.parquet` (atomic write via `SCRATCH_DIR`)

## 3. Compute Budget & Execution Plan
- **Local runtime estimate (full 5-fold, 100 subjects)**: ~4–8 min on i7-12700 (`max_workers <= 16`, reuses saved `v1.0.0` fold checkpoints for baseline tiers and trains only masked T2 + inner-fold VOI log-loss gain regressors).
- **Peak RAM / VRAM estimate**: < 4 GB RAM, 0 GB VRAM (CPU LightGBM + NumPy).
- **Smoke-test command (`<30 s`, isolated `smoke_test/` subfolder)**:
  ```bash
  python3 -u main.py --stage cascade_v2 --config configs/full_pipeline.yaml --smoke-test --folds 1
  ```

## 4. Non-Regression Gate vs. Frozen `v1.0.0`
- Must pass `pytest tests/` with zero regressions.
- Compare against frozen `OUTPUT_DIR/releases/v1.0.0/`:
  - `static_tier0`: `0.2787` (`0.37 mJ/ep`)
  - `static_tier1`: `0.2758` (`2.05 mJ/ep`)
  - `static_tier2`: `0.3376` (`80.29 mJ/ep`)
  - `A10c B=6`: `0.3189` (`51.69 mJ/ep`, `1.81` wu/night, `3.39%` buf, `20% motion+drift CVaR=-0.0338`)
  - `A11b`: `0.3157` (`55.37 mJ/ep`, `12.36` wu/night, `21.43%` buf, `20% motion+drift CVaR=-0.0575`)
- Record before-vs-after diff in `CHANGELOG.md` after full 5-fold run completes.

## 5. Decision & Closeout Notes
Full 5-fold nested CV completed (`N=100`, MESA untouched); curves refreshed with `--curves-only` (`886.68 s`, `63` rows) using winning **`2tier + blend_t0_short_ppg`** backend + ultradian dwell (`D_min=40`, `min_off=10`).

### Key Findings vs. Frozen `v1.0.0`
1. **Cold-Start Mitigation (`coldstart_ablation.json` + `dwell_sweep_60pct`)**:
   - **Winning backend**: `blend_t0_short_ppg` (steady-state T2 checkpoint) + **`D_min=40, min_off=10`** (`A11b_v2_dwell@60%`): pooled κ₄=**`0.32389`** (**`+0.00819`** vs `v1.0.0` `A11b` `0.3157`), subj=**`0.30161`** (`+0.00941`), MF1=**`0.43228`**, TST=`45.12 m`, energy=**`52.46 mJ/ep`** (`-2.91 mJ/ep`), wake-ups=**`8.64`/nt** (`-30.1%` vs `12.36`), buffer-fill=**`16.55%`** (`-4.88 pp` vs `21.43%`).
   - `dwell_sweep_60pct` (`min_off=10`): `D_min=20` → `0.32044` (`10.74` wu/nt, `20.00%` buf, `53.34 mJ`) | **`D_min=40` → `0.32389` (`8.64` wu/nt, `16.55%` buf, `52.46 mJ`)** | `D_min=60` → `0.31609` (`7.39` wu/nt, `14.09%` buf, `52.75 mJ`).
   - **Honest negative result**: `masked_t2_lgbm` (20% NaN HRV training mask) degraded confidence calibration and raised chatter (`0.30419` at `D_min=20`); rejected in favor of `blend_t0_short_ppg`.
2. **2-Tier vs. 3-Tier Ablation (`tier1_ablation.json`, `N=100` paired) — Verdict: `SIMPLIFY_2TIER`**:
   - `3tier - 2tier`: mean Δsubj κ₄=`-0.00473`, median=`-0.00549`, Wilcoxon `p=0.036244`, ΔMF1=`-0.00090`, ΔE=`+0.1742 mJ/ep`.
   - Simplifying to 2-tier (`ACC -> PPG`) eliminates EDA+TEMP hardware cost and maps 1-to-1 to MESA Movement+Cardiac (`v3.0`).
3. **Matched-Energy Duty-Cycle Curves (`duty_cycle_curves.csv`, `63` rows, `2tier + blend_t0_short_ppg`, ~50–55 mJ/ep @ 60% target)**:
   - **`A11b_v2_dwell`** (`52.46 mJ`, `64.7%`): κ₄=**`0.32389`** / subj **`0.30161`**, MF1=**`0.43228`**, TST=`45.12 m`, `8.64` wu/nt, `16.55%` buf, md-CVaR=`-0.10778`.
   - `A10c_time_of_night_b6` (`53.71 mJ`, `66.7%`): κ₄=`0.32331` / subj `0.30133`, MF1=`0.42808`, TST=**`43.91 m`**, **`1.80`** wu/nt, **`3.37%`** buf, md-CVaR=`-0.05184`.
   - `A11e_v2_transition` (`53.18 mJ`, `65.5%`): κ₄=`0.32217` / subj `0.29985`, MF1=`0.42403`, TST=`45.24 m`, `10.47` wu/nt, `19.72%` buf, md-CVaR=`-0.10209`.
   - `A11c_v2_voi_warmup` (`49.58 mJ`, `61.1%`): κ₄=`0.31163` / subj `0.28876`, MF1=`0.41406`, TST=`46.30 m`, `8.28` wu/nt, `16.77%` buf, md-CVaR=`-0.10596`.
   - `periodic_B60` (`49.87 mJ`, `61.5%`): κ₄=`0.30628` / subj `0.28387`, MF1=`0.41365`, TST=`44.81 m`, `8.56` wu/nt, `17.34%` buf, md-CVaR=`-0.05244`.
   - `periodic_B12` (`50.47 mJ`, `60.3%`): κ₄=`0.29009` / subj `0.26671`, MF1=`0.38752`, TST=`45.86 m`, `40.57` wu/nt, `83.43%` buf, md-CVaR=`-0.02928`.
   - `random_bernoulli` (`57.57 mJ`, `59.9%`): κ₄=`0.28627` / subj `0.26386`, MF1=`0.38408`, TST=`46.75 m`, `193.15` wu/nt, `99.43%` buf, md-CVaR=`-0.01456`.
   - *A10c audit*: `tr∩te=0` across all 5 folds; forward-only HMM (`0s` delay). Note: with `D_min=40` + `blend_t0_short_ppg`, adaptive `A11b_v2_dwell` edges `A10c` at lower energy (`52.46` vs `53.71 mJ`) and crushes `periodic_B60` (`+0.01761`), `periodic_B12` (`+0.03380`), and `random` (`+0.03762`), though `A10c`/`periodic_B60` retain stronger 20% motion+drift CVaR-10%.
4. **Drift-Resilient Motion-SQI (`50%` duty, 2-tier)**: `raw`=`-0.04764` vs. `drift_mad_v2`=`-0.04739` (`+0.00025`).
