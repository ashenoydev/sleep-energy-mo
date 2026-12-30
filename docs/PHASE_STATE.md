# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 4A (`cascade` — Strictly Causal 3-Tier Adaptive Sensing Cascade)** — COMPLETE (2026-12-30, pending commit)
- Prior: **Phase 3B (`optimize`, 23.05h)** | **Phase 3A (`energy`, 77 feat / 13 DSP)** | **Phase 2 (`features`, 100 subj / 80,189 ep / 77 causal)** | **Phase 1 (`verify_data`, `6b0000a3...`)**

## Verified Phase 1–3B Anchor
- **Dataset / Env**: `CODE_DIR/.venv` (`Py 3.14.4`, `sklearn 1.10.0`, `MAX_WORKERS=16`), `100` subj, `80,189` valid ep, `77` causal feat, `5×3` SGKF (`6b0000a3...`).
- **Phase 2 Full Set (4-class)**: `A4_lgbm_natural_cal` κ₄=`0.3181`, MF1=`0.3990`, TST=`46.34m`, `f2=0.9643` | HMM(0s) κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07m`, `f2=0.9711` | `A3_nonoptical` κ₄=`0.2717`.
- **Phase 3A Energy** (`ANALYTICAL ESTIMATE`; constants=`ASSUMPTION`; board=`PENDING`): `acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep` (`+77.53 mJ/ep` cliff).
- **Phase 3B Static MOFS**: `nsga2` sel `k=10.3, 5.59 mJ/ep`, PE κ₄=`0.2820` (HMM `0.2605`); `moead` sel `k=18.0, 5.63 mJ/ep`, PE κ₄=`0.2874`.

## Verified Phase 4A Tier Masks, Calibration & Weighted HMM (5 Folds, `1,773.0s` / `29.6m`)
- **Checkpoints (`DATA_DIR/checkpoints/cascade_tiers/`)**: **15/15** `.pkl` saved (`fold{0..4}_tier{0,1,2}_*.pkl`, ready for Phase 4B).
- **All 15/15 tier-folds selected `temperature_scaling`** (argmax guard kept κ₄ intact; `E_warmup(15s)=38.70 mJ`).
| Tier (Phase 3B NSGA-II archive) | `k` (F0–F4) | Sensors (`has_ppg`) | `E` (mJ/ep, avg) | Cal ECE (raw→cal) | Brier (raw→cal) | HMM `(w, pp)` F0–F4 |
|---|---|---|---|---|---|---|
| **T0** (`tier0_acc_only`) | 26/8/15/8/10 | `ACC` (`False`) | `0.357–0.387` (`0.37`) | `0.079→0.051` | `0.496→0.487` | `(0/.15),(0/.3),(.25/.15),(.25/.15),(0/.15)` |
| **T1** (`tier1_non_optical`) | 14/20/16/14/11 | `ACC+EDA/TEMP` (`False`) | `0.552–4.362` (`2.05`) | `0.081→0.046` | `0.491→0.482` | `(0/.15),(0/.15),(0/.15),(0/0),(0/0)` |
| **T2** (`tier2_optical`) | 27/14/33/24/25 | **`PPG+...` (`True` 5/5)** | `77.79–81.87` (`80.29`) | `0.074→0.036` | `0.468→0.463` | `(.25/.3),(.25/.3),(.5/.3),(.25/.15),(.25/.3)` |

## Phase 4A OOF Results (`COUNTERFACTUAL ANALYTICAL ESTIMATES (RETROSPECTIVE RECORDING)`)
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

- **Switching (`A11b`)**: `26.77±14.28` switches/night, `12.36±7.07` cold PPG warm-ups/night. **PPG duty dropped** from SAQC `90.17%` → **`67.4%`** (`A11b`) / **`63.3%`** (`A10c`).
- **Full-Set `balanced` ref**: `81.90 mJ/ep`, PE κ₄=`0.3354`/MF1=`0.4750`/TST=`47.5m`/`f2=1.008`; HMM κ₄=`0.3321`/MF1=`0.4627`/TST=`45.2m`/`f2=0.971`.
- **A12 Non-Causal Ref**: `causal_hmm_0s` (`0s`) κ₄=`0.2918`/TST=`53.3m` vs `centered_5ep` (`60s`) κ₄=`0.3293`/TST=`49.2m` (`Δ=+0.0376`) vs `whole_night_11ep` κ₄=`0.3218`/TST=`51.0m` (`Δ=+0.0300`).
- **Honest Takeaways**:
  1. `A11b` beats matched-duty `A10a` (`+0.0446` HMM κ₄) & `A10b` (`+0.0283`), and beats `A11d` uncalibrated on energy (`−1.90 mJ/ep`, `−2.6%` PPG) at identical HMM κ₄=`0.3157` (Prop-2).
  2. **However, fixed `A10c_time_of_night_b6` (`51.69 mJ/ep`, `63.3%` PPG, zero chatter) outperformed `A11b` on both energy (`−3.68 mJ/ep`) and κ₄ (`+0.0062` PE, `+0.0032` HMM)**; `A11b` PE κ₄ also slightly trailed interpolated static anchor (`−0.0026`) while HMM beat it (`+0.0083`).
  3. **`static_tier2` (`k=14–33`, `80.29 mJ/ep`) achieved HMM κ₄=`0.3376`** (+0.0189 vs Phase 2 Full Set), so relative to `static_tier2` (`0.3376`), `A11b` HMM (`0.3157`, `Δ=−0.0219`) is just outside `−0.02` NI while `A10c` (`0.3189`, `Δ=−0.0187`) passes NI!
  4. `A11c_voi_utility` collapsed to near-always-on (`96.6%` T2, `77.78 mJ/ep`).
  5. `cascade_quantile_sweep.csv` (`3,780` rows; `A11b` inner span `5.58–54.34 mJ/ep`) saved in `OUTPUT_DIR/cascade/`.

## Key Artifacts & Tests
- **Code**: `configs/cascade.yaml`, `src/cascade/{tiers,gate,simulate}.py`, `run_cascade.py`, `main.py`, `tests/test_cascade_causality.py` (`7 passed in 0.73s`)
- **Outputs (`OUTPUT_DIR/cascade/`)**: `cascade_summary.json`, `cascade_quantile_sweep.{csv,json}`, `oof_predictions_a11b.parquet`, `live_progress.json`
- **Heavy / Checkpoints (`DATA_DIR/`)**: `cascade/routing_traces_a11b.parquet`, `checkpoints/cascade_tiers/fold{0..4}_tier{0,1,2}_*.pkl` (`15/15`)
