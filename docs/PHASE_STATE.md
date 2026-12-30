# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 3B (`optimize` — Nested Tri-Objective MOFS Engine)** — COMPLETE (2026-12-30, pending commit)
- Prior: **Phase 3A (`energy`, 77 feat / 13 DSP)** | **Phase 2 (`features`, 100 subj / 80,189 ep / 77 causal)** | **Phase 1 (`verify_data`, `6b0000a3...`)**

## Verified Environment & Phase 1–3A Anchor
- **Venv**: `CODE_DIR/.venv/bin/activate` (`Python 3.14.4`, `CUDA: True`, `RTX 4070 SUPER`, `MAX_WORKERS=16`)
- **Dataset Anchor**: `100` subj, `80,189` valid epochs, `77` causal features (`dreamt_causal_features.parquet`, `39.76 MB`), `5×3` `StratifiedGroupKFold` (`dreamt_cv_splits.json` SHA256 `6b0000a3...`)
- **Phase 2 Full-Set Anchor (4-class)**: `A4_lgbm_natural_cal` κ=`0.3181`, MF1=`0.3990`, TST=`46.34 m`, `f2=0.9643` | `A3_nonoptical` κ=`0.2717`, TST=`50.87 m`, `f2=1.0620`
- **Phase 3A Energy DAG** (`ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`; constants=`ASSUMPTION`; board=`PENDING`): `acc_only=0.3909 mJ/ep (f3=0.00477)` | `non_optical=4.3747 mJ/ep (f3=0.05341)` | `full_set=81.9017 mJ/ep (f3=1.000)` | Optical cliff **`+77.53 mJ/ep` (`18.72×` vs `non_opt`)**

## Verified Phase 3B Search Budget & Multi-Fidelity Setup
- **Budget**: `pop=48, gen=35, seeds=3, outer_folds=5` (`25,920` logical evals/EA method; `8×2` parallel threads; `search_lgbm n_est=60/max_bin=63` → Spearman `r(f1)=0.9758, r(f2)=0.9394` vs `n_est=120`; `final_lgbm n_est=200`).
- **Total Wall-Clock Runtime**: `nsga2=4.43 h` (`15,945 s`) | `moead=4.24 h` (`15,254 s`) | `comparators=14.38 h` (`51,782 s`) → **Total `23.05 h`** (`82,980 s`).
- **Unified Global Reference**: `ref_pt=(1.0, 1.5, 1.05)`, `ref_front_sz=277`, `ref_hv=0.19634` (`ref_hv_norm=0.12466`). `4,398` archive rows (`4,282` unique masks); `f3` span **`0.00294–0.99997`** (`0.2406–81.8997 mJ/ep`); **`49.2%`** non-optical (`f3<=0.06`), **`39.5%`** ACC-like (`f3<=0.01`).

## Phase 3B Unified HV / IGD / Stability / Operating Point (15 runs/EA, 0 fallbacks, nRF/Ap4 15/15 PASS)
| Method | Evals / Uniq | Hit% (In/X) | HV / `hv_norm` | IGD | Jaccard | Sel `k` / `f3` (`mJ/ep`) | Test PE κ₄ / MF1 / `f2` / TST | Test HMM κ₄ / `f2` / TST |
|---|---:|---:|---:|---:|---:|---|---|---|
| **`nsga2`** (proposed) | 25920 / 24591 | `4.9 / 5.1%` | `0.16650 / 0.10571` | **`0.03579`** | `0.2245` | **`10.3 / 0.0682` (`5.59`)** | `0.2820 / 0.3550 / 1.0269 / 47.49m` | `0.2605 / 1.0067 / 48.73m` |
| **`moead`** | 25920 / 20658 | `20.3 / 20.3%` | **`0.16721 / 0.10616`** | `0.04002` | **`0.2699`** | `18.0 / 0.0687` (`5.63`) | **`0.2874 / 0.3636 / 1.0240 / 47.54m`** | `0.2626 / 1.0201 / 49.61m` |
| **`nsga2_no_mod_mut`** (A8c) | 25920 / 23745 | `5.3 / 8.4%` | `0.16548 / 0.10507` | `0.03464` | `0.2281` | `10.1 / 0.1313` (`10.75`) | `0.2814 / 0.3535 / 1.0182 / 48.01m` | `0.2587 / 1.0049 / 49.19m` |
| **`nsga2_additive`** (A8b) | 25920 / 23501 | `4.9 / 9.3%` | `0.16465 / 0.10454` | `0.03570` | `0.2031` | `11.1 / 0.2073` (`16.98`) | `0.2841 / 0.3628 / 1.0266 / 47.65m` | `0.2651 / 1.0242 / 49.99m` |
| **`nsga2_no_night`** (A8a) | 25920 / 23343 | `5.4 / 9.9%` | `0.15519 / 0.09853` | `0.05064` | `0.2303` | `10.9 / 0.1941` (`15.90`) | `0.2841 / 0.3624 / 1.0304 / 47.80m` | `0.2689 / 1.0214 / 48.55m` |
| **`random`** (matched) | 8239 / 8155 | `1.0 / 1.0%` | `0.15742 / 0.09995` | `0.04973` | — | — | — | — |
| `mrmr`/`l1`/`greedy` (×4) | 60 rows | — | `0.12993 / 0.08250` | `0.25847` | — | stuck `k=43/52, f3<=0.0534` | — | — |

- **Prop-1 (`nsga2` vs A8c `p_mod=0`)**: `+0.00102` HV, **`1.92×` lower selected energy** (`5.59` vs `10.75 mJ/ep`), `+0.0006` PE κ₄.
- **DAG vs Additive (`nsga2` vs A8b)**: **`3.04×` lower selected energy** (`5.59` vs `16.98 mJ/ep`).
- **Night Objective (`nsga2` vs A8a)**: `+0.01131` HV, `−29%` IGD, **`2.84×` lower selected energy** (`5.59` vs `15.90 mJ/ep`).
- **Natural vs Balanced (inner F0–4)**: `full_set` `f2=1.0120` vs `1.1474` (`+0.1354`); `nsga2_sel` `f2=1.0147` vs `1.4294` (`+0.4148`, κ₄ `0.2893` vs `0.2357`).
- **MC 500-draw indep ±50% (empirical archive)**: `nsga2` (`923` masks) `tau=0.9969`, overall flip `0.15%`, within-tier `0.58%` | `moead` (`763`) `tau=0.9916`, flip `0.42%`, within-tier `2.01%` | `comparators` (`2,608`) `tau=0.9977`, flip `0.12%`, within-tier `0.57%` | Canonical tiers: `tau=1.000` (`100%` surv).

## Key Artifacts & Tests
- **Code**: `configs/search.yaml`, `src/search/{operators,mofs}.py`, `run_{nsga2,moead,mofs_comparators}.py`, `main.py`, `tests/test_search_operators.py` (`6 passed in 0.09s`)
- **Summaries (`OUTPUT_DIR/search/`)**: `mofs_summary_{nsga2,moead,random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut}.json`, `live_progress.json`
- **Archives (`DATA_DIR/search/`)**: `mofs_archive_{nsga2,moead,random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut}.parquet` (`544 KB` total)
