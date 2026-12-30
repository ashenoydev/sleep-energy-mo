# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 5A (Local RTX 4070 SUPER Sequence DL Baselines & Raw 64 Hz Export)** — COMPLETE (2026-12-31, pending commit)
- Prior: **Phase 4B (`c_export`)** | **Phase 4A (`cascade`, `1,773s`)** | **Phase 3B (`optimize`, `23.05h`)** | **Phase 3A (`energy`, 77/13)** | **Phase 2 (`features`, 100 subj / 80,189 ep / 77 causal)** | **Phase 1 (`6b0000a3...`)**

## Verified Phase 1–4A Anchor
- **Env / Cohort**: `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), `100` subj, `80,189` ep, `77` causal feat, `5×3` SGKF (`6b0000a3...`).
- **Phase 2 Full-77**: `A4_lgbm_natural_cal` PE κ₄=`0.3181` (TST=`46.34m`, ECE=`0.0462`), HMM(0s) κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07m`.
- **Phase 3A/3B**: `acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep` (`ASSUMPTION`; PPK2=`PENDING`); `nsga2` κ₄=`0.2820`.
- **Phase 4A 5-Fold Cascade** (`15/15` `temperature_scaling`, `15/15` ckpts in `DATA_DIR/checkpoints/cascade_tiers/`, `E_warmup=38.70 mJ`):
  - `static_tier0` (`0.37 mJ/ep`): HMM κ₄=`0.2787` | `static_tier1` (`2.05 mJ/ep`): HMM κ₄=`0.2758` | `static_tier2` (`80.29 mJ/ep`): HMM κ₄=`0.3376`, MF1=`0.4492`, TST=`45.6m`.
  - `A10c_time_of_night_b6` (`51.69 mJ/ep`, `63.3%` T2): HMM κ₄=`0.3189`, MF1=`0.4402`, TST=`46.3m`.
  - `A11b_entropy_cal_sqi` (`55.37 mJ/ep`, `T0/1/2=4.8/27.8/67.4%`, `12.36` wu/night): HMM κ₄=`0.3157`, MF1=`0.4299`, TST=`44.4m`.
  - `A11c_voi_utility` (`77.78 mJ/ep`, `96.6%` T2): HMM κ₄=`0.3392` | `A11d_entropy_uncal` (`57.27 mJ/ep`, `70.0%` T2): HMM κ₄=`0.3157`.

## Verified Phase 4B Diagnostics & ARM Cortex-M4F Export (`OUTPUT_DIR/cascade/`)
- **Calibration (pooled OOF pre→post)**: T0 ECE `0.0637→0.0602`, T1 `0.0785→0.0530`, T2 `0.0609→0.0409` (MCE `0.2856→0.0689`).
- **Buffer-Fill Tax**: `A11b` `12.36` wu/night (`478.33 mJ/night`), `21.43%` T2 in buf | `A10c` `1.81` wu/night (`70.05 mJ/night`), `3.39%` T2 in buf.
- **Prop 2 (5,000-rep bootstrap)**: subj (`n=400`) Spearman `r=+0.1188` (`p=0.0174`, CI `[+0.0201,+0.2122]`); grid (`n=80`) `r=+0.1883` (`p=0.0944`).
- **Robustness (5 seeds, CVaR-10% κ₄ drop)**: PPG `20%`: `T2=-0.0412`, `A10c=-0.0257`, `A11b=-0.0233` | motion+drift `20%`: `T2=-0.0423`, `A10c=-0.0338`, `A11b=-0.0575`.
- **Cortex-M4F Export (`c_export`, Fold-0, `-Os -mcpu=cortex-m4`)**:
  - `naive_unrolled_fp64`: `4,369,304 B` Flash (FAIL both) | `soa_fp32`: `814,896 B` (`5.36×`), `0 B` SRAM (Apollo4 PASS, nRF52840 `103.6%` avail FAIL).
  - **`soa_int16`**: `532,736 B` (`8.20×`), `0 B` SRAM (`100.0%` match, `dK=0.0`) — **nRF52840 `67.7%` avail (PASS), Apollo4 `25.4%` (PASS)**.
- **PPK2 Hardware Traces**: `PENDING` (`scripts/import_ppk2.py`).

## Verified Phase 5A Local DL Baselines (`OUTPUT_DIR/dl_baselines/`, 5 folds, 100 subj / 80,189 ep)
- **Run env**: RTX 4070 SUPER (`cuda`, `torch.bfloat16`), `epochs=60` (early stop on inner val), `bs=16`, `lr=1e-3`, `in_dim=154` (77 feat + 77 mask), total wall **`141.42s`**, peak VRAM **`177.16 MB`**.
- **`Causal1DTCN`** (`decision_delay_sec=0`, wall `48.71s`, best ep `[13,8,7,13,15]`):
  - 4-class cal: pooled κ₄=**`0.27154`**, MF1=**`0.39047`**, BalAcc=`0.37833`, wF1=`0.60817` | subj κ₄=**`0.25372±0.14472`**, MF1=`0.33936±0.07945`.
  - Endpoints & Cal: TST MAE=**`55.725m`**, WASO=`43.075m`, SOL=`18.545m`, SE=`14.158%`, REM=`10.846%`, N3=`4.033%` | ECE **`0.08016→0.04487`**, Brier `0.51499→0.50304`.
  - 3-class cal: pooled κ₃=`0.29827`, MF1=`0.48589`.
  - Footprint & Energy: `238,948` params, `236,352` MACs/ep (`472,704` FLOPs), inf=`0.109667 mJ/ep`, total=**`82.010824 mJ/ep`** (`25.378` nights `+0uW` / `24.922` `+50uW` / `24.482` `+100uW`), lat=`29.683 ms`.
  - Flash/SRAM est.: INT8 `239,204 B` / `6,144 B` act (**nRF52840 PASS `47.81%/60.31%`, Apollo4 PASS `27.03%/7.06%`**); FP32 `955,792 B` / `24,576 B` act (nRF52840 FAIL, Apollo4 PASS).
- **`CNNBiGRU`** (`decision_delay_sec=whole_night`, wall `92.41s`, best ep `[11,31,15,15,20]`):
  - 4-class cal: pooled κ₄=**`0.31060`**, MF1=**`0.42166`**, BalAcc=`0.40638`, wF1=`0.62678` | subj κ₄=**`0.29107±0.16521`**, MF1=`0.36316±0.09126`.
  - Endpoints & Cal: TST MAE=**`55.075m`**, WASO=`43.885m`, SOL=`22.940m`, SE=`13.947%`, REM=`10.476%`, N3=`4.549%` | ECE **`0.11071→0.03782`**, Brier `0.50860→0.48793`.
  - 3-class cal: pooled κ₃=`0.34082`, MF1=`0.52204`.
  - Footprint & Energy: `211,428` params, `209,600` MACs/ep (`419,200` FLOPs), inf=`0.097254 mJ/ep`, total=**`81.998411 mJ/ep`** (`25.382` nights `+0uW` / `24.926` `+50uW` / `24.486` `+100uW`), lat=`28.429 ms`.
  - Flash/SRAM est.: INT8 `211,684 B` / `215,168 B` act (**nRF52840 FAIL SRAM `140.05%`, Apollo4 PASS `25.72%/14.48%`**); FP32 `845,712 B` / `860,672 B` act (nRF52840 FAIL, Apollo4 PASS).

## Phase 5B DGX Export (`DATA_DIR/dgx_export/`)
- `dreamt_raw_64hz_f16.npz`: shape **`(80189, 4, 1920)`** `float16` (`BVP, ACC_X, ACC_Y, ACC_Z`), `100` subj / `80,189` ep, `nan_pct=0.0%`, **`exact_1to1_features_match=true`**, **`exact_80189_check=true`**.
- Size: **`326,687,320 B` (`311.553 MB`)**, export wall `187.89s` (`save_compressed=20.06s`).
- SHA256: **`57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83`** (sidecar & meta verified).

## Key Phase 5A Artifacts & Tests
- **Code**: `src/models/dl_feature_seq.py`, `run_dl_local.py`, `dgx_bundle/prepare_raw_tensors.py`, `main.py` (`--stage dl_local`), `tests/test_dl_local_causality.py` (`4 passed in 1.65s`).
- **Outputs**: `OUTPUT_DIR/dl_baselines/{dl_local_summary.json, oof_preds_dl_local.parquet, live_progress.json, per_subject_*.csv}`, `DATA_DIR/checkpoints/dl_local/{Causal1DTCN,CNNBiGRU}_fold{0..4}.pt`, `DATA_DIR/dgx_export/dreamt_raw_64hz_f16.{npz,npz.sha256,_meta.json}`.