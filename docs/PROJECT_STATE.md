# SleepEnergyMO — Project State (Single Source of Truth)

## Current Release & Governance
- **Frozen Baseline**: **`v1.0.0`** (DREAMT v2.2.0 Core; preserves legacy git tags `phase0`–`phase6`, snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Latest Completed Milestone**: **`v2.1.0`** (`tag: v2.1.0`, RFC-001 merged on `main`, `49` pytest tests passing).
- **Active Next Milestone**: **`v2.2`** (Equal-budget MOFS baselines & formal DAG/Prop 1–2 proofs; see `docs/ROADMAP.md`).
- **Env / Cohort**: `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj / `80,189` ep / `77` causal feat (`mixed_epochs 12,816→233`; offset discontinuity `S027, S048, S077`; split SHA256 `6b0000a3...`).

## `v1.0.0` Frozen Metrics (DREAMT `N=100`, `80,189` Identical Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2=`PENDING`).*
- **`Full-77` (LightGBM+HMM, `0s`, `81.90 mJ/ep`)**: PE κ₄=`0.3181` (TST=`46.34m`, ECE=`0.0462`) | HMM pooled κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, TST=`45.07m`.
- **MOFS & Energy DAG**: Additive vs. DAG τ=`0.76853` (`28/45` dom.); ±50% MC flip `0.58%` (`nsga2`) / `2.01%` (`moead`); `random`=`8,239` 1-seed vs `25,920` 3-seed evals.
  - Stability (`raw / mod / DSP` Jaccard | per-seed HV): `nsga2` `0.225/0.876/0.696 | 0.3127`; `moead` `0.270/1.000/0.830 | 0.3138`; `random` `—/0.683/0.599 | 0.3059`.
- **Causal 3-Tier Cascade (`15/15` `temp_scaling`, `E_warmup=38.70 mJ`, `soa_int16=532,736 B` Fl / `0 B` static SRAM, nRF52840 `67.7%` PASS, Apollo4 `25.4%` PASS, `dK=0.0`)**:
  - `static_tier0` (`0.37 mJ/ep`): HMM κ₄=`0.2787` | `static_tier1` (`2.05 mJ/ep`): HMM κ₄=`0.2758` | **`static_tier2`** (`80.29 mJ/ep`): HMM κ₄=`0.3376`, subj=`0.3136±0.1558`, MF1=`0.4492`, TST=`45.63m`.
  - **`A10c B=6`** (`51.69 mJ/ep`, `63.3%` T2, `1.81` wu/nt, `3.38%` buf): HMM κ₄=`0.3189`, subj=`0.2834±0.1500`*, MF1=`0.4402`, TST=`46.25m`, md-CVaR=`-0.0338`.
  - **`A11b`** (`55.37 mJ/ep`, `67.4%` T2, `12.36` wu/nt, `21.43%` buf): HMM κ₄=`0.3157`, subj=`0.2922±0.1433`, MF1=`0.4299`, TST=`44.44m`, md-CVaR=`-0.0575`.
- **Deep Learning Baselines**:
  - Local (`RTX 4070 SUPER`, `141.4s`): `Causal1DTCN` κ₄=`0.2715` (`82.01 mJ/ep`) | `CNNBiGRU` (night, nRF SRAM FAIL `140.1%`) κ₄=`0.3106` (`82.00 mJ/ep`).
  - DGX (`NVIDIA A100-SXM4-40GB`, `52m10s`, `bf16`): `SleepPPGNet_BVP` κ₄=`0.2704` (`94.29 mJ/ep`, `1,682 ms` FAIL) | `SleepPPGNet_BVP_ACC` κ₄=`0.3100` (`94.70 mJ/ep`, `1,712 ms` FAIL) | `STFT_UNet_BVP_ACC` (night, MCU FAIL) κ₄=`0.3241` (`82.34 mJ/ep`).

## `v2.1.0` Cascade Upgrade (RFC-001, `2tier + blend_t0_short_ppg`, MESA Untouched)
- **2-Tier vs 3-Tier (`N=100` paired)**: **`SIMPLIFY_2TIER`** (`3T−2T` mean Δsubj κ₄=`-0.00473`, med=`-0.00549`, Wilcoxon **`p=0.036244`**, ΔE=`+0.1742 mJ/ep`).
- **Dwell Sweep @ 60% (`2T + blend_t0_short_ppg`, `min_off=10`)**: `D_min=20` κ₄=`0.32044` (`10.74` wu, `20.00%` buf, `53.34 mJ`) | **`D_min=40` κ₄=`0.32389` (`8.64` wu, `16.55%` buf, `52.46 mJ`)** | `D_min=60` κ₄=`0.31609` (`7.39` wu, `14.09%` buf, `52.75 mJ`).
- **Matched ~50–55 mJ/ep Curves (`63` rows, `886.68 s`, `D_min=40, off=10`)**:
  - **`A11b_v2_dwell`** (`52.46 mJ`, `64.7%`): κ₄=**`0.32389`**, subj=**`0.30161`**, MF1=**`0.43228`**, TST=`45.12m`, `8.64` wu, `16.55%` buf, md-CVaR=`-0.10778`.
  - `A10c B=6` (`53.71 mJ`, `66.7%`, `tr∩te=0`): κ₄=`0.32331`, subj=`0.30133`, MF1=`0.42808`, TST=`43.91m`, `1.80` wu, `3.37%` buf, md-CVaR=`-0.05184`.
  - `periodic_B60` (`49.87 mJ`): κ₄=`0.30628` | `periodic_B12` (`50.47 mJ`): κ₄=`0.29009` | `random_bernoulli` (`57.57 mJ`, `99.43%` buf): κ₄=`0.28627`.
- **Drift-Resilient Motion-SQI (`50%`, 2T)**: `raw=-0.04764` vs `drift_mad_v2=-0.04739` (`+0.00025`).

## `v1.0.0` Statistical Suite (`OUTPUT_DIR/stats/`, `n_boot=5,000`)
- **Primary NI (`δ=-0.02` subj κ₄) & TST TOST (`±5.0m`)**: `A11b` vs `Full-77` `p_NI=0.0236` (FAIL) / TOST `0.0296` (PASS); `A11b` vs `static_tier2` `p_NI=0.5192` / TOST `0.0035`.
- **vs DGX DL**: `static_tier2` beats `SleepPPGNet_BVP_ACC` (`p_holm=0.0105`). **Friedman**: κ₄ `p=1.24e-15` (`CD=1.51`). **OSA AHI vs `A11b` duty**: `r=-0.2260`, `p=0.0238`.

## `v3.0` NSRR MESA Download Status (Untouched Until `v2.0.0` Freeze)
- **Status**: Downloading — `1,151` EDFs / `1,030` matched of `1,835` official overlap rows; `2,056` NSRR XMLs + `2,159` actigraphy + overlap CSV ready under `MESA_DIR`. CLI stages `mesa_audit`, `mesa_extract`, `mesa_eval` scaffolded in `main.py`.

## Open TODOs
- Execute `v2.2`–`v2.5` toward `v2.0.0` freeze (equal-budget MOFS, fair DGX DL, 2-tier Cortex-M4F SRAM/latency, PPG rate sweep, interaction stats).
- Verify primary citations/DOIs in `docs/related_work.md` & Table 5 (`DREAMT`, `SleepPPG-Net`, `STFT-UNet`, `Static MOFS`).
- Nordic PPK2 benchtop power traces (`scripts/import_ppk2.py`) — `PENDING` (`v2.4`).
