# SleepEnergyMO — Project State (Single Source of Truth)

## Release Architecture & Rollups
- **Version 1 — Frozen Core ([`docs/releases/v1.md`](releases/v1.md)):** `v1.0`–`v1.6` (`tag: v1.0.0`, preserves legacy `phase0`–`phase6`; snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Version 2 — DREAMT Upgrades ([`docs/releases/v2.md`](releases/v2.md)):** **`v2.1`** (`v2.1.0`), **`v2.2`** (`v2.2.0`, PR #2 `3d5cab8`), **`v2.3`** (`v2.3.0`, A100 DL parity complete); `v2.4`–`v2.5` planned toward **`v2.5.0` Freeze**.
- **Version 3 — NSRR MESA ([`docs/releases/v3.md`](releases/v3.md)):** `v3.1`–`v3.2` planned toward **`v3.2.0` Freeze** (held untouched until `v2.5.0`).
- **Active Next RFC:** [`RFC-v2.4`](rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md) (2-tier MCU runtime SRAM + PPG rate sweep + PPK2).
- **Env / Cohort:** `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj (`55F/45M`, `49/100` zero-N3) / `80,189` ep / `77` causal feat (`mixed 12,816→233`; offset flags `S027, S048, S077`; split SHA256 `6b0000a3...`).

## `v1.0`–`v1.6` Frozen Metrics (`v1.0.0`, `N=100`, `80,189` Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2=`PENDING`).*
- **`Full-77` (LightGBM+HMM, `0s`, `81.90 mJ/ep`)**: PE κ₄=`0.3181` (ECE=`0.0462`) | HMM κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, TST=`45.07m`.
- **DAG & `v1.3` MOFS**: `+73.0 mJ/ep` optical cliff; Additive vs. DAG τ=`0.76853` (`28/45` dom.); ±50% MC flip `0.58%` (`nsga2`) / `2.01%` (`moead`).
- **Cascade & Cortex-M4F (`soa_int16=532,736 B` Fl / `0 B` static SRAM, nRF `67.7%` PASS, Apollo4 `25.4%` PASS, `dK=0.0`)**:
  - `static_tier0` (`0.37 mJ`): `0.2787` | `static_tier1` (`2.05 mJ`): `0.2758` | **`static_tier2`** (`80.29 mJ`): **`0.3376`**, MF1=`0.4492`.
  - `A10c B=6` (`51.69 mJ`, `1.81` wu/nt, `3.38%` buf): `0.3189` | `A11b` (`55.37 mJ`, `12.36` wu/nt, `21.43%` buf): `0.3157`, md-CVaR=`-0.0575`.
- **DL Baselines**: Local `Causal1DTCN` `0.2715` (`82.01 mJ`) / `CNNBiGRU` `0.3106` (nRF SRAM FAIL `140.1%`). DGX A100 `SleepPPGNet_BVP` `0.2704` (`1,682 ms` FAIL) / `BVP+ACC` `0.3100` (`1,712 ms` FAIL) / `STFT_UNet` `0.3241` (MCU FAIL).
- **Stats (`OUTPUT_DIR/stats/`, `n_boot=5,000`)**: Friedman κ₄ `p=1.24e-15` (`CD=1.5098`); `static_tier2` vs `SleepPPGNet_BVP_ACC` `p_holm=0.0105`; NI `A11b` vs `Full-77` `p_NI=0.0236` / TOST `0.0296`; OSA AHI vs duty `r=-0.2260, p=0.0238`; `N=97` shift `<0.001`.

## `v2.1` Completed (`tag: v2.1.0`, [`RFC-v2.1`](rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md))
- **2T vs 3T (`N=100` paired):** **`SIMPLIFY_2TIER`** (`3T−2T` med=`-0.00549`, Wilcoxon **`p=0.036244`**).
- **Matched ~50–55 mJ/ep (`2tier + blend_t0_short_ppg`, `D_min=40, off=10`, `63` rows, `886.68 s`):**
  - **`A11b_v2_dwell`** (`52.46 mJ`): κ₄=**`0.32389`**, subj=**`0.30161`**, MF1=**`0.43228`**, `8.64` wu, `16.55%` buf, md-CVaR=`-0.10778`.
  - `A10c B=6` (`53.71 mJ`, `tr∩te=0`): `0.32331` (`1.80` wu, `3.37%` buf) | `periodic_B60` `0.30628` | `periodic_B12` `0.29009` | `random` `0.28627`.

## `v2.2` Implemented (`v2.2.0`, `OUTPUT_DIR/search_v2/`, [`RFC-v2.2`](rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md))
- **Unified Reference (`[1.0, 1.5, 1.05]`, `ref_front=276`, `15,956.82 s`):** `moead` `hv=0.167208` (`igd+=0.025908`) | `nsga2` `hv=0.166500` (**`igd+=0.023658`**) | `random_eq25920` `0.157469` (`igd+=0.044671`) | `greedy_dag_alpha` `0.134091` | `cafs_greedy` `0.113609` | `mi_topk` `0.112489` | `mrmr` `0.105017` | `rfe` `0.052917` | `l1_topk` `0.033632`.

## `v2.3` Implemented (`v2.3.0`, `OUTPUT_DIR/dl_baselines_v2/`, [`RFC-v2.3`](rfcs/RFC-v2.3-fair-dl-baselines.md))
- **DGX `NVIDIA A100-SXM4-40GB` (`3,270.82 s`, `100` subj / `80,189` ep / `0` nulls):** `SleepPPGNet_Causal_Weighted` κ₄=`0.31135`, MF1=`0.35506` (`3c`: `0.34695`/`0.47432`, ECE=`0.11373`, `94.70 mJ`, Mem PASS/Lat FAIL) | `STFT_UNet_Weighted` κ₄=`0.31021`, MF1=`0.34254` (`82.34 mJ`, Mem FAIL/Lat PASS) | `SleepPPGNet_NonCausal_BVP_ACC` κ₄=`0.32602` (`+0.01607` vs causal), MF1=`0.34612` (`3c`: `0.35878`/`0.47043`, ECE=`0.01721`, `98.63%` nRF SRAM, Lat FAIL).

## `v3.1`–`v3.2` MESA Download Status (Untouched Until `v2.5.0` Freeze)
- `1,151` EDFs / `1,030` matched of `1,835` official overlap rows; `2,056` NSRR XMLs + `2,159` actigraphy + overlap CSV ready (`MESA_DIR`).

## Open TODOs
- Run `v2.4` (2-tier MCU runtime SRAM + PPG rate sweep + PPK2) and `v2.5` (`v2.5.0` Freeze + DOIs + `a11d_entropy_uncal` paired test).
