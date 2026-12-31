# SleepEnergyMO — Project State (Single Source of Truth)

## Release Architecture & Rollups
- **Version 1 — Frozen Core ([`docs/releases/v1.md`](releases/v1.md)):** `v1.0`–`v1.6` (`tag: v1.0.0`, snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Version 2 — DREAMT Upgrades ([`docs/releases/v2.md`](releases/v2.md)):** **`v2.1`** (`v2.1.0`), **`v2.2`** (`v2.2.0`), **`v2.3`** (`v2.3.0`), **`v2.4`** (`v2.4.0`, `65/65` pytest); `v2.5` planned toward **`v2.5.0` Freeze**.
- **Version 3 — NSRR MESA ([`docs/releases/v3.md`](releases/v3.md)):** `v3.1`–`v3.2` planned toward **`v3.2.0` Freeze** (held untouched until `v2.5.0`).
- **Active Next RFC:** [`RFC-v2.5`](rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md) (`v2.5.0` Freeze + interactions + DOIs).
- **Env / Cohort:** `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj (`55F/45M`, `49/100` zero-N3) / `80,189` ep / `77` causal feat (split SHA256 `6b0000a3...`).

## `v1.0`–`v1.6` Frozen Metrics (`v1.0.0`, `N=100`, `80,189` Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2=`PENDING`).*
- **`Full-77` (LightGBM+HMM, `0s`, `81.90 mJ/ep`)**: PE κ₄=`0.3181` (ECE=`0.0462`) | HMM κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, TST=`45.07m`.
- **DAG & `v1.3` MOFS**: `+73.0 mJ/ep` optical cliff; Additive vs. DAG τ=`0.76853` (`28/45` dom.); ±50% MC flip `0.58%` (`nsga2`) / `2.01%` (`moead`).
- **Cascade (`v1.4` 3-tier ref `532,736 B` Fl)**: `static_tier0` (`0.37 mJ`) `0.2787` | `static_tier1` (`2.05 mJ`) `0.2758` | **`static_tier2`** (`80.29 mJ`) **`0.3376`**, MF1=`0.4492`.
- **DL Baselines (`v1.5`)**: Local `Causal1DTCN` `0.2715` / `CNNBiGRU` `0.3106` (nRF SRAM FAIL). DGX A100 `SleepPPGNet_BVP` `0.2704` / `BVP+ACC` `0.3100` / `STFT_UNet` `0.3241`.
- **Stats (`OUTPUT_DIR/stats/`, `n_boot=5,000`)**: Friedman κ₄ `p=1.24e-15`; `static_tier2` vs `SleepPPGNet_BVP_ACC` `p_holm=0.0105`; NI `A11b` vs `Full-77` `p_NI=0.0236`; OSA `r=-0.2260, p=0.0238`.

## `v2.1` Completed (`v2.1.0`, [`RFC-v2.1`](rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md))
- **2T vs 3T (`N=100` paired):** **`SIMPLIFY_2TIER`** (Wilcoxon **`p=0.036244`**).
- **`A11b_v2_dwell`** (`D_min=40, off=10`, `52.46 mJ`): κ₄=**`0.32389`**, subj=**`0.30161`**, MF1=**`0.43228`**, `8.64` wu, `16.55%` buf, md-CVaR=`-0.10778`.
- `A10c B=6` (`53.71 mJ`, `tr∩te=0`): `0.32331` (`1.80` wu, `3.37%` buf) | `periodic_B60` `0.30628` | `periodic_B12` `0.29009` | `random` `0.28627`.

## `v2.2` Implemented (`v2.2.0`, `OUTPUT_DIR/search_v2/`, [`RFC-v2.2`](rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md))
- **Unified `[1.0, 1.5, 1.05]` (`ref_front=276`):** `moead` `hv=0.167208` | `nsga2` `hv=0.166500` (**`igd+=0.023658`**) | `random_eq25920` `0.157469` | `greedy_dag_alpha` `0.134091` | `cafs_greedy` `0.113609`.

## `v2.3` Implemented (`v2.3.0`, `OUTPUT_DIR/dl_baselines_v2/`, [`RFC-v2.3`](rfcs/RFC-v2.3-fair-dl-baselines.md))
- **DGX A100 (`3,270.82 s`):** `SleepPPGNet_Causal_Weighted` κ₄=`0.31135`, MF1=`0.35506` (`ECE=0.1137`) | `STFT_UNet_Weighted` `0.31021` (Mem FAIL) | `SleepPPGNet_NonCausal_BVP_ACC` **`0.32602`** (Lat FAIL `1,712 ms`).

## `v2.4` Implemented (`v2.4.0`, `OUTPUT_DIR/hw_sweep/`, [`RFC-v2.4`](rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md))
- **2-Tier Cortex-M4F `soa_int16` (`+D_min=40/off=10 + HMM`, NO Tier 1):** Flash=**`355,876 B`** (`-33.2%` vs `v1.4` `532,736 B`), `100.0%` match (`dK=0.0`, `ΔECE=0.0053/0.0012`).
- **Complete Runtime SRAM:** **`31,574 B`** (`0` static + `236` stack + `22,784` rings + `8,522` scratch + `32` HMM) → nRF **`12.04%` PASS** / Apollo4-1MB **`3.01%` PASS**.
- **Latency (mean/worst):** nRF `64 MHz` T0 `3.58/3.91 ms`, T2 `13.76/14.07 ms`, both **`14.96 ms` PASS**; Apollo4 `96 MHz` both **`9.98 ms` PASS**.
- **Causal PPG Sweep (`188.66 s`, `N=100`):** `64→32→25 Hz` κ₄=`0.31169→0.31206→0.31224` (`SQI 99.26%`), `A11b_v2_dwell` `52.94→30.54→25.63 mJ/ep` (`-51.6%`); `25 Hz` watch `81.2/76.7/72.7` nt, ring `27.1/25.6/24.2` nt (`+0/+50/+100 µW`).
- **Bench Harness:** `firmware/nrf52840_bench/` compile-clean + `scripts/import_ppk2.py` (`PPK2 PENDING`).

## `v3.1`–`v3.2` MESA Status (Untouched Until `v2.5.0` Freeze)
- `1,151` EDFs / `1,030` matched of `1,835` official overlap rows; `2,056` XMLs + `2,159` actigraphy ready (`MESA_DIR`).

## Open TODOs
- Run `v2.5` (`v2.5.0` Freeze + sleep-arch estimator + `Sex×Method`/`OSA×Method` + DOIs + `a11d_entropy_uncal` paired test + refreshed figs/tables).
