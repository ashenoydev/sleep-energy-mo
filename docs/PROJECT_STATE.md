# SleepEnergyMO — Project State (Single Source of Truth)

## Release Architecture & Rollups
- **Version 1 — Frozen Core ([`docs/releases/v1.md`](releases/v1.md)):** `v1.0`–`v1.6` (`tag: v1.0.0`, snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Version 2 — DREAMT Upgrades ([`docs/releases/v2.md`](releases/v2.md)):** **FROZEN at `v2.5.0`** (`v2.1`–`v2.5`, snapshot `OUTPUT_DIR/releases/v2.5.0/`, `30` files, `29/29` SHA256 OK, **`72/72` pytest**).
- **Version 3 — Second-Round Review Hardening ([`docs/releases/v3.md`](releases/v3.md)):** `v3.1`–`v3.4` (`PLANNED` toward **`v3.4.0` Freeze**; **Zero MESA Touched**).
- **Version 4 — NSRR MESA External Validation ([`docs/releases/v4.md`](releases/v4.md)):** `v4.1`–`v4.2` (`PLANNED` toward **`v4.2.0` Freeze**; **STROBE + TRIPOD+AI**; held until `v3.4.0` freeze).
- **Target Venues & Env:** **`IEEE JBHI` / `AHLI CHIL (PMLR)`** · `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj (`55F/45M`, `49/100` zero-N3) / `80,189` ep / `77` causal feat (split SHA256 `6b0000a3...`).

## `v1.0`–`v1.6` Frozen Anchor (`v1.0.0`, `N=100`, `80,189` Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2=`PENDING`).*
- **`Full-77` (LightGBM+HMM, `0s`, `81.90 mJ/ep`)**: PE κ₄=`0.3181` (ECE=`0.0462`) | HMM κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, TST=`45.07m`.
- **DAG & `v1.3` MOFS**: `+73.0 mJ/ep` optical cliff; Additive vs. DAG τ=`0.76853` (`28/45` dom.).
- **Cascade (`v1.4` 3-tier ref `532,736 B` Fl)**: `static_tier0` (`0.37 mJ`) `0.2787` | `static_tier1` (`2.05 mJ`) `0.2758` | **`static_tier2`** (`80.29 mJ`) **`0.3376`**, MF1=`0.4492`.
- **DL (`v1.5`)**: `Causal1DTCN` `0.2715` / `CNNBiGRU` `0.3106` (SRAM FAIL) | DGX `SleepPPGNet_BVP` `0.2704` / `BVP+ACC` `0.3100` / `STFT_UNet` `0.3241`.

## `v2.1`–`v2.5` Frozen Summary (`v2.5.0`, `OUTPUT_DIR/releases/v2.5.0/`)
- **`v2.1` (`v2.1.0`, [`RFC-v2.1`](rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md)):** `SIMPLIFY_2TIER` (`p=0.036244`); **`A11b_v2_dwell`** (`D_min=40, off=10`, `52.46 mJ`) κ₄=**`0.32389`**, subj=`0.30161`, `8.64` wu, `16.55%` buf, md-CVaR=`-0.10778`.
- **`v2.2` (`v2.2.0`, [`RFC-v2.2`](rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md)):** Equal-budget `25,920` MOFS (`ref=[1.0,1.5,1.05]`): `moead` `hv=0.16721` | `nsga2` `hv=0.16650` (**`igd+=0.02366`**) | `random_eq25920` `0.15747` | `cafs_greedy` `0.11361`.
- **`v2.3` (`v2.3.0`, [`RFC-v2.3`](rfcs/RFC-v2.3-fair-dl-baselines.md)):** DGX A100: `SleepPPGNet_Causal_Wtd` κ₄=`0.31135`, MF1=`0.35506` (`ECE=0.1137`) | `STFT_UNet_Wtd` `0.31021` (Mem FAIL) | `NonCausal` `0.32602` (`+0.01607`, Lat FAIL `1,712 ms`).
- **`v2.4` (`v2.4.0`, [`RFC-v2.4`](rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md)):** 2-tier Cortex-M4F **`355,876 B` Fl (`-33.2%`)**, **`31,574 B` complete SRAM** (`12.04%` nRF / `3.01%` Apollo4), **`14.96/9.98 ms`** worst lat; `25 Hz` causal PPG **`25.63 mJ/ep` (`-51.6%`)**, `81.2/76.7/72.7` watch & `27.1/25.6/24.2` ring nt (`PPK2 PENDING`).
- **`v2.5` (`v2.5.0`, [`RFC-v2.5`](rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md)):** `22`-method `3c/4c` stats (`n_boot=5,000, n_perm=5,000`):
  - A priori `-0.02` NI: `A11b_v2_dwell` vs `Full-77` **`p=0.00144`** (PASS) & vs `T2` **`p=0.03267`** (PASS).
  - Optical REM F1 (`P/S`): `T0 0.063/0.042` → `A11b v2 0.292/0.200` → `T2 0.342/0.238`.
  - Sleep-trend `TST` MAE (`T2`): hard `45.63m` / prob `47.09m` vs fold-isolated trainmean **`60.31m`**.
  - Interactions (`v2_dwell − T2`): `Sex×Method` `perm_p=0.5001` (`55F/45M`), `OSA×Method` `perm_p=0.7309` (`26 <5 vs 25 >=30`).
  - All 8 PNG+PDF figs & 8 `.tex` tables verified (`0` NaNs, Visual QA PASS); `7` `[VERIFY_DOI_BEFORE_SUBMIT]` items in [`related_work.md`](related_work.md).

## `v3.1`–`v3.4` Hardening Track (Active — Zero MESA Touched)
- **`v3.1` (`IMPLEMENTED (v3.1.0)`, [`RFC-v3.1`](rfcs/RFC-v3.1-pipeline-reconciliation-25hz-and-allfold-quant.md), `752s`, `OUTPUT_DIR/v3_reconcile/`):** 64 Hz parity `T2 0.33703` (`Δ=-0.00054`) & `A11b 0.32405` (`Δ=+0.00016`); bug-fixed 25 Hz `A11b_v2_dwell` **`0.32503`** vs `A10c B=6` `0.30594` (Cons `-19%`: `43.80 mJ/ep`, watch `47.5/45.9/44.5` nt | Lin `-54.6%` opt: `25.84 mJ/ep`, watch `80.5/76.1/72.2` nt, sleep-only 8h); all-5-fold `soa_int16` T2 **`99.80±0.16%`** (`dK=-0.00074`, `dECE=0.00090`, Fl `355,754±91 B`, SRAM `31,506±67 B`, static worst-case lat `14.96/9.98 ms`); nested `D_min` `{20:1,40:0,60:4}` (`Δ=-0.00631` vs fixed `40`).
- **`v3.2` (`IMPLEMENTED (v3.2.0)`, [`RFC-v3.2`](rfcs/RFC-v3.2-sqi-bounded-dwell-burst-dropout-and-optical-value.md), `331s`, `OUTPUT_DIR/v3_cascade_robust/`, `84/84` pytest):** `A11b_v3_sqi` clean κ₄=`0.32408` (**`50.26 mJ/ep`**, `-3.65 mJ/ep` vs `A10c` `p=0.0226`); honest clean `k4` near-tie vs `A10c` (`+0.00432`, `p=0.5315`); `20%` burst dropout `dK=-0.01615` vs `A10c` `-0.03364` (`p=0.0058`), `CVaR=-0.13527` (`+0.0116` vs `v2_dwell`); `25 Hz` burst `20%` `0.30807` @ `50.9%` duty; SQI-tertile optical REM gain `mid/high` `+0.177/+0.187` vs `low` `+0.084`.
- **`v3.3` (`IMPLEMENTED (v3.3.0)`, [`RFC-v3.3`](rfcs/RFC-v3.3-dl-sanity-audit-and-offline-reference.md), A100 `3,634s`, `6,956 MB`, `OUTPUT_DIR/dl_baselines_v3/`, `91/91` pytest):** Forensic audit (0 data/grad bugs; 1-batch `MF1=1.0000 @ step 10`); `STFT_UNet_v3_Tuned` `MF1=0.3846` (`D=0.154/R=0.228`, κ₄=`0.2218`, `ECE=0.0710`, Mem FAIL); `SleepPPGNet_Causal_v3_Tuned` (`Δ=0.0`) `MF1=0.3892` (`D=0.098/R=0.285`, κ₄=`0.2400`, `ECE=0.0822`, Lat FAIL); `BiGRU_MultiScale_ResNet_Offline` (`OFFLINE_REF`, `140.2 mJ/ep`, MCU FAIL) **`MF1=0.4288`** (`D=0.224/R=0.309`, κ₄=`0.2698`, `ECE=0.0543`); still `< static_tier2` (`0.3370 / 0.4492`).
- [`RFC-v3.4`](rfcs/RFC-v3.4-stats-precision-citations-and-v3-freeze.md): Stats precision, `7/7` DOIs, `v3.4.0` freeze + `A11b_v3_sqi` vs `A10c` lock.

## `v4.1`–`v4.2` MESA Readiness (Strictly Held Until `v3.4.0` Freeze)
- **`1,237` EDFs** on disk in `MESA_DIR` vs `1,835` rows in `mesa-actigraphy-psg-overlap.csv` (`0` labels loaded).

## Open TODOs
- Commit doc restructuring on `main`, then branch `feat/v3.1-pipeline-reconciliation`; collect PPK2 traces when hardware available; unseal MESA strictly after `v3.4.0`.
