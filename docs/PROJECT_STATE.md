# SleepEnergyMO — Project State (Single Source of Truth)

## Release Architecture & Rollups
- **Version 1 — Frozen Core ([`docs/releases/v1.md`](releases/v1.md)):** `v1.0`–`v1.6` (`tag: v1.0.0`, snapshot `OUTPUT_DIR/releases/v1.0.0/`).
- **Version 2 — DREAMT Upgrades ([`docs/releases/v2.md`](releases/v2.md)):** **FROZEN at `v2.5.0`** (`30` files, `29/29` SHA256 OK, `72/72` pytest).
- **Version 3 — Second-Round Hardening ([`docs/releases/v3.md`](releases/v3.md)):** **FROZEN at `v3.4.0`** (`v3.1`–`v3.4`, `30` files, `manifest.sha256` OK, **`96/96` pytest**, **Zero MESA labels loaded**).
- **Version 4 — NSRR MESA External Validation ([`docs/releases/v4.md`](releases/v4.md)):** `v4.1`–`v4.2` (target `v4.2.0`; **STROBE + TRIPOD+AI**; pre-registered in [`MESA_V4_LOCKED_PROTOCOL.md`](MESA_V4_LOCKED_PROTOCOL.md)).
- **Target Venues & Env:** **`IEEE JBHI` / `AHLI CHIL (PMLR)`** · `CODE_DIR/.venv` (`Py 3.14.4`, `torch 2.16.0+cu132`, `MAX_WORKERS=16`), DREAMT v2.2.0 `100` subj (`55F/45M`, `49/100` zero-N3) / `80,189` ep / `77` causal feat (split SHA256 `6b0000a3...`).

## `v1.0`–`v2.5` Frozen Anchors (`ANALYTICAL ESTIMATE`; PPK2 `PENDING`)
- **`Full-77` (LGBM+HMM, `0s`, `81.90 mJ/ep`)**: κ₄=`0.3187`, subj=`0.2985±0.1565`, MF1=`0.4426`, 3c=`0.3517/0.5573`, TST=`45.07m`, ECE=`0.0462`.
- **`Static T0` (`0.37 mJ`) / `T1` (`2.05 mJ`) / `T2` (`80.29 mJ`)**: κ₄=`0.2787` / `0.2758` / **`0.3376`** (MF1=`0.4492`, 3c=`0.3797/0.5729`).
- **DAG & `v2.2` MOFS (`25,920` eq. evals, `ref=[1,1.5,1.05]`)**: `+73.0 mJ/ep` cliff, τ=`0.76853` (`28/45` dom.); `moead` `hv=0.16721` | `nsga2` `0.16650` (`igd+=0.02366`) | `random_eq25920` `0.15747` | `cafs_greedy` `0.11361`.
- **`v2.1` Cascade (`SIMPLIFY_2TIER`, `p=0.0362`)**: `A11b_v2_dwell` (`D_min=40, off=10`, `52.46 mJ`) κ₄=`0.3239`, subj=`0.3015`, `8.64` wu, `16.55%` buf.
- **`v2.3` Fair DGX A100 DL (`high-κ₄`)**: `SleepPPGNet_Causal_Wtd` κ₄=`0.3114`/MF1=`0.3551` (ECE=`0.1137`, Lat FAIL) | `STFT_UNet_Wtd` `0.3102/0.3425` (Mem FAIL) | `NonCausal` `0.3260/0.3461` (Lat FAIL).

## `v3.1`–`v3.4` Frozen Summary (`v3.4.0`, `OUTPUT_DIR/releases/v3.4.0/`)
- **`v3.1` (`v3.1.0`, [`RFC-v3.1`](rfcs/RFC-v3.1-pipeline-reconciliation-25hz-and-allfold-quant.md)):** Fixed `recompute_derived_ppg_context` (`max_abs=0.0`); 64 Hz parity `T2 0.33703` (`Δ=-0.00054`) / `A11b 0.32405` (`Δ=+0.00016`); `25 Hz` dual-power (sleep-only 8h): `A11b_v2_dwell 0.32503` (`43.80 Cons / 25.84 Lin mJ/ep`) vs `A10c 0.30594` (`44.68/26.34 mJ`, fold0 flip); all-5-fold `soa_int16` (`80,189` ep): T0 `99.63±0.35%`, T2 **`99.80±0.16%`**, Fl `355,754±91 B`, SRAM `31,506±67 B`, static worst-case lat `14.96/9.98 ms`; nested `D_min` `{20:1,40:0,60:4}` (`Δ=-0.00631`).
- **`v3.2` (`v3.2.0`, [`RFC-v3.2`](rfcs/RFC-v3.2-sqi-bounded-dwell-burst-dropout-and-optical-value.md)):** **`A11b_v3_sqi`** κ₄=`0.32408` (`MF1=0.44042`, `50.26 mJ/ep`, `61.5%` duty, `3.15` rel/nt; `25 Hz` `0.32245` @ `41.59/24.60 mJ/ep`); paired `v3_sqi − A10c` (`v3.2` unified): clean `k4 +0.00432 p=0.5315` (near-tie), `mJ -3.651 p=0.0226`, burst-20% **`+0.01749 p=0.0058`** (`CVaR=-0.1353`); honest i.i.d.-20% `-0.2248` vs `A10c -0.0812`; SQI optical REM gain `mid/high +0.177/+0.187` vs `low +0.084`.
- **`v3.3` (`v3.3.0`, [`RFC-v3.3`](rfcs/RFC-v3.3-dl-sanity-audit-and-offline-reference.md)):** Audit PASS (0 bugs; 1-batch `MF1=1.0000 @ step 10`); `inv_freq_focal` high-MF1 regime: `STFT_UNet_v3_Tuned` `k4=0.2218/MF1=0.3846/D=.154/R=.228` | `SleepPPGNet_Causal_v3_Tuned` `0.2400/0.3892/D=.098/R=.285` | `BiGRU_MultiScale_ResNet_Offline` (`OFFLINE_REF`, `140.18 mJ/ep`, MCU FAIL) `0.2698/0.4288/D=.224/R=.309`.
- **`v3.4` (`v3.4.0`, [`RFC-v3.4`](rfcs/RFC-v3.4-stats-precision-citations-and-v3-freeze.md), `n_boot=5,000, n_perm=5,000`):** `28`-method `schema 3.4` (Friedman `k=19, χ²=199.49, p=1.27e-32, CD=2.80`), single-wrapper consistency, Holm-Bonferroni family:
  - Exploratory NI (`-0.02`, nested `D_min Δ=-0.00631`): `v3_sqi − Full77` mean `+0.00233` (lo `-0.01569`), med `+0.00904` (lo `-0.01024`), `p=0.00150` (**PASS**); `v3_sqi − T2` mean `-0.01274` (lo `-0.02487`), med `-0.00848` (lo `-0.02191`), `p=0.06964` (**FAIL**); `v2_dwell − T2` med `-0.00546` (lo `-0.01907`, `p=0.03267`), mean `-0.01213` (lo `-0.02387`).
  - Interactions (`v3_sqi − T2`, *no interaction detected; underpowered*): `Sex Δ=+0.0044 [-0.0200,+0.0290] p=0.734`, `OSA Δ=-0.0065 [-0.0405,+0.0252] p=0.693`.
  - Citations: `8` verified works (`1` `[VERIFY_DOI_BEFORE_SUBMIT]`: DREAMT `v2.2.0` PhysioNet DOI); 8 PNG+PDF figs (Visual QA PASS) & 8 `.tex` tables (`0` NaNs).

## `v4.1`–`v4.2` MESA Readiness (Pre-Registered Lock Committed)
- **`1,429` EDFs** on disk in `MESA_DIR` vs `1,835` rows in `mesa-actigraphy-psg-overlap.csv` (`0` labels loaded).
- Locked protocol: [`docs/MESA_V4_LOCKED_PROTOCOL.md`](MESA_V4_LOCKED_PROTOCOL.md) (single primary endpoint: **`A11b_v3_sqi` vs `A10c B=6`** on MESA `κ₄`).

## Open TODOs
- Commit & tag `v3.4.0` on `feat/v3.4-v3-report-and-freeze` -> merge `main`; verify DREAMT `v2.2.0` PhysioNet DOI; collect PPK2 traces when hardware available; unseal MESA strictly under `v4.1`–`v4.2` after EDF sync finishes.
