# Changelog

All notable changes to **SleepEnergyMO** follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and **strictly monotonic Semantic Versioning**. Historical linear tags (`phase0`–`phase6`) are preserved verbatim as retroactive minor records (`v1.0`–`v1.6`) under Version 1 (`tag: v1.0.0`). See [`docs/releases/v1.md`](docs/releases/v1.md), [`docs/releases/v2.md`](docs/releases/v2.md), [`docs/releases/v3.md`](docs/releases/v3.md), and [`docs/releases/v4.md`](docs/releases/v4.md).

## [Unreleased]

## [3.4.0] - 2027-01-01 — Version 3 Freeze: Statistical Precision, Verified Citations, 8 Figs/8 Tables & MESA v4 Protocol Lock ([`RFC-v3.4`](docs/rfcs/RFC-v3.4-stats-precision-citations-and-v3-freeze.md))
Final DREAMT hardening release freeze (`OUTPUT_DIR/releases/v3.4.0/`, `30` files, `manifest.sha256` verified; **`96/96` pytest**; `broken_links=0`; **Zero MESA labels loaded**, `1,429/1,835` EDFs on disk).
- **Added**: `tests/test_v34_stats_precision.py` (`+5` tests, `96/96` passing), `docs/MESA_V4_LOCKED_PROTOCOL.md` (timestamped single primary endpoint `A11b_v3_sqi` vs `A10c B=6`, label-free `t=0` clock anchor, Actiwatch mapping + causal warmup rule, zero post-shift edits, STROBE + inclusion-bias audit), exploratory NI & interaction formatting & single-wrapper consistency helpers in `src/eval/v25_upgrades.py`.
- **Changed (`stats_suite.py` `schema 3.4`, `28` methods, `n_boot=5,000, n_perm=5,000`, `32.64 s`)**: Integrated `v3.1`–`v3.3` OOF (`oof_v32.parquet` unified wrapper & `oof_preds_dgx_v3.parquet`), Friedman `k=19, χ²=199.49, p=1.27e-32, CD=2.80`, explicit Holm-Bonferroni hypothesis family declaration, single-wrapper provenance check (`A10c 0.3191` `v3.2` vs `0.3217` `v3.1` never mixed).
- **Verified `v3.4.0` vs. `v2.5.0` / `v1.0.0` Findings**:
  - Exploratory `-0.02` NI (`nested D_min Δ=-0.00631`; confirmatory lock reserved for MESA `v4.2`): `v3_sqi − Full-77` mean `+0.00233 [-0.01569, +0.02041]`, med `+0.00904 [-0.01024, +0.02859]`, `p=0.00150` (PASS); `v3_sqi − Static T2` mean `-0.01274 [-0.02487, -0.00008]`, med `-0.00848 [-0.02191, +0.00028]`, `p=0.06964` (HONEST FAIL); `v2_dwell − Static T2` med `-0.00546 [-0.01907, +0.00440]` (`p=0.03267`), mean `-0.01213 [-0.02387, -0.00049]`.
  - Paired `v3_sqi − A10c` (`v3.2` unified): clean `κ₄ +0.00432 [-0.00707, +0.01613] p=0.5315` (honest near-tie), `mJ/ep -3.651 p=0.0226`, `20%` burst-dropout `+0.01749 p=0.0058` (`CVaR=-0.1353`).
  - Subgroup interactions (`v3_sqi − Static T2`, phrased *"no statistically significant interaction detected (underpowered for small subgroup effects)"*): `Sex Δ=+0.0044 [-0.0200, +0.0290] p=0.734`, `OSA Δ=-0.0065 [-0.0405, +0.0252] p=0.693`.
- **Visual & Citation Closeout**: Refreshed all 8 PNG+PDF figures (incl. Fig 1A/1B polish nudges, Fig 2 `25 Hz` Cons/Lin bands, Fig 6 interaction CIs, Fig 8 19-method CD + Burst vs honest i.i.d. CVaR + exploratory NI CI plot) & 8 booktabs `.tex` tables (`0` NaNs across `journal` & `conference` tracks). Verified `8` works with primary DOIs (`Peretti et al. iWOAR 2024` corrected to HAR FS; only `DREAMT v2.2.0` PhysioNet DOI retained as `[VERIFY_DOI_BEFORE_SUBMIT]`).

---

## [3.3.0] - 2027-01-01 — DGX A100 DL Forensic Audit, Tuned Fair Parity & BiGRU Offline Reference ([`RFC-v3.3`](docs/rfcs/RFC-v3.3-dl-sanity-audit-and-offline-reference.md))
Verified 5-fold run on **`NVIDIA A100-SXM4-40GB`** (`3,634.43 s`, peak VRAM `6,956.45 MB`, `OUTPUT_DIR/dl_baselines_v3/{audit_diag_v3.json,flops_dgx_v3.json,metrics_dgx_v3.json,oof_preds_dgx_v3.parquet}` = `80,189` ep / `100` subj / `0` nulls / `0` `.pt` in `Light_Outputs/`; **Zero MESA Touched**; `91/91` pytest).
- **Added**: `dgx_bundle/run_dgx_v3.sh`, `tests/test_dgx_v3_audit.py` (`+7` tests, `91/91` passing), `pull_results_v3`/`mirror_light_v3` in `dgx_sync.sh`, `--mode v3_audit_diag`, `--mode v3_fair`, `--resume` strict checkpoint reload, `inv_freq_focal` (`power=0.85, max_ratio=12.0, gamma=2.0`), per-night log-STFT normalization, and `BiGRU_MultiScale_ResNet_Offline` (`OFFLINE_REF / MCU_FAIL`).
- **Forensic Audit (0 data/label/grad bugs)**: 1-batch overfit reached **`MF1=1.0000 @ step 10/200`** (`zero_grad=0`) for both `STFT_UNet` and `SleepPPGNet`. Pinned `v2.3` Deep/REM collapse to 4 causes: weak `inv_sqrt` weights (`D/L=4.25×` vs `18.1×` rarity), majority-dominated `subj_k4` early stopping (Fold 1 ep 3, Fold 2 ep 11), `label_smoothing=0.03`, and unnormalized log-STFT.
- **Fixed**: `BiGRU_MultiScale_ResNet_Offline` `>39.39 GiB` OOM on `bsz=16, T=1200` via `GroupNorm` chunked gradient checkpointing (`enc_chunk_size=128`, `use_reentrant=False`) + `gc.collect()`/`empty_cache()` + `expandable_segments:True` (local RTX 4070S peak **`1,205.37 MB`**, A100 peak **`6,956.45 MB`**).
- **Verified Results vs. `v2.3`**:
  - `STFT_UNet_v3_Tuned`: `MF1` **`0.38461`** (`+0.04207`), `D/R F1` **`0.154/0.228`** (vs `0.000/0.007`), `3c MF1` `0.49125`, `κ₄` `0.22179` (`-0.08842`), `TST` `57.23m`, `ECE` `0.07100`.
  - `SleepPPGNet_Causal_v3_Tuned` (`Δ=0.0`): `MF1` **`0.38915`** (`+0.03409`), `D/R F1` **`0.098/0.285`** (vs `0.009/0.047`), `3c MF1` `0.51059`, `κ₄` `0.23998` (`-0.07137`), `TST` `53.95m`, `ECE` **`0.08216`** (`-0.03157`).
  - `BiGRU_MultiScale_ResNet_Offline` (`OFFLINE_REF`, `140.182 mJ/ep`, nRF/Apollo4 FAIL): `MF1` **`0.42878`**, `D/R F1` **`0.224/0.309`**, `3c κ₃/MF1` `0.33542/0.53724`, `κ₄` `0.26977`, `TST` `55.10m`, `ECE` `0.05433`.

---

## [3.2.0] - 2027-01-01 — SQI-Aware Bounded Dwell (`A11b_v3_sqi`), Burst-Dropout Suite, Paired Verdict & Optical Value Audit ([`RFC-v3.2`](docs/rfcs/RFC-v3.2-sqi-bounded-dwell-burst-dropout-and-optical-value.md))
Full 100-subject / 5-fold / `80,189`-epoch `--stage v3_cascade_robust` completed (`330.84 s`, `OUTPUT_DIR/v3_cascade_robust/v32_summary.json`; **Zero MESA Touched**; `n_boot=5,000`).
- **Added**: `src/cascade/v3_sqi_dwell.py`, `tests/test_v32_sqi_dwell.py` (`+6` tests, `84/84` passing), `--stage v3_cascade_robust` in `main.py`.
- **Clean 64 Hz Parity & Energy**: `A11b_v3_sqi` pooled κ₄ **`0.32408`** (`MF1=0.44042`, `REM=0.2783`, **`50.255 mJ/ep`**, `61.52%` duty, `3.15` early releases/nt) vs `A11b_v2_dwell` `0.32405` (`53.373 mJ/ep`, `-3.186 mJ/ep`, `p<1e-6`) vs `A10c B=6` `0.31908` (`53.732 mJ/ep`, `-3.651 mJ/ep`, `p=0.0226`).
- **Expanded Stress Suite (`5/10/20%`, N=100)**: Under `20%` contiguous burst PPG dropout (5–15 min), `A11b_v3_sqi` halves mean `Δκ₄` vs `A10c` (`-0.01615` vs `-0.03364`, paired `+0.01749`, `p=0.0058`) and matches `CVaR-10%` (`-0.13527` vs `-0.13664`, `+0.01160` better than `v2_dwell` `-0.14688`). Honest negative: fixed schedules resist i.i.d. dropout better (`periodic_B60 -0.063 / A10c -0.081` vs `v3_sqi -0.225` at `20%`).
- **25 Hz Reconciled Dropout Check**: Under `20%` burst dropout at `25 Hz`, `A11b_v3_sqi` reaches `κ₄=0.30807` (`Δκ₄=-0.01252`) while automatically shedding duty `61.73% → 50.90%` (`34.80 mJ` cons / `20.79 mJ` lin).
- **Formal Paired Verdict (Honest Near-Tie)**: Clean `64 Hz` `A11b_v3_sqi` vs `A10c` does NOT separate on subject `κ₄` (`+0.00432`, 95% CI `[-0.00707,+0.01613]`, `p=0.5315`) or `REM F1` (`-0.00119`, `p=0.8545`); energy (`-3.651 mJ/ep`, `p=0.0226`) & burst-dropout `Δκ₄` (`+0.01749`, `p=0.0058`) favor `A11b_v3_sqi`. MESA `v4.2` reserved as decisive cross-cohort test.
- **Stratified Optical Value**: Optical REM F1 gain (`v3_sqi − T0`) is >2× larger in `mid/high` SQI tertiles (`+0.1770/+0.1871`, `p≤0.0002`) vs `low_sqi` (`+0.0835`, `p=0.0087`), and largest in moderate OSA (`15–30`: `+0.2040`, `p=0.0007`).

---

## [3.1.0] - 2027-01-01 — 64 Hz Pipeline Reconciliation, Dual-Power 25 Hz Sweep, All-5-Fold INT16 Quant & Nested `D_min` Audit ([`RFC-v3.1`](docs/rfcs/RFC-v3.1-pipeline-reconciliation-25hz-and-allfold-quant.md))
Full 100-subject / 5-fold / `80,189`-epoch `--stage v3_reconcile` completed (`751.98 s` bug-fixed rerun, `OUTPUT_DIR/v3_reconcile/`; **Zero MESA Touched**; `PPK2 PENDING`).
- **Added**: `src/energy/v3_reconcile.py`, `tests/test_v31_reconcile.py` (`+6` tests, `78/78` passing), `--stage v3_reconcile` in `main.py`, explicit `static worst-case cycle estimate` latency labels + `500 ms` deadline justification in `src/energy/c_export.py`.
- **Fixed**: `recompute_derived_ppg_context` bug (`ppg_hr_exp_z` mean/std vs `_causal_expanding_robust_z` median/IQR `max_abs=44.982`; `min_periods=2` vs `1` → verified `max_abs=0.0`, `nan_mismatch=0`).
- **64 Hz Forensic Parity (6 root causes documented)**: Primary driver of the `v2.4` `hw_sweep` `0.31169` gap was unweighted HMM (`tw=1.0, pp=0.0`) vs. fold-tuned tempered HMM + `prior_power` (`+0.04643` κ₄ jump). Reconciled `static_tier2` **`0.33703`** vs. ckpt `0.33757` (`Δ=-0.00054` PASS); unified `A11b_v2_dwell` **`0.32405`** vs. `v2.1` `0.32389` (`Δ=+0.00016` PASS).
- **All-Method `{64, 32, 25} Hz` Sweep & Dual Power Models (`Sleep-Recording Nights Only, 8h/night`)**: At `25 Hz`, `Static T2` κ₄=`0.33829`, `A10c B=6` `0.30594` (`20.90/11.73 mJ` saved; `fold0` flipped to `[0,1,2,4]`), `A11b_v2_dwell` **`0.32503`** (`21.78/12.22 mJ` saved; Cons `-19%`: `43.80 mJ/ep`, watch `47.5/45.9/44.5` nt, ring `15.8/15.3/14.8` nt; Lin `-54.56%` opt: `25.84 mJ/ep`, watch `80.5/76.1/72.2` nt, ring `26.9/25.4/24.1` nt).
- **All-5-Fold Cortex-M4F `soa_int16` (`80,189` ep)**: T0 match `99.63±0.35%` (`dK=+0.00211`, `dECE=0.00153`); T2 match **`99.80±0.16%`** (`dK=-0.00074`, `dECE=0.00090`); Flash `355,754±91 B`, SRAM `31,506±67 B`.
- **Nested Inner-Fold `D_min ∈ {20, 40, 60}` (honest negative)**: Selected `{20:1, 40:0, 60:4}`; fixed `D_min=40` (`subj κ₄=0.30170`) outperformed nested (`0.29539`, `Δ=-0.00631`).

---

### Documentation & Roadmap Restructuring (`README` Paper Focus, `v3.1`–`v3.4` Hardening & MESA → `v4.1`–`v4.2`)
- **Changed**: Refactored [`README.md`](README.md) into a crisp, reviewer-friendly research-paper landing page centered on 3 headline contributions, a unified `v2.5.0` summary table (`k4`/`k3`/`MF1`/energy/MCU), and a 4-row major-version table (`v1`–`v4`).
- **Added**: Version 3 rollup [`docs/releases/v3.md`](docs/releases/v3.md) and 4 `PLANNED` 8-section RFCs (`RFC-v3.1`–`RFC-v3.4`) addressing Second-Round Review hardening on DREAMT (zero MESA touched).
- **Changed**: Migrated MESA external validation from `v3.1`–`v3.2` to **Version 4 (`v4.1`–`v4.2` → `v4.2.0` Freeze)** in [`docs/releases/v4.md`](docs/releases/v4.md), [`RFC-v4.1`](docs/rfcs/RFC-v4.1-mesa-audit-and-harmonized-extract.md), and [`RFC-v4.2`](docs/rfcs/RFC-v4.2-mesa-locked-eval-and-artifact-freeze.md), bound to frozen `v3.4.0` + hard XML timing-vs-label barrier + timestamped `A11b_v3_sqi` vs. `A10c` lock.
- **Changed**: Standardized venue/reporting terminology to **`AHLI CHIL (PMLR)` / `IEEE JBHI`** and **`STROBE participant-flow` + `TRIPOD+AI`** across living docs, `docs/ROADMAP.md`, `docs/rfcs/README.md`, `docs/PROJECT_STATE.md`, and `GEMINI.md`.

### Planned (`v3.1`–`v3.4` → `v3.4.0` Freeze, then `v4.1`–`v4.2` → `v4.2.0` Freeze)
- `v3.1`: Reconcile `64/32/25 Hz` causal BVP extractor with headline `64 Hz` and run all-5-fold `soa_int16` quantization (`80,189` epochs).
- `v3.2`: `A11b_v3_sqi` SQI-aware bounded dwell, burst-dropout + motion+drift CVaR suite, and optical-value audit.
- `v3.3`: DGX A100 DL sanity audit (`1–2` subj overfit, logits/checkpointing) and strong non-causal offline reference.
- `v3.4` (`v3.4.0` Freeze): Stats precision, `7/7` verified DOIs, refreshed 8 figs/8 `.tex` tables, immutable `v3.4.0` snapshot & MESA hypothesis lock.
- `v4.1`–`v4.2` (`v4.2.0` Freeze): 100% NSRR MESA (`1,835` overlap) **STROBE participant-flow** + inclusion-bias audit, hard XML timing-vs-label barrier, harmonized 2-tier causal extraction, locked zero-shot (zero post-shift edits) + internal replication, refreshed Table 3 / Fig 7 / Fig 8, Python 3.12 Docker artifact.

---

## [2.5.0] - 2026-12-31 — Version 2 Freeze: Unified 3c/4c Stats, Interaction Tests, Polished 8 Figs/8 Tables & Snapshot ([`RFC-v2.5`](docs/rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md))
Final DREAMT release freeze (`OUTPUT_DIR/releases/v2.5.0/`, `30` files, `3.5 MB`, `29/29` SHA256 OK; `72/72` pytest; MESA labels untouched, `1,237/1,835` EDFs on disk).
- **Added**: `src/eval/v25_upgrades.py`, `tests/test_v25_report.py` (+7 unit tests), unified `3c/4c` parity (`22` methods), zero-retraining checkpoint reconstruction for `static_tier0/1/2` pooled & subject-mean per-stage F1, probabilistic vs. hard-label vs. fold-isolated training-mean sleep-trend estimator, formal `Sex×Method` & `OSA×Method` interaction tests, subgroup ECE.
- **Verified Headline Deltas vs. `v1.0.0` (`v1.6`)**:
  - `A11b_v2_dwell` a priori `-0.02` NI margin: vs. `Full-77` `med_dK=+0.00939, p_NI=0.00144` (PASS); vs. `static_tier2` `med_dK=-0.00546, p_NI=0.03267` (PASS).
  - Apples-to-apples REM F1 (`P/S`): `static_tier0` `0.063/0.042` → `A11b_v2_dwell` `0.292/0.200` → `static_tier2` `0.342/0.238` (`5.4x` pooled gain).
  - Sleep-trend `TST` MAE (`static_tier2`): `hard=45.63 m` / `prob=47.09 m` vs. fold-isolated `trainmean=60.31 m`.
  - Interactions (`v2_dwell − T2`): `Sex×Method` `perm_p=0.5001` (`55F/45M`), `OSA×Method` `perm_p=0.7309` (`26 <5 vs 25 >=30`).
- **Visual QA Fixes**: `make_figures.py` Fig 1A leader arrows & 6-col curve legend, Fig 3C `d_min_ppg` `[20,40,60]` assertion, Fig 6A bottom-whitespace box, Fig 8A CD label spacing, Fig 8B `20%`-only `A11b v2 dwell` bars (`-0.10673/-0.10778`) & `ylim(-0.130,0.004)`, Fig 7/8 title paren fix; `make_latex_tables.py` `\bnan\b` regex fix.
- **Editorial Closeout**: Updated `docs/related_work.md` (`7` `[VERIFY_DOI_BEFORE_SUBMIT]` items), `docs/SAQC_TO_JOURNAL_DELTA.md` (Paper-to-Paper Difference Matrix), `docs/limitations.md`, `docs/TRIPOD_AI_CHECKLIST.md`, `docs/releases/v2.md`, `README.md`, and `docs/PROJECT_STATE.md`.

---

## [2.4.0] - 2026-12-31 — 2-Tier Cortex-M4F Full Runtime SRAM, Causal PPG Rate Sweep & PPK2 Harness ([`RFC-v2.4`](docs/rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md))
Full 100-subject / 5-fold / 80,189-epoch `hw_sweep` completed (`188.66 s`, `OUTPUT_DIR/hw_sweep/hw_sweep_summary.json`, `OUTPUT_DIR/cascade/mcu_c_export_footprint_v2.json`; `65 passed`; `PPK2 PENDING`). MESA untouched.
- **Added**: `src/energy/sampling_sweep.py`, `firmware/nrf52840_bench/{main_bench.c,Makefile,README_PPK2_PROTOCOL.md}`, `tests/test_embedded_v2.py`, `main.py --stage hw_sweep`, upgraded `scripts/import_ppk2.py` (mean±SD multi-run parser + auto-swap).
- **2-Tier Cortex-M4F `soa_int16` vs. `v1.4` 3-Tier (`532,736 B`)**: Flash **`355,876 B`** (`-176,860 B` / **`-33.2%`**; nRF avail `45.25%` PASS, Apollo4 avail `20.11%` PASS); `100.0%` class match (`dK=0.0`, `ΔECE=0.00530` T0 / `0.00123` T2).
- **Complete Runtime SRAM**: **`31,574 B`** (`0 B` static + `236 B` stack `*.su` + `22,784 B` rings + `8,522 B` scratchpad + `32 B` HMM/gate) → nRF **`12.04%` PASS** / Apollo4 1 MB **`3.01%` PASS**.
- **Mean / Worst-Case Latency**: nRF `64 MHz` T0 `3.58/3.91 ms`, T2 `13.76/14.07 ms`, both **`14.96 ms` PASS**; Apollo4 `96 MHz` both **`9.98 ms` PASS**.
- **Causal PPG Rate Sweep (`sosfilt` + floor index)**: `64 Hz` κ₄=`0.31169` (`52.944 mJ/ep`) → `32 Hz` `0.31206` (`30.536 mJ/ep`) → **`25 Hz` `0.31224`** (`25.634 mJ/ep`, `-51.6%`, SQI `99.26%`); `25 Hz` `A11b_v2_dwell` nights (`+0/+50/+100 µW`, 8 h): watch `81.19/76.70/72.68`, ring `27.06/25.57/24.23`.

---

## [2.3.0] - 2026-12-31 — Fair Non-Strawman DGX A100 DL Parity ([`RFC-v2.3`](docs/rfcs/RFC-v2.3-fair-dl-baselines.md))
Verified 5-fold run on **`NVIDIA A100-SXM4-40GB`** (`3,270.82 s`, peak VRAM `29,869.58 MB`, `OUTPUT_DIR/dl_baselines_v2/metrics_dgx_v2.json`, `oof_preds_dgx_v2.parquet` = `80,189` ep / `100` subj / `0` nulls, `SHA256: 57a527b6...`). Frozen `v1.5` outputs and MESA untouched.
- **Added**: `dgx_bundle/train_raw_sota.py` (`--mode v2_fair`, `SymmetricTCNBlock`, `SleepPPGNetNonCausal`, fold-isolated `inv_sqrt_ce` & optional focal loss, exact `gpu_name`, separated `memory_status` vs. `latency_status_500ms`), `dgx_bundle/run_dgx_v2.sh`, `dgx_sync.sh` (`pull_results_v2`/`mirror_light_v2`), `tests/test_dgx_v2_fair.py` (`60 passed`).
- **Verified Results & Deltas vs. `v1.5`**:
  - `SleepPPGNet_Causal_Weighted` (`inv_sqrt_ce`, `0s`, `94.70 mJ/ep`): κ₄=`0.31135` (`+0.00140`), subj=`0.27047±0.16755`, MF1=`0.35506` (**`+0.01237`**; Deep/REM F1 `0.009`/`0.047` vs `0.0`/`0.0`), 3c κ₃=`0.34695` / MF1=`0.47432`, TST=`46.49m`, ECE=`0.11373` (`+0.08815` vs `0.02558`), nRF INT8 Mem=PASS / Lat=FAIL (`1712.3ms`).
  - `STFT_UNet_Weighted` (`inv_sqrt_ce`, whole-night, `82.34 mJ/ep`): κ₄=`0.31021` (`-0.01393`), subj=`0.29752±0.16036`, MF1=`0.34254` (`-0.00324`), 3c κ₃=`0.34712` / MF1=`0.46628`, TST=`47.39m` (`-3.82m`), ECE=`0.04941`, nRF INT8 Mem=FAIL / Lat=PASS (`464.2ms`).
  - `SleepPPGNet_NonCausal_BVP_ACC` (`ce`, whole-night, `94.70 mJ/ep`): κ₄=`0.32602` (**`+0.01607`** vs causal), subj=`0.29266±0.17354` (`+0.02049`), MF1=`0.34612` (Deep/REM `0.0`/`0.0`), 3c κ₃=`0.35878` / MF1=`0.47043`, TST=`50.44m`, ECE=`0.01721`, nRF INT8 Mem=PASS (`98.63%` SRAM) / Lat=FAIL (`1712.3ms`).

---

## [2.2.0] - 2026-12-31 — Equal-Budget MOFS, CAFS/Classical Comparators & Formal Proofs ([`RFC-v2.2`](docs/rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md))
Full 5-fold unified benchmark (`15,956.82 s`, `OUTPUT_DIR/search_v2/mofs_v2_summary.json`, code merged via PR #2 `3d5cab8`).
- **Added**: `src/search/indicators.py`, `src/search/mofs_v2.py`, `tests/test_mofs_v2_indicators.py`, `docs/theory_dag_and_propositions.md`, `main.py --stage optimize_v2`.
- **Remediated `v1.3` Limitations**: Equalized Random Search to `25,920` evals (`random_eq25920`, `3 seeds × 5 folds`) and unified all 12 methods under common reference (`ideal=[0.64988, 0.84218, 0.002937]`, `nadir=[0.87882, 1.38099, 0.99852]`, `hv_ref_point=[1.0, 1.5, 1.05]`, `ref_front_size=276`).
- **Verified Deltas (`mofs_v2_indicators.csv`, `mofs_v2_c_metric.csv`)**: `moead` `hv_mean=0.167208 ± 0.011898` (`igd+=0.025908`, `eps+=0.086533`) | `nsga2` `hv_mean=0.166500 ± 0.011176` (`igd+=0.023658`, `eps+=0.076761`) | `random_eq25920` `0.157469 ± 0.010793` (`igd+=0.044671`) | `greedy_dag_alpha` (`390` evals) `0.134091` | `cafs_greedy` (`365` evals) `0.113609` | `mi_topk` `0.112489` | `mrmr` `0.105017` | `rfe` `0.052917` | `l1_topk` `0.033632`. `C(nsga2, random_eq25920)=0.8966` (rev `0.0235`); `C(moead, random_eq25920)=0.7586` (rev `0.0933`); zero eval-budget asymmetry remains.

---

## [2.1.0] - 2026-12-31 — Cascade Cold-Start Mitigation, 2T vs 3T Ablation & Duty Curves ([`RFC-v2.1`](docs/rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md))
Nested 5-fold subject-grouped CV on DREAMT (`N=100`, MESA untouched) via `src/cascade/v2_policies.py` (`--stage cascade_v2` + `--curves-only` refresh `886.68 s`).
- **Added**: `D_min` PPG on-time lock + `min_off` cooldown, `assert_min_ppg_bout_length`, causal 60 s short-window PPG features, `blend_t0_short_ppg` vs. `masked_t2_lgbm`, `A11c_v2_voi_warmup`, `A11e_v2_transition`, drift-resilient MAD Motion-SQI gate, full `10%..90%` duty-cycle Pareto curves (`63` rows, `2tier + blend_t0_short_ppg`), and `tests/test_cascade_v2.py` (`49 passed`).
- **2-tier vs 3-tier verdict (`N=100` paired)**: **`SIMPLIFY_2TIER`** (`3T−2T` mean Δsubj κ₄=`-0.00473`, med=`-0.00549`, Wilcoxon `p=0.036244`, ΔE=`+0.1742 mJ/ep`).
- **Matched ~50–55 mJ/ep curves vs `v1.0.0` (`A11b` `0.3157`, `55.37 mJ`, `21.43%` buf, `12.36` wu/nt)**:
  - **`A11b_v2_dwell` (`D_min=40, off=10`)**: `52.46 mJ/ep`, κ₄=`0.32389` (`+0.00819`), subj=`0.30161`, MF1=`0.43228`, TST=`45.12 m`, `8.64` wu/nt, `16.55%` buf, md-CVaR=`-0.10778`.
  - `A10c_time_of_night_b6`: `53.71 mJ/ep`, κ₄=`0.32331`, subj=`0.30133`, MF1=`0.42808`, TST=`43.91 m`, `1.80` wu/nt, `3.37%` buf, md-CVaR=`-0.05184`.
  - `periodic_B60`: `49.87 mJ/ep`, κ₄=`0.30628` | `periodic_B12`: `50.47 mJ/ep`, κ₄=`0.29009` | `random_bernoulli`: `57.57 mJ/ep`, κ₄=`0.28627` (`99.43%` buf).

---

## [1.0.0] - 2026-12-31 — DREAMT Core Pipeline Rollup (`v1.0`–`v1.6`)
Freezes the complete end-to-end DREAMT v2.2.0 (`N=100`, `80,189` epochs) pipeline, benchmarks, statistical engine, 8 publication figures, 8 booktabs LaTeX tables, and immutable snapshot at `OUTPUT_DIR/releases/v1.0.0/`.
- **`v1.0` (`phase0`, `6a63f82`, [`RFC-v1.0`](docs/rfcs/RFC-v1.0-infrastructure-and-guardrails.md))**: Workspace scaffold, `.env` path boundaries, atomic I/O, seeding, live heartbeat, YAML configs.
- **`v1.1` (`phase1`, `f250474`, [`RFC-v1.1`](docs/rfcs/RFC-v1.1-dreamt-alignment-and-causal-features.md))**: Phase-aligned DREAMT (`mixed_epochs 12,816 → 233`, flagged `S027, S048, S077`), `5×3` SGKF splits (`6b0000a3...`), 77 causal features (`65.4 s`, `0.250%` missing, SampEn NaN `37.67% → 0.600%`).
- **`v1.2` (`phase2`, `64dd660`, [`RFC-v1.2`](docs/rfcs/RFC-v1.2-tabular-baselines-and-causal-hmm.md))**: Calibrated `Full-77` LightGBM + tuned causal HMM (`0 s`, κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07 m`, `ECE=0.0462`).
- **`v1.3` (Phase 3A/3B, `c141be9`/`f466698`, [`RFC-v1.3`](docs/rfcs/RFC-v1.3-shared-cost-energy-dag-and-mofs.md))**: 13-node Energy DAG (`acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep`, τ=`0.76853`, `28/45` dominated), tri-objective `nsga2`/`moead` (`25,920` evals each, ±50% MC flip `0.58%`/`2.01%`).
- **`v1.4` (`phase4a`/`phase4b`, `1f4d131`/`fcb24e7`, [`RFC-v1.4`](docs/rfcs/RFC-v1.4-causal-3tier-cascade-audits-and-c-export.md))**: Causal 3-tier cascade (`static_tier2` `0.3376`, `A10c B=6` `0.3189` @ `51.69 mJ`, `A11b` `0.3157` @ `55.37 mJ`), buffer-fill tax diagnosis (`21.43%` vs `3.38%`), Cortex-M4F `soa_int16` (`532,736 B` Flash / `0 B` static SRAM, nRF `67.7%` PASS, Apollo4 `25.4%` PASS, `dK=0.0`).
- **`v1.5` (`phase5a`/`phase5b`, `56e24df`/`3fc2831`, [`RFC-v1.5`](docs/rfcs/RFC-v1.5-local-and-dgx-a100-dl-benchmarks.md))**: Local RTX 4070S DL (`Causal1DTCN 0.2715`, `CNNBiGRU 0.3106`), raw 64 Hz export `(80189,4,1920)` `float16`, DGX A100 raw-signal SOTA (`SleepPPGNet_BVP 0.2704`, `BVP+ACC 0.3100`, `STFT_UNet 0.3241`).
- **`v1.6` (`phase6`, `28a5c81`, [`RFC-v1.6`](docs/rfcs/RFC-v1.6-subject-stats-equity-figures-and-tables.md))**: Subject-level `stats_suite.py` (`n_boot=5,000`, Friedman `p=1.24e-15`, `CD=1.5098`, OSA `r=-0.2260, p=0.0238`, `N=97` sensitivity `<0.001`), 8 polished figures with non-empty assertions, 8 booktabs `.tex` tables, snapshot at `OUTPUT_DIR/releases/v1.0.0/`.
