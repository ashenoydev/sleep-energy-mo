# Changelog

All notable changes to **SleepEnergyMO** follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Historical linear tags (`phase0`–`phase6`) are preserved verbatim as milestones under `v1.0.0`.

## [Unreleased]

### `v2.0.0` — MESA External Validation & Artifact Freeze
- Planned: MESA cohort audit (`mesa_audit`), harmonized extraction (`mesa_extract`), locked zero-shot `A11b` vs. `A10c` & internal replication (`mesa_eval`), refreshed Fig 7/8 & Table 3, and Python 3.12 Docker artifact.

---

## [2.1.0] - 2026-12-31 — Cascade Cold-Start Mitigation, 2T vs 3T Ablation & Duty-Cycle Curves (RFC-001)
Nested 5-fold subject-grouped CV on DREAMT (`N=100`, MESA untouched) via `src/cascade/v2_policies.py` (`--stage cascade_v2` + `--curves-only` refresh `886.68 s`).
- **Added**: `D_min` PPG on-time lock + `min_off` cooldown, `assert_min_ppg_bout_length`, causal 60s short-window PPG features, `blend_t0_short_ppg` vs. `masked_t2_lgbm` (20% NaN HRV), warm-up-aware VOI (`A11c_v2_voi_warmup`), transition-aware gate (`A11e_v2_transition`), drift-resilient MAD Motion-SQI gate, full `10%..90%` duty-cycle Pareto curves (`63` rows, `2tier + blend_t0_short_ppg`), and `tests/test_cascade_v2.py` (`49 passed`).
- **2-tier vs 3-tier verdict (`N=100` paired)**: **`SIMPLIFY_2TIER`** (`3T-2T` mean Δsubj κ₄=`-0.00473`, med=`-0.00549`, Wilcoxon `p=0.036244`, ΔMF1=`-0.00090`, ΔE=`+0.1742 mJ/ep`). Maps 1-to-1 to MESA Movement+Cardiac schema.
- **Cold-start & dwell sweep @ 60% (`2tier + blend_t0_short_ppg`, `min_off=10`)**: `D_min=20` κ₄=`0.32044` (`10.74` wu/nt, `20.00%` buf) | **`D_min=40` κ₄=`0.32389` (`8.64` wu/nt, `16.55%` buf, `52.46 mJ/ep`)** | `D_min=60` κ₄=`0.31609` (`7.39` wu/nt, `14.09%` buf). *Negative result*: `masked_t2_lgbm` degraded κ₄ (`0.30419` at `D_min=20`) and increased chatter.
- **Matched ~50–55 mJ/ep curves vs `v1.0.0` (`A11b` `0.3157`, `55.37 mJ`, `21.43%` buf, `12.36` wu/nt)**:
  - **`A11b_v2_dwell` (`D_min=40, off=10`)**: `52.46 mJ/ep`, κ₄=**`0.32389`** (`+0.00819`), subj=**`0.30161`**, MF1=**`0.43228`**, TST=`45.12 m`, `8.64` wu/nt (`-30.1%`), `16.55%` buf (`-4.88 pp`), md-CVaR=`-0.10778`.
  - `A10c_time_of_night_b6`: `53.71 mJ/ep`, κ₄=`0.32331`, subj=`0.30133`, MF1=`0.42808`, TST=`43.91 m`, `1.80` wu/nt, `3.37%` buf, md-CVaR=`-0.05184` (`tr∩te=0` audited).
  - `A11e_v2_transition`: `53.18 mJ/ep`, κ₄=`0.32217` | `A11c_v2_voi_warmup`: `49.58 mJ/ep`, κ₄=`0.31163` | `periodic_B60`: `49.87 mJ/ep`, κ₄=`0.30628` | `periodic_B12`: `50.47 mJ/ep`, κ₄=`0.29009` | `random_bernoulli`: `57.57 mJ/ep`, κ₄=`0.28627`.
- **Drift-resilient Motion-SQI (`50%` duty, 2T)**: raw CVaR-10%=`-0.04764` vs. drift-resilient MAD=`-0.04739` (`+0.00025`).

---

## [1.0.0] - 2026-12-31 — DREAMT Core Pipeline & Benchmarks
Freezes the complete end-to-end DREAMT v2.2.0 (`N=100`, `80,189` epochs) pipeline, benchmarks, statistical engine, 8 publication figures, 8 booktabs LaTeX tables, and baseline documentation.

### Historical Tag Mapping
- `phase0` (`6a63f82`): Workspace scaffold, `.env` path boundaries, atomic I/O, seeding, test fixtures.
- `phase1` (`f250474`): Phase-aligned DREAMT v2.2.0 audit (`mixed_epochs 12,816 -> 233`, 3 offset-discontinuity subjects `S027, S048, S077`), 3/4/5-class label maps, frozen `5×3` SGKF splits (`6b0000a3...`).
- `phase2` (`64dd660`): 77 strictly causal features (`65.4 s`, `0.250%` missing, SampEn NaN `37.67% -> 0.60%`), metrics, tuned causal HMM (`0 s`), sanity checks (`Full-77` HMM κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07 m`).
- Phase 3A (`c141be9`): 13-node shared-cost Energy DAG (`acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep`), LED sweep (`0.1–5.0 mW`), Additive vs. DAG Kendall-τ=`0.76853` (`28/45` dominated), theory propositions.
- Phase 3B (`f466698`): Resumable tri-objective MOFS (`nsga2` `25,920` evals, `moead` `25,920` evals, `random` `8,239` 1-seed evals, single-obj & A8a–A8c ablations), ±50% MC within-tier flip `0.58%` (`nsga2`) / `2.01%` (`moead`).
- `phase4a` (`1f4d131`): Strictly causal 3-tier cascade (`15/15` temp scaling, `E_warmup=38.70 mJ`), `static_tier2` HMM κ₄=`0.3376` (`80.29 mJ/ep`), `A10c B=6` κ₄=`0.3189` (`51.69 mJ/ep`), `A11b` κ₄=`0.3157` (`55.37 mJ/ep`).
- `phase4b` (`fcb24e7`): Calibration reliability, buffer-fill tax (`21.43%` vs. `3.39%`), stage-conditioned routing, multi-modal dropout CVaR-10%, real compiled Cortex-M4F export (`naive_fp64` `4,369,304 B` → `soa_fp32` `814,896 B` → `soa_int16` `532,736 B` Flash / `0 B` static SRAM, nRF52840 `67.7%` PASS, Apollo4 `25.4%` PASS, `Δκ=0.0`).
- `phase5a` (`56e24df`): Local RTX 4070 SUPER seq DL (`Causal1DTCN` κ₄=`0.2715`, `CNNBiGRU` κ₄=`0.3106`, `177.2 MB` VRAM, `141.4 s`) + verified raw 64 Hz export `(80189, 4, 1920)` `float16`.
- `phase5b` (`3fc2831`): Standalone DGX `NVIDIA A100-SXM4-40GB` raw-signal SOTA (`52m10s`, `29,871 MB` VRAM, `bf16`): `SleepPPGNet_Causal_BVP` (`0.2704`, `1,682 ms`), `SleepPPGNet_Causal_BVP_ACC` (`0.3100`, `1,712 ms`), `STFT_UNet_BVP_ACC` (`0.3241`, MCU FAIL).
- `phase6` (`28a5c81`): Subject-level `stats_suite.py` (5,000-rep bootstrap, NI/TOST, Holm-Bonferroni Wilcoxon, Friedman CD=`1.51`, `N=97` sensitivity, equity/OSA battery audit, modality/DSP-node Jaccard), 8 polished Okabe-Ito PNG/PDF figures with non-empty assertions, 8 booktabs `.tex` tables, updated docs.
- Versioned Governance & Snapshot (`v1.0.0`): Added `docs/PROJECT_STATE.md`, `docs/ROADMAP.md`, `docs/rfcs/`, `scripts/freeze_release_snapshot.sh`, and immutable lightweight snapshot at `OUTPUT_DIR/releases/v1.0.0/`.

### Verified Metrics Baseline
- `Full-77` HMM: pooled κ₄=`0.3187` | `static_tier2`: `0.3376` (`80.29 mJ/ep`) | `A10c B=6`: `0.3189` (`51.69 mJ/ep`) | `A11b`: `0.3157` (`55.37 mJ/ep`)
- `pytest tests/`: `43 passed`
- Output bundle: `OUTPUT_DIR/releases/v1.0.0/` (lightweight snapshot, zero heavy caches)
