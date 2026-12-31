# Changelog

All notable changes to **SleepEnergyMO** follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and **strictly monotonic Semantic Versioning**. Historical linear tags (`phase0`–`phase6`) are preserved verbatim as retroactive minor records (`v1.0`–`v1.6`) under Version 1 (`tag: v1.0.0`). See [`docs/releases/v1.md`](docs/releases/v1.md), [`docs/releases/v2.md`](docs/releases/v2.md), and [`docs/releases/v3.md`](docs/releases/v3.md).

## [Unreleased]

### Documentation Architecture Upgrade (`v1.0`–`v1.6` RFC Split & Broad Version Rollups)
- **Added**: Mandatory 8-section RFC template (`docs/rfcs/TEMPLATE.md`).
- **Added**: Full retroactive RFCs [`RFC-v1.0`](docs/rfcs/RFC-v1.0-infrastructure-and-guardrails.md) through [`RFC-v1.6`](docs/rfcs/RFC-v1.6-subject-stats-equity-figures-and-tables.md), migrated [`RFC-v2.1`](docs/rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md) & [`RFC-v2.2`](docs/rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md), and planned 8-section specs `RFC-v2.3`–`RFC-v2.5` and `RFC-v3.1`–`RFC-v3.2`.
- **Added**: Broad major version rollups [`docs/releases/v1.md`](docs/releases/v1.md), [`docs/releases/v2.md`](docs/releases/v2.md), and [`docs/releases/v3.md`](docs/releases/v3.md).
- **Fixed**: Removed backwards freeze notation (`v2.5 -> v2.0.0` is now strictly monotonic **`v2.5.0`**; MESA freeze is **`v3.2.0`**) and updated `GEMINI.md`, `README.md`, `docs/ROADMAP.md`, and `docs/PROJECT_STATE.md`.

### Planned (`v2.3`–`v2.5` → `v2.5.0` Freeze, then `v3.1`–`v3.2` → `v3.2.0` Freeze)
- `v2.3`: Fair non-strawman DGX A100 DL baselines (class-weighted STFT-UNet, non-causal SleepPPG-Net, `3c/4c` parity).
- `v2.4`: 2-tier Cortex-M4F full runtime SRAM (`-fstack-usage` + ring buffers + latency), causal `64/32/25 Hz` PPG rate sweep, Nordic PPK2 harness.
- `v2.5` (`v2.5.0` Freeze): Sleep-architecture trend estimator, `Sex×Method`/`OSA×Method` interactions, paired `a11d_entropy_uncal`, verified DOIs, refreshed figs/tables, SHA256 snapshot.
- `v3.1`–`v3.2` (`v3.2.0` Freeze): 100% NSRR MESA (`1,835` overlap) CONSORT audit, harmonized 2-tier causal extraction, locked zero-shot + internal replication, refreshed Table 3 / Fig 7 / Fig 8, Python 3.12 ACM Docker artifact.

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
