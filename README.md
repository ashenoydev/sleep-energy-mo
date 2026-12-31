# SleepEnergyMO

*Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging*

![Python](https://img.shields.io/badge/Python-3.14.4-0072B2)
![Target MCU](https://img.shields.io/badge/Target_MCU-ARM_Cortex--M4F-E69F00)
![Primary Cohort](https://img.shields.io/badge/DREAMT_v2.2.0-N%3D100-009E73)
![External Cohort](https://img.shields.io/badge/NSRR_MESA-v3.1_Next-CC79A7)
![Release](https://img.shields.io/badge/Release-v2.5.0_Frozen-009E73)
![Tests](https://img.shields.io/badge/pytest-72%2F72_passing-009E73)

**How much optical sensing does strictly causal wearable sleep staging actually need on a constrained microcontroller?** Continuous wrist PPG LED+AFE operation dominates wearable energy (`77.4 mJ` per 30 s epoch, ~`94.5%` of total subsystem energy). **SleepEnergyMO** addresses this through: (i) a **13-node shared-cost sensor/DSP Energy DAG** that removes additive double-counting, (ii) **strictly causal (`0 s` lookahead) dynamic sensing** with dwell locking and cold-start HRV buffer-fill mitigation, and (iii) **real cross-compiled 2-tier ARM Cortex-M4F deployment** (`355,876 B` Flash `[-33.2%]`, complete `31,574 B` runtime SRAM, `14.96/9.98 ms` worst-case latency, and **`25.63 mJ/ep`** at `25 Hz` causal PPG).

---

## 1. Versioned Milestone & Rollup Architecture

Historical linear build tags (`phase0`–`phase6`) are preserved verbatim as individual minor versions (`v1.0`–`v1.6`) under frozen **`v1.0.0`**. Every minor version carries a rigorous 8-section RFC ([docs/rfcs/README.md](docs/rfcs/README.md)) and rolls up into its major version document under `docs/releases/` ([v1.md](docs/releases/v1.md), [v2.md](docs/releases/v2.md), [v3.md](docs/releases/v3.md)). See also [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md).

### Version 1 Rollup — DREAMT Core Pipeline ([docs/releases/v1.md](docs/releases/v1.md), Frozen `tag: v1.0.0`)
| Version | Legacy Tag | Status | Scope & RFC |
|---|---|---|---|
| **`v1.0`** | `phase0` (`6a63f82`) | Frozen | Infrastructure, `.env` path isolation, atomic I/O, seeding, heartbeat, YAML configs ([RFC-v1.0](docs/rfcs/RFC-v1.0-infrastructure-and-guardrails.md)) |
| **`v1.1`** | `phase1` (`f250474`) / `phase2` | Frozen | DREAMT v2.2.0 alignment (`mixed 12,816→233`), `S027/S048/S077` flags, 77 causal features ([RFC-v1.1](docs/rfcs/RFC-v1.1-dreamt-alignment-and-causal-features.md)) |
| **`v1.2`** | `phase2` (`64dd660`) | Frozen | `Full-77` LightGBM, inner-fold temp scaling (`ECE=0.0462`), causal HMM (`0 s`, `κ₄=0.3187`) ([RFC-v1.2](docs/rfcs/RFC-v1.2-tabular-baselines-and-causal-hmm.md)) |
| **`v1.3`** | Phase 3A/3B (`c141be9`/`f466698`) | Frozen | 13-node Energy DAG (`+73.0 mJ/ep` cliff, τ=`0.76853`), NSGA-II / MOEA/D (`25,920` evals) ([RFC-v1.3](docs/rfcs/RFC-v1.3-shared-cost-energy-dag-and-mofs.md)) |
| **`v1.4`** | `phase4a`/`phase4b` | Frozen | 3-tier causal cascade, buffer-fill tax diagnosis, Cortex-M4F `soa_int16` (`532.7 KB`) ([RFC-v1.4](docs/rfcs/RFC-v1.4-causal-3tier-cascade-audits-and-c-export.md)) |
| **`v1.5`** | `phase5a`/`phase5b` | Frozen | Local RTX 4070S & DGX A100 raw-signal/STFT DL baselines on `80,189` identical epochs ([RFC-v1.5](docs/rfcs/RFC-v1.5-local-and-dgx-a100-dl-benchmarks.md)) |
| **`v1.6`** | `phase6` (`28a5c81`) / `v1.0.0` | Frozen | `N=100` stats suite (`n_boot=5,000`), equity/OSA audit, 8 PNG/PDF figs, 8 `.tex` tables ([RFC-v1.6](docs/rfcs/RFC-v1.6-subject-stats-equity-figures-and-tables.md)) |

### Version 2 Rollup — DREAMT Scientific Upgrades ([docs/releases/v2.md](docs/releases/v2.md), **FROZEN at `v2.5.0`**)
| Version | Status | Scope & Key Deliverables |
|---|---|---|
| **`v2.1`** | **Completed** (`tag: v2.1.0`, [RFC-v2.1](docs/rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md)) | `SIMPLIFY_2TIER` ablation (`ACC → PPG`, `p=0.036244`), `D_min=40` dwell + `blend_t0_short_ppg`, and matched-energy duty curves (`10%–90%`, `63` rows). |
| **`v2.2`** | **Implemented** (`tag: v2.2.0`, [RFC-v2.2](docs/rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md)) | Equal-budget `random_eq25920` (`25,920` evals), CAFS/Greedy-DAG/mRMR/MI/L1/RFE, unified `HV`/`IGD+`/`ε+` (`ref_front=276`), formal DAG & Propositions 1–2 proofs. |
| **`v2.3`** | **Implemented** (`tag: v2.3.0`, [RFC-v2.3](docs/rfcs/RFC-v2.3-fair-dl-baselines.md)) | Fair non-strawman DGX A100 DL baselines (class-weighted STFT-UNet, non-causal SleepPPG-Net, `3c/4c` parity; causal gap `+0.01607`, weighted ECE `0.1137`). |
| **`v2.4`** | **Implemented** (`tag: v2.4.0`, [RFC-v2.4](docs/rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md)) | 2-tier Cortex-M4F (`355,876 B` Flash `[-33.2%]`, complete `31,574 B` SRAM, `14.96/9.98 ms` lat), `64/32/25 Hz` causal PPG sweep (`25.63 mJ/ep`, `81.2` watch / `27.1` ring nt), Nordic PPK2 harness. |
| **`v2.5` (`v2.5.0` Freeze)** | **Frozen** (`v2.5.0`, [RFC-v2.5](docs/rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md)) | `22`-method unified `3c/4c` stats (`n_boot=5,000`), apples-to-apples per-stage F1, sleep-trend estimator, `Sex×Method`/`OSA×Method` interactions, 8 polished figs + 8 `.tex` tables, immutable SHA256 snapshot. |

### Version 3 Rollup — 100% NSRR MESA External Validation ([docs/releases/v3.md](docs/releases/v3.md), Freeze Target `v3.2.0`)
| Version | Status | Scope & Key Deliverables |
|---|---|---|
| **`v3.1`** | Planned (`MESA` downloading, [RFC-v3.1](docs/rfcs/RFC-v3.1-mesa-audit-and-harmonized-extract.md)) | 1,835-subject CONSORT audit, finger-PPG SQI check, harmonized Movement + Cardiac 2-tier causal extraction. |
| **`v3.2` (`v3.2.0` Freeze)** | Planned ([RFC-v3.2](docs/rfcs/RFC-v3.2-mesa-locked-eval-and-artifact-freeze.md)) | Locked zero-shot eval (Protocol 1), internal replication (Protocol 2), refreshed Table 3 / Fig 7 / Fig 8, Python 3.12 ACM reproducibility Docker artifact. |

---

## 2. Verified Headline Benchmarks (DREAMT v2.2.0: `N=100`, `80,189` Epochs, 5-Fold Subject-Grouped CV)

*All energy values are **analytical subsystem estimates** (`ASSUMPTION` IC constants; Nordic PPK2 benchtop traces `PENDING`). Memory Fit (Flash/SRAM) is explicitly separated from the `≤ 500 ms` streaming latency budget.*

### Table 1 — `v2.1` Matched-Energy Dynamic Scheduling (~50–55 mJ/ep, 60% Target, 2-Tier + `blend_t0_short_ppg`)

| Policy (`60%` target, `2-tier` `ACC → PPG`) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (min) | Energy (mJ/ep) | Buf-Fill | Wake-ups/nt | 20% Motion+Drift CVaR-10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A11b_v2_dwell`** (`D_min=40, off=10`) **[Best]** | **`0.3239`** | **`0.3016`** | **`0.4323`** | `45.1` | `52.46` (`-36.0%` vs Full-77) | `16.55%` | `8.64` | `-0.1078` |
| `A10c_time_of_night_b6` (`tr∩te=0`) | `0.3233` | `0.3013` | `0.4281` | **`43.9`** | `53.71` | **`3.37%`** | **`1.80`** | `-0.0518` |
| `A11e_v2_transition` (α=`0.35`) | `0.3222` | `0.2999` | `0.4240` | `45.2` | `53.18` | `19.72%` | `10.47` | `-0.1021` |
| `A11c_v2_voi_warmup` (`D_min=40`) | `0.3116` | `0.2888` | `0.4141` | `46.3` | **`49.58`** | `16.77%` | `8.28` | `-0.1060` |
| `periodic_B60` (30-min macro) | `0.3063` | `0.2839` | `0.4137` | `44.8` | `49.87` | `17.34%` | `8.56` | `-0.0524` |
| `periodic_B12` (6-min micro) | `0.2901` | `0.2667` | `0.3875` | `45.9` | `50.47` | `83.43%` | `40.57` | `-0.0293` |
| `random_bernoulli` (5-seed) | `0.2863` | `0.2639` | `0.3841` | `46.8` | `57.57` | `99.43%` | `193.2` | **`-0.0146`** |

### Table 2 — `v1.0.0` Static Tiers, Classical Full-77 & Deep Learning Benchmarks

| Method | Energy (mJ/ep) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (min) | Buf-Fill | Delay | MCU Status (nRF52840 / Apollo4) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Static Tier 0 (`ACC`) | `0.37` | `0.2787` | `0.2587` | `0.3659` | `46.6` | — | `0 s` | `PASS` / `PASS` |
| Static Tier 1 (`ACC+EDA+TEMP`) | `2.05` | `0.2758` | `0.2584` | `0.3613` | `47.6` | — | `0 s` | `PASS` / `PASS` |
| Full-77 LightGBM + Causal HMM | `81.90` | `0.3187` | `0.2985` | `0.4426` | `45.1` | — | `0 s` | `PASS` / `PASS` |
| Static Tier 2 (NSGA-II Optical) | `80.29` | **`0.3376`** | **`0.3136`** | **`0.4492`** | `45.6` | — | `0 s` | **`PASS` (`532.7 KB` INT16) / `PASS`** |
| `A10c B=6` (`v1.0.0` Clock Schedule) | **`51.69`** (`-36.9%`) | `0.3189` | `0.2834`* | `0.4402` | `46.3` | `3.38%` | `0 s` | **`PASS` / `PASS`** |
| `A11b` (`v1.0.0` 3-Tier ref) | `55.37` (`-32.4%`) | `0.3157` | `0.2922` | `0.4299` | **`44.4`** | `21.43%` | `0 s` | **`PASS` / `PASS`** |
| `Causal1DTCN` (Local Feature DL) | `82.01` | `0.2715` | `0.2537` | `0.3905` | `55.7` | — | `0 s` | `PASS` / `PASS` |
| `CNNBiGRU` (Local Feature DL) | `82.00` | `0.3106` | `0.2911` | `0.4217` | `55.1` | — | Whole-Night | nRF SRAM `FAIL (140.1%)` |
| `SleepPPGNet` Causal BVP (DGX) | `94.29` | `0.2704` | `0.2433` | `0.3277` | `55.6` | — | `0 s` | nRF Flash `98.3%` / Lat `1,682 ms FAIL` |
| `SleepPPGNet` Causal BVP+ACC (DGX) | `94.70` | `0.3100` | `0.2722` | `0.3427` | `45.1` | — | `0 s` | nRF Flash `98.3%` / Lat `1,712 ms FAIL` |
| `STFT-UNet` BVP+ACC (DGX) | `82.34` | `0.3241` | `0.3117` | `0.3458` | `51.2` | — | Whole-Night | nRF & Apollo4 `FAIL` |

*\*Subject-wise mean from `per_subject_cascade_summary.csv` (`0.2979` in `cascade_summary.json`).*

### Key Systems Findings
- **Optical Activation Cliff & DAG Dominance:** `+73.0 mJ/ep` jump to activate optical PPG; additive cost summation mis-ranks `28/45` (`62.2%`) subsets (Kendall-τ = `0.76853`).
- **Equal-Budget MOFS (`v2.2`):** At identical `25,920` evaluations under unified reference `[1.0, 1.5, 1.05]`, `moead` (`hv=0.16721`, `igd+=0.02591`) and `nsga2` (`hv=0.16650`, `igd+=0.02366`) outperform `random_eq25920` (`hv=0.15747`, `igd+=0.04467`) and greedy/classical comparators.
- **Cold-Start HRV Buffer-Fill Tax (`v2.1`):** Ultradian dwell (`D_min=40`) + short-PPG blending cuts buffer-fill (`21.43% → 16.55%`) and wake-ups (`12.36 → 8.64/night`).
- **Real ARM Cortex-M4F Footprint:** Cross-compiled via `arm-none-eabi-gcc -Os` (`naive_fp64 4.37 MB` → `soa_fp32 814.9 KB` → **`soa_int16 532.7 KB` Flash**, `67.7%` nRF52840 avail / `25.4%` Apollo4, `100%` class match, `Δκ = 0.0`).
- **Statistical Rigor:** Subject-level `N=100` Friedman omnibus **`p = 1.24e-15`** (`CD = 1.5098`); OSA-adaptive PPG duty Spearman **`r = -0.2260, p = 0.0238`**; upstream alignment sensitivity `N=97 vs N=100` shifts `κ₄ < 0.001` for LightGBM/cascade models.

---

## 3. Repository Layout

```text
SleepEnergyMO/
├── main.py                      # Unified CLI (--stage, --config, --smoke-test, --venue-track, --curves-only)
├── run_*.py                     # Standalone runners (baselines, nsga2, moead, cascade, dl_local)
├── configs/                     # data.yaml, energy.yaml, search.yaml, cascade.yaml, mcu_profiles/
├── dgx_bundle/                  # Standalone Docker training bundle for DGX A100 raw-signal SOTA
├── scripts/                     # setup_workspace.py, check_system.sh, import_ppk2.py, freeze_release_snapshot.sh
├── src/
│   ├── audit/                   # label_maps.py, dreamt_audit.py, make_splits.py
│   ├── features/                # registry.py (77 causal features), extract_dreamt.py
│   ├── models/                  # temporal_smoother.py, baselines.py, sanity_checks.py, dl_feature_seq.py
│   ├── energy/                  # dag.py, mcu_constraints.py, sensitivity.py, c_export.py
│   ├── search/                  # operators.py, mofs.py, indicators.py, mofs_v2.py
│   ├── cascade/                 # tiers.py, gate.py, simulate.py, audits_and_robustness.py, v2_policies.py
│   ├── eval/                    # metrics.py, stats_suite.py, make_figures.py, make_latex_tables.py
│   └── utils/                   # paths.py, io_atomic.py, seeding.py, logging_utils.py, progress.py
├── tests/                       # pytest suite (causality, leakage, DAG, MOFS v1/v2, C-export, cascade_v2)
├── docs/                        # PROJECT_STATE.md, ROADMAP.md, theory_dag_and_propositions.md, ...
│   ├── releases/                # Broad rollups: v1.md, v2.md, v3.md
│   └── rfcs/                    # README.md, TEMPLATE.md, RFC-v1.0..v1.6, RFC-v2.1..v2.5, RFC-v3.1..v3.2
├── CHANGELOG.md                 # Keep-a-Changelog & strictly monotonic SemVer history
├── GEMINI.md                    # Agent hard rules & RFC/rollup governance
└── README.md                    # This document
```

---

## 4. Environment Setup, Data Access & Reproducible CLI Quickstart

```bash
source .venv/bin/activate
pytest tests/
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
bash scripts/freeze_release_snapshot.sh v1.0.0
```

| CLI `--stage` | Version | Purpose |
|---|---|---|
| `verify_data` | `v1.1` | DREAMT phase-offset audit, label maps & frozen `5×3` SGKF splits |
| `features` | `v1.1` | 77 strictly causal features (`--non-causal-ablation` for A12) |
| `energy` | `v1.3` | 13-node Energy DAG, LED sweep, MC sensitivity |
| `optimize` | `v1.3` | Nested tri-objective MOFS (`nsga2`, `moead`, comparators) |
| `cascade` | `v1.4` | Causal 3-tier cascade, calibration & A10–A12 ablations |
| `c_export` | `v1.4` | ARM Cortex-M4F pure-C99 `soa_fp32` / `soa_int16` export |
| `dl_local` | `v1.5` | Local RTX 4070 SUPER `Causal1DTCN` & `CNNBiGRU` baselines |
| `report` | `v1.6` | `stats_suite.py` (5,000-rep bootstrap), 8 PNG/PDF figs, 8 `.tex` tables |
| `cascade_v2` | `v2.1` | `SIMPLIFY_2TIER`, `D_min=40` dwell + `blend_t0_short_ppg`, `--curves-only` duty sweep |
| `optimize_v2` | `v2.2` | Equal-budget `random_eq25920`, CAFS/Greedy-DAG/mRMR/MI/L1/RFE, unified indicators |
| `mesa_audit` / `mesa_extract` / `mesa_eval` | `v3.1`–`v3.2` | Scaffolded NSRR MESA external validation stages |

---

## 5. Generated Publication Artifacts & Honest Limitations
- **8 Figures (`OUTPUT_DIR/figures/`, Okabe-Ito 300-DPI PNG + PDF, non-empty assertions):** `fig1_hero_pareto` through `fig8_stats_robustness`.
- **8 LaTeX Booktabs Tables (`OUTPUT_DIR/tables/`):** `table1_energy_dag.tex` through `table8_tier_routing_audit.tex` (`nan=0, none=0, empty_rows=0`).
- **Compliance Docs:** [docs/TRIPOD_AI_CHECKLIST.md](docs/TRIPOD_AI_CHECKLIST.md), [docs/hardware_eval.md](docs/hardware_eval.md), [docs/datasheet_provenance_audit.md](docs/datasheet_provenance_audit.md), [docs/SAQC_TO_JOURNAL_DELTA.md](docs/SAQC_TO_JOURNAL_DELTA.md), [docs/limitations.md](docs/limitations.md), [docs/related_work.md](docs/related_work.md).
- **Key Caveats:** Analytical energy estimates (`PPK2` pending); night-level TST (`ICC=0.5639`) represents trend estimation, not clinical PSG; `v2.1` dwell trades higher κ₄ for steeper `20% motion+drift` CVaR (`-0.1078` vs `-0.0518`); MESA held cleanly for `v3.1`–`v3.2` until `v2.5.0` freezes.
- **Citation:** *Manuscript & BibTeX stub pending acceptance.*
