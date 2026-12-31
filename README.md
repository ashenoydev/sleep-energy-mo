# SleepEnergyMO

*Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging*

![Python](https://img.shields.io/badge/Python-3.14.4-0072B2)
![Target MCU](https://img.shields.io/badge/Target_MCU-ARM_Cortex--M4F-E69F00)
![Primary Cohort](https://img.shields.io/badge/DREAMT_v2.2.0-N%3D100-009E73)
![External Cohort](https://img.shields.io/badge/NSRR_MESA-v3.0_Next-CC79A7)
![Release](https://img.shields.io/badge/Release-v2.1.0_(v1.0.0_Frozen)-56B4E9)
![Tests](https://img.shields.io/badge/pytest-49_passed-009E73)

**How much optical sensing does strictly causal wearable sleep staging actually need on a constrained microcontroller?** Continuous wrist PPG LED+AFE operation dominates wearable energy (`77.4 mJ` per 30 s epoch, ~`94.5%` of total subsystem energy). **SleepEnergyMO** addresses this through: (i) a **13-node shared-cost sensor/DSP Energy DAG** that removes additive double-counting, (ii) **strictly causal (`0 s` lookahead) dynamic sensing** with explicit optical warm-up and cold-start HRV buffer-fill accounting, and (iii) **real cross-compiled ARM Cortex-M4F deployment** (`532.7 KB` INT16 Structure-of-Arrays, `0 B` static SRAM).

---

## 1. Versioned Milestone Architecture

Historical linear build tags (`phase0`–`phase6`) are preserved verbatim as milestones under **`v1.0.0`**. All ongoing work follows Semantic Versioning ([docs/ROADMAP.md](docs/ROADMAP.md), [CHANGELOG.md](CHANGELOG.md), [docs/rfcs/README.md](docs/rfcs/README.md)).

| Version | Status | Scope & Key Deliverables |
|---|---|---|
| **`v1.0.0`** | **Frozen** (legacy `phase0`–`phase6`) | DREAMT v2.2.0 core pipeline (`100` subjects / `80,189` phase-aligned epochs), 77 causal features, 13-node shared-cost Energy DAG, NSGA-II/MOEA/D MOFS, 3-tier cascade + diagnostics, Cortex-M4F pure-C99 export, local & DGX A100 DL benchmarks, subject-level stats (`N=100`, 5,000 bootstrap), 8 figures, 8 LaTeX tables. Snapshot archived in `OUTPUT_DIR/releases/v1.0.0/`. See [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md). |
| **`v2.1.0`** | **Completed** (`tag: v2.1.0`, [RFC-001](docs/rfcs/RFC-001-cascade-coldstart-and-tier-ablation.md)) | `SIMPLIFY_2TIER` ablation (`ACC → PPG`, `p=0.036244`), cold-start dwell + `blend_t0_short_ppg` (`D_min=40`, `min_off=10`), and matched-energy duty-cycle curves (`10%–90%`, `63` rows). |
| **`v2.2`** | Planned | Equal-budget MOFS (`25,920` Random + CAFS-inspired/Greedy-DAG/mRMR/MI/L1/RFE + IGD+/ε-indicator + formal DAG & Propositions 1–2 proofs). |
| **`v2.3`** | Planned | Fair non-strawman DGX A100 DL baselines (class-weighted STFT U-Net, non-causal SleepPPG-Net, 3-class & 4-class parity). |
| **`v2.4`** | Planned | 2-tier Cortex-M4F full runtime SRAM (`-fstack-usage` + ring buffers + worst-case latency), causal `64/32/25 Hz` PPG rate sweep, and Nordic PPK2 bench harness. |
| **`v2.5` → `v2.0.0` Freeze** | Planned | Probabilistic sleep-architecture trend estimator vs. training-mean baseline, formal `Sex×Method` & `OSA×Method` interaction stats, verified bibliography, refreshed figures/tables, SHA256 snapshot freeze. |
| **`v3.0`–`v3.1` → `v3.0.0`** | Next (`MESA` downloading) | Locked zero-shot external validation across 100% of official NSRR MESA overlap (`1,835` subjects, harmonized Movement + Cardiac 2-tier schema), internal replication, refreshed Table 3 / Fig 7 / Fig 8, and Python 3.12 ACM reproducibility Docker artifact. See [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md). |

---

## 2. Verified Headline Benchmarks (DREAMT v2.2.0: `N=100`, `80,189` Epochs, 5-Fold Subject-Grouped CV)

*All energy values are **analytical subsystem estimates** (`ASSUMPTION` IC constants; Nordic PPK2 benchtop traces `PENDING`). Memory Fit (Flash/SRAM) is explicitly separated from the `≤ 500 ms` streaming latency budget.*

### Table 1 — `v2.1.0` Matched-Energy Dynamic Scheduling (~50–55 mJ/ep, 60% Target, 2-Tier + `blend_t0_short_ppg`)

| Policy (`60%` target, `2-tier` `ACC → PPG`) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (min) | Energy (mJ/ep) | Buf-Fill | Wake-ups/nt | 20% Motion+Drift CVaR-10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A11b_v2_dwell`** (`D_min=40, off=10`) **[Best]** | **`0.3239`** | **`0.3016`** | **`0.4323`** | `45.1` | `52.46` (`-36.0%` vs Full-77) | `16.55%` | `8.64` | `-0.1078` |
| `A10c_time_of_night_b6` (`tr∩te=0`) | `0.3233` | `0.3013` | `0.4281` | **`43.9`** | `53.71` | **`3.37%`** | **`1.80`** | `-0.0518` |
| `A11e_v2_transition` (α=`0.35`) | `0.3222` | `0.2999` | `0.4240` | `45.2` | `53.18` | `19.72%` | `10.47` | `-0.1021` |
| `A11c_v2_voi_warmup` (`D_min=40`) | `0.3116` | `0.2888` | `0.4141` | `46.3` | **`49.58`** | `16.77%` | `8.28` | `-0.1060` |
| `periodic_B60` (30-min macro) | `0.3063` | `0.2839` | `0.4137` | `44.8` | `49.87` | `17.34%` | `8.56` | `-0.0524` |
| `periodic_B12` (6-min micro) | `0.2901` | `0.2667` | `0.3875` | `45.9` | `50.47` | `83.43%` | `40.57` | `-0.0293` |
| `random_bernoulli` (5-seed) | `0.2863` | `0.2639` | `0.3841` | `46.8` | `57.57` | `99.43%` | `193.2` | **`-0.0146`** |

*`v2.1.0` ablations (`OUTPUT_DIR/cascade_v2/`): **`SIMPLIFY_2TIER`** (`3T − 2T` med `-0.00549`, Wilcoxon **`p = 0.036244`**); ultradian dwell sweep (`D_min=20`: `0.3204` < **`D_min=40`: `0.3239`** > `D_min=60`: `0.3161`); gain vs. `v1.0.0 A11b` (`+0.0082` κ₄, `-2.91 mJ/ep`, `-30.1%` wake-ups, `-4.88 pp` buffer-fill); `masked_t2_lgbm` logged as honest negative result (`0.3042`).*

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

*Energy values are analytical subsystem estimates (`ASSUMPTION` IC constants; Nordic PPK2 pending). Memory Fit (Flash/SRAM) is separated from `≤500 ms` streaming latency. \*Subject-wise mean from `per_subject_cascade_summary.csv` (`0.2979` in `cascade_summary.json`).*

### Key Systems Findings
- **Optical Activation Cliff & DAG Dominance:** `+73.0 mJ/ep` jump to activate optical PPG; additive cost summation mis-ranks `28/45` (`62.2%`) subsets (Kendall-τ = `0.76853`).
- **Cold-Start HRV Buffer-Fill Tax:** Repeated PPG wake-ups trap epochs in the 10-epoch (5-min) HRV warm-up window; ultradian dwell (`D_min=40`) + short-PPG blending cuts buffer-fill (`21.43% → 16.55%`) and wake-ups (`12.36 → 8.64/night`).
- **Real ARM Cortex-M4F Footprint:** Cross-compiled via `arm-none-eabi-gcc -Os` (`naive_fp64 4.37 MB` → `soa_fp32 814.9 KB` → **`soa_int16 532.7 KB` Flash**, `67.7%` nRF52840 avail / `25.4%` Apollo4, `100%` class match, `Δκ = 0.0`).
- **Statistical Rigor:** Subject-level `N=100` Friedman omnibus **`p = 1.24e-15`** (`CD = 1.51`); OSA-adaptive PPG duty Spearman **`r = -0.226, p = 0.0238`**; upstream alignment sensitivity `N=97 vs N=100` shifts `κ₄ < 0.001` for LightGBM/cascade models.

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
│   ├── search/                  # operators.py, mofs.py
│   ├── cascade/                 # tiers.py, gate.py, simulate.py, audits_and_robustness.py, v2_policies.py
│   ├── eval/                    # metrics.py, stats_suite.py, make_figures.py, make_latex_tables.py
│   └── utils/                   # paths.py, io_atomic.py, seeding.py, logging_utils.py, progress.py
├── tests/                       # 49 pytest tests (causality, leakage, DAG, MOFS, C-export, cascade_v2)
├── docs/                        # PROJECT_STATE.md, ROADMAP.md, hardware_eval.md, limitations.md, ...
│   ├── releases/                # v1.0.0.md, v1.x.md, v2.0.0.md, v2.x.md
│   └── rfcs/                    # README.md, TEMPLATE.md, RFC-001-cascade-coldstart-and-tier-ablation.md
├── CHANGELOG.md                 # Keep-a-Changelog & Semantic Versioning history
├── GEMINI.md                    # Agent hard rules & governance guardrails
└── README.md                    # This document
```

---

## 4. Environment Setup, Data Access & Reproducible CLI Quickstart

### Setup & Data Boundaries
1. Activate the project virtualenv and install dependencies from `requirements.txt` (copy `.env.example` to `.env`; never commit `.env`).
2. Configure `.env` paths: `DATA_DIR` (heavy caches), `OUTPUT_DIR` (lightweight stats/figures/tables), `MESA_DIR` (NSRR MESA), `DREAMT_DIR` (DREAMT v2.2.0), and `SCRATCH_DIR` (local atomic staging).
3. **Restricted Datasets Not Bundled:** Obtain **DREAMT v2.2.0** via PhysioNet and **MESA** via NSRR independently. Heavy files (`*.parquet`, `*.pt`, `*.npz`, `*.edf`, `*.xml`) and `dgx_results/` remain strictly outside Git.

### CLI Stage Reference (`main.py`)

```bash
source .venv/bin/activate
pytest tests/                                                            # 49 passed
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
bash scripts/freeze_release_snapshot.sh v1.0.0                           # immutable light snapshot
```

| CLI `--stage` | Version | Purpose |
|---|---|---|
| `verify_data` | `v1.0.0` | DREAMT phase-offset audit, label maps & frozen `5×3` SGKF splits |
| `features` | `v1.0.0` | 77 strictly causal features (`--non-causal-ablation` for A12) |
| `energy` | `v1.0.0` | 13-node Energy DAG, LED sweep, MC sensitivity |
| `optimize` | `v1.0.0` | Nested tri-objective MOFS (`nsga2`, `moead`, comparators) |
| `cascade` | `v1.0.0` | Causal 3-tier cascade, calibration & A10–A12 ablations |
| `c_export` | `v1.0.0` | ARM Cortex-M4F pure-C99 `soa_fp32` / `soa_int16` export |
| `dl_local` | `v1.0.0` | Local RTX 4070 SUPER `Causal1DTCN` & `CNNBiGRU` baselines |
| `cascade_v2` | `v2.1.0` | `SIMPLIFY_2TIER`, `D_min=40` dwell + `blend_t0_short_ppg`, `--curves-only` duty sweep |
| `report` | `v1.0.0` | `stats_suite.py` (5,000-rep bootstrap), 8 PNG/PDF figs, 8 `.tex` tables |
| `mesa_audit` / `mesa_extract` / `mesa_eval` | `v3.0` | Scaffolded NSRR MESA external validation stages |

*DGX raw-signal SOTA (`SleepPPGNet_Causal_*`, `STFT_UNet_BVP_ACC`) runs via the standalone Docker bundle in `dgx_bundle/`.*

---

## 5. Generated Publication Artifacts

- **8 Figures (`OUTPUT_DIR/figures/`, Okabe-Ito 300-DPI PNG + vector PDF, non-empty plot assertions):** `fig1_hero_pareto`, `fig2_energy_anatomy`, `fig3_stage_routing_buffer_tax`, `fig4_case_studies`, `fig5_calibration_tier_audit`, `fig6_equity_forest`, `fig7_bland_altman`, `fig8_stats_robustness`.
- **8 LaTeX Booktabs Tables (`OUTPUT_DIR/tables/`, `journal` & `conference` tracks):** `table1_energy_dag.tex` through `table8_tier_routing_audit.tex` (`nan=0, none=0, empty_rows=0`).
- **Compliance & Audit Docs:** [docs/TRIPOD_AI_CHECKLIST.md](docs/TRIPOD_AI_CHECKLIST.md), [docs/hardware_eval.md](docs/hardware_eval.md), [docs/datasheet_provenance_audit.md](docs/datasheet_provenance_audit.md), [docs/SAQC_TO_JOURNAL_DELTA.md](docs/SAQC_TO_JOURNAL_DELTA.md), [docs/limitations.md](docs/limitations.md), [docs/related_work.md](docs/related_work.md).

---

## 6. Honest Limitations & Current Open Items

- Energy and battery figures are **datasheet-grounded analytical/counterfactual estimates** (`PPK2` benchtop current traces pending; mitigated via provenance audit, ±50% MC sensitivity, and `+50/+100 µW` platform floors).
- Night-level TST (`ICC=0.568`, wide LoA) represents **sleep-trend estimation**, not clinical-grade PSG replacement.
- Dwell-locked reactive policies (`v2.1.0`) trade higher accuracy for steeper synthetic `20% motion+drift` CVaR-10% (`-0.1078`) vs. deterministic schedules (`-0.0518`).
- `v1.0.0` Random Search ran 1 seed (`8,239` evals) vs. 3-seed `25,920` NSGA-II/MOEA/D (equalization scheduled in `v2.2`).
- Locked external validation on 100% of NSRR MESA (`1,835` overlap subjects) is held cleanly for `v3.0` until `v2.0.0` freezes.
- Manual DOI/citation verification is tracked in [docs/related_work.md](docs/related_work.md).

---

## 7. Compute Hardware, Governance & Citation

- **Compute:** Local workstation (`i7-12700`, `64 GB` RAM, `NVIDIA RTX 4070 SUPER 12 GB`; `max_workers <= 16`, VRAM cap `0.85`) and shared DGX (`NVIDIA A100-SXM4-40GB`, `nvcr.io/nvidia/pytorch:25.04-py3`).
- **Contributing & Governance:** Read [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) and [docs/ROADMAP.md](docs/ROADMAP.md) first; submit new methods/ablations via an RFC copied from [docs/rfcs/TEMPLATE.md](docs/rfcs/TEMPLATE.md), log diffs vs. `v1.0.0` in [CHANGELOG.md](CHANGELOG.md), and pass `pytest tests/`.
- **Citation:** *Manuscript & BibTeX stub pending acceptance.*
