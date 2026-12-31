# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Abstract
Wearable sleep staging faces a severe **optical activation cliff**: keeping wrist PPG LED+AFE rails active consumes ~`94.5%` of total subsystem energy (`77.4 mJ` per 30 s epoch vs. `4.37 mJ` for non-optical `ACC+EDA+TEMP`). **SleepEnergyMO** addresses this through (1) a 13-node shared-cost Energy DAG, (2) modality-aware tri-objective evolutionary feature selection optimizing epoch classification (`f1`), composite night-level endpoint error (`f2`), and DAG energy (`f3`), and (3) a strictly causal (`0 s` lookahead) 3-tier adaptive sensing cascade compiled to pure-C99 Cortex-M4F Structure-of-Arrays (`soa_int16`, **`532.7 KB` Flash, `0 B` static SRAM**).

*Target Venue Scope:* Journal track (e.g., IEEE TBME / npj Digital Medicine / IMWUT) with a secondary conference profile (`--venue-track {journal,conference}`).

## Version & Release Overview
Historical linear build stages (`phase0`–`phase6` git tags) are preserved and frozen under **`v1.0.0`**. Click any version below for detailed scope, verified numbers, and release notes (see also [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md)):

| Version | Focus | Status | Legacy Tags / Branch | Details |
|---|---|---|---|---|
| **`v1.0.0`** | **DREAMT Core Pipeline & Benchmarks** (`N=100`, `80,189` ep, stats, 8 figs, 8 tables) | **Frozen** | `phase0`–`phase6` | [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md) |
| **`v1.1` / `v1.x`** | **Reviewer-Driven DREAMT Refinements** (RFC-gated ablations, Prop-2 `a11d`, DOI audit) | Open | `exp/v1.x-<slug>` | [docs/releases/v1.x.md](docs/releases/v1.x.md) |
| **`v2.0.0`** | **MESA External Validation & Artifact Freeze** (zero-shot eval, Fig 7/8 & Table 3 refresh, Py3.12 Docker) | Planned (`MESA` downloading) | `feat/v2.0-<slug>` | [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md) |
| **`v2.1` / `v2.x`** | **Rebuttal, Benchtop PPK2 Power & Camera-Ready** | Planned | `exp/v2.x-<slug>` | [docs/releases/v2.x.md](docs/releases/v2.x.md) |

## Verified `v1.0.0` Headline Results (DREAMT v2.2.0, `N=100` Subjects / `80,189` Epochs)
All models are evaluated on identical phase-aligned outer-fold OOF epochs (`5×3` subject-grouped nested CV, `seed=42`, split SHA256 `6b0000a3...`). Energies carry the mandatory stamp `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION`; Nordic PPK2 traces `PENDING`).

| Method | Delay | Pooled κ₄ | Subj κ₄ (Mean±SD) | Pooled MF1 | TST MAE (m) | Energy (mJ/ep) | MCU Status (nRF52840 / Apollo4) |
|---|---|---:|---:|---:|---:|---:|---|
| **`Full-77` (LightGBM+HMM)** | `0 s` | `0.3187` | `0.2985±0.1565` | `0.4426` | `45.07` | `81.90` | PASS / PASS |
| **`static_tier2` (NSGA-II Optical)** | `0 s` | **`0.3376`** | **`0.3136±0.1558`** | **`0.4492`** | `45.63` | `80.29` | **PASS (`532.7 KB` INT16) / PASS** |
| **`A10c B=6` (Scheduled Block)** | `0 s` | `0.3189` | `0.2834±0.1500`* | `0.4402` | `46.25` | **`51.69`** (`36.9%` sav) | **PASS (`532.7 KB` INT16) / PASS** |
| **`A11b` (Causal Entropy+Cal+SQI)** | `0 s` | `0.3157` | `0.2922±0.1433` | `0.4299` | **`44.44`** | `55.37` (`32.4%` sav) | **PASS (`532.7 KB` INT16) / PASS** |
| `Causal1DTCN` (INT8, Local DL) | `0 s` | `0.2715` | `0.2537±0.1455` | `0.3905` | `55.73` | `82.01` | PASS / PASS |
| `CNNBiGRU` (INT8, Local DL) | `night` | `0.3106` | `0.2911±0.1661` | `0.4217` | `55.08` | `82.00` | FAIL (SRAM `140.1%`) / PASS |
| `SleepPPGNet_Causal_BVP_ACC` (DGX) | `0 s` | `0.3100` | `0.2722±0.1563` | `0.3427` | `45.14` | `94.70` | Mem PASS (`98.3%`), **Lat FAIL (`1,712 ms`)** |
| `STFT_UNet_BVP_ACC` (DGX) | `night` | `0.3241` | `0.3117±0.1517` | `0.3458` | `51.21` | `82.34` | **FAIL (Fl `118.7%`, SR `1484%`) / FAIL (SR `375%`)** |

*\*Subject-level value from `per_subject_cascade_summary.csv`; pooled `0.3189` and `subj_kappa_mean=0.2979` in `cascade_summary.json`. Full statistical tests (NI/TOST, Holm-Bonferroni Wilcoxon, Friedman CD=`1.51`, `N=97` sensitivity, equity/OSA battery audit) are in [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) and `OUTPUT_DIR/stats/stats_suite_summary.json`.*

- **Real Compiled ARM Cortex-M4F Export (`arm-none-eabi-gcc -Os -mcpu=cortex-m4`)**: `naive_fp64` `4,369,304 B` (FAIL) → `soa_fp32` `814,896 B` (nRF FAIL) → **`soa_int16` `532,736 B` Flash / `0 B` static SRAM** (nRF52840 `67.7%` avail PASS, Apollo4 `25.4%` PASS, `100.0%` match, `Δκ=0.0`).
- **Head-to-Head vs. Raw-Signal SOTA (`N=100` Holm-Wilcoxon)**: `static_tier2` significantly outperforms `SleepPPGNet_Causal_BVP_ACC` (`med Δκ₄ = +0.0317`, `p_holm = 0.0105`, `r_rb = +0.347`) and ties `STFT_UNet_BVP_ACC` (`p_holm = 0.9863`).

## Repository Structure
```text
SleepEnergyMO/
├── main.py                      # Unified CLI (--stage, --config, --smoke-test, --venue-track)
├── run_*.py                     # Standalone runners (baselines, nsga2, moead, cascade, dl_local)
├── configs/                     # data.yaml, energy.yaml, search.yaml, cascade.yaml, mcu_profiles/
├── src/
│   ├── utils/                   # paths, atomic IO, seeding, progress heartbeat
│   ├── audit/                   # label maps, phase-offset audit, nested CV splits
│   ├── features/                # 77-feature registry & strictly causal extractor
│   ├── energy/                  # 13-node DAG, MCU constraints, sensitivity, Cortex-M4F c_export
│   ├── models/                  # causal HMM smoother, LightGBM baselines, local seq DL
│   ├── search/                  # modality-aware NSGA-II / MOEA/D / ablations
│   ├── cascade/                 # 3-tier causal gate, audits, robustness
│   └── eval/                    # metrics, stats_suite, make_figures, make_latex_tables
├── dgx_bundle/                  # Standalone Docker training bundle for DGX A100 raw-signal SOTA
├── scripts/                     # workspace setup, system check, PPK2 stub, freeze_release_snapshot.sh
├── tests/                       # 43 pytest unit/causality/leakage/C-export tests
├── docs/                        # PROJECT_STATE.md, ROADMAP.md, hardware_eval.md, limitations.md, ...
│   └── rfcs/                    # Lightweight RFC governance for v1.x / v2.x changes
├── CHANGELOG.md                 # Semantic Versioning & Keep-a-Changelog release history
└── GEMINI.md                    # Agent hard rules & governance guardrails
```

## Quickstart & CLI Stage Reference
Configure workspace paths in `.env` (copy from `.env.example`; never commit `.env`), activate `.venv` inside `tmux` (`activate_ai`), and run stages via [main.py](main.py):

```bash
cp .env.example .env
pytest tests/                                          # 43 passed (~5.5 s)
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
```

| CLI `--stage` | Version | Purpose |
|---|---|---|
| `verify_data` | `v1.0.0` | DREAMT phase-offset audit, label maps & frozen `5×3` SGKF splits |
| `features` | `v1.0.0` | 77 causal features (`--non-causal-ablation` for A12) |
| `energy` | `v1.0.0` | 13-node Energy DAG, LED sweep, MC sensitivity |
| `optimize` | `v1.0.0` | Nested tri-objective MOFS (`nsga2`, `moead`, comparators) |
| `cascade` | `v1.0.0` | Causal 3-tier cascade, calibration & A10–A12 ablations |
| `c_export` | `v1.0.0` | ARM Cortex-M4F pure-C99 `soa_fp32` / `soa_int16` export |
| `dl_local` | `v1.0.0` | Local `Causal1DTCN` & `CNNBiGRU` baselines |
| `report` | `v1.0.0` | `stats_suite.py` (5,000-rep bootstrap), 8 PNG/PDF figs, 8 `.tex` tables |
| `mesa_audit` | `v2.0.0` | Planned MESA cohort audit (NSRR) |
| `mesa_extract` | `v2.0.0` | Planned harmonized MESA feature extraction |
| `mesa_eval` | `v2.0.0` | Planned locked zero-shot & internal replication on MESA |

### Compute & Data Access Notes
- **Hardware**: Local workstation (`i7-12700`, 64 GB RAM, `NVIDIA RTX 4070 SUPER` 12 GB; `max_workers <= 16`, VRAM cap `0.85`). DGX raw-signal SOTA (`dgx_bundle/`) trained on `NVIDIA A100-SXM4-40GB` (`bf16`, `29,871 MB` peak VRAM, `52m10s`).
- **Datasets Not Bundled**: Obtain **DREAMT v2.2.0** via PhysioNet and **MESA** via NSRR independently. Heavy caches (`*.parquet`, `*.pt`, `*.npz`, `*.edf`, `*.xml`) and `dgx_results/` stay strictly outside Git.

## Current Status & Known Limitations
- **External Validation**: MESA PSG download/evaluation is **`PENDING` (`v2.0.0`)**; Table 3 and cross-cohort panels are labeled accordingly.
- **Power Measurements**: Energy and battery numbers are analytical estimates (`ASSUMPTION` IC constants, `+0/+50/+100 µW` platform floors); Nordic PPK2 bench traces are **`PENDING`** (`scripts/import_ppk2.py`).
- **Bibliography**: Table 5 and [docs/related_work.md](docs/related_work.md) carry `TODO` markers until primary citations/DOIs are verified.
- **Key Empirical Caveats**: See [docs/limitations.md](docs/limitations.md) (apnea-clinic cohort, `N=97` sensitivity, `A11b` cold-start buffer-fill tax `21.43%` vs. `A10c` `3.39%`, `A11b` motion+drift CVaR `-0.0575`, raw DL rare-stage Macro-F1 collapse).
