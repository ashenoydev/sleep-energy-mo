<div align="center">

# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

[![Release](https://img.shields.io/badge/release-v1.0.0-0072B2.svg)](docs/releases/v1.0.0.md)
[![Tests](https://img.shields.io/badge/pytest-43%20passed-009E73.svg)](#quickstart--cli-stage-reference)
[![Target MCU](https://img.shields.io/badge/Cortex--M4F-532.7%20KB%20INT16%20%7C%200B%20SRAM-E69F00.svg)](docs/hardware_eval.md)
[![External Validation](https://img.shields.io/badge/MESA-PENDING%20(v2.0.0)-CC79A7.svg)](docs/releases/v2.0.0.md)
[![Power Model](https://img.shields.io/badge/energy-analytical%20%7C%20PPK2%20PENDING-D55E00.svg)](docs/datasheet_provenance_audit.md)

**Quick Links:** [Release `v1.0.0`](docs/releases/v1.0.0.md) · [`v1.x` Refinements](docs/releases/v1.x.md) · [`v2.0.0` MESA](docs/releases/v2.0.0.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [RFCs](docs/rfcs/README.md) · [Hardware Eval](docs/hardware_eval.md) · [Limitations](docs/limitations.md)

</div>

---

## Abstract
Wearable sleep staging faces a sharp **optical activation cliff**: keeping wrist PPG LED+AFE rails active consumes ~`94.5%` of total subsystem energy (`77.4 mJ` per 30 s epoch vs. `4.37 mJ` for non-optical `ACC+EDA+TEMP`). **SleepEnergyMO** addresses this bottleneck through:
1. A **13-node shared-cost Energy DAG** eliminating double-counting across shared sensor front-ends and DSP pipelines;
2. **Modality-aware tri-objective evolutionary feature selection (MOFS)** jointly optimizing epoch staging error (`f1`), composite night-level endpoint error (`f2`), and DAG energy (`f3`); and
3. A **strictly causal (`0 s` lookahead) 3-tier adaptive sensing cascade** compiled to pure-C99 ARM Cortex-M4F Structure-of-Arrays (`soa_int16`, **`532.7 KB` Flash, `0 B` static SRAM**).

*Target Venue Scope:* Journal track (IEEE TBME / npj Digital Medicine / IMWUT) with a secondary conference profile (`--venue-track {journal,conference}`).

---

## System Architecture & Causal 3-Tier Cascade

```mermaid
flowchart LR
    S["Raw 64 Hz Wrist Stream<br/>(ACC, EDA, TEMP, PPG)"] --> A["Phase-Aligned Grid<br/>(psg_epoch_offset, 30 s)"]
    A --> F["77 Strictly Causal Features<br/>(sosfilt + 5-min IBI buffer)"]
    F --> D["13-Node Shared-Cost<br/>Energy DAG (f3)"]
    D --> M["Tri-Objective MOFS<br/>(NSGA-II / MOEA/D: f1, f2, f3)"]
    M --> T0["Tier 0: ACC Only<br/>(0.37 mJ/ep)"]
    T0 -- "Calibrated Entropy H_t > tau_up" --> T1["Tier 1: Non-Optical<br/>(2.05 mJ/ep)"]
    T1 -- "H_t > tau_up & Motion-SQI OK" --> T2["Tier 2: Optical PPG<br/>(80.29 mJ/ep | 15 s warm-up)"]
    T2 -- "PPG-SQI Abort / H_t < tau_down" --> T1
    T0 --> H["Weighted Causal HMM<br/>(0 s delay)"]
    T1 --> H
    T2 --> H
    H --> C["Pure-C99 Cortex-M4F<br/>soa_int16 (532.7 KB Flash, 0 B SRAM)"]
```

---

## Version & Release Lifecycle

Historical build milestones (`phase0`–`phase6` git tags) are preserved and frozen under **`v1.0.0`**. Future work strictly uses Semantic Versioning:

```mermaid
flowchart LR
    V1["v1.0.0 (Frozen)<br/>DREAMT N=100 Core,<br/>DL Baselines & Stats"] --> V1X["v1.x (Open, RFC-gated)<br/>DREAMT Refinements<br/>(exp/v1.x-slug)"]
    V1 --> V2["v2.0.0 (Planned)<br/>MESA External Validation<br/>& Py3.12 Docker Artifact"]
    V2 --> V2X["v2.x (Planned)<br/>PPK2 Bench Power,<br/>Rebuttal & Camera-Ready"]
```

| Version | Focus | Status | Legacy Tags / Branch | Details |
|---|---|---|---|---|
| **`v1.0.0`** | **DREAMT Core Pipeline & Benchmarks** (`N=100`, `80,189` ep, stats, 8 figs, 8 tables) | **Frozen** | `phase0`–`phase6` | [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md) |
| **`v1.1` / `v1.x`** | **Reviewer-Driven DREAMT Refinements** (RFC-gated ablations, Prop-2 `a11d`, DOI audit) | Open | `exp/v1.x-<slug>` | [docs/releases/v1.x.md](docs/releases/v1.x.md) |
| **`v2.0.0`** | **MESA External Validation & Artifact Freeze** (zero-shot eval, Fig 7/8 & Table 3 refresh, Py3.12 Docker) | Planned (`MESA` downloading) | `feat/v2.0-<slug>` | [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md) |
| **`v2.1` / `v2.x`** | **Rebuttal, Benchtop PPK2 Power & Camera-Ready** | Planned | `exp/v2.x-<slug>` | [docs/releases/v2.x.md](docs/releases/v2.x.md) |

---

## Verified `v1.0.0` Headline Results (DREAMT v2.2.0, `N=100` / `80,189` Epochs)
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

*\*Subject-level value from `per_subject_cascade_summary.csv`; pooled `0.3189` and `subj_kappa_mean=0.2979` in `cascade_summary.json`.*

---

## Detailed Breakdown of `v1.0.0` Milestones (Expandable)

<details>
<summary><b>1. Workspace & Data Alignment (`phase0` & `phase1` — DREAMT v2.2.0 Audit & Frozen Splits)</b></summary>

- **Phase-offset alignment** (`psg_epoch_offset_samples = first_non_p_sample % 1920`) reduced mixed-stage epochs from **`12,816 → 233`** (`97/100` subjects with `0` mixed epochs; `3` upstream offset-discontinuity subjects: `S027`, `S048`, `S077`).
- **Label mapping** (`src/audit/label_maps.py`): `primary_4class` (`W=20,144`, `Light=48,928`, `Deep/N3=2,704`, `REM=8,413`), `secondary_3class`, `secondary_5class`. `P` and `Missing` are never mapped to Wake.
- **Frozen nested CV**: Outer `5`-fold × Inner `3`-fold `StratifiedGroupKFold` (`ahi_quartile_x_n3`, `seed=42`, SHA256 `6b0000a3...`).
</details>

<details>
<summary><b>2. Strictly Causal Features & Baselines (`phase2` — 77 Features, Tuned Causal HMM)</b></summary>

- **`77` strictly causal features** across `ACC`, `PPG`, `EDA`, `TEMP`, `CROSS`, and `TIME` (`65.4 s` extraction at `16` workers, `39.76 MB` Parquet, overall missingness **`0.250%`**, PPG SQI pass **`99.227%`**, SampEn NaN reduced **`37.67% → 0.600%`**).
- **Zero-leakage baselines**: `Full-77` `A4_lgbm_natural_cal` PE κ₄=`0.3181` (TST=`46.34 m`, ECE=`0.0462`); tuned causal HMM (`0 s`) κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07 m`.
- **Sanity checks**: shuffled κ ≈ `0.0000` (`PASS`), `+120`-epoch shift drops κ by ~`70%` (`PASS`).
</details>

<details>
<summary><b>3. 13-Node Shared-Cost Energy DAG & Tri-Objective MOFS (`Phase 3A` & `3B`)</b></summary>

- **Canonical anatomy** (`150 mAh / 3.7 V`, `1.5 mW` PPG LED default, `ASSUMPTION`): `acc_only=0.3909 mJ/ep` (`5,324.7` nights), `non_optical=4.3747 mJ/ep` (`475.8` nights), `full_set=81.9017 mJ/ep` (`25.4` nights).
- **Optical cliff sweep** (`ACC+PPG / ACC`): `0.1 mW = 91.9×`, `1.5 mW = 199.3×`, `5.0 mW = 468.0×`.
- **Additive vs. DAG (`192` masks)**: Kendall-τ = **`0.76853`**, **`28/45` (`62.2%`)** additive-optimal masks strictly dominated under the shared-cost DAG.
- **5-fold MOFS (`23.05 h`)**: `nsga2` (`25,920` evals, raw/mod/DSP Jaccard `0.225/0.876/0.696`, per-seed HV `0.3127`), `moead` (`25,920` evals, `0.270/1.000/0.830`, `0.3138`), `random` (`8,239` 1-seed evals, `—/0.683/0.599`, `0.3059`).
- **±50% independent MC sensitivity (`500` draws)**: within-tier rank flip **`0.58%`** (`nsga2`) / **`2.01%`** (`moead`).
</details>

<details>
<summary><b>4. Causal 3-Tier Cascade, Diagnostics & Cortex-M4F Export (`phase4a` & `phase4b`)</b></summary>

- **Calibration & warm-up**: `temperature_scaling` won `15/15` tier-folds (`T2` MCE `0.2856 → 0.0689`); `E_warmup = 38.70 mJ` (`15 s` cold start).
- **Buffer-fill tax**: `A11b` incurs `12.36` warm-ups/night (`21.43%` T2 in buffer-fill) vs. `A10c B=6` `1.81` warm-ups/night (`3.39%` T2 in buffer-fill).
- **Stage-conditioned routing**: `A11b` sends `45.9%` Wake / `72.5%` Light / `76.3%` Deep / **`86.5%` REM** to T2 (vs. flat `63.8–69.1%` for `A10c`).
- **Robustness (CVaR-10% κ₄ drop, 5 seeds)**: `20%` PPG drop `T2=-0.0412`, `A10c=-0.0257`, `A11b=-0.0233` | `20%` motion+drift `T2=-0.0423`, `A10c=-0.0338`, **`A11b=-0.0575`**.
- **Real compiled Cortex-M4F (`arm-none-eabi-gcc -Os -mcpu=cortex-m4`, Fold 0)**: `naive_fp64` `4,369,304 B` (FAIL) → `soa_fp32` `814,896 B` (`5.36×`, nRF `103.6%` FAIL) → **`soa_int16` `532,736 B` (`8.20×`), `0 B` static SRAM** (nRF52840 `67.7%` avail PASS, Apollo4 `25.4%` PASS, `100.0%` match, `Δκ=0.0`).
</details>

<details>
<summary><b>5. Local & DGX Raw-Signal Deep Learning Baselines (`phase5a` & `phase5b`)</b></summary>

- **Local Feature-Seq DL (`RTX 4070 SUPER`, `177.2 MB` VRAM, `141.4 s`)**: `Causal1DTCN` (`0 s`, `82.01 mJ/ep`) κ₄=`0.2715`/MF1=`0.3905`/TST=`55.73 m`; `CNNBiGRU` (`night`, `82.00 mJ/ep`, nRF SRAM FAIL `140.1%`) κ₄=`0.3106`/MF1=`0.4217`/TST=`55.08 m`.
- **Raw 64 Hz Export**: `(80189, 4, 1920)` `float16` (`311.55 MB`, `0.0%` NaN, exact 1-to-1 match, SHA256 `57a527b6...`).
- **DGX Raw-Signal SOTA (`NVIDIA A100-SXM4-40GB`, `29,871 MB` VRAM, `52m10s`, `bf16`)**:
  - `SleepPPGNet_Causal_BVP` (`0 s`, `94.29 mJ/ep`, `35.88M` MACs, `1,682 ms` >500ms FAIL): κ₄=`0.2704`, MF1=`0.3277`, ECE=`0.0314`.
  - `SleepPPGNet_Causal_BVP_ACC` (`0 s`, `94.70 mJ/ep`, `36.53M` MACs, `1,712 ms` >500ms FAIL): κ₄=`0.3100`, MF1=`0.3427`, TST=`45.14 m`, ECE=`0.0256`.
  - `STFT_UNet_BVP_ACC` (`night`, `82.34 mJ/ep`, nRF FAIL `118.7%/1,484%`, Apollo4 FAIL `375%`): κ₄=`0.3241`, MF1=`0.3458`, TST=`51.21 m`, ECE=`0.0161`.
</details>

<details>
<summary><b>6. Subject-Level Statistical Suite, 8 Figures & 8 LaTeX Tables (`phase6`)</b></summary>

- **Primary NI (`δ=-0.02` subj κ₄) & TST TOST (`±5.0 m`, `n_boot=5,000`)**:
  - `A11b` vs `Full-77` (`32.4%` sav): med=`-0.00342`, CI `[-0.02158, +0.01545]`, `p_NI=0.0236` (FAIL: lower CI `< -0.02`) | TST `-2.0 m`, `p_TOST=0.0296` (PASS).
  - `A11b` vs `static_tier2`: med=`-0.01856`, `p_NI=0.5192` (FAIL) | TST `-0.75 m`, `p_TOST=0.0035` (PASS).
  - `A10c` vs `Full-77` (`36.9%` sav): med=`-0.02340`, `p_NI=0.3127` (FAIL) | TST `-0.5 m`, `p_TOST=0.0076` (PASS).
  - `A10c` vs `static_tier2`: med=`-0.02346`, `p_NI=0.8520` (FAIL) | TST `+0.25 m`, `p_TOST=6.45e-7` (PASS).
- **Paired `N=100` Holm-Wilcoxon vs. DGX DL**: `static_tier2` **beats** `SleepPPGNet_Causal_BVP_ACC` (`med=+0.0317, p_holm=0.0105, r_rb=+0.347`) and ties `STFT_UNet` (`p_holm=0.9863`).
- **Friedman omnibus**: κ₄ `χ²=93.20` (`p=1.24e-15, CD=1.5098`), MF1 `p=9.51e-32`, TST `p=1.43e-5`, SE `p=1.49e-5`.
- **Sensitivity `N=97` vs `N=100`**: Δκ₄ `+0.00025` (`Full-77`) to `+0.00454` (`STFT_UNet`).
- **OSA AHI vs `A11b` PPG duty**: Spearman `r=-0.2260, p=0.0238` (Kruskal across bins `p=0.3585`).
- **Deliverables**: `8/8` Okabe-Ito 300-DPI PNG + PDF figures (visually audited with non-empty assertions) and `8/8` booktabs `.tex` tables (`nan=0, none=0, empty_rows=0`).
</details>

---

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
│   ├── releases/                # Detailed version pages (v1.0.0.md, v1.x.md, v2.0.0.md, v2.x.md)
│   └── rfcs/                    # Lightweight RFC governance for v1.x / v2.x changes
├── CHANGELOG.md                 # Semantic Versioning & Keep-a-Changelog release history
└── GEMINI.md                    # Agent hard rules & governance guardrails
```

---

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

---

## Current Status & Known Limitations
- **External Validation**: MESA PSG download/evaluation is **`PENDING` (`v2.0.0`)**; Table 3 and cross-cohort panels are labeled accordingly.
- **Power Measurements**: Energy and battery numbers are analytical estimates (`ASSUMPTION` IC constants, `+0/+50/+100 µW` platform floors); Nordic PPK2 bench traces are **`PENDING`** (`scripts/import_ppk2.py`).
- **Bibliography**: Table 5 and [docs/related_work.md](docs/related_work.md) carry `TODO` markers until primary citations/DOIs are verified.
- **Key Empirical Caveats**: See [docs/limitations.md](docs/limitations.md) (apnea-clinic cohort, `N=97` sensitivity, `A11b` cold-start buffer-fill tax `21.43%` vs. `A10c` `3.39%`, `A11b` motion+drift CVaR `-0.0575`, raw DL rare-stage Macro-F1 collapse).

---

## GitHub Repository Metadata (About & Topics)
- **Suggested Description**: `Energy-aware multi-objective feature selection & causal 3-tier adaptive sensing cascade for wearable sleep staging (DREAMT, Cortex-M4F 532.7 KB INT16, MESA planned in v2.0.0)`
- **Suggested Topics**: `sleep-staging`, `wearable-sensing`, `multi-objective-optimization`, `nsga-ii`, `moead`, `adaptive-sensing`, `tinyml`, `cortex-m4`, `lightgbm`, `ppg`, `dreamt`, `mesa`, `reproducible-research`
