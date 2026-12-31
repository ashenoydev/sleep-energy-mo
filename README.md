# SleepEnergyMO

**Energy-Aware Multi-Objective Feature Selection and Causal Adaptive Sensing for Wearable-Based Sleep Architecture and Quality Prediction**

## Abstract
Wearable sleep staging faces an **optical activation cliff**: keeping wrist PPG LED+AFE rails active accounts for ~`94.5%` of total subsystem energy (`77.4 mJ` per 30 s epoch vs. `4.37 mJ` for non-optical `ACC+EDA+TEMP`). **SleepEnergyMO** addresses this through: (1) a **13-node shared-cost Energy DAG** eliminating double-counting across shared sensor front-ends and DSP pipelines; (2) **modality-aware tri-objective evolutionary feature selection (MOFS)** jointly optimizing epoch classification error (`f1`), composite night-level endpoint error (`f2`), and DAG energy (`f3`); and (3) a **strictly causal (`0 s` lookahead) 3-tier adaptive sensing cascade** compiled to pure-C99 ARM Cortex-M4F Structure-of-Arrays (`soa_int16`, **`532,736 B` Flash, `0 B` static SRAM**).

*Target Venue Scope:* Journal track (IEEE TBME / npj Digital Medicine / IMWUT) with a secondary conference profile (`--venue-track {journal,conference}`).

---

## Version Index & Hyperlinks

Historical linear tags (`phase0`–`phase6`) are preserved verbatim as milestones under **`v1.0.0`**. All development follows Semantic Versioning (`docs/ROADMAP.md`, `CHANGELOG.md`):

| Version | Scope | Status | Reference |
|---|---|---|---|
| [`v1.0.0`](#version-v100--dreamt-core-pipeline-benchmarks--statistical-suite) | DREAMT v2.2.0 core pipeline, DAG energy, MOFS, causal cascade, Cortex-M4F export, local & DGX DL baselines, stats suite, 8 figures, 8 LaTeX tables | **Frozen** (snapshot in `OUTPUT_DIR/releases/v1.0.0/`) | [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md) |
| [`v1.1.0`](#version-v110--diagnostic-completeness--bibliography-audit) | Paired `N=100` Proposition-2 (`a11d`) export & Table 5 / `related_work.md` primary DOI verification | Planned (`exp/v1.x-<slug>`) | [docs/releases/v1.x.md](docs/releases/v1.x.md) |
| [`v1.2.0`](#version-v120--cold-start-buffer-fill-mitigation--cascade-refinements) | Cold-start buffer-fill mitigation ablations & `A10c` subject-wise κ₄ reconciliation | Candidate (`exp/v1.x-<slug>`) | [docs/releases/v1.x.md](docs/releases/v1.x.md) |
| [`v2.0.0`](#version-v200--mesa-external-validation--artifact-freeze) | MESA cohort audit, harmonized causal extraction, locked zero-shot eval, Fig 7/8 & Table 3 refresh, Python 3.12 Docker artifact | Planned (`MESA` downloading) | [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md) |
| [`v2.x`](#version-v2x--benchtop-ppk2-power-rebuttal--camera-ready) | Nordic PPK2 hardware rail traces, `DWT->CYCCNT` cycle counts, rebuttal ablations & camera-ready | Planned | [docs/releases/v2.x.md](docs/releases/v2.x.md) |

---

## Version `v1.0.0` — DREAMT Core Pipeline, Benchmarks & Statistical Suite

Full release page: [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md) | Legacy tags preserved: `phase0`, `phase1`, `phase2`, `phase4a`, `phase4b`, `phase5a`, `phase5b`, `phase6`.

### 1. Methods & Working
1. **Cohort Alignment & Frozen Splits (`verify_data`, legacy `phase0`–`phase1`)**:
   - Audits **DREAMT v2.2.0** (`N=100` clinical apnea-lab subjects, 64 Hz, 30 s = `1,920` samples/epoch).
   - Aligns each subject to `psg_epoch_offset_samples = first_non_p_sample % 1920`, reducing `mixed_epochs` from **`12,816 → 233`** (`97/100` subjects with `0` mixed epochs; `3` upstream offset-discontinuity subjects: `S027`, `S048`, `S077`).
   - Strips leading `P` (`25,705` epochs) and interior `Missing` (`63` epochs), yielding **`80,189` valid epochs** (`W=20,144`, `N1=8,836`, `N2=40,092`, `N3=2,704`, `R=8,413`). `P`/`Missing` are never mapped to Wake.
   - Freezes deterministic **Outer 5-Fold × Inner 3-Fold `StratifiedGroupKFold`** splits grouped strictly by `subject_id` (`seed=42`, stratified by `ahi_quartile_x_n3`, SHA256 `6b0000a3...`).
2. **Strictly Causal Feature Extraction & Baselines (`features`, legacy `phase2`)**:
   - Extracts **`77` strictly causal features** across `ACC`, `PPG`, `EDA`, `TEMP`, `CROSS`, and `TIME` (`65.425 s` at `16` workers; `39.76 MB` Parquet; continuous `sosfilt` from sample 0; 5-min sliding IBI buffer; no silent imputation).
   - Overall missingness **`0.250%`** (`ACC/EDA/TEMP = 0.000%`); PPG SQI pass rate **`99.227%`**; PPG SampEn NaN reduced from **`37.67% → 0.600%`**.
   - Fits median imputers, scalers, temperature calibrators, and `CausalHMMSmoother` (`decision_delay_sec=0`, tuned `prior_power ∈ {0.0, 0.15, 0.30, 0.50}`) strictly on training folds. Sanity checks: shuffled κ ≈ `0.0000` (`PASS`), `+120`-epoch shift drops κ by ~`70%` (`PASS`).
3. **13-Node Shared-Cost Energy DAG & Tri-Objective MOFS (`energy` & `optimize`, legacy Phase 3A–3B)**:
   - Replaces amortized additive costing with exact hierarchical DAG accounting over all `77` features and `13` shared DSP nodes (`E(0)=E_idle`, `150 mAh / 3.7 V = 1,998 J`, `1.5 mW` PPG LED default; all IC constants marked `ASSUMPTION`, Nordic PPK2 `PENDING`).
   - Canonical energy anatomy: `acc_only = 0.3909 mJ/ep` (`5,324.7` nights), `non_optical = 4.3747 mJ/ep` (`475.8` nights), `full_set = 81.9017 mJ/ep` (`25.4` nights). Optical cliff (`ACC+PPG / ACC`): `0.1 mW = 91.9×`, `1.5 mW = 199.3×`, `5.0 mW = 468.0×`.
   - Additive vs. DAG (`192` masks): Kendall-τ = **`0.76853`**, **`28/45` (`62.22%`)** additive-optimal masks strictly dominated under the shared-cost DAG.
   - Resumable `5×3` nested tri-objective MOFS (`pop=48, gen=35, seeds=3`, `23.05 h` wall) minimizing `(f1 = 1 − κ₄, f2 = composite night MAE, f3 = DAG energy)` with modality group-block mutation (`p_mod=0.10`). Evaluation budgets: `nsga2` `25,920`, `moead` `25,920`, `random` `8,239` (1-seed, disclosed).
   - Stability (`raw / modality / DSP-node` Jaccard | per-seed 2D HV): `nsga2` `0.225 / 0.876 / 0.696 | 0.3127`; `moead` `0.270 / 1.000 / 0.830 | 0.3138`; `random` `— / 0.683 / 0.599 | 0.3059`. ±50% independent MC sensitivity (`500` draws): within-tier flip **`0.58%`** (`nsga2`) / **`2.01%`** (`moead`).
4. **Causal 3-Tier Adaptive Cascade & ARM Cortex-M4F Export (`cascade` & `c_export`, legacy `phase4a`–`phase4b`)**:
   - Routes `Tier 0 (ACC, 0.37 mJ/ep) → Tier 1 (Non-Optical, 2.05 mJ/ep) → Tier 2 (Optical PPG, 80.29 mJ/ep)` using inner-fold calibrated entropy hysteresis (`15/15` `temperature_scaling`, `T2` MCE `0.2856 → 0.0689`), motion-SQI pre-gate, active PPG-SQI abort, and `15 s` cold-start warm-up penalty (`E_warmup = 38.70 mJ`).
   - Buffer-fill tax: `A11b` incurs `12.36` warm-ups/night (`21.43%` T2 in buffer-fill) vs. `A10c B=6` `1.81` warm-ups/night (`3.39%`). Stage-conditioned routing: `A11b` routes `45.9%` Wake / `72.5%` Light / `76.3%` Deep / **`86.5%` REM** to T2 (vs. flat `63.8–69.1%` for `A10c`).
   - Multi-modal dropout robustness (5 seeds, CVaR-10% κ₄ drop): `20%` PPG drop `T2=-0.0412`, `A10c=-0.0257`, `A11b=-0.0233` | `20%` motion+drift `T2=-0.0423`, `A10c=-0.0338`, `A11b=-0.0575`.
   - Real compiled Cortex-M4F pure-C99 export (`arm-none-eabi-gcc -Os -mcpu=cortex-m4`, Fold 0): `naive_unrolled_fp64` `4,369,304 B` (FAIL/FAIL) → `soa_fp32` `814,896 B` (`5.36×`, nRF `103.6%` avail FAIL / Apollo4 PASS) → **`soa_int16` `532,736 B` (`8.20×`), `0 B` static SRAM** (nRF52840 `67.7%` avail PASS, Apollo4 `25.4%` PASS, `100.0%` match, `Δκ=0.0`).
5. **Local & DGX Raw-Signal Deep Learning Baselines (`dl_local` & `dgx_bundle`, legacy `phase5a`–`phase5b`)**:
   - Local feature-seq DL (`RTX 4070 SUPER`, `bfloat16`, `177.2 MB` VRAM, `141.42 s`, `in_dim=154` = `77` feat + `77` mask): `Causal1DTCN` (`0 s`) and `CNNBiGRU` (`whole_night`).
   - Verified raw 64 Hz export: `(80189, 4, 1920)` `float16` (`311.553 MB`, `0.0%` NaN, exact 1-to-1 match, SHA256 `57a527b6...`).
   - DGX raw-signal SOTA (`NVIDIA A100-SXM4-40GB`, `40 GB`, `bfloat16` AMP, `29,870.95 MB` peak VRAM, `52m10s`; note `metrics_dgx.json` omitted device string, recorded from verified run metadata): `SleepPPGNet_Causal_BVP`, `SleepPPGNet_Causal_BVP_ACC`, `STFT_UNet_BVP_ACC`.
6. **Subject-Level Statistical Engine (`report`, legacy `phase6`)**:
   - Sole unit of analysis: **the subject (`N=100`)** with `n_boot=5,000` bootstrap CIs (`5.38 s`).
   - Primary NI (`δ=-0.02` subj κ₄) & TST TOST (`±5.0 m`): `A11b` vs `Full-77` (`32.4%` sav) med=`-0.00342`, CI `[-0.02158, +0.01545]`, `p_NI=0.0236` (FAIL) / TST `-2.0 m`, `p_TOST=0.0296` (PASS); `A11b` vs `static_tier2` med=`-0.01856`, `p_NI=0.5192` (FAIL) / TST `-0.75 m`, `p_TOST=0.0035` (PASS); `A10c` vs `Full-77` (`36.9%` sav) med=`-0.02340`, `p_NI=0.3127` (FAIL) / TST `p_TOST=0.0076` (PASS); `A10c` vs `static_tier2` med=`-0.02346`, `p_NI=0.8520` (FAIL) / TST `p_TOST=6.45e-7` (PASS).
   - Head-to-head `A11b` vs `A10c` (subject `N=100`): κ₄ med=`+0.01707` (mean `+0.00879`, CI `[-0.00249, +0.01953]`, `p=0.1458`, `r_rb=+0.168`).
   - Paired `N=100` Holm-Wilcoxon vs. DGX DL: `static_tier2` significantly outperforms `SleepPPGNet_Causal_BVP_ACC` (`med=+0.0317, p_holm=0.0105, r_rb=+0.347`) and ties `STFT_UNet` (`p_holm=0.9863`).
   - Friedman omnibus: κ₄ `χ²=93.20` (`p=1.24e-15, CD=1.5098`), MF1 `p=9.51e-32`, TST `p=1.43e-5`, SE `p=1.49e-5`.
   - `N=97` vs `N=100` sensitivity (excl. `S027, S048, S077`): Δκ₄ `+0.00025` (`Full-77`) to `+0.00454` (`STFT_UNet`).
   - OSA AHI vs `A11b` PPG duty: Spearman `r=-0.2260, p=0.0238` (Kruskal across bins `p=0.3585`).

### 2. Verified `v1.0.0` Headline Results Table (`N=100`, `80,189` Identical Epochs)
*Energy stamp: `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; Nordic PPK2 `PENDING`).*

| Method | Delay | Pooled κ₄ | Subj κ₄ (Mean±SD) | Pooled MF1 | TST MAE (m) | Energy (mJ/ep) | MCU Status (nRF52840 / Apollo4) |
|---|---|---:|---:|---:|---:|---:|---|
| `Full-77` (LightGBM+HMM) | `0 s` | `0.3187` | `0.2985±0.1565` | `0.4426` | `45.07` | `81.90` | PASS / PASS |
| `static_tier0` (ACC) | `0 s` | `0.2787` | `0.2587±0.1553` | `0.3659` | `46.57` | `0.37` | PASS / PASS |
| `static_tier1` (Non-Opt) | `0 s` | `0.2758` | `0.2584±0.1512` | `0.3613` | `47.59` | `2.05` | PASS / PASS |
| `static_tier2` (NSGA-II Optical) | `0 s` | **`0.3376`** | **`0.3136±0.1558`** | **`0.4492`** | `45.63` | `80.29` | **PASS (`532.7 KB` INT16) / PASS** |
| `A10c B=6` (Scheduled Block) | `0 s` | `0.3189` | `0.2834±0.1500`* | `0.4402` | `46.25` | **`51.69`** (`36.9%` sav) | **PASS (`532.7 KB` INT16) / PASS** |
| `A11b` (Causal Entropy+Cal+SQI) | `0 s` | `0.3157` | `0.2922±0.1433` | `0.4299` | **`44.44`** | `55.37` (`32.4%` sav) | **PASS (`532.7 KB` INT16) / PASS** |
| `Causal1DTCN` (INT8, Local DL) | `0 s` | `0.2715` | `0.2537±0.1455` | `0.3905` | `55.73` | `82.01` | PASS / PASS |
| `CNNBiGRU` (INT8, Local DL) | `night` | `0.3106` | `0.2911±0.1661` | `0.4217` | `55.08` | `82.00` | FAIL (SRAM `140.1%`) / PASS |
| `SleepPPGNet_Causal_BVP` (DGX) | `0 s` | `0.2704` | `0.2433±0.1546` | `0.3277` | `55.61` | `94.29` | Mem PASS (`98.3%`), **Lat FAIL (`1,682 ms`)** |
| `SleepPPGNet_Causal_BVP_ACC` (DGX) | `0 s` | `0.3100` | `0.2722±0.1563` | `0.3427` | `45.14` | `94.70` | Mem PASS (`98.3%`), **Lat FAIL (`1,712 ms`)** |
| `STFT_UNet_BVP_ACC` (DGX) | `night` | `0.3241` | `0.3117±0.1517` | `0.3458` | `51.21` | `82.34` | **FAIL (Fl `118.7%`, SR `1,484%`) / FAIL (SR `375%`)** |

*\*Subject-level value from `per_subject_cascade_summary.csv`; pooled `0.3189` and `subj_kappa_mean=0.2979` in `cascade_summary.json`.*

### 3. Complete `v1.0.0` Outputs (Figures, Tables & Reports)
All lightweight outputs live under `OUTPUT_DIR` (`/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO/`) and are immutably archived in `OUTPUT_DIR/releases/v1.0.0/` (`30` files, `3.2 MB`, `manifest.sha256`).

- **Publication Figures (8/8, Okabe-Ito colorblind-safe, 300-DPI PNG + vector PDF, non-empty assertions)** — `OUTPUT_DIR/figures/`:
  1. `fig1_hero_pareto.{png,pdf}` — Dual-panel energy–accuracy Pareto frontier (`κ₄` & TST MAE) with Optical Activation Cliff and cascade trajectory.
  2. `fig2_energy_anatomy.{png,pdf}` — Stacked 5-component energy anatomy across non-optical, `A10c`, `A11b`, `static_tier2`, `Full-77`, and local/DGX DL baselines with MCU failure tags.
  3. `fig3_stage_routing_buffer_tax.{png,pdf}` — Stage-conditioned sensor routing (`A11b` vs. `A10c`) and cold-start buffer-fill tax (`21.43%` vs. `3.38%`).
  4. `fig4_case_studies.{png,pdf}` — Overnight 4-row dynamic cascade traces (`S042` low frag AHI=`0.0` vs. `S072` severe OSA AHI=`69.0`).
  5. `fig5_calibration_tier_audit.{png,pdf}` — Pre- vs. post-temperature-scaling reliability curves (6 curves, ECE) and 4×4 confusion matrices inside `A11b` Tier 0 & Tier 1.
  6. `fig6_equity_forest.{png,pdf}` — Clinical subgroup forest plot (`Δκ₄`, 95% subject bootstrap CI) and OSA-adaptive PPG duty cycle (`mean ± SEM`, `r=-0.226, p=0.0238`).
  7. `fig7_bland_altman.{png,pdf}` — Bland–Altman plots for TST, SE, and WASO (`N=100` scatter points, bias, ±1.96 SD LoA, ICC(2,1)).
  8. `fig8_stats_robustness.{png,pdf}` — Friedman ranks with Demšar CD clique brackets (`CD=1.51`), CVaR-10% dropout robustness, and Non-Optical vs. Optical Pareto modality frequencies.
- **Booktabs LaTeX Tables (8/8, `nan=0, none=0, empty_rows=0`)** — `OUTPUT_DIR/tables/`:
  1. `table1_energy_dag.tex` — Datasheet-grounded Energy DAG & MCU resource registry (`ASSUMPTION`).
  2. `table2_master_ablation.tex` — Master DREAMT ablation matrix (pooled + subject κ₄, MF1, TST MAE, energy, delay, Holm `p`, `r_rb`).
  3. `table3_mesa_external.tex` — MESA external validation placeholder (`PENDING` for `v2.0.0`).
  4. `table4_optimizer_convergence.tex` — Optimizer convergence, eval budgets (`random`=8,239 1-seed vs. 25,920 3-seed), raw/modality/DSP Jaccard stability.
  5. `table5_related_work_matrix.tex` — Six-column related-work positioning matrix (`TODO` citations pending verification).
  6. `table6_per_stage_clinical.tex` — Per-stage 4-class F1 breakdown quantifying rare-stage (Deep N3 / REM) collapse in raw DL.
  7. `table7_mcu_footprint_latency.tex` — Embedded footprint separating **Memory Fit (PASS/FAIL)** from **Latency Budget (`<=500 ms` PASS/FAIL)**.
  8. `table8_tier_routing_audit.tex` — Tier-by-tier routing, warm-ups/night, and cold-start buffer-fill tax (`A11b` vs. `A10c`).
- **Statistical & Phase Reports**:
  - `OUTPUT_DIR/stats/{stats_suite_summary.json, method_metrics_pooled_and_subject.csv}`
  - `OUTPUT_DIR/{audit,splits,features,baselines,energy,search,cascade,dl_baselines}/`

---

## Version `v1.1.0` — Diagnostic Completeness & Bibliography Audit
Full release page: [docs/releases/v1.x.md](docs/releases/v1.x.md) | Branch convention: `exp/v1.1-<slug>` (RFC required in `docs/rfcs/`).
- Export `a11d_entropy_uncal` per-subject columns in `per_subject_cascade_summary.csv` to complete the strictly paired `N=100` Proposition-2 Wilcoxon test.
- Verify primary citations and DOIs in `table5_related_work_matrix.tex` and [docs/related_work.md](docs/related_work.md) (`DREAMT`, `SleepPPG-Net`, `STFT-UNet`, `Static MOFS`).

## Version `v1.2.0` — Cold-Start Buffer-Fill Mitigation & Cascade Refinements
Full release page: [docs/releases/v1.x.md](docs/releases/v1.x.md) | Branch convention: `exp/v1.2-<slug>` (RFC required in `docs/rfcs/`).
- Evaluate cold-start buffer-fill mitigation ablations (e.g., adaptive dwell / warm-start carry-over) against frozen `v1.0.0` `A11b` (`21.43%` buffer-fill, `55.37 mJ/ep`) and `A10c` (`3.39%`, `51.69 mJ/ep`).
- Reconcile `A10c` subject-wise κ₄ reporting between `per_subject_cascade_summary.csv` (`0.2834`) and `cascade_summary.json` (`0.2979`).

## Version `v2.0.0` — MESA External Validation & Artifact Freeze
Full release page: [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md) | Branch convention: `feat/v2.0-<slug>` | CLI stages: `mesa_audit`, `mesa_extract`, `mesa_eval`.
- MESA PSG cohort audit, harmonized strictly causal extraction, locked zero-shot `A11b` vs. `A10c` evaluation, internal replication, refreshed Fig 7/8 & Table 3 replacing `PENDING` cells, and reproducible Python 3.12 Docker artifact.

## Version `v2.x` — Benchtop PPK2 Power, Rebuttal & Camera-Ready
Full release page: [docs/releases/v2.x.md](docs/releases/v2.x.md) | Branch convention: `exp/v2.x-<slug>`.
- Ingest physical Nordic PPK2 rail current traces (`scripts/import_ppk2.py`), measure on-device `DWT->CYCCNT` cycle counts on an `nRF52840 DK`, execute reviewer rebuttal ablations, and freeze camera-ready artifacts.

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
│   ├── releases/                # v1.0.0.md, v1.x.md, v2.0.0.md, v2.x.md
│   └── rfcs/                    # Lightweight RFC governance for v1.x / v2.x changes
├── CHANGELOG.md                 # Keep-a-Changelog & Semantic Versioning release history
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
- **External Validation**: MESA PSG download/evaluation is **`PENDING` (`v2.0.0`)**.
- **Power Measurements**: Analytical energy estimates (`ASSUMPTION` IC constants, `+0/+50/+100 µW` platform floors); Nordic PPK2 traces are **`PENDING`** (`scripts/import_ppk2.py`).
- **Bibliography**: Table 5 and [docs/related_work.md](docs/related_work.md) carry `TODO` markers until primary citations/DOIs are verified.
- **Empirical Caveats**: See [docs/limitations.md](docs/limitations.md) (apnea-clinic cohort, `N=97` sensitivity, `A11b` buffer-fill tax `21.43%` vs. `A10c` `3.39%`, `A11b` motion+drift CVaR `-0.0575`, raw DL rare-stage Macro-F1 collapse).
