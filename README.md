# SleepEnergyMO

*Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging*

![Release](https://img.shields.io/badge/Release-v2.5.0_(Frozen)-009E73)
![Next](https://img.shields.io/badge/Next-v3.1_Hardening_%E2%86%92_v4.1_MESA-0072B2)
![Tests](https://img.shields.io/badge/Tests-72_passed-009E73)
![Target MCU](https://img.shields.io/badge/Target_MCU-ARM_Cortex--M4F-E69F00)
![Dev Cohort](https://img.shields.io/badge/Dev_Cohort-DREAMT_v2.2.0_(N%3D100)-009E73)
![External Cohort](https://img.shields.io/badge/External_Cohort-NSRR_MESA_(v4)-CC79A7)

Can we achieve useful, strictly causal wearable sleep staging on an ARM Cortex-M4F without continuously running an expensive optical sensor, once shared sensor/DSP costs and cold-start HRV warm-up dynamics are modeled? Continuous wrist PPG LED+AFE operation accounts for `77.4 mJ` per 30 s epoch (~`94.5%` of total subsystem energy), dominating battery life in compact watches and rings. **SleepEnergyMO** addresses this challenge with three core contributions:

1. **Shared-Cost Causal Sensing DAG:** Dependency-aware 5-component energy model (sensor + shared DSP + features + inference + activation/warm-up state cost) with formal dominance proofs (`28/45 = 62.2%` additive dominance reversals).
2. **Cold-Start-Aware 2-Tier Adaptive Scheduling:** Paired-ablation-verified `ACC -> PPG` cascade (`p = 0.0362`) with ultradian dwell amortization (`D_min=40`) and short-PPG blending (`-30.1%` wake-ups, `-4.88 pp` buffer-fill, `5.4x` pooled REM F1 gain over ACC-only).
3. **Resource-Constrained Embedded & Cross-Cohort Evaluation:** Cross-compiled ARM Cortex-M4F INT16 firmware (`355.9 KB` Flash, `30.8 KB` complete runtime SRAM, `14.96 ms` static worst-case latency estimate), subject-level `N=100` statistics, and a SHA256-sealed cross-device MESA protocol (`v4`).

---

## 1. Headline Results (`v2.5.0` Frozen — DREAMT v2.2.0, `N=100`, `80,189` Epochs, 5-Fold CV)

| Method / Policy | 4-Class `κ₄` (Pooled / Subj) | 3-Class `κ₃ / MF1` | Energy (`mJ/ep`) | `nRF52840` MCU Fit |
|---|---:|---:|---:|---|
| `Static T0` (`ACC` only) | `0.2787 / 0.2587` | `0.3127 / 0.4753` | `0.37` | `PASS` |
| `Static T1` (`ACC+EDA+TEMP`) | `0.2758 / 0.2584` | `0.3079 / 0.4703` | `2.05` | `PASS` |
| `Full-77` (LightGBM + Causal HMM) | `0.3187 / 0.2985` | `0.3517 / 0.5573` | `81.90` | `PASS` |
| `Static T2` (NSGA-II Optical) | **`0.3376 / 0.3136`** | **`0.3797 / 0.5729`** | `80.29` | `PASS` (`532.7 KB` 3T) |
| `A10c B=6` (Clock Schedule, `v2`) | `0.3232 / 0.3010` | `0.3593 / 0.5472` | `53.71` | `PASS` |
| `A11b v1.4` (3-Tier Reference) | `0.3157 / 0.2922` | `0.3521 / 0.5494` | `55.37` | `PASS` (`532.7 KB` 3T) |
| **`A11b_v2_dwell 64 Hz`** (`D_min=40`) | **`0.3239 / 0.3015`** | **`0.3619 / 0.5538`** | **`52.46`** | **`PASS` (`355.9 KB` Fl / `30.8 KB` RAM)** |
| `periodic_B60` (30-min Macro) | `0.3063 / 0.2839` | `—` | `49.87` | `PASS` |
| `random_bernoulli` (5-seed) | `0.2863 / 0.2639` | `—` | `57.57` | `PASS` |
| `SleepPPGNet Causal Wtd` (`v2.3` DGX) | `0.3114 / 0.2705` | `0.3413 / 0.4792` | `94.70` | `Lat FAIL` (`1,712 ms`) |
| `SleepPPGNet NonCausal` (`v2.3` DGX) | `0.3260 / 0.2927` | `0.3598 / 0.4707` | `94.70` | `Lat FAIL` (`1,712 ms`) |
| `STFT-UNet Wtd` (`v2.3` DGX) | `0.3102 / 0.2975` | `0.3481 / 0.4671` | `82.34` | `Mem FAIL` |

*Notes:* (a) Energy/battery figures are **datasheet-grounded analytical estimates** (Nordic PPK2 benchtop measurement harness ready in `firmware/nrf52840_bench/`, physical traces pending); (b) latency figures are **static Cortex-M4F worst-case cycle estimates** (`≤ 500 ms` budget); (c) `25 Hz` causal decimation (`-51.6%` analytical energy, `Δκ₄=+0.00055`, `81.2` watch / `27.1` ring sleep-recording nights at `+0 µW`, 8 h) uses the matched causal BVP re-extraction pipeline (reconciled with headline `64 Hz` in `v3.1`). Equal-budget MOFS (`25,920` evals): `moead` `hv=0.16721`, `nsga2` `hv=0.16650` (`igd+=0.02366`) vs. `random_eq25920` `0.15747`.

---

## 2. Architecture & Roadmap

| Major Version | Scope & Status | Rollup Document |
|---|---|---|
| **Version 1 (`v1.0`–`v1.6`)** | Frozen DREAMT Core Pipeline (`tag: v1.0.0`, legacy `phase0`–`phase6`) | [docs/releases/v1.md](docs/releases/v1.md) |
| **Version 2 (`v2.1`–`v2.5`)** | Frozen DREAMT Scientific Upgrades (`tag: v2.5.0`, `30`-file SHA256 snapshot) | [docs/releases/v2.md](docs/releases/v2.md) |
| **Version 3 (`v3.1`–`v3.4`)** | Active Hardening — Second-Round Review on DREAMT (Zero MESA Touched, target `v3.4.0`) | [docs/releases/v3.md](docs/releases/v3.md) |
| **Version 4 (`v4.1`–`v4.2`)** | Held — 100% NSRR MESA External Validation & Artifact Freeze (target `v4.2.0`) | [docs/releases/v4.md](docs/releases/v4.md) |

Full milestone governance, 8-section engineering RFCs, and monotonic SemVer history: [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/rfcs/README.md](docs/rfcs/README.md) · [CHANGELOG.md](CHANGELOG.md).

---

## 3. Repository Map, Setup & Reproducible CLI Quickstart

```text
SleepEnergyMO/
├── main.py              # Unified CLI (--stage, --config, --smoke-test, --venue-track, --curves-only)
├── configs/             # data.yaml, energy.yaml, search.yaml, cascade.yaml, mcu_profiles/
├── dgx_bundle/          # Standalone Docker training bundle for DGX A100 raw-signal SOTA
├── firmware/            # nrf52840_bench/ (C99 PPK2 & DWT->CYCCNT bench harness)
├── scripts/             # setup_workspace.py, import_ppk2.py, freeze_release_snapshot.sh
├── src/                 # audit/, features/, models/, energy/, search/, cascade/, eval/, utils/
├── tests/               # pytest suite (72 unit/regression tests: causality, leakage, DAG, MOFS, C-export)
└── docs/                # PROJECT_STATE.md, ROADMAP.md, releases/ (v1..v4), rfcs/ (8-section RFCs)
```

Paths are loaded via `python-dotenv` from `.env` (`CODE_DIR`, `OUTPUT_DIR`, `DATA_DIR`, `SCRATCH_DIR`, `DREAMT_DIR`, `MESA_DIR`). Use `activate_ai` inside `tmux` for full runs (or activate the existing venv directly):

```bash
source .venv/bin/activate
pytest tests/
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
bash scripts/freeze_release_snapshot.sh v2.5.0
```

| CLI `--stage` | Purpose |
|---|---|
| `verify_data` / `features` | DREAMT alignment, frozen `5×3` SGKF splits & 77 strictly causal features |
| `energy` / `optimize` / `optimize_v2` | 13-node Energy DAG, tri-objective MOFS (`nsga2`, `moead`, `random_eq25920`, CAFS/classical) |
| `cascade` / `cascade_v2` | Causal 3-tier / 2-tier cascades, `D_min=40` dwell + `blend_t0_short_ppg`, `--curves-only` sweep |
| `c_export` / `hw_sweep` | ARM Cortex-M4F `soa_int16` C99 export, runtime SRAM, latency & `64/32/25 Hz` causal PPG sweep |
| `dl_local` / `report` | Local RTX 4070S DL baselines, `stats_suite.py` (`n_boot=5,000`), 8 figs & 8 `.tex` tables |
| `mesa_audit` / `mesa_extract` / `mesa_eval` | Scaffolded NSRR MESA external validation stages (held for `v4.1`–`v4.2`) |

---

## 4. Publication Artifacts & Honest Limitations

- **8 Figures (`OUTPUT_DIR/figures/`, Okabe-Ito 300-DPI PNG + PDF):** `fig1_hero_pareto` through `fig8_stats_robustness`.
- **8 LaTeX Booktabs Tables (`OUTPUT_DIR/tables/`):** `table1_energy_dag.tex` through `table8_tier_routing_audit.tex` (`nan=0, none=0, empty_rows=0`).
- **Compliance & Theory Docs:** [TRIPOD+AI Checklist](docs/TRIPOD_AI_CHECKLIST.md) · **STROBE participant-flow** (`v4.1`) · [SAQC-to-Journal Delta](docs/SAQC_TO_JOURNAL_DELTA.md) · [Hardware Evaluation](docs/hardware_eval.md) · [DAG Theory & Propositions](docs/theory_dag_and_propositions.md) · [Related Work](docs/related_work.md) · [Limitations](docs/limitations.md).
- **Target Venues:** *IEEE JBHI* / *AHLI CHIL (PMLR)* (*citation/BibTeX stub pending acceptance*).
- **Honest Limitations:**
  - **Analytical Energy Only:** Power/battery projections use datasheet constants marked `ASSUMPTION`; physical AFE+PPK2 traces remain `PENDING`.
  - **Near-Tie & Dropout CVaR (`v3.2`):** `A11b_v2_dwell` (`0.3239`, `52.46 mJ/ep`) closely matches `A10c B=6` (`0.3232`, `53.71 mJ/ep`) on clean nights and incurs `-0.1078` CVaR-10% under `20%` motion+drift (vs. `-0.0518`); SQI-bounded early-exit dwell (`A11b_v3_sqi`) & burst-dropout audits run in `v3.2`.
  - **`64 Hz` Pipeline Reconciliation & All-Fold Quantization (`v3.1`):** `v2.4` causal BVP sweep (`64 Hz` `0.3117`) and headline `64 Hz` (`0.3239`) use separate extractors; `soa_int16` equivalence was verified on Fold-0 (`n=500`) and expands to all 5 folds in `v3.1`.
  - **DL Rare-Stage Collapse Audit (`v3.3`):** From-scratch DGX A100 DL (`N=80`/fold) collapsed on Deep/REM under CE and degraded ECE (`0.1137`) under `inv_sqrt_ce`; optimization sanity & offline non-causal reference are audited in `v3.3`.
  - **Clinical Framing & External Cohort (`v4.1`–`v4.2`):** Night-level TST (`ICC=0.5639`) represents *sleep-trend estimation*, not diagnostic PSG; MESA (`1,835` overlap) remains strictly sealed until `v3.4.0` freezes.
