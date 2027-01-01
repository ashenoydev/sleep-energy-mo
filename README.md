# SleepEnergyMO

*Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging*

![Release](https://img.shields.io/badge/Release-v3.4.0_(Frozen)-009E73)
![Next](https://img.shields.io/badge/Next-v4.1_MESA_External-0072B2)
![Tests](https://img.shields.io/badge/Tests-96_passed-009E73)
![Target MCU](https://img.shields.io/badge/Target_MCU-ARM_Cortex--M4F-E69F00)
![Dev Cohort](https://img.shields.io/badge/Dev_Cohort-DREAMT_v2.2.0_(N%3D100)-009E73)
![External Cohort](https://img.shields.io/badge/External_Cohort-NSRR_MESA_(Locked_v4)-CC79A7)

Can we achieve useful, strictly causal wearable sleep staging on an ARM Cortex-M4F without continuously running an expensive optical sensor, once shared sensor/DSP costs, burst-dropout artifacts, and cold-start HRV warm-up dynamics are modeled? Continuous wrist PPG LED+AFE operation accounts for `77.4 mJ` per 30 s epoch (~`94.5%` of subsystem energy), dominating battery life in compact watches and rings. **SleepEnergyMO** contributes:

1. **Shared-Cost Causal Sensing DAG:** Dependency-aware 5-component energy model (13 shared DSP nodes, `28/45 = 62.2%` additive dominance reversals; equal-budget `25,920`-eval MOFS).
2. **SQI-Aware Cold-Start-Hardened 2-Tier Cascade (`A11b_v3_sqi`):** Paired-ablation-verified `ACC -> PPG` cascade (`SIMPLIFY_2TIER`, `p=0.0362`) with bounded dwell + SQI early exit (`50.26 mJ/ep` at `64 Hz`; `41.59 Cons / 24.60 Lin mJ/ep` at `25 Hz`), winning on energy (`-3.651 mJ/ep`, `p=0.0226`) and `20%` burst-dropout resilience (`+0.01749`, `p=0.0058`) vs. fixed-clock `A10c B=6`.
3. **All-5-Fold Verified MCU Firmware & Pre-Registered External Lock:** Cross-compiled ARM Cortex-M4F `soa_int16` across all `80,189` OOF epochs (`T0 99.63±0.35%`, `T2 99.80±0.16%`, `355.8 KB` Flash, `31.5 KB` complete SRAM, `14.96/9.98 ms` static worst-case latency estimate), plus immutable [`docs/MESA_V4_LOCKED_PROTOCOL.md`](docs/MESA_V4_LOCKED_PROTOCOL.md) committed prior to loading any MESA labels.

---

## 1. Headline Results (`v3.4.0` Frozen — DREAMT v2.2.0, `N=100`, `80,189` Epochs, 5-Fold CV)

| Method / Policy | 4-Class `κ₄` (Pooled / Subj) | MF1 4c | 3-Class `κ₃ / MF1` | Energy (`mJ/ep`) | `nRF52840` MCU Fit |
|---|---:|---:|---:|---:|---|
| `Static T0` (`ACC` only) | `0.2787 / 0.2587` | `0.3659` | `0.3127 / 0.4753` | `0.37` | `PASS` |
| `Static T2` (`NSGA-II`, `64 Hz`) | **`0.3376 / 0.3136`** | **`0.4492`** | **`0.3797 / 0.5729`** | `80.29` | `PASS` (`355.8 KB` Fl / `31.5 KB` RAM) |
| `Full-77` (LightGBM + Causal HMM) | `0.3187 / 0.2985` | `0.4426` | `0.3517 / 0.5573` | `81.90` | `PASS` |
| `A10c B=6` (`v3.2` unified wrapper) | `0.3191 / 0.2966` | `0.4327` | `0.3594 / 0.5452` | `53.73` | `PASS` |
| `A11b_v2_dwell` (`D_min=40`, `64 Hz`) | `0.3239 / 0.3015` | `0.4394` | `0.3619 / 0.5538` | `52.46` | `PASS` (`355.8 KB` Fl / `31.5 KB` RAM) |
| **`A11b_v3_sqi`** (`64 Hz`, `v3.2`) | **`0.3241 / 0.3009`** | **`0.4404`** | `0.3608 / 0.5500` | **`50.26`** | **`PASS` (`355.8 KB` Fl / `31.5 KB` RAM)** |
| **`A11b_v3_sqi`** (`25 Hz`, Cons / Lin) | **`0.3225`** | `—` | `—` | **`41.59 / 24.60`** | **`PASS` (`50.0 / 84.6` watch nt)** |
| `SleepPPGNet Causal Wtd` (`v2.3` high-`κ₄`) | `0.3114 / 0.2705` | `0.3551` | `0.3413 / 0.4792` | `94.70` | `Lat FAIL` (`1,712 ms`) |
| `STFT-UNet Wtd` (`v2.3` high-`κ₄`) | `0.3102 / 0.2975` | `0.3425` | `0.3481 / 0.4671` | `82.34` | `Mem FAIL` |
| `SleepPPGNet Causal v3` (`v3.3` high-MF1) | `0.2400 / 0.2217` | `0.3892` | `0.2803 / 0.5093` | `94.70` | `Lat FAIL` (`1,712 ms`) |
| `STFT-UNet v3` (`v3.3` high-MF1) | `0.2218 / 0.2142` | `0.3846` | `0.2941 / 0.5056` | `82.34` | `Mem FAIL` |
| `BiGRU MultiScale` (`v3.3 OFFLINE_REF`) | `0.2698 / 0.2457` | `0.4288` | `0.3237 / 0.5360` | `140.18` | `MCU FAIL` (`6,307 ms`) |

*Notes:* (a) Single-wrapper consistency enforced: `A10c B=6` uses `v3.2` unified wrapper (`0.3191`) above and `v3.1` rate-sweep wrapper (`0.3217`) in Table 7; (b) energy/battery figures are **`ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`** (**sleep-recording nights only**, 8 h/night; PPK2 benchtop traces `PENDING`); (c) latency figures (`14.96/9.98 ms`) are **static worst-case cycle estimates**; (d) `25 Hz` reports Conservative (`-19%` AFE floor) vs. Linear bounds.

---

## 2. Architecture & Roadmap

| Major Version | Scope & Status | Rollup Document |
|---|---|---|
| **Version 1 (`v1.0`–`v1.6`)** | Frozen DREAMT Core Pipeline (`tag: v1.0.0`, legacy `phase0`–`phase6`) | [docs/releases/v1.md](docs/releases/v1.md) |
| **Version 2 (`v2.1`–`v2.5`)** | Frozen DREAMT Scientific Upgrades (`tag: v2.5.0`, `30`-file SHA256 snapshot) | [docs/releases/v2.md](docs/releases/v2.md) |
| **Version 3 (`v3.1`–`v3.4`)** | **Frozen Second-Round Review Hardening on DREAMT (`tag: v3.4.0`, Zero MESA Touched)** | [docs/releases/v3.md](docs/releases/v3.md) |
| **Version 4 (`v4.1`–`v4.2`)** | Locked — 100% NSRR MESA External Validation & Artifact Freeze (target `v4.2.0`) | [docs/releases/v4.md](docs/releases/v4.md) |

Governance, 8-section engineering RFCs, and immutable pre-registration: [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/rfcs/README.md](docs/rfcs/README.md) · [docs/MESA_V4_LOCKED_PROTOCOL.md](docs/MESA_V4_LOCKED_PROTOCOL.md) · [CHANGELOG.md](CHANGELOG.md).

---

## 3. Repository Map, Setup & Reproducible CLI Quickstart

```text
SleepEnergyMO/
├── main.py              # Unified CLI (--stage, --config, --smoke-test, --venue-track)
├── configs/             # data.yaml, energy.yaml, search.yaml, cascade.yaml, mcu_profiles/
├── dgx_bundle/          # Standalone Docker training bundle for DGX A100 raw-signal SOTA
├── firmware/            # nrf52840_bench/ (C99 PPK2 & DWT->CYCCNT bench harness)
├── scripts/             # setup_workspace.py, import_ppk2.py, freeze_release_snapshot.sh
├── src/                 # audit/, features/, models/, energy/, search/, cascade/, eval/, utils/
├── tests/               # pytest suite (96 unit/regression tests)
└── docs/                # PROJECT_STATE.md, ROADMAP.md, MESA_V4_LOCKED_PROTOCOL.md, releases/, rfcs/
```

Paths are loaded via `python-dotenv` from `.env` (`CODE_DIR`, `OUTPUT_DIR`, `DATA_DIR`, `SCRATCH_DIR`, `DREAMT_DIR`, `MESA_DIR`). Use `activate_ai` inside `tmux` for full runs:

```bash
source .venv/bin/activate
pytest tests/
python3 -u main.py --stage report --config configs/full_pipeline.yaml --smoke-test
python3 -u main.py --stage report --config configs/full_pipeline.yaml --venue-track journal
bash scripts/freeze_release_snapshot.sh v3.4.0
```

| CLI `--stage` | Purpose |
|---|---|
| `verify_data` / `features` | DREAMT alignment, frozen `5×3` SGKF splits & 77 strictly causal features |
| `energy` / `optimize` / `optimize_v2` | 13-node Energy DAG, tri-objective MOFS (`nsga2`, `moead`, `random_eq25920`, CAFS/classical) |
| `cascade` / `cascade_v2` / `v3_cascade_robust` | Causal cascades, `A11b_v2_dwell`, `A11b_v3_sqi`, burst/i.i.d. dropout & optical value audit |
| `c_export` / `hw_sweep` / `v3_reconcile` | Cortex-M4F all-5-fold `soa_int16` (`80,189` ep), `64/32/25 Hz` dual-power sweep, nested `D_min` |
| `dl_local` / `report` | Local/DGX DL baselines, `stats_suite.py` (`n_boot=5,000`), 8 figs & 8 `.tex` tables |
| `mesa_audit` / `mesa_extract` / `mesa_eval` | Scaffolded NSRR MESA external validation stages (held for `v4.1`–`v4.2`) |

---

## 4. Publication Artifacts & Honest Limitations

- **8 Figures (`OUTPUT_DIR/figures/`, Okabe-Ito 300-DPI PNG + PDF):** `fig1_hero_pareto` through `fig8_stats_robustness` (Visual QA PASS).
- **8 LaTeX Booktabs Tables (`OUTPUT_DIR/tables/`):** `table1_energy_dag.tex` through `table8_tier_routing_audit.tex` (`0` NaNs across `journal` & `conference` tracks; Table 3 `PENDING (v4.1/v4.2 MESA)`).
- **Compliance & Docs:** [TRIPOD+AI & STROBE Checklist](docs/TRIPOD_AI_CHECKLIST.md) · [Locked MESA v4 Protocol](docs/MESA_V4_LOCKED_PROTOCOL.md) · [SAQC-to-Journal Delta](docs/SAQC_TO_JOURNAL_DELTA.md) · [Hardware Evaluation](docs/hardware_eval.md) · [DAG Theory](docs/theory_dag_and_propositions.md) · [Related Work](docs/related_work.md) · [Limitations](docs/limitations.md).
- **Target Venues:** *IEEE JBHI* / *AHLI CHIL (PMLR)* under **`STROBE` observational participant-flow** + **`TRIPOD+AI`**.
- **Honest Limitations:**
  - **Clean `64 Hz` Near-Tie & Exploratory NI:** `A11b_v3_sqi` matches `A10c B=6` on clean `64 Hz` `κ₄` (`+0.00432, p=0.5315`) while winning on energy (`-3.651 mJ/ep, p=0.0226`) and `20%` burst dropout (`+0.01749, p=0.0058`). Exploratory `-0.02` NI on DREAMT passes vs. `Full-77` (`p=0.00150`) but **misses vs. `Static T2`** (`mean lo=-0.02487, med lo=-0.02191, p=0.06964`).
  - **i.i.d. Dropout & Nested `D_min`:** Under synthetic `20%` i.i.d. dropout, `A11b_v3_sqi` (`CVaR=-0.2248`) degrades more sharply than fixed-clock `A10c` (`-0.0812`); nested inner-fold `D_min` trailed fixed `D_min=40` (`Δ=-0.00631`).
  - **Analytical Energy & Static Latency:** All power projections remain `ANALYTICAL ESTIMATE` (**sleep-recording nights only**; PPK2 `PENDING`), and latency estimates are static worst-case cycles.
  - **MESA & Citation Hold:** MESA (`1,429/1,835` EDFs on disk, `0` labels read) awaits `v4.1`–`v4.2`; only the `DREAMT v2.2.0` PhysioNet DOI remains `[VERIFY_DOI_BEFORE_SUBMIT]`.
