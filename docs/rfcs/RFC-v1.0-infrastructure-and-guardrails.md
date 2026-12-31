# RFC-v1.0: Infrastructure, Atomic I/O, Configs, and Zero-Leakage Guardrails

## 1. Header Metadata
- **RFC ID:** `RFC-v1.0`
- **Version:** `v1.0` (retroactive engineering record for legacy `phase0`)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase0` (`6a63f82`), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-29` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Multi-machine research across laptop, PC1/PC2 workstation, and shared DGX A100 nodes risks hardcoded paths, Syncthing partial-write corruption of large Parquet/PyTorch files, non-deterministic splits, silent `tmux` hangs during multi-hour jobs, and accidental data leakage across subject-grouped folds.
- **Research Question / Hypothesis:** Establish reproducible, crash-safe, hardware-capped engineering foundations before touching any clinical physiological signal data.
- **Explicit Non-Goals:** No feature extraction, model training, energy modeling, or MESA ingestion occurs in `v1.0`.

## 3. Methods & Technical Specification
- **Path & Sync Boundary Isolation:** Load all directories via `python-dotenv` + `pathlib` from `.env` (`CODE_DIR`, `OUTPUT_DIR`, `DATA_DIR`, `SCRATCH_DIR`, `DREAMT_DIR`, `MESA_DIR`, `DGX_RESULTS_DIR`); zero hardcoded machine paths in Python.
- **Atomic Write Protocol:** Any artifact >10 MB (Parquet, `.pt`, NPZ, large CSVs) is written to local unsynced `SCRATCH_DIR`, flushed with `fsync`, and moved atomically via `shutil.move()` into `DATA_DIR` or `OUTPUT_DIR` to prevent Syncthing from propagating torn files.
- **Deterministic Seeding:** Unified seeding helper across Python `random`, NumPy, and PyTorch (`set_seed`).
- **Live Console Heartbeat:** `src/utils/progress.py` provides `enable_live_console()` and `ProgressHeartbeat` writing lightweight JSON status files (`live_progress.json`) for unattended `tmux` runs.
- **Hardware Caps:** CPU pools capped at `max_workers <= 16` (no `n_jobs=-1`); PyTorch VRAM capped at `0.85` (~10.0–10.5 GB on 12 GB RTX 4070 SUPER).
- **Unified CLI & Configs:** `main.py` exposes `--stage`, `--config`, and `--smoke-test` (`<30 s`, isolated `smoke_test/` subfolder). Hardware target profiles stored as YAML (`nrf52840.yaml`, `apollo4.yaml`).

## 4. What Changed
- **Core Modules (`src/utils/`):** `paths.py`, `io_atomic.py`, `seeding.py`, `logging_utils.py`, `progress.py` (added/expanded as stages grew in `v1.3`).
- **Entry Point & Scripts:** `main.py`, `scripts/setup_workspace.py`, `scripts/check_system.sh`.
- **Configs (`configs/`):** `data.yaml`, `energy.yaml`, `search.yaml`, `cascade.yaml`, `full_pipeline.yaml`, `mcu_profiles/nrf52840.yaml`, `mcu_profiles/apollo4.yaml`.
- **Test Harness (`tests/`):** Pytest fixture scaffold enforcing zero-leakage and isolated smoke-test directories.
- **Governance Files:** `GEMINI.md`, `.gitignore`, `.stignore`, `.env.example`, `requirements.txt`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why `.env` + `SCRATCH_DIR` staging over direct writes:** Syncthing continuously watches `DATA_DIR` and `OUTPUT_DIR`; staging large binary outputs in unsynced `SCRATCH_DIR` eliminates race conditions and partial-sync corruption across workstations.
- **Why `--smoke-test` on every stage:** Prevents burning compute quota or discovering schema bugs hours into a 100-subject or multi-seed optimization run.
- **Why YAML MCU profiles:** Decouples target-hardware Flash/SRAM/latency budgets (`nRF52840` vs. `Apollo4`) from algorithm code so deployment checks stay reproducible and auditable.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Risk of Syncthing syncing `.venv/` or large binary caches into Git/cloud | Missing ignore boundaries across tools | Kept `.venv/` ignored in both `.gitignore` and `.stignore`; heavy caches outside `CODE_DIR` | Workspace verification via `scripts/check_system.sh` |
| Unbounded CPU worker contention on 12c/20t host | Default `n_jobs=-1` saturates I/O and desktop responsiveness | Enforced `MAX_WORKERS <= 16` across joblib/LightGBM/DataLoader | Hard rule in `GEMINI.md` + config caps |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | Prior Version | `v1.0` (`phase0`) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Git tag / commit | — | `phase0` (`6a63f82`) | Baseline | `git tag --list` |
| Python environment | — | `CODE_DIR/.venv` (`Py 3.14.4`) | Baseline | `docs/PROJECT_STATE.md` |
| Hardware caps | — | `MAX_WORKERS=16`, VRAM `0.85` | Enforced | `GEMINI.md` |
| Smoke-test isolation | — | Separate `smoke_test/` dir | Enforced | `main.py` |

## 8. Honest Limitations, Negative Results & Handoff
- **Caveats:** Initial `v1.0` scaffold established software/data boundaries only; target MCU datasheet constants added in `v1.3` remain `ASSUMPTION` until vendor-PDF audit and Nordic PPK2 bench traces (`v2.4`).
- **Handoff to `v1.1`:** Clean workspace, verified `.env` path resolution, atomic I/O helpers, and YAML configs ready for DREAMT v2.2.0 phase-offset audit and strictly causal feature extraction.
