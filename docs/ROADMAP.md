# SleepEnergyMO — Multi-Version Roadmap

This project uses **strictly monotonic Semantic Versioning** with **8-section RFCs** (`docs/rfcs/RFC-vX.Y-<slug>.md`) and **Broad Version Rollups** (`docs/releases/vX.md`). Open-ended flat phase numbering (`Phase 7, 8, …, 22`) and backwards version jumps (e.g., `v2.5 -> v2.0.0`) are strictly forbidden. Historical `phase0`–`phase6` git tags are preserved verbatim as retroactive records under Version 1 (`v1.0`–`v1.6`, frozen snapshot `v1.0.0`).

## Release Lifecycle

### Version 1 Rollup — DREAMT Core Pipeline ([`docs/releases/v1.md`](releases/v1.md), Frozen `tag: v1.0.0`)
| Version | Legacy Tag / Commit | Status | Scope & RFC |
|---|---|---|---|
| **`v1.0`** | `phase0` (`6a63f82`) | **Frozen** | Infrastructure, `.env` boundaries, atomic I/O, seeding, heartbeat, YAML configs ([`RFC-v1.0`](rfcs/RFC-v1.0-infrastructure-and-guardrails.md)) |
| **`v1.1`** | `phase1` (`f250474`) / `phase2` | **Frozen** | DREAMT v2.2.0 alignment (`mixed 12,816→233`), `S027/S048/S077` flags, 77 causal features ([`RFC-v1.1`](rfcs/RFC-v1.1-dreamt-alignment-and-causal-features.md)) |
| **`v1.2`** | `phase2` (`64dd660`) | **Frozen** | `Full-77` LightGBM, inner-fold temp scaling (`ECE=0.0462`), causal HMM (`0 s`, `κ₄=0.3187`) ([`RFC-v1.2`](rfcs/RFC-v1.2-tabular-baselines-and-causal-hmm.md)) |
| **`v1.3`** | Phase 3A/3B (`c141be9`/`f466698`) | **Frozen** | 13-node Energy DAG (`+73.0 mJ/ep` cliff, τ=`0.76853`), NSGA-II / MOEA/D (`25,920` evals) ([`RFC-v1.3`](rfcs/RFC-v1.3-shared-cost-energy-dag-and-mofs.md)) |
| **`v1.4`** | `phase4a`/`phase4b` | **Frozen** | 3-tier causal cascade, buffer-fill tax diagnosis, Cortex-M4F `soa_int16` (`532.7 KB`) ([`RFC-v1.4`](rfcs/RFC-v1.4-causal-3tier-cascade-audits-and-c-export.md)) |
| **`v1.5`** | `phase5a`/`phase5b` | **Frozen** | Local RTX 4070S & DGX A100 raw-signal/STFT DL baselines on `80,189` identical epochs ([`RFC-v1.5`](rfcs/RFC-v1.5-local-and-dgx-a100-dl-benchmarks.md)) |
| **`v1.6`** | `phase6` (`28a5c81`) / `v1.0.0` | **Frozen** | `N=100` stats suite (`n_boot=5,000`), equity/OSA audit, 8 PNG/PDF figs, 8 `.tex` tables ([`RFC-v1.6`](rfcs/RFC-v1.6-subject-stats-equity-figures-and-tables.md)) |

### Version 2 Rollup — DREAMT Scientific Upgrades ([`docs/releases/v2.md`](releases/v2.md), Freeze Target `v2.5.0`)
| Version | Status | Scope & RFC |
|---|---|---|
| **`v2.1`** | **Completed** (`tag: v2.1.0`) | `SIMPLIFY_2TIER` (`p=0.036244`), `D_min=40` dwell + `blend_t0_short_ppg`, `63`-row duty curves ([`RFC-v2.1`](rfcs/RFC-v2.1-cascade-coldstart-and-tier-ablation.md)) |
| **`v2.2`** | **Implemented** (PR #2 `3d5cab8`) | Equal-budget `random_eq25920`, CAFS/Greedy-DAG/mRMR/MI/L1/RFE, unified `HV`/`IGD+`/`ε+`, DAG proofs ([`RFC-v2.2`](rfcs/RFC-v2.2-mofs-equal-budget-and-cafs.md)) |
| **`v2.3`** | Planned | Fair non-strawman DGX A100 DL (class-weighted STFT-UNet, non-causal SleepPPG-Net, `3c/4c` parity) ([`RFC-v2.3`](rfcs/RFC-v2.3-fair-dl-baselines.md)) |
| **`v2.4`** | Planned | 2-tier Cortex-M4F full runtime SRAM (`-fstack-usage` + ring buffers + latency), `64/32/25 Hz` PPG sweep, PPK2 ([`RFC-v2.4`](rfcs/RFC-v2.4-embedded-full-memory-and-ppk2.md)) |
| **`v2.5` (`v2.5.0` Freeze)** | Planned | Sleep-architecture estimator, `Sex×Method`/`OSA×Method` interactions, DOIs, refreshed figs/tables, immutable snapshot ([`RFC-v2.5`](rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md)) |

### Version 3 Rollup — 100% NSRR MESA External Validation ([`docs/releases/v3.md`](releases/v3.md), Freeze Target `v3.2.0`)
| Version | Status | Scope & RFC |
|---|---|---|
| **`v3.1`** | Planned (`MESA` downloading) | 1,835-subject CONSORT audit, finger-PPG SQI check, harmonized 2-tier causal extraction ([`RFC-v3.1`](rfcs/RFC-v3.1-mesa-audit-and-harmonized-extract.md)) |
| **`v3.2` (`v3.2.0` Freeze)** | Planned | Locked zero-shot eval (Protocol 1), internal replication (Protocol 2), Table 3 / Fig 7 / Fig 8, Python 3.12 ACM Docker artifact ([`RFC-v3.2`](rfcs/RFC-v3.2-mesa-locked-eval-and-artifact-freeze.md)) |

## Git Branching & Tagging Convention
- **`main`**: Always clean, reproducible, and passing `pytest tests/`.
- **Feature / RFC Branches**: `feat/vX.Y-<slug>` or `exp/vX.Y-<slug>`.
- **Release Tags**: Strictly monotonic SemVer tags (`v1.0.0`, `v2.1.0`, `v2.2.0`, …, `v2.5.0`, …, `v3.2.0`). Never delete or rewrite legacy `phase0`–`phase6` tags.
- **Snapshots**: Freeze lightweight artifacts via `bash scripts/freeze_release_snapshot.sh <VERSION>`.
