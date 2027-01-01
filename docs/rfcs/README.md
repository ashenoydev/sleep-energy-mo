# SleepEnergyMO — RFC Index

Every minor version (`v1.x`, `v2.x`, `v3.x`, `v4.x`, …) requires a full 8-section RFC following [`TEMPLATE.md`](TEMPLATE.md) (covering **Metadata, Motivation & Scope, Methods, What Changed, Why, Errors/Bugs Caught & Corrected, Verified Quantitative Deltas, and Honest Limitations/Handoff**) and rolls up into its parent major release document under [`docs/releases/`](../releases/).

*Legacy naming note:* `RFC-v2.1` supersedes `RFC-001` (still mentioned in `src/cascade/v2_policies.py:3` docstring), and `RFC-v2.2` supersedes `RFC-002`. MESA RFCs were migrated from `v3.1`/`v3.2` to `v4.1`/`v4.2` when Version 3 (`v3.1`–`v3.4`) was inserted for Second-Round Review hardening on DREAMT.

## Version 1 — DREAMT Core Pipeline ([`docs/releases/v1.md`](../releases/v1.md), Frozen `tag: v1.0.0`)
| RFC | Title | Version | Legacy Tag / Commit | Status |
|---|---|---|---|---|
| [`RFC-v1.0`](RFC-v1.0-infrastructure-and-guardrails.md) | Infrastructure, Atomic I/O, Configs, and Zero-Leakage Guardrails | `v1.0` | `phase0` (`6a63f82`) | `IMPLEMENTED` |
| [`RFC-v1.1`](RFC-v1.1-dreamt-alignment-and-causal-features.md) | DREAMT v2.2.0 Phase-Offset Alignment, Cohort Audit, and 77 Causal Features | `v1.1` | `phase1` (`f250474`) / `phase2` | `IMPLEMENTED` |
| [`RFC-v1.2`](RFC-v1.2-tabular-baselines-and-causal-hmm.md) | Tabular Baselines, Calibration, and Strictly Causal Forward-Only HMM | `v1.2` | `phase2` (`64dd660`) | `IMPLEMENTED` |
| [`RFC-v1.3`](RFC-v1.3-shared-cost-energy-dag-and-mofs.md) | 13-Node Shared-Cost Energy DAG and Tri-Objective MOFS (NSGA-II & MOEA/D) | `v1.3` | Phase 3A/3B (`c141be9`/`f466698`) | `IMPLEMENTED` |
| [`RFC-v1.4`](RFC-v1.4-causal-3tier-cascade-audits-and-c-export.md) | Strictly Causal 3-Tier Cascade, Cold-Start Audits, and ARM Cortex-M4F C99 Export | `v1.4` | `phase4a`/`phase4b` | `IMPLEMENTED` |
| [`RFC-v1.5`](RFC-v1.5-local-and-dgx-a100-dl-benchmarks.md) | Local RTX 4070 SUPER and DGX A100 Raw-Signal Deep Learning Benchmarks | `v1.5` | `phase5a`/`phase5b` | `IMPLEMENTED` |
| [`RFC-v1.6`](RFC-v1.6-subject-stats-equity-figures-and-tables.md) | Subject-Level Statistical Suite, Clinical Equity Audits, 8 Figures, and 8 LaTeX Tables | `v1.6` | `phase6` / `v1.0.0` | `IMPLEMENTED` |

## Version 2 — DREAMT Scientific Upgrades ([`docs/releases/v2.md`](../releases/v2.md), Frozen `tag: v2.5.0`)
| RFC | Title | Version | Branch / Tag | Status |
|---|---|---|---|---|
| [`RFC-v2.1`](RFC-v2.1-cascade-coldstart-and-tier-ablation.md) | Cascade Cold-Start Mitigation, 2-Tier vs. 3-Tier Ablation, and Matched-Energy Duty-Cycle Curves | `v2.1` | `tag: v2.1.0` (`feat/v2.1-cascade-upgrade`) | `IMPLEMENTED` |
| [`RFC-v2.2`](RFC-v2.2-mofs-equal-budget-and-cafs.md) | Equal-Budget MOFS, CAFS-Inspired & Classical Comparators, Unified Indicators, and Formal Proofs | `v2.2` | `feat/v2.2-mofs-baselines` (PR #2) | `IMPLEMENTED (v2.2.0)` |
| [`RFC-v2.3`](RFC-v2.3-fair-dl-baselines.md) | Fair Non-Strawman DGX A100 Deep Learning Baselines | `v2.3` | `feat/v2.3-fair-dl-benchmarks` | `IMPLEMENTED (v2.3.0)` |
| [`RFC-v2.4`](RFC-v2.4-embedded-full-memory-and-ppk2.md) | 2-Tier Cortex-M4F Full Runtime SRAM, Causal PPG Rate Sweep, and Nordic PPK2 Harness | `v2.4` | `feat/v2.4-embedded-and-hw-prep` | `IMPLEMENTED (v2.4.0)` |
| [`RFC-v2.5`](RFC-v2.5-stats-citations-and-v2-freeze.md) | Interaction Statistics, Sleep-Architecture Trend Estimator, Verified Bibliography & `v2.5.0` Freeze | `v2.5` | `feat/v2.5-report-and-freeze` (`v2.5.0`) | `IMPLEMENTED (v2.5.0)` |

## Version 3 — Second-Round Review Hardening on DREAMT ([`docs/releases/v3.md`](../releases/v3.md), **Frozen `tag: v3.4.0`**, Zero MESA Touched)
| RFC | Title | Version | Target Branch / Tag | Status |
|---|---|---|---|---|
| [`RFC-v3.1`](RFC-v3.1-pipeline-reconciliation-25hz-and-allfold-quant.md) | 64 Hz Pipeline Reconciliation, 25 Hz Causal Consistency, and All-5-Fold Quantization | `v3.1` | `feat/v3.1-reconcile-25hz-and-quant` | `IMPLEMENTED (v3.1.0)` |
| [`RFC-v3.2`](RFC-v3.2-sqi-bounded-dwell-burst-dropout-and-optical-value.md) | SQI-Aware Bounded Dwell, Burst-Dropout Robustness, and Optical Value Audit | `v3.2` | `feat/v3.2-sqi-dwell-and-optical-value` | `IMPLEMENTED (v3.2.0)` |
| [`RFC-v3.3`](RFC-v3.3-dl-sanity-audit-and-offline-reference.md) | DGX Deep Learning Sanity Audit and Strong Offline Reference | `v3.3` | `feat/v3.3-dl-sanity-and-reference` | `IMPLEMENTED (v3.3.0)` |
| [`RFC-v3.4`](RFC-v3.4-stats-precision-citations-and-v3-freeze.md) | Statistical Precision, Citation Verification, Artifact Refresh, and Version 3 Freeze (`v3.4.0`) | `v3.4` | `feat/v3.4-v3-report-and-freeze` (`v3.4.0`) | `IMPLEMENTED (v3.4.0)` |

## Version 4 — 100% NSRR MESA External Validation & Artifact Freeze ([`docs/releases/v4.md`](../releases/v4.md), Freeze Target `v4.2.0`)
| RFC | Title | Version | Target Branch / Tag | Status |
|---|---|---|---|---|
| [`RFC-v4.1`](RFC-v4.1-mesa-audit-and-harmonized-extract.md) | 100% NSRR MESA Overlap Audit, Finger-PPG SQI, and Harmonized 2-Tier Extraction | `v4.1` | `feat/v4.1-mesa-audit-extract` | `PLANNED` |
| [`RFC-v4.2`](RFC-v4.2-mesa-locked-eval-and-artifact-freeze.md) | Locked Zero-Shot MESA Evaluation, Internal Replication, and Artifact Freeze (`v4.2.0`) | `v4.2` | `feat/v4.2-mesa-eval-artifact` (`v4.2.0`) | `PLANNED` |
