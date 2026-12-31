# RFC-v3.2: Locked Zero-Shot MESA Evaluation, Internal Replication, and ACM Artifact Freeze (`v3.2.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v3.2`
- **Version:** `v3.2` (Version 3 Artifact Freeze tag: **`v3.2.0`** — strictly monotonic)
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PROPOSED` (blocked on `v2.5.0` freeze + `v3.1` extraction)
- **Git Tag / Branch:** `branch: feat/v3.2-mesa-eval-artifact` -> `tag: v3.2.0` (planned)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Demonstrate true out-of-distribution generalization of the SHA256-frozen DREAMT `v2.5.0` 2-tier cascade on 100% NSRR MESA without target peeking, distinguish zero-shot transfer from in-domain capacity, and ship a portable Python 3.12 ACM reproducibility artifact.
- **Explicit Non-Goals:** Do not retune DREAMT `v2.5.0` thresholds or hyperparameters using MESA labels.

## 3. Methods & Technical Specification
- **Protocol 1 — Locked Zero-Shot (`main.py --stage mesa_eval`):** Load SHA256-verified frozen `v2.5.0` checkpoints, calibrators, and `D_min=40` / `min_off=10` cascade thresholds unchanged; evaluate directly on `1,835` MESA subjects.
- **Protocol 2 — Internal Replication:** Strictly subject-grouped CV fitted inside MESA to separate wrist-vs-finger domain shift from intrinsic algorithmic performance.
- **Publication Refresh:** Replace `PENDING (MESA)` cells in **Table 3**, **Fig 7** (cross-cohort Bland-Altman), and **Fig 8** (cross-cohort stats/robustness).
- **ACM Reproducibility Artifact:** Clean Python 3.12 Docker image with pinned dependencies, smoke test, and frozen `OUTPUT_DIR/releases/v3.2.0/` snapshot.

## 4. What Changed
- *Planned:* Full `mesa_eval` runner, refreshed Table 3 / Fig 7 / Fig 8, Python 3.12 `Dockerfile` / artifact scripts, `OUTPUT_DIR/releases/v3.2.0/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why dual Protocol 1 + Protocol 2:** Protocol 1 proves honest zero-shot transportability; Protocol 2 quantifies how much gap is attributable to sensor/cohort shift vs. model capacity.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
*No functional bugs yet (`PROPOSED`).*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Evaluation Protocol | DREAMT `v2.5.0` Ref | MESA `v3.2.0` (`N=1,835`) | Status |
|---|---:|---:|---|
| Protocol 1: Locked Zero-Shot | Locked SHA256 | `PENDING` | `PENDING` |
| Protocol 2: Internal Replication | — | `PENDING` | `PENDING` |
| Python 3.12 ACM Docker Artifact | — | Smoke-test verified | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Cross-Cohort Caveat:** Expect non-trivial zero-shot shift from wrist-PPG apnea-clinic (DREAMT) to finger-PPG community older-adult cohort (MESA); report full CIs and failure strata transparently.
- **Closeout:** Final camera-ready submission & immutable `v3.2.0` release freeze.
