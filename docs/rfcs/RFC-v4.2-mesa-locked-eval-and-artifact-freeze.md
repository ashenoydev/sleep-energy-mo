# RFC-v4.2: Locked Zero-Shot MESA Evaluation, Internal Replication, and Artifact Freeze (`v4.2.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v4.2` (migrated from `RFC-v3.2` after inserting Version 3 DREAMT hardening)
- **Version:** `v4.2` (Version 4 Artifact Freeze tag: **`v4.2.0`** — strictly monotonic)
- **Parent Major Rollup:** [`docs/releases/v4.md`](../releases/v4.md)
- **Status:** `PLANNED` (blocked on `v3.4.0` freeze + `v4.1` harmonized extraction)
- **Git Tag / Branch:** `branch: feat/v4.2-mesa-eval-artifact` -> `tag: v4.2.0` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Demonstrate true out-of-distribution generalization of the SHA256-frozen DREAMT `v3.4.0` 2-tier cascade on 100% NSRR MESA without target peeking, distinguish zero-shot transfer from in-domain capacity, and ship a portable Python 3.12 reproducibility Docker artifact for **`IEEE JBHI` / `AHLI CHIL (PMLR)`** (and ACM-compatible archival evaluation).
- **Publicly Timestamped Primary Hypothesis:** Prior to unsealing any MESA labels, commit and timestamp the primary directional hypothesis: **`A11b_v3_sqi` vs. `A10c`** on MESA (`N=1,835` overlap) under fixed energy-matched operating point, alongside `a priori` non-inferiority and paired subject-level tests.
- **Explicit Non-Goals:** **Zero post-shift edits** — do NOT retune DREAMT `v3.4.0` thresholds, calibrators, dwell parameters, SQI cutoffs, or hyperparameters after viewing MESA outcomes.

## 3. Methods & Technical Specification
- **Protocol 1 — Locked Zero-Shot (`main.py --stage mesa_eval`):** Load SHA256-verified frozen `v3.4.0` checkpoints, calibrators, SQI gates, and bounded-dwell cascade thresholds unchanged; evaluate directly on all eligible MESA subjects with strict zero post-shift edits.
- **Protocol 2 — Internal Replication:** Strictly subject-grouped CV fitted inside MESA to separate wrist-vs.-finger / Actiwatch-vs.-raw-ACC domain shift from intrinsic algorithmic performance.
- **Statistical & Equity Reporting:** Subject-level pooled + mean±SD + median [IQR] `4c/3c` metrics, STROBE participant-flow diagram, subgroup interactions (`Sex×Method`, `OSA×Method`, age/race strata), and calibration drift audit.
- **Publication Refresh:** Replace `PENDING (MESA)` cells in **Table 3**, **Fig 7** (cross-cohort Bland-Altman), and **Fig 8** (cross-cohort stats/robustness).
- **Reproducibility Docker Artifact (`v4.2.0`):** Clean Python 3.12 Docker image with pinned dependencies, smoke test, SHA256 manifests, and frozen `OUTPUT_DIR/releases/v4.2.0/` snapshot.
- **Compute & Hardware Caps:** `max_workers <= 16`, atomic staging (`SCRATCH_DIR -> OUTPUT_DIR/DATA_DIR`), `pytest tests/` green.

## 4. What Changed
- **Code Added / Modified:** *Planned:* full `mesa_eval` runner, locked-protocol manifest verifier, refreshed Table 3 / Fig 7 / Fig 8 generation, Python 3.12 `Dockerfile` / artifact scripts.
- **Schemas & Interfaces:** Immutable pre-unseal hypothesis lock file (`SHA256` + UTC timestamp) verified before label access.
- **Generated Artifacts:** *Planned:* `OUTPUT_DIR/mesa_eval/`, `OUTPUT_DIR/releases/v4.2.0/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why dual Protocol 1 + Protocol 2:** Protocol 1 proves honest zero-shot transportability under zero post-shift edits; Protocol 2 quantifies how much gap is attributable to sensor/cohort shift vs. model capacity.
- **Why publicly timestamped primary hypothesis (`A11b_v3_sqi` vs. `A10c`):** Prevents selective outcome switching or HARKing once the large external cohort (`N=1,835`) is unsealed.
- **Alternatives Rejected:** Post-shift domain adaptation presented as zero-shot; omitting negative transfer strata.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Legacy RFC referenced `v2.5.0` input and lacked pre-registered hypothesis lock | Pre-Round-2 plan predated Version 3 hardening | Migrated to `RFC-v4.2`, bound to `v3.4.0` frozen snapshot, added zero post-shift edits & `A11b_v3_sqi` vs. `A10c` lock | Relative link check & doc review |

*No functional runtime bugs yet (`PLANNED`).*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Evaluation Protocol | DREAMT `v3.4.0` Ref | MESA `v4.2.0` (`N=1,835` target) | Status |
|---|---|---|---|
| Pre-unseal timestamped hypothesis (`A11b_v3_sqi` vs. `A10c`) | Frozen hash | `PENDING` | `PENDING` |
| Protocol 1: Locked Zero-Shot (zero post-shift edits) | Locked SHA256 | `PENDING` | `PENDING` |
| Protocol 2: Internal Replication (subject-grouped CV) | — | `PENDING` | `PENDING` |
| Python 3.12 Reproducibility Docker Artifact | — | Smoke-test verified | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Cross-Cohort Caveat:** Expect non-trivial zero-shot shift from wrist-PPG apnea-clinic (DREAMT) to finger-PPG / Actiwatch community older-adult cohort (MESA); report full CIs, calibration drift, and failure strata transparently.
- **Closeout:** Final camera-ready submission (`IEEE JBHI` / `AHLI CHIL (PMLR)`) & immutable `v4.2.0` release freeze.
