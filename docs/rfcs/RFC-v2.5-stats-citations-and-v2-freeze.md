# RFC-v2.5: Interaction Statistics, Sleep-Architecture Trend Estimator, Verified Bibliography, and Version 2 Freeze (`v2.5.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v2.5`
- **Version:** `v2.5` (Version 2 Immutable Freeze tag: **`v2.5.0`** — strictly monotonic, never backwards to `v2.0.0`)
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `PROPOSED`
- **Git Tag / Branch:** `branch: feat/v2.5-stats-and-freeze` -> `tag: v2.5.0` (planned)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Before touching MESA (`v3.1`), all DREAMT scientific upgrades (`v2.1`–`v2.4`) must be synthesized into refreshed statistics, figures, LaTeX tables, verified DOIs/citations, and an **immutable SHA256 snapshot** locking every DREAMT model, threshold, and hyperparameter.
- **Research Question / Hypothesis:** Do `Sex×Method` and `OSA×Method` interaction tests confirm equitable behavior across `v2.1`–`v2.4` methods, and does a probabilistic sleep-architecture trend estimator outperform a training-mean baseline?
- **Explicit Non-Goals:** MESA remains completely untouched until `v2.5.0` is tagged and hashed.

## 3. Methods & Technical Specification
- **Sleep-Architecture Trend Estimator:** Compare probabilistic night-level TST/SE/SOL/WASO estimator against a training-mean baseline on strictly grouped `5×3` folds.
- **Formal Interaction Statistics:** `Sex×Method` and `OSA×Method` interaction tests + paired `N=100` Proposition-2 test (exporting missing `a11d_entropy_uncal` per-subject column flagged in `v1.6`).
- **Bibliography Audit:** Verify every primary citation and DOI in `docs/related_work.md` and Table 5 (`DREAMT`, `SleepPPG-Net`, `STFT-UNet`, `CAFS`, `Static MOFS`).
- **Refreshed Publication Suite & Freeze:** Regenerate all 8 figures + 8 booktabs `.tex` tables with non-empty assertions and freeze `OUTPUT_DIR/releases/v2.5.0/` with `manifest.sha256`.

## 4. What Changed
- *Planned:* Updated `src/eval/stats_suite.py`, `make_figures.py`, `make_latex_tables.py`, `docs/related_work.md`, `OUTPUT_DIR/releases/v2.5.0/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why monotonic tag `v2.5.0` (NOT `v2.0.0`):** Preserves strict SemVer monotonicity after `v2.1.0`, eliminating backwards version jumps.
- **Why freeze DREAMT before MESA:** Guarantees zero target-cohort peeking during locked zero-shot external validation (`v3.2`).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
*No functional bugs yet (`PROPOSED`).*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Gate | `v1.0.0` Baseline | `v2.5.0` Freeze Target | Status |
|---|---:|---:|---|
| `OUTPUT_DIR/releases/v2.5.0/manifest.sha256` | `v1.0.0` (`30` files) | All `v2.1`–`v2.5` artifacts | `PENDING` |
| Paired `a11d_entropy_uncal` vs `A11b` | Missing column (`v1.6`) | Paired `N=100` Wilcoxon | `PENDING` |
| Verified DOIs / citations | Open TODO | 100% verified | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Handoff to Version 3 (`v3.1`):** Immutable `v2.5.0` SHA256 snapshot and frozen 2-tier `ACC → PPG` pipeline unlock 100% NSRR MESA external validation without leakage.
