# RFC-v3.4: Statistical Precision, Citation Verification, Artifact Refresh, and Version 3 Freeze (`v3.4.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v3.4`
- **Version:** `v3.4` (Version 3 Immutable Freeze tag: **`v3.4.0`** — strictly monotonic)
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PLANNED` (blocked on `v3.1`–`v3.3` completion)
- **Git Tag / Branch:** `branch: feat/v3.4-stats-and-v3-freeze` -> `tag: v3.4.0` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Consolidates all Round-2 DREAMT hardening upgrades (`v3.1` reconciliation & all-5-fold quantization, `v3.2` SQI-bounded dwell & burst-dropout robustness, `v3.3` DL sanity audit & offline reference) into one publication-ready statistical & visual suite, clears all `7` `[VERIFY_DOI_BEFORE_SUBMIT]` items in [`docs/related_work.md`](../related_work.md), and freezes the exact SHA256 snapshot + publicly timestamped hypothesis (`A11b_v3_sqi` vs. `A10c`) required before unsealing NSRR MESA (`v4.1`–`v4.2`).
- **Research Question / Hypothesis:** Do all headline tables, figures, CIs, non-inferiority checks, interaction tests, and bibliographic references pass zero-ambiguity audit checks for **`IEEE JBHI` / `AHLI CHIL (PMLR)`** submission?
- **Explicit Non-Goals:** **Zero MESA labels loaded or peeked.** MESA unsealing occurs strictly after `v3.4.0` is committed, tagged, and SHA256-sealed.

## 3. Methods & Technical Specification
- **Statistical Precision Upgrade:** Re-run subject-level `N=100` suite (`n_boot >= 5,000`, `n_perm >= 5,000`) incorporating `v3.1`–`v3.3` methods, exact multiplicity handling (Holm-Bonferroni), consistent rounding/CIs across tables & text, and explicit `a priori` NI margin labeling (never "pre-registered" unless externally timestamped).
- **Pre-Registered MESA Protocol Lock:** Generate a timestamped SHA256 lock file registering the exact frozen `v3.4.0` model checkpoints, calibrators, SQI thresholds, and primary MESA hypothesis (`A11b_v3_sqi` vs. `A10c`) prior to `v4.1`/`v4.2`.
- **Citation & Terminology Verification:** Verify all `7` `[VERIFY_DOI_BEFORE_SUBMIT]` references from primary publisher PDFs/CrossRef (zero fabricated DOIs), audit **STROBE + TRIPOD+AI** checklists, and verify zero stray `"ACM CHIL"` or `"CONSORT"` references.
- **Figures, Tables & Snapshot Freeze:** Refresh all 8 PNG/PDF figures and 8 booktabs `.tex` tables (`nan=0, none=0, empty_rows=0`), run visual QA, and freeze `OUTPUT_DIR/releases/v3.4.0/` via `scripts/freeze_release_snapshot.sh v3.4.0`.
- **Compute & Hardware Caps:** CPU-only report stage (`max_workers <= 16`), atomic writes, `pytest tests/` green, `broken_links == 0`.

## 4. What Changed
- **Code Added / Modified:** *Planned:* `src/eval/stats_suite.py`, `src/eval/make_figures.py`, `src/eval/make_latex_tables.py`, regression tests `tests/test_v34_freeze.py`.
- **Schemas & Interfaces:** *Planned:* pre-unseal MESA hypothesis lock manifest (`SHA256` + timestamp).
- **Generated Artifacts:** *Planned:* refreshed `OUTPUT_DIR/figures/`, `OUTPUT_DIR/tables/`, `OUTPUT_DIR/stats/`, immutable `OUTPUT_DIR/releases/v3.4.0/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why freeze `v3.4.0` before touching MESA:** Ensures complete separation between DREAMT development/hardening and MESA external validation, enabling credible zero-post-shift-edit claims in `v4.2`.
- **Why verify DOIs strictly from primary PDFs:** Maintains zero-fabrication integrity (`GEMINI.md` Rule 1).
- **Alternatives Rejected:** Updating DREAMT artifacts opportunistically after seeing MESA results.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| *Open from `v2.5.0`:* `7` `[VERIFY_DOI_BEFORE_SUBMIT]` placeholders in `docs/related_work.md` | Zero-fabrication hold pending primary-PDF CrossRef lookup | Verify each DOI prior to `v3.4.0` freeze | `PENDING` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Gate | `v2.5.0` Baseline | `v3.4.0` Target | Status |
|---|---|---|---|
| `pytest tests/` | `72` passed | `72+` passed (`0` regressions) | `PENDING` |
| Verified DOIs (`related_work.md`) | `0 / 7` resolved | `7 / 7` verified from primary sources | `PENDING` |
| Refreshed 8 figs / 8 `.tex` tables | Visual QA PASS | Visual QA PASS (`v3.1`–`v3.3` integrated) | `PENDING` |
| Frozen snapshot & MESA hypothesis lock | `v2.5.0` (`30` files) | `v3.4.0` + SHA256 lock (`A11b_v3_sqi` vs `A10c`) | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Transparent Caveats Carried Forward:** Any analytical energy estimates lacking physical PPK2 traces remain clearly stamped `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`.
- **Handoff to Version 4 (`v4.1`–`v4.2`):** Frozen `v3.4.0` snapshot and timestamped hypothesis lock formally unlock **NSRR MESA** external validation (`docs/releases/v4.md`).
