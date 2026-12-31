# RFC-v1.6: Subject-Level Statistical Suite, Clinical Equity Audits, 8 Figures, and 8 LaTeX Tables

## 1. Header Metadata
- **RFC ID:** `RFC-v1.6`
- **Version:** `v1.6` (retroactive engineering record for legacy `phase6` + `v1.0.0` immutable snapshot)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase6` (`28a5c81`), snapshot frozen at `tag: v1.0.0` (`dd98126`) / `main`
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Epoch-pooled metrics alone treat correlated epochs from the same night as independent samples. Journal-grade evaluation requires subject-level (`N=100`) omnibus and pairwise inference, pre-registered non-inferiority/equivalence margins, clinical equity & OSA battery audits, `N=97` vs. `N=100` discontinuity sensitivity, publication-ready Okabe-Ito figures, and clean booktabs LaTeX tables.
- **Research Question / Hypothesis:** Do the energy-accuracy trade-offs of `static_tier2`, `A10c`, and `A11b` hold under strict subject-level inference (`n_boot = 5,000`), and do any figures/tables silently drop data due to schema mismatches?
- **Explicit Non-Goals:** No new model training, no `v2.1` cascade upgrades, and no MESA external validation.

## 3. Methods & Technical Specification
- **Subject-Level Statistical Engine (`src/eval/stats_suite.py`):**
  - `n_boot = 5,000` subject-level bootstrap CIs across all 11 methods (`N=100`).
  - Friedman omnibus test + Nemenyi critical difference (`CD = 1.5098`, `α = 0.05`).
  - Holm-Bonferroni corrected pairwise Wilcoxon signed-rank tests.
  - Pre-registered Non-Inferiority (`δ = -0.02` subj κ₄) & TST TOST equivalence (`±5.0 min`).
  - Clinical agreement (`ICC(2,1)`, Bland-Altman bias & LoA for TST/SE/SOL/WASO).
  - Equity & OSA battery audit (AHI bins, sex, age, WASO terciles, Spearman AHI vs. `A11b` PPG duty).
  - `N=97` vs. `N=100` sensitivity excluding offset-discontinuity subjects (`S027`, `S048`, `S077`).
- **Publication Visualization & Tables (`src/eval/make_figures.py`, `make_latex_tables.py`):**
  - 8 Okabe-Ito 300-DPI PNG + vector PDF figures with automated non-empty plot assertions.
  - 8 booktabs LaTeX tables (`journal` and `conference` tracks) audited for `nan=0, none=0, empty_rows=0`.
- **Immutable Release Snapshot:** `scripts/freeze_release_snapshot.sh v1.0.0` archived `30` files (`3.2 MB`, `manifest.sha256`) at `OUTPUT_DIR/releases/v1.0.0/`.

## 4. What Changed
- **Modules:** `src/eval/stats_suite.py`, `src/eval/make_figures.py`, `src/eval/make_latex_tables.py`, `scripts/freeze_release_snapshot.sh`.
- **Artifacts:** `OUTPUT_DIR/stats/stats_suite_summary.json`, `OUTPUT_DIR/stats/method_metrics_pooled_and_subject.csv`, `OUTPUT_DIR/figures/fig1..fig8.{png,pdf}`, `OUTPUT_DIR/tables/table1..table8.tex`, `OUTPUT_DIR/releases/v1.0.0/`.
- **Compliance Docs:** `docs/TRIPOD_AI_CHECKLIST.md`, `docs/SAQC_TO_JOURNAL_DELTA.md`, `docs/hardware_eval.md`, `docs/limitations.md`, `docs/related_work.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why subject-level bootstrap/Friedman over epoch-level tests:** Nights contain ~800 correlated 30 s epochs; treating epochs as i.i.d. severely inflates significance.
- **Why automated non-empty plot assertions:** Visual QA caught silent blank subplots caused by JSON/CSV key mismatches; assertions guarantee no future figure regeneration silently drops data layers.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Blank panels / missing scatter layers in **Figs 1, 5A, 6B, 7, and 8C** during visual QA | JSON/CSV key-name mismatches in `src/eval/make_figures.py` silently fell through to empty arrays | Fixed key lookups across all 5 figure panels in `src/eval/make_figures.py` (`28a5c81`) | Added **non-empty plot assertions** across all 8 figures + visual inspection |
| Potential `NaN`/`None`/empty rows in generated `.tex` tables | Missing cells for pending MESA or optional fields | Audited and normalized table formatting in `make_latex_tables.py` | Verified **`nan=0, none=0, empty_rows=0`** across all 8 `.tex` tables |
| Proposition-2 audit resampled 400 rows instead of 100 subject clusters | 4 cal modes × 100 subjects treated as independent rows | Added explicit `proposition_2_clustered_audit` note flagging subject clustering & missing `a11d_entropy_uncal` | Documented transparently in `stats_suite_summary.json` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Statistical Test (`N=100`, `n_boot=5,000`) | Value | Interpretation | Source Artifact |
|---|---:|---|---|
| Friedman κ₄ (11 methods) | `χ² = 93.20`, **`p = 1.24e-15`** | Significant (`CD = 1.5098`) | `stats_suite_summary.json` |
| Friedman MF1 (11 methods) | `χ² = 172.24`, **`p = 9.51e-32`** | Significant (`CD = 1.5098`) | `stats_suite_summary.json` |
| `A11b` vs `Full-77` NI (`δ=-0.02`) / TST TOST (`±5m`) | `p_NI = 0.0236` / `p_TOST = 0.0296` | NI FAIL (95% CI `-0.0216..0.0155`) / **TOST PASS** | `stats_suite_summary.json` |
| `A11b` vs `static_tier2` NI / TST TOST | `p_NI = 0.5192` / `p_TOST = 0.0035` | NI FAIL / **TOST PASS** | `stats_suite_summary.json` |
| `static_tier2` vs `SleepPPGNet_BVP_ACC` (Holm) | **`p_holm = 0.0105`** | LightGBM beats DGX raw PPG+ACC | `docs/PROJECT_STATE.md` |
| OSA AHI vs. `A11b` PPG duty (Spearman) | **`r = -0.2260`, `p = 0.0238`** | Higher OSA severity → lower PPG duty | `stats_suite_summary.json` |
| `WASO` fragmentation tercile vs `A11b` duty | Kruskal **`p = 0.0273`** (`73.5% → 65.2%`) | Adaptive duty tracks fragmentation | `stats_suite_summary.json` |
| Sex vs `A11b` duty (`55F / 45M`) | Kruskal `p = 0.9641` (`68.7%` vs `68.5%`) | Equitable PPG duty across sex | `stats_suite_summary.json` |
| `N=97` vs `N=100` sensitivity (`Δκ₄`) | `Full-77 +0.00025`, `T2 +0.00085`, `A11b +0.00083` | Negligible `<0.001` shift (DL `+0.003..0.005`) | `stats_suite_summary.json` |

## 8. Honest Limitations, Negative Results & Handoff
- **Non-Inferiority `δ = -0.02` Margin Not Passed by `v1.0.0` `A11b`:** While TST TOST (`±5.0 m`) passed across comparisons, the lower CI bound of `A11b - Full-77` (`-0.02158`) barely missed `-0.02` — directly motivating the `v2.1` cold-start mitigation upgrade.
- **Unpaired `a11d_entropy_uncal` in `v1.0.0`:** Export of per-subject uncalibrated `A11d` columns remains an open caveat in `proposition_2_clustered_audit`.
- **Handoff to Version 2 (`v2.1`):** Frozen `v1.0.0` (`OUTPUT_DIR/releases/v1.0.0/`) anchors all subsequent `v2.x` upgrades before touching MESA (`v3.x`).
