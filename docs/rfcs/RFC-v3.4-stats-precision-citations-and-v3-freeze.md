# RFC-v3.4: Statistical Precision, Citation Verification, Artifact Refresh, and Version 3 Freeze (`v3.4.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v3.4`
- **Version:** `v3.4` (Version 3 Immutable Freeze tag: **`v3.4.0`** — strictly monotonic)
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `IMPLEMENTED (v3.4.0)` (all `v3.1`–`v3.4` DREAMT hardening complete; **Zero MESA labels loaded**)
- **Git Tag / Branch:** `branch: feat/v3.4-v3-report-and-freeze` -> `tag: v3.4.0` (proposed)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Consolidates all Round-2 DREAMT hardening upgrades (`v3.1` 64/25 Hz reconciliation & all-5-fold quantization, `v3.2` SQI-bounded dwell & burst-dropout robustness, `v3.3` DL sanity audit & `BiGRU_MultiScale_ResNet_Offline` reference) into one publication-ready statistical & visual suite (`n_boot=5,000, n_perm=5,000`), resolves verified publisher DOIs in [`docs/related_work.md`](../related_work.md), locks the immutable pre-registration protocol [`docs/MESA_V4_LOCKED_PROTOCOL.md`](../MESA_V4_LOCKED_PROTOCOL.md), and freezes the SHA256 snapshot `OUTPUT_DIR/releases/v3.4.0/`.
- **Research Question / Hypothesis:** Do all headline tables, figures, exploratory non-inferiority bounds, formal paired `A11b_v3_sqi` vs `A10c` verdicts, interaction effect sizes/CIs, and bibliographic references pass zero-ambiguity audit checks for **`IEEE JBHI` / `AHLI CHIL (PMLR)`** submission under **`STROBE` + `TRIPOD+AI`**?
- **Explicit Non-Goals:** **Zero MESA labels loaded or peeked.** MESA currently has `1,429` EDFs on disk vs. `1,835` rows in `mesa-actigraphy-psg-overlap.csv`; unsealing occurs strictly after `v3.4.0` is committed and tagged.

## 3. Methods & Technical Specification
- **Statistical Precision Upgrade (`src/eval/stats_suite.py`, `src/eval/v25_upgrades.py`):**
  - `schema_version: "3.4"`, **`28` methods** on identical `N=100` subjects / `80,189` epochs (`n_boot=5,000`, `n_perm=5,000`, runtime `32.64 s`).
  - Subject (`N=100`) declared as sole independent sampling unit; explicit `multiple_comparisons_declaration` with Holm-Bonferroni step-down FWER control.
  - Exploratory non-inferiority reports **both mean AND median** subject-level paired `Δκ₄` with **95% bootstrap CI lower bounds** against `-0.02`, explicitly labeled *"exploratory on DREAMT (design refined on same 5 folds; nested inner-fold D_min delta = -0.00631); confirmatory lock reserved for MESA v4.2"*.
  - Strict single-wrapper consistency check (`check_single_wrapper_consistency`): `A10c` uses `v3.2` unified wrapper (`0.3191`) in Table 2 / Table 8 and `v3.1` rate-sweep wrapper (`0.3217`) in Table 7 — never mixed within one table.
  - Subgroup `Sex × Method` and `OSA × Method` interaction tests report exact difference-of-differences + 95% bootstrap CI + permutation p-value, phrased strictly as *"no statistically significant interaction detected (underpowered for small subgroup effects)"*.
- **Figures & Tables (`src/eval/make_figures.py`, `src/eval/make_latex_tables.py`):**
  - **8/8 PNG+PDF figures** (`OUTPUT_DIR/figures/`, `empty=0`, Visual QA PASS incl. final Fig 1A/1B polish nudges).
  - **8/8 booktabs `.tex` tables** (`OUTPUT_DIR/tables/`, `0` NaNs across both `journal` & `conference` tracks; Table 3 held `PENDING (v4.1/v4.2 MESA)`).
- **Pre-Registered MESA Lock:** Immutable [`docs/MESA_V4_LOCKED_PROTOCOL.md`](../MESA_V4_LOCKED_PROTOCOL.md) registering the single primary confirmatory endpoint (`A11b_v3_sqi` vs `A10c B=6` on MESA 4-class subject `κ₄`), label-free `t=0` clock anchor, Actiwatch mapping & causal expanding-window warmup (`t < W_init`), zero post-covariate-shift tuning rule, and STROBE participant-flow + inclusion-bias audit.
- **Citation Verification:** Verified DOIs added from CrossRef/PubMed/DBLP/PMLR search (`CAFS`, *Sleep Medicine* 2024, `SleepPPG-Net`, `InsightSleepNet`, `MorpheusNet`, Peretti et al. *iWOAR* 2024 [correctly scoped as HAR FS], `WatchSleepNet` *AHLI CHIL 2025 PMLR Vol. 287 pp. 145–165*, `VPG Adaptive PPG IC` *TBCAS* 2026). Only `DREAMT v2.2.0` PhysioNet DOI remains `[VERIFY_DOI_BEFORE_SUBMIT]` pending direct `physionet.org` landing-page check (`0` fabricated DOIs).

## 4. What Changed
- **Code Added / Modified:** `src/eval/v25_upgrades.py`, `src/eval/stats_suite.py`, `src/eval/make_figures.py`, `src/eval/make_latex_tables.py`.
- **Tests Added:** `tests/test_v34_stats_precision.py` (`+5` tests; total **`96 passed`**).
- **Docs Created / Updated:** `docs/MESA_V4_LOCKED_PROTOCOL.md` (new), `docs/related_work.md`, `docs/limitations.md`, `docs/TRIPOD_AI_CHECKLIST.md`, `docs/rfcs/RFC-v3.4-*.md`, `docs/releases/v3.md`, `docs/rfcs/README.md`, `README.md`, `CHANGELOG.md`, `docs/PROJECT_STATE.md`.
- **Generated Artifacts:** `OUTPUT_DIR/stats/{stats_suite_summary.json,method_metrics_pooled_and_subject.csv}`, `OUTPUT_DIR/figures/fig{1..8}_*.{png,pdf}`, `OUTPUT_DIR/tables/table{1..8}_*.tex`, immutable snapshot `OUTPUT_DIR/releases/v3.4.0/` (`30` files, `manifest.sha256` verified).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why report both mean AND median CI lower bounds for NI:** Exposes honestly that `A11b_v3_sqi` passes `-0.02` NI vs `Full-77` on both mean & median (`p=0.00150`), whereas vs `Static T2` its mean & median 95% CI lower bounds (`-0.02487` / `-0.02191`) dip below `-0.02` (`p=0.06964`). Reporting only `v2.5` median Wilcoxon `p=0.03267` for `v2_dwell` would have obscured its mean CI lower bound (`-0.02387`).
- **Why enforce single-wrapper consistency:** Prevents mixing `A10c` `0.3191` (`v3.2` unified wrapper) with `0.3217` (`v3.1` rate-sweep wrapper) inside the same comparison table.
- **Why freeze `v3.4.0` before touching MESA:** Ensures auditable separation between DREAMT hardening and MESA external validation under Protocol 1 (zero post-shift edits).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `Peretti et al. (iWOAR 2024)` previously framed as sleep staging | Incorrect literature categorization | Corrected to wrist-worn **HAR** energy-aware feature selection (`10.1007/978-3-031-80856-2_3`) | Verified in `docs/related_work.md` & Table 5 |
| `Table 8` draft briefly used subject-mean `53.27 mJ` for `A11b_v2_dwell` | Subject-mean vs pooled confusion | Corrected to exact pooled clean energy `53.37 mJ/ep` from `v32_summary.json` | Verified vs `v32_summary.json["clean_64hz_summaries"]` |
| `Fig 1` smoke run hid `A11b v3 SQI` star & had tight `SleepPPGNet` / `A10b` labels | Read `base_out/stats` CSV instead of `fig_dir.parent/stats`; tight offsets | Read `fig_dir.parent/stats` + `stats_rep` fallback; shifted `SleepPPGNet BVP+ACC` `+12 pt` right in Panel A, `A10b` `(4,-18)` & `A11b v2 dwell` `(-24,-28)` in Panel B | Visual QA PASS on full `OUTPUT_DIR/figures/fig1_hero_pareto.png` |
| `DREAMT v2.2.0` PhysioNet DOI ambiguous across search results | Conflicting strings (`3f7y-2d80` vs `dztc-dv77`) | Retained `[VERIFY_DOI_BEFORE_SUBMIT]` instead of guessing | Zero-fabrication audit PASS |

## 7. Verified Quantitative Results & Delta vs. Prior Version (`v2.5.0` → `v3.4.0`, `n_boot=5,000`)
| Gate / Metric | `v2.5.0` Baseline | `v3.4.0` Verified | Status |
|---|---|---|---|
| `pytest tests/` | `72` passed | **`96` passed** (`0` regressions) | PASS |
| Methods in `stats_suite_summary.json` | `22` (`schema 2.5`) | **`28` (`schema 3.4`)**, Friedman `k=19, χ²=199.49, p=1.27e-32, CD=2.80` | PASS |
| Exploratory NI `A11b_v3_sqi − Full-77` | N/A | mean `+0.00233 [-0.01569, +0.02041]`, med `+0.00904 [-0.01024, +0.02859]`, `p=0.00150` | PASS (exploratory) |
| Exploratory NI `A11b_v3_sqi − Static T2` | N/A | mean `-0.01274 [-0.02487, -0.00008]`, med `-0.00848 [-0.02191, +0.00028]`, `p=0.06964` | HONEST FAIL (vs `-0.02`) |
| Exploratory NI `A11b_v2_dwell − Static T2` | med `p=0.03267` | mean `-0.01213 [-0.02387, -0.00049]`, med `-0.00546 [-0.01907, +0.00440]`, `p=0.03267` | Med PASS / Mean CI FAIL |
| Paired `A11b_v3_sqi − A10c` (`v3.2` unified) | N/A | clean `k4 +0.00432 [-0.00707, +0.01613] p=0.5315`; `mJ/ep -3.651 p=0.0226`; burst-20% `+0.01749 p=0.0058` | HONEST NEAR-TIE (clean) |
| Subgroup interactions (`v3_sqi − T2`) | `v2_dwell` only | `Sex Δ=+0.0044 [-0.0200, +0.0290] p=0.734`; `OSA Δ=-0.0065 [-0.0405, +0.0252] p=0.693` | No interaction detected* |
| Verified citations (`related_work.md`) | `0 / 7` resolved | `8` verified works; **`1` `[VERIFY_DOI_BEFORE_SUBMIT]`** (DREAMT `v2.2.0` PhysioNet) | PASS (0 fabricated) |
| 8 figs / 8 `.tex` tables / snapshot | `v2.5.0` (`30` files) | **`v3.4.0`** (`30` files, `manifest.sha256` OK, 0 NaNs, Visual QA PASS) | PASS |

## 8. Honest Limitations, Negative Results & Handoff
- **Honest Caveats Carried Forward:** (1) All energy/battery numbers remain `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`PPK2 PENDING`, **sleep-recording nights only**); (2) latency values (`14.96/9.98 ms`) are **static worst-case cycle estimates**; (3) `A11b_v3_sqi` shows sharp vulnerability under synthetic `20%` i.i.d. dropout (`CVaR-10%=-0.2248` vs `A10c -0.0812`); (4) nested inner-fold `D_min` underperformed fixed `D_min=40` (`Δ=-0.00631`); (5) `A11b_v3_sqi` misses exploratory `-0.02` NI vs `Static T2` on both mean and median CI lower bounds (`p=0.06964`); (6) subgroup interaction tests are *underpowered for small subgroup effects*; (7) `DREAMT v2.2.0` PhysioNet DOI stays flagged `[VERIFY_DOI_BEFORE_SUBMIT]` pending direct landing-page confirmation.
- **Handoff to Version 4 (`v4.1`–`v4.2`):** Frozen `v3.4.0` snapshot (`OUTPUT_DIR/releases/v3.4.0/`) and committed [`MESA_V4_LOCKED_PROTOCOL.md`](../MESA_V4_LOCKED_PROTOCOL.md) formally unlock **NSRR MESA** external validation (`1,429/1,835` EDFs currently on disk; `0` labels loaded).
