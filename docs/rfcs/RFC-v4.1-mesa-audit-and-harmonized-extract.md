# RFC-v4.1: 100% NSRR MESA Overlap Audit, Finger-PPG SQI, and Harmonized 2-Tier Extraction

## 1. Header Metadata
- **RFC ID:** `RFC-v4.1` (migrated from `RFC-v3.1` after inserting Version 3 DREAMT hardening)
- **Version:** `v4.1`
- **Parent Major Rollup:** [`docs/releases/v4.md`](../releases/v4.md)
- **Status:** `PLANNED` (blocked on `v3.4.0` freeze + completion of MESA EDF download)
- **Git Tag / Branch:** `branch: feat/v4.1-mesa-audit-extract` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** DREAMT (`N=100`) is a single apnea-clinic discovery cohort. External validation across **100% of the official NSRR MESA overlap (`1,835` subjects)** is required for clinical and cross-device generalizability across target venues (**`IEEE JBHI` / `AHLI CHIL (PMLR)`**).
- **Current MESA Readiness (from `docs/PROJECT_STATE.md`):** `1,237` EDFs on disk vs. `1,835` rows in `mesa-actigraphy-psg-overlap.csv` (`0` labels loaded); NSRR XMLs + actigraphy files ready under `MESA_DIR`.
- **Research Question / Hypothesis:** Can we produce a strictly leakage-free, timing-barrier-audited, harmonized 2-tier causal feature cache across MESA without touching PSG stage labels during alignment or normalization?
- **Explicit Non-Goals:** Zero model fitting, threshold tuning, hyperparameter selection, or label peeking on MESA during `v4.1` extraction (strictly audit + causal feature extraction).

## 3. Methods & Technical Specification
- **STROBE Observational Participant-Flow Audit (`main.py --stage mesa_audit`):** Track exact eligibility, overlap matching (`1,835` target), missingness, signal-quality exclusions, and clinical strata (`AHI`, sex, age, fragmentation terciles) using **STROBE participant-flow** reporting (replacing RCT-oriented CONSORT terminology).
- **Inclusion-Bias Audit:** Compare retained vs. excluded MESA subjects across age, sex, race/ethnicity, BMI, and AHI strata to quantify selection bias introduced by signal-quality or overlap exclusions.
- **Hard XML Timing-vs.-Label Barrier:** Physically separate PSG XML timing extraction (`t=0` anchor, recording duration, epoch boundaries) from stage-label extraction (`primary_4class` / `secondary_3class`) via independent parsers and SHA256 verification before any feature computation.
- **Pre-Defined `t=0` Clock Anchor:** Lock alignment to the official NSRR overlap clock anchor rule before loading any stage annotations; disallow post-hoc lag searches against labels.
- **Actiwatch Count & Night-Start Normalization Audit:** Audit Actiwatch activity-count scale, epoch binning, clipping, wear/off-wrist markers, and night-start normalization relative to DREAMT accelerometry strictly using unlabeled signal statistics.
- **Finger-PPG SQI Check:** Characterize cross-device domain shift between DREAMT wrist PPG and MESA finger PPG prior to extraction.
- **Harmonized 2-Tier Causal Extraction (`main.py --stage mesa_extract`):** Extract Movement + Cardiac strictly causal features matching the frozen `v3.4.0` `SIMPLIFY_2TIER` schema (`0 s` lookahead, no silent imputation, atomic write `SCRATCH_DIR -> DATA_DIR`).
- **Compute & Hardware Caps:** `max_workers <= 16`, atomic staging (`SCRATCH_DIR -> DATA_DIR`), zero secrets/credentials in logs.

## 4. What Changed
- **Code Added / Modified:** *Planned:* complete `mesa_audit` & `mesa_extract` implementations, STROBE participant-flow CSV, inclusion-bias table, XML barrier assertions, and `tests/test_mesa_barrier.py`.
- **Schemas & Interfaces:** Hard timing-only vs. label-only XML reader interfaces; SHA256-sealed feature Parquet manifest.
- **Generated Artifacts:** *Planned:* heavy Parquet cache under `DATA_DIR/mesa/` (outside Git) and light STROBE/SQI summaries under `OUTPUT_DIR/mesa/`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why 2-tier Movement + Cardiac (`SIMPLIFY_2TIER` from `v2.1`):** Eliminates missing EDA/TEMP modalities in MESA, enabling direct 1-to-1 zero-shot evaluation of the frozen DREAMT `v3.4.0` model.
- **Why STROBE participant-flow (not CONSORT):** MESA is an observational cohort study rather than a randomized controlled trial; STROBE + TRIPOD+AI matches clinical epidemiology standards.
- **Why hard XML timing-vs.-label barrier:** Guarantees mathematically that alignment, `t=0` anchoring, and Actiwatch normalization cannot leak stage labels.
- **Alternatives Rejected:** Post-hoc cross-correlation lag tuning against sleep stages (data leakage); silent imputation of missing finger-PPG segments.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Legacy RFC used `CONSORT` terminology and `v2.5.0` input | Pre-Round-2 plan lacked Version 3 hardening and observational-reporting update | Migrated to `RFC-v4.1`, switched to `STROBE participant-flow`, locked `v3.4.0` input & XML barrier | Relative link check & doc review |

*No functional runtime bugs yet (`PLANNED`); barrier regression tests will be added during `v4.1` implementation.*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | Current Pre-Flight Status | `v4.1` Target | Status |
|---|---|---|---|
| MESA EDFs on disk vs. overlap CSV | `1,237` EDFs on disk / `1,835` overlap rows (`0` labels loaded) | `1,835 / 1,835` audited | `PENDING` (held for `v4.1`) |
| STROBE participant-flow & inclusion-bias audit | — | Complete CSV + strata tests | `PENDING` |
| XML timing-vs.-label barrier verification | — | Unit-tested zero-leakage split | `PENDING` |
| Harmonized 2-tier Parquet cache | — | Atomic + SHA256 | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Sensor Modality Shift:** MESA uses finger PPG and wrist Actiwatch counts vs. DREAMT wrist PPG and raw 64 Hz accelerometry; document SQI and normalization shifts transparently.
- **Preconditions & Handoff to `v4.2`:** Requires frozen **`v3.4.0`** snapshot (`RFC-v3.4`) and publicly timestamped primary hypothesis (`A11b_v3_sqi` vs. `A10c`) before unsealing MESA labels in `v4.2` (`RFC-v4.2`).
