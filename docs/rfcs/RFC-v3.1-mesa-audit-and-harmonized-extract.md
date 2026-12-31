# RFC-v3.1: 100% NSRR MESA Overlap Audit, Finger-PPG SQI, and Harmonized 2-Tier Extraction

## 1. Header Metadata
- **RFC ID:** `RFC-v3.1`
- **Version:** `v3.1`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PROPOSED` (blocked on `v2.5.0` freeze + completion of MESA EDF download)
- **Git Tag / Branch:** `branch: feat/v3.1-mesa-audit-extract` (planned)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** DREAMT (`N=100`) is a single apnea-clinic cohort. External validation across **100% of the official NSRR MESA overlap (`1,835` subjects)** is required for clinical generalizability.
- **Current MESA Readiness (from `docs/PROJECT_STATE.md`):** `1,151` EDFs / `1,030` matched of `1,835` official overlap rows; `2,056` NSRR XMLs + `2,159` actigraphy files + overlap CSV ready under `MESA_DIR`.
- **Explicit Non-Goals:** Zero model fitting, threshold tuning, or peeking on MESA during `v3.1` extraction (strictly audit + causal feature extraction).

## 3. Methods & Technical Specification
- **CONSORT Audit (`main.py --stage mesa_audit`):** Verify exact overlap counts, PSG/actigraphy alignment, XML stage mappings (`primary_4class` / `secondary_3class`), and clinical strata (`AHI`, sex, age, fragmentation terciles).
- **Finger-PPG SQI Check:** Characterize cross-device domain shift between DREAMT wrist PPG and MESA finger PPG before extraction.
- **Harmonized 2-Tier Causal Extraction (`main.py --stage mesa_extract`):** Extract Movement + Cardiac strictly causal features matching the frozen `v2.5.0` 2-tier schema (`0 s` lookahead, no silent imputation, atomic write `SCRATCH_DIR -> DATA_DIR`).

## 4. What Changed
- *Planned:* Complete `mesa_audit` & `mesa_extract` implementations, CONSORT CSV, heavy Parquet cache under `DATA_DIR/mesa/` (outside Git).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why 2-tier Movement + Cardiac (`SIMPLIFY_2TIER` from `v2.1`):** Eliminates missing EDA/TEMP modalities in MESA, enabling direct 1-to-1 zero-shot evaluation of the frozen DREAMT `v2.5.0` model.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
*No functional bugs yet (`PROPOSED`).*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | Current Download Status | `v3.1` Target | Status |
|---|---:|---:|---|
| MESA official overlap EDFs matched | `1,030 / 1,835` (`1,151` EDFs) | `1,835 / 1,835` | `IN_PROGRESS` (downloading) |
| NSRR XMLs / Actigraphy files | `2,056` / `2,159` | Ready | `READY` |
| Harmonized 2-tier Parquet cache | — | Atomic + SHA256 | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Sensor Modality Shift:** MESA uses finger PPG vs. DREAMT wrist PPG; document SQI distribution shift transparently.
- **Handoff to `v3.2`:** Clean, hashed 1,835-subject causal Parquet cache ready for locked zero-shot evaluation (`RFC-v3.2`).
