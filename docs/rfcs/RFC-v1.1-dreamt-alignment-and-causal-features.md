# RFC-v1.1: DREAMT v2.2.0 Phase-Offset Alignment, Cohort Audit, and 77 Causal Features

## 1. Header Metadata
- **RFC ID:** `RFC-v1.1`
- **Version:** `v1.1` (retroactive engineering record for legacy `phase1` + feature extraction portion of `phase2`)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase1` (`f250474`), feature extraction finalized at `tag: phase2` (`64dd660`), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-29` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Raw DREAMT v2.2.0 64 Hz recordings begin with variable-length preparation (`P`) segments whose sample counts are not multiples of `1,920` samples (30 s at 64 Hz). Naive fixed-stride epoching misaligned PSG stage boundaries, creating `12,816` mixed-stage epochs and corrupting ground-truth labels. Additionally, wrist physiological feature extraction must be strictly causal (`0 s` lookahead) to remain deployable on a real-time wearable MCU.
- **Research Question / Hypothesis:** Can exact per-subject PSG epoch-grid alignment eliminate boundary mixing without discarding valid sleep data, and can a 77-feature causal multi-scale library be extracted across 13 shared DSP nodes with low missingness?
- **Explicit Non-Goals:** No classifier training (`v1.2`), no energy DAG optimization (`v1.3`), and no MESA cohort processing (`v3.1`).

## 3. Methods & Technical Specification
- **Phase-Offset Alignment:** For each subject CSV (`N=100`, 64 Hz, `1,920` samples/epoch), locate `first_non_p_sample` and compute `psg_epoch_offset_samples = first_non_p_sample % 1920`. Drop leading `P` and interior `P`/`Missing` epochs cleanly; never map `P` or `Missing` to `Wake`.
- **Label Maps (`src/audit/label_maps.py`):** Strict `primary_4class` (`Wake`, `Light [N1+N2]`, `Deep [N3]`, `REM`), `secondary_3class` (`Wake`, `NREM`, `REM`), and `5class` diagnostics.
- **Frozen Nested CV Splits (`src/audit/make_splits.py`):** Subject-grouped `5×3` StratifiedGroupKFold (`outer_folds=5`, `inner_folds=3`), SHA256 fingerprint `6b0000a3...`, strictly zero subject overlap between train and test.
- **77 Strictly Causal Features (`src/features/registry.py`, `extract_dreamt.py`):** Extracted across 13 shared sensor/DSP nodes (`ACC`, `BVP/PPG`, `EDA`, `TEMP`, `IBI/HRV`, plus causal multi-epoch rolling statistics), using continuous `sosfilt` from sample 0 and a 5-min sliding IBI buffer (`0 s` lookahead; verified causal invariance at `atol=1e-12`).
- **Compute & I/O:** Local CPU (`max_workers <= 16`), full 100-subject extraction in `65.4 s`, atomic Parquet write (`SCRATCH_DIR -> DATA_DIR`).

## 4. What Changed
- **Modules:** `src/audit/label_maps.py`, `src/audit/dreamt_audit.py`, `src/audit/make_splits.py`, `src/features/registry.py`, `src/features/extract_dreamt.py`.
- **Tests:** Causality invariance (`atol=1e-12`), split disjointness, and label-map assertions in `tests/`.
- **Artifacts:** `OUTPUT_DIR/audit/dreamt_subject_inventory.csv` (`100` rows), `OUTPUT_DIR/splits/`, `OUTPUT_DIR/features/`, heavy Parquet feature tables under `DATA_DIR/features/`.
- **Docs:** `docs/README_PHASE1.md`, `docs/label_mapping.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why per-subject offset alignment over naive `0, 1920, 3840, ...` slicing:** Eliminates boundary jitter across 30 s PSG epochs (`97/100` subjects achieve `0` mixed epochs).
- **Why continuous `sosfilt` from sample 0 over per-epoch zero-phase `filtfilt`:** `filtfilt` introduces future-sample leakage and edge transients at every 30 s boundary; causal `sosfilt` preserves exact streaming semantics.
- **Why flag `S027, S048, S077` instead of silently deleting them:** Retaining all `N=100` subjects preserves full benchmark comparability while enabling the explicit `N=97` vs. `N=100` sensitivity audit in `v1.6`.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `12,816` mixed-stage 30 s epochs under naive fixed-grid slicing | Variable-length leading `P` segments shifted PSG grid off `1,920`-sample boundaries | Added `first_non_p_sample` & `psg_epoch_offset_samples` alignment; dropped `P`/interior `Missing` epochs | `mixed_epochs`: **`12,816 -> 233`** (`97/100` subjects = `0` mixed) |
| 3 subjects (`S027`, `S048`, `S077`) showed residual mixed epochs | Upstream offset discontinuities mid-recording in source DREAMT CSVs | Flagged explicitly in `dreamt_subject_inventory.csv` for downstream `N=97` sensitivity check | Verified in `v1.6` (`stats_suite_summary.json`: `<0.001` κ₄ shift for LightGBM/cascade) |
| PPG Sample Entropy (SampEn) NaN rate of `37.67%` | Overly strict tolerance/short-window handling on low-amplitude/artifacted segments | Corrected causal SampEn computation/guard handling in feature extractor | SampEn NaN rate cut from **`37.67% -> 0.600%`**; overall feature missingness `0.250%` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | Naive / Unaligned | `v1.1` (`phase1` + Causal Features) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Subjects (Sex) | `100` (`55F / 45M`) | `100` (`55F / 45M`, `49/100` zero-N3) | Aligned | `OUTPUT_DIR/audit/dreamt_subject_inventory.csv` |
| Phase-aligned valid epochs | Unaligned | **`80,189`** (30 s @ 64 Hz) | Exact grid | `docs/releases/v1.md` / `v1.0.0` |
| Mixed-stage epochs | `12,816` | **`233`** (`97/100` subjects = `0`) | **`-98.2%`** | `CHANGELOG.md` / `dreamt_subject_inventory.csv` |
| Overall feature missingness | — | **`0.250%`** | Verified | `CHANGELOG.md` |
| PPG SampEn NaN rate | `37.67%` | **`0.600%`** | **`-37.07 pp`** | `CHANGELOG.md` |
| Causal features / DSP nodes | — | **`77`** features / **`13`** shared nodes | `atol=1e-12` | `src/features/registry.py` |
| Extraction runtime (`N=100`) | — | **`65.4 s`** | Local CPU | `CHANGELOG.md` |

## 8. Honest Limitations, Negative Results & Handoff
- **Cohort Imbalance:** DREAMT is a single apnea-clinic population (`N=100`) where `49/100` subjects have zero `N3` (Deep) epochs, depressing subject-level Deep-stage F1 and motivating macro-F1 + pooled κ₄ reporting alongside `N=97` sensitivity.
- **Upstream Discontinuities:** `S027`, `S048`, and `S077` retain mid-night offset discontinuities from upstream source files.
- **Handoff to `v1.2`:** Clean phase-aligned `80,189`-epoch dataset, frozen `5×3` SGKF splits (`6b0000a3...`), and `77` strictly causal features ready for baseline LightGBM + causal HMM evaluation.
