# Phase 1 — DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits (`verify_data`)

Status: **COMPLETE** (tagged `phase1`, commit `f250474`)

## Overview
Phase 1 implements leak-free auditing, demographic/OSA metadata extraction, explicit multi-granularity label maps, PSG epoch phase-offset alignment, and deterministic nested subject-grouped cross-validation splits for **DREAMT v2.2.0** (100 clinical apnea-lab patients, 64 Hz, 30 s epochs = 1,920 samples/epoch, ACC in `1/64 g`).

No feature extraction or model training occurs in Phase 1.

## Key Files
| File | Purpose |
|---|---|
| `configs/data.yaml` | Dataset settings, P-stripping policy, signal-health bounds, equity bins (`AHI`/`age`), flagged subjects, nested CV settings, and 3/4/5-class label maps |
| `docs/label_mapping.md` | Canonical sleep stage token policy and mapping tables |
| `src/audit/label_maps.py` | `primary_4class`, `secondary_3class`, `secondary_5class` encoders; strictly rejects `P`, `Missing`, `NaN`, and unknown tokens |
| `src/audit/dreamt_audit.py` | Auto-detects `data_64Hz/*_whole_df.csv`, parses `participant_info.csv`, aligns 30 s epochs to per-subject PSG phase offset, strips contiguous leading `P`/`Missing` while preserving nocturnal `W`, computes PSG summary metrics and raw signal health (no silent imputation), saves outputs atomically via `SCRATCH_DIR` |
| `src/audit/make_splits.py` | Deterministic Outer 5-Fold × Inner 3-Fold `StratifiedGroupKFold` grouped by `subject_id` and stratified by `ahi_quartile_x_n3` (with SE/N3 fallbacks) |
| `main.py` | CLI entrypoint wired with `--stage verify_data` and `--subjects` (for smoke tests) |
| `tests/test_alignment.py` | Tests 30 s alignment, non-zero phase offset (`704` samples), contiguous `P`-stripping, 3/4/5-class maps, demographics, and no silent zero-imputation |
| `tests/test_leakage.py` | Tests zero subject overlap across outer/inner folds, inner containment inside parent outer train fold, determinism, and fallback stratification |

## PSG Epoch Phase-Offset Discovery
Sample index `0` in DREAMT v2.2.0 is **not** aligned to 30 s PSG epoch boundaries for `96/100` subjects. Aligning strictly to `psg_epoch_offset_samples = first_non_p_sample % 1920` (fallback: mode of stage-change indices mod `1920`):
- Reduced mixed-stage epochs from **`12,816` → `233`**.
- **97/100** subjects now have **`0` mixed epochs** (`n_unique_transition_mods == 1`).
- The **sole 3 subjects** with `n_mixed_epochs > 0` (`n_unique_transition_mods == 2`) are the pre-flagged subjects: `S027` (`120`), `S048` (`53`), and `S077` (`60`).

## Verified Full-Cohort Results (`14.71 s`, `max_workers=16`)
- **Cohort**: `100` clinical apnea-lab patients (`participant_info.csv`: `100` rows, `0` missing expected columns; `AHI`, `age`, `sex` non-null `100/100`)
- **Epochs**: `raw=105,957` | `leading_P_dropped=25,705` | `leading_Missing=0` | `interior_P=0` | `interior_Missing=63` | **`valid=80,189`**
- **5-class native totals**: `W=20,144` | `N1=8,836` | `N2=40,092` | `N3=2,704` | `R=8,413`
- **4-class totals**: `Wake=20,144` | `Light(N1+N2)=48,928` | `Deep(N3)=2,704` | `REM=8,413`
- **3-class totals**: `Wake=20,144` | `NREM(N1+N2+N3)=51,632` | `REM=8,413`
- **N3 sparsity**: `51/100` subjects with `N3 > 0`; `33/100` subjects with `N3 > 10` epochs
- **Missing signals**: `0/100` subjects with `NaN`/non-finite samples across `BVP`, `ACC_X/Y/Z`, `EDA`, `TEMP`

### Flagged Subject Audits
All 3 have `0.0%` missingness across all channels and `0.0%` flatline on `BVP`, `EDA`, and `TEMP`:
| Subject | Offset | Mixed | Valid | Lead `P` | AHI | Sex/Age | SE% | WASO (min) | N3 | R | ACC Flatline |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `S027` | `1280` | `120` | `811` | `315` | `8.0` | `F/63` | `45.3%` | `181.0` | `3` | `0` | `1.8–3.1%` |
| `S048` | `1344` | `53` | `825` | `270` | `7.0` | `F/45` | `92.2%` | `14.0` | `0` | `183` | `9.2–20.6%` |
| `S077` | `1280` | `60` | `815` | `313` | `6.0` | `F/57` | `96.7%` | `13.0` | `1` | `150` | `2.5–19.0%` |

## Nested CV Splits
- **Method**: `StratifiedGroupKFold` (`outer_folds=5`, `inner_folds=3`, `seed=42`, `group=subject_id`)
- **Stratification**: `ahi_quartile_x_n3` on outer and all 5 inner folds (`5` severe OSA `AHI >= 30` per outer test fold)
- **Descriptive terciles (metadata only — recompute inside training folds during modeling)**: `SE=[70.335, 85.13]%`, `WASO=[37.0, 80.0] min`
- **`manifest_sha256`**: `e3e7ab41664103dfe26c1268a264553f08228c0fb88691b1ac85e5196ff3e694`
- **File SHA256 (`dreamt_cv_splits.json`, `37,068` bytes)**: `6b0000a34da3c40f022a9458e30e523e52df2e7241d941de8e41337e240fc675`

## Outputs
- `OUTPUT_DIR/audit/dreamt_audit_summary.json`
- `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`
- `OUTPUT_DIR/splits/dreamt_cv_splits.json`
- `configs/splits/dreamt_split_meta.json` (tracked in Git)

## How to Run & Verify
```bash
# Unit tests (6 passed in 1.12s)
pytest tests/test_alignment.py tests/test_leakage.py -v

# Fast smoke test (2 subjects, writes only to OUTPUT_DIR/smoke_test/)
python3 main.py --stage verify_data --config configs/data.yaml --smoke-test --subjects 2

# Full 100-subject audit & split generation (run inside tmux with activate_ai)
python3 main.py --stage verify_data --config configs/data.yaml
```

## Note on Extra File
`DREAMT_DIR/data_64Hz/` includes a stray `index.html` alongside the `100` `*_whole_df.csv` files; `discover_dreamt_files()` matches `*_whole_df.csv` explicitly.
