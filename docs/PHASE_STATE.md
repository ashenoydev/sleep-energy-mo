# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 1 (`verify_data` — Phase-Aligned DREAMT v2.2.0 Audit, Label Maps & Nested CV Splits)** — COMPLETE (2026-12-29, pending commit)
- Prior: **Phase 0 (Workspace & Scaffold Closeout)** — COMPLETE (2026-12-29, tagged `phase0`)

## Verified Environment (from Phase 0)
- **Venv**: `/data/shenoy_workspace/Syncthing/Code/SleepEnergyMO/.venv/bin/activate` (`Python 3.14.4`, `CUDA: True`)
- **GPU / Caps**: `RTX 4070 SUPER` (`12282 MiB`, VRAM frac `0.85`), `MAX_WORKERS=16` (no `-1`), persistence `Enabled`, sleep targets `masked`
- **Disk free**: `/data` `680G`, `/` `59G` | **`arm-none-eabi-gcc`**: Not installed yet

## Verified Phase 1 Numbers (DREAMT v2.2.0 — 100 Clinical Apnea-Lab Patients)
- **Runtime**: `14.71 s` (`max_workers=16`, `no_silent_imputation=True`, `map_preparation_to_wake=False`)
- **Phase-offset alignment**: `96/100` subjects have non-zero `psg_epoch_offset_samples` (`first_non_p_sample % 1920`); mixed epochs dropped `12,816 → 233` (`97/100` subjects have `0` mixed epochs)
- **Subjects / Epochs**: `n_subjects=100` | `total_raw_epochs=105,957` (aligned 1920 samples/epoch, 64 Hz, 30 s)
- **Stripped / Excluded**: `leading_P=25,705`, `leading_Missing=0`, `interior_P=0`, `interior_Missing=63`, `mixed_epochs=233`
- **Valid nocturnal epochs**: `80,189` (`105,957 - 25,705 - 63 = 80,189`)
- **5-class native totals**: `W=20,144`, `N1=8,836`, `N2=40,092`, `N3=2,704`, `R=8,413`
- **4-class totals**: `Wake=20,144`, `Light(N1+N2)=48,928`, `Deep(N3)=2,704`, `REM=8,413`
- **3-class totals**: `Wake=20,144`, `NREM(N1+N2+N3)=51,632`, `REM=8,413`
- **N3 sparsity**: `51/100` subjects with `N3 > 0`; `33/100` subjects with `N3 > 10` epochs
- **Missing signals**: `0/100` subjects with `NaN`/non-finite samples across `BVP/ACC_X/Y/Z/EDA/TEMP`
- **Demographics (`participant_info.csv`)**: `100` rows, `0` missing columns (`SID, AGE, GENDER, BMI, OAHI, AHI, Mean_SaO2, Arousal Index, MEDICAL_HISTORY, Sleep_Disorders`); `AHI/age/sex` non-null `100/100`
- **Flagged subjects** (EXACTLY the only `3/100` with `n_mixed_epochs > 0` / `uniq_mods=2`; all `0.0%` missing; BVP/EDA/TEMP flatline `0.0%`):
  - `S027`: `offset=1280`, `mixed=120`, `valid=811`, `lead_P=315`, `AHI=8.0`, `F/63`, `SE=45.3%`, `WASO=181m`, `N3=3`, `R=0`, ACC flat `1.8–3.1%`
  - `S048`: `offset=1344`, `mixed=53`, `valid=825`, `lead_P=270`, `AHI=7.0`, `F/45`, `SE=92.2%`, `WASO=14m`, `N3=0`, `R=183`, ACC flat `9.2–20.6%` (`Y=20.6%`)
  - `S077`: `offset=1280`, `mixed=60`, `valid=815`, `lead_P=313`, `AHI=6.0`, `F/57`, `SE=96.7%`, `WASO=13m`, `N3=1`, `R=150`, ACC flat `2.5–19.0%` (`Y=19.0%`)
- **Nested CV Splits**: `5` outer × `3` inner `StratifiedGroupKFold` (`seed=42`, `group=subject_id`, stratify=`ahi_quartile_x_n3` on outer & all 5 inner folds; `5` severe OSA `AHI>=30` per outer test fold; descriptive terciles metadata-only: `SE=[70.34, 85.13]%`, `WASO=[37.0, 80.0]m`)
  - `manifest_sha256`: `e3e7ab41664103dfe26c1268a264553f08228c0fb88691b1ac85e5196ff3e694`
  - `dreamt_cv_splits.json` file SHA256: `6b0000a34da3c40f022a9458e30e523e52df2e7241d941de8e41337e240fc675` (`37,068` bytes)
- **Unit tests**: `pytest tests/test_alignment.py tests/test_leakage.py` → `6 passed in 1.12s`

## Deviations & Notes
- `data_64Hz/` contains an extra `index.html`; audit matches `*_whole_df.csv` cleanly (`100` files).
- `96/100` subjects have non-zero PSG epoch phase offsets; phase-aligned slicing is mandatory for Phase 2 feature extraction.
- `S027`, `S048`, `S077` are the sole 3 subjects with internal PSG epoch-grid discontinuities (`n_unique_transition_mods=2`, `total_mixed_epochs=233`).
- `subjects_with_n3 > 0` is `51/100`; `subjects_with_n3 > 10` is `33/100` (matches ~34/100 prior expectation).
- Project uses `CODE_DIR/.venv/bin/activate`; energy/MCU datasheet constants = `ASSUMPTION`, board power = `PENDING`.

## Key Artifacts
- Code/Configs: `configs/data.yaml`, `docs/label_mapping.md`, `src/audit/{label_maps,dreamt_audit,make_splits}.py`, `main.py`, `tests/{test_alignment,test_leakage}.py`
- Audit outputs: `OUTPUT_DIR/audit/{dreamt_audit_summary.json,dreamt_subject_inventory.csv}`
- Splits: `OUTPUT_DIR/splits/dreamt_cv_splits.json`, `configs/splits/dreamt_split_meta.json`
