# TRIPOD+AI Checklist (DREAMT Phase 6 Status)

| Item | Topic | Status | Evidence / Location |
|---|---|---|---|
| 1 | Title / Study Design | Done | Retrospective diagnostic/prognostic staging & energy-gated cascade |
| 2 | Source Data | Done | DREAMT v2.2.0 (`100` subj, `80,189` phase-aligned epochs); MESA `PENDING (Phases 7-8)` |
| 3 | Participants / Eligibility | Done | `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`; `N=97` sensitivity (`S027/S048/S077`) |
| 4 | Outcome Definition | Done | 4-class primary (`Wake/Light/Deep/REM`), 3-class & 5-class secondary |
| 5 | Predictors & Causality | Done | `77` causal features (`0 s` lookahead) + `A12` non-causal reference |
| 6 | Data Splitting / Leakage | Done | Strict 5-fold subject-grouped CV (`6b0000a3...`); scalers/calibrators/thresholds fitted on train only |
| 7 | Model Evaluation | Done | Pooled + per-subject (`N=100`) Mean±SD & Median [IQR], calibration ECE/Brier, ICC(2,1), Bland-Altman |
| 8 | Fairness / Equity | Done | Stratified by AHI (`<5/5-15/15-30/>=30`), sex, age, WASO fragmentation terciles |
| 9 | Open Science / Hardware | Partial | Pure-C Cortex-M4F export verified; PPK2 traces `PENDING`; MESA external validation `PENDING` |
