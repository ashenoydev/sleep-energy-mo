# TRIPOD+AI Checklist (`v2.5` DREAMT Freeze Status)

| Item | Topic | Status | Evidence / Location |
|---|---|---|---|
| 1 | Title / Study Design | Done | *"Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging"* — retrospective staging & energy-gated cascade |
| 2 | Source Data | Done | DREAMT v2.2.0 (`100` subj, `80,189` phase-aligned epochs); MESA (`1,237/1,835` EDFs on disk, labels untouched) **`PENDING` (`v3.1/v3.2`)** |
| 3 | Participants / Eligibility | Done | `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`; `N=97` sensitivity (`S027/S048/S077`) |
| 4 | Outcome Definition | Done | 4-class primary (`W/L/D/R`), unified **3-class (`Wake/NREM/REM`)** parity across all methods, 5-class secondary |
| 5 | Predictors & Causality | Done | `77` causal features (`0 s` lookahead) + `v2.3` non-causal SleepPPG-Net upper bound |
| 6 | Data Splitting / Leakage | Done | Strict 5-fold subject-grouped CV (`6b0000a3...`); scalers, calibrators, thresholds, and **training-mean endpoint baseline** fitted on train only |
| 7 | Model Evaluation | Done | Pooled + per-subject (`N=100`) Mean±SD & Median [IQR], apples-to-apples per-stage F1, probabilistic vs. hard-label sleep-trend endpoints, ECE/Brier, ICC(2,1), Bland-Altman, a priori `-0.02` NI margin |
| 8 | Fairness / Equity | Done | Stratified by AHI, sex, age, WASO terciles; formal **`Sex×Method` & `OSA×Method` interaction tests** + **subgroup ECE** |
| 9 | Open Science / Hardware | Partial | 2-tier Cortex-M4F `soa_int16` (`355,876 B` Fl, `31,574 B` complete SRAM, `14.96/9.98 ms` lat); PPK2 traces **`PENDING`**; MESA **`PENDING` (`v3.1/v3.2`)** |
