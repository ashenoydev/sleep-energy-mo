# TRIPOD+AI & STROBE Checklist (`v3.4` DREAMT Freeze Status)

> **Target Venues:** `IEEE JBHI` / `AHLI CHIL (PMLR)` · **Reporting Standards:** **`STROBE` observational participant-flow** + **`TRIPOD+AI`**.

| Item | Topic | Status | Evidence / Location |
|---|---|---|---|
| 1 | Title / Study Design | Done | *"Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging"* — retrospective observational staging & energy-gated cascade |
| 2 | Source Data | Done | DREAMT v2.2.0 (`100` subj, `80,189` phase-aligned epochs); MESA (`1,429/1,835` EDFs on disk, `0` labels loaded) **`PENDING` (`v4.1/v4.2`)** |
| 3 | Participants / STROBE Flow | Done (DREAMT) / Locked (MESA) | `OUTPUT_DIR/audit/dreamt_subject_inventory.csv`; `N=97` sensitivity (`S027/S048/S077`); MESA STROBE & inclusion-bias plan locked in [`MESA_V4_LOCKED_PROTOCOL.md`](MESA_V4_LOCKED_PROTOCOL.md) |
| 4 | Outcome Definition | Done | 4-class primary (`W/L/D/R`), unified **3-class (`Wake/NREM/REM`)** parity & W/L/D/R F1 across all methods incl. `v3.2`/`v3.3` |
| 5 | Predictors & Causality | Done | `77` causal features (`0 s` lookahead); `v2.3` & `v3.3` non-causal / `OFFLINE_REF` DL upper bounds (`BiGRU_MultiScale_ResNet_Offline`) |
| 6 | Data Splitting / Leakage | Done | Strict 5-fold subject-grouped CV (`6b0000a3...`); nested inner-fold `D_min` audit (`Δ=-0.00631` vs fixed 40); single-wrapper consistency enforced |
| 7 | Model Evaluation & Multiplicity | Done | Subject (`N=100`) as independent unit; exploratory NI mean+median+95% bootstrap CI lower bound vs `-0.02`; Holm-Bonferroni family explicitly declared; formal paired `A11b_v3_sqi` vs `A10c` verdict |
| 8 | Fairness / Equity & Power | Done | Stratified by AHI, sex, age, WASO terciles; `Sex×Method` & `OSA×Method` effect sizes + 95% CIs phrased strictly as *"no statistically significant interaction detected (underpowered for small subgroup effects)"* |
| 9 | Pre-Registration & External Lock | Done (Ready to Commit) | Immutable [`MESA_V4_LOCKED_PROTOCOL.md`](MESA_V4_LOCKED_PROTOCOL.md) defines single primary endpoint (`A11b_v3_sqi` vs `A10c`), `t=0` anchor, Actiwatch rule, and zero post-shift edits |
| 10 | Open Science / Hardware | Partial | All-5-fold (`80,189` ep) Cortex-M4F `soa_int16` (`99.63%` T0 / `99.80%` T2, `355,754±91 B` Fl, `31,506±67 B` SRAM, static worst-case lat `14.96/9.98 ms`); PPK2 **`PENDING`**; MESA **`PENDING` (`v4.1/v4.2`)** |
