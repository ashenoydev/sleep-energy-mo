# SleepEnergyMO — Phase State

## Last Completed Phase
- **Phase 4B (Diagnostics, Robustness, Provenance & ARM Cortex-M4F C Export)** — COMPLETE (2026-12-31, pending commit)
- Prior: **Phase 4A (`cascade`, `1,773s`)** | **Phase 3B (`optimize`, `23.05h`)** | **Phase 3A (`energy`, 77/13)** | **Phase 2 (`features`, 100 subj / 80,189 ep / 77 causal)** | **Phase 1 (`6b0000a3...`)**

## Verified Phase 1–4A Anchor
- **Env / Cohort**: `CODE_DIR/.venv` (`Py 3.14.4`, `sklearn 1.10.0`, `MAX_WORKERS=16`), `100` subj, `80,189` ep, `77` causal feat, `5×3` SGKF (`6b0000a3...`).
- **Phase 2 Full-77**: `A4_lgbm_natural_cal` PE κ₄=`0.3181` (TST=`46.34m`), HMM(0s) κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07m`.
- **Phase 3A/3B**: `acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep` (`ASSUMPTION`; PPK2=`PENDING`); `nsga2` κ₄=`0.2820`.
- **Phase 4A 5-Fold Cascade** (`15/15` `temperature_scaling`, `15/15` ckpts in `DATA_DIR/checkpoints/cascade_tiers/`, `E_warmup=38.70 mJ`):
  - `static_tier0` (`0.37 mJ/ep`): HMM κ₄=`0.2787` | `static_tier1` (`2.05 mJ/ep`): HMM κ₄=`0.2758` | `static_tier2` (`80.29 mJ/ep`): HMM κ₄=`0.3376`, MF1=`0.4492`.
  - `A10c_time_of_night_b6` (`51.69 mJ/ep`, `63.3%` T2): HMM κ₄=`0.3189`, MF1=`0.4402`, TST=`46.3m`.
  - `A11b_entropy_cal_sqi` (`55.37 mJ/ep`, `T0/1/2=4.8/27.8/67.4%`, `12.36` wu/night): HMM κ₄=`0.3157`, MF1=`0.4299`, TST=`44.4m`.
  - `A11c_voi_utility` (`77.78 mJ/ep`, `96.6%` T2): HMM κ₄=`0.3392` | `A11d_entropy_uncal` (`57.27 mJ/ep`, `70.0%` T2): HMM κ₄=`0.3157`.

## Verified Phase 4B Diagnostics (`OUTPUT_DIR/cascade/`, 100 subj / 80,189 ep)
- **Calibration (pooled OOF pre→post)**:
  - **T0**: ECE `0.0637→0.0602`, MCE `0.1761→0.1038`, Brier `0.4907→0.4858`.
  - **T1**: ECE `0.0785→0.0530`, MCE `0.1467→0.1097`, Brier `0.4959→0.4883`.
  - **T2**: ECE `0.0609→0.0409`, MCE `0.2856→0.0689`, Brier `0.4621→0.4582`.
- **Stage-Conditioned Routing (`T2%`)**:
  - `A11b`: overall `T0/1/2=4.81/27.75/67.44%` | W=`45.9%`, L=`72.5%`, D=`76.3%`, **REM=`86.5%`** | trans=`69.2%` vs ss=`67.1%`.
  - `A10c`: overall `T0/1/2=0.00/33.32/66.68%` | W=`63.8%`, L=`67.6%`, D=`64.6%`, REM=`69.1%` | trans=`67.7%` vs ss=`66.5%`.
- **Buffer-Fill Tax Audit** (`1..10` ep cold-start vs `>10` ep steady-state):
  - `A11b`: **`12.36` wu/night** (`478.33 mJ/night`, `0.5965 mJ/ep`) | **`21.43%`** of T2 in buf (`PE κ₄=0.1691`, `HMM=0.1772`) vs `78.46%` ss (`PE=0.1838`, `HMM=0.2110`).
  - `A10c`: **`1.81` wu/night** (`70.05 mJ/night`, `0.0874 mJ/ep`) | **`3.39%`** of T2 in buf (`PE=0.4592`, `HMM=0.4374`) vs `96.62%` ss (`PE=0.2973`, `HMM=0.2997`).
- **Tier Failure Audit (`A11b` routed / static)**:
  - `A11b` T0 (`4.81%`): acc=`0.8588`, κ₄=`0.3480`, top=`Light→Wake` (`434`), SQI fail=`0.60%`.
  - `A11b` T1 (`27.75%`): acc=`0.6553`, κ₄=`0.3107`, top=`Wake→Light` (`3,258`), SQI fail=`2.41%`.
  - `A11b` T2 (`67.44%`): acc=`0.6589`, κ₄=`0.1809`, top=`Wake→Light` (`6,481`), SQI fail=`0.11%`.
  - Static T0/T1/T2 top error: `Wake→Light` (`10,272` / `10,319` / `9,623`); κ₄=`0.2780` / `0.2730` / `0.3312`.
- **Proposition 2 (ECE vs Regret, 5,000-rep bootstrap)**:
  - Subject-level (`n=400`): Spearman **`r=+0.1188`**, `p=0.0174`, 95% CI **`[+0.0201, +0.2122]`**.
  - Grid-level (`n=80`, fold-cluster): `r=+0.1883`, `p=0.0944`, 95% CI `[-0.0135, +0.3453]`.
  - `temp_scaling` lowest ECE (`0.0591`), regret (`0.4976`), energy (`41.67 mJ/ep`) vs uncal (`0.0733`/`0.5108`/`43.76`), iso (`0.1800`/`0.5323`/`48.20`), vec (`0.1676`/`0.5531`/`49.51`).
- **Robustness Audit (5 seeds, CVaR-10% κ₄ / MF1 drop)**:
  - PPG drop `5/10/20%`: `static_tier2` `-0.0128/-0.0213/-0.0412` (`MF1 -0.0278@20%`) | `A10c` `-0.0080/-0.0132/-0.0257` | `A11b` `-0.0096/-0.0142/-0.0233` (`MF1 -0.0330@20%`).
  - EDA/TEMP drop `10/20%`: `static_tier2` `-0.0002/+0.0000` | `A10c` `-0.0014/-0.0024` | `A11b` `-0.0012/-0.0025`.
  - Motion+drift `10/20%`: `static_tier2` `-0.0142/-0.0423` | `A10c` `-0.0125/-0.0338` | `A11b` `-0.0341/-0.0575`.

## Pure-C ARM Cortex-M4F Export (`c_export`, Fold-0, `-Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard`)
- `naive_unrolled_fp64` (`-O3` ref): `4,369,304 B` Flash (`1.00×`), `0 B` SRAM — nRF52840 `416.7%` (FAIL), Apollo4 `208.3%` (FAIL).
- `soa_fp32` (lossless): `.text=1,296 B`, `.rodata=813,600 B`, **`814,896 B`** (`5.36×`), `0 B` SRAM; `100.0%` match (`diff≤6.85e-7`, `dK=0.0`); nRF52840 `77.7%` tot / `103.6%` avail (FAIL), Apollo4 `38.9%` (PASS).
- **`soa_int16`** (`-32768=NaN`): `.text=1,800 B`, `.rodata=530,936 B`, **`532,736 B`** (**`8.20×`**), `0 B` SRAM; `100.0%` match (`dK=0.0` all 3 tiers); **nRF52840 `50.8%` tot / `67.7%` post-256KB-FW (PASS)**, **Apollo4 `25.4%` (PASS)**.
- **PPK2 Hardware Traces**: `PENDING` (`scripts/import_ppk2.py` checks `DATA_DIR/hw_traces/`).

## Key Phase 4B Artifacts & Tests
- **Code**: `src/cascade/audits_and_robustness.py`, `src/energy/c_export.py`, `scripts/import_ppk2.py`, `docs/datasheet_provenance_audit.md`, `main.py` (`--stage c_export`), `tests/test_c_export.py` (`5 passed in 1.46s`).
- **Outputs (`OUTPUT_DIR/cascade/`)**: `calibration_reliability.json`, `stage_conditioned_routing.json`, `buffer_fill_tax_audit.json`, `tier_failure_audit.json`, `calibration_regret_empirical.json`, `robustness_audit.json`, `mcu_c_export_footprint.json`, `per_subject_cascade_summary.csv` (`100×80`), `case_study_traces.parquet` (`48.8 KB`), `c_export/`.
