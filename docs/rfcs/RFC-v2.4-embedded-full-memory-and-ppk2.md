# RFC-v2.4: 2-Tier Cortex-M4F Full Runtime SRAM, Causal PPG Rate Sweep, and Nordic PPK2 Harness

## 1. Header Metadata
- **RFC ID:** `RFC-v2.4`
- **Version:** `v2.4` (`v2.4.0`)
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `IMPLEMENTED (v2.4.0)`
- **Git Tag / Branch:** `branch: feat/v2.4-embedded-and-hw-prep`
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** `v1.4` measured **static Fold-0 Flash footprint** (`532,736 B` `soa_int16`, `0 B` static SRAM) for the **3-tier** cascade (`Tier 0 ACC` + `Tier 1 EDA/TEMP` + `Tier 2 Optical`). External embedded-systems review surfaced four software-verifiable gaps:
  1. Unused Tier 1 (`EDA/TEMP`) trees remained inside the Flash budget despite `v2.1.0` proving **`SIMPLIFY_2TIER`** (`p=0.036244`).
  2. Reporting `0 B static SRAM` omits call-stack depth (`-fstack-usage`), streaming ring buffers (5-min IBI/HRV + 30-s 64 Hz ACC/BVP capture), feature scratchpad, and HMM state bytes.
  3. Only mean analytical latency was estimated; worst-case per-epoch traversal latency (sum of maximum tree-depth traversal paths across active ensembles + DSP MAC cycles) was absent.
  4. PPG sampling-rate trade-offs (`64/32/25 Hz`), multi-night battery projections across smartwatch (`150 mAh`) and smart ring (`50 mAh`) form factors with system power floors (`+0/+50/+100 µW`), and per-stage optical value (`ACC-only` vs. `A11b_v2_dwell` vs. `static_tier2`) were not quantified.
- **Research Question / Hypothesis:** Removing unused Tier 1 yields substantial Flash reduction while maintaining `dK = 0.0` quantized class match and bounded **total runtime SRAM** (`<50%` on nRF52840 256 KB, `<15%` on Apollo4 1 MB). Causal anti-aliased decimation (`64 → 32 → 25 Hz`) reduces analytical LED/AFE power while testing whether cardiac sleep-staging κ₄ degrades materially.
- **Explicit Non-Goals:**
  - Do **NOT** touch NSRR MESA (`v3.1`–`v3.2`).
  - Do **NOT** claim measured board power until physical Nordic PPK2 traces exist in `DATA_DIR/hw_traces/*.csv`.
  - Do **NOT** re-run the 23 h NSGA-II/MOEA/D optimization or DGX A100 DL benchmarks.

## 3. Methods & Technical Specification
- **2-Tier Cortex-M4F Export (`src/energy/c_export.py`):**
  - Exports winning `v2.1.0` 2-tier cascade: Fold-0 `Tier 0 ACC` (`26` features, `800` trees, `48,800` nodes) + `Tier 2 Optical/Short-PPG` (`27` features, `800` trees) — NO unused Tier 1 `EDA/TEMP` trees — plus compact C99 `D_min=40 / min_off=10` dwell-gate state machine and strictly causal forward-only HMM filter (`cascade_2tier_runtime.c`).
  - Compiled with `arm-none-eabi-gcc (15:14.2.rel1-1) 14.2.1` flags: `-Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -fstack-usage -std=c99 -Wall -Wextra -Werror -c`.
  - Verified `soa_int16` vs. Python FP64 on `500` Fold-0 held-out test rows (`class_match_pct`, `dK`, and temperature-scaled ECE equivalence).
  - **Complete Runtime SRAM Formula:**
    $$\text{SRAM}_{\text{total}} = \text{SRAM}_{\text{static (.data+.bss)}} + \text{SRAM}_{\text{stack (max *.su call chain)}} + \text{SRAM}_{\text{ring (30s ACC+BVP + 5m IBI/HRV)}} + \text{SRAM}_{\text{scratchpad}} + \text{SRAM}_{\text{HMM/gate}}$$
  - **Mean & Worst-Case Latency:** Exact per-tree leaf/max depth sums (`sum_mean_depths`, `sum_max_depths`) × `cycles_per_tree_cmp` + active DSP MAC cycles + HMM/gate ops at `64 MHz` (`nRF52840`) and `96 MHz` (`Apollo4`).
- **Causal PPG Sampling-Rate Sweep (`src/energy/sampling_sweep.py`, Stage `hw_sweep`):**
  - Strictly causal 4th-order Butterworth lowpass SOS anti-aliasing (`cutoff = 0.85 * fs_out/2`, `scipy.signal.sosfilt`, zero future leakage) + floor-index resampling (`idx = floor(t)`) to `{64, 32, 25} Hz`.
  - Re-extracts 18 causal cardiac features on identical `100` subjects / `80,189` epochs / 5 outer folds (`dreamt_cv_splits.json`, `tr ∩ te = 0`), trains LightGBM + causal forward-only HMM (`188.66 s` wall-clock).
  - Analytical power scaling (`ASSUMPTION`): LED drive scales linearly with `fs/64.0`; AFE scales as `0.25 + 0.75 * (fs/64.0)`. Projects multi-night battery life for **150 mAh smartwatch** (`3.7 V = 1,998 J`) and **50 mAh smart ring** (`3.7 V = 666 J`) at `+0/+50/+100 µW` floors for both `8 h` sleep windows and `24 h` continuous floors.
- **Nordic PPK2 Physical Bench Harness (`firmware/nrf52840_bench/` & `scripts/import_ppk2.py`):**
  - Bare-metal C99 harness (`main_bench.c`, `Makefile`, `README_PPK2_PROTOCOL.md`) toggling `P0.11`–`P0.13` logic markers for 3 capture modes (`MODE_ALL_ON`, `MODE_STATIC_SELECTED`, `MODE_V21_DYNAMIC`) and logging Cortex-M4F `DWT->CYCCNT` min/mean/max cycles.
  - Upgraded `scripts/import_ppk2.py` parses PPK2 CSVs into per-component + full-night measured mJ (mean±SD across repeats) and auto-swaps when `DATA_DIR/hw_traces/*.csv` exist (`PPK2 PENDING` otherwise).
- **Compute & Hardware Caps:** `max_workers <= 16`, atomic JSON/Parquet writes via `SCRATCH_DIR -> OUTPUT_DIR/DATA_DIR`, `python3 -u`.

## 4. What Changed
- **Modified:**
  - `src/energy/c_export.py` (added `compute_ece`, `compute_tree_depth_stats`, `parse_stack_usage_file`, `parse_stack_usage_summary`, `export_cascade_2tier_runtime_c`, `compute_streaming_sram_breakdown`, `compute_latency_breakdown`, `_verify_soa_int16_with_ece`, `run_c_export_2tier_v2`).
  - `main.py` (added `hw_sweep` stage dispatch).
  - `scripts/import_ppk2.py` (full CSV trapezoidal energy integrator + repeated-run mean±SD + auto-swap helper).
  - `docs/hardware_eval.md`, `docs/releases/v2.md`, `docs/rfcs/README.md`, `docs/PROJECT_STATE.md`, `CHANGELOG.md`.
- **Added:**
  - `src/energy/sampling_sweep.py`
  - `firmware/nrf52840_bench/main_bench.c`, `Makefile`, `README_PPK2_PROTOCOL.md`
  - `tests/test_embedded_v2.py` (5 new tests; `65 passed` total)
- **Generated Artifacts:**
  - `OUTPUT_DIR/cascade/mcu_c_export_footprint_v2.json` & `OUTPUT_DIR/cascade/c_export_2tier_v2/*.{c,h,o,su}`
  - `OUTPUT_DIR/hw_sweep/hw_sweep_summary.json` & `OUTPUT_DIR/hw_sweep/battery_projections.csv`

## 5. Why (Design Rationale & Alternatives Rejected)
- **2-Tier vs. 3-Tier Export:** `v2.1.0` formally selected `SIMPLIFY_2TIER` (`p=0.036244`); dropping unused Tier 1 trees cuts Flash by `176,860 B` (`-33.2%`) with zero accuracy loss.
- **`sosfilt` + floor indexing vs. `resample_poly`/`sosfiltfilt`:** Symmetric FIR/zero-phase filtering violates strict causality; `sosfilt` + `floor(t)` guarantees exact zero future leakage (`atol=1e-12`).
- **Complete Runtime SRAM vs. static-only bytes:** Embedded reviewers reject papers citing `0 B static SRAM` without stack frames, ring buffers, and DSP scratchpads.
- **Key Constants (`ASSUMPTION`):** Sensor voltages/currents, LED drive power, and rate-scaling bias floor (`0.25`) remain stamped `ASSUMPTION` until physical PPK2 traces are captured.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `AttributeError: 'list' object has no attribute 'stem'` in `run_hw_sweep_stage` | `discover_dreamt_files()` returns `(dir_path, file_list)` tuple, not a flat list | Unpacked `_, files = discover_dreamt_files(dreamt_dir)` in `src/energy/sampling_sweep.py` | Full `hw_sweep` completed cleanly (`188.66 s`) |
| Empty `per_stage_optical_value["models"]` on initial smoke test | Looked for `policy/stage_4/pred_4` instead of actual `oof_preds_cascade_v2.parquet` columns (`y_true`, `pred_a11b_v2_dwell_hmm`, `pred_a10c_hmm`) and `stats_suite_summary.json` | Updated `compute_per_stage_optical_value()` to map real OOF columns and load `static_tier0`/`static_tier2` from `stats_suite_summary.json` | Verified all 4 models populated in full run `hw_sweep_summary.json` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
All energy values carry stamp: **`ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`** (`PPK2 PENDING`). Full suite: **`65 passed in 5.68s`**.

### 7.1 Cortex-M4F 2-Tier `soa_int16` Footprint vs. `v1.4` 3-Tier
| Metric | `v1.4` Ref (3-Tier) | `v2.4` Full 2-Tier (`+HMM/gate`) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Flash (`.text` + `.rodata`) | `532,736 B` (`67.7%` nRF) | **`355,876 B`** (`1,772` `.text` + `354,104` `.rodata`) | **`-176,860 B` (`-33.2%`)** | `mcu_c_export_footprint_v2.json` |
| nRF52840 Avail Flash (`768 KB`) | `67.7%` PASS | **`45.25%` PASS** | `-22.45 pp` | `mcu_c_export_footprint_v2.json` |
| Apollo4 Avail Flash (`1,728 KB`) | `25.4%` PASS | **`20.11%` PASS** | `-5.29 pp` | `mcu_c_export_footprint_v2.json` |
| **Total Runtime SRAM** | `0 B` static only | **`31,574 B` (`30.83 KB`)** | Complete accounting | `mcu_c_export_footprint_v2.json` |
| — Static `.data` + `.bss` | `0 B` | `0 B` | — | `arm-none-eabi-size` |
| — Stack (`*.su` worst call chain) | unmeasured | `236 B` (`step 96 + max T0/T2 140`) | New | `-fstack-usage` |
| — Ring Buffers (`30s ACC+BVP + 5m IBI/HRV`) | unmeasured | `22,784 B` (`11,520 + 7,680 + 2,560 + 1,024`) | New | `mcu_c_export_footprint_v2.json` |
| — Scratchpad (`feats + 2048 FFT + SOS`) | unmeasured | `8,522 B` (`266 + 8,192 + 64`) | New | `mcu_c_export_footprint_v2.json` |
| — Cascade/HMM State | unmeasured | `32 B` | New | `cascade_2tier_runtime.h` |
| SRAM Util (`nRF 256 KB` / `Apollo4 1 MB`) | N/A | **`12.04%` PASS / `3.01%` PASS** (`1.12%` of `2,752 KB`) | — | `mcu_c_export_footprint_v2.json` |
| Latency nRF52840 (`64 MHz`) mean / worst | `~18.7 ms` analytical | T0 `3.58/3.91 ms`, T2 `13.76/14.07 ms`, **Both worst `14.96 ms`** | PASS (`≤500 ms`) | `mcu_c_export_footprint_v2.json` |
| Latency Apollo4 (`96 MHz`) mean / worst | — | T0 `2.40/2.61 ms`, T2 `9.18/9.39 ms`, **Both worst `9.98 ms`** | PASS (`≤500 ms`) | `mcu_c_export_footprint_v2.json` |

- **Quantization & Calibration Equivalence (`n=500` Fold-0 held-out rows w/ NaNs):**
  - `tier0_soa_int16` (`800` trees, max depth `20`, mean `7.51`): **`100.0%` class match**, **`dK = 0.0`** (`0.26184`), `py_ECE = 0.076758`, `c_ECE = 0.071463`, **`ΔECE = 0.005295`**, `mean_prob_diff = 0.00110`, `max_prob_diff = 0.11929`.
  - `tier2_soa_int16` (`800` trees, max depth `19`, mean `7.36`): **`100.0%` class match**, **`dK = 0.0`** (`0.20465`), `py_ECE = 0.084094`, `c_ECE = 0.085327`, **`ΔECE = 0.001234`**, `mean_prob_diff = 0.00117`, `max_prob_diff = 0.17821`.

### 7.2 Causal PPG Sampling-Rate Sweep (`N=100`, `80,189` Epochs, 5 Folds, `188.66 s`)
| Rate | SQI Pass | Pooled κ₄ | Subj κ₄ (mean±SD) | MF1 | Wake / Light / N3 / REM F1 | TST / WASO MAE (m) | `A11b_v2_dwell` mJ/ep | Watch `150 mAh` nights (`+0/+50/+100 µW`, 8h) | Ring `50 mAh` nights (`+0/+50/+100 µW`, 8h) |
|---:|---:|---:|---:|---:|---|---|---:|---|---|
| `64 Hz` | `99.23%` | `0.31169` | `0.29499±0.16536` | `0.40020` | `0.550 / 0.779 / 0.062 / 0.210` | `49.32 / 43.77` | `52.944` | `39.31 / 38.23 / 37.20` (`36.23 / 33.60` 24h) | `13.10 / 12.74 / 12.40` (`12.08 / 11.20` 24h) |
| `32 Hz` | `99.23%` | `0.31206` | `0.29537±0.16044` | `0.39806` | `0.552 / 0.780 / 0.060 / 0.200` | `49.99 / 44.80` | `30.536` | `68.16 / 64.97 / 62.06` (`59.40 / 52.64` 24h) | `22.72 / 21.66 / 20.69` (`19.80 / 17.55` 24h) |
| **`25 Hz`** | **`99.26%`** | **`0.31224`** | **`0.29541±0.16416`** | `0.39963` | `0.553 / 0.779 / 0.061 / 0.206` | **`49.11 / 43.69`** | **`25.634`** | **`81.19 / 76.70 / 72.68`** (`69.07 / 60.09` 24h) | **`27.06 / 25.57 / 24.23`** (`23.02 / 20.03` 24h) |

### 7.3 Per-Stage & Per-Endpoint Value of Optical Sensing (`N=100`, `80,189` Epochs)
| Policy | Energy (mJ/ep) | Subj κ₄ | Subj/Pooled MF1 | Wake / Light / N3 / REM F1 (pooled OOF) | TST / WASO MAE (m) | REM% / N3% MAE |
|---|---:|---:|---:|---|---|---|
| `static_tier0` (ACC-only, `v1.0.0`) | `0.37` | `0.25866±0.15526` (`0.2787` pooled) | `0.33844` (subj) | — (per-stage in `v2.5` refresh) | `46.57 / 35.48` | — |
| **`A11b_v2_dwell`** (`v2.1.0`) | **`52.46`** | **`0.30147±0.14384`** (`0.32385` pooled) | **`0.43942`** (pooled) | `0.58392 / 0.74804 / 0.13340 / 0.29230` | `45.07 / 38.06` | `6.129 / 3.828` |
| `A10c_time_of_night_b6` (`v2.1.0`) | `53.71` | `0.30096±0.15015` (`0.32318` pooled) | `0.43256` (pooled) | `0.58822 / 0.74904 / 0.12442 / 0.26855` | `43.86 / 36.97` | `6.296 / 3.833` |
| `static_tier2` (Optical, `v1.0.0`) | `80.29` | `0.31361±0.15584` (`0.3376` pooled) | `0.38912` (subj) | — (per-stage in `v2.5` refresh) | `45.63 / 33.86` | — |

## 8. Honest Limitations, Negative Results & Handoff
- **Analytical Power Only:** `DATA_DIR/hw_traces/` contains no real PPK2 captures yet (`PPK2 PENDING`). Battery life projections assume linear PRF scaling on LED power and a 25% static bias floor on AFE (`ASSUMPTION`).
- **INT16 Max Probability Tail:** While class agreement is `100.0%` (`dK=0.0`) and `ΔECE ≤ 0.0053`, single-row `max_prob_abs_diff` reaches `0.119` (`tier0`) / `0.178` (`tier2`) near tight quantization split boundaries (`mean_prob_abs_diff ~ 0.0011`).
- **Per-Stage Schema Gap:** `static_tier0`/`static_tier2` entries loaded from `stats_suite_summary.json` report subject-level `κ₄/MF1/TST/WASO` without pooled per-stage `Wake/Light/N3/REM` F1s (`delta_tier2_minus_tier0: {}`).
- **Sampling-Sweep Model Scope:** The `64/32/25 Hz` sweep evaluates the standalone LightGBM+HMM optical model (`0.31169` @ 64 Hz) rather than the full 2-tier cascade checkpoint, isolating pure cardiac sampling-rate sensitivity cleanly.
- **Handoff to `v2.5` (`v2.5.0` Freeze):** Pass verified 2-tier footprint (`355,876 B` Flash / `31,574 B` SRAM / `14.96 ms` worst-case nRF), `64→25 Hz` zero-loss result (`+0.00055` κ₄, `-51.6%` energy), and compile-ready PPK2 harness forward to `v2.5`.
