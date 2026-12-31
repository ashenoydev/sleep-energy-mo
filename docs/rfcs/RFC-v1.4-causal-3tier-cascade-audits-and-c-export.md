# RFC-v1.4: Strictly Causal 3-Tier Cascade, Cold-Start Audits, and ARM Cortex-M4F C99 Export

## 1. Header Metadata
- **RFC ID:** `RFC-v1.4`
- **Version:** `v1.4` (retroactive engineering record for legacy `phase4a` + `phase4b`)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase4a` (`1f4d131`), `tag: phase4b` (`fcb24e7`), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-30` to `2026-12-31` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Even optimized `static_tier2` keeps optical PPG continuously powered (`80.29 mJ/ep`). Real wearables need strictly causal (`0 s` lookahead) dynamic escalation that keeps low-energy sensors active during obvious epochs, pays realistic optical warm-up energy (`E_warmup = 38.70 mJ`), handles calibration/dropout robustness, and compiles cleanly onto a real ARM Cortex-M4F microcontroller (`nRF52840` / `Apollo4`).
- **Research Question / Hypothesis:** Can a calibrated 3-tier dynamic cascade save `>30%` subsystem energy while matching `Full-77` staging accuracy, and can the selected `static_tier2` LightGBM ensemble fit inside `nRF52840` Flash/SRAM with bit-accurate class predictions?
- **Explicit Non-Goals:** No dwell-lock cold-start mitigation or 2-tier vs. 3-tier ablation (`v2.1`), no deep learning baselines (`v1.5`), and no physical PPK2 current capture (`v2.4`).

## 3. Methods & Technical Specification
- **3-Tier Causal Cascade (`src/cascade/tiers.py`, `gate.py`, `simulate.py`):** Tier 0 (`ACC`, `0.37 mJ/ep`), Tier 1 (`ACC+EDA+TEMP`, `2.05 mJ/ep`), Tier 2 (NSGA-II Optical, `80.29 mJ/ep`). Escalation uses calibrated entropy + motion-SQI (`A11b`) vs. fixed time-of-night block schedule (`A10c B=6`) vs. VOI (`A11c`). Explicit warm-up charge `E_warmup = 38.70 mJ` per cold PPG wake-up.
- **Calibration & Robustness Audits (`src/cascade/audits_and_robustness.py`):** Inner-fold `temperature_scaling` (`15/15` folds selected) vs. isotonic regression and vector scaling; stage-conditioned PPG routing; multi-modal dropout + `20% motion+drift` CVaR-10%.
- **ARM Cortex-M4F Pure-C99 Export (`src/energy/c_export.py`):** Cross-compiled with `arm-none-eabi-gcc -Os -mcpu=cortex-m4` comparing `naive_unrolled_fp64`, `soa_fp32`, and quantized `soa_int16` Structure-of-Arrays (SoA) tree layout against `nRF52840` and `Apollo4` Flash/SRAM limits.

## 4. What Changed
- **Modules:** `src/cascade/tiers.py`, `src/cascade/gate.py`, `src/cascade/simulate.py`, `src/cascade/audits_and_robustness.py`, `src/energy/c_export.py`, `run_cascade.py`.
- **Artifacts:** `OUTPUT_DIR/cascade/`, compiled C99 artifacts & footprint checks (`docs/hardware_eval.md`), `docs/datasheet_provenance_audit.md`.
- **CLI Stages:** `main.py --stage cascade`, `main.py --stage c_export`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why `temperature_scaling` over isotonic/vector scaling:** On `N=100` grouped folds, temperature scaling consistently lowered tier-level ECE (`0.07327 -> 0.05908`, `stats_suite_summary.json`) without overfitting calibration tails (`isotonic`: `0.17998`, `vector`: `0.16759`).
- **Why Structure-of-Arrays (`soa_int16`) over naive unrolled C code:** `naive_fp64` blew up instruction cache and Flash (`4.37 MB`, FAIL on both MCUs); compact SoA INT16 arrays collapsed footprint `8.20×` into Flash (`0 B` static SRAM) with `100.0%` prediction parity.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `naive_fp64` C export hit **`4,369,304 B`** Flash (FAIL on nRF52840 & Apollo4) | Unrolled branching tree code + 64-bit floating-point thresholds | Refactored to compact Structure-of-Arrays `soa_fp32` (`814,896 B`) then quantized **`soa_int16` (`532,736 B`)** | `arm-none-eabi-gcc -Os -mcpu=cortex-m4`: nRF **`67.7%` PASS**, Apollo4 **`25.4%` PASS**, `100%` match, **`dK=0.0`** |
| `soa_fp32` (`814.9 KB`) still exceeded nRF52840 available Flash (`103.6%`) | 32-bit float thresholds & leaf weights exceeded app partition | Quantized thresholds/leaves to INT16 (`soa_int16`) | `532,736 B` Flash (`8.20×` vs `naive_fp64`), `0 B` static SRAM |
| **Cold-Start HRV Buffer-Fill Tax** discovered in `phase4b` audit | Frequent reactive PPG wake-ups (`12.36`/nt) trapped `21.43%` of T2 epochs in the 10-epoch (5-min) HRV warm-up window | Diagnosed & quantified in `phase4b`; **mitigated in `v2.1`** (`D_min=40` dwell + `blend_t0_short_ppg`) | `RFC-v2.1`: `buf 21.43% -> 16.55%`, `wu/nt 12.36 -> 8.64`, `κ₄ 0.3157 -> 0.32389` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Method / Artifact | Energy (mJ/ep) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (m) | Buf-Fill | Wake-ups/nt | 20% Motion+Drift CVaR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_tier0` (`ACC`) | `0.37` | `0.2787` | `0.2587` | `0.3659` | `46.6` | — | — | — |
| `static_tier1` (`ACC+EDA+TEMP`) | `2.05` | `0.2758` | `0.2584` | `0.3613` | `47.6` | — | — | — |
| `static_tier2` (NSGA-II Optical) | `80.29` | **`0.3376`** | **`0.3136`** | **`0.4492`** | `45.6` | — | — | `-0.0423` |
| `A10c B=6` (Clock Schedule) | **`51.69`** (`-36.9%` vs F77) | `0.3189` | `0.2834`* | `0.4402` | `46.3` | **`3.38%`** | **`1.81`** | **`-0.0338`** |
| `A11b` (3-Tier Entropy+SQI) | `55.37` (`-32.4%` vs F77) | `0.3157` | `0.2922` | `0.4299` | **`44.4`** | `21.43%` | `12.36` | `-0.0575` |

- **Calibration ECE (`stats_suite_summary.json` / `phase4b`):** `temperature_scaling` lowered mean tier ECE (`0.07327 -> 0.05908`); per-tier ECE drops (`0.064 -> 0.060`, `0.078 -> 0.053`, `0.061 -> 0.041`).
- **Stage-Conditioned Routing:** PPG duty rose from **`45.9%` in Wake** to **`86.5%` in REM**.
- **20% PPG Dropout CVaR-10%:** `A11b` `-0.0233` vs. `static_tier2` `-0.0412` (more resilient to PPG loss alone, but worse on `20% motion+drift` `-0.0575`).
- *Note: `A10c` subject mean is `0.2834` in `per_subject_cascade_summary.csv` (`0.2979` in `cascade_summary.json`).*

## 8. Honest Limitations, Negative Results & Handoff
- **`A11b` Slightly Trailed `A10c` in `v1.4`:** Reactive switching paid the Cold-Start HRV Buffer-Fill Tax (`21.43%` vs. `3.38%`), motivating `v2.1`.
- **`static_tier1` (`0.2758`) < `static_tier0` (`0.2787`):** Non-optical EDA+TEMP gave no static gain on DREAMT, motivating the controlled 2T vs. 3T ablation in `v2.1`.
- **`A11c_voi_utility` Collapsed Near Always-On:** Stayed at `96.6%` T2 (`77.78 mJ/ep`).
- **MCU Footprint Is Fold-0 Static Model:** Full 2-tier runtime SRAM (`-fstack-usage` + ring buffers + worst-case latency) and PPK2 power traces are deferred to `v2.4`.
- **Handoff to `v1.5`:** Tabular & cascade frontier established; next benchmark local & DGX A100 deep learning SOTA on the identical `80,189` phase-aligned epochs.
