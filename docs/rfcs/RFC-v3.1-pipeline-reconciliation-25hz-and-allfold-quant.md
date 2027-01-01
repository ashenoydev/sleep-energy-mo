# RFC-v3.1: 64 Hz Pipeline Reconciliation, 25 Hz Causal Consistency, and All-5-Fold Quantization

## 1. Header Metadata
- **RFC ID:** `RFC-v3.1`
- **Version:** `v3.1`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PLANNED`
- **Git Tag / Branch:** `branch: feat/v3.1-pipeline-reconciliation` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review identified two consistency gaps in `v2.5.0`: (1) the `25 Hz` causal PPG sweep (`v2.4`, `64 Hz` ref κ₄=`0.31169` → `25 Hz` `0.31224`) uses a matched causal BVP re-extraction pipeline whose feature set and κ₄ differ slightly from the headline `64 Hz` `A11b_v2_dwell` result (`0.32389`), and (2) `soa_int16` ARM Cortex-M4F quantization equivalence (`100.0%` match, `dK=0.0`, `ΔECE = 0.00530 / 0.00123`) was evaluated only on Fold-0 (`n=500`).
- **Research Question / Hypothesis:** Reconciling the `64/32/25 Hz` causal extraction pipeline with the headline feature schema eliminates the baseline discrepancy and verifies whether `25 Hz` decimation holds lossless accuracy across all 5 outer folds; evaluating `soa_int16` quantization across all 5 folds (`N=100`, `80,189` epochs) establishes fold-to-fold bounds on `Δκ`, `ΔECE`, and Flash/SRAM budgets.
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Do not re-run 23 h NSGA-II/MOEA/D search or DGX A100 DL training. Do not fabricate PPK2 board power numbers.

## 3. Methods & Technical Specification
- **64 Hz Pipeline Reconciliation:** Diff `src/features/extract_dreamt.py` vs. `src/energy/sampling_sweep.py` (`sosfilt` + floor-index decimation, cardiac feature definitions, missing-value handling, and HMM settings); unify under a single parameterized causal extractor verified to reproduce headline `64 Hz` κ₄ within floating-point tolerance.
- **Unified `64 / 32 / 25 Hz` Sweep:** Re-run identical `N=100` / 5-fold / `80,189`-epoch evaluation with paired subject-level Wilcoxon + bootstrap CIs comparing `32 Hz` and `25 Hz` against reconciled `64 Hz`, stamping all power/battery projections as `ANALYTICAL ESTIMATE` (PPK2 pending).
- **All-5-Fold `soa_int16` Quantization Audit:** Export Fold `0..4` 2-tier `soa_int16` C99 artifacts, compile with `arm-none-eabi-gcc -Os -fstack-usage -Werror`, and evaluate Python FP64 vs. C `soa_int16` across all `80,189` OOF epochs (per-fold `class_match_pct`, `Δκ₄`, `ΔMF1`, `ΔECE`, `mean/max_prob_diff`, Flash `.text+.rodata`, complete runtime SRAM, static worst-case latency).
- **Compute & Hardware Caps:** `max_workers <= 16`, atomic staging (`SCRATCH_DIR -> OUTPUT_DIR/DATA_DIR`), `--smoke-test` (<30 s).

## 4. What Changed
- **Code Added / Modified:** *Planned:* unified causal BVP extractor shared between headline pipeline and `src/energy/sampling_sweep.py`; all-5-fold loop in `src/energy/c_export.py`; regression tests `tests/test_v31_reconcile.py`.
- **Schemas & Interfaces:** *Planned:* per-fold quantization CSV/JSON summary under `OUTPUT_DIR/hw_sweep_v3/`.
- **Generated Artifacts:** *Planned:* `OUTPUT_DIR/hw_sweep_v3/`, updated `docs/hardware_eval.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Single shared causal extractor:** Eliminates silent drift between headline `64 Hz` metrics and decimated `32/25 Hz` claims.
- **All-5-fold quantization vs. Fold-0 subset:** Rules out lucky Fold-0 tree splits or optimistic `ΔECE` drift.
- **Alternatives Rejected:** Leaving dual un-reconciled `64 Hz` pipelines explained only in footnotes; extrapolating Fold-0 quantization to `N=100`.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| *Planned audit item:* `0.31169` (`v2.4` sweep `64 Hz`) vs. `0.32389` (`v2.1` headline `64 Hz`) mismatch | Separate BVP re-extraction pipeline in `sampling_sweep.py` | Unify extractor and assert parity | `PENDING` (`tests/test_v31_reconcile.py`) |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | `v2.5.0` Baseline | `v3.1` Target | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Reconciled `64 Hz` vs. `25 Hz` Δκ₄ (`N=100`) | `+0.00055` (`v2.4` sweep only) | `PENDING` | `PENDING` | `OUTPUT_DIR/hw_sweep_v3/` |
| All-5-fold `soa_int16` class match / `Δκ₄` / `ΔECE` | Fold-0 `n=500` (`100%`, `0.0`, `0.0053/0.0012`) | `PENDING` (`80,189` ep) | `PENDING` | `OUTPUT_DIR/hw_sweep_v3/` |
| 2-tier Flash / complete SRAM / worst latency | `355,876 B` / `31,574 B` / `14.96 ms` | `PENDING` (all 5 folds) | `PENDING` | `OUTPUT_DIR/hw_sweep_v3/` |

## 8. Honest Limitations, Negative Results & Handoff
- **Analytical Power Stamp:** PPK2 physical traces remain `PENDING` unless captured externally; latency stays static Cortex-M4F worst-case cycle estimate.
- **Handoff to `v3.2`:** Reconciled `64/32/25 Hz` feature schema and verified all-5-fold quantization bounds unlock quality-aware scheduling (`RFC-v3.2`).
