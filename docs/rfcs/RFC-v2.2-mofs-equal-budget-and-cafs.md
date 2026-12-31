# RFC-v2.2: Equal-Budget MOFS, CAFS-Inspired & Classical Comparators, Unified Multi-Indicator Benchmark, and Formal Proofs

## 1. Header Metadata
- **RFC ID:** `RFC-v2.2` (migrated from legacy `RFC-002`)
- **Version:** `v2.2` (`v2.2.0`)
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `IMPLEMENTED (v2.2.0)` (full 5-fold run verified at `OUTPUT_DIR/search_v2/mofs_v2_summary.json`)
- **Git Tag / Branch:** `feat/v2.2-mofs-baselines` (`f29d661` merged via PR #2 `3d5cab8` into `main`)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Three MOFS critiques remained open after `v1.3` / `v1.0.0`:
  1. **Evaluation-budget asymmetry:** `nsga2` and `moead` each ran `3 seeds × 5 outer folds × 1,728 = 25,920` evaluations, while `random` ran only `1 seed × 5 folds = 8,239` evaluations (`~3.15×` fewer).
  2. **Missing cost-aware & classical comparators:** No CAFS-inspired marginal-accuracy-per-marginal-DAG-energy selector, no scalarized greedy DAG forward sweep (`α ∈ [0, 1]`), and no classical top-k / RFE suite (`mRMR`, `MI`, `L1`, `RFE` at `k ∈ {5, 10, 15, 20, 30, 45}`).
  3. **Divergent HV reference points & missing indicators:** `v1.0.0` summaries used `[1.0, 1.25, 1.05]` (MOEA/D) vs. `[1.0, 1.5, 1.05]` (NSGA-II) and lacked `IGD+`, additive `ε+`, `C-metric`, convergence curves, and consolidated formal proofs.
- **Explicit Non-Goals:** Do NOT touch MESA. Do NOT re-run 23 h NSGA-II / MOEA/D (reuse saved `v1.0.0` archives and shared fitness caches).

## 3. Methods & Technical Specification
- **Unified Multi-Indicator Benchmark (`src/search/indicators.py`):** Common nadir/ideal normalization across all 12 methods (`ideal=[0.64988, 0.84218, 0.002937]`, `nadir=[0.87882, 1.38099, 0.99852]`, `hv_ref_point=[1.0, 1.5, 1.05]`, `norm_hv_ref_point=[1.05, 1.05, 1.05]`, `ref_front_size=276`). Computes `HV` (per-seed mean±SD + 3-seed union), `IGD+`, additive `ε+`, `C-metric`, convergence trajectories, and Raw-Feature / Modality / DSP-Node Jaccard stability.
- **Comparators (`src/search/mofs_v2.py`):**
  - `random_eq25920`: `3 seeds × 5 folds × 1,728 = 25,920` evals (`25,642` unique).
  - `cafs_greedy`: Inspired by CAFS (IEEE TBME 2022), adapted with our shared-cost 13-node DAG, night-level staging/TST objective `f2`, and cold-start warm-up cost accounting (`365` evals).
  - `greedy_dag_alpha`: Scalarized greedy DAG forward sweep (`α ∈ [0, 1]`, `390` evals / `102` unique).
  - Classical top-k / RFE (`mrmr`, `mi_topk`, `l1_topk`, `rfe` across `k ∈ {5, 10, 15, 20, 30, 45}`).
- **Formal Theory (`docs/theory_dag_and_propositions.md`):** Mixed-integer shared-cost DAG formulation with `E_state(s_{t-1}, s_t)` tied to `v2.1` `D_min=40`, **Proposition 1** (dominance reversal: `28/45 = 62.2%`, Kendall-τ=`0.76853`), and **Proposition 2** (calibration-error bound on entropy-gated escalation regret).
- **Compute:** CPU-only (`max_workers <= 16`, `0 MB` VRAM); full `optimize_v2` wall time **`15,956.82 s`** (`~4.43 h`).

## 4. What Changed
- **Added / Modified:** `src/search/indicators.py`, `src/search/mofs_v2.py`, `tests/test_mofs_v2_indicators.py`, `docs/theory_dag_and_propositions.md`, `main.py --stage optimize_v2`.
- **Generated Artifacts:** `OUTPUT_DIR/search_v2/{mofs_v2_summary.json, mofs_v2_indicators.csv, mofs_v2_jaccard.csv, mofs_v2_c_metric.csv, mofs_v2_convergence.csv}` and `DATA_DIR/search_v2/mofs_v2_archive.parquet` (atomic write).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why reuse saved `v1.0.0` archives instead of re-running NSGA-II/MOEA/D:** Reusing `cache_F{0..4}_shared.json` and Parquet archives saves ~23 h of redundant CPU compute while guaranteeing exact bit-for-bit apples-to-apples re-evaluation under the unified `[1.0, 1.5, 1.05]` reference point.
- **Why include `IGD+` and `ε+` alongside `HV`:** `HV` alone rewards extreme boundary spread; `IGD+` and additive `ε+` directly verify convergence closeness to the 276-point reference front.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `v1.0.0` MOEA/D vs. NSGA-II HVs were not strictly comparable | Different reference points (`[1.0,1.25,1.05]` vs. `[1.0,1.5,1.05]`) | Unified all 12 methods under common `ideal`/`nadir`/`[1.0,1.5,1.05]` in `src/search/indicators.py` | Verified in `OUTPUT_DIR/search_v2/mofs_v2_summary.json` (`ref_front_size=276`) |
| `v1.0.0` `random` ran `~3.15×` fewer evals (`8,239` vs. `25,920`) | Single-seed budget shortfall in `v1.3` | Executed full 3-seed × 5-fold `random_eq25920` (`25,920` evals, `15,288.54 s`) | `mofs_v2_indicators.csv` confirms `total_evals=25920` |

## 7. Verified Quantitative Results & Delta vs. Prior Version (`v1.3` / `v1.0.0`)
*Unified Reference (`hv_ref_point=[1.0, 1.5, 1.05]`, `ref_front_size=276`, `OUTPUT_DIR/search_v2/mofs_v2_indicators.csv`):*

| Method | Evals | `hv_mean ± std` | `hv_union` | `igd_plus_mean` | `eps_add_mean` | Jaccard (`raw / mod / DSP`) |
|---|---:|---:|---:|---:|---:|---|
| **`moead`** (reused `v1.0.0`) | `25,920` | **`0.167208 ± 0.011898`** | `0.192795` | `0.025908` | `0.086533` | `0.3403 / 0.7905 / 0.6978` |
| **`nsga2`** (reused `v1.0.0`) | `25,920` | `0.166500 ± 0.011176` | `0.192401` | **`0.023658`** | `0.076761` | `0.2926 / 1.0000 / 0.8948` |
| `nsga2_no_mod_mut` | `25,920` | `0.165482 ± 0.010834` | **`0.193299`** | `0.023758` | `0.073919` | `0.2716 / 1.0000 / 0.8619` |
| `nsga2_additive` | `25,920` | `0.164654 ± 0.011684` | `0.188424` | `0.025257` | **`0.073511`** | `0.2679 / 0.7452 / 0.7190` |
| **`random_eq25920`** (new) | `25,920` | `0.157469 ± 0.010793` | `0.182002` | `0.044671` | `0.117888` | `0.6721 / 0.7389 / 0.7564` |
| `nsga2_no_night` | `25,920` | `0.155187 ± 0.012168` | `0.183789` | `0.039039` | `0.105557` | `0.2908 / 0.9556 / 0.9306` |
| `greedy_dag_alpha` | `390` | `0.134091 ± 0.008215` | `0.153744` | `0.072351` | `0.186774` | `0.8857 / 1.0000 / 1.0000` |
| `cafs_greedy` | `365` | `0.113609 ± 0.008655` | `0.130105` | `0.122731` | `0.241674` | `0.5772 / 1.0000 / 1.0000` |
| `mi_topk` | `30` | `0.112489 ± 0.011467` | `0.135782` | `0.113660` | `0.178124` | `0.8701 / 0.6667 / 0.7204` |
| `mrmr` | `30` | `0.105017 ± 0.026977` | `0.137388` | `0.125673` | `0.197904` | `0.6627 / 1.0000 / 0.8434` |
| `rfe` | `30` | `0.052917 ± 0.041728` | `0.102006` | `0.405660` | `0.493436` | `0.5320 / 1.0000 / 0.9455` |
| `l1_topk` | `30` | `0.033632 ± 0.043613` | `0.114824` | `0.636654` | `0.793570` | `0.4555 / 0.9000 / 0.7727` |

- **Equal-Budget Gap:** At identical `25,920` evaluations, `nsga2` (`0.166500`) and `moead` (`0.167208`) clearly dominate `random_eq25920` (`0.157469`, **`-0.009031` to `-0.009739` HV**) and nearly halve `IGD+` (`0.023658` / `0.025908` vs. **`0.044671`**). **Zero eval-budget asymmetry remains** (`nsga2`, `moead`, `nsga2_additive`, `nsga2_no_mod_mut`, `nsga2_no_night`, and `random_eq25920` all at `25,920` total evals across `3 seeds × 5 outer folds`).
- **Pareto Coverage (`C-metric`, union fronts, `OUTPUT_DIR/search_v2/mofs_v2_c_metric.csv`):** `C(nsga2, X)` covers `0.8966` of `random_eq25920`, `0.8421` of `greedy_dag_alpha`, `0.4933` of `moead`, and `1.0000` of `cafs_greedy`/`mrmr`/`mi_topk`/`l1_topk`/`rfe`; `C(moead, X)` covers `0.7586` of `random_eq25920`, `0.2667` of `cafs_greedy`, `0.1824` of `nsga2`, `0.9286` of `mrmr`, and `1.0000` of `mi_topk`/`l1_topk`/`rfe`. Reverse coverage of `nsga2` by `random_eq25920` is only `0.0235` (`0.0933` of `moead`).

## 8. Honest Limitations, Negative Results & Handoff
- **Evaluation Budget vs. Greedy Efficiency:** Greedy baselines (`greedy_dag_alpha`: `390` evals, `97.42 s`) achieve strong determinism (`DSP Jaccard = 1.0`) at a fraction of the compute, though clearly trailing evolutionary fronts (`0.13409` vs. `0.16721` HV).
- **High Raw-Feature Variance in MOFS:** `nsga2` (`0.2926`) and `moead` (`0.3403`) exhibit low raw-feature Jaccard due to correlated physiological substitutes within the same DSP node, whereas **modality/DSP-node Jaccard** remains high (`nsga2`: **`1.0000 / 0.8948`**).
- **Handoff to `v2.3`:** Equal-budget MOFS, unified indicators, and formal DAG proofs are complete. Next: close deep learning parity critiques (`RFC-v2.3`).
