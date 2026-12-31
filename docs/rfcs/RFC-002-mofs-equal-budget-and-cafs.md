# RFC-002: Equal-Budget MOFS, CAFS-Inspired & Classical Comparators, Unified Multi-Indicator Benchmark, and Formal Proofs

- **Status**: `APPROVED`
- **Target Version**: `v2.2.0`
- **Branch**: `feat/v2.2-mofs-baselines`
- **Date**: `2026-12-31`

## 1. Motivation / Reviewer Comment
In frozen `v1.0.0`, three multi-objective feature selection (MOFS) critiques remain open on DREAMT (`N=100`, `80,189` epochs, `77` causal features):
1. **Evaluation-budget asymmetry**: `nsga2` and `moead` each ran `3 seeds × 5 outer folds × 1,728 = 25,920` evaluations, while `random` ran only `1 seed × 5 folds = 8,239` evaluations (`~3.15×` fewer).
2. **Missing cost-aware & classical comparators**: No CAFS-inspired marginal-accuracy-per-marginal-DAG-energy selector, no scalarized greedy DAG forward sweep (`alpha in [0, 1]`), and no classical top-k / RFE suite (`mRMR`, `MI`, `L1`, `RFE` at `k in {5, 10, 15, 20, 30, 45}`).
3. **Incomplete Pareto benchmarking & theory**: `v1.0.0` summaries used different HV reference points across separate runs (`[1.0, 1.25, 1.05]` for MOEA/D vs. `[1.0, 1.5, 1.05]` for NSGA-II), lacked `IGD+`, additive epsilon indicator (`eps+`), Pareto coverage (`C-metric`), convergence curves, and raw-feature/modality/DSP-node Jaccard stability across all methods. Formal mixed-integer DAG + cold-start/dwell `E_state` formulation and rigorous proofs of **Proposition 1** (dominance-order reversal under additive cost summation) and **Proposition 2** (calibration-error bound on entropy-gated escalation regret) were not yet consolidated in `docs/theory_dag_and_propositions.md`.

## 2. Scope (Exact Files & CLI Stages Touched)
- **Do NOT touch MESA. Do NOT re-run 23h NSGA-II/MOEA/D** (reuse saved `OUTPUT_DIR/search/` and `DATA_DIR/search_checkpoints/` archives).
- New code files:
  - `src/search/indicators.py` — Unified objective normalization, reference front & nadir reference point, `HV` (per-seed mean±SD + 3-seed union), `IGD+`, additive epsilon indicator (`eps+`), Pareto coverage (`C-metric`), convergence curves, and Raw-Feature / Modality / DSP-Node Jaccard stability.
  - `src/search/mofs_v2.py` — Equal-budget Random Search (`3 seeds × 5 outer folds × 1,728 = 25,920` evals), CAFS-inspired cost-aware greedy forward selection (citing CAFS, IEEE TBME 2022, while contrasting our shared-cost 13-node DAG, sleep-specific night objectives, and cold-start warm-up accounting), greedy energy-aware DAG forward sweep (`alpha in [0, 1]`), classical selectors (`mRMR`, `MI`, `L1`, `RFE` for `k in {5, 10, 15, 20, 30, 45}`), unified benchmark loader reusing `v1.0.0` archives, and resumable `DATA_DIR/search_v2/` checkpointing + `OUTPUT_DIR/search_v2/` compact exports with `enable_live_console()` and `ProgressHeartbeat`.
- New tests:
  - `tests/test_mofs_v2_indicators.py` — Unit tests for `IGD+`, additive epsilon indicator, `C-metric`, convergence extraction, and CAFS-inspired marginal DAG gain.
- New documentation:
  - `docs/theory_dag_and_propositions.md` — Mixed-integer shared-cost DAG formulation with `E_state(s_{t-1}, s_t)` tied to `v2.1.0` `D_min=40` sweet spot, formal **Proposition 1** (dominance reversal: `28/45 = 62.2%`, Kendall-τ = `0.76853`), and formal **Proposition 2** (calibration error bound on entropy-gated escalation regret tied to subject-clustered `N=100` empirical check).
- Modified files:
  - `main.py` — Wire `--stage optimize_v2`.
  - `docs/rfcs/README.md` — Link `RFC-002`.

## 3. Compute Budget & Execution Plan
- **Reuse**: Existing `v1.0.0` `DATA_DIR/search/*.parquet` and `DATA_DIR/search_checkpoints/*.json` (`nsga2`, `moead`, `nsga2_no_night`, `nsga2_additive`, `nsga2_no_mod_mut`, plus shared fitness caches `cache_F{0..4}_shared.json`).
- **Equal-budget Random Search**: `3 × 5 × 1,728 = 25,920` evaluations (~`0.61 s/eval` on `8×2` workers → est. **~4.2–4.6 h** wall time, resumable per fold/seed).
- **CAFS-inspired + Greedy-DAG + Classical (mRMR/MI/L1/RFE)**: Fast inner-CV evaluation on 5 outer folds (est. **~20–40 min** total wall time, resumable per fold).
- **Peak RAM / VRAM**: CPU-only (`~4–8 GB` RAM, `max_workers <= 16`, `0 MB` VRAM).
- **Smoke-test command (`<30 s`, isolated `smoke_test/` subfolder)**:
  ```bash
  python3 -u main.py --stage optimize_v2 --config configs/full_pipeline.yaml --smoke-test --folds 1
  ```

## 4. Non-Regression Gate vs. Frozen `v1.0.0`
- Must pass `pytest tests/` with zero regressions (49 existing + new `test_mofs_v2_indicators.py` tests).
- Compare `v2.2` unified-reference indicators for reused `v1.0.0` `nsga2`/`moead` vs. equal-budget `random` (25,920 evals vs. 8,239 1-seed) and new CAFS-inspired / greedy-DAG / classical comparators. Log before-vs-after diff in `CHANGELOG.md` once full run completes.

## 5. Decision & Closeout Notes
Implemented in scaffold/smoke-test form on `feat/v2.2-mofs-baselines`. Full 25,920-eval run pending user execution in `tmux`.
