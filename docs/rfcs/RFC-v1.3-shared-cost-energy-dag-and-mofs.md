# RFC-v1.3: 13-Node Shared-Cost Energy DAG and Tri-Objective MOFS (NSGA-II & MOEA/D)

## 1. Header Metadata
- **RFC ID:** `RFC-v1.3`
- **Version:** `v1.3` (retroactive engineering record for legacy Phase 3A + Phase 3B; note no `phase3` git tag exists — commits `c141be9` and `f466698`)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** commits `c141be9` (3A), `f466698` (3B), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-29` to `2026-12-30` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Standard cost-aware feature selection sums independent per-feature costs, severely double-counting shared sensor acquisition (LED+AFE, ADC, DMA) and shared DSP intermediates (bandpass filtering, peak detection, IBI buffer). We also need multi-objective search balancing epoch error, night-level staging/TST error, and exact shared subsystem energy.
- **Research Question / Hypothesis:** Does replacing additive cost summation with a 13-node shared-cost Energy DAG substantially alter Pareto optimality rankings, and can tri-objective NSGA-II / MOEA/D discover low-energy sensor subsets that match or beat `Full-77`?
- **Explicit Non-Goals:** No dynamic epoch-by-epoch sensor switching (`v1.4`), no physical Nordic PPK2 measurements (`PENDING` until `v2.4`), and no equal-budget `25,920`-eval Random Search (`v2.2`).

## 3. Methods & Technical Specification
- **5-Component, 13-Node Shared-Cost Energy DAG (`src/energy/dag.py`):** Captures submodular sharing across acquisition, AFE/LED optical power, buffering, DSP transforms, and feature compute (`acc_only = 0.3909 mJ/ep`, `non_optical = 4.3747 mJ/ep`, `full_set = 81.9017 mJ/ep`). All datasheet constants carry the `ASSUMPTION` stamp until PDF/PPK2 verification.
- **Sensitivity & Dominance Audit (`src/energy/sensitivity.py`):** LED current sweep (`0.1–5.0 mW`), ±50% Monte Carlo cost perturbation rank-flip audit, and exact comparison of additive vs. DAG rankings across subsets.
- **Tri-Objective MOFS (`src/search/mofs.py`, `src/search/operators.py`):** Resumable nested 5-fold × 3-seed search optimizing epoch staging error, night-level TST/staging composite error, and shared DAG energy (`1,728` evals/run → `25,920` evals per optimizer; `23.05 h` total CPU wall time across optimizers). Includes ablations `A8a–A8c` (`nsga2_no_night`, `nsga2_additive`, `nsga2_no_mod_mut`).
- **MCU Constraints (`src/energy/mcu_constraints.py`):** Analytic Flash/SRAM/latency checks against `configs/mcu_profiles/nrf52840.yaml` and `apollo4.yaml`.

## 4. What Changed
- **Modules:** `src/energy/dag.py`, `src/energy/mcu_constraints.py`, `src/energy/sensitivity.py`, `src/search/operators.py`, `src/search/mofs.py`, `run_nsga2.py`, `run_moead.py`.
- **Artifacts:** `OUTPUT_DIR/energy/`, `OUTPUT_DIR/search/`, heavy checkpoints & Parquet archives under `DATA_DIR/search_checkpoints/` and `DATA_DIR/search/`.
- **Docs:** `docs/energy_model.md`, `docs/theory_propositions.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why DAG over additive per-feature cost:** Activating the first PPG feature pays the entire `+73.0 mJ/ep` optical activation cliff; adding a second PPG feature derived from the same bandpass/IBI node costs near-zero incremental energy. Additive summation hides this structure and mis-ranks subsets.
- **Why resumable checkpointing + `ProgressHeartbeat`:** Total MOFS CPU compute exceeded 23 hours; per-fold/seed checkpointing protected against crashes and enabled zero-recompute reuse in `v2.2`.
- **Why evaluate both NSGA-II and MOEA/D:** Cross-checks whether Pareto solutions depend on dominance-based crowding distance vs. decomposition-based weight vectors.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| Evaluation-budget asymmetry in `v1.0.0` Random Search | `random` ran only 1 seed (`8,239` evals) vs. 3-seed `25,920` evals for NSGA-II/MOEA/D | Explicitly disclosed in `v1.0.0` docs/limitations; **remediated in `v2.2`** (`RFC-v2.2`) | Equal-budget `random_eq25920` verified in `OUTPUT_DIR/search_v2/mofs_v2_summary.json` |
| Different HV reference points across separate `v1.0.0` runs (`[1.0,1.25,1.05]` vs. `[1.0,1.5,1.05]`) | Per-run summary defaults diverged between MOEA/D and NSGA-II | Re-benchmarked on single unified reference (`[1.0,1.5,1.05]`, `ref_front=276`) in `v2.2` | `src/search/indicators.py` & `mofs_v2_summary.json` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | `v1.2` (`Full-77`) | `v1.3` (`phase3` DAG + MOFS) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| `acc_only` / `non_optical` / `full` energy | `81.90 mJ/ep` | `0.3909` / `4.3747` / `81.9017 mJ/ep` | `+73.0 mJ/ep` Optical Cliff | `docs/releases/v1.0.0.md` / `CHANGELOG.md` |
| Additive vs. DAG Kendall-τ | — | **`0.76853`** (`28/45 = 62.2%` dom.) | Severe mis-ranking | `CHANGELOG.md` |
| `nsga2` (`25,920` evals) HV / Jaccard (`raw/mod/DSP`) | — | **`0.3127`** / `0.225 / 0.876 / 0.696` | `±50%` MC flip **`0.58%`** | `docs/PROJECT_STATE.md` |
| `moead` (`25,920` evals) HV / Jaccard (`raw/mod/DSP`) | — | **`0.3138`** / `0.270 / 1.000 / 0.830` | `±50%` MC flip **`2.01%`** | `docs/PROJECT_STATE.md` |
| `random` (`8,239` 1-seed evals) HV / Jaccard | — | `0.3059` / `— / 0.683 / 0.599` | Asymmetric (fixed `v2.2`) | `docs/PROJECT_STATE.md` |
| `static_tier2` (NSGA-II Optical) HMM κ₄ | `0.3187` | **`0.3376`** (`80.29 mJ/ep`) | **`+0.0189`** κ₄, `-1.61 mJ` | `docs/PROJECT_STATE.md` |

## 8. Honest Limitations, Negative Results & Handoff
- **Analytical Energy Stamp:** All energy numbers are `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`ASSUMPTION` IC constants; PPK2 `PENDING`).
- **Disclosed Limitation Carried Forward:** `v1.3` Random Search ran only 1 seed (`8,239` evals vs. `25,920`) and lacked `IGD+`, `ε+`, and classical comparators (`mRMR/MI/L1/RFE/CAFS`) — fully remediated in **`v2.2`**.
- **Handoff to `v1.4`:** Static tier subsets (`static_tier0`, `static_tier1`, `static_tier2` at `0.37 / 2.05 / 80.29 mJ/ep`) feed directly into the strictly causal dynamic cascade and Cortex-M4F C99 export.
