# RFC-vX.Y: <Concise Engineering Title>

## 1. Header Metadata
- **RFC ID:** `RFC-vX.Y`
- **Version:** `vX.Y` (freeze tags advance monotonically, e.g. `v2.5.0`, `v3.4.0`, `v4.2.0` — never backwards)
- **Parent Major Rollup:** `docs/releases/vX.md` (replace `vX` with `v1.md`, `v2.md`, `v3.md`, `v4.md`, ...)
- **Status:** `PROPOSED | IN_PROGRESS | IMPLEMENTED | SUPERSEDED`
- **Git Tag / Branch:** `tag: vX.Y.Z` / `branch: feat/vX.Y-<slug>` (legacy `phaseN` tag if retroactive: `N/A`)
- **Date:** `YYYY-MM-DD`

## 2. Motivation & Scope
- **Problem Addressed:** State the exact engineering bottleneck, scientific limitation, or reviewer critique targeted by this version.
- **Research Question / Hypothesis:** State the falsifiable claim tested or invariant enforced.
- **Explicit Non-Goals:** List what is strictly out of scope (e.g., *MESA untouched*, *no re-run of 23 h NSGA-II/MOEA/D*, *no hardware board claims without PPK2 traces*).

## 3. Methods & Technical Specification
- **Mathematical Formulations / Objectives:** Exact equations, loss/utility functions, or statistical tests (including margins, α, bootstrap reps, and tie-breaking).
- **Architectures & Algorithms:** Model families, hyperparameters, DAG nodes, search operators, or state-machine transition rules.
- **Signal Processing & Causality Rules:** Sampling rate, filter type/causality (`0 s` lookahead unless explicitly flagged non-causal upper bound), buffer lengths, warm-up handling.
- **CV / Splitting Protocol:** Subject-grouped nested CV specification (`tr ∩ te = 0`), scaler/calibrator/threshold fitting boundary.
- **Compute & Hardware Caps:** Target device (CPU/GPU/MCU), `max_workers <= 16`, VRAM cap (`0.85`), peak RAM/VRAM, wall-clock budget, and atomic write staging (`SCRATCH_DIR -> DATA_DIR`).

## 4. What Changed
- **Code Added / Modified:** Exact paths (`src/...`, `main.py --stage ...`, `configs/...`, `tests/...`, `dgx_bundle/...`).
- **Schemas & Interfaces:** New CLI flags, JSON/CSV/Parquet schemas, or C ABI exports.
- **Generated Artifacts:** Exact output paths under `OUTPUT_DIR/...` and `DATA_DIR/...` (never commit heavy files).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Chosen Design:** Explain why this approach best satisfies accuracy, energy, causality, and reproducibility constraints.
- **Alternatives Rejected:** Concise bullet list comparing rejected options (e.g., additive cost vs. shared-cost DAG, isotonic vs. temperature scaling, masked T2 vs. `blend_t0_short_ppg`).
- **Parameter Choices:** Justify key constants, thresholds, or grid bounds (and mark any unverified IC constants `ASSUMPTION`).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `<symptom observed>` | `<root cause>` | `<exact file/logic fix>` | `<pytest / smoke test / assertion>` |

*(If no bugs were encountered in this milestone, state explicitly: "No functional bugs encountered during implementation; planned assertions listed below.")*

## 7. Verified Quantitative Results & Delta vs. Prior Version
- Include **both pooled and subject-level metrics** (where applicable), energy (`mJ/ep`, stamped `ANALYTICAL ESTIMATE` until PPK2 measured), memory/latency, runtime, and `pytest` pass count.
- Every number must trace verbatim to a verified JSON/CSV output, git log, or existing release artifact. Mark unrun future items `PENDING`.

| Metric | Prior Version (`vX.(Y-1)`) | This Version (`vX.Y`) | Delta | Source Artifact |
|---|---:|---:|---:|---|
| `<metric>` | `<before>` | `<after>` | `<diff>` | `<OUTPUT_DIR/...>` |

## 8. Honest Limitations, Negative Results & Handoff
- **Transparent Caveats:** Known weaknesses, analytical assumptions, synthetic perturbation trade-offs, or unresolved parity gaps.
- **Negative Results Retained:** Failed hypotheses or dominated variants kept for scientific honesty.
- **Handoff & Preconditions for Next Version:** Exact artifacts, frozen hashes, or open items passed forward to `vX.(Y+1)`.
