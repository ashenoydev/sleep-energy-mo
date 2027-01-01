# RFC-v3.2: SQI-Aware Bounded Dwell, Burst-Dropout Robustness, and Optical Value Audit

## 1. Header Metadata
- **RFC ID:** `RFC-v3.2`
- **Version:** `v3.2`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PLANNED`
- **Git Tag / Branch:** `branch: feat/v3.2-sqi-bounded-dwell` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review flagged two weaknesses in `v2.1` / `v2.5.0`: (1) `A11b_v2_dwell` (`52.46 mJ/ep`, κ₄=`0.32389`, `8.64` wu/nt) is a near-tie against the much simpler `A10c_time_of_night_b6` (`53.71 mJ/ep`, κ₄=`0.32331`, `1.80` wu/nt) on clean nights, and (2) `A11b_v2_dwell` suffers a steep `-0.10778` CVaR-10% drop under `20% motion+drift` (vs. `A10c` `-0.05184`), likely because unconditional `D_min=40` locking traps the optical sensor ON through corrupted PPG segments.
- **Research Question / Hypothesis:** Introducing a **strictly causal SQI-aware bounded dwell controller (`A11b_v3_sqi`)** — allowing early bailout / fallback to Tier-0 when sustained low PPG SQI occurs, plus burst-dropout testing — preserves clean-night κ₄ and REM F1 while eliminating the `-0.10778` CVaR penalty relative to `A10c`.
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Do not overfit policy parameters to synthetic perturbation profiles; use strict nested subject-grouped CV (`tr ∩ te = 0`).

## 3. Methods & Technical Specification
- **Candidate Controller (`A11b_v3_sqi`):** Strictly causal (`0 s` lookahead) 2-tier `ACC -> PPG` policy combining ultradian dwell (`D_min`) with a bounded SQI-dropout abort rule (exit optical lock early and cool down to Tier-0 on persistent poor PPG SQI, preventing wasted LED energy and corrupted blending).
- **Synthetic Stress & Burst-Dropout Suite:** Evaluate clean nights plus realistic **contiguous burst dropouts** (variable burst lengths & rates), `10%/20%/30%` motion+drift corruption, and **cold-start sensitivity** — reporting mean, median, worst-decile, and **CVaR-10%** deltas against `A10c_time_of_night_b6` and `A11b_v2_dwell`.
- **Per-Stage & Per-Endpoint Optical Value Audit:** Quantify exactly where optical PPG delivers incremental value over ACC-only (`static_tier0`), comparing `A11b_v3_sqi`, `A11b_v2_dwell`, `A10c`, and `static_tier2` on Wake/Light/Deep/REM F1, `3c` parity, and night-level trend endpoints (`TST`, `WASO`, `REM%`, `N3%`).
- **Pre-Freeze Candidate Lock:** Define the exact frozen configuration of `A11b_v3_sqi` that will become the publicly timestamped primary hypothesis (`A11b_v3_sqi` vs. `A10c`) in MESA `v4.2`.
- **Compute & Hardware Caps:** `max_workers <= 16`, atomic staging, `--smoke-test` (<30 s).

## 4. What Changed
- **Code Added / Modified:** *Planned:* extend `src/cascade/v2_policies.py` (or `v3_policies.py`), burst-dropout stress harness in `src/cascade/audits_and_robustness.py`, unit tests `tests/test_v32_sqi_dwell.py`.
- **Schemas & Interfaces:** *Planned:* `--stage cascade_v3` outputs under `OUTPUT_DIR/cascade_v3/`.
- **Generated Artifacts:** *Planned:* `OUTPUT_DIR/cascade_v3/v3_cascade_summary.json`, burst-dropout & CVaR tables.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why SQI-bounded dwell instead of unconditional `D_min=40`:** Prevents keeping PPG powered when motion/drift destroys signal quality, directly targeting the `v2.1` `-0.10778` CVaR failure mode.
- **Why compare explicitly against `A10c`:** `A10c` is a strong, low-switching, lower-CVaR clock baseline (`1.80` wu/nt); adaptive scheduling must justify its added complexity under both clean and stressed conditions.
- **Alternatives Rejected:** Oracle SQI gating using future epochs (non-causal); tuning on MESA (forbidden).

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `v2.1` `A11b_v2_dwell` `20% motion+drift` CVaR-10% = `-0.10778` vs. `A10c` `-0.05184` | Unconditional dwell lock held optical tier ON during corrupted segments | Design SQI-aware bounded early-exit rule (`A11b_v3_sqi`) | `PENDING` (`tests/test_v32_sqi_dwell.py`) |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Policy (`60%` target) | `v2.5.0` Clean κ₄ | `v2.5.0` `20%` M+D CVaR-10% | `v3.2` Clean κ₄ | `v3.2` Burst/M+D CVaR-10% |
|---|---:|---:|---:|---:|
| `A10c_time_of_night_b6` | `0.32331` (`53.71 mJ`) | `-0.05184` | `PENDING` | `PENDING` |
| `A11b_v2_dwell` | `0.32389` (`52.46 mJ`) | `-0.10778` | `PENDING` | `PENDING` |
| **`A11b_v3_sqi`** | — | — | `PENDING` | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Honest Near-Tie Disclosure:** If `A11b_v3_sqi` improves robustness without clearly beating `A10c` on clean-night κ₄, report both regimes honestly rather than overclaiming dominance.
- **Handoff to `v3.3` & `v4.2`:** Locks `A11b_v3_sqi` definition for final `v3.4.0` stats and `v4.2` MESA hypothesis registration.
