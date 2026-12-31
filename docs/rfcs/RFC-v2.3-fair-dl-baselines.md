# RFC-v2.3: Fair Non-Strawman DGX A100 Deep Learning Baselines

## 1. Header Metadata
- **RFC ID:** `RFC-v2.3`
- **Version:** `v2.3`
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `PROPOSED`
- **Git Tag / Branch:** `branch: feat/v2.3-fair-dl-baselines` (planned)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** In `v1.5` (`phase5b`), raw-signal DGX baselines (`SleepPPGNet_Causal_*`, `STFT_UNet_BVP_ACC`) suffered `~0.09–0.10` Macro-F1 loss on rare Deep (N3) and REM stages relative to LightGBM+HMM. Reviewers may ask whether unweighted loss or strict causality unfairly handicapped neural baselines.
- **Research Question / Hypothesis:** Do class-weighted `STFT-UNet` and non-causal `SleepPPG-Net` upper bounds close the Macro-F1 gap against LightGBM+HMM on identical `80,189` phase-aligned DREAMT epochs (3-class and 4-class parity)?
- **Explicit Non-Goals:** MESA remains untouched until `v3.1`; no MCU deployment claim for non-causal / >500 ms models.

## 3. Methods & Technical Specification
- **Models & Parity Conditions (`dgx_bundle/`):**
  - Class-weighted `STFT_UNet_BVP_ACC` (mitigating rare N3/REM collapse).
  - Non-causal `SleepPPGNet_NonCausal_BVP_ACC` (upper-bound check separating causality penalty from representation capacity).
  - Both `primary_4class` and `secondary_3class` parity evaluation on the exact `5×3` SGKF splits (`6b0000a3...`).
- **Causality & Accounting:** Clearly tag non-causal models as `Whole-Night Upper Bound`; retain apples-to-apples analytical energy and MCU Flash/SRAM/latency reporting.
- **Compute:** Shared DGX `NVIDIA A100-SXM4-40GB`, neighbor-safe Docker (`nvcr.io/nvidia/pytorch:25.04-py3`, avoiding occupied GPUs), `bf16` AMP.

## 4. What Changed
- *Planned:* Updated `dgx_bundle/` training scripts, compact pulled summaries in `dgx_results/` (outside Git), updated DL metrics table.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why test class weighting & non-causal upper bounds:** Directly neutralizes the "strawman baseline" reviewer objection by showing strongest-reasonable neural baselines under both causal and non-causal regimes.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
*No functional bugs yet (`PROPOSED`). Capture exact GPU model string (`torch.cuda.get_device_name(0)`) inside `metrics_dgx.json` to avoid the `v1.5` metadata omission.*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | `v1.5` Ref (`STFT_UNet` / `SleepPPGNet`) | `v2.3` Fair DL Parity | Delta | Source Artifact |
|---|---:|---:|---:|---|
| `STFT_UNet_BVP_ACC` MF1 / κ₄ | `0.3458` / `0.3241` | `PENDING` | `PENDING` | `dgx_results/` |
| `SleepPPGNet_NonCausal_BVP_ACC` MF1 / κ₄ | — | `PENDING` | `PENDING` | `dgx_results/` |

## 8. Honest Limitations, Negative Results & Handoff
- **Open Risk:** Non-causal and class-weighted variants may still exceed `nRF52840` SRAM/latency limits; report memory vs. latency failure transparently.
- **Handoff to `v2.4`:** Final DL frontier locks before embedded runtime profiling and PPK2 bench harness.
