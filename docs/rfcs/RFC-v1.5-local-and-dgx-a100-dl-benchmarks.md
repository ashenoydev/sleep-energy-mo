# RFC-v1.5: Local RTX 4070 SUPER and DGX A100 Raw-Signal Deep Learning Benchmarks

## 1. Header Metadata
- **RFC ID:** `RFC-v1.5`
- **Version:** `v1.5` (retroactive engineering record for legacy `phase5a` + `phase5b`)
- **Parent Major Rollup:** [`docs/releases/v1.md`](../releases/v1.md)
- **Status:** `IMPLEMENTED`
- **Git Tag / Branch:** `tag: phase5a` (`56e24df`), `tag: phase5b` (`3fc2831`), archived in `tag: v1.0.0` / `main`
- **Date:** `2026-12-31` (retroactively formalized `2026-12-31`)

## 2. Motivation & Scope
- **Problem Addressed:** Reviewers require strong neural sequence and end-to-end raw-signal SOTA baselines evaluated on the **exact same `N=100` / `80,189` phase-aligned epochs and `5×3` subject-grouped splits** — with apples-to-apples energy accounting and explicit MCU Flash/SRAM/latency checks.
- **Research Question / Hypothesis:** Do end-to-end raw-signal or feature-sequence deep networks outperform shared-cost LightGBM + causal HMM under strict causality (`0 s` lookahead) and MCU deployment constraints?
- **Explicit Non-Goals:** No class-weighted STFT-UNet or non-causal SleepPPG-Net parity runs (`v2.3`), and no MESA external evaluation (`v3.1`–`v3.2`).

## 3. Methods & Technical Specification
- **Local Feature-Sequence DL (`phase5a`, `src/models/dl_feature_seq.py`):** Trained on `NVIDIA RTX 4070 SUPER` (12 GB, VRAM cap `0.85`, peak **`177.2 MB`**, `141.4 s` total):
  - `Causal1DTCN` (`0 s` lookahead, INT8 MCU-fit PASS)
  - `CNNBiGRU` (whole-night non-causal upper bound; nRF52840 SRAM `FAIL 140.1%`)
- **Verified Raw 64 Hz NPZ Export:** Tensor shape `(80189, 4, 1920)` `float16` (`311.55 MB`, `0%` NaN, SHA256 verified), matching the exact phase-aligned epochs of `v1.1`.
- **DGX A100 Raw-Signal / STFT SOTA (`phase5b`, `dgx_bundle/`):** Standalone neighbor-safe Docker bundle (`nvcr.io/nvidia/pytorch:25.04-py3`, `NVIDIA A100-SXM4-40GB`, GPUs `{0,1,2,4}` avoiding occupied GPU 3, `bf16` AMP, peak **`29,870.95 MB`**, **`3,129.87 s` / `52m10s`**):
  - `SleepPPGNet_Causal_BVP` (`0 s` lookahead)
  - `SleepPPGNet_Causal_BVP_ACC` (`0 s` lookahead)
  - `STFT_UNet_BVP_ACC` (whole-night spectrogram U-Net)

## 4. What Changed
- **Modules:** `src/models/dl_feature_seq.py`, `run_dl_local.py`, standalone `dgx_bundle/`.
- **Artifacts:** `OUTPUT_DIR/dl_baselines/` (compact metrics), raw NPZ under `DATA_DIR/` (outside Git), pulled DGX results under `dgx_results/` (outside Git).
- **CLI Stage:** `main.py --stage dl_local`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why exact `(80189, 4, 1920)` `float16` export:** Guarantees zero epoch-alignment drift between LightGBM and raw-signal DL models while cutting tensor size in half with `0%` NaN.
- **Why separate Memory Fit from `<= 500 ms` Streaming Latency:** `SleepPPGNet_Causal` fits marginally inside nRF52840 Flash (`98.3%`), yet its `1,682–1,712 ms` inference violates the `500 ms` streaming latency budget even though it finishes within a 30 s epoch.
- **Why neighbor-safe Docker GPU pinning (`{0,1,2,4}`):** Avoids colliding with another user's active workload on GPU 3 of the shared DGX node.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `metrics_dgx.json` omitted the exact GPU model string | Docker metadata exporter did not capture `torch.cuda.get_device_name(0)` | Documented exact hardware string (`NVIDIA A100-SXM4-40GB`) in `docs/hardware_eval.md` | Cross-checked in `docs/hardware_eval.md` |
| Shared DGX node had active workload on GPU 3 | Multi-tenant lab server | Pinned Docker container to GPUs `{0,1,2,4}` only | Clean `52m10s` run, zero neighbor interference |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Model | Hardware / Delay | Energy (mJ/ep) | Pooled κ₄ | Subj κ₄ | MF1 | TST MAE (m) | MCU Status (nRF52840 / Apollo4) |
|---|---|---:|---:|---:|---:|---:|---|
| `static_tier2` (Ref `v1.4`) | Cortex-M4F / `0 s` | `80.29` | **`0.3376`** | **`0.3136`** | **`0.4492`** | `45.6` | **`PASS` (`532.7 KB`) / `PASS`** |
| `Causal1DTCN` (Local) | RTX 4070S / `0 s` | `82.01` | `0.2715` | `0.2537` | `0.3905` | `55.7` | `PASS` (`47.8%/60.3%`) / `PASS` |
| `CNNBiGRU` (Local) | RTX 4070S / Night | `82.00` | `0.3106` | `0.2911` | `0.4217` | `55.1` | nRF SRAM **`FAIL (140.1%)`** / PASS |
| `SleepPPGNet_Causal_BVP` | DGX A100 / `0 s` | `94.29` | `0.2704` | `0.2433` | `0.3277` | `55.6` | nRF Fl `98.3%` / Lat **`1,682 ms FAIL`** |
| `SleepPPGNet_Causal_BVP_ACC` | DGX A100 / `0 s` | `94.70` | `0.3100` | `0.2722` | `0.3427` | **`45.1`** | nRF Fl `98.3%` / Lat **`1,712 ms FAIL`** |
| `STFT_UNet_BVP_ACC` | DGX A100 / Night | `82.34` | `0.3241` | `0.3117` | `0.3458` | `51.2` | nRF **`FAIL`** (`118.7%/1,484%`) / Apollo4 **`FAIL`** (`375%`) |

## 8. Honest Limitations, Negative Results & Handoff
- **Rare-Class Macro-F1 Drop:** Raw-signal DL baselines lost `~0.09–0.10` Macro-F1 vs. LightGBM+HMM on rare Deep (N3) / REM stages; `v2.3` will test class-weighted `STFT-UNet` and non-causal `SleepPPG-Net` parity.
- **Latency / Memory Wall:** Every DGX baseline either fails the `<= 500 ms` streaming latency budget (`SleepPPGNet_Causal`) or hard SRAM limits (`STFT_UNet`).
- **Handoff to `v1.6`:** All 11 benchmark methods now share identical `80,189` phase-aligned epochs and `5×3` splits, ready for formal subject-level statistical testing and publication artifact generation.
