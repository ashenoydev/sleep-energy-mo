# RFC-v3.3: DGX Deep Learning Sanity Audit and Strong Offline Reference

## 1. Header Metadata
- **RFC ID:** `RFC-v3.3`
- **Version:** `v3.3` (`IMPLEMENTED (v3.3.0)`)
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `IMPLEMENTED (v3.3.0)`
- **Git Tag / Branch:** `branch: feat/v3.3-dl-sanity-and-reference`
- **Date:** `2027-01-01`
- **Verified Hardware & Outputs:** `NVIDIA A100-SXM4-40GB` (`3,634.43 s`, peak VRAM `6,956.45 MB`), `OUTPUT_DIR/dl_baselines_v3/{audit_diag_v3.json,flops_dgx_v3.json,metrics_dgx_v3.json,oof_preds_dgx_v3.parquet}` (`80,189` ep / `100` subj / `0` nulls / `0` `.pt` checkpoints in `Light_Outputs/`, `NPZ SHA256: 57a527b6...`).

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review flagged an unresolved anomaly in `v1.5` / `v2.3` DGX A100 raw-signal DL baselines: standard CE `SleepPPGNet_NonCausal_BVP_ACC` predicted `0` Deep and `0` REM epochs (`0.000/0.000` F1), and even `inv_sqrt_ce` class-weighted `STFT_UNet_Weighted` collapsed to **`0.000` Deep F1 / `0.007` REM F1** (`SleepPPGNet_Causal_Weighted`: `0.009 / 0.047`, `ECE=0.1137`). Reviewers required proof that this was not a data/label/gradient bug, a properly tuned fair re-run, and a strong non-causal offline reference on the exact same 100 DREAMT subjects.
- **Research Question / Hypothesis:** Run a forensic pre-training audit (`--mode v3_audit_diag`), verify 1-batch overfitting (`MF1 >= 0.90` in `<= 200` steps), retrain tuned `STFT_UNet_v3_Tuned` and strictly causal `SleepPPGNet_Causal_v3_Tuned` with stronger clipped inverse-frequency focal loss + inner-val Macro-F1 early stopping, and benchmark a high-capacity non-causal `BiGRU_MultiScale_ResNet_Offline` reference (`OFFLINE_REF / MCU_FAIL`) alongside published pretrained references (`WatchSleepNet`, `Sleep Medicine 2024`).
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Frozen `v1.5` (`dl_baselines/`) and `v2.3` (`dl_baselines_v2/`) artifacts remain completely intact.

## 3. Methods & Technical Specification
- **Pre-Training Forensic Audit (`--mode v3_audit_diag`):**
  1. Verified `dreamt_raw_64hz_f16.npz` (`SHA256: 57a527b6...`, `80,189 x 4 x 1920`, `0` NaNs) and exact `y5 -> y4` cross-tab (`W: 20,144`, `N1+N2->Light: 48,928`, `N3->Deep: 2,704`, `R->REM: 8,413`).
  2. Dumped exact 4×4 confusion matrices and posterior stats from `oof_preds_dgx_v2.parquet`.
  3. Inspected `STFT_UNet` spectrogram statistics (unnormalized vs. per-night per-channel standardized log-STFT) and backward gradient norms (`zero_grad_params == 0`).
  4. Ran a **1-batch overfit sanity test** on a real 4-class batch from the NPZ asserting both `STFT_UNet_v3_Tuned` and `SleepPPGNet_Causal_v3_Tuned` achieve `MF1 >= 0.90` in `<= 200` steps.
- **Tuned Fair DL Parity & Offline Reference (`--mode v3_fair`, exact 5 outer folds, `N=100, 80,189` ep):**
  - `inv_freq_focal` (`power=0.85, max_ratio=12.0, gamma=2.0`, `label_smoothing=0.0`, fit strictly on outer-train subjects only): raises Deep/Light weight ratio from `4.25×` (`v2.3` `inv_sqrt`) to `11.72×`, and REM/Light from `2.41×` to `4.47×`.
  - Inner-val **Macro-F1 early stopping** (`epochs=70, patience=18`), warmup + cosine annealing, grad clipping `1.0`, and fold-isolated inner-val temperature scaling.
  - **`STFT_UNet_v3_Tuned` (`NONCAUSAL_DL_TUNED`):** Per-night per-channel log-STFT standardization (`mean=-0.00268, std=0.97602, clip [-8, 8]`).
  - **`SleepPPGNet_Causal_v3_Tuned` (`CAUSAL_DL_TUNED`):** Identical 773k-param causal architecture (`max_abs_diff_past_le_t = 0.0`, `0 s` delay).
  - **`BiGRU_MultiScale_ResNet_Offline` (`OFFLINE_REF / MCU_FAIL`):** 2.11M-param multi-scale 1D ResConv (`k=3,7,15`) + SE channel attention + 2-layer bidirectional GRU (`hidden=192`) over the full night (`decision_delay_sec="whole_night"`).
  - Neighbor-safe DGX Docker execution (`--gpus '"device=<IDLE_GPU>"' --cpus="16" --memory="64g" --shm-size=16g`, `num_workers <= 8`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

## 4. What Changed
- **Code Added / Modified:**
  - `dgx_bundle/train_raw_sota.py`: Added `MODEL_CHOICES_V3`, `compute_inv_freq_class_weights`, `inv_freq_focal`, `STFTUNet2D(normalize_spec=True)`, `BiGRUMultiScaleResNetOffline` (with `enc_chunk_size=128` + `torch.utils.checkpoint.checkpoint`), `--mode v3_audit_diag`, `--mode v3_fair`, `--resume` strict checkpoint reload + per-model progress JSONs, and explicit `gc.collect(); torch.cuda.empty_cache()`.
  - `dgx_bundle/run_dgx_v3.sh`: Neighbor-safe DGX A100 container runner (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--resume` default, writes exclusively to `results_v3/` and `logs_v3/`).
  - `dgx_bundle/dgx_sync.sh`: Added `pull_results_v3` and `mirror_light_v3` (zero `.pt` checkpoints copied to `Light_Outputs/`).
  - `tests/test_dgx_v3_audit.py`: 7 unit tests (causality, `inv_freq` weights, NPZ class mapping, 1-batch overfit for both models, offline-ref MCU FAIL, full-night `T=1200` VRAM stress test on RTX 4070S, `--resume` parity).
- **Generated Artifacts:** `OUTPUT_DIR/dl_baselines_v3/{audit_diag_v3.json,flops_dgx_v3.json,metrics_dgx_v3.json,oof_preds_dgx_v3.parquet}`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why forensic audit before retraining:** Disproved data/label/gradient corruption first (`1-batch MF1=1.0000 @ step 10` for both models), pinpointing the exact optimization causes of `v2.3` collapse.
- **Why `GroupNorm` chunked gradient checkpointing for `BiGRU_MultiScale_ResNet_Offline`:** Because `epoch_enc` and stems use strictly per-sample `nn.GroupNorm` (zero `BatchNorm1d` cross-epoch stats), chunking `x_flat` at `128` epochs with `checkpoint(..., use_reentrant=False)` is mathematically identical while cutting VRAM by **`>33×`** (`>39.39 GiB` OOM → `1,205 MB` local / `6,956 MB` A100 peak).
- **Alternatives Rejected:** Dropping `BiGRU_MultiScale_ResNet_Offline` after OOM; truncating night lengths; leaking outer-fold test stats into class weights or calibration; fabricating numerical values for `WatchSleepNet`.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `v2.3` `STFT_UNet_Weighted` Deep/REM collapse (`0.000 / 0.007`; pred `345 D / 131 R`) & `NonCausal` CE (`0 D / 0 R`) | **4 forensic causes (0 data/label/grad bugs):** (1) weak `inv_sqrt` weights (`D/L=4.25×` vs `18.1×` rarity; `R/L=2.41×` vs `5.8×`), (2) early-stopping on majority-dominated `subj_k4` (Fold 1 stopped at ep 3, Fold 2 at ep 11), (3) `label_smoothing=0.03` damping rare-class logits, (4) unnormalized log-STFT magnitudes (`mean=0.207, max=5.66`) | `inv_freq_focal` (`D/L=11.72×, R/L=4.47×, γ=2.0`), `label_smoothing=0.0`, inner-val `Macro-F1` early stopping, per-night per-channel log-STFT standardization | 1-batch overfit PASS: `STFT_UNet` & `SleepPPGNet` both **`MF1=1.0000 @ step 10/200`**, `zero_grad=0` (`test_single_batch_overfit_stft_unet_and_sleepppgnet`) |
| `BiGRU_MultiScale_ResNet_Offline` `torch.OutOfMemoryError` (`>39.39 GiB`) on first A100 batch (`train_raw_sota.py:1218`) | `encode_epochs(x_flat)` pushed all `bsz * T` (`16 * 1200 = 19,200`) epochs through 3 parallel stems + ResConv+SE simultaneously | Chunked `x_flat` at `enc_chunk_size=128` with `grad_checkpoint(..., use_reentrant=False)` (mathematically exact since `epoch_enc` uses `nn.GroupNorm`), explicit `gc.collect()` + `torch.cuda.empty_cache()`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Local RTX 4070S `T=1200, bsz=16, bf16` stress test: **`1,205.37 MB`** (`test_bigru_full_night_vram_stress_cuda`); A100 full run peak **`6,956.45 MB`** |
| Re-running 10 completed `STFT_UNet`/`SleepPPGNet` folds after `BiGRU` OOM would waste ~45 min A100 | Prior runner lacked strict checkpoint-verified resume + per-model progress persistence | Added `--resume` (`resume_one_model_fold`: strict `state_dict` check, skip train, re-run inner-val temp cal + outer-test OOF) + `progress_<model>_v3.json` | `test_resume_checkpoint_reproduces_identical_oof_probs` + live `v3_fair --resume` smoke (`7.94 s`, exact metric match) |

## 7. Verified Quantitative Results & Delta vs. Prior Version (`v2.3` vs. `v3.3`, `N=100`, `80,189` Epochs)
| Model | Role / Delay | Loss | 4c `κ₄` (Δ vs v2.3) | 4c `MF1` (Δ vs v2.3) | `W / L / D / R` F1 | 3c `κ₃ / MF1` | `TST MAE` | `ECE` pre→post | `mJ/ep` | nRF Mem / Lat / Ap4 Mem |
|---|---|---|---|---|---|---|---|---|---|---|
| `STFT_UNet_Weighted` (`v2.3`) | Non-causal / whole-nt | `inv_sqrt_ce` | `0.31021` | `0.34254` | `0.595 / 0.767 / 0.000 / 0.007` | `0.34712 / 0.46628` | `47.39 m` | `0.1410→0.0494` | `82.343` | FAIL / PASS (`464ms`) / FAIL |
| **`STFT_UNet_v3_Tuned` (`v3.3`)** | Non-causal / whole-nt | `inv_freq_focal` | `0.22179` (`-0.08842`) | **`0.38461`** (**`+0.04207`**) | `0.582 / 0.575 / `**`0.154`**` / `**`0.228`** | `0.31126 / `**`0.49125`** | `57.23 m` | `0.0828→0.0710` | `82.343` | FAIL / PASS (`464ms`) / FAIL |
| `SleepPPGNet_Causal_Wtd` (`v2.3`) | Causal / `0 s` | `inv_sqrt_ce` | `0.31135` | `0.35506` | `0.603 / 0.761 / 0.009 / 0.047` | `0.34695 / 0.47432` | `46.49 m` | `0.1690→0.1137` | `94.697` | PASS / FAIL (`1712ms`) / PASS |
| **`SleepPPGNet_Causal_v3_Tuned` (`v3.3`)** | Causal / **`0 s` (`Δ=0.0`)** | `inv_freq_focal` | `0.23998` (`-0.07137`) | **`0.38915`** (**`+0.03409`**) | `0.597 / 0.576 / `**`0.098`**` / `**`0.285`** | `0.28773 / `**`0.51059`** | `53.95 m` | `0.0910→`**`0.0822`** | `94.697` | PASS / FAIL (`1712ms`) / PASS |
| **`BiGRU_MultiScale_ResNet_Offline` (`v3.3`)** | **`OFFLINE_REF`** / whole-nt | `inv_freq_focal` | `0.26977` | **`0.42878`** (`+0.08266` vs v2 NC) | `0.624 / 0.557 / `**`0.224`**` / `**`0.309`** | `0.33542 / `**`0.53724`** | `55.10 m` | `0.0473→0.0543` | `140.182` | **FAIL / FAIL (`6307ms`) / FAIL** |
| *Anchor:* `static_tier2` (`v1.4/v3.1` LGBM+HMM) | Causal / `0 s` | `CE` | **`0.33703`** | **`0.44920`** | — | — | `45.63 m` | `0.0462` | `80.29` | **PASS / PASS (`14.96ms`) / PASS** |

- **Key Scientific Finding:** `v2.3` rare-stage collapse is **completely eliminated** in `v3.3`: `STFT_UNet` Deep/REM F1 rose `0.000/0.007 → 0.154/0.228`, `SleepPPGNet_Causal` rose `0.009/0.047 → 0.098/0.285` (with ECE improved `0.114 → 0.082`), and the high-capacity non-causal `BiGRU_MultiScale_ResNet_Offline` reference reached **`MF1=0.42878` (`D=0.224, R=0.309`)**. However, even the 2.11M-param non-causal offline DL reference remains below causal `static_tier2` (`0.33703` κ₄ / `0.4492` MF1) and fails both MCU memory and latency, confirming that on small cohorts (`N=80` train subjects, `49/100` zero-N3), engineered causal physiological features + HMM remain strictly stronger and Pareto-dominant on the accuracy–energy–memory frontier.

## 8. Honest Limitations, Negative Results & Handoff
- **Precision–Recall / κ₄–MF1 Trade-off:** Stronger `inv_freq_focal` weighting raised `Deep/REM` F1 dramatically (`+0.089` to `+0.238`) but shifted decision boundaries away from majority `Light`, lowering pooled `κ₄` (`-0.071` to `-0.088`) and increasing `TST MAE` (`+7.5` to `+9.8 min`). Report **both** `v2.3` (`κ₄`-optimized) and `v3.3` (`MF1`-balanced) transparently in the paper.
- **Small-Cohort Caveat:** Training raw-signal DL from scratch on `N=80` subjects remains data-limited compared to large-cohort pretrained PPG models (`WatchSleepNet`, `Sleep Medicine 2024`; no unverified external numbers inserted here).
- **Handoff to `v3.4`:** Feed audited `v2.3` + `v3.3` parity tables and `BiGRU_MultiScale_ResNet_Offline` offline reference directly into `v3.4.0` stats, figures, LaTeX tables, DOI verification, and immutable `v3.4.0` freeze ([`RFC-v3.4`](RFC-v3.4-stats-precision-citations-and-v3-freeze.md)).
