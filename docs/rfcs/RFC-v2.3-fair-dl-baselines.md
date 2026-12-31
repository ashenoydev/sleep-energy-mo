# RFC-v2.3: Fair Non-Strawman DGX A100 Deep Learning Baselines

## 1. Header Metadata
- **RFC ID:** `RFC-v2.3`
- **Version:** `v2.3`
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `IMPLEMENTED (v2.3.0)`
- **Git Tag / Branch:** `branch: feat/v2.3-fair-dl-benchmarks` (tag `v2.3.0` pending commit)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** In frozen `v1.5` (`phase5b`, `OUTPUT_DIR/dl_baselines/metrics_dgx.json`), all three raw-signal DGX baselines (`SleepPPGNet_Causal_BVP`, `SleepPPGNet_Causal_BVP_ACC`, `STFT_UNet_BVP_ACC`) trained with unweighted cross-entropy completely collapsed on rare Deep (`N3`, `2,704/80,189 = 3.37%`) and REM (`8,413/80,189 = 10.49%`) epochs (`precision=0.0, recall=0.0, f1=0.0` for both stages), producing `MF1=0.32771–0.34578` versus `0.4426` (`Full-77` LightGBM+HMM) and `0.43228` (`v2.1.0 A11b_v2_dwell`). Four fairness critiques remained open:
  1. Unweighted CE creates a rare-stage strawman compared to class-weighted DREAMT protocols.
  2. Strict causality (`0 s` lookahead) confounds architectural capacity vs. bidirectional whole-night context in `SleepPPG-Net` (IEEE JBHI 2023).
  3. 3-class (`Wake/NREM/REM`) parity vs. WatchSleepNet-style evaluations requires both pooled and subject-wise reporting.
  4. `v1.5` `metrics_dgx.json` omitted the exact GPU model string (`torch.cuda.get_device_name(0)`).
- **Research Question / Hypothesis:** On the exact same 5 frozen outer subject folds and `dreamt_raw_64hz_f16.npz` (`SHA256: 57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83`), how do (a) inverse-sqrt class-weighted loss (`SleepPPGNet_Causal_Weighted`, `STFT_UNet_Weighted`) and (b) bidirectional symmetric dilated residual convolutions (`SleepPPGNet_NonCausal_BVP_ACC`) alter 4-class and 3-class accuracy, rare-stage recall, calibration (`ECE`), memory, latency (`<=500 ms`), and analytical energy?
- **Explicit Non-Goals:**
  - NSRR MESA remains strictly untouched until `v2.5.0` Freeze.
  - Existing `v1.5` DGX outputs (`results/`, `OUTPUT_DIR/dl_baselines/`) are kept intact and untouched.
  - Never claim to "beat raw-signal SOTA on accuracy"; frame strictly as a **matched-cohort causal vs. non-causal embedded accuracy-energy-memory frontier**.
  - No hardware power claims (`PPK2 = PENDING`; energy stamped `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`).

## 3. Methods & Technical Specification
- **Models (`--mode v2_fair` in `dgx_bundle/train_raw_sota.py`):**
  1. `SleepPPGNet_Causal_Weighted` (`BVP+ACC`, 4 ch, strictly causal left-only padding, `decision_delay_sec=0`, causality self-test `max_abs_diff_past_le_t = 0.0`, causal online 1-ep warmup standardization, inverse-sqrt class-weighted CE fit strictly on outer-fold training subjects).
  2. `STFT_UNet_Weighted` (`BVP+ACC`, 4 ch, whole-night 2D log-STFT U-Net, non-causal, `decision_delay_sec="whole_night"`, non-causal perturbation `0.63618445 > 1e-4`, whole-night standardization, inverse-sqrt class-weighted CE fit strictly on outer-fold training subjects).
  3. `SleepPPGNet_NonCausal_BVP_ACC` (`BVP+ACC`, 4 ch, symmetric / bidirectional dilated residual convolutions closer to IEEE JBHI 2023, non-causal, `decision_delay_sec="whole_night"`, non-causal perturbation `0.14605886 > 1e-4`, whole-night standardization, unweighted CE for exact 1-factor causal vs. non-causal comparison against `v1.5` `SleepPPGNet_Causal_BVP_ACC`; matches 773,156 params and 36,528,640 MACs/ep 1-to-1).
- **Inverse-Sqrt Class Weighting (Zero Leakage):** For each outer fold's training subjects only (`tr_nights`, strictly excluding inner-val and outer-test subjects), compute class counts $n_c$ for $c \in \{0,1,2,3\}$:
  $$w_c^{\text{raw}} = \left(\frac{N}{K \cdot \max(n_c, 1)}\right)^{1/2}, \quad w_c = \frac{w_c^{\text{raw}}}{\frac{1}{K}\sum_{j=0}^{K-1} w_j^{\text{raw}}}$$
  Actual fold weights logged in `metrics_dgx_v2.json` ranged `[0.648–0.685, 0.400–0.465, 1.770–1.947, 1.005–1.100]` for `[W, Light, Deep, REM]`. Optional focal loss (`--loss focal`, $\gamma=2.0$) implemented and unit-tested.
- **Calibration & 3-Class Collapse:**
  - Temperature scaling $T^*$ fit via NLL minimization strictly on each outer fold's inner validation split (`va_nights`) and applied to outer test logits.
  - 3-class probabilities (`W`, `NREM`, `R`) collapse calibrated 4-class probabilities via $p_{\text{NREM}} = p_{\text{Light}} + p_{\text{Deep}}$.
  - Exported BOTH `primary_4class` and `secondary_3class` pooled + subject-wise `cohen_kappa`, `macro_f1`, per-stage P/R/F1, `TST MAE`, `ECE`/`Brier`.
- **Memory vs. Latency Separation & Analytical Energy:**
  - Exact per-epoch MACs/FLOPs via forward hooks; separated `memory_status` (Flash/SRAM fit on `nRF52840` and `Apollo4`, `INT8`/`FP32`) from `latency_status_500ms` (`est_epoch_latency_ms_nrf52840 <= 500.0`).
  - Raw-signal 5-component analytical energy (`mJ/ep`) bills only active raw sensors (PPG + ACC), optional STFT FFT DSP ops (U-Net only), classifier inference FLOPs, and idle power.
- **CV / Splitting Protocol:** Exact frozen 5 outer subject-grouped folds (`outer_fold` embedded in `dreamt_raw_64hz_f16.npz`; inner 80/20 subject split per fold with `seed + fold_idx * 101`; `tr ∩ va = ∅`, `tr ∩ te = ∅`, `va ∩ te = ∅`).
- **Compute & Hardware (Verified DGX A100 Run):**
  - GPU: **`NVIDIA A100-SXM4-40GB`** (`cuda`, `bfloat16` AMP, driver `535.247.01`, neighbor-safe single-GPU Docker `nvcr.io/nvidia/pytorch:25.04-py3`, avoiding GPU 3).
  - Wall-clock runtime: **`3,270.82 s`** (`54.5 min`), peak VRAM: **`29,869.58 MB`**.

## 4. What Changed
- **Code Added / Modified:**
  - `dgx_bundle/train_raw_sota.py`: Added `--mode {v1_legacy,v2_fair}`, `--loss {auto,ce,inv_sqrt_ce,focal}`, `--focal-gamma`, `SymmetricTCNBlock`, `SleepPPGNetNonCausal`, `compute_inv_sqrt_class_weights`, `focal_cross_entropy`, exact `gpu_name` capture, explicit `latency_status_500ms` / `memory_status` separation, `framing_note`, and isolated `v2` output filenames.
  - `dgx_bundle/run_dgx_v2.sh`: Neighbor-safe container runner writing strictly to `results_v2/` and `logs_v2/` with live `python3 -u ... | tee` and `chown` exit trap.
  - `dgx_bundle/dgx_sync.sh`: Extended with `pull_results_v2` and `mirror_light_v2` (copies ONLY compact JSONs + `oof_preds_dgx_v2.parquet` into `OUTPUT_DIR/dl_baselines_v2/`; zero `.pt` checkpoints).
  - `tests/test_dgx_v2_fair.py`: 5 new tests verifying causality/non-causality perturbations, 3-class probability collapse, inverse-sqrt weight fold isolation, focal/weighted CE gradients, and memory vs. latency separation + MACs parity.
- **Verified Light Outputs (`OUTPUT_DIR/dl_baselines_v2/`):**
  - `metrics_dgx_v2.json` (`41 KB`), `flops_dgx_v2.json` (`16 KB`), `oof_preds_dgx_v2.parquet` (`12 MB`, shape `(80189, 36)`, `100` unique subjects, `0` nulls, folds `[0, 1, 2, 3, 4]`, `SHA256: 57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83`).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Chosen Design:** Inverse-sqrt class weighting (`(N/(K*n_c))^0.5`, mean-normalized) keeps rare-stage gradients active without severe Wake/Light precision collapse under DREAMT's `3.37%` N3 prevalence. Training `SleepPPGNet_NonCausal_BVP_ACC` with unweighted CE cleanly decouples the **causality gap** from the **loss-weighting effect** against `v1.5` `SleepPPGNet_Causal_BVP_ACC`.
- **Alternatives Rejected:**
  - *Overwriting `results/` (`metrics_dgx.json`):* Rejected to preserve immutable `v1.5` provenance.
  - *Using `--gpus all` or `--ipc=host`:* Rejected for shared DGX neighbor safety and to avoid GPU 3 display card.
  - *Mirroring `.pt` checkpoints into `Light_Outputs/`:* Rejected to respect Syncthing lightweight boundary rules.
- **Parameter Choices:** `gamma=2.0` (standard focal default); `500.0 ms` per 30 s epoch MCU real-time latency gate; `ASSUMPTION` nRF52840 / Apollo4 IC constants inherited verbatim from `dgx_bundle/energy_constants.json`.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `v1.5` `metrics_dgx.json` omitted exact GPU model string | Only `device: "cuda"` was serialized | Recorded `gpu_name` via `torch.cuda.get_device_name(0)` | Verified `"gpu_name": "NVIDIA A100-SXM4-40GB"` in `metrics_dgx_v2.json` |
| `v1.5` DL models collapsed to `0.0` Deep/REM F1 | Unweighted CE under `3.37%` N3 / `10.49%` REM prevalence | Added fold-isolated `inv_sqrt_ce` weighting + optional focal loss | `tests/test_dgx_v2_fair.py::test_inv_sqrt_weights_fold_isolated_and_normalized` |
| Combined pass/fail obscured memory vs. latency failure | `mcu_fit_checks` combined only Flash/SRAM into `status`, burying `1,712 ms` latency | Added explicit `memory_status`, `pass_latency_500ms`, and `latency_status_500ms` | `tests/test_dgx_v2_fair.py::test_memory_vs_latency_separation_and_macs_parity` |

## 7. Verified Quantitative Results & Delta vs. Prior Version
*Verified verbatim from `OUTPUT_DIR/dl_baselines/metrics_dgx.json` (`v1.5`) and `OUTPUT_DIR/dl_baselines_v2/metrics_dgx_v2.json` (`v2.3`, `NVIDIA A100-SXM4-40GB`, `3,270.82 s`, `N=100`, `80,189` epochs, `0` nulls). Energy is `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`PPK2=PENDING`).*

| Model | Loss / Causality | 4c Pooled κ₄ (Subj κ₄±SD) | 4c MF1 (Subj MF1) | Deep / REM F1 (4c) | 3c Pooled κ₃ / MF1 (Subj κ₃ / MF1) | TST MAE (m) | ECE raw→cal | mJ/ep | nRF INT8 Mem / Lat (`<=500ms`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `SleepPPGNet_Causal_BVP` (`v1.5`) | CE / Causal `0s` | `0.27041` (`0.24333±0.15384`) | `0.32771` (`0.31370`) | `0.000` / `0.000` | `0.29966` / `0.44558` (`0.26857` / `0.42654`) | `55.61` | `0.0317→0.0314` | `94.29` | PASS / FAIL (`1682.0 ms`) |
| `SleepPPGNet_Causal_BVP_ACC` (`v1.5`) | CE / Causal `0s` | `0.30995` (`0.27217±0.15551`) | `0.34269` (`0.32892`) | `0.000` / `0.000` | `0.34132` / `0.46546` (`0.29860` / `0.44678`) | `45.14` | `0.0360→0.0256` | `94.70` | PASS / FAIL (`1712.3 ms`) |
| `STFT_UNet_BVP_ACC` (`v1.5`) | CE / Whole-night | `0.32414` (`0.31171±0.15096`) | `0.34578` (`0.33914`) | `0.000` / `0.000` | `0.35680` / `0.46958` (`0.34171` / `0.46068`) | `51.21` | `0.0251→0.0161` | `82.34` | FAIL / PASS (`464.2 ms`) |
| **`SleepPPGNet_Causal_Weighted` (`v2.3`)** | `inv_sqrt_ce` / Causal `0s` | `0.31135` (`0.27047±0.16755`) | **`0.35506`** (`0.33013`) | `0.009` / `0.047` | `0.34695` / **`0.47432`** (`0.30126` / `0.44812`) | `46.49` | `0.1690→0.1137` | `94.70` | PASS / FAIL (`1712.3 ms`) |
| **`STFT_UNet_Weighted` (`v2.3`)** | `inv_sqrt_ce` / Whole-night | `0.31021` (`0.29752±0.16036`) | `0.34254` (`0.33399`) | `0.000` / `0.007` | `0.34712` / `0.46628` (`0.33143` / `0.45539`) | `47.39` | `0.1410→0.0494` | `82.34` | FAIL / PASS (`464.2 ms`) |
| **`SleepPPGNet_NonCausal_BVP_ACC` (`v2.3`)** | CE / Whole-night | **`0.32602`** (`0.29266±0.17354`) | `0.34612` (`0.33289`) | `0.000` / `0.000` | **`0.35878`** / `0.47043` (`0.32212` / `0.45227`) | `50.44` | `0.0313→0.0172` | `94.70` | PASS* / FAIL (`1712.3 ms`) |

*Key Verified Deltas (`v2.3` vs `v1.5` matched baselines):*
- **Causality Gap (unweighted `BVP+ACC` SleepPPG-Net, non-causal − causal):** Pooled κ₄ **`+0.01607`**, Subj κ₄ **`+0.02049`**, Pooled κ₃ **`+0.01746`**, Subj κ₃ **`+0.02352`**, MF1 4c `+0.00343`, TST MAE **`+5.30 m` worse**; whole-night embedding buffer pushes nRF52840 INT8 SRAM from `57.81%` to **`98.63%`** (latency still FAIL at `1,712.28 ms`).
- **Class-Weighting Effect (causal `BVP+ACC` SleepPPG-Net, `inv_sqrt_ce` − `ce`):** Pooled κ₄ `+0.00140`, MF1 4c **`+0.01237`** (Deep F1 `0.0→0.00923`, REM F1 `0.0→0.04719`), MF1 3c **`+0.00886`**, ECE degraded **`+0.08815`** (`0.02558→0.11373`).
- **Class-Weighting Effect (`STFT_UNet`, `inv_sqrt_ce` − `ce`):** Pooled κ₄ **`-0.01393`**, MF1 4c **`-0.00324`** (Deep remained `0.0`, REM F1 `0.00726`), TST MAE improved **`-3.82 m`**, ECE degraded **`+0.03332`** (`0.01609→0.04941`).
- **Matched-Cohort Context vs. Tabular LightGBM+HMM:** Even non-causal whole-night `SleepPPGNet_NonCausal_BVP_ACC` (`0.32602` κ₄, `0.34612` MF1, `94.70 mJ/ep`) trails `static_tier2` LightGBM+HMM (`0.3376` κ₄, `0.4492` MF1, `80.29 mJ/ep`) and `v2.1.0 A11b_v2_dwell` MF1 (`0.43228` @ `52.46 mJ/ep`). All `v2.3` models fail either nRF52840 latency (`1,712.28 ms > 500 ms`) or memory (`114.05%` Fl / `1484.38%` SRAM).

*\*Non-causal `SleepPPGNet_NonCausal_BVP_ACC` requires full-night buffering (`98.63%` nRF52840 INT8 SRAM).*

## 8. Honest Limitations, Negative Results & Handoff
- **Transparent Caveats:**
  - All `mJ/ep` figures remain `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER` (`PPK2=PENDING`).
  - Temperature scaling optimizes NLL rather than Macro-F1; therefore `inv_sqrt_ce` trades severe probability miscalibration (`ECE=0.11373` on `SleepPPGNet_Causal_Weighted`) for modest rare-stage F1 gains (`Deep=0.009`, `REM=0.047`).
  - This benchmark evaluates **matched-cohort causal vs. non-causal embedded accuracy-energy-memory trade-offs**, NOT a claim to beat raw-signal SOTA on accuracy.
- **Negative Results Retained:**
  - `STFT_UNet_Weighted` regressed vs. unweighted `STFT_UNet_BVP_ACC` (`-0.01393` κ₄, `-0.00324` MF1, fold 1 stopped early at epoch 3).
  - Unweighted non-causal `SleepPPGNet_NonCausal_BVP_ACC` still collapsed to `0.0` Deep/REM F1 despite bidirectional whole-night context.
- **Handoff & Preconditions for `v2.4`:** DL fairness parity on DREAMT (`N=100`, `80,189` epochs) is now locked with zero `.pt` leakage into `Light_Outputs/`. Proceed to `v2.4` (2-tier Cortex-M4F full runtime SRAM, causal PPG rate sweep, and Nordic PPK2 bench harness).
