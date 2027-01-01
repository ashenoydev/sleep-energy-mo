# RFC-v3.3: DGX Deep Learning Sanity Audit and Strong Offline Reference

## 1. Header Metadata
- **RFC ID:** `RFC-v3.3`
- **Version:** `v3.3`
- **Parent Major Rollup:** [`docs/releases/v3.md`](../releases/v3.md)
- **Status:** `PLANNED`
- **Git Tag / Branch:** `branch: exp/v3.3-dl-sanity-audit` (planned)
- **Date:** `2027-01-01`

## 2. Motivation & Scope
- **Problem Addressed:** Second-round review flagged an unresolved anomaly in `v1.5` / `v2.3` DGX A100 raw-signal DL baselines: standard CE `SleepPPGNet` and `STFT-UNet` achieved `0.000 / 0.000` Deep/REM F1, and even `inv_sqrt_ce` class-weighted `SleepPPGNet_Causal_Weighted` only reached `0.009 / 0.047` (at `ECE=0.1137`), while non-causal `SleepPPGNet` still fell below tabular `static_tier2` (`0.32602` vs. `0.33757`). Reviewers will question whether this reflects true small-cohort limits (`N=80` train subjects) or a subtle training/data/loss/class-mapping sanity bug.
- **Research Question / Hypothesis:** Perform a rigorous sanity audit of the `dgx_bundle` training loop, class weights, normalization, learning-rate/early-stopping dynamics, and rare-stage logit distributions — and benchmark a strong **offline reference** (e.g., non-causal LightGBM/HMM or tuned class-balanced DL reference) — so the DL comparison is beyond reproach.
- **Explicit Non-Goals:** **Zero MESA files or labels touched.** Do not overwrite frozen `v1.5` (`dl_baselines/`) or `v2.3` (`dl_baselines_v2/`) artifacts; write all new audit runs to a separate subfolder.

## 3. Methods & Technical Specification
- **DL Sanity Audit Checklist:**
  1. Verify raw-signal channel ordering, sampling rate, z-scoring / clipping, and label alignment against `extract_dreamt.py` (`80,189` epochs, exact SHA256 splits).
  2. Inspect per-epoch class-prior distributions, predicted logit histograms, gradient norms, validation loss vs. κ₄ / MF1 curves, and checkpoint-selection criterion (detect majority-class early-stopping collapse).
  3. Overfit sanity test on a tiny subset (`1–2` subjects) verifying Deep & REM F1 > `0.90` when capacity/optimization are unimpeded.
- **Mitigated Fair Re-Run (if bug found or tuned ceiling warranted):** Isolated `v3.3` experiment (e.g., fixed LR/warmup/weight-decay, macro-F1/balanced-kappa checkpointing, focal/effective-number weighting, post-hoc temperature calibration on inner validation fold to fix `ECE=0.1137`).
- **Strong Offline Reference:** Pair the causal `0 s` leaderboard with an explicit non-causal offline reference (e.g., bidirectional / forward-backward HMM smoother on `Full-77` and `static_tier2` alongside non-causal DL) to cleanly bound the *cost of strict causality*.
- **Compute & Hardware Caps:** Local smoke test on RTX 4070 SUPER (`VRAM fraction <= 0.85`); full run on DGX A100 if warranted; `max_workers <= 16`.

## 4. What Changed
- **Code Added / Modified:** *Planned:* sanity-audit script under `dgx_bundle/` or `scripts/`, offline forward-backward reference in `src/models/temporal_smoother.py` (or `src/eval/`), unit tests `tests/test_v33_dl_audit.py`.
- **Schemas & Interfaces:** *Planned:* isolated output folder `OUTPUT_DIR/dl_audit_v3/`.
- **Generated Artifacts:** *Planned:* diagnostic JSON, logit/loss summaries, updated `v3.3` DL parity rows.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why audit before claiming "tabular beats DL":** Eliminates reviewer suspicion of collapsed optimization, bad normalization, or wrong checkpoint selection criteria.
- **Why separate offline reference folder:** Preserves frozen `v1.5` and `v2.3` snapshots untouched for exact provenance.
- **Alternatives Rejected:** Dropping underperforming DL baselines from the paper; citing `v2.3` weighted ECE (`0.1137`) without attempting fold-isolated recalibration.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `v1.5`/`v2.3` Deep/REM F1 collapse (`0.000/0.000` CE; `0.009/0.047` `inv_sqrt_ce`) | *To be audited* (small-cohort `N=80` vs. LR/checkpointing/weighting/calibration) | Run `1–2` subj overfit check & diagnostic suite | `PENDING` (`tests/test_v33_dl_audit.py`) |

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Model | `v2.5.0` κ₄ / MF1 / ECE | `v3.3` Audit Result | Status |
|---|---|---|---|
| `SleepPPGNet_Causal_Weighted` | `0.31135` / `0.35506` / `0.11373` | `PENDING` | `PENDING` |
| `STFT_UNet_Weighted` | `0.31021` / `0.34254` / `0.04941` | `PENDING` | `PENDING` |
| `SleepPPGNet_NonCausal_BVP_ACC` | `0.32602` / `0.34612` / `0.01721` | `PENDING` | `PENDING` |
| Offline Non-Causal Tabular Ref (`static_tier2` FB-HMM) | — | `PENDING` | `PENDING` |

## 8. Honest Limitations, Negative Results & Handoff
- **Small-Cohort Caveat:** Even if sanity checks pass, training end-to-end raw-signal networks from scratch on `N=80` subjects remains data-limited compared to pretrained foundation/PPG models; disclose explicitly.
- **Handoff to `v3.4`:** Final audited DL parity numbers and offline reference feed directly into `v3.4.0` stats, figures, tables, and freeze (`RFC-v3.4`).
