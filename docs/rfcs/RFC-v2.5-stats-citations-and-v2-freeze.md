# RFC-v2.5: Interaction Statistics, Sleep-Architecture Trend Estimator, Verified Bibliography, and Version 2 Freeze (`v2.5.0`)

## 1. Header Metadata
- **RFC ID:** `RFC-v2.5`
- **Version:** `v2.5` (Version 2 Immutable Freeze tag: **`v2.5.0`** — strictly monotonic, never backwards to `v2.0.0`)
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `IMPLEMENTED (v2.5.0)`
- **Git Tag / Branch:** `branch: feat/v2.5-report-and-freeze` -> `tag: v2.5.0` (pending final commit & tag)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** Before touching NSRR MESA (`v3.1`), all DREAMT scientific upgrades from `v2.1`–`v2.4` had to be synthesized into a unified subject-level statistical suite (`N=100`, `n_boot=5,000`, `n_perm=5,000`), all 8 publication figures, all 8 booktabs LaTeX tables (`journal` and `conference` tracks), verified literature positioning docs, and an immutable SHA256 snapshot (`OUTPUT_DIR/releases/v2.5.0/`).
- **Research Questions Tested:**
  1. Do all methods achieve apples-to-apples 3-class (`Wake / NREM / REM`) and 4-class (`Wake / Light / Deep / REM`) parity?
  2. Does the probabilistic sleep-architecture trend estimator outperform a strictly fold-isolated training-mean baseline?
  3. Do formal `Sex × Method` and `OSA-Severity × Method` interaction tests show equitable performance across subgroups?
  4. Does `A11b_v2_dwell` (`52.46 mJ/ep`) pass the a priori `-0.02` non-inferiority margin against `Full-77` and `static_tier2`?
- **Explicit Non-Goals:** MESA labels remain completely untouched (`1,237` EDFs on disk vs. `1,835` overlap rows). No re-runs of `v2.1`–`v2.4`. No clinical-grade PSG equivalence claims. No fabricated DOIs.

## 3. Methods & Technical Specification
- **Unified 3-Class & 4-Class Parity:** Pooled and subject-mean `k4`, `MF1_4c`, `k3`, `MF1_3c` (collapsing `Light+Deep -> NREM`) computed identically from OOF Parquets (`22` methods).
- **Apples-to-Apples Per-Stage Optical Value Breakdown:** Zero-retraining checkpoint reconstruction (`reconstruct_static_tier_oof`) reproduced `static_tier0` (`0.27871`) and `static_tier2` (`0.33757`) bit-exactly alongside `A11b_v2_dwell` (`0.32385`), reporting BOTH pooled AND subject-mean per-stage F1 (`Wake/Light/Deep/REM`) + Macro-F1 + endpoint MAE.
- **Probabilistic Sleep Architecture Estimator:** Expected `TST`, `SE`, `SOL`, `WASO`, `REM%`, `N3%` from calibrated posteriors vs. hard-label vs. strictly fold-isolated training-mean baseline (`n_boot=5,000`).
- **A Priori Non-Inferiority & Holm-Wilcoxon:** Original `-0.02` subject-`k4` margin labeled **"a priori margin"** (never "pre-registered"). Paired `N=100` Wilcoxon + 5,000-rep bootstrap CIs vs. `Full-77`, `static_tier0..2`, `A10c`, `A11b`, local DL, and `v2.3` DGX DL.
- **Formal Subgroup Interaction & Calibration Audit:** Paired diff-of-diff Mann-Whitney + 5,000-rep permutation p-value + 95% bootstrap CI for `Sex × Method` and `OSA × Method`, plus subgroup ECE across sex, age, and AHI bins.
- **Compute & Hardware Caps:** CPU-only report stage (`25.68 s` full `n_boot=5,000, n_perm=5,000`), figures regenerated in `6.54 s`, `max_workers <= 16`.

## 4. What Changed
- **Code Added / Modified:** `src/eval/v25_upgrades.py` (new), `src/eval/stats_suite.py`, `src/eval/make_figures.py`, `src/eval/make_latex_tables.py`, `tests/test_v25_report.py` (new, +7 tests).
- **Docs Updated:** `docs/related_work.md`, `docs/SAQC_TO_JOURNAL_DELTA.md`, `docs/limitations.md`, `docs/TRIPOD_AI_CHECKLIST.md`, `docs/rfcs/RFC-v2.5-stats-citations-and-v2-freeze.md`, `docs/releases/v2.md`, `docs/rfcs/README.md`, `README.md`, `CHANGELOG.md`, `docs/PROJECT_STATE.md`.
- **Frozen Snapshot:** `OUTPUT_DIR/releases/v2.5.0/` (`30` files, `3.5 MB`, `29/29` SHA256 hashes verified OK via `manifest.sha256`).

## 5. Why (Design Rationale & Alternatives Rejected)
- **Monotonic tag `v2.5.0` (NOT `v2.0.0`):** Preserves strict SemVer monotonicity after `v2.1.0`–`v2.4.0`.
- **Exact checkpoint reconstruction for `static_tier0/1/2`:** Avoids mixing pooled vs. subject-mean Macro-F1 across rows with zero retraining cost.
- **"A priori margin" vs. "pre-registered":** Honest statistical framing since `-0.02` was not externally registered.
- **`[VERIFY_DOI_BEFORE_SUBMIT]` checklist:** Zero-fabrication discipline for unverified 2025/2026 DOIs.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
| Issue / Symptom | Root Cause | Exact Fix | Verification / Regression Test |
|---|---|---|---|
| `make_latex_tables.py` false-positive `"nan"` assertion | Substring match triggered on `"provenance"` | Switched to word-boundary regex `\bnan\b` | All 8/8 `.tex` tables saved clean |
| Fig 3C dwell points collapsed at `x=0` | JSON key lookup missed `"d_min_ppg"` | Read `d_min_ppg` + `xticks([20,40,60])`, `xlim(10,70)` | `assert len(set(d_x))>=3 and min(d_x)>=10` |
| Fig 1A label overlap (`STFT-UNet` / `SleepPPGNet` / `Static T2` / `A11c`) | Tight offsets without leader arrows | Explicit offsets + thin leader arrows + 6-col curve legend | Visual QA PASS |
| Fig 6A box overlapped `WASO T3 High` bar | Insufficient bottom `ylim` | Expanded `ylim(-2.1, len-0.25)`, moved box to bottom whitespace | Visual QA PASS |
| Fig 8A `T2A11b` label touch; Fig 8B fake zeros & legend overlap | Tight `x_off`; missing `10%` keys zero-filled | Spaced `x_off=0.28/1.15`; plotted `A11b v2 dwell` ONLY at `20%` PPG (`-0.10673`) & `20%` Motion+Drift (`-0.10778`); `ylim(-0.130, 0.004)` | `assert v2_pts` + Visual QA PASS |
| Figs 7 & 8 double closing paren `MESA))` | Redundant `"MESA"` inside `mesa_status` | Normalized title string to `MESA: PENDING (v3.1/v3.2)` | Visual QA PASS |
| `PROJECT_STATE.md` cited `1,151` MESA EDFs | Additional downloads finished | Updated pre-flight count (`1,237 / 1,835`, 0 labels loaded) | Read-only glob check |

## 7. Verified Quantitative Results & Delta vs. Prior Version (`v1.0.0` / `v1.6`)
| Metric | `v1.0.0` (`v1.6`) | `v2.5.0` Freeze | Delta / Verdict | Source Artifact |
|---|---:|---:|---|---|
| `pytest tests/` | `49` passed | **`72` passed** | `+23` unit tests | `tests/` |
| `A11b_v2_dwell` vs `Full-77` NI (`-0.02` a priori) | `p_NI=0.0236` (`v1.4 A11b`) | `med_dK=+0.00939`, **`p_NI=0.00144`** | PASS (TST TOST `p=0.00539`) | `stats_suite_summary.json` |
| `A11b_v2_dwell` vs `static_tier2` NI (`-0.02`) | — | `med_dK=-0.00546`, **`p_NI=0.03267`** | PASS (TST TOST `p=0.00005`) | `stats_suite_summary.json` |
| 3c parity: `static_tier2` vs `v2.3` DGX DL | 4c only | `k3=0.3797 / MF1=0.5729` vs `0.3413–0.3598 / 0.4671–0.4792` | Apples-to-apples | `stats_suite_summary.json` |
| Optical value REM F1 (`P/S`, `T0 -> T2`) | mixed | `0.063/0.042 -> 0.342/0.238` (`A11b v2: 0.292/0.200`) | **5.4x** pooled REM F1 | `stats_suite_summary.json` |
| Sleep-trend TST MAE (`T2`: hard / prob / trainmean) | hard only | `45.63 m` / `47.09 m` / **`60.31 m`** | Beats trivial baseline | `stats_suite_summary.json` |
| `Sex×Method` (`v2_dwell − T2`, `55F/45M`) | — | `diff=+0.00811`, MW `p=0.4669`, perm `p=0.5001` | Equitable (NS) | `stats_suite_summary.json` |
| `OSA×Method` (`v2_dwell − T2`, `26 <5 / 25 >=30`) | — | `diff=-0.00546`, MW `p=0.6309`, perm `p=0.7309` | Equitable (NS) | `stats_suite_summary.json` |
| 2-tier Cortex-M4F Flash / complete SRAM / `25 Hz` | `532,736 B` / static only | **`355,876 B` (`-33.2%`)** / **`31,574 B`** / **`25.63 mJ/ep`** | `81.2` watch / `27.1` ring nt | `mcu_c_export_footprint_v2.json` |
| Freeze snapshot `OUTPUT_DIR/releases/v2.5.0/` | `v1.0.0` (`30` files) | **`30` files, `3.5 MB`, `29/29` SHA256 OK** | Frozen | `manifest.sha256` |

## 8. Honest Limitations, Negative Results & Handoff
- **Transparent Caveats:** Dwell-vs.-motion-drift CVaR `-0.10778` trade-off; `masked_t2_lgbm` negative result; from-scratch DL small-cohort caveat & weighted ECE `0.1137`; probabilistic `WASO`/`SOL` MAE (`51.52 / 20.60 m`) trails hard-label (`33.86 / 16.83 m`) due to cumulative-product dilution; INT16 `ΔECE` quantization (`0.00530 / 0.00123`); sleep-trend vs. clinical-grade PSG restraint; `PPK2 PENDING`; `7` `[VERIFY_DOI_BEFORE_SUBMIT]` items; MESA `v3.1/v3.2 PENDING`.
- **Handoff to Version 3 (`v3.1`):** Immutable `v2.5.0` snapshot unlocks zero-leakage NSRR MESA external validation (`1,237 / 1,835` EDFs currently on disk).
