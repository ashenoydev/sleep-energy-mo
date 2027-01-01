# MESA Version 4 Immutable Pre-Registration & Locked Protocol

- **Document Status:** `LOCKED PRE-UNSEAL` (committed prior to reading ANY NSRR MESA sleep-stage labels or running `mesa_audit` / `mesa_eval`)
- **Timestamp (local):** `2027-01-01T18:35:00+05:30`
- **Upstream Frozen Discovery Version:** DREAMT `v3.4.0` (`feat/v3.4-v3-report-and-freeze` -> `tag: v3.4.0`)
- **MESA File Readiness at Lock Time (NO labels read):** `1,429` `.edf` files present on disk in `MESA_DIR` vs. `1,835` rows in `mesa/overlap/mesa-actigraphy-psg-overlap.csv` (`0` XML stage labels loaded; `0` actigraphy waveforms loaded for evaluation).
- **Reporting Standards:** **`STROBE` observational participant-flow** + **`TRIPOD+AI`** (`IEEE JBHI` / `AHLI CHIL (PMLR)`).

---

## 1. Single Primary Confirmatory Endpoint
To prevent multiplicity inflation and post-hoc selection bias on the external cohort, Version 4 registers **exactly one primary confirmatory endpoint**:

- **Comparison:** **`A11b_v3_sqi`** (SQI-aware bounded dwell controller frozen at `v3.4.0`) **vs. `A10c_time_of_night_b6`** (fixed time-of-night block schedule, $B=6$).
- **Metric & Unit:** **4-class subject-level Cohen's $\kappa_4$** (Wake / Light / Deep / REM), using the **subject (`mesaid`)** as the sole independent statistical unit.
- **Test Statistic & CI:** Two-sided paired Wilcoxon signed-rank test + **5,000-rep subject bootstrap 95% CI** on paired $\Delta\kappa_4 = \kappa_4(\text{A11b\_v3\_sqi}) - \kappa_4(\text{A10c\_B=6})$ (seed `42`), evaluated inside a **single unified evaluation wrapper**.
- **Secondary Endpoints (labeled secondary, Holm-Bonferroni corrected within secondary family):**
  1. `A11b_v3_sqi` vs. `periodic_B60` (30-min periodic duty-cycled baseline) on subject $\kappa_4$.
  2. `A11b_v3_sqi` vs. `Static Tier 2` on subject $\kappa_4$ (exploratory/secondary non-inferiority margin `-0.02`, reporting BOTH mean & median $\Delta\kappa_4$ with 95% CI lower bounds).
  3. Analytical energy per epoch (`mJ/ep`) and 20% contiguous burst-dropout `Δκ₄` / CVaR-10%.
  4. Unified 3-class (`Wake/NREM/REM`) parity, per-stage W/L/D/R F1, and SQI-tertile optical REM F1 gain (`A11b_v3_sqi − Static T0`).
  5. Subgroup `Sex × Method`, `Race × Method`, and `OSA × Method` interactions with effect sizes + 95% CIs (non-significant findings phrased strictly as *"no statistically significant interaction detected (underpowered for small subgroup effects)"*).

---

## 2. Pre-Defined Clock Anchor (`t = 0`) Without Label Inspection
- **Source of Timing:** NSRR MESA overlap file `mesa-actigraphy-psg-overlap.csv` (`mesaid`, `line`, `linetime`, `starttime_psg`) and EDF/XML recording header start timestamps **only**.
- **Hard Timing-vs-Label Barrier:** `t = 0` MUST be computed by a pure timing function that parses **zero** `<SleepStage>` / `<EventConcept>` stage-label elements.
- **Deterministic Mapping Rule:**
  1. Anchor `t = 0` to the start of the first complete 30-s PSG epoch at or after `max(starttime_psg, first_valid_actigraphy_epoch_time)`.
  2. Index all subsequent 30-s epochs monotonically as `epoch_idx = 0, 1, 2, ...` (`t = 30 * epoch_idx` seconds from anchor).
  3. End at `min(last_complete_psg_epoch, last_valid_actigraphy_epoch)`.
  4. No trimming, shifting, or re-anchoring based on Wake/Sleep onset or any PSG stage label is permitted under Protocol 1.

---

## 3. Actiwatch Movement Mapping & Night-Start Normalization Rule
- **No Raw ACC Equivalence Claim:** MESA Actiwatch-Spectrum 30-s **activity counts** are **NOT** raw 3-axis 64 Hz wrist accelerometry integrals (as in DREAMT E4). This modality difference is explicitly documented as a cross-device covariate shift rather than masked or tuned away post-hoc.
- **Deterministic Mapping & Scaling:**
  1. Compute documented 30-s causal movement summary features strictly from past-and-current epochs (`<= t`, zero lookahead).
  2. Under **Protocol 1 (Locked Zero-Shot)**, apply the frozen DREAMT `v3.4.0` quantile/scaling transform or pre-declared device-agnostic causal rank/z-score normalization specified prior to viewing MESA labels — never fitted to MESA stage labels.
  3. **Causal Warmup Rule (`t < W_init`):** For initial epochs at the start of the night where the causal rolling normalization window is not yet full (`t < W_init`), normalize strictly using an **expanding causal window `[0, t]`** with a small deterministic floor denominator (zero future leakage, zero silent imputation of future statistics, zero subject-level whole-night z-scoring).

---

## 4. Zero Post-Covariate-Shift Tuning Rule (Protocol 1)
Once `mesa_audit`, `mesa_covariate_shift`, or any MESA prediction summary is executed:
- **Strictly Forbidden (Protocol 1):** Modifying ANY DREAMT `v3.4.0` model weight, tree split, temperature calibrator, HMM transition/prior matrix, SQI threshold, dwell duration (`D_min`), off-dwell (`off`), entropy threshold (`tau_up / tau_down`), or feature definition.
- **SHA256 Checksum Enforcement:** Every checkpoint, calibrator, and threshold loaded by `mesa_eval` Protocol 1 must match the frozen `v3.4.0` SHA256 manifest in `OUTPUT_DIR/releases/v3.4.0/manifest.sha256`.
- **Protocol 2 Separation:** Any MESA-adapted/retrained models belong **exclusively** to **Protocol 2 (Internal Replication)** using strict subject-grouped CV fitted *inside* MESA, and must always be reported side-by-side with unmodified Protocol 1 results.

---

## 5. STROBE Participant-Flow & Inclusion-Bias Audit
`mesa_audit` must emit a complete **STROBE observational participant-flow** table and JSON accounting for every row from the `1,835` official overlap entries down to the final analyzed cohort:
1. Total official overlap rows: **`N = 1,835`**.
2. Missing EDF or actigraphy file on disk (logged with exact count & `mesaid` list).
3. Corrupt / unreadable EDF, missing PPG channel, or missing XML timing header.
4. Insufficient aligned overlap duration or unrecoverable timestamp mismatch (pre-label exclusion only).
5. Final eligible analyzed cohort (`N_final`).
6. **Inclusion-Bias Comparison:** Compare **included vs. excluded** participants on available baseline covariates (`age`, `sex`, `race`, `AHI`) using standardized mean differences (SMDs) and nonparametric tests so selection bias is transparently quantified.

---

## 6. Immutable Sign-Off
- This document is committed as part of `v3.4.0` **before** any MESA label file is parsed.
- Any post-commit modification to Sections 1–5 requires a new versioned addendum documenting why the lock was amended and disqualifies strict confirmatory labeling for the amended endpoint.
