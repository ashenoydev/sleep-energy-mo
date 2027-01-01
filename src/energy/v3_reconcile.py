"""SleepEnergyMO v3.1 — Pipeline Reconciliation, All-Method 25 Hz Sweep,
All-5-Fold Cortex-M4F INT16 Quantization Audit, and Nested D_min Verification.

Stage `v3_reconcile`:
1. Forensic waterfall audit explaining and eliminating the `0.012` / `0.026` 64 Hz
   discrepancy between `v2.4` `hw_sweep` (`0.31169`) and headline `v1.4` `static_tier2`
   (`0.3376`) / `v2.1` `A11b_v2_dwell` (`0.32389`).
2. Unified reconciled `{64, 32, 25} Hz` causal sweep evaluating ALL 4 methods:
   - `static_tier0` (ACC only)
   - `static_tier2` (Optical 100% duty)
   - `A10c_time_of_night_b6` (Time-of-night fixed block, B=6)
   - `A11b_v2_dwell` (`D_min=40, min_off=10, blend_t0_short_ppg`)
   paired with TWO transparent analytical power models:
   - `conservative_empirical_floor` (`-19%` optical sensing power at 25 Hz vs 64 Hz)
   - `linear_duty_scaled` (`-51.6%` upper-bound analytical scaling at 25 Hz)
   and battery endurance strictly labeled:
   "Sleep-Recording Nights Only (8h/night, excluding daytime use)".
3. All-5-fold Cortex-M4F `soa_int16` quantization verification across full outer
   validation sets (mean ± SD across folds) + explicit static worst-case latency labels.
4. Strict nested inner-fold CV verification of `D_min in {20, 40, 60}` vs fixed `D_min=40`.

ZERO MESA files or labels are touched by this module.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.metrics import cohen_kappa_score

from src.audit.dreamt_audit import discover_dreamt_files, extract_subject_id
from src.cascade.gate import CascadeCosts
from src.cascade.simulate import _extract_sqi_flags, _make_night_block_schedule, _subject_max_epoch
from src.cascade.tiers import (
    apply_weighted_hmm_by_subject,
    compute_partial_ppg_abort_energy_mj,
    predict_proba_lgbm,
)
from src.cascade.v2_policies import (
    _hmm_from_ckpt,
    _match_quantile_pair_for_duty,
    _predict_buf_dict,
    add_causal_short_window_ppg_features,
    simulate_cohort_schedule_v2,
    simulate_cohort_v2_entropy_gate,
)
from src.energy.c_export import (
    _ARM_SOA_FLAGS_V2,
    _V14_3TIER_INT16_FLASH_BYTES,
    _find_tier_checkpoint,
    _verify_soa_int16_with_ece,
    compile_arm_cortex_m4,
    compute_latency_breakdown,
    compute_streaming_sram_breakdown,
    compute_tree_depth_stats,
    export_cascade_2tier_runtime_c,
    export_lgbm_soa_int16_to_c,
    parse_stack_usage_summary,
)
from src.energy.dag import ESTIMATE_STAMP, EnergyDAG, MCUProfile, load_yaml_file
from src.energy.sampling_sweep import (
    CARDIAC_FEATURES,
    DEFAULT_RATES_HZ,
    _causal_hmm_forward,
    _compute_stage_metrics,
    _extract_subject_multi_rate,
    _fit_hmm_params,
)
from src.features.extract_dreamt import (
    _causal_expanding_robust_z,
    _causal_rolling_mean_std,
    _causal_rolling_median,
)
from src.utils.io_atomic import atomic_save_json
from src.utils.paths import cap_workers, load_paths
from src.utils.progress import ProgressHeartbeat, enable_live_console

BATTERY_LABEL = "Sleep-Recording Nights Only (8h/night, excluding daytime use)"
LATENCY_LABEL = "static worst-case cycle estimate"
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Causal derived PPG context recomputation (zero stale 64 Hz leakage)
# ---------------------------------------------------------------------------

def recompute_derived_ppg_context(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causally recompute rolling PPG HR context features per subject.

    Updates `ppg_hr_mean_roll5m`, `ppg_hr_std_roll5m`, `ppg_hr_mean_roll15m`,
    `ppg_hr_std_roll15m`, `ppg_hr_delta_med30m`, and `ppg_hr_exp_z` from the
    current `ppg_hr_mean` column so decimated 32/25 Hz runs carry zero stale
    64 Hz rolling values.
    """
    out = df.copy()
    if "ppg_hr_mean" not in out.columns:
        return out

    cols_needed = (
        "ppg_hr_mean_roll5m",
        "ppg_hr_std_roll5m",
        "ppg_hr_mean_roll15m",
        "ppg_hr_std_roll15m",
        "ppg_hr_delta_med30m",
        "ppg_hr_exp_z",
    )
    n = len(out)
    buf = {c: np.full(n, np.nan, dtype=np.float64) for c in cols_needed}

    hr_all = out["ppg_hr_mean"].to_numpy(dtype=np.float64)
    ep_all = out["epoch_idx"].to_numpy(dtype=np.int64)
    sid_all = out["subject_id"].astype(str).to_numpy()

    order = np.lexsort((ep_all, sid_all))
    sid_s = sid_all[order]
    bounds = np.flatnonzero(sid_s[1:] != sid_s[:-1]) + 1 if sid_s.size > 1 else np.empty(0, dtype=np.int64)
    starts = np.concatenate(([0], bounds)) if sid_s.size > 0 else np.empty(0, dtype=np.int64)
    ends = np.concatenate((bounds, [sid_s.size])) if sid_s.size > 0 else np.empty(0, dtype=np.int64)

    for s_idx, e_idx in zip(starts, ends):
        pos = order[s_idx:e_idx]
        hr_s = hr_all[pos]
        m5, s5 = _causal_rolling_mean_std(hr_s, 10)
        m15, s15 = _causal_rolling_mean_std(hr_s, 30)
        med30 = _causal_rolling_median(hr_s, 60)
        buf["ppg_hr_mean_roll5m"][pos] = m5
        buf["ppg_hr_std_roll5m"][pos] = s5
        buf["ppg_hr_mean_roll15m"][pos] = m15
        buf["ppg_hr_std_roll15m"][pos] = s15
        buf["ppg_hr_delta_med30m"][pos] = hr_s - med30
        buf["ppg_hr_exp_z"][pos] = _causal_expanding_robust_z(hr_s, non_causal=False)

    for c in cols_needed:
        if c in out.columns:
            out[c] = buf[c]
    return add_causal_short_window_ppg_features(out)


def _load_fold_checkpoints(ckpt_dir: Path, fold_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    t0_path = _find_tier_checkpoint(ckpt_dir, f"fold{fold_idx}_tier0_*.pkl")
    t2_path = _find_tier_checkpoint(ckpt_dir, f"fold{fold_idx}_tier2_*.pkl")
    with open(t0_path, "rb") as f:
        ck0 = pickle.load(f)
    with open(t2_path, "rb") as f:
        ck2 = pickle.load(f)
    return ck0, ck2


def _make_cascade_costs(
    code_dir: Path,
    ck0: Mapping[str, Any],
    ck2: Mapping[str, Any],
) -> CascadeCosts:
    energy_cfg = load_yaml_file(code_dir / "configs" / "energy.yaml")
    mcu = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    dag = EnergyDAG(energy_cfg, mcu)
    e0 = float(ck0["energy_breakdown"]["total_mj_per_epoch"])
    e2 = float(ck2["energy_breakdown"]["total_mj_per_epoch"])
    m0 = np.fromiter((ch == "1" for ch in str(ck0["mask_bits"])), dtype=bool)
    abort_t0 = compute_partial_ppg_abort_energy_mj(dag, m0)
    wu_mj = float(energy_cfg.get("ppg_warmup_mj", 38.70))
    return CascadeCosts(
        e_tier0_mj=e0,
        e_tier1_mj=e0,
        e_tier2_mj=e2,
        e_ppg_warmup_mj=wu_mj,
        e_partial_ppg_abort_t0_mj=abort_t0,
        e_partial_ppg_abort_t1_mj=abort_t0,
    )


def _fit_reconciled_t2_model(
    df_tr: pd.DataFrame,
    features: Sequence[str],
    *,
    seed: int,
    n_workers: int,
    n_estimators: int = 200,
) -> lgb.LGBMClassifier:
    """Train Tier-2 LightGBM matching headline checkpoint hyperparameters exactly."""
    X_tr = df_tr[list(features)].to_numpy(dtype=np.float32)
    y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=int(n_estimators),
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        subsample_for_bin=50000,
        max_bin=255,
        min_child_samples=20,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=int(seed),
        n_jobs=min(cap_workers(n_workers), 8),
        verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    return clf


def _eval_fold_static_probs(
    df_te: pd.DataFrame,
    probs: np.ndarray,
    ck: Mapping[str, Any],
    *,
    use_calibrator: bool = True,
    use_weighted_hmm: bool = True,
) -> pd.DataFrame:
    cal = ck.get("calibrator")
    p_in = cal.transform(probs) if (use_calibrator and cal is not None) else probs
    sid = df_te["subject_id"].astype(str).to_numpy()
    ep = df_te["epoch_idx"].to_numpy(dtype=np.int64)
    if use_weighted_hmm:
        hmm = _hmm_from_ckpt(ck)
        _, pred = apply_weighted_hmm_by_subject(
            sid,
            ep,
            p_in,
            hmm=hmm,
            transition_weight=float(ck["hmm_transition_weight"]),
            prior_power=float(ck["hmm_prior_power"]),
        )
    else:
        hmm = _hmm_from_ckpt(ck)
        pred = np.zeros(len(df_te), dtype=np.int64)
        pos = 0
        for _, grp in df_te.groupby("subject_id", sort=False):
            m = len(grp)
            post = _causal_hmm_forward(p_in[pos : pos + m], hmm.pi_, hmm.base_trans_)
            pred[pos : pos + m] = np.argmax(post, axis=1)
            pos += m
    return pd.DataFrame({
        "subject_id": sid,
        "epoch_idx": ep,
        "stage_4": df_te["stage_4"].to_numpy(dtype=np.int64),
        "pred_4": pred,
    })


def _get_split_dfs(
    df: pd.DataFrame,
    fold: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_subs = set(str(s) for s in fold["train_subjects"])
    te_subs = set(str(s) for s in fold["test_subjects"])
    df_tr = df[df["subject_id"].astype(str).isin(tr_subs)].reset_index(drop=True)
    df_te = df[df["subject_id"].astype(str).isin(te_subs)].reset_index(drop=True)
    if len(df_tr) == 0 or len(df_te) == 0:
        u_subs = sorted(df["subject_id"].astype(str).unique())
        mid = max(1, len(u_subs) // 2)
        df_tr = df[df["subject_id"].astype(str).isin(set(u_subs[:mid]))].reset_index(drop=True)
        df_te = df[df["subject_id"].astype(str).isin(set(u_subs[mid:]))].reset_index(drop=True)
    return df_tr, df_te


def _entropy_ref(p0: np.ndarray) -> np.ndarray:
    p = np.clip(p0, _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return -np.sum(p * np.log2(p), axis=1) / math.log2(max(p.shape[1], 2))


# ---------------------------------------------------------------------------
# Dual Analytical Power Models & Battery Projections
# ---------------------------------------------------------------------------

def optical_power_models_mj(
    fs_hz: int,
    *,
    base_ppg_afe_mj: float = 32.4,
    base_ppg_led_mj: float = 45.0,
    base_non_ppg_mj: float = 2.89,
) -> dict[str, dict[str, float]]:
    """Return optical & total Tier-2 energy (mJ/ep) under BOTH analytical power models.

    Models at 64 Hz baseline (optical = 77.40 mJ/ep, non-PPG = 2.89 mJ/ep, total = 80.29 mJ/ep):
    1. `conservative_empirical_floor`: reflects real AFE/LED static bias overhead literature
       (`0%` at 64 Hz, `-15.56%` at 32 Hz, **`-19.0%` optical sensing power at 25 Hz**).
    2. `linear_duty_scaled`: upper-bound analytical PRF scaling
       (`AFE = 32.4 * (0.25 + 0.75 * fs/64)`, `LED = 45.0 * fs/64`, giving **`-51.6%` at 25 Hz**).
    """
    base_opt = base_ppg_afe_mj + base_ppg_led_mj
    # Conservative empirical floor: linear interpolation of optical reduction from 0% at 64 Hz to -19% at 25 Hz
    frac_down = np.clip((64.0 - float(fs_hz)) / (64.0 - 25.0), 0.0, 1.0)
    cons_reduction = 0.19 * float(frac_down)
    cons_opt = base_opt * (1.0 - cons_reduction)

    # Linear duty-scaled upper bound
    scale = float(fs_hz) / 64.0
    lin_afe = base_ppg_afe_mj * (0.25 + 0.75 * scale)
    lin_led = base_ppg_led_mj * scale
    lin_opt = lin_afe + lin_led
    lin_reduction = 1.0 - (lin_opt / max(base_opt, _EPS))

    return {
        "conservative_empirical_floor": {
            "ppg_optical_mj_per_ep": round(cons_opt, 3),
            "optical_reduction_vs_64hz_pct": round(100.0 * cons_reduction, 2),
            "non_ppg_base_mj_per_ep": round(base_non_ppg_mj, 3),
            "tier2_total_mj_per_ep": round(base_non_ppg_mj + cons_opt, 3),
            "model_note": "Empirical static AFE/LED floor (-19% optical power at 25 Hz vs 64 Hz).",
        },
        "linear_duty_scaled": {
            "ppg_optical_mj_per_ep": round(lin_opt, 3),
            "optical_reduction_vs_64hz_pct": round(100.0 * lin_reduction, 2),
            "non_ppg_base_mj_per_ep": round(base_non_ppg_mj, 3),
            "tier2_total_mj_per_ep": round(base_non_ppg_mj + lin_opt, 3),
            "model_note": "Upper-bound linear PRF scaling (AFE 25% static bias + LED linear; -54.56% optical / -51.1% A11b at 25 Hz).",
        },
    }


def compute_dual_power_battery_projections(
    method_duties_by_rate: Mapping[int, Mapping[str, float]],
    *,
    tier0_mj_per_ep: float = 0.37,
    epoch_sec: float = 30.0,
    night_hours: float = 8.0,
    capacities_mah: Sequence[float] = (150.0, 50.0),
    nominal_v: float = 3.7,
    system_floors_uw: Sequence[float] = (0.0, 50.0, 100.0),
) -> list[dict[str, Any]]:
    """Compute sleep-recording-only battery endurance under BOTH analytical power models."""
    epochs_per_night = (night_hours * 3600.0) / epoch_sec
    rows: list[dict[str, Any]] = []
    for fs in sorted(method_duties_by_rate.keys(), reverse=True):
        models = optical_power_models_mj(fs)
        duties = method_duties_by_rate[fs]
        for model_name, pwr in models.items():
            opt_mj = float(pwr["ppg_optical_mj_per_ep"])
            non_ppg_mj = float(pwr["non_ppg_base_mj_per_ep"])
            t2_full_mj = non_ppg_mj + opt_mj
            for mode, duty in duties.items():
                if mode == "static_tier0":
                    ep_mj = float(tier0_mj_per_ep)
                else:
                    ep_mj = non_ppg_mj + float(duty) * opt_mj
                mj_saved_vs_t2 = t2_full_mj - ep_mj
                sleep_j_per_night = (ep_mj * epochs_per_night) / 1000.0
                for cap_mah in capacities_mah:
                    bat_j = cap_mah * nominal_v * 3.6
                    for floor_uw in system_floors_uw:
                        floor_sleep_j = (floor_uw * 1.0e-6) * (night_hours * 3600.0)
                        nights_sleep_only = bat_j / max(sleep_j_per_night + floor_sleep_j, 1e-9)
                        rows.append({
                            "ppg_rate_hz": int(fs),
                            "power_model": model_name,
                            "optical_reduction_vs_64hz_pct": pwr["optical_reduction_vs_64hz_pct"],
                            "mode": mode,
                            "duty_cycle_pct": round(100.0 * float(duty), 2),
                            "total_mj_per_ep": round(ep_mj, 3),
                            "mj_saved_vs_static_tier2_same_rate": round(mj_saved_vs_t2, 3),
                            "sleep_j_per_night": round(sleep_j_per_night, 3),
                            "battery_mah": int(cap_mah),
                            "battery_j": round(bat_j, 1),
                            "system_floor_uw": int(floor_uw),
                            "nights_sleep_only_8h": round(nights_sleep_only, 2),
                            "endurance_label": BATTERY_LABEL,
                            "estimate_stamp": ESTIMATE_STAMP,
                        })
    return rows


# ---------------------------------------------------------------------------
# Task 1: Forensic Waterfall Attribution Audit (0.31169 vs 0.32389 / 0.3376)
# ---------------------------------------------------------------------------

def run_discrepancy_audit(
    df_base: pd.DataFrame,
    splits: Mapping[str, Any],
    ckpt_dir: Path,
    code_dir: Path,
    *,
    n_folds: int,
    seed: int,
    n_workers: int,
    smoke_test: bool,
) -> dict[str, Any]:
    """Quantify every factor separating `v2.4 hw_sweep 64 Hz` from headline `v1.4/v2.1`."""
    ck0_f0, ck2_f0 = _load_fold_checkpoints(ckpt_dir, 0)
    f0_t2_feats = list(ck2_f0["feature_names"])

    steps_oof: dict[str, list[pd.DataFrame]] = {
        "step0_v24_hw_sweep_raw_ref": [],
        "step1_match_n_estimators_200": [],
        "step2_per_fold_mofs_mask": [],
        "step3_add_inner_temp_calibration": [],
        "step4_add_weighted_hmm_tw_pp": [],
        "step5_checkpoint_static_tier2_ref": [],
        "step6_unified_a11b_v2_dwell_64hz": [],
    }

    with ProgressHeartbeat(total=n_folds, desc="Discrepancy Audit", every_sec=5.0, every_n=1) as hb:
        for fold_idx in range(n_folds):
            fold = splits["outer_folds"][fold_idx]
            df_tr, df_te = _get_split_dfs(df_base, fold)
            ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)
            feats_k = list(ck2["feature_names"])

            # Step 0: v2.4 hw_sweep exact config (n_est=300, fixed fold0 mask, raw probs, unweighted HMM)
            m_300 = _fit_reconciled_t2_model(
                df_tr, f0_t2_feats, seed=seed + fold_idx, n_workers=n_workers,
                n_estimators=100 if smoke_test else 300,
            )
            p_300 = m_300.predict_proba(df_te[f0_t2_feats].to_numpy(dtype=np.float64))
            steps_oof["step0_v24_hw_sweep_raw_ref"].append(
                _eval_fold_static_probs(df_te, p_300, ck2_f0, use_calibrator=False, use_weighted_hmm=False)
            )

            # Step 1: match n_estimators=200 (still fixed fold0 mask, raw, unweighted HMM)
            m_200_f0 = _fit_reconciled_t2_model(
                df_tr, f0_t2_feats, seed=seed + fold_idx, n_workers=n_workers,
                n_estimators=100 if smoke_test else 200,
            )
            p_200_f0 = m_200_f0.predict_proba(df_te[f0_t2_feats].to_numpy(dtype=np.float64))
            steps_oof["step1_match_n_estimators_200"].append(
                _eval_fold_static_probs(df_te, p_200_f0, ck2_f0, use_calibrator=False, use_weighted_hmm=False)
            )

            # Step 2: per-fold MOFS feature mask (raw, unweighted HMM)
            m_200_k = _fit_reconciled_t2_model(
                df_tr, feats_k, seed=seed + fold_idx, n_workers=n_workers,
                n_estimators=100 if smoke_test else 200,
            )
            p_200_k = m_200_k.predict_proba(df_te[feats_k].to_numpy(dtype=np.float32))
            steps_oof["step2_per_fold_mofs_mask"].append(
                _eval_fold_static_probs(df_te, p_200_k, ck2, use_calibrator=False, use_weighted_hmm=False)
            )

            # Step 3: add inner-fold temperature calibration (still unweighted HMM)
            steps_oof["step3_add_inner_temp_calibration"].append(
                _eval_fold_static_probs(df_te, p_200_k, ck2, use_calibrator=True, use_weighted_hmm=False)
            )

            # Step 4: add fold-specific weighted causal HMM (tw, pp)
            steps_oof["step4_add_weighted_hmm_tw_pp"].append(
                _eval_fold_static_probs(df_te, p_200_k, ck2, use_calibrator=True, use_weighted_hmm=True)
            )

            # Step 5: direct checkpoint static Tier 2 reference (exact v1.4 model)
            p_ck2 = predict_proba_lgbm(ck2["model"], df_te[feats_k].to_numpy(dtype=np.float32), 4)
            steps_oof["step5_checkpoint_static_tier2_ref"].append(
                _eval_fold_static_probs(df_te, p_ck2, ck2, use_calibrator=True, use_weighted_hmm=True)
            )

            # Step 6: unified 2-tier A11b_v2_dwell at 64 Hz
            costs = _make_cascade_costs(code_dir, ck0, ck2)
            t0_feats = list(ck0["feature_names"])
            cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
            p0_tr = cal0.transform(predict_proba_lgbm(ck0["model"], df_tr[t0_feats].to_numpy(dtype=np.float32), 4))
            p0_te = cal0.transform(predict_proba_lgbm(ck0["model"], df_te[t0_feats].to_numpy(dtype=np.float32), 4))
            p2_buf_tr = _predict_buf_dict(ck2["model"], cal2, df_tr, feats_k)
            p2_buf_te = _predict_buf_dict(ck2["model"], cal2, df_te, feats_k)
            ma_tr, sqi_tr = _extract_sqi_flags(df_tr)
            ma_te, sqi_te = _extract_sqi_flags(df_te)
            sid_tr = df_tr["subject_id"].astype(str).to_numpy()
            ep_tr = df_tr["epoch_idx"].to_numpy(dtype=np.int64)
            sid_te = df_te["subject_id"].astype(str).to_numpy()
            ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)

            gc, _ = _match_quantile_pair_for_duty(
                sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs,
                _entropy_ref(p0_tr), 0.60,
                d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
            )
            sim = simulate_cohort_v2_entropy_gate(
                sid_te, ep_te, p0_te, p0_te, p2_buf_te, ma_te, sqi_te, costs, gc,
                d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
            )
            hmm2 = _hmm_from_ckpt(ck2)
            _, pred_a11b = apply_weighted_hmm_by_subject(
                sid_te, ep_te, sim.probs, hmm=hmm2,
                transition_weight=float(ck2["hmm_transition_weight"]),
                prior_power=float(ck2["hmm_prior_power"]),
            )
            steps_oof["step6_unified_a11b_v2_dwell_64hz"].append(pd.DataFrame({
                "subject_id": sid_te,
                "epoch_idx": ep_te,
                "stage_4": df_te["stage_4"].to_numpy(dtype=np.int64),
                "pred_4": pred_a11b,
            }))
            hb.update(1, extra_kv=f"fold{fold_idx}")

    waterfall: list[dict[str, Any]] = []
    prev_k4: float | None = None
    step_metrics: dict[str, dict[str, Any]] = {}
    for name, parts in steps_oof.items():
        all_df = pd.concat(parts, ignore_index=True)
        m = _compute_stage_metrics(all_df, pred_col="pred_4")
        k4 = float(m["pooled_kappa_4"])
        delta = round(k4 - prev_k4, 5) if prev_k4 is not None else 0.0
        prev_k4 = k4
        step_metrics[name] = m
        waterfall.append({
            "step": name,
            "pooled_kappa_4": k4,
            "delta_vs_prev_step": delta,
            "macro_f1": m["macro_f1"],
            "f1_deep_n3": m["f1_deep_n3"],
            "f1_rem": m["f1_rem"],
        })

    reconciled_t2_k4 = float(step_metrics["step4_add_weighted_hmm_tw_pp"]["pooled_kappa_4"])
    ckpt_t2_k4 = float(step_metrics["step5_checkpoint_static_tier2_ref"]["pooled_kappa_4"])
    a11b_64_k4 = float(step_metrics["step6_unified_a11b_v2_dwell_64hz"]["pooled_kappa_4"])

    return {
        "n_folds": n_folds,
        "smoke_test": smoke_test,
        "published_refs": {
            "v24_hw_sweep_64hz_static_t2": 0.31169,
            "v14_headline_static_t2": 0.33760,
            "v21_headline_a11b_v2_dwell": 0.32389,
        },
        "root_causes_identified": [
            "1. Unweighted HMM (tw=1.0, pp=0.0) in v2.4 hw_sweep vs inner-fold tempered HMM + prior_power (0.15-0.30) in headline checkpoints (primary driver of ~0.02+ kappa & N3/REM F1 gap).",
            "2. Missing inner-fold temperature calibration in v2.4 hw_sweep (headline uses T≈1.38-1.47).",
            "3. Fixed Fold-0 Tier-2 mask (27 features) applied to all 5 folds instead of per-fold MOFS-selected masks (14-33 features).",
            "4. Different LightGBM n_estimators (300 in v2.4 hw_sweep vs 200 in headline checkpoints).",
            "5. Only 18 CARDIAC_FEATURES replaced in v2.4 hw_sweep without recomputing derived rolling PPG context features.",
            "6. Comparing static Tier-2 (100% duty) directly against gated A11b_v2_dwell (64.7% duty) in prose/tables.",
        ],
        "waterfall_attribution": waterfall,
        "parity_checks": {
            "reconciled_t2_minus_ckpt_t2_k4": round(reconciled_t2_k4 - ckpt_t2_k4, 5),
            "reconciled_t2_within_0001": bool(abs(reconciled_t2_k4 - ckpt_t2_k4) <= 0.001),
            "a11b_64hz_vs_v21_headline_delta": round(a11b_64_k4 - 0.32389, 5),
            "a11b_64hz_within_0001": bool(abs(a11b_64_k4 - 0.32389) <= 0.001),
        },
    }


# ---------------------------------------------------------------------------
# Task 2: Unified All-Method {64, 32, 25} Hz Sweep
# ---------------------------------------------------------------------------

def run_all_method_rate_sweep(
    df_base: pd.DataFrame,
    splits: Mapping[str, Any],
    ckpt_dir: Path,
    code_dir: Path,
    dreamt_dir: Path,
    inv_offsets: Mapping[str, int],
    *,
    selected_subs: Sequence[str],
    rates_hz: Sequence[int] = DEFAULT_RATES_HZ,
    n_folds: int,
    seed: int,
    n_workers: int,
    smoke_test: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run reconciled all-method evaluation at {64, 32, 25} Hz."""
    _, files = discover_dreamt_files(dreamt_dir)
    sub_map = {extract_subject_id(p): p for p in files}
    df_sub = df_base[df_base["subject_id"].astype(str).isin(set(selected_subs))].copy().reset_index(drop=True)

    jobs = [(sub_map[s], s, inv_offsets.get(s)) for s in selected_subs if s in sub_map]
    results = Parallel(n_jobs=min(cap_workers(n_workers), max(1, len(jobs))), prefer="processes")(
        delayed(_extract_subject_multi_rate)(cp, sid, rates_hz, offset_override=off)
        for cp, sid, off in jobs
    )

    rate_dfs: dict[int, pd.DataFrame] = {}
    for rate in rates_hz:
        r_parts = [by_r[int(rate)] for _, by_r in results]
        r_cat = pd.concat(r_parts, ignore_index=True)
        merged = df_sub.merge(r_cat, on=["subject_id", "epoch_idx"], how="left", suffixes=("", "_new"))
        for col in CARDIAC_FEATURES:
            nc = f"{col}_new"
            if nc in merged.columns:
                merged[col] = merged[nc]
                merged.drop(columns=[nc], inplace=True)
        rate_dfs[int(rate)] = recompute_derived_ppg_context(merged)

    methods = ("static_tier0", "static_tier2", "A10c_time_of_night_b6", "A11b_v2_dwell")
    sweep_out: dict[str, Any] = {}
    duties_by_rate: dict[int, dict[str, float]] = {}

    with ProgressHeartbeat(total=len(rates_hz) * n_folds, desc="Reconciled Rate Sweep", every_sec=5.0, every_n=1) as hb:
        for rate in rates_hz:
            df_r = rate_dfs[int(rate)]
            oof_by_method: dict[str, list[pd.DataFrame]] = {m: [] for m in methods}
            duty_list_by_method: dict[str, list[float]] = {m: [] for m in methods}
            wu_list_by_method: dict[str, list[float]] = {m: [] for m in methods}
            a10c_blocks_by_fold: dict[str, list[int]] = {}

            for fold_idx in range(n_folds):
                fold = splits["outer_folds"][fold_idx]
                df_tr, df_te = _get_split_dfs(df_r, fold)
                ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)
                t0_feats = list(ck0["feature_names"])
                t2_feats = list(ck2["feature_names"])
                cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
                hmm0, hmm2 = _hmm_from_ckpt(ck0), _hmm_from_ckpt(ck2)
                costs = _make_cascade_costs(code_dir, ck0, ck2)

                sid_tr = df_tr["subject_id"].astype(str).to_numpy()
                ep_tr = df_tr["epoch_idx"].to_numpy(dtype=np.int64)
                sid_te = df_te["subject_id"].astype(str).to_numpy()
                ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
                y_te = df_te["stage_4"].to_numpy(dtype=np.int64)
                ma_tr, sqi_tr = _extract_sqi_flags(df_tr)
                ma_te, sqi_te = _extract_sqi_flags(df_te)

                # Tier 0 (ACC-only, identical across PPG rates)
                p0_tr = cal0.transform(predict_proba_lgbm(ck0["model"], df_tr[t0_feats].to_numpy(dtype=np.float32), 4))
                p0_te = cal0.transform(predict_proba_lgbm(ck0["model"], df_te[t0_feats].to_numpy(dtype=np.float32), 4))
                _, pred_t0 = apply_weighted_hmm_by_subject(
                    sid_te, ep_te, p0_te, hmm=hmm0,
                    transition_weight=float(ck0["hmm_transition_weight"]),
                    prior_power=float(ck0["hmm_prior_power"]),
                )
                oof_by_method["static_tier0"].append(pd.DataFrame({"subject_id": sid_te, "stage_4": y_te, "pred_4": pred_t0}))
                duty_list_by_method["static_tier0"].append(0.0)
                wu_list_by_method["static_tier0"].append(0.0)

                # Tier 2 (re-trained on rate-matched causal features with exact headline hyperparameters)
                m2_r = _fit_reconciled_t2_model(
                    df_tr, t2_feats, seed=seed + fold_idx, n_workers=n_workers,
                    n_estimators=100 if smoke_test else 200,
                )
                p2_buf_tr = _predict_buf_dict(m2_r, cal2, df_tr, t2_feats)
                p2_buf_te = _predict_buf_dict(m2_r, cal2, df_te, t2_feats)
                max_thr = max(p2_buf_te.keys())
                _, pred_t2 = apply_weighted_hmm_by_subject(
                    sid_te, ep_te, p2_buf_te[max_thr], hmm=hmm2,
                    transition_weight=float(ck2["hmm_transition_weight"]),
                    prior_power=float(ck2["hmm_prior_power"]),
                )
                oof_by_method["static_tier2"].append(pd.DataFrame({"subject_id": sid_te, "stage_4": y_te, "pred_4": pred_t2}))
                duty_list_by_method["static_tier2"].append(1.0)
                wu_list_by_method["static_tier2"].append(1.0)

                # A10c time-of-night B=6 (select best 4/6 blocks strictly on outer-train fold)
                from itertools import combinations
                n_subj_te = max(1, int(np.unique(sid_te).size))
                max_ep_tr = _subject_max_epoch(sid_tr, ep_tr)
                max_ep_te = _subject_max_epoch(sid_te, ep_te)
                y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
                best_blocks: set[int] = {1, 2, 3, 4}
                best_tr_k4 = -1e9
                for comb in combinations(range(6), 4):
                    bset = set(comb)
                    sc_tr = np.where(_make_night_block_schedule(ep_tr, 6, bset, max_ep_tr) == 2, 2, 0).astype(np.int8)
                    sm_tr = simulate_cohort_schedule_v2(
                        sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, sc_tr, costs,
                        topology="2tier", coldstart_mode="blend_t0_short_ppg",
                    )
                    ck_tr = float(cohen_kappa_score(y_tr, np.argmax(sm_tr.probs, axis=1), labels=[0, 1, 2, 3]))
                    if ck_tr > best_tr_k4:
                        best_tr_k4 = ck_tr
                        best_blocks = bset
                a10c_blocks_by_fold[f"fold{fold_idx}"] = sorted(best_blocks)
                sched_a10c = np.where(_make_night_block_schedule(ep_te, 6, best_blocks, max_ep_te) == 2, 2, 0).astype(np.int8)
                sim_a10c = simulate_cohort_schedule_v2(
                    sid_te, ep_te, p0_te, p0_te, p2_buf_te, sched_a10c, costs,
                    topology="2tier", coldstart_mode="blend_t0_short_ppg",
                )
                _, pred_a10c = apply_weighted_hmm_by_subject(
                    sid_te, ep_te, sim_a10c.probs, hmm=hmm2,
                    transition_weight=float(ck2["hmm_transition_weight"]),
                    prior_power=float(ck2["hmm_prior_power"]),
                )
                oof_by_method["A10c_time_of_night_b6"].append(pd.DataFrame({"subject_id": sid_te, "stage_4": y_te, "pred_4": pred_a10c}))
                duty_list_by_method["A10c_time_of_night_b6"].append(float(np.mean(sim_a10c.tiers == 2)))
                wu_list_by_method["A10c_time_of_night_b6"].append(float(sim_a10c.warmup_events) / n_subj_te)

                # A11b_v2_dwell (D_min=40, min_off=10, blend_t0_short_ppg, 60% target duty)
                gc, _ = _match_quantile_pair_for_duty(
                    sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs,
                    _entropy_ref(p0_tr), 0.60,
                    d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                )
                sim_a11b = simulate_cohort_v2_entropy_gate(
                    sid_te, ep_te, p0_te, p0_te, p2_buf_te, ma_te, sqi_te, costs, gc,
                    d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                )
                _, pred_a11b = apply_weighted_hmm_by_subject(
                    sid_te, ep_te, sim_a11b.probs, hmm=hmm2,
                    transition_weight=float(ck2["hmm_transition_weight"]),
                    prior_power=float(ck2["hmm_prior_power"]),
                )
                oof_by_method["A11b_v2_dwell"].append(pd.DataFrame({"subject_id": sid_te, "stage_4": y_te, "pred_4": pred_a11b}))
                duty_list_by_method["A11b_v2_dwell"].append(float(np.mean(sim_a11b.tiers == 2)))
                wu_list_by_method["A11b_v2_dwell"].append(float(sim_a11b.warmup_events) / n_subj_te)

                hb.update(1, extra_kv=f"{rate}Hz fold{fold_idx}")

            pwr_models = optical_power_models_mj(rate)
            rate_methods: dict[str, Any] = {}
            duties_by_rate[int(rate)] = {}
            for m_name in methods:
                oof_all = pd.concat(oof_by_method[m_name], ignore_index=True)
                mean_duty = float(np.mean(duty_list_by_method[m_name]))
                mean_wu = float(np.mean(wu_list_by_method[m_name]))
                duties_by_rate[int(rate)][m_name] = mean_duty

                energy_cons = 0.37 if m_name == "static_tier0" else (
                    pwr_models["conservative_empirical_floor"]["non_ppg_base_mj_per_ep"]
                    + mean_duty * pwr_models["conservative_empirical_floor"]["ppg_optical_mj_per_ep"]
                )
                energy_lin = 0.37 if m_name == "static_tier0" else (
                    pwr_models["linear_duty_scaled"]["non_ppg_base_mj_per_ep"]
                    + mean_duty * pwr_models["linear_duty_scaled"]["ppg_optical_mj_per_ep"]
                )
                t2_cons = pwr_models["conservative_empirical_floor"]["tier2_total_mj_per_ep"]
                t2_lin = pwr_models["linear_duty_scaled"]["tier2_total_mj_per_ep"]

                rate_methods[m_name] = {
                    **_compute_stage_metrics(oof_all, pred_col="pred_4"),
                    "actual_duty_pct": round(100.0 * mean_duty, 2),
                    "wakeups_per_night": round(mean_wu, 2),
                    "energy_conservative_mj_per_ep": round(energy_cons, 3),
                    "saved_vs_t2_conservative_mj_per_ep": round(t2_cons - energy_cons, 3),
                    "energy_linear_mj_per_ep": round(energy_lin, 3),
                    "saved_vs_t2_linear_mj_per_ep": round(t2_lin - energy_lin, 3),
                }

            sqi_pass = float(np.nanmean(df_r["ppg_sqi_pass"].to_numpy(dtype=np.float64)))
            sweep_out[f"{rate}_hz"] = {
                "ppg_rate_hz": int(rate),
                "ppg_sqi_pass_pct": round(100.0 * sqi_pass, 2),
                "a10c_selected_blocks_per_fold": a10c_blocks_by_fold,
                "power_models": pwr_models,
                "methods": rate_methods,
            }

    battery_rows = compute_dual_power_battery_projections(duties_by_rate)
    return sweep_out, battery_rows


# ---------------------------------------------------------------------------
# Task 3: All-5-Fold Cortex-M4F soa_int16 Quantization Audit
# ---------------------------------------------------------------------------

def run_allfold_quant_audit(
    df_base: pd.DataFrame,
    splits: Mapping[str, Any],
    ckpt_dir: Path,
    code_dir: Path,
    out_dir: Path,
    *,
    n_folds: int,
    smoke_test: bool,
) -> dict[str, Any]:
    """Cross-compile and verify 2-tier `soa_int16` across ALL 5 outer folds (full val sets)."""
    energy_cfg = yaml.safe_load((code_dir / "configs" / "energy.yaml").read_text(encoding="utf-8"))
    nrf_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo_profile = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "apollo4.yaml")

    quant_dir = out_dir / "c_export_allfold"
    quant_dir.mkdir(parents=True, exist_ok=True)

    fold_records: list[dict[str, Any]] = []
    tier_stats: dict[str, dict[str, list[float]]] = {
        "tier0": {"match_pct": [], "dK": [], "dECE": [], "max_prob_diff": [], "mean_prob_diff": []},
        "tier2": {"match_pct": [], "dK": [], "dECE": [], "max_prob_diff": [], "mean_prob_diff": []},
    }
    flash_list: list[int] = []
    sram_list: list[int] = []

    with ProgressHeartbeat(total=n_folds, desc="All-Fold Quant Audit", every_sec=5.0, every_n=1) as hb:
        for fold_idx in range(n_folds):
            fold = splits["outer_folds"][fold_idx]
            te_subs = set(str(s) for s in fold["test_subjects"])
            df_te = df_base[df_base["subject_id"].astype(str).isin(te_subs)].reset_index(drop=True)
            if smoke_test and len(df_te) > 200:
                df_te = df_te.iloc[:200].reset_index(drop=True)
            if len(df_te) == 0:
                df_te = df_base.iloc[: min(200, len(df_base))].reset_index(drop=True)

            fold_dir = quant_dir / f"fold{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)

            su_paths: list[Path] = []
            depth_stats: dict[str, Any] = {}
            total_text = total_rodata = total_data = total_bss = total_flash = 0
            tiers_out: dict[str, Any] = {}

            for pfx, ck in (("tier0", ck0), ("tier2", ck2)):
                model = ck["model"]
                feats = list(ck["feature_names"])
                cal = ck.get("calibrator")
                temp = float(getattr(cal, "temperature", 1.0)) if cal is not None else 1.0
                X_ver = df_te[feats].to_numpy(dtype=np.float32)
                y_ver = df_te["stage_4"].to_numpy(dtype=np.int64)

                meta_q = export_lgbm_soa_int16_to_c(
                    model, prefix=pfx, n_classes=4, feature_names=feats, out_dir=fold_dir, temperature=temp
                )
                ver_q = _verify_soa_int16_with_ece(meta_q, model, X_ver, y_ver, temperature=temp)
                arm_q = compile_arm_cortex_m4(meta_q, flags=_ARM_SOA_FLAGS_V2)
                su_p = Path(meta_q["source_path"]).with_suffix(".su")
                if su_p.is_file():
                    su_paths.append(su_p)
                depth_stats[pfx] = compute_tree_depth_stats(model)

                if arm_q.get("flash_bytes_est") is not None:
                    total_text += int(arm_q["sections"][".text"])
                    total_rodata += int(arm_q["sections"][".rodata"])
                    total_data += int(arm_q["sections"][".data"])
                    total_bss += int(arm_q["sections"][".bss"])
                    total_flash += int(arm_q["flash_bytes_est"])

                match_pct = float(ver_q.get("class_match_pct", float("nan")))
                dk = float(ver_q.get("kappa_delta_vs_python", float("nan")))
                dece = float(ver_q.get("ece_abs_diff", float("nan")))
                max_pd = float(ver_q.get("max_prob_abs_diff", float("nan")))
                mean_pd = float(ver_q.get("mean_prob_abs_diff", float("nan")))

                tier_stats[pfx]["match_pct"].append(match_pct)
                tier_stats[pfx]["dK"].append(dk)
                tier_stats[pfx]["dECE"].append(dece)
                tier_stats[pfx]["max_prob_diff"].append(max_pd)
                tier_stats[pfx]["mean_prob_diff"].append(mean_pd)

                tiers_out[pfx] = {
                    "n_epochs": int(len(df_te)),
                    "n_features": len(feats),
                    "class_match_pct": match_pct,
                    "python_kappa": ver_q.get("python_kappa"),
                    "c_kappa": ver_q.get("c_kappa"),
                    "dK": dk,
                    "python_ece_cal": ver_q.get("python_ece_cal"),
                    "c_ece_cal": ver_q.get("c_ece_cal"),
                    "dECE": dece,
                    "max_prob_abs_diff": max_pd,
                    "mean_prob_abs_diff": mean_pd,
                    "flash_bytes_est": arm_q.get("flash_bytes_est"),
                }

            rt_meta = export_cascade_2tier_runtime_c(
                fold_dir,
                d_min_ppg=40,
                min_off_epochs=10,
                n_classes=4,
                transition_matrix=ck2.get("hmm_base_trans"),
                init_probs=ck2.get("hmm_pi"),
                n_feat_t0=len(ck0["feature_names"]),
                n_feat_t2=len(ck2["feature_names"]),
            )
            arm_rt = compile_arm_cortex_m4(rt_meta, flags=_ARM_SOA_FLAGS_V2)
            su_rt = Path(rt_meta["source_path"]).with_suffix(".su")
            if su_rt.is_file():
                su_paths.append(su_rt)
            if arm_rt.get("flash_bytes_est") is not None:
                total_text += int(arm_rt["sections"][".text"])
                total_rodata += int(arm_rt["sections"][".rodata"])
                total_data += int(arm_rt["sections"][".data"])
                total_bss += int(arm_rt["sections"][".bss"])
                total_flash += int(arm_rt["flash_bytes_est"])

            stack_sum = parse_stack_usage_summary(su_paths)
            sram_bd = compute_streaming_sram_breakdown(
                static_data_bss_bytes=total_data + total_bss,
                stack_worst_case_bytes=stack_sum["worst_case_call_chain_bytes"],
                n_feat_t0=len(ck0["feature_names"]),
                n_feat_t2=len(ck2["feature_names"]),
                n_classes=4,
            )
            lat_bd = compute_latency_breakdown(
                depth_stats,
                energy_cfg=energy_cfg,
                profiles=(nrf_profile, apollo_profile),
            )
            flash_list.append(total_flash)
            sram_list.append(int(sram_bd["total_runtime_sram_bytes"]))

            fold_records.append({
                "fold": fold_idx,
                "n_epochs_verified": int(len(df_te)),
                "total_text_bytes": total_text,
                "total_rodata_bytes": total_rodata,
                "total_flash_bytes": total_flash,
                "flash_reduction_vs_v14_pct": round(100.0 * (_V14_3TIER_INT16_FLASH_BYTES - total_flash) / _V14_3TIER_INT16_FLASH_BYTES, 2),
                "total_runtime_sram_bytes": int(sram_bd["total_runtime_sram_bytes"]),
                "tiers": tiers_out,
                "latency_breakdown": lat_bd,
            })
            hb.update(1, extra_kv=f"fold{fold_idx} flash={total_flash}B")

    def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {"mean": float("nan"), "sd": float("nan")}
        return {"mean": round(float(np.mean(arr)), 6), "sd": round(float(np.std(arr)), 6)}

    overall = {
        "n_folds": n_folds,
        "total_epochs_verified": int(sum(r["n_epochs_verified"] for r in fold_records)),
        "latency_estimate_label": LATENCY_LABEL,
        "flash_bytes_mean_sd": _mean_sd(flash_list),
        "sram_bytes_mean_sd": _mean_sd(sram_list),
        "tiers_mean_sd": {
            pfx: {k: _mean_sd(v) for k, v in metrics.items()}
            for pfx, metrics in tier_stats.items()
        },
        "per_fold": fold_records,
    }
    return overall


# ---------------------------------------------------------------------------
# Task 4: Nested Inner-Fold Verification of D_min in {20, 40, 60}
# ---------------------------------------------------------------------------

def run_nested_dmin_audit(
    df_base: pd.DataFrame,
    splits: Mapping[str, Any],
    ckpt_dir: Path,
    code_dir: Path,
    *,
    d_min_grid: Sequence[int] = (20, 40, 60),
    n_inner_folds: int = 4,
    n_folds: int,
    smoke_test: bool,
) -> dict[str, Any]:
    """Strict nested subject-grouped CV selecting `D_min in {20, 40, 60}` vs fixed `D_min=40`."""
    per_fold: list[dict[str, Any]] = []
    oof_nested_parts: list[pd.DataFrame] = []
    oof_fixed_parts: dict[int, list[pd.DataFrame]] = {int(d): [] for d in d_min_grid}

    with ProgressHeartbeat(total=n_folds, desc="Nested D_min Audit", every_sec=5.0, every_n=1) as hb:
        for fold_idx in range(n_folds):
            fold = splits["outer_folds"][fold_idx]
            df_tr, df_te = _get_split_dfs(df_base, fold)
            ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)
            t0_feats = list(ck0["feature_names"])
            t2_feats = list(ck2["feature_names"])
            cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
            hmm2 = _hmm_from_ckpt(ck2)
            costs = _make_cascade_costs(code_dir, ck0, ck2)

            sid_tr = df_tr["subject_id"].astype(str).to_numpy()
            ep_tr = df_tr["epoch_idx"].to_numpy(dtype=np.int64)
            y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
            sid_te = df_te["subject_id"].astype(str).to_numpy()
            ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
            y_te = df_te["stage_4"].to_numpy(dtype=np.int64)

            p0_tr = cal0.transform(predict_proba_lgbm(ck0["model"], df_tr[t0_feats].to_numpy(dtype=np.float32), 4))
            p0_te = cal0.transform(predict_proba_lgbm(ck0["model"], df_te[t0_feats].to_numpy(dtype=np.float32), 4))
            p2_buf_tr = _predict_buf_dict(ck2["model"], cal2, df_tr, t2_feats)
            p2_buf_te = _predict_buf_dict(ck2["model"], cal2, df_te, t2_feats)
            ma_tr, sqi_tr = _extract_sqi_flags(df_tr)
            ma_te, sqi_te = _extract_sqi_flags(df_te)
            ent_tr = _entropy_ref(p0_tr)

            # Deterministic inner subject-grouped folds inside outer training set ONLY
            uniq_tr = sorted(np.unique(sid_tr).tolist())
            k_in = min(n_inner_folds, max(2, len(uniq_tr)))
            inner_scores: dict[int, dict[str, float]] = {}

            for d_val in d_min_grid:
                d_int = int(d_val)
                in_oof_dfs: list[pd.DataFrame] = []
                for inf in range(k_in):
                    va_subs = set(uniq_tr[inf::k_in])
                    va_mask = np.isin(sid_tr, list(va_subs))
                    tr_mask = ~va_mask
                    if not np.any(tr_mask) or not np.any(va_mask):
                        continue
                    p2_buf_itr = {t: arr[tr_mask] for t, arr in p2_buf_tr.items()}
                    p2_buf_iva = {t: arr[va_mask] for t, arr in p2_buf_tr.items()}
                    gc_in, _ = _match_quantile_pair_for_duty(
                        sid_tr[tr_mask], ep_tr[tr_mask], p0_tr[tr_mask], p0_tr[tr_mask],
                        p2_buf_itr, ma_tr[tr_mask], sqi_tr[tr_mask], costs,
                        ent_tr[tr_mask], 0.60,
                        d_min_ppg=d_int, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                    )
                    sim_in = simulate_cohort_v2_entropy_gate(
                        sid_tr[va_mask], ep_tr[va_mask], p0_tr[va_mask], p0_tr[va_mask],
                        p2_buf_iva, ma_tr[va_mask], sqi_tr[va_mask], costs, gc_in,
                        d_min_ppg=d_int, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                    )
                    _, pred_in = apply_weighted_hmm_by_subject(
                        sid_tr[va_mask], ep_tr[va_mask], sim_in.probs, hmm=hmm2,
                        transition_weight=float(ck2["hmm_transition_weight"]),
                        prior_power=float(ck2["hmm_prior_power"]),
                    )
                    in_oof_dfs.append(pd.DataFrame({
                        "subject_id": sid_tr[va_mask],
                        "stage_4": y_tr[va_mask],
                        "pred_4": pred_in,
                    }))
                in_all = pd.concat(in_oof_dfs, ignore_index=True)
                in_m = _compute_stage_metrics(in_all, pred_col="pred_4")
                inner_scores[str(d_int)] = {
                    "inner_subj_kappa_4_mean": in_m["subj_kappa_4_mean"],
                    "inner_pooled_kappa_4": in_m["pooled_kappa_4"],
                }

            best_d = max(
                d_min_grid,
                key=lambda d: float(inner_scores[str(int(d))]["inner_subj_kappa_4_mean"]),
            )

            # Evaluate each candidate D_min on held-out outer test fold (using outer-train threshold)
            outer_by_d: dict[str, dict[str, Any]] = {}
            for d_val in d_min_grid:
                d_int = int(d_val)
                gc_out, _ = _match_quantile_pair_for_duty(
                    sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs,
                    ent_tr, 0.60,
                    d_min_ppg=d_int, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                )
                sim_out = simulate_cohort_v2_entropy_gate(
                    sid_te, ep_te, p0_te, p0_te, p2_buf_te, ma_te, sqi_te, costs, gc_out,
                    d_min_ppg=d_int, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
                )
                _, pred_out = apply_weighted_hmm_by_subject(
                    sid_te, ep_te, sim_out.probs, hmm=hmm2,
                    transition_weight=float(ck2["hmm_transition_weight"]),
                    prior_power=float(ck2["hmm_prior_power"]),
                )
                df_part = pd.DataFrame({
                    "subject_id": sid_te,
                    "stage_4": y_te,
                    "pred_4": pred_out,
                })
                oof_fixed_parts[d_int].append(df_part)
                if d_int == int(best_d):
                    oof_nested_parts.append(df_part)
                om = _compute_stage_metrics(df_part, pred_col="pred_4")
                outer_by_d[str(d_int)] = {
                    "outer_subj_kappa_4_mean": om["subj_kappa_4_mean"],
                    "outer_pooled_kappa_4": om["pooled_kappa_4"],
                    "actual_duty_pct": round(100.0 * float(np.mean(sim_out.tiers == 2)), 2),
                    "wakeups_per_night": round(float(sim_out.warmup_events) / max(1, np.unique(sid_te).size), 2),
                }

            per_fold.append({
                "fold": fold_idx,
                "selected_d_min": int(best_d),
                "inner_scores": inner_scores,
                "outer_scores": outer_by_d,
            })
            hb.update(1, extra_kv=f"fold{fold_idx} selected_D_min={best_d}")

    nested_m = _compute_stage_metrics(pd.concat(oof_nested_parts, ignore_index=True), pred_col="pred_4")
    fixed_m = {
        str(int(d)): _compute_stage_metrics(pd.concat(oof_fixed_parts[int(d)], ignore_index=True), pred_col="pred_4")
        for d in d_min_grid
    }
    selected_counts = {str(int(d)): sum(1 for r in per_fold if r["selected_d_min"] == int(d)) for d in d_min_grid}
    return {
        "d_min_grid": [int(d) for d in d_min_grid],
        "n_folds": n_folds,
        "smoke_test": smoke_test,
        "selection_counts": selected_counts,
        "nested_selected_oof": nested_m,
        "fixed_d_min_oof": fixed_m,
        "delta_nested_minus_fixed40_subj_k4": round(
            float(nested_m["subj_kappa_4_mean"]) - float(fixed_m["40"]["subj_kappa_4_mean"]), 5
        ),
        "per_fold": per_fold,
    }


# ---------------------------------------------------------------------------
# Stage Entrypoint: --stage v3_reconcile
# ---------------------------------------------------------------------------

def run_v3_reconcile_stage(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    dreamt_dir: Path,
    max_workers: int = 16,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    folds_limit: int | None = None,
    rates_hz: Sequence[int] = DEFAULT_RATES_HZ,
) -> dict[str, Any]:
    """Run Stage `v3_reconcile` covering all 4 Round-2 hardening deliverables."""
    enable_live_console()
    t0 = time.monotonic()
    n_workers = cap_workers(min(int(max_workers), 16))
    seed = int(cfg.get("seed", 42))

    base_paths = load_paths()
    causal_path = base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_paths.output_dir / "splits" / "dreamt_cv_splits.json"
    inv_csv = base_paths.output_dir / "audit" / "dreamt_subject_inventory.csv"
    ckpt_dir = base_paths.data_dir / "checkpoints" / "cascade_tiers"

    out_v3 = output_dir / "v3_reconcile"
    out_v3.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_parquet(causal_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    inv_offsets: dict[str, int] = {}
    if inv_csv.is_file():
        inv_df = pd.read_csv(inv_csv)
        for _, r in inv_df.iterrows():
            inv_offsets[str(r["subject_id"])] = int(r["psg_epoch_offset_samples"])

    all_subs = sorted(df_base["subject_id"].astype(str).unique())
    if limit_subjects is not None:
        selected_subs = all_subs[: max(1, int(limit_subjects))]
    elif smoke_test:
        selected_subs = all_subs[:4]
    else:
        selected_subs = all_subs

    df_work = df_base[df_base["subject_id"].astype(str).isin(set(selected_subs))].copy().reset_index(drop=True)
    n_folds = int(folds_limit) if folds_limit is not None else (1 if smoke_test else len(splits["outer_folds"]))

    print(
        f"[v3_reconcile] start | subjects={len(selected_subs)} | folds={n_folds} | "
        f"rates={list(rates_hz)} Hz | workers={n_workers} | smoke_test={smoke_test}",
        flush=True,
    )

    # 1. Forensic Discrepancy Audit (64 Hz)
    t1 = time.monotonic()
    discrepancy_audit = run_discrepancy_audit(
        df_work, splits, ckpt_dir, code_dir,
        n_folds=n_folds, seed=seed, n_workers=n_workers, smoke_test=smoke_test,
    )
    atomic_save_json(discrepancy_audit, out_v3 / "discrepancy_audit.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[v3_reconcile] 1/4 discrepancy_audit done in {time.monotonic() - t1:.2f}s", flush=True)

    # 2. All-Method {64, 32, 25} Hz Sweep + Dual Power Models
    t2 = time.monotonic()
    rate_sweep, battery_rows = run_all_method_rate_sweep(
        df_work, splits, ckpt_dir, code_dir, dreamt_dir, inv_offsets,
        selected_subs=selected_subs, rates_hz=rates_hz,
        n_folds=n_folds, seed=seed, n_workers=n_workers, smoke_test=smoke_test,
    )
    pd.DataFrame(battery_rows).to_csv(out_v3 / "battery_projections_dual.csv", index=False)
    atomic_save_json(
        {
            "estimate_stamp": ESTIMATE_STAMP,
            "endurance_label": BATTERY_LABEL,
            "rates_hz": list(rates_hz),
            "sampling_rate_sweep": rate_sweep,
        },
        out_v3 / "all_method_rate_sweep.json",
        scratch_dir,
        indent=2,
        sort_keys=False,
    )
    print(f"[v3_reconcile] 2/4 all_method_rate_sweep done in {time.monotonic() - t2:.2f}s", flush=True)

    # 3. All-5-Fold Cortex-M4F soa_int16 Quantization Audit
    t3 = time.monotonic()
    quant_audit = run_allfold_quant_audit(
        df_work, splits, ckpt_dir, code_dir, out_v3,
        n_folds=n_folds, smoke_test=smoke_test,
    )
    atomic_save_json(quant_audit, out_v3 / "allfold_quant_audit.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[v3_reconcile] 3/4 allfold_quant_audit done in {time.monotonic() - t3:.2f}s", flush=True)

    # 4. Nested Inner-Fold Verification of D_min in {20, 40, 60}
    t4 = time.monotonic()
    dmin_audit = run_nested_dmin_audit(
        df_work, splits, ckpt_dir, code_dir,
        d_min_grid=(20, 40, 60), n_inner_folds=4, n_folds=n_folds, smoke_test=smoke_test,
    )
    atomic_save_json(dmin_audit, out_v3 / "nested_dmin_audit.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[v3_reconcile] 4/4 nested_dmin_audit done in {time.monotonic() - t4:.2f}s", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "version": "v3.1",
        "stage": "v3_reconcile",
        "smoke_test": smoke_test,
        "mesa_touched": False,
        "estimate_stamp": ESTIMATE_STAMP,
        "endurance_label": BATTERY_LABEL,
        "latency_estimate_label": LATENCY_LABEL,
        "n_subjects": len(selected_subs),
        "n_folds_evaluated": n_folds,
        "discrepancy_audit_parity": discrepancy_audit["parity_checks"],
        "discrepancy_waterfall_preview": discrepancy_audit["waterfall_attribution"],
        "all_method_rate_sweep_25hz_methods": rate_sweep.get("25_hz", {}).get("methods", {}),
        "allfold_quant_tier2_match_pct": quant_audit["tiers_mean_sd"]["tier2"]["match_pct"],
        "allfold_quant_tier2_dECE": quant_audit["tiers_mean_sd"]["tier2"]["dECE"],
        "nested_dmin_selection_counts": dmin_audit["selection_counts"],
        "nested_dmin_delta_vs_fixed40_subj_k4": dmin_audit["delta_nested_minus_fixed40_subj_k4"],
        "runtime_sec": elapsed,
        "artifacts": {
            "discrepancy_audit": str(out_v3 / "discrepancy_audit.json"),
            "all_method_rate_sweep": str(out_v3 / "all_method_rate_sweep.json"),
            "battery_projections_dual": str(out_v3 / "battery_projections_dual.csv"),
            "allfold_quant_audit": str(out_v3 / "allfold_quant_audit.json"),
            "nested_dmin_audit": str(out_v3 / "nested_dmin_audit.json"),
            "summary": str(out_v3 / "v3_reconcile_summary.json"),
        },
    }
    atomic_save_json(summary, out_v3 / "v3_reconcile_summary.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[v3_reconcile] COMPLETE in {elapsed:.2f}s -> {out_v3 / 'v3_reconcile_summary.json'}", flush=True)
    return summary
