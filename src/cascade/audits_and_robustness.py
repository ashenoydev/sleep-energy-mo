"""Phase 4B reviewer-grade diagnostics and multi-modal robustness audits.

Reads saved Phase 4A checkpoints, summary JSON, quantile sweep CSV, and routing
traces (zero retraining of LightGBM tier models) and emits compact diagnostic
artifacts under `OUTPUT_DIR/cascade/` (or `OUTPUT_DIR/smoke_test/cascade/` under
`--smoke-test`):

1. `calibration_reliability.json`  — 10-bin reliability diagrams, ECE, MCE, Brier (pre vs post)
2. `stage_conditioned_routing.json` — % Wake/Light/Deep/REM + transition vs steady-state routed to T0/T1/T2
3. `buffer_fill_tax_audit.json`     — cold-start buffer-fill (1..10 ep) vs steady-state (>10 ep) tax
4. `tier_failure_audit.json`        — per-tier accuracy, kappa, top error pair, SQI abort, 4x4 CM
5. `case_study_traces.parquet`      — 2 contrasting held-out patients (low vs high frag / OSA)
6. `calibration_regret_empirical.json` — quantitative Prop-2 Spearman r + 5,000-rep subject bootstrap
7. `per_subject_cascade_summary.csv` — per-subject clinical metadata + side-by-side policy metrics
8. `robustness_audit.json`          — 5-seed PPG dropout, EDA/TEMP dropout, motion burst + drift
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from src.audit.label_maps import get_class_names
from src.cascade.gate import (
    COUNTERFACTUAL_STAMP,
    CascadeCosts,
    GateConfig,
    compute_ppg_warmup_penalty_mj,
    normalized_entropy,
    project_battery_nights,
    simulate_cohort_entropy_gate,
    simulate_cohort_schedule,
    simulate_subject_entropy_gate,
)
from src.cascade.simulate import (
    _extract_sqi_flags,
    _make_night_block_schedule,
    _select_operating_point,
    _subject_max_epoch,
)
from src.cascade.tiers import (
    apply_ppg_buffer_fill_mask,
    apply_weighted_hmm_by_subject,
    compute_partial_ppg_abort_energy_mj,
    fit_isotonic_calibrator,
    fit_temperature_calibrator,
    fit_vector_calibrator,
    ppg_buffer_fill_thresholds,
    predict_proba_lgbm,
)
from src.energy.dag import ESTIMATE_STAMP, EnergyDAG, MCUProfile, load_yaml_file
from src.eval.metrics import (
    compute_calibration_metrics,
    compute_night_endpoints_single,
)
from src.models.temporal_smoother import CausalHMMSmoother
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import load_paths
from src.utils.progress import ProgressHeartbeat, _format_duration, enable_live_console

_EPS = 1e-12
_STAGE_NAMES = ("Wake", "Light", "Deep", "REM")


def _update_live_4b(live_path: Path, scratch_dir: Path, payload: dict[str, Any]) -> None:
    p = dict(payload)
    p["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    atomic_save_json(p, live_path, scratch_dir, indent=2, sort_keys=False)


def _compute_reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute 10-bin top-label reliability diagram, ECE, MCE, and multiclass Brier."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    n = int(yt.size)
    if n == 0:
        return {"ece": None, "mce": None, "brier": None, "n_epochs": 0, "bins": []}

    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == yt).astype(np.float64)

    base = compute_calibration_metrics(yt, p, n_bins=n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict[str, Any]] = []
    ece_recalc = 0.0
    mce = 0.0
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append({
                "bin": b,
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "count": 0,
                "mean_conf": None,
                "empirical_acc": None,
                "abs_gap": None,
            })
            continue
        mc = float(np.mean(conf[mask]))
        ea = float(np.mean(acc[mask]))
        gap = abs(ea - mc)
        ece_recalc += (cnt / n) * gap
        if gap > mce:
            mce = gap
        bins_out.append({
            "bin": b,
            "lo": round(lo, 2),
            "hi": round(hi, 2),
            "count": cnt,
            "mean_conf": round(mc, 5),
            "empirical_acc": round(ea, 5),
            "abs_gap": round(gap, 5),
        })

    return {
        "n_epochs": n,
        "ece": round(float(base["ece"]), 5),
        "ece_recalc": round(float(ece_recalc), 5),
        "mce": round(float(mce), 5),
        "brier": round(float(base["brier"]), 5),
        "bins": bins_out,
    }


def _safe_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float | None:
    if y_true.size < 2:
        return None
    if len(np.unique(y_true)) < 2 and len(np.unique(y_pred)) < 2:
        return None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = float(cohen_kappa_score(y_true, y_pred, labels=list(range(n_classes))))
    return round(k, 5) if math.isfinite(k) else None


def _safe_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    if y_true.size == 0:
        return 0.0
    return round(
        float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        5,
    )


def _hmm_from_ckpt(ckpt: Mapping[str, Any]) -> CausalHMMSmoother:
    hmm = CausalHMMSmoother(n_classes=int(ckpt["hmm_base_trans"].shape[0]))
    hmm.pi_ = np.asarray(ckpt["hmm_pi"], dtype=np.float64)
    hmm.base_trans_ = np.asarray(ckpt["hmm_base_trans"], dtype=np.float64)
    hmm.prior_ = np.asarray(ckpt["hmm_prior"], dtype=np.float64)
    hmm.eps = 1e-12
    return hmm


def _load_fold_ckpts(ckpt_dir: Path, fold_num: int) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for tid in (0, 1, 2):
        matches = sorted(ckpt_dir.glob(f"fold{fold_num}_tier{tid}_*.pkl"))
        if not matches:
            raise FileNotFoundError(f"Missing checkpoint fold{fold_num}_tier{tid}_*.pkl in {ckpt_dir}")
        with open(matches[0], "rb") as f:
            out[tid] = pickle.load(f)
    return out


def _predict_t2_buf(
    ckpt2: Mapping[str, Any],
    df_split: pd.DataFrame,
    *,
    n_classes: int = 4,
    calibrated: bool = True,
) -> dict[int, np.ndarray]:
    feats = list(ckpt2["feature_names"])
    X = df_split[feats].to_numpy(dtype=np.float32)
    thrs = ppg_buffer_fill_thresholds(feats)
    cal = ckpt2["calibrator"]
    out: dict[int, np.ndarray] = {}
    for thr in thrs:
        if thr == thrs[-1]:
            Xb = X
        else:
            Xb = apply_ppg_buffer_fill_mask(X, feats, consec_ppg_epochs=thr)
        pr = predict_proba_lgbm(ckpt2["model"], Xb, n_classes)
        out[thr] = cal.transform(pr) if calibrated else pr
    return out


def _reconstruct_gate_config(
    ent_ref: np.ndarray,
    meta: Mapping[str, Any],
    *,
    use_sqi: bool,
) -> GateConfig:
    """Reconstruct exact Phase 4A Schmitt-trigger GateConfig from saved quantile sweep row."""
    q_down_21 = float(meta["q_down_21"])
    q_up_12 = float(meta["q_up_12"])
    lam = float(meta["ema_lambda"])
    dwell = int(meta["dwell_epochs"])

    tau_down_21 = float(np.quantile(ent_ref, q_down_21))
    tau_up_12 = max(float(np.quantile(ent_ref, q_up_12)), tau_down_21 + 1e-4)
    q_up_01 = max(0.05, q_up_12 - 0.30)
    q_down_10 = max(0.02, q_up_01 - 0.12)
    tau_up_01 = float(np.quantile(ent_ref, q_up_01))
    tau_down_10 = min(float(np.quantile(ent_ref, q_down_10)), tau_up_01 - 1e-4)
    return GateConfig(
        tau_up_01=tau_up_01,
        tau_down_10=tau_down_10,
        tau_up_12=tau_up_12,
        tau_down_21=tau_down_21,
        ema_lambda=lam,
        dwell_epochs=dwell,
        use_motion_sqi_pregate=use_sqi,
        use_ppg_sqi_fallback=use_sqi,
    )


def _compute_transition_mask(subject_ids: np.ndarray, epoch_idx: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True for epochs where y_t differs from y_{t-1} or y_{t+1} within the same subject."""
    n = y.size
    is_trans = np.zeros(n, dtype=bool)
    order = np.lexsort((epoch_idx, subject_ids))
    sid_s = subject_ids[order]
    bounds = np.flatnonzero(sid_s[1:] != sid_s[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    for s, e in zip(starts, ends):
        pos = order[s:e]
        ys = y[pos]
        if ys.size <= 1:
            continue
        t_local = np.zeros(ys.size, dtype=bool)
        t_local[1:] |= (ys[1:] != ys[:-1])
        t_local[:-1] |= (ys[:-1] != ys[1:])
        is_trans[pos] = t_local
    return is_trans


def _stage_routing_table(
    y: np.ndarray,
    tiers: np.ndarray,
    is_trans: np.ndarray,
) -> dict[str, Any]:
    def _dist(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"n_epochs": 0, "tier0_pct": 0.0, "tier1_pct": 0.0, "tier2_pct": 0.0}
        return {
            "n_epochs": cnt,
            "tier0_pct": round(100.0 * float(np.sum(tiers[mask] == 0)) / cnt, 3),
            "tier1_pct": round(100.0 * float(np.sum(tiers[mask] == 1)) / cnt, 3),
            "tier2_pct": round(100.0 * float(np.sum(tiers[mask] == 2)) / cnt, 3),
        }

    by_stage = {name: _dist(y == idx) for idx, name in enumerate(_STAGE_NAMES)}
    return {
        "overall": _dist(np.ones(y.size, dtype=bool)),
        "by_stage": by_stage,
        "by_dynamics": {
            "transition": _dist(is_trans),
            "steady_state": _dist(~is_trans),
        },
    }


def _buffer_fill_audit_for_policy(
    sid: np.ndarray,
    ep: np.ndarray,
    y_true: np.ndarray,
    pred_pe: np.ndarray,
    pred_hmm: np.ndarray,
    tiers: np.ndarray,
    consec_ppg: np.ndarray,
    e_warmup_mj: float,
    *,
    warmup_events: int,
    buf_cutoff: int = 10,
) -> dict[str, Any]:
    n_subjects = max(1, int(len(np.unique(sid))))
    n_ep = max(1, int(y_true.size))
    t2_mask = (tiers == 2)
    n_t2 = int(np.sum(t2_mask))
    buf_mask = t2_mask & (consec_ppg >= 1) & (consec_ppg <= buf_cutoff)
    ss_mask = t2_mask & (consec_ppg > buf_cutoff)

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {
                "n_epochs": 0,
                "pct_of_tier2": 0.0,
                "pe_acc": None,
                "pe_kappa_4": None,
                "hmm_acc": None,
                "hmm_kappa_4": None,
            }
        return {
            "n_epochs": cnt,
            "pct_of_tier2": round(100.0 * cnt / max(1, n_t2), 3),
            "pe_acc": round(float(np.mean(pred_pe[mask] == y_true[mask])), 5),
            "pe_kappa_4": _safe_kappa(y_true[mask], pred_pe[mask]),
            "hmm_acc": round(float(np.mean(pred_hmm[mask] == y_true[mask])), 5),
            "hmm_kappa_4": _safe_kappa(y_true[mask], pred_hmm[mask]),
        }

    total_warmup_mj = float(warmup_events) * float(e_warmup_mj)
    return {
        "n_subjects": n_subjects,
        "n_total_epochs": int(y_true.size),
        "n_tier2_epochs": n_t2,
        "warmup_events_total": int(warmup_events),
        "warmups_per_night": round(float(warmup_events) / n_subjects, 3),
        "e_warmup_mj_per_event": round(float(e_warmup_mj), 4),
        "warmup_overhead_mj_per_night": round(total_warmup_mj / n_subjects, 3),
        "warmup_overhead_mj_per_epoch": round(total_warmup_mj / n_ep, 4),
        "buffer_fill_epochs_1_to_10": _slice_stats(buf_mask),
        "steady_state_epochs_gt_10": _slice_stats(ss_mask),
    }


def _tier_failure_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tiers: np.ndarray,
    sqi_pass: np.ndarray,
    *,
    tier_id: int,
    include_cm: bool = False,
) -> dict[str, Any]:
    mask = (tiers == tier_id)
    n_tot = max(1, int(y_true.size))
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {"n_epochs": 0, "pct_routed": 0.0}
    yt = y_true[mask]
    yp = y_pred[mask]
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    # Top off-diagonal misclassification pair
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_idx = int(np.argmax(cm_off))
    r, c = divmod(flat_idx, 4)
    top_cnt = int(cm_off[r, c])
    top_pair = f"{_STAGE_NAMES[r]}->{_STAGE_NAMES[c]}" if top_cnt > 0 else "none"
    sqi_abort_rate = float(np.mean(sqi_pass[mask] < 0.5))
    out: dict[str, Any] = {
        "n_epochs": cnt,
        "pct_routed": round(100.0 * cnt / n_tot, 3),
        "local_accuracy": round(float(np.mean(yt == yp)), 5),
        "local_kappa_4": _safe_kappa(yt, yp),
        "local_macro_f1": _safe_macro_f1(yt, yp),
        "top_misclass_pair": top_pair,
        "top_misclass_count": top_cnt,
        "mean_sqi_fail_rate_pct": round(100.0 * sqi_abort_rate, 3),
    }
    if include_cm:
        out["confusion_matrix_labels"] = list(_STAGE_NAMES)
        out["confusion_matrix_4x4"] = cm.astype(int).tolist()
    return out


def _count_switches_per_night(sid: np.ndarray, ep: np.ndarray, tiers: np.ndarray) -> float:
    order = np.lexsort((ep, sid))
    sid_s = sid[order]
    t_s = tiers[order]
    bounds = np.flatnonzero(sid_s[1:] != sid_s[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [sid.size]))
    sw = 0
    for s, e in zip(starts, ends):
        if e - s > 1:
            sw += int(np.sum(t_s[s + 1 : e] != t_s[s : e - 1]))
    return float(sw) / max(1, len(starts))


def _count_warmups_subject(tiers_subj: np.ndarray) -> int:
    if tiers_subj.size == 0:
        return 0
    w = 0
    prev = 0
    for t in range(tiers_subj.size):
        cur = int(tiers_subj[t])
        if cur == 2 and (t == 0 or prev != 2):
            w += 1
        prev = cur
    return w


def _ahi_bin(ahi: float | None) -> str:
    if ahi is None or not math.isfinite(ahi):
        return "unknown"
    if ahi < 5.0:
        return "normal_lt5"
    if ahi < 15.0:
        return "mild_5_15"
    if ahi < 30.0:
        return "moderate_15_30"
    return "severe_ge30"


def _subject_bootstrap_spearman(
    df_pts: pd.DataFrame,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Spearman r between `ece` and `regret` with subject-grouped bootstrap 95% CI."""
    x = df_pts["mean_tier_ece"].to_numpy(dtype=np.float64)
    y = df_pts["mean_regret"].to_numpy(dtype=np.float64)
    if x.size < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"spearman_r": None, "p_value": None, "ci95_low": None, "ci95_high": None, "n_points": int(x.size), "n_boot": n_boot}

    r_obs, p_obs = spearmanr(x, y)
    # Cluster bootstrap over outer folds (or calibration-mode × fold groups)
    rng = np.random.default_rng(seed)
    groups = df_pts["outer_fold"].unique()
    grp_indices = [np.flatnonzero(df_pts["outer_fold"].to_numpy() == g) for g in groups]
    n_g = len(grp_indices)
    boots: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([grp_indices[i] for i in pick])
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            continue
        rb, _ = spearmanr(xb, yb)
        if math.isfinite(rb):
            boots.append(float(rb))
    if not boots:
        return {"spearman_r": round(float(r_obs), 5), "p_value": float(p_obs), "ci95_low": None, "ci95_high": None, "n_points": int(x.size), "n_boot": n_boot}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "spearman_r": round(float(r_obs), 5),
        "p_value": float(p_obs),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "n_points": int(x.size),
        "n_boot": int(len(boots)),
        "bootstrap_unit": "outer_fold_cluster",
    }


def _subject_bootstrap_spearman_by_subject(
    subj_ece: np.ndarray,
    subj_regret: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Direct subject-level Spearman r + 5,000-rep subject bootstrap 95% CI."""
    n = subj_ece.size
    if n < 5 or np.std(subj_ece) < 1e-12 or np.std(subj_regret) < 1e-12:
        return {"spearman_r": None, "p_value": None, "ci95_low": None, "ci95_high": None, "n_subjects": int(n), "n_boot": n_boot}
    r_obs, p_obs = spearmanr(subj_ece, subj_regret)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = subj_ece[idx], subj_regret[idx]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            continue
        rb, _ = spearmanr(xb, yb)
        if math.isfinite(rb):
            boots.append(float(rb))
    if not boots:
        return {"spearman_r": round(float(r_obs), 5), "p_value": float(p_obs), "ci95_low": None, "ci95_high": None, "n_subjects": int(n), "n_boot": n_boot}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "spearman_r": round(float(r_obs), 5),
        "p_value": float(p_obs),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "n_subjects": int(n),
        "n_boot": int(len(boots)),
        "bootstrap_unit": "subject",
    }


def _cvar_10(values: Sequence[float]) -> float:
    """CVaR-10% (mean of worst 10% lowest values, i.e., largest metric drops)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        return float("nan")
    k = max(1, int(math.ceil(0.10 * arr.size)))
    return float(np.mean(arr[:k]))


def _inject_block_dropout(
    sid: np.ndarray,
    ep: np.ndarray,
    frac: float,
    rng: np.random.Generator,
    block_len: int = 10,
) -> np.ndarray:
    """Return boolean mask of length N where True = dropped epoch in contiguous blocks."""
    n = sid.size
    dropped = np.zeros(n, dtype=bool)
    if frac <= 0.0:
        return dropped
    order = np.lexsort((ep, sid))
    sid_s = sid[order]
    bounds = np.flatnonzero(sid_s[1:] != sid_s[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    for s, e in zip(starts, ends):
        pos = order[s:e]
        t_len = pos.size
        target_drop = int(round(frac * t_len))
        dropped_here = 0
        attempts = 0
        while dropped_here < target_drop and attempts < t_len * 2:
            b0 = int(rng.integers(0, max(1, t_len)))
            b1 = min(t_len, b0 + block_len)
            sub_mask = ~dropped[pos[b0:b1]]
            add = int(np.sum(sub_mask))
            if add > 0:
                dropped[pos[b0:b1]] = True
                dropped_here += add
            attempts += 1
    return dropped


def _trace_entropy_and_hysteresis(
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    costs: CascadeCosts,
    cfg: GateConfig,
) -> dict[str, np.ndarray]:
    """Single-subject trace recording per-epoch h_tilde_t, active tier, sqi abort, cumulative energy."""
    t_len, k = p0.shape
    sorted_thrs = tuple(sorted(probs_t2_buf.keys()))
    tiers = np.zeros(t_len, dtype=np.int8)
    preds = np.zeros(t_len, dtype=np.int8)
    h_tildes = np.zeros(t_len, dtype=np.float32)
    sqi_aborts = np.zeros(t_len, dtype=np.int8)
    energies = np.zeros(t_len, dtype=np.float64)

    cur_tier = 0
    prev_tier = 0
    dwell_count = 0
    consec_ppg = 0
    h_tilde = 0.0
    a = float(np.clip(cfg.ema_lambda, 1e-6, 1.0))
    b = 1.0 - a
    denom = float(np.log2(max(k, 2)))
    h_min = max(1, int(cfg.dwell_epochs))

    for t in range(t_len):
        tiers[t] = cur_tier
        ma = bool(motion_artifact[t])
        sqi_ok = bool(ppg_sqi_pass[t])
        if cur_tier == 0:
            consec_ppg = 0
            pt = p0[t]
            e_t = costs.e_tier0_mj
        elif cur_tier == 1:
            consec_ppg = 0
            pt = p1[t]
            e_t = costs.e_tier1_mj
        else:
            consec_ppg += 1
            wc = costs.e_ppg_warmup_mj if prev_tier != 2 else 0.0
            if cfg.use_ppg_sqi_fallback and not sqi_ok:
                pt = p1[t]
                e_t = costs.e_partial_ppg_abort_t1_mj + wc
                consec_ppg = 0
                sqi_aborts[t] = 1
            else:
                chosen = sorted_thrs[0]
                for thr in sorted_thrs:
                    if consec_ppg >= thr:
                        chosen = thr
                    else:
                        break
                pt = probs_t2_buf[chosen][t]
                e_t = costs.e_tier2_mj + wc

        preds[t] = int(np.argmax(pt))
        energies[t] = e_t
        pc = np.clip(pt, _EPS, 1.0)
        pc = pc / np.sum(pc)
        h_t = float(-np.sum(pc * np.log2(pc)) / denom)
        h_tilde = h_t if t == 0 else (a * h_t + b * h_tilde)
        h_tildes[t] = h_tilde

        dwell_count += 1
        next_tier = cur_tier
        if cur_tier == 2 and cfg.use_ppg_sqi_fallback and not sqi_ok:
            next_tier = 1 if h_tilde >= cfg.tau_down_10 else 0
        elif dwell_count >= h_min:
            if cur_tier == 0 and h_tilde >= cfg.tau_up_01:
                next_tier = 1
            elif cur_tier == 1:
                if h_tilde >= cfg.tau_up_12:
                    next_tier = 1 if (cfg.use_motion_sqi_pregate and ma) else 2
                elif h_tilde < cfg.tau_down_10:
                    next_tier = 0
            elif cur_tier == 2 and h_tilde < cfg.tau_down_21:
                next_tier = 0 if h_tilde < cfg.tau_down_10 else 1

        prev_tier = cur_tier
        if next_tier != cur_tier:
            dwell_count = 0
        cur_tier = next_tier

    return {
        "tiers": tiers,
        "preds": preds,
        "h_tilde_t": h_tildes,
        "sqi_abort": sqi_aborts,
        "energies_mj": energies,
    }


def run_phase4b_audits(
    cfg_path: Path,
    *,
    smoke_test: bool = False,
) -> dict[str, Any]:
    enable_live_console()
    t_start = time.monotonic()

    paths = load_paths()
    cfg = load_yaml_file(cfg_path)
    seed = int(cfg.get("seed", 42))
    epoch_sec = float(cfg.get("epoch_sec", 30.0))
    night_hours = float(cfg.get("night_hours", 8.0))
    n_classes = 4
    n_night_blocks = int(cfg.get("policies", {}).get("night_blocks", 6))

    out_dir = (paths.smoke_output_dir() if smoke_test else paths.output_dir) / "cascade"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = paths.smoke_scratch_dir() if smoke_test else paths.scratch_dir
    live_path = out_dir / "live_progress_4b.json"

    # Always read verified full Phase 4A artifacts from base dirs
    p4a_out_dir = paths.output_dir / "cascade"
    ckpt_dir = paths.data_dir / "checkpoints" / "cascade_tiers"
    causal_path = paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = paths.output_dir / "splits" / "dreamt_cv_splits.json"
    pinfo_path = paths.dreamt_dir / "participant_info.csv"

    p4a_summary = json.loads((p4a_out_dir / "cascade_summary.json").read_text(encoding="utf-8"))
    sweep_df = pd.read_csv(p4a_out_dir / "cascade_quantile_sweep.csv")
    trace_a11b_df = pd.read_parquet(paths.data_dir / "cascade" / "routing_traces_a11b.parquet")
    oof_a11b_df = pd.read_parquet(p4a_out_dir / "oof_predictions_a11b.parquet")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    outer_folds = list(splits["outer_folds"])
    if smoke_test:
        outer_folds = outer_folds[:1]

    energy_cfg = load_yaml_file(paths.code_dir / str(cfg.get("energy_config", "configs/energy.yaml")))
    mcu = MCUProfile.from_yaml(paths.code_dir / energy_cfg["mcu_profile"])
    dag = EnergyDAG(energy_cfg, mcu)
    battery_energy_j = float(energy_cfg.get("battery", {}).get("energy_j", 1998.0))
    ppg_afe_mw = dag.sensor_afe_mj["PPG"] / epoch_sec
    ppg_led_mw = dag.ppg_led_mj / epoch_sec
    warmup_sec = float(cfg.get("gate", {}).get("ppg_warmup_sec", 15.0))
    e_warmup_mj = compute_ppg_warmup_penalty_mj(ppg_afe_mw, ppg_led_mw, warmup_sec)
    overhead_uW_list = tuple(float(x) for x in cfg.get("gate", {}).get("platform_overhead_uw", [0.0, 50.0, 100.0]))

    pinfo_df = pd.read_csv(pinfo_path) if pinfo_path.is_file() else pd.DataFrame()
    pinfo_map: dict[str, dict[str, Any]] = {}
    if not pinfo_df.empty and "SID" in pinfo_df.columns:
        for _, r in pinfo_df.iterrows():
            sid_k = str(r["SID"]).strip()
            pinfo_map[sid_k] = {
                "ahi": float(r["AHI"]) if pd.notna(r.get("AHI")) else None,
                "age": float(r["AGE"]) if pd.notna(r.get("AGE")) else None,
                "sex": str(r["GENDER"]).strip() if pd.notna(r.get("GENDER")) else "U",
            }

    print(
        f"[Phase 4B] start (smoke_test={smoke_test}) | folds={len(outer_folds)} | "
        f"e_warmup={e_warmup_mj:.2f} mJ | out_dir={out_dir}",
        flush=True,
    )

    df_causal = pd.read_parquet(causal_path)

    # -----------------------------------------------------------------------
    # Step 1: Load saved fold checkpoints & compute outer-test tier predictions
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "load_and_predict", "status": "running", "elapsed_sec": 0.0})
    fold_cache: dict[int, dict[str, Any]] = {}
    with ProgressHeartbeat(total=len(outer_folds), desc="4B Load+Pred", every_sec=5.0, every_n=1) as hb:
        for fobj in outer_folds:
            f_num = int(fobj["outer_fold"])
            te_subs = set(str(s) for s in fobj["test_subjects"])
            tr_subs = set(str(s) for s in fobj["train_subjects"])
            if smoke_test:
                te_subs = set(sorted(te_subs)[:6])
                tr_subs = set(sorted(tr_subs)[:12])

            df_te = df_causal[df_causal["subject_id"].astype(str).isin(te_subs)].copy().reset_index(drop=True)
            df_tr = df_causal[df_causal["subject_id"].astype(str).isin(tr_subs)].copy().reset_index(drop=True)
            ckpts = _load_fold_ckpts(ckpt_dir, f_num)

            sid_te = df_te["subject_id"].astype(str).to_numpy()
            ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
            y_te = df_te["stage_4"].to_numpy(dtype=np.int64)
            mf_te, sqi_te = _extract_sqi_flags(df_te)

            p_raw_te: dict[int, np.ndarray] = {}
            p_cal_te: dict[int, np.ndarray] = {}
            p_raw_tr: dict[int, np.ndarray] = {}
            p_cal_tr: dict[int, np.ndarray] = {}
            for tid in (0, 1, 2):
                ck = ckpts[tid]
                feats = list(ck["feature_names"])
                Xt = df_te[feats].to_numpy(dtype=np.float32)
                pr = predict_proba_lgbm(ck["model"], Xt, n_classes)
                p_raw_te[tid] = pr
                p_cal_te[tid] = ck["calibrator"].transform(pr)

                Xr = df_tr[feats].to_numpy(dtype=np.float32)
                pr_r = predict_proba_lgbm(ck["model"], Xr, n_classes)
                p_raw_tr[tid] = pr_r
                p_cal_tr[tid] = ck["calibrator"].transform(pr_r)

            p2_buf_cal_te = _predict_t2_buf(ckpts[2], df_te, n_classes=n_classes, calibrated=True)
            p2_buf_raw_te = _predict_t2_buf(ckpts[2], df_te, n_classes=n_classes, calibrated=False)

            e0 = float(ckpts[0]["energy_breakdown"]["total_mj_per_epoch"])
            e1 = float(ckpts[1]["energy_breakdown"]["total_mj_per_epoch"])
            e2 = float(ckpts[2]["energy_breakdown"]["total_mj_per_epoch"])
            mask1_bool = np.fromiter((ch == "1" for ch in ckpts[1]["mask_bits"]), dtype=bool)
            mask0_bool = np.fromiter((ch == "1" for ch in ckpts[0]["mask_bits"]), dtype=bool)
            costs = CascadeCosts(
                e_tier0_mj=e0,
                e_tier1_mj=e1,
                e_tier2_mj=e2,
                e_ppg_warmup_mj=e_warmup_mj,
                e_partial_ppg_abort_t1_mj=compute_partial_ppg_abort_energy_mj(dag, mask1_bool),
                e_partial_ppg_abort_t0_mj=compute_partial_ppg_abort_energy_mj(dag, mask0_bool),
            )

            # Recover selected gate metadata from sweep CSV for A11b and A11d
            t2_inner_k4 = float(p4a_summary["tier_selection_per_fold"][f_num]["tiers"]["tier2_optical"]["selected_inner_kappa_4"])
            ni_margin = float(cfg.get("policies", {}).get("non_inferiority_margin", 0.02))
            target_k4 = t2_inner_k4 - ni_margin

            sw_b = sweep_df[(sweep_df["outer_fold"] == f_num) & (sweep_df["policy"] == "A11b_entropy_cal_sqi")].to_dict("records")
            best_b = _select_operating_point(sw_b, target_k4)
            gc_b = _reconstruct_gate_config(normalized_entropy(p_cal_tr[1]), best_b, use_sqi=True)

            sw_d = sweep_df[(sweep_df["outer_fold"] == f_num) & (sweep_df["policy"] == "A11d_entropy_uncal")].to_dict("records")
            best_d = _select_operating_point(sw_d, target_k4)
            gc_d = _reconstruct_gate_config(normalized_entropy(p_raw_tr[1]), best_d, use_sqi=False)

            # Reconstruct A11b & A10c simulations on outer test
            sim_b = simulate_cohort_entropy_gate(sid_te, ep_te, p_cal_te[0], p_cal_te[1], p2_buf_cal_te, mf_te, sqi_te, costs, gc_b)
            matched_duty = float(np.mean(sim_b.tiers == 2))

            # A10c block schedule from saved tier checkpoints on df_tr
            max_ep_tr = _subject_max_epoch(df_tr["subject_id"].astype(str).to_numpy(), df_tr["epoch_idx"].to_numpy(dtype=np.int64))
            max_ep_te = _subject_max_epoch(sid_te, ep_te)
            frac_tr = np.clip(df_tr["epoch_idx"].to_numpy(dtype=np.float64) / np.maximum(max_ep_tr, 1.0), 0.0, 0.999999)
            b_tr = np.floor(frac_tr * n_night_blocks).astype(np.int64)
            y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
            blk_gains = []
            for bi in range(n_night_blocks):
                mb = (b_tr == bi)
                if not np.any(mb):
                    blk_gains.append((bi, 0.0))
                else:
                    k1 = _safe_kappa(y_tr[mb], np.argmax(p_cal_tr[1][mb], axis=1)) or 0.0
                    k2 = _safe_kappa(y_tr[mb], np.argmax(p_cal_tr[2][mb], axis=1)) or 0.0
                    blk_gains.append((bi, k2 - k1))
            blk_gains.sort(key=lambda x: x[1], reverse=True)
            n_active_blk = max(0, min(n_night_blocks, int(round(matched_duty * n_night_blocks))))
            active_blocks = {bi for bi, _ in blk_gains[:n_active_blk]}
            sched_c = _make_night_block_schedule(ep_te, n_night_blocks, active_blocks, max_ep_te)
            sim_c = simulate_cohort_schedule(sid_te, ep_te, p_cal_te[0], p_cal_te[1], p2_buf_cal_te, sched_c, costs)

            hmms = {tid: _hmm_from_ckpt(ckpts[tid]) for tid in (0, 1, 2)}
            fold_cache[f_num] = {
                "ckpts": ckpts,
                "hmms": hmms,
                "df_te": df_te,
                "sid_te": sid_te,
                "ep_te": ep_te,
                "y_te": y_te,
                "mf_te": mf_te,
                "sqi_te": sqi_te,
                "p_raw_te": p_raw_te,
                "p_cal_te": p_cal_te,
                "p_raw_tr": p_raw_tr,
                "p_cal_tr": p_cal_tr,
                "y_tr": y_tr,
                "p2_buf_cal_te": p2_buf_cal_te,
                "p2_buf_raw_te": p2_buf_raw_te,
                "costs": costs,
                "gc_b": gc_b,
                "gc_d": gc_d,
                "best_b": best_b,
                "best_d": best_d,
                "sim_b": sim_b,
                "sim_c": sim_c,
                "active_blocks_c": sorted(active_blocks),
            }
            hb.update(1, extra_kv=f"fold={f_num} n_te={y_te.size} A11b_T2={matched_duty*100:.1f}%")

    # Concatenate across evaluated folds
    all_sid = np.concatenate([fc["sid_te"] for fc in fold_cache.values()])
    all_ep = np.concatenate([fc["ep_te"] for fc in fold_cache.values()])
    all_y = np.concatenate([fc["y_te"] for fc in fold_cache.values()])
    all_sqi = np.concatenate([fc["sqi_te"] for fc in fold_cache.values()])
    all_fold = np.concatenate([np.full(fc["y_te"].size, fn, dtype=np.int16) for fn, fc in fold_cache.items()])

    # -----------------------------------------------------------------------
    # Audit 1: calibration_reliability.json
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "calibration_reliability", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    cal_report: dict[str, Any] = {"n_bins": 10, "pooled_oof": {}, "per_fold": {}}
    for tid in (0, 1, 2):
        pr_all = np.concatenate([fc["p_raw_te"][tid] for fc in fold_cache.values()], axis=0)
        pc_all = np.concatenate([fc["p_cal_te"][tid] for fc in fold_cache.values()], axis=0)
        cal_report["pooled_oof"][f"tier{tid}"] = {
            "pre_calibration": _compute_reliability_bins(all_y, pr_all, n_bins=10),
            "post_calibration": _compute_reliability_bins(all_y, pc_all, n_bins=10),
        }
    for fn, fc in fold_cache.items():
        cal_report["per_fold"][f"fold{fn}"] = {}
        for tid in (0, 1, 2):
            cal_report["per_fold"][f"fold{fn}"][f"tier{tid}"] = {
                "pre_calibration": _compute_reliability_bins(fc["y_te"], fc["p_raw_te"][tid], n_bins=10),
                "post_calibration": _compute_reliability_bins(fc["y_te"], fc["p_cal_te"][tid], n_bins=10),
            }
    atomic_save_json(cal_report, out_dir / "calibration_reliability.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[Phase 4B] 1/8 calibration_reliability.json saved ({time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 2: stage_conditioned_routing.json
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "stage_conditioned_routing", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    t_b_all = np.concatenate([fc["sim_b"].tiers for fc in fold_cache.values()])
    t_c_all = np.concatenate([fc["sim_c"].tiers for fc in fold_cache.values()])
    is_trans_all = _compute_transition_mask(all_sid, all_ep, all_y)

    # Use exact saved routing trace for A11b when running full cohort
    if not smoke_test and len(trace_a11b_df) == all_y.size:
        tr_key = trace_a11b_df.set_index(["subject_id", "epoch_idx"])
        t_b_exact = np.array([tr_key.loc[(s, e), "tier_a11b"] for s, e in zip(all_sid, all_ep)], dtype=np.int8)
        consec_b_exact = np.array([tr_key.loc[(s, e), "consec_ppg_a11b"] for s, e in zip(all_sid, all_ep)], dtype=np.int32)
        warmup_b_total = int(np.sum(np.array([
            _count_warmups_subject(g["tier_a11b"].to_numpy())
            for _, g in trace_a11b_df.sort_values(["subject_id", "epoch_idx"]).groupby("subject_id", sort=False)
        ])))
        a11b_source = "exact_saved_phase4a_trace"
    else:
        t_b_exact = t_b_all
        consec_b_exact = np.concatenate([fc["sim_b"].consec_ppg for fc in fold_cache.values()])
        warmup_b_total = int(sum(fc["sim_b"].warmup_events for fc in fold_cache.values()))
        a11b_source = "reconstructed_from_saved_checkpoints"

    routing_report = {
        "a11b_source": a11b_source,
        "a10c_source": "reconstructed_from_saved_checkpoints_and_df_tr_block_ranking",
        "A11b_entropy_cal_sqi": _stage_routing_table(all_y, t_b_exact, is_trans_all),
        "A10c_time_of_night_b6": _stage_routing_table(all_y, t_c_all, is_trans_all),
    }
    atomic_save_json(routing_report, out_dir / "stage_conditioned_routing.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[Phase 4B] 2/8 stage_conditioned_routing.json saved ({time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 3: buffer_fill_tax_audit.json
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "buffer_fill_tax_audit", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    pred_pe_b = np.concatenate([np.argmax(fc["sim_b"].probs, axis=1) for fc in fold_cache.values()])
    pred_hmm_b = np.concatenate([
        apply_weighted_hmm_by_subject(
            fc["sid_te"], fc["ep_te"], fc["sim_b"].probs,
            hmm=fc["hmms"][2],
            transition_weight=float(fc["ckpts"][2]["hmm_transition_weight"]),
            prior_power=float(fc["ckpts"][2]["hmm_prior_power"]),
        )[1]
        for fc in fold_cache.values()
    ])
    pred_pe_c = np.concatenate([np.argmax(fc["sim_c"].probs, axis=1) for fc in fold_cache.values()])
    pred_hmm_c = np.concatenate([
        apply_weighted_hmm_by_subject(
            fc["sid_te"], fc["ep_te"], fc["sim_c"].probs,
            hmm=fc["hmms"][2],
            transition_weight=float(fc["ckpts"][2]["hmm_transition_weight"]),
            prior_power=float(fc["ckpts"][2]["hmm_prior_power"]),
        )[1]
        for fc in fold_cache.values()
    ])
    consec_c_all = np.concatenate([fc["sim_c"].consec_ppg for fc in fold_cache.values()])
    warmup_c_total = int(sum(fc["sim_c"].warmup_events for fc in fold_cache.values()))

    # Also align exact Phase 4A OOF predictions for A11b when full cohort
    if not smoke_test and len(oof_a11b_df) == all_y.size:
        ok = oof_a11b_df.set_index(["subject_id", "epoch_idx"])
        pred_pe_b_use = np.array([ok.loc[(s, e), "pred_pe"] for s, e in zip(all_sid, all_ep)], dtype=np.int64)
        pred_hmm_b_use = np.array([ok.loc[(s, e), "pred_hmm"] for s, e in zip(all_sid, all_ep)], dtype=np.int64)
    else:
        pred_pe_b_use = pred_pe_b
        pred_hmm_b_use = pred_hmm_b

    buf_tax_report = {
        "counterfactual_stamp": COUNTERFACTUAL_STAMP,
        "buffer_fill_definition": "Tier-2 epochs with 1 <= consec_ppg <= 10 (5-min rolling HRV/SampEn NaN)",
        "steady_state_definition": "Tier-2 epochs with consec_ppg > 10",
        "A11b_entropy_cal_sqi": _buffer_fill_audit_for_policy(
            all_sid, all_ep, all_y, pred_pe_b_use, pred_hmm_b_use, t_b_exact, consec_b_exact,
            e_warmup_mj, warmup_events=warmup_b_total, buf_cutoff=10,
        ),
        "A10c_time_of_night_b6": _buffer_fill_audit_for_policy(
            all_sid, all_ep, all_y, pred_pe_c, pred_hmm_c, t_c_all, consec_c_all,
            e_warmup_mj, warmup_events=warmup_c_total, buf_cutoff=10,
        ),
    }
    atomic_save_json(buf_tax_report, out_dir / "buffer_fill_tax_audit.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[Phase 4B] 3/8 buffer_fill_tax_audit.json saved ({time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 4: tier_failure_audit.json
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "tier_failure_audit", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    p_static_pred = {
        tid: np.concatenate([np.argmax(fc["p_cal_te"][tid], axis=1) for fc in fold_cache.values()])
        for tid in (0, 1, 2)
    }
    failure_report = {
        "a11b_routed_per_tier": {
            "tier0": _tier_failure_stats(all_y, pred_pe_b_use, t_b_exact, all_sqi, tier_id=0, include_cm=True),
            "tier1": _tier_failure_stats(all_y, pred_pe_b_use, t_b_exact, all_sqi, tier_id=1, include_cm=True),
            "tier2": _tier_failure_stats(all_y, pred_pe_b_use, t_b_exact, all_sqi, tier_id=2, include_cm=True),
        },
        "static_full_cohort_comparison": {
            "static_tier0": _tier_failure_stats(all_y, p_static_pred[0], np.zeros(all_y.size, dtype=np.int8), all_sqi, tier_id=0, include_cm=True),
            "static_tier1": _tier_failure_stats(all_y, p_static_pred[1], np.ones(all_y.size, dtype=np.int8), all_sqi, tier_id=1, include_cm=True),
            "static_tier2": _tier_failure_stats(all_y, p_static_pred[2], np.full(all_y.size, 2, dtype=np.int8), all_sqi, tier_id=2, include_cm=True),
        },
    }
    atomic_save_json(failure_report, out_dir / "tier_failure_audit.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[Phase 4B] 4/8 tier_failure_audit.json saved ({time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 5: per_subject_cascade_summary.csv + Audit 6: case_study_traces.parquet
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "per_subject_and_case_studies", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    subj_rows: list[dict[str, Any]] = []
    subj_lookup: dict[str, tuple[int, dict[str, Any]]] = {}

    for fn, fc in fold_cache.items():
        sid_f = fc["sid_te"]
        ep_f = fc["ep_te"]
        y_f = fc["y_te"]
        # Precompute policy predictions & energies for this fold
        pol_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for tid in (0, 1, 2):
            pname = f"static_tier{tid}"
            pp = np.argmax(fc["p_cal_te"][tid], axis=1)
            _, hp = apply_weighted_hmm_by_subject(
                sid_f, ep_f, fc["p_cal_te"][tid], hmm=fc["hmms"][tid],
                transition_weight=float(fc["ckpts"][tid]["hmm_transition_weight"]),
                prior_power=float(fc["ckpts"][tid]["hmm_prior_power"]),
            )
            e_val = float(fc["ckpts"][tid]["energy_breakdown"]["total_mj_per_epoch"])
            pol_data[pname] = (
                pp, hp,
                np.full(y_f.size, e_val, dtype=np.float64),
                np.full(y_f.size, tid, dtype=np.int8),
                np.full(y_f.size, 1 if tid == 2 else 0, dtype=np.int8),
            )
        for pname, sim_obj in (("A10c_time_of_night_b6", fc["sim_c"]), ("A11b_entropy_cal_sqi", fc["sim_b"])):
            pp = np.argmax(sim_obj.probs, axis=1)
            _, hp = apply_weighted_hmm_by_subject(
                sid_f, ep_f, sim_obj.probs, hmm=fc["hmms"][2],
                transition_weight=float(fc["ckpts"][2]["hmm_transition_weight"]),
                prior_power=float(fc["ckpts"][2]["hmm_prior_power"]),
            )
            pol_data[pname] = (pp, hp, sim_obj.energies_mj, sim_obj.tiers, (sim_obj.tiers == 2).astype(np.int8))

        for s_id in sorted(np.unique(sid_f)):
            m = (sid_f == s_id)
            ep_s = ep_f[m]
            ord_s = np.argsort(ep_s)
            ep_s = ep_s[ord_s]
            y_s = y_f[m][ord_s]
            subj_lookup[s_id] = (fn, {"m": m, "ord": ord_s})

            ep_true_end = compute_night_endpoints_single(y_s, scheme="primary_4class", epoch_sec=int(epoch_sec))
            meta = pinfo_map.get(s_id, {"ahi": None, "age": None, "sex": "U"})
            row: dict[str, Any] = {
                "subject_id": s_id,
                "outer_fold": fn,
                "n_epochs": int(y_s.size),
                "ahi": meta["ahi"],
                "ahi_bin": _ahi_bin(meta["ahi"]),
                "age": meta["age"],
                "sex": meta["sex"],
                "true_waso_min": round(float(ep_true_end.get("waso_min", np.nan)), 2),
                "true_se_pct": round(float(ep_true_end.get("se_pct", np.nan)), 2),
                "true_tst_min": round(float(ep_true_end.get("tst_min", np.nan)), 2),
            }
            for pname, (pp, hp, emj, trs, is_ppg) in pol_data.items():
                pp_s = pp[m][ord_s]
                hp_s = hp[m][ord_s]
                e_s = emj[m][ord_s]
                t_s = trs[m][ord_s]
                mean_e = float(np.mean(e_s))
                end_hmm = compute_night_endpoints_single(hp_s, scheme="primary_4class", epoch_sec=int(epoch_sec))
                sw_n = int(np.sum(t_s[1:] != t_s[:-1])) if t_s.size > 1 else 0
                wu_n = _count_warmups_subject(t_s)
                pfx = pname.lower()
                row[f"{pfx}_ppg_duty_pct"] = round(100.0 * float(np.mean(t_s == 2)), 2)
                row[f"{pfx}_switches"] = sw_n
                row[f"{pfx}_warmups"] = wu_n
                row[f"{pfx}_energy_mj_ep"] = round(mean_e, 4)
                for uw in overhead_uW_list:
                    row[f"{pfx}_nights_{int(uw)}uW"] = round(
                        project_battery_nights(mean_e, battery_energy_j=battery_energy_j, epoch_sec=epoch_sec, night_hours=night_hours, overhead_uw=uw),
                        2,
                    )
                row[f"{pfx}_pe_k4"] = _safe_kappa(y_s, pp_s)
                row[f"{pfx}_hmm_k4"] = _safe_kappa(y_s, hp_s)
                row[f"{pfx}_pe_mf1"] = _safe_macro_f1(y_s, pp_s)
                row[f"{pfx}_hmm_mf1"] = _safe_macro_f1(y_s, hp_s)
                row[f"{pfx}_tst_mae_min"] = round(abs(float(end_hmm["tst_min"]) - float(ep_true_end["tst_min"])), 2)
                row[f"{pfx}_se_mae_pct"] = round(abs(float(end_hmm["se_pct"]) - float(ep_true_end["se_pct"])), 2)
                row[f"{pfx}_waso_mae_min"] = round(abs(float(end_hmm["waso_min"]) - float(ep_true_end["waso_min"])), 2)
            subj_rows.append(row)

    subj_df = pd.DataFrame(subj_rows).sort_values("subject_id").reset_index(drop=True)
    subj_df.to_csv(out_dir / "per_subject_cascade_summary.csv", index=False)
    print(f"[Phase 4B] 5/8 per_subject_cascade_summary.csv saved ({len(subj_df)} subj, {time.monotonic() - t_start:.1f}s)", flush=True)

    # Pick 2 contrasting held-out case studies: lowest frag/AHI vs highest frag/severe OSA
    cs_df = subj_df.copy()
    cs_df["ahi_fill"] = cs_df["ahi"].fillna(cs_df["ahi"].median() if cs_df["ahi"].notna().any() else 0.0)
    cs_df["frag_score"] = (
        cs_df["true_waso_min"].rank(pct=True) + cs_df["ahi_fill"].rank(pct=True)
    )
    low_sid = str(cs_df.sort_values(["frag_score", "ahi_fill"]).iloc[0]["subject_id"])
    high_sid = str(cs_df.sort_values(["frag_score", "ahi_fill"], ascending=False).iloc[0]["subject_id"])
    case_sids = [low_sid] if low_sid == high_sid else [low_sid, high_sid]

    case_frames: list[pd.DataFrame] = []
    for label_cs, s_id in zip(("low_fragmentation_low_ahi", "high_fragmentation_severe_osa"), case_sids):
        fn, info = subj_lookup[s_id]
        fc = fold_cache[fn]
        m = info["m"]
        ord_s = info["ord"]
        tr_b = _trace_entropy_and_hysteresis(
            fc["p_cal_te"][0][m][ord_s],
            fc["p_cal_te"][1][m][ord_s],
            {k: v[m][ord_s] for k, v in fc["p2_buf_cal_te"].items()},
            fc["mf_te"][m][ord_s],
            fc["sqi_te"][m][ord_s],
            fc["costs"],
            fc["gc_b"],
        )
        e_all_on = np.full(ord_s.size, fc["costs"].e_tier2_mj, dtype=np.float64)
        e_c_s = fc["sim_c"].energies_mj[m][ord_s]
        t_c_s = fc["sim_c"].tiers[m][ord_s]
        p_c_s = np.argmax(fc["sim_c"].probs[m][ord_s], axis=1).astype(np.int8)
        p_t2_s = np.argmax(fc["p_cal_te"][2][m][ord_s], axis=1).astype(np.int8)
        case_frames.append(pd.DataFrame({
            "case_label": label_cs,
            "subject_id": s_id,
            "outer_fold": fn,
            "epoch_idx": fc["ep_te"][m][ord_s].astype(np.int32),
            "y_true": fc["y_te"][m][ord_s].astype(np.int8),
            "static_tier2_pred": p_t2_s,
            "a11b_pred": tr_b["preds"],
            "a10c_pred": p_c_s,
            "h_tilde_t": tr_b["h_tilde_t"],
            "tau_up_12": np.float32(fc["gc_b"].tau_up_12),
            "tau_down_21": np.float32(fc["gc_b"].tau_down_21),
            "tier_a11b": tr_b["tiers"],
            "tier_a10c": t_c_s,
            "sqi_abort_a11b": tr_b["sqi_abort"],
            "cum_energy_all_on_mj": np.cumsum(e_all_on).astype(np.float32),
            "cum_energy_a11b_mj": np.cumsum(tr_b["energies_mj"]).astype(np.float32),
            "cum_energy_a10c_mj": np.cumsum(e_c_s).astype(np.float32),
        }))
    case_df = pd.concat(case_frames, ignore_index=True)
    atomic_save_parquet(case_df, out_dir / "case_study_traces.parquet", scratch_dir, index=False)
    print(f"[Phase 4B] 6/8 case_study_traces.parquet saved ({case_sids}, {time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 7: calibration_regret_empirical.json (Proposition 2 empirical test)
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "prop2_regression", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    q_pairs = [(0.30, 0.50), (0.40, 0.60), (0.50, 0.70), (0.60, 0.80)] if not smoke_test else [(0.35, 0.65), (0.50, 0.75)]
    cal_modes = ("uncalibrated", "temperature_scaling", "isotonic_regression", "vector_scaling")
    n_boot = 200 if smoke_test else 5000
    prop2_rows: list[dict[str, Any]] = []
    subj_prop2_ece: list[float] = []
    subj_prop2_reg: list[float] = []

    total_p2 = len(fold_cache) * len(cal_modes) * len(q_pairs)
    with ProgressHeartbeat(total=total_p2, desc="4B Prop-2", every_sec=10.0) as hb:
        for fn, fc in fold_cache.items():
            # Fit mode-specific calibrators on fold's df_tr raw probs (no test leakage!)
            cal_objs: dict[str, dict[int, Any]] = {"uncalibrated": {0: None, 1: None, 2: None}, "temperature_scaling": {t: fc["ckpts"][t]["calibrator"] for t in (0, 1, 2)}}
            cal_objs["isotonic_regression"] = {t: fit_isotonic_calibrator(fc["p_raw_tr"][t], fc["y_tr"]) for t in (0, 1, 2)}
            cal_objs["vector_scaling"] = {t: fit_vector_calibrator(fc["p_raw_tr"][t], fc["y_tr"]) for t in (0, 1, 2)}

            y_f = fc["y_te"]
            sid_f = fc["sid_te"]
            ep_f = fc["ep_te"]
            costs = fc["costs"]

            for mode in cal_modes:
                if mode == "uncalibrated":
                    p0, p1, p2 = fc["p_raw_te"][0], fc["p_raw_te"][1], fc["p_raw_te"][2]
                    p2_buf = fc["p2_buf_raw_te"]
                    p1_ref = fc["p_raw_tr"][1]
                else:
                    p0 = cal_objs[mode][0].transform(fc["p_raw_te"][0])
                    p1 = cal_objs[mode][1].transform(fc["p_raw_te"][1])
                    p2 = cal_objs[mode][2].transform(fc["p_raw_te"][2])
                    p2_buf = {thr: cal_objs[mode][2].transform(arr) for thr, arr in fc["p2_buf_raw_te"].items()}
                    p1_ref = cal_objs[mode][1].transform(fc["p_raw_tr"][1])

                ece0 = float(compute_calibration_metrics(y_f, p0)["ece"])
                ece1 = float(compute_calibration_metrics(y_f, p1)["ece"])
                ece2 = float(compute_calibration_metrics(y_f, p2)["ece"])
                mean_ece = (ece0 + ece1 + ece2) / 3.0

                # Oracle hindsight correctness per tier
                ok0 = (np.argmax(p0, axis=1) == y_f)
                ok1 = (np.argmax(p1, axis=1) == y_f)
                ok2 = (np.argmax(p2, axis=1) == y_f)
                ent_ref = normalized_entropy(p1_ref)

                for qd, qu in q_pairs:
                    gc = _reconstruct_gate_config(ent_ref, {"q_down_21": qd, "q_up_12": qu, "ema_lambda": 0.5, "dwell_epochs": 5}, use_sqi=False)
                    sim = simulate_cohort_entropy_gate(sid_f, ep_f, p0, p1, p2_buf, fc["mf_te"], fc["sqi_te"], costs, gc)
                    tiers = sim.tiers
                    # Suboptimal escalation regret components:
                    # 1. Wasted escalation: routed to T2 when T1 was already correct (or T2 didn't beat T1)
                    wasted_esc = (tiers == 2) & (ok1 | (~ok2))
                    # 2. Missed beneficial escalation: stayed in T0/T1 when wrong and T2 was right
                    missed_esc = (tiers < 2) & (~np.where(tiers == 0, ok0, ok1)) & ok2
                    regret_vec = wasted_esc.astype(np.float64) + missed_esc.astype(np.float64)
                    prop2_rows.append({
                        "outer_fold": fn,
                        "cal_mode": mode,
                        "q_down_21": qd,
                        "q_up_12": qu,
                        "tier0_ece": round(ece0, 5),
                        "tier1_ece": round(ece1, 5),
                        "tier2_ece": round(ece2, 5),
                        "mean_tier_ece": round(mean_ece, 5),
                        "wasted_escalation_rate": round(float(np.mean(wasted_esc)), 5),
                        "missed_beneficial_rate": round(float(np.mean(missed_esc)), 5),
                        "mean_regret": round(float(np.mean(regret_vec)), 5),
                        "mean_energy_mj": round(sim.mean_energy_mj, 4),
                    })
                    if qd == q_pairs[len(q_pairs) // 2][0]:
                        for s_id in np.unique(sid_f):
                            ms = (sid_f == s_id)
                            sece = (
                                float(compute_calibration_metrics(y_f[ms], p0[ms])["ece"])
                                + float(compute_calibration_metrics(y_f[ms], p1[ms])["ece"])
                                + float(compute_calibration_metrics(y_f[ms], p2[ms])["ece"])
                            ) / 3.0
                            subj_prop2_ece.append(sece)
                            subj_prop2_reg.append(float(np.mean(regret_vec[ms])))
                    hb.update(1)

    p2_df = pd.DataFrame(prop2_rows)
    prop2_report = {
        "proposition_2_grid_correlation": _subject_bootstrap_spearman(p2_df, n_boot=n_boot, seed=seed),
        "proposition_2_subject_level_correlation": _subject_bootstrap_spearman_by_subject(
            np.asarray(subj_prop2_ece, dtype=np.float64),
            np.asarray(subj_prop2_reg, dtype=np.float64),
            n_boot=n_boot,
            seed=seed,
        ),
        "summary_by_cal_mode": {
            m: {
                "mean_tier_ece": round(float(g["mean_tier_ece"].mean()), 5),
                "mean_wasted_escalation_rate": round(float(g["wasted_escalation_rate"].mean()), 5),
                "mean_missed_beneficial_rate": round(float(g["missed_beneficial_rate"].mean()), 5),
                "mean_regret": round(float(g["mean_regret"].mean()), 5),
                "mean_energy_mj": round(float(g["mean_energy_mj"].mean()), 4),
            }
            for m, g in p2_df.groupby("cal_mode", sort=False)
        },
        "grid_rows": prop2_rows,
    }
    atomic_save_json(prop2_report, out_dir / "calibration_regret_empirical.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[Phase 4B] 7/8 calibration_regret_empirical.json saved ({time.monotonic() - t_start:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # Audit 8: robustness_audit.json (multi-seed dropout, motion burst, drift)
    # -----------------------------------------------------------------------
    _update_live_4b(live_path, scratch_dir, {"stage": "phase4b", "substage": "robustness_audit", "status": "running", "elapsed_sec": round(time.monotonic() - t_start, 1)})
    n_seeds = 2 if smoke_test else 5
    scenarios = [
        ("ppg_dropout_5pct", "ppg_dropout", 0.05),
        ("ppg_dropout_10pct", "ppg_dropout", 0.10),
        ("ppg_dropout_20pct", "ppg_dropout", 0.20),
        ("eda_temp_dropout_10pct", "eda_temp_dropout", 0.10),
        ("eda_temp_dropout_20pct", "eda_temp_dropout", 0.20),
        ("motion_burst_and_drift_10pct", "motion_drift", 0.10),
        ("motion_burst_and_drift_20pct", "motion_drift", 0.20),
    ]

    # Clean baseline scores across evaluated folds
    clean_k4 = {
        "static_tier2": _safe_kappa(all_y, p_static_pred[2]) or 0.0,
        "A10c_time_of_night_b6": _safe_kappa(all_y, pred_pe_c) or 0.0,
        "A11b_entropy_cal_sqi": _safe_kappa(all_y, pred_pe_b) or 0.0,
    }
    clean_mf1 = {
        "static_tier2": _safe_macro_f1(all_y, p_static_pred[2]),
        "A10c_time_of_night_b6": _safe_macro_f1(all_y, pred_pe_c),
        "A11b_entropy_cal_sqi": _safe_macro_f1(all_y, pred_pe_b),
    }

    rob_results: dict[str, Any] = {
        "n_seeds": n_seeds,
        "clean_baseline_pe": {"kappa_4": clean_k4, "macro_f1": clean_mf1},
        "scenarios": {},
    }

    # Pre-identify EDA/TEMP columns per fold for fast perturbed predict
    eda_temp_cols_by_fold = {
        fn: {
            tid: [c for c in fc["ckpts"][tid]["feature_names"] if c.startswith(("eda_", "temp_"))]
            for tid in (0, 1, 2)
        }
        for fn, fc in fold_cache.items()
    }

    with ProgressHeartbeat(total=len(scenarios) * n_seeds, desc="4B Robustness", every_sec=10.0) as hb:
        for sc_name, sc_kind, sc_lvl in scenarios:
            per_pol_k4_drop: dict[str, list[float]] = {p: [] for p in clean_k4}
            per_pol_mf1_drop: dict[str, list[float]] = {p: [] for p in clean_k4}
            for si in range(n_seeds):
                rng = np.random.default_rng(seed + 1000 * si + hash(sc_name) % 997)
                y_all_s: list[np.ndarray] = []
                p_t2_s: list[np.ndarray] = []
                p_c_s: list[np.ndarray] = []
                p_b_s: list[np.ndarray] = []
                for fn, fc in fold_cache.items():
                    df_te = fc["df_te"]
                    sid_f, ep_f, y_f = fc["sid_te"], fc["ep_te"], fc["y_te"]
                    mf_f = fc["mf_te"].copy()
                    sqi_f = fc["sqi_te"].copy()
                    p0 = fc["p_cal_te"][0]
                    p1 = fc["p_cal_te"][1]
                    p2 = fc["p_cal_te"][2]
                    p2_buf = fc["p2_buf_cal_te"]

                    drop_mask = _inject_block_dropout(sid_f, ep_f, sc_lvl, rng, block_len=10)
                    if sc_kind == "ppg_dropout":
                        sqi_f[drop_mask] = False
                        # When static_tier2 loses PPG, replace dropped PPG/CROSS features with NaN
                        f2 = list(fc["ckpts"][2]["feature_names"])
                        ppg_idx = [j for j, c in enumerate(f2) if c.startswith(("ppg_", "hrv_", "bvp_", "cross_"))]
                        if ppg_idx:
                            X2 = df_te[f2].to_numpy(dtype=np.float32).copy()
                            X2[np.ix_(drop_mask, ppg_idx)] = np.nan
                            pr2 = predict_proba_lgbm(fc["ckpts"][2]["model"], X2, n_classes)
                            p2 = fc["ckpts"][2]["calibrator"].transform(pr2)
                            p2_buf = {thr: (p2 if thr == max(p2_buf.keys()) else arr) for thr, arr in p2_buf.items()}
                    elif sc_kind == "eda_temp_dropout":
                        for tid in (1, 2):
                            cols_drop = eda_temp_cols_by_fold[fn][tid]
                            if not cols_drop:
                                continue
                            ft = list(fc["ckpts"][tid]["feature_names"])
                            d_idx = [ft.index(c) for c in cols_drop]
                            Xt = df_te[ft].to_numpy(dtype=np.float32).copy()
                            Xt[np.ix_(drop_mask, d_idx)] = np.nan
                            prt = predict_proba_lgbm(fc["ckpts"][tid]["model"], Xt, n_classes)
                            pct = fc["ckpts"][tid]["calibrator"].transform(prt)
                            if tid == 1:
                                p1 = pct
                            else:
                                p2 = pct
                                p2_buf = {thr: (p2 if thr == max(p2_buf.keys()) else arr) for thr, arr in p2_buf.items()}
                    elif sc_kind == "motion_drift":
                        # Motion bursts flip motion_artifact=True & ppg_sqi_pass=False + additive slow baseline drift
                        mf_f[drop_mask] = True
                        sqi_f[drop_mask] = False
                        drift_vec = np.linspace(-0.25, 0.25, len(df_te), dtype=np.float32) * (sc_lvl / 0.10)
                        for tid in (0, 1, 2):
                            ft = list(fc["ckpts"][tid]["feature_names"])
                            Xt = df_te[ft].to_numpy(dtype=np.float32).copy()
                            std = np.nanstd(Xt, axis=0)
                            std = np.where(np.isfinite(std) & (std > 1e-6), std, 0.0)
                            Xt = Xt + drift_vec[:, None] * std[None, :]
                            prt = predict_proba_lgbm(fc["ckpts"][tid]["model"], Xt, n_classes)
                            pct = fc["ckpts"][tid]["calibrator"].transform(prt)
                            if tid == 0:
                                p0 = pct
                            elif tid == 1:
                                p1 = pct
                            else:
                                p2 = pct
                                p2_buf = {thr: (p2 if thr == max(p2_buf.keys()) else arr) for thr, arr in p2_buf.items()}

                    sim_b_p = simulate_cohort_entropy_gate(sid_f, ep_f, p0, p1, p2_buf, mf_f, sqi_f, fc["costs"], fc["gc_b"])
                    sim_c_p = simulate_cohort_schedule(sid_f, ep_f, p0, p1, p2_buf, fc["sim_c"].tiers, fc["costs"])
                    y_all_s.append(y_f)
                    p_t2_s.append(np.argmax(p2, axis=1))
                    p_c_s.append(np.argmax(sim_c_p.probs, axis=1))
                    p_b_s.append(np.argmax(sim_b_p.probs, axis=1))

                ya = np.concatenate(y_all_s)
                for pname, pred_a in (
                    ("static_tier2", np.concatenate(p_t2_s)),
                    ("A10c_time_of_night_b6", np.concatenate(p_c_s)),
                    ("A11b_entropy_cal_sqi", np.concatenate(p_b_s)),
                ):
                    k4_p = _safe_kappa(ya, pred_a) or 0.0
                    mf1_p = _safe_macro_f1(ya, pred_a)
                    per_pol_k4_drop[pname].append(k4_p - clean_k4[pname])
                    per_pol_mf1_drop[pname].append(mf1_p - clean_mf1[pname])
                hb.update(1, extra_kv=f"{sc_name} seed={si+1}/{n_seeds}")

            rob_results["scenarios"][sc_name] = {
                pname: {
                    "k4_drop_mean": round(float(np.mean(per_pol_k4_drop[pname])), 5),
                    "k4_drop_worst": round(float(np.min(per_pol_k4_drop[pname])), 5),
                    "k4_drop_cvar10": round(_cvar_10(per_pol_k4_drop[pname]), 5),
                    "mf1_drop_mean": round(float(np.mean(per_pol_mf1_drop[pname])), 5),
                    "mf1_drop_worst": round(float(np.min(per_pol_mf1_drop[pname])), 5),
                    "mf1_drop_cvar10": round(_cvar_10(per_pol_mf1_drop[pname]), 5),
                }
                for pname in clean_k4
            }

    atomic_save_json(rob_results, out_dir / "robustness_audit.json", scratch_dir, indent=2, sort_keys=False)
    elapsed = round(time.monotonic() - t_start, 2)
    _update_live_4b(live_path, scratch_dir, {
        "stage": "phase4b",
        "status": "completed",
        "out_dir": str(out_dir),
        "elapsed_sec": elapsed,
    })
    print(f"[Phase 4B] 8/8 robustness_audit.json saved | COMPLETE in {_format_duration(elapsed)} -> {out_dir}", flush=True)
    return {
        "out_dir": str(out_dir),
        "runtime_sec": elapsed,
        "smoke_test": smoke_test,
        "n_folds": len(fold_cache),
        "n_subjects": int(len(subj_df)),
        "case_studies": case_sids,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 4B diagnostics and robustness audits.")
    ap.add_argument("--config", type=Path, default=Path("configs/cascade.yaml"))
    ap.add_argument("--smoke-test", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_phase4b_audits(args.config.resolve(), smoke_test=args.smoke_test)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
