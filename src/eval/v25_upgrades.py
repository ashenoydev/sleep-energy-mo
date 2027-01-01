"""v2.5 Statistical & Clinical Upgrade Helpers (Zero-Leakage, Zero-Fabrication).

Provides:
1. Unified 4-class -> 3-class (Wake / NREM [L+D] / REM) collapse & parity metrics.
2. Apples-to-apples pooled AND subject-mean per-stage F1 breakdown.
3. Probabilistic sleep-architecture trend estimator from calibrated posteriors,
   benchmarked against a strictly fold-isolated predict-the-training-mean baseline.
4. Formal subgroup interaction tests (Sex x Method, OSA x Method) via paired
   difference-of-differences Mann-Whitney + permutation p-value + 95% bootstrap CI.
5. Subgroup calibration ECE audit across sex, age, and AHI bins.
6. Exact zero-retraining OOF reconstruction for static_tier0/1/2 from saved
   LightGBM+HMM fold checkpoints.
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.eval.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_night_endpoints_single,
)

STAGE_NAMES_4 = ("Wake", "Light", "Deep", "REM")
STAGE_NAMES_3 = ("Wake", "NREM", "REM")
ENDPOINT_KEYS = ("tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst", "n3_pct_tst")


def collapse_4_to_3(y: np.ndarray) -> np.ndarray:
    """Collapse 4-class staging (0=W, 1=L, 2=D, 3=R) to 3-class (0=W, 1=NREM, 2=R)."""
    arr = np.asarray(y, dtype=np.int64)
    out = np.empty_like(arr)
    out[arr == 0] = 0
    out[(arr == 1) | (arr == 2)] = 1
    out[arr == 3] = 2
    return out


def _safe_float(val: Any) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else float("nan")
    except Exception:
        return float("nan")


def _round_or_none(val: Any, ndigits: int = 5) -> float | None:
    v = _safe_float(val)
    return round(v, ndigits) if math.isfinite(v) else None


def _icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random-effects, absolute-agreement, single-rater ICC(2,1)."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    mat = np.column_stack([x[mask], y[mask]])
    n, k = mat.shape
    grand = np.mean(mat)
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_r = k * np.sum((row_means - grand) ** 2)
    ss_c = n * np.sum((col_means - grand) ** 2)
    ss_tot = np.sum((mat - grand) ** 2)
    ss_e = max(0.0, ss_tot - ss_r - ss_c)
    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if denom <= 1e-12:
        return float("nan")
    return float((ms_r - ms_e) / denom)


def _bootstrap_stat_ci(
    vals: np.ndarray,
    stat_fn: Any,
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.array([float(stat_fn(v[i])) for i in idx], dtype=np.float64)
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def _bootstrap_pair_metric_ci(
    t: np.ndarray,
    p: np.ndarray,
    metric_fn: Any,
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    mask = np.isfinite(t) & np.isfinite(p)
    tm, pm = t[mask], p[mask]
    n = tm.size
    if n < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = _safe_float(metric_fn(tm[idx], pm[idx]))
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def compute_3class_parity_from_4class(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true_4: np.ndarray,
    y_pred_4: np.ndarray,
) -> dict[str, Any]:
    """Compute pooled & subject-mean 3-class (Wake/NREM/REM) metrics from 4-class arrays."""
    yt3 = collapse_4_to_3(y_true_4)
    yp3 = collapse_4_to_3(y_pred_4)
    df = pd.DataFrame(
        {
            "subject_id": np.asarray(subject_ids).astype(str),
            "epoch_idx": np.asarray(epoch_idx, dtype=np.int64),
            "y_true": yt3,
            "y_pred": yp3,
        }
    ).sort_values(["subject_id", "epoch_idx"])

    pooled = compute_classification_metrics(
        df["y_true"].to_numpy(dtype=np.int64),
        df["y_pred"].to_numpy(dtype=np.int64),
        scheme="secondary_3class",
    )
    k3s, mf1s = [], []
    for _, grp in df.groupby("subject_id", sort=True):
        sc = compute_classification_metrics(
            grp["y_true"].to_numpy(dtype=np.int64),
            grp["y_pred"].to_numpy(dtype=np.int64),
            scheme="secondary_3class",
        )
        k3s.append(_safe_float(sc.get("cohen_kappa")))
        mf1s.append(_safe_float(sc.get("macro_f1")))
    k3a = np.asarray(k3s, dtype=np.float64)
    mf1a = np.asarray(mf1s, dtype=np.float64)
    return {
        "pooled_k3": _round_or_none(pooled.get("cohen_kappa"), 5),
        "pooled_mf1_3c": _round_or_none(pooled.get("macro_f1"), 5),
        "subj_k3_mean": _round_or_none(np.nanmean(k3a), 5),
        "subj_k3_sd": _round_or_none(np.nanstd(k3a, ddof=1 if np.sum(np.isfinite(k3a)) > 1 else 0), 5),
        "subj_mf1_3c_mean": _round_or_none(np.nanmean(mf1a), 5),
        "subj_mf1_3c_sd": _round_or_none(np.nanstd(mf1a, ddof=1 if np.sum(np.isfinite(mf1a)) > 1 else 0), 5),
        "per_class_f1_pooled": {
            st: _round_or_none(((pooled.get("per_class") or {}).get(st) or {}).get("f1"), 5)
            for st in STAGE_NAMES_3
        },
    }


def compute_per_stage_pooled_and_subject(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true_4: np.ndarray,
    y_pred_4: np.ndarray,
    *,
    epoch_sec: int = 30,
) -> dict[str, Any]:
    """Apples-to-apples BOTH pooled AND subject-mean per-stage F1, Macro-F1, kappa4, and endpoint MAE."""
    df = pd.DataFrame(
        {
            "subject_id": np.asarray(subject_ids).astype(str),
            "epoch_idx": np.asarray(epoch_idx, dtype=np.int64),
            "y_true": np.asarray(y_true_4, dtype=np.int64),
            "y_pred": np.asarray(y_pred_4, dtype=np.int64),
        }
    ).sort_values(["subject_id", "epoch_idx"])

    pooled = compute_classification_metrics(
        df["y_true"].to_numpy(dtype=np.int64),
        df["y_pred"].to_numpy(dtype=np.int64),
        scheme="primary_4class",
    )
    pc_pool = pooled.get("per_class") or {}
    pooled_out = {
        "cohen_kappa": _round_or_none(pooled.get("cohen_kappa"), 5),
        "macro_f1": _round_or_none(pooled.get("macro_f1"), 5),
        "f1_wake": _round_or_none((pc_pool.get("Wake") or {}).get("f1"), 5),
        "f1_light": _round_or_none((pc_pool.get("Light") or {}).get("f1"), 5),
        "f1_deep_n3": _round_or_none((pc_pool.get("Deep") or pc_pool.get("N3") or {}).get("f1"), 5),
        "f1_rem": _round_or_none((pc_pool.get("REM") or {}).get("f1"), 5),
    }

    per_subj: dict[str, list[float]] = {
        "cohen_kappa": [],
        "macro_f1": [],
        "f1_wake": [],
        "f1_light": [],
        "f1_deep_n3": [],
        "f1_rem": [],
        "tst_mae_min": [],
        "waso_mae_min": [],
        "rem_pct_mae": [],
        "n3_pct_mae": [],
    }
    for _, grp in df.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy(dtype=np.int64)
        yp = grp["y_pred"].to_numpy(dtype=np.int64)
        sc = compute_classification_metrics(yt, yp, scheme="primary_4class")
        pc = sc.get("per_class") or {}
        per_subj["cohen_kappa"].append(_safe_float(sc.get("cohen_kappa")))
        per_subj["macro_f1"].append(_safe_float(sc.get("macro_f1")))
        per_subj["f1_wake"].append(_safe_float((pc.get("Wake") or {}).get("f1")))
        per_subj["f1_light"].append(_safe_float((pc.get("Light") or {}).get("f1")))
        per_subj["f1_deep_n3"].append(_safe_float((pc.get("Deep") or pc.get("N3") or {}).get("f1")))
        per_subj["f1_rem"].append(_safe_float((pc.get("REM") or {}).get("f1")))

        et = compute_night_endpoints_single(yt, scheme="primary_4class", epoch_sec=epoch_sec)
        ep = compute_night_endpoints_single(yp, scheme="primary_4class", epoch_sec=epoch_sec)
        for ek, ok in [
            ("tst_min", "tst_mae_min"),
            ("waso_min", "waso_mae_min"),
            ("rem_pct_tst", "rem_pct_mae"),
            ("n3_pct_tst", "n3_pct_mae"),
        ]:
            if math.isfinite(ep[ek]) and math.isfinite(et[ek]):
                per_subj[ok].append(abs(ep[ek] - et[ek]))
            else:
                per_subj[ok].append(float("nan"))

    subj_out = {
        f"{k}_mean": _round_or_none(np.nanmean(np.asarray(v, dtype=np.float64)), 5)
        for k, v in per_subj.items()
    }
    subj_out.update(
        {
            f"{k}_sd": _round_or_none(
                np.nanstd(
                    np.asarray(v, dtype=np.float64),
                    ddof=1 if int(np.sum(np.isfinite(v))) > 1 else 0,
                ),
                5,
            )
            for k, v in per_subj.items()
            if k in ("cohen_kappa", "macro_f1", "f1_wake", "f1_light", "f1_deep_n3", "f1_rem")
        }
    )
    return {
        "n_subjects": int(df["subject_id"].nunique()),
        "n_epochs": int(len(df)),
        "pooled": pooled_out,
        "subject_mean": subj_out,
    }


def compute_probabilistic_night_endpoints(
    probs_cal: np.ndarray,
    *,
    epoch_sec: int = 30,
) -> dict[str, float]:
    """Expected night-level sleep-trend endpoints from calibrated 4-class posteriors (W, L, D, R).

    E[TST] = (epoch_sec / 60) * sum(1 - p_Wake)
    E[SE]  = 100 * E[TST] / TIB
    E[SOL] = (epoch_sec / 60) * sum_t prod_{j<=t} p_Wake[j]
    E[WASO]= max(0, (epoch_sec / 60) * sum(p_Wake) - E[SOL])
    E[REM%]= 100 * sum(p_REM) / sum(1 - p_Wake)
    E[N3%] = 100 * sum(p_Deep) / sum(1 - p_Wake)
    """
    p = np.asarray(probs_cal, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 4 or p.shape[0] == 0:
        return {k: float("nan") for k in ENDPOINT_KEYS}
    p = np.clip(p, 0.0, 1.0)
    row_s = np.sum(p, axis=1, keepdims=True)
    p = np.where(row_s > 1e-12, p / np.maximum(row_s, 1e-12), 0.25)

    ep_min = epoch_sec / 60.0
    p_w = p[:, 0]
    p_d = p[:, 2]
    p_r = p[:, 3]
    p_sleep = 1.0 - p_w

    tib_min = float(p.shape[0]) * ep_min
    e_tst = float(np.sum(p_sleep)) * ep_min
    e_se = (100.0 * e_tst / tib_min) if tib_min > 0 else float("nan")

    # E[SOL]: expected number of consecutive Wake epochs before first sleep epoch
    surv_wake = np.cumprod(p_w)
    e_sol = float(np.sum(surv_wake)) * ep_min
    e_waso = max(0.0, float(np.sum(p_w)) * ep_min - e_sol)

    sleep_sum = float(np.sum(p_sleep))
    if sleep_sum > 1e-9:
        e_rem_pct = 100.0 * float(np.sum(p_r)) / sleep_sum
        e_n3_pct = 100.0 * float(np.sum(p_d)) / sleep_sum
    else:
        e_rem_pct = float("nan")
        e_n3_pct = float("nan")

    return {
        "tst_min": e_tst,
        "se_pct": e_se,
        "sol_min": e_sol,
        "waso_min": e_waso,
        "rem_pct_tst": e_rem_pct,
        "n3_pct_tst": e_n3_pct,
    }


def benchmark_architecture_estimators(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    outer_folds: np.ndarray,
    y_true_4: np.ndarray,
    y_pred_hard: np.ndarray,
    probs_cal: np.ndarray,
    *,
    epoch_sec: int = 30,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare hard-label, probabilistic posterior, and fold-isolated training-mean baseline.

    Framing: sleep-trend estimation only, NOT clinical-grade PSG equivalence.
    """
    df = pd.DataFrame(
        {
            "subject_id": np.asarray(subject_ids).astype(str),
            "epoch_idx": np.asarray(epoch_idx, dtype=np.int64),
            "outer_fold": np.asarray(outer_folds, dtype=np.int64),
            "y_true": np.asarray(y_true_4, dtype=np.int64),
            "y_pred_hard": np.asarray(y_pred_hard, dtype=np.int64),
        }
    )
    for c in range(4):
        df[f"p{c}"] = np.asarray(probs_cal[:, c], dtype=np.float64)
    df = df.sort_values(["subject_id", "epoch_idx"])

    subj_rows: list[dict[str, Any]] = []
    for sid, grp in df.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy(dtype=np.int64)
        yp = grp["y_pred_hard"].to_numpy(dtype=np.int64)
        pr = grp[["p0", "p1", "p2", "p3"]].to_numpy(dtype=np.float64)
        et = compute_night_endpoints_single(yt, scheme="primary_4class", epoch_sec=epoch_sec)
        eh = compute_night_endpoints_single(yp, scheme="primary_4class", epoch_sec=epoch_sec)
        ep = compute_probabilistic_night_endpoints(pr, epoch_sec=epoch_sec)
        row: dict[str, Any] = {
            "subject_id": str(sid),
            "outer_fold": int(grp["outer_fold"].iloc[0]),
        }
        for k in ENDPOINT_KEYS:
            row[f"true_{k}"] = _safe_float(et[k])
            row[f"hard_{k}"] = _safe_float(eh[k])
            row[f"prob_{k}"] = _safe_float(ep[k])
        subj_rows.append(row)

    sdf = pd.DataFrame(subj_rows)

    # Strictly fold-isolated training-mean baseline: for each outer fold f,
    # predict the mean of `true_{k}` over all subjects with outer_fold != f.
    unique_folds = sorted(sdf["outer_fold"].unique().tolist())
    for k in ENDPOINT_KEYS:
        sdf[f"trainmean_{k}"] = np.nan
        for f in unique_folds:
            tr_mask = sdf["outer_fold"] != f
            te_mask = sdf["outer_fold"] == f
            tr_vals = sdf.loc[tr_mask, f"true_{k}"].to_numpy(dtype=np.float64)
            tr_vals = tr_vals[np.isfinite(tr_vals)]
            if tr_vals.size > 0:
                sdf.loc[te_mask, f"trainmean_{k}"] = float(np.mean(tr_vals))

    # Summarize MAE, Bias, Bland-Altman LoA, and ICC(2,1) with 95% subject bootstrap CIs
    out_endpoints: dict[str, Any] = {}
    for k in ENDPOINT_KEYS:
        t = sdf[f"true_{k}"].to_numpy(dtype=np.float64)
        ep_res: dict[str, Any] = {}
        for mode_idx, mode in enumerate(("hard", "prob", "trainmean")):
            p = sdf[f"{mode}_{k}"].to_numpy(dtype=np.float64)
            mask = np.isfinite(t) & np.isfinite(p)
            if int(np.sum(mask)) < 3:
                ep_res[mode] = None
                continue
            tm, pm = t[mask], p[mask]
            diff = pm - tm
            mae = float(np.mean(np.abs(diff)))
            bias = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))
            loa_lo = bias - 1.96 * sd
            loa_hi = bias + 1.96 * sd
            icc = _icc_2_1(tm, pm)

            mae_ci = _bootstrap_stat_ci(np.abs(diff), np.mean, n_boot=n_boot, seed=seed + mode_idx * 11)
            bias_ci = _bootstrap_stat_ci(diff, np.mean, n_boot=n_boot, seed=seed + mode_idx * 11 + 1)
            icc_ci = (
                _bootstrap_pair_metric_ci(tm, pm, _icc_2_1, n_boot=n_boot, seed=seed + mode_idx * 11 + 2)
                if mode != "trainmean"
                else (float("nan"), float("nan"))
            )
            ep_res[mode] = {
                "n": int(tm.size),
                "mae": round(mae, 4),
                "mae_ci95": [_round_or_none(mae_ci[0], 4), _round_or_none(mae_ci[1], 4)],
                "bias": round(bias, 4),
                "bias_ci95": [_round_or_none(bias_ci[0], 4), _round_or_none(bias_ci[1], 4)],
                "loa_low": round(loa_lo, 4),
                "loa_high": round(loa_hi, 4),
                "icc_2_1": _round_or_none(icc, 4),
                "icc_2_1_ci95": [_round_or_none(icc_ci[0], 4), _round_or_none(icc_ci[1], 4)],
            }
        out_endpoints[k] = ep_res

    return {
        "framing": "sleep-trend estimation only (NOT clinical-grade PSG equivalence)",
        "n_subjects": int(len(sdf)),
        "n_folds": len(unique_folds),
        "n_boot": int(n_boot),
        "endpoints": out_endpoints,
    }


def subgroup_interaction_test(
    paired_delta: np.ndarray,
    groups: np.ndarray,
    *,
    low_group: str | None = None,
    high_group: str | None = None,
    n_perm: int = 5000,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Formal subgroup interaction test on paired delta-k4 (Method A - Method B).

    - Always runs Kruskal-Wallis across all groups with >=2 subjects.
    - If binary (2 groups) or explicit (low_group, high_group) specified, computes
      difference-of-differences: mean(delta[high]) - mean(delta[low]),
      Mann-Whitney U p-value, permutation p-value, and 95% bootstrap CI.
    """
    d = np.asarray(paired_delta, dtype=np.float64)
    g = np.asarray(groups).astype(str)
    valid = np.isfinite(d) & (g != "") & (g != "nan") & (g != "None")
    d, g = d[valid], g[valid]

    uniq = sorted(np.unique(g).tolist())
    group_stats: dict[str, Any] = {}
    kw_arrays = []
    for u in uniq:
        sub = d[g == u]
        group_stats[u] = {
            "n": int(sub.size),
            "mean": _round_or_none(np.mean(sub), 5),
            "sd": _round_or_none(np.std(sub, ddof=1 if sub.size > 1 else 0), 5),
            "median": _round_or_none(np.median(sub), 5),
        }
        if sub.size >= 2:
            kw_arrays.append(sub)

    kw_stat, kw_p = stats.kruskal(*kw_arrays) if len(kw_arrays) >= 2 else (float("nan"), float("nan"))

    # Select contrast pair
    g_lo, g_hi = low_group, high_group
    if g_lo is None or g_hi is None:
        if len(uniq) == 2:
            g_lo, g_hi = uniq[0], uniq[1]

    contrast: dict[str, Any] | None = None
    if g_lo in uniq and g_hi in uniq and g_lo != g_hi:
        x = d[g == g_lo]
        y = d[g == g_hi]
        if x.size >= 2 and y.size >= 2:
            obs_diff = float(np.mean(y) - np.mean(x))
            mwu = stats.mannwhitneyu(y, x, alternative="two-sided")
            # Permutation test
            rng = np.random.default_rng(seed)
            pooled = np.concatenate([x, y])
            n_y = y.size
            perm_diffs = np.empty(n_perm, dtype=np.float64)
            for i in range(n_perm):
                perm = rng.permutation(pooled)
                perm_diffs[i] = float(np.mean(perm[:n_y]) - np.mean(perm[n_y:]))
            perm_p = float((np.sum(np.abs(perm_diffs) >= abs(obs_diff) - 1e-12) + 1) / (n_perm + 1))

            # Stratified bootstrap CI on mean(y) - mean(x)
            rng_b = np.random.default_rng(seed + 101)
            idx_x = rng_b.integers(0, x.size, size=(n_boot, x.size))
            idx_y = rng_b.integers(0, y.size, size=(n_boot, y.size))
            boot_diffs = np.mean(y[idx_y], axis=1) - np.mean(x[idx_x], axis=1)
            ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

            contrast = {
                "low_group": g_lo,
                "high_group": g_hi,
                "n_low": int(x.size),
                "n_high": int(y.size),
                "diff_of_diff_mean": round(obs_diff, 5),
                "ci95_diff_of_diff": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
                "mann_whitney_u": round(float(mwu.statistic), 3),
                "mann_whitney_p": float(mwu.pvalue),
                "perm_p_value": round(perm_p, 6),
                "n_perm": int(n_perm),
                "n_boot": int(n_boot),
            }

    return {
        "n_total": int(d.size),
        "groups": group_stats,
        "kruskal_stat": _round_or_none(kw_stat, 4),
        "kruskal_p": _round_or_none(kw_p, 6),
        "contrast": contrast,
    }


def compute_subgroup_ece(
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    inv_df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("sex", "age_bin", "ahi_bin"),
) -> dict[str, Any]:
    """Compute calibration ECE and Brier across sex, age, and AHI bins."""
    sids = np.asarray(subject_ids).astype(str)
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    inv_idx = inv_df.copy()
    inv_idx["subject_id"] = inv_idx["subject_id"].astype(str)
    inv_idx = inv_idx.set_index("subject_id")

    out: dict[str, Any] = {}
    for col in group_cols:
        if col not in inv_idx.columns:
            continue
        g_map = inv_idx[col].astype(str).to_dict()
        g_arr = np.array([g_map.get(s, "") for s in sids], dtype=object)
        grp_out: dict[str, Any] = {}
        for gval in sorted(set(g_arr.tolist())):
            if not gval or gval in ("nan", "None"):
                continue
            m = g_arr == gval
            n_ep = int(np.sum(m))
            n_s = int(len(set(sids[m].tolist())))
            if n_ep < 10:
                continue
            cal = compute_calibration_metrics(yt[m], pr[m])
            grp_out[str(gval)] = {
                "n_subjects": n_s,
                "n_epochs": n_ep,
                "ece": _round_or_none(cal.get("ece"), 5),
                "brier": _round_or_none(cal.get("brier"), 5),
            }
        out[col] = grp_out
    return out


def reconstruct_static_tier_oof(
    data_dir: Path,
    tier_id: int,
    *,
    smoke_test: bool = False,
) -> pd.DataFrame | None:
    """Reconstruct exact OOF predictions for static_tier0/1/2 from saved LightGBM+HMM checkpoints."""
    ckpt_dir = data_dir / "checkpoints" / "cascade_tiers"
    feat_path = data_dir / "features" / "dreamt_causal_features.parquet"
    if not ckpt_dir.is_dir() or not feat_path.is_file():
        return None
    matches = sorted(ckpt_dir.glob(f"fold*_tier{tier_id}_*.pkl"))
    if not matches:
        return None

    from src.cascade.tiers import apply_weighted_hmm_by_subject
    from src.models.temporal_smoother import CausalHMMSmoother

    _ = smoke_test
    try:
        df_feat = pd.read_parquet(feat_path)
    except Exception:
        return None
    df_feat["subject_id"] = df_feat["subject_id"].astype(str)

    # Load outer_fold mapping from cascade_v2 OOF parquet or subject splits
    cv2_path = data_dir / "cascade_v2" / "oof_preds_cascade_v2.parquet"
    if "outer_fold" not in df_feat.columns:
        if cv2_path.is_file():
            cv2_folds = (
                pd.read_parquet(cv2_path, columns=["subject_id", "outer_fold"])
                .drop_duplicates("subject_id")
            )
            cv2_folds["subject_id"] = cv2_folds["subject_id"].astype(str)
            df_feat = df_feat.merge(cv2_folds, on="subject_id", how="left")
        else:
            return None

    parts: list[pd.DataFrame] = []
    for pkl_path in matches:
        with open(pkl_path, "rb") as f:
            ck = pickle.load(f)
        fold = int(ck["outer_fold"])
        fnames = list(ck["feature_names"])
        sub = df_feat[df_feat["outer_fold"] == fold].copy()
        if sub.empty:
            continue
        X_te = sub[fnames].to_numpy(dtype=np.float32)
        p_raw = ck["model"].predict_proba(X_te)
        p_cal = ck["calibrator"].transform(p_raw)
        hmm = CausalHMMSmoother(n_classes=4)
        hmm.pi_ = np.asarray(ck["hmm_pi"], dtype=np.float64)
        hmm.base_trans_ = np.asarray(ck["hmm_base_trans"], dtype=np.float64)
        hmm.trans_ = hmm.base_trans_.copy()
        hmm.prior_ = np.asarray(ck["hmm_prior"], dtype=np.float64)
        sid_f = sub["subject_id"].to_numpy()
        ep_f = sub["epoch_idx"].to_numpy(dtype=np.int64)
        _, y_hmm = apply_weighted_hmm_by_subject(
            sid_f,
            ep_f,
            p_cal,
            hmm=hmm,
            transition_weight=float(ck["hmm_transition_weight"]),
            prior_power=float(ck["hmm_prior_power"]),
        )
        y_col = "stage_4" if "stage_4" in sub.columns else ("y_4class" if "y_4class" in sub.columns else "y_true")
        out_f = pd.DataFrame(
            {
                "subject_id": sid_f,
                "epoch_idx": ep_f,
                "outer_fold": fold,
                "y_true": sub[y_col].to_numpy(dtype=np.int64),
                "pred_pe": np.argmax(p_cal, axis=1).astype(np.int64),
                "pred_hmm": np.asarray(y_hmm, dtype=np.int64),
                "p0_cal": p_cal[:, 0],
                "p1_cal": p_cal[:, 1],
                "p2_cal": p_cal[:, 2],
                "p3_cal": p_cal[:, 3],
            }
        )
        parts.append(out_f)

    if not parts:
        return None
    res = pd.concat(parts, ignore_index=True).sort_values(["subject_id", "epoch_idx"]).reset_index(drop=True)
    return res


EXPLORATORY_NI_LABEL = (
    "exploratory on DREAMT (design refined on same 5 folds; "
    "nested inner-fold D_min delta = -0.00631); "
    "confirmatory lock reserved for MESA v4.2"
)

INTERACTION_NS_PHRASE = (
    "no statistically significant interaction detected "
    "(underpowered for small subgroup effects)"
)


def compute_exploratory_ni_result(
    cand: np.ndarray,
    ref: np.ndarray,
    *,
    margin: float = -0.02,
    n_boot: int = 5000,
    seed: int = 42,
    nested_dmin_delta: float | None = -0.00631,
) -> dict[str, Any]:
    """Exploratory paired subject-level non-inferiority summary (mean AND median + 95% CI lower bounds).

    Explicitly labeled exploratory on DREAMT because cascade design choices were refined
    on the same 5 folds; confirmatory hypothesis lock is reserved for MESA v4.2.
    """
    a = np.asarray(cand, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    if d.size < 3:
        return {
            "margin_label": EXPLORATORY_NI_LABEL,
            "margin_kappa4": float(margin),
            "nested_dmin_delta_vs_fixed40": nested_dmin_delta,
            "n_subjects": int(d.size),
            "mean_delta_kappa4": None,
            "median_delta_kappa4": None,
            "ci95_mean_delta_kappa4": [None, None],
            "ci95_median_delta_kappa4": [None, None],
            "ci95_mean_lower_bound": None,
            "ci95_median_lower_bound": None,
            "ni_p_value_one_sided": None,
            "ni_pass_alpha_005": False,
            "ni_pass_mean_ci_lower": False,
            "ni_pass_median_ci_lower": False,
        }
    ci_m_lo, ci_m_hi = _bootstrap_stat_ci(d, np.mean, n_boot=n_boot, seed=seed)
    ci_med_lo, ci_med_hi = _bootstrap_stat_ci(d, np.median, n_boot=n_boot, seed=seed + 17)
    shifted = d - float(margin)
    if np.all(shifted == 0.0):
        p_ni = 1.0
    else:
        p_ni = float(stats.wilcoxon(shifted, alternative="greater", zero_method="wilcox").pvalue)
    pass_med_ci = bool(math.isfinite(ci_med_lo) and ci_med_lo > float(margin))
    pass_mean_ci = bool(math.isfinite(ci_m_lo) and ci_m_lo > float(margin))
    return {
        "margin_label": EXPLORATORY_NI_LABEL,
        "margin_kappa4": float(margin),
        "nested_dmin_delta_vs_fixed40": nested_dmin_delta,
        "n_subjects": int(d.size),
        "mean_delta_kappa4": round(float(np.mean(d)), 5),
        "median_delta_kappa4": round(float(np.median(d)), 5),
        "ci95_mean_delta_kappa4": [_round_or_none(ci_m_lo, 5), _round_or_none(ci_m_hi, 5)],
        "ci95_median_delta_kappa4": [_round_or_none(ci_med_lo, 5), _round_or_none(ci_med_hi, 5)],
        "ci95_mean_lower_bound": _round_or_none(ci_m_lo, 5),
        "ci95_median_lower_bound": _round_or_none(ci_med_lo, 5),
        "ni_p_value_one_sided": p_ni,
        "ni_pass_alpha_005": bool(p_ni < 0.05 and pass_med_ci),
        "ni_pass_mean_ci_lower": pass_mean_ci,
        "ni_pass_median_ci_lower": pass_med_ci,
    }


def format_interaction_summary(interaction_block: dict[str, Any], label: str) -> str:
    """Format interaction effect size + 95% bootstrap CI with honest power framing."""
    c = (interaction_block or {}).get("contrast") or {}
    if not c or c.get("diff_of_diff_mean") is None:
        return f"{label}: unavailable"
    diff = float(c["diff_of_diff_mean"])
    ci = c.get("ci95_diff_of_diff") or [None, None]
    p_perm = c.get("perm_p_value")
    ci_str = (
        f"[{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]"
        if ci[0] is not None and ci[1] is not None
        else "[--, --]"
    )
    p_str = f"p={float(p_perm):.3f}" if p_perm is not None else "p=--"
    verdict = (
        INTERACTION_NS_PHRASE
        if (p_perm is not None and float(p_perm) >= 0.05)
        else "statistically significant interaction detected"
    )
    return f"{label}: Δ={diff:+.4f} {ci_str}, {p_str} — {verdict}"


def check_single_wrapper_consistency(
    rows: list[dict[str, Any]],
    *,
    method_key: str = "method",
    wrapper_key: str = "wrapper_id",
) -> dict[str, Any]:
    """Verify no method mixes rows from multiple evaluation wrappers inside one table."""
    seen: dict[str, set[str]] = {}
    for r in rows:
        m = str(r.get(method_key, ""))
        w = str(r.get(wrapper_key, ""))
        if not m or not w:
            continue
        seen.setdefault(m, set()).add(w)
    conflicts = {m: sorted(ws) for m, ws in seen.items() if len(ws) > 1}
    if conflicts:
        raise ValueError(f"Mixed evaluation wrappers detected inside single table: {conflicts}")
    return {"consistent": True, "unique_wrappers_by_method": {m: sorted(ws)[0] for m, ws in seen.items()}}


def build_multiple_comparisons_declaration(
    *,
    n_subjects: int,
    n_posthoc_comparators: int,
    anchors: list[str],
    n_boot: int,
    n_perm: int,
) -> dict[str, Any]:
    """Explicit hypothesis-family & Holm-Bonferroni multiplicity declaration."""
    return {
        "independent_sampling_unit": f"subject (N={int(n_subjects)})",
        "correction_method": "Holm-Bonferroni step-down family-wise error rate (FWER) control",
        "omnibus_test": "Friedman chi-squared test across all compared methods on complete subject pairs",
        "posthoc_family_anchors": list(anchors),
        "comparisons_per_anchor_family": int(n_posthoc_comparators),
        "alpha": 0.05,
        "bootstrap_reps": int(n_boot),
        "permutation_reps": int(n_perm),
        "non_inferiority_framing": EXPLORATORY_NI_LABEL,
        "confirmatory_primary_endpoint_mesa_v42": (
            "Single paired subject-level Wilcoxon signed-rank + 5,000-rep bootstrap 95% CI "
            "comparing A11b_v3_sqi vs. A10c_time_of_night_b6 on MESA 4-class subject kappa_4"
        ),
    }
