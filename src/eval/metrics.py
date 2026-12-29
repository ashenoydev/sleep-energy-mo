"""Sleep staging classification, calibration, and PSG-derived night endpoint metrics.

Strict policy:
- Never use cohort-prior proxies for N3% in 4-class or 5-class schemes.
- SOL references the first post-P valid epoch as t=1 (so if epoch index 0 is sleep, SOL=0.0 min;
  if epoch index k is first sleep epoch, SOL = k * (epoch_sec / 60.0) min).
- Composite Normalized Error `f2` scales each endpoint MAE by the training-fold
  mean-predictor MAE (strictly leak-free when train_endpoints are passed from outer train fold).
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)

from src.audit.label_maps import get_class_names

SCHEME_SLEEP_INDICES: dict[str, set[int]] = {
    "primary_4class": {1, 2, 3},     # Light, Deep(N3), REM
    "secondary_3class": {1, 2},      # NREM, REM
    "secondary_5class": {1, 2, 3, 4},  # N1, N2, N3, REM
}

SCHEME_REM_INDEX: dict[str, int] = {
    "primary_4class": 3,
    "secondary_3class": 2,
    "secondary_5class": 4,
}

SCHEME_N3_INDEX: dict[str, int | None] = {
    "primary_4class": 2,
    "secondary_3class": None,
    "secondary_5class": 3,
}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scheme: str = "primary_4class",
) -> dict[str, Any]:
    """Compute pooled classification metrics and per-class P/R/F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    class_names = get_class_names(scheme)
    labels = list(range(len(class_names)))

    if yt.size == 0:
        return {
            "n_epochs": 0,
            "cohen_kappa": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "balanced_acc": float("nan"),
            "per_class": {},
        }

    # cohen_kappa_score can return nan when all labels are identical;
    # balanced_accuracy_score warns on subjects missing rare classes (e.g., 49/100 with 0 N3).
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"y_pred contains classes not in y_true",
            category=UserWarning,
        )
        kappa = float(cohen_kappa_score(yt, yp, labels=labels))
        bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )

    per_class = {
        cname: {
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(sup[i]),
        }
        for i, cname in enumerate(class_names)
    }
    return {
        "n_epochs": int(yt.size),
        "cohen_kappa": round(kappa, 5) if math.isfinite(kappa) else float("nan"),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "balanced_acc": round(bal_acc, 5) if math.isfinite(bal_acc) else float("nan"),
        "per_class": per_class,
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute multiclass Brier score and top-label ECE."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    if n == 0:
        return {"brier": float("nan"), "ece": float("nan")}

    p_sum = np.sum(p, axis=1, keepdims=True)
    p_norm = np.where(p_sum > 0, p / np.maximum(p_sum, 1e-12), 1.0 / k)

    one_hot = np.zeros_like(p_norm)
    one_hot[np.arange(n), yt] = 1.0
    brier = float(np.mean(np.sum((p_norm - one_hot) ** 2, axis=1)))

    conf = np.max(p_norm, axis=1)
    pred = np.argmax(p_norm, axis=1)
    correct = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (conf >= edges[b]) & (conf <= edges[b + 1])
        else:
            mask = (conf >= edges[b]) & (conf < edges[b + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return {"brier": round(brier, 5), "ece": round(ece, 5)}


def compute_night_endpoints_single(
    labels: np.ndarray,
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
) -> dict[str, float]:
    """Compute direct PSG-derived night endpoints for a single ordered subject night.

    First post-P valid epoch is referenced as t=1 (index 0):
    - SOL = count of Wake epochs before first sleep epoch * (epoch_sec / 60.0)
    - WASO = count of Wake epochs between first and last sleep epoch * (epoch_sec / 60.0)
    - TST = total sleep epochs * (epoch_sec / 60.0)
    - SE = 100 * TST / TIB
    - REM% = 100 * REM epochs / TST epochs
    - N3% = 100 * N3(Deep) epochs / TST epochs (direct; NaN only for 3-class scheme)
    """
    arr = np.asarray(labels, dtype=np.int64)
    n_valid = int(arr.size)
    if n_valid == 0:
        return {
            "tst_min": float("nan"),
            "se_pct": float("nan"),
            "sol_min": float("nan"),
            "waso_min": float("nan"),
            "rem_pct_tst": float("nan"),
            "n3_pct_tst": float("nan"),
        }

    sleep_set = SCHEME_SLEEP_INDICES[scheme]
    rem_idx = SCHEME_REM_INDEX[scheme]
    n3_idx = SCHEME_N3_INDEX[scheme]
    wake_idx = 0
    ep_min = epoch_sec / 60.0

    is_sleep = np.isin(arr, list(sleep_set))
    sleep_pos = np.flatnonzero(is_sleep)
    n_sleep = int(sleep_pos.size)
    tib_min = n_valid * ep_min
    tst_min = n_sleep * ep_min
    se_pct = 100.0 * tst_min / tib_min if tib_min > 0 else float("nan")

    if n_sleep > 0:
        first_s = int(sleep_pos[0])
        last_s = int(sleep_pos[-1])
        sol_min = float(np.sum(arr[:first_s] == wake_idx)) * ep_min
        waso_min = float(np.sum(arr[first_s : last_s + 1] == wake_idx)) * ep_min
        rem_pct = 100.0 * float(np.sum(arr == rem_idx)) / n_sleep
        n3_pct = (
            100.0 * float(np.sum(arr == n3_idx)) / n_sleep
            if n3_idx is not None
            else float("nan")
        )
    else:
        sol_min = tib_min
        waso_min = 0.0
        rem_pct = float("nan")
        n3_pct = float("nan") if n3_idx is not None else float("nan")

    return {
        "tst_min": tst_min,
        "se_pct": se_pct,
        "sol_min": sol_min,
        "waso_min": waso_min,
        "rem_pct_tst": rem_pct,
        "n3_pct_tst": n3_pct,
    }


def compute_subject_and_pooled_metrics(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
    probs: np.ndarray | None = None,
    ref_mean_predictor_mae: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute pooled + per-subject classification metrics, night endpoints, and f2."""
    df = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "epoch_idx": epoch_idx,
            "y_true": y_true,
            "y_pred": y_pred,
        }
    ).sort_values(["subject_id", "epoch_idx"])

    pooled_cls = compute_classification_metrics(
        df["y_true"].to_numpy(), df["y_pred"].to_numpy(), scheme=scheme
    )
    calib = (
        compute_calibration_metrics(y_true, probs)
        if probs is not None
        else {"brier": float("nan"), "ece": float("nan")}
    )

    per_subj_rows: list[dict[str, Any]] = []
    endpoint_keys = ["tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst"]
    if SCHEME_N3_INDEX[scheme] is not None:
        endpoint_keys.append("n3_pct_tst")

    for sid, grp in df.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy(dtype=np.int64)
        yp = grp["y_pred"].to_numpy(dtype=np.int64)
        sc = compute_classification_metrics(yt, yp, scheme=scheme)
        ep_t = compute_night_endpoints_single(yt, scheme=scheme, epoch_sec=epoch_sec)
        ep_p = compute_night_endpoints_single(yp, scheme=scheme, epoch_sec=epoch_sec)
        row: dict[str, Any] = {
            "subject_id": str(sid),
            "n_epochs": int(yt.size),
            "cohen_kappa": sc["cohen_kappa"],
            "macro_f1": sc["macro_f1"],
            "weighted_f1": sc["weighted_f1"],
            "balanced_acc": sc["balanced_acc"],
        }
        for k in endpoint_keys:
            row[f"true_{k}"] = ep_t[k]
            row[f"pred_{k}"] = ep_p[k]
            row[f"err_{k}"] = ep_p[k] - ep_t[k]
        per_subj_rows.append(row)

    sdf = pd.DataFrame(per_subj_rows)

    def _safe_mean(series: pd.Series) -> float:
        vals = series.to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return round(float(np.mean(vals)), 5) if vals.size > 0 else float("nan")

    def _safe_std(series: pd.Series) -> float:
        vals = series.to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return round(float(np.std(vals)), 5) if vals.size > 0 else float("nan")

    endpoint_mae: dict[str, float] = {}
    endpoint_bias: dict[str, float] = {}
    for k in endpoint_keys:
        errs = sdf[f"err_{k}"].to_numpy(dtype=np.float64)
        errs = errs[np.isfinite(errs)]
        endpoint_mae[k] = round(float(np.mean(np.abs(errs))), 4) if errs.size > 0 else float("nan")
        endpoint_bias[k] = round(float(np.mean(errs)), 4) if errs.size > 0 else float("nan")

    # Composite Normalized Error f2
    f2_terms: list[float] = []
    used_ref: dict[str, float] = {}
    for k in endpoint_keys:
        if ref_mean_predictor_mae is not None and k in ref_mean_predictor_mae:
            denom = float(ref_mean_predictor_mae[k])
        else:
            vals = sdf[f"true_{k}"].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            denom = float(np.mean(np.abs(vals - np.mean(vals)))) if vals.size > 1 else float("nan")
        used_ref[k] = round(denom, 4) if math.isfinite(denom) else float("nan")
        if math.isfinite(denom) and denom > 1e-9 and math.isfinite(endpoint_mae[k]):
            f2_terms.append(endpoint_mae[k] / denom)

    f2_score = round(float(np.mean(f2_terms)), 5) if f2_terms else float("nan")

    return {
        "scheme": scheme,
        "n_subjects": int(len(sdf)),
        "pooled": pooled_cls,
        "calibration": calib,
        "per_subject_mean": {
            "cohen_kappa": _safe_mean(sdf["cohen_kappa"]),
            "cohen_kappa_std": _safe_std(sdf["cohen_kappa"]),
            "macro_f1": _safe_mean(sdf["macro_f1"]),
            "macro_f1_std": _safe_std(sdf["macro_f1"]),
            "weighted_f1": _safe_mean(sdf["weighted_f1"]),
            "balanced_acc": _safe_mean(sdf["balanced_acc"]),
        },
        "endpoint_mae": endpoint_mae,
        "endpoint_bias": endpoint_bias,
        "f2_composite_normalized_error": f2_score,
        "f2_ref_mean_predictor_mae": used_ref,
        "per_subject_table": per_subj_rows,
    }


def compute_mean_predictor_mae(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true: np.ndarray,
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
) -> dict[str, float]:
    """Compute mean-predictor MAE on training-fold subjects only (for leak-free f2 scaling)."""
    df = pd.DataFrame(
        {"subject_id": subject_ids, "epoch_idx": epoch_idx, "y_true": y_true}
    ).sort_values(["subject_id", "epoch_idx"])
    rows = [
        compute_night_endpoints_single(grp["y_true"].to_numpy(dtype=np.int64), scheme=scheme, epoch_sec=epoch_sec)
        for _, grp in df.groupby("subject_id", sort=True)
    ]
    edf = pd.DataFrame(rows)
    out: dict[str, float] = {}
    for k in ("tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst", "n3_pct_tst"):
        if k not in edf.columns:
            continue
        vals = edf[k].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size >= 2:
            out[k] = float(np.mean(np.abs(vals - np.mean(vals))))
    return out
