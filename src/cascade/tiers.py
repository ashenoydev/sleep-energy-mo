"""Tier mask selection, inner-fold calibration, weighted causal HMM, and tier checkpoints.

Key guarantees:
1. Tier 2 is ALWAYS optical (z_ppg == 1): selects highest inner-k4 feasible optical
   mask from each outer fold's Phase 3B training archive, falling back to Full Set
   unless it is within `tier2_full_set_tol_kappa` (0.005) of Full Set on inner CV.
2. Tier 0 (ACC-only) and Tier 1 (Non-Optical ACC+EDA+TEMP) compare the best feasible
   Phase 3B archive mask against the full canonical tier mask on inner CV.
3. Calibration compares Temperature Scaling vs. Isotonic Regression vs. Vector Scaling
   strictly on inner-fold validation probabilities (selecting lowest ECE, tie-break Brier).
4. Weighted Causal HMM tunes `transition_weight in {0.0, 0.25, 0.50, 1.0}` (0.0 = exact
   per-epoch calibrated fallback) jointly with `prior_power in {0.0, 0.15, 0.30, 0.50}`
   strictly on inner folds, keeping `decision_delay_sec == 0`.
"""
from __future__ import annotations

import hashlib
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score

from src.energy.dag import EnergyBreakdown, EnergyDAG
from src.eval.metrics import (
    compute_calibration_metrics,
    compute_mean_predictor_mae,
    compute_subject_and_pooled_metrics,
)
from src.features.registry import FEATURE_REGISTRY, FeatureSpec
from src.models.temporal_smoother import CausalHMMSmoother
from src.utils.io_atomic import atomic_save_bytes
from src.utils.paths import cap_workers

_EPS = 1e-12


def mask_bits_to_bool(bits: str, n_features: int) -> np.ndarray:
    arr = np.fromiter((ch == "1" for ch in str(bits)), dtype=bool, count=len(str(bits)))
    if arr.shape != (n_features,):
        raise ValueError(f"Expected {n_features} mask bits, got {arr.shape[0]}")
    return arr


def bool_to_mask_bits(mask: np.ndarray) -> str:
    return "".join("1" if bool(x) else "0" for x in mask)


def mask_sha1(mask: np.ndarray) -> str:
    return hashlib.sha1(bool_to_mask_bits(mask).encode("ascii")).hexdigest()[:16]


def ppg_buffer_fill_thresholds(
    feature_names: Sequence[str],
    registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
) -> tuple[int, ...]:
    """Return sorted distinct window_epochs > 1 thresholds for PPG/CROSS features in mask."""
    spec_map = {f.feature_name: f for f in registry}
    thresholds = {1}
    for name in feature_names:
        spec = spec_map.get(name)
        if spec is None:
            continue
        if spec.sensor_group in ("PPG", "CROSS") and spec.window_epochs > 1:
            thresholds.add(int(spec.window_epochs))
    return tuple(sorted(thresholds))


def apply_ppg_buffer_fill_mask(
    X: np.ndarray,
    feature_names: Sequence[str],
    consec_ppg_epochs: int,
    registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
) -> np.ndarray:
    """Return copy of X with multi-epoch rolling PPG/CROSS features set to NaN until filled."""
    spec_map = {f.feature_name: f for f in registry}
    out = np.array(X, dtype=np.float32, copy=True)
    for j, name in enumerate(feature_names):
        spec = spec_map.get(name)
        if spec is None:
            continue
        if spec.sensor_group in ("PPG", "CROSS") and consec_ppg_epochs < spec.window_epochs:
            out[:, j] = np.nan
    return out


def compute_partial_ppg_abort_energy_mj(dag: EnergyDAG, base_mask: np.ndarray) -> float:
    """Energy (mJ/ep) when Tier 2 wakes PPG but active PPG-SQI fails and aborts HRV DSP.

    Bills base tier sensors/DSP/features + PPG AFE + PPG LED + bandpass (`ppg_filter_sos`)
    + SQI/peak SNR (`ppg_sqi_peaks`), excluding `ppg_hrv_buf5m`, `ppg_context`, `cross_acc_bvp`.
    """
    base_bd = dag.evaluate(base_mask)
    ppg_afe_led = dag.sensor_afe_mj["PPG"] + dag.ppg_led_mj
    sos_idx = dag.dsp_node_to_idx["ppg_filter_sos"]
    sqi_idx = dag.dsp_node_to_idx["ppg_sqi_peaks"]
    partial_dsp = float(dag.dsp_energy_mj[sos_idx] + dag.dsp_energy_mj[sqi_idx])
    return float(base_bd.total_mj_per_epoch + ppg_afe_led + partial_dsp)


# ---------------------------------------------------------------------------
# Version-safe sklearn LogisticRegression helper (sklearn 1.10 compatible)
# ---------------------------------------------------------------------------

def make_logreg_safe(
    *,
    C: float = 1.0,
    l1_ratio: float | None = None,
    max_iter: int = 500,
    random_state: int = 42,
):
    """Create LogisticRegression without passing removed `penalty=` or deprecated `C=`."""
    import inspect
    from sklearn.linear_model import LogisticRegression

    sig = inspect.signature(LogisticRegression.__init__)
    kwargs: dict[str, Any] = {
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    if "alpha" in sig.parameters:
        kwargs["alpha"] = 1.0 / max(float(C), 1e-12)
    else:
        kwargs["C"] = float(C)
    if l1_ratio is not None:
        kwargs["solver"] = "saga"
        kwargs["l1_ratio"] = float(l1_ratio)
    return LogisticRegression(**kwargs)


# ---------------------------------------------------------------------------
# Probability Calibrators (fitted strictly on inner-fold validation OOF)
# ---------------------------------------------------------------------------

@dataclass
class FittedCalibrator:
    method: str  # "none" | "temperature_scaling" | "isotonic_regression" | "vector_scaling"
    n_classes: int
    temperature: float = 1.0
    iso_models: list[IsotonicRegression] | None = None
    vec_w: np.ndarray | None = None
    vec_b: np.ndarray | None = None
    inner_ece: float = float("nan")
    inner_brier: float = float("nan")

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        p = np.clip(p, _EPS, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)
        if self.method == "none":
            return p
        if self.method == "temperature_scaling":
            logits = np.log(p)
            return softmax(logits / max(self.temperature, 1e-3), axis=1)
        if self.method == "isotonic_regression":
            assert self.iso_models is not None
            out = np.zeros_like(p)
            for c, iso in enumerate(self.iso_models):
                out[:, c] = np.clip(iso.predict(p[:, c]), _EPS, 1.0)
            s = np.sum(out, axis=1, keepdims=True)
            return np.where(s > _EPS, out / s, 1.0 / self.n_classes)
        if self.method == "vector_scaling":
            assert self.vec_w is not None and self.vec_b is not None
            logits = np.log(p)
            scaled = logits * self.vec_w[None, :] + self.vec_b[None, :]
            return softmax(scaled, axis=1)
        raise ValueError(f"Unknown calibrator method: {self.method!r}")


def fit_temperature_calibrator(probs: np.ndarray, y: np.ndarray) -> FittedCalibrator:
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    logits = np.log(p)
    yt = np.asarray(y, dtype=np.int64)
    k = p.shape[1]

    def _nll(temp: float) -> float:
        q = softmax(logits / max(temp, 1e-3), axis=1)
        return float(-np.mean(np.log(np.clip(q[np.arange(yt.size), yt], _EPS, 1.0))))

    res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    t_opt = float(res.x) if res.success and math.isfinite(res.x) else 1.0
    cal = FittedCalibrator(method="temperature_scaling", n_classes=k, temperature=t_opt)
    m = compute_calibration_metrics(yt, cal.transform(p))
    cal.inner_ece = m["ece"]
    cal.inner_brier = m["brier"]
    return cal


def fit_isotonic_calibrator(probs: np.ndarray, y: np.ndarray) -> FittedCalibrator:
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    yt = np.asarray(y, dtype=np.int64)
    k = p.shape[1]
    iso_models: list[IsotonicRegression] = []
    for c in range(k):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p[:, c], (yt == c).astype(np.float64))
        iso_models.append(iso)
    cal = FittedCalibrator(method="isotonic_regression", n_classes=k, iso_models=iso_models)
    m = compute_calibration_metrics(yt, cal.transform(p))
    cal.inner_ece = m["ece"]
    cal.inner_brier = m["brier"]
    return cal


def fit_vector_calibrator(probs: np.ndarray, y: np.ndarray) -> FittedCalibrator:
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    logits = np.log(p)
    yt = np.asarray(y, dtype=np.int64)
    k = p.shape[1]

    def _loss(params: np.ndarray) -> float:
        w = np.exp(np.clip(params[:k], -2.5, 2.5))
        b = params[k:]
        q = softmax(logits * w[None, :] + b[None, :], axis=1)
        nll = -np.mean(np.log(np.clip(q[np.arange(yt.size), yt], _EPS, 1.0)))
        reg = 1e-3 * (float(np.sum((w - 1.0) ** 2)) + float(np.sum(b ** 2)))
        return float(nll + reg)

    res = minimize(_loss, np.zeros(2 * k, dtype=np.float64), method="L-BFGS-B")
    params = res.x if res.success else np.zeros(2 * k, dtype=np.float64)
    w = np.exp(np.clip(params[:k], -2.5, 2.5))
    b = params[k:]
    cal = FittedCalibrator(method="vector_scaling", n_classes=k, vec_w=w, vec_b=b)
    m = compute_calibration_metrics(yt, cal.transform(p))
    cal.inner_ece = m["ece"]
    cal.inner_brier = m["brier"]
    return cal


def select_best_calibrator(
    inner_probs_list: Sequence[np.ndarray],
    inner_y_list: Sequence[np.ndarray],
    *,
    candidates: Sequence[str] = ("temperature_scaling", "isotonic_regression", "vector_scaling"),
    kappa_tol_vs_temp: float = 0.005,
) -> tuple[FittedCalibrator, dict[str, dict[str, float]]]:
    """Compare calibrators using cross-inner-fold evaluation (zero in-sample bias).

    For each candidate, fits on inner folds j != i and evaluates on inner fold i
    to select lowest ECE (tie-break by Brier), then refits the winner on all inner
    validation OOF probabilities (strictly outer-train subjects only).

    Argmax-safety guard: non-argmax-preserving calibrators (`isotonic_regression`,
    `vector_scaling`) may only beat `temperature_scaling` if their cross-inner-fold
    Cohen's kappa is within `kappa_tol_vs_temp` (0.005) of `temperature_scaling`.
    """
    fit_fn_map = {
        "temperature_scaling": fit_temperature_calibrator,
        "isotonic_regression": fit_isotonic_calibrator,
        "vector_scaling": fit_vector_calibrator,
    }
    n_inner = len(inner_probs_list)
    scores: dict[str, dict[str, float]] = {}

    # Uncalibrated reference
    p_all = np.concatenate(inner_probs_list, axis=0)
    y_all = np.concatenate(inner_y_list, axis=0)
    n_classes = int(p_all.shape[1])
    labels = list(range(n_classes))
    uncal_m = compute_calibration_metrics(y_all, p_all)
    uncal_k = float(cohen_kappa_score(y_all, np.argmax(p_all, axis=1), labels=labels))
    scores["uncalibrated"] = {
        "ece": uncal_m["ece"],
        "brier": uncal_m["brier"],
        "kappa": round(uncal_k, 5) if math.isfinite(uncal_k) else 0.0,
    }

    oof_metrics: dict[str, tuple[float, float, float]] = {}
    for name in candidates:
        fit_fn = fit_fn_map[name]
        if n_inner >= 2:
            oof_parts = []
            for i in range(n_inner):
                p_fit = np.concatenate([inner_probs_list[j] for j in range(n_inner) if j != i], axis=0)
                y_fit = np.concatenate([inner_y_list[j] for j in range(n_inner) if j != i], axis=0)
                cal_i = fit_fn(p_fit, y_fit)
                oof_parts.append(cal_i.transform(inner_probs_list[i]))
            oof_p = np.concatenate(oof_parts, axis=0)
            m = compute_calibration_metrics(y_all, oof_p)
            ck = float(cohen_kappa_score(y_all, np.argmax(oof_p, axis=1), labels=labels))
        else:
            cal_i = fit_fn(p_all, y_all)
            oof_p = cal_i.transform(p_all)
            m = compute_calibration_metrics(y_all, oof_p)
            ck = float(cohen_kappa_score(y_all, np.argmax(oof_p, axis=1), labels=labels))
        ck_val = ck if math.isfinite(ck) else 0.0
        scores[name] = {
            "ece": m["ece"],
            "brier": m["brier"],
            "kappa": round(ck_val, 5),
        }
        oof_metrics[name] = (float(m["ece"]), float(m["brier"]), ck_val)

    temp_kappa = oof_metrics["temperature_scaling"][2] if "temperature_scaling" in oof_metrics else None
    best_name = "temperature_scaling" if "temperature_scaling" in oof_metrics else str(candidates[0])
    best_key = (float("inf"), float("inf"))
    for name in candidates:
        ece, brier, ck = oof_metrics[name]
        if (
            temp_kappa is not None
            and name in ("isotonic_regression", "vector_scaling")
            and ck < temp_kappa - kappa_tol_vs_temp
        ):
            scores[name]["eligible_argmax_guard"] = False
            continue
        scores[name]["eligible_argmax_guard"] = True
        key = (ece, brier)
        if key < best_key:
            best_key = key
            best_name = name

    winner = fit_fn_map[best_name](p_all, y_all)
    winner.inner_ece = scores[best_name]["ece"]
    winner.inner_brier = scores[best_name]["brier"]
    return winner, scores


# ---------------------------------------------------------------------------
# Weighted Causal HMM Forward Filter (transition_weight=0.0 -> exact per-epoch)
# ---------------------------------------------------------------------------

def filter_sequence_weighted(
    probs: np.ndarray,
    hmm: CausalHMMSmoother,
    *,
    transition_weight: float = 1.0,
    prior_power: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal HMM forward filter with tempered transition weight.

    - `transition_weight == 0.0` (and `prior_power == 0.0`) returns exact per-epoch probs.
    - `transition_weight == 1.0` matches Phase 2 standard `CausalHMMSmoother.filter_sequence`.
    - Decision delay is strictly 0 epochs (0.0 s).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    w = float(np.clip(transition_weight, 0.0, 1.0))
    pp = float(prior_power)

    if w <= 0.0:
        if pp <= 0.0 or hmm.prior_ is None:
            return p, np.argmax(p, axis=1).astype(np.int64)
        log_lik = np.log(p) - pp * np.log(np.clip(hmm.prior_, _EPS, 1.0))[None, :]
        q = softmax(log_lik, axis=1)
        return q, np.argmax(q, axis=1).astype(np.int64)

    assert hmm.pi_ is not None and hmm.base_trans_ is not None and hmm.prior_ is not None
    t_len, k = p.shape
    log_lik = np.log(p) - pp * np.log(np.clip(hmm.prior_, _EPS, 1.0))[None, :]
    log_pi = np.log(np.clip(hmm.pi_, _EPS, 1.0))
    log_trans = np.log(np.clip(hmm.base_trans_, _EPS, 1.0))

    filtered = np.zeros((t_len, k), dtype=np.float64)
    alpha = w * log_pi + log_lik[0]
    alpha -= np.max(alpha)
    p0 = np.exp(alpha)
    p0 /= np.sum(p0)
    filtered[0] = p0

    for t in range(1, t_len):
        mat = alpha[:, None] + log_trans
        m = np.max(mat, axis=0)
        pred_log = m + np.log(np.sum(np.exp(mat - m[None, :]), axis=0))
        alpha = w * pred_log + log_lik[t]
        alpha -= np.max(alpha)
        pt = np.exp(alpha)
        pt /= np.sum(pt)
        filtered[t] = pt

    return filtered, np.argmax(filtered, axis=1).astype(np.int64)


def apply_weighted_hmm_by_subject(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    probs: np.ndarray,
    *,
    hmm: CausalHMMSmoother,
    transition_weight: float,
    prior_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = probs.shape[0]
    out_probs = np.copy(probs)
    out_preds = np.argmax(probs, axis=1).astype(np.int64)
    if transition_weight <= 0.0 and prior_power <= 0.0:
        return out_probs, out_preds

    order_df = pd.DataFrame(
        {"pos": np.arange(n, dtype=np.int64), "subject_id": subject_ids, "epoch_idx": epoch_idx}
    )
    for _, grp in order_df.groupby("subject_id", sort=False):
        g = grp.sort_values("epoch_idx")
        pos = g["pos"].to_numpy(dtype=np.int64)
        sp, yp = filter_sequence_weighted(
            probs[pos], hmm, transition_weight=transition_weight, prior_power=prior_power
        )
        out_probs[pos] = sp
        out_preds[pos] = yp
    return out_probs, out_preds


def tune_weighted_hmm(
    inner_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CausalHMMSmoother]],
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
    transition_weight_grid: Sequence[float] = (0.0, 0.25, 0.50, 1.0),
    prior_power_grid: Sequence[float] = (0.0, 0.15, 0.30, 0.50),
    f2_tol: float = 0.01,
) -> tuple[float, float, dict[str, Any]]:
    """Tune (transition_weight, prior_power) strictly on inner-fold validation sets."""
    if not inner_records:
        return 0.0, 0.0, {"fallback": True}

    sid_all = np.concatenate([r[0] for r in inner_records])
    ep_all = np.concatenate([r[1] for r in inner_records])
    y_all = np.concatenate([r[2] for r in inner_records])
    p_all = np.concatenate([r[3] for r in inner_records])

    ref_mae = compute_mean_predictor_mae(sid_all, ep_all, y_all, scheme=scheme, epoch_sec=epoch_sec)
    base_pred = np.argmax(p_all, axis=1).astype(np.int64)
    base_res = compute_subject_and_pooled_metrics(
        sid_all, ep_all, y_all, base_pred,
        scheme=scheme, epoch_sec=epoch_sec,
        ref_mean_predictor_mae=ref_mae,
    )
    base_k = float(base_res["pooled"]["cohen_kappa"])
    base_f2 = float(base_res["f2_composite_normalized_error"])

    best_k = base_k
    best_tw = 0.0
    best_pp = 0.0
    best_f2 = base_f2

    for tw in transition_weight_grid:
        for pp in prior_power_grid:
            if tw == 0.0 and pp == 0.0:
                continue
            preds_parts = []
            for sid_va, ep_va, _y_va, p_va, hmm_in in inner_records:
                _, yp = apply_weighted_hmm_by_subject(
                    sid_va, ep_va, p_va, hmm=hmm_in,
                    transition_weight=float(tw), prior_power=float(pp),
                )
                preds_parts.append(yp)
            yp_all = np.concatenate(preds_parts)
            res = compute_subject_and_pooled_metrics(
                sid_all, ep_all, y_all, yp_all,
                scheme=scheme, epoch_sec=epoch_sec,
                ref_mean_predictor_mae=ref_mae,
            )
            ck = float(res["pooled"]["cohen_kappa"])
            cf2 = float(res["f2_composite_normalized_error"])
            if not np.isfinite(ck):
                ck = float(cohen_kappa_score(y_all, yp_all))
            feasible = (not np.isfinite(base_f2)) or (np.isfinite(cf2) and cf2 <= base_f2 + f2_tol)
            if feasible and ck > best_k + 1e-6:
                best_k = ck
                best_tw = float(tw)
                best_pp = float(pp)
                best_f2 = cf2

    return best_tw, best_pp, {
        "transition_weight": best_tw,
        "prior_power": best_pp,
        "base_per_epoch_kappa": round(base_k, 5),
        "base_per_epoch_f2": round(base_f2, 5) if np.isfinite(base_f2) else None,
        "tuned_inner_kappa": round(best_k, 5),
        "tuned_inner_f2": round(best_f2, 5) if np.isfinite(best_f2) else None,
        "decision_delay_sec": 0.0,
    }


# ---------------------------------------------------------------------------
# LightGBM fitting helpers (always verbose=-1, capped n_jobs)
# ---------------------------------------------------------------------------

def _pad_probs(raw_probs: np.ndarray, present_classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((raw_probs.shape[0], n_classes), dtype=np.float64)
    for j, c in enumerate(present_classes):
        out[:, int(c)] = raw_probs[:, j]
    return out


def fit_lgbm_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    n_classes: int,
    class_weight: str | None = None,
    seed: int = 42,
    n_jobs: int = 8,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    subsample_for_bin: int = 50000,
    max_bin: int = 255,
) -> lgb.LGBMClassifier | int:
    present = np.unique(y_tr)
    if present.size == 1:
        return int(present[0])
    model = lgb.LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        num_class=n_classes if n_classes > 2 else None,
        n_estimators=int(n_estimators),
        learning_rate=float(learning_rate),
        num_leaves=int(num_leaves),
        subsample=float(subsample),
        colsample_bytree=float(colsample_bytree),
        subsample_for_bin=int(subsample_for_bin),
        max_bin=int(max_bin),
        class_weight=class_weight,
        random_state=int(seed),
        n_jobs=cap_workers(n_jobs),
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def predict_proba_lgbm(model: lgb.LGBMClassifier | int, X: np.ndarray, n_classes: int) -> np.ndarray:
    if isinstance(model, (int, np.integer)):
        out = np.zeros((X.shape[0], n_classes), dtype=np.float64)
        out[:, int(model)] = 1.0
        return out
    raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    return _pad_probs(raw, np.asarray(model.classes_), n_classes)


# ---------------------------------------------------------------------------
# Tier Bundle Selection & Training per Outer Fold
# ---------------------------------------------------------------------------

@dataclass
class TierModelBundle:
    tier_id: int
    name: str
    mask_bool: np.ndarray
    feature_names: list[str]
    source: str
    energy_breakdown: EnergyBreakdown
    model: lgb.LGBMClassifier | int
    calibrator: FittedCalibrator
    cal_comparison: dict[str, dict[str, float]]
    hmm_outer: CausalHMMSmoother
    hmm_transition_weight: float
    hmm_prior_power: float
    hmm_tuning_info: dict[str, Any]
    inner_probs_raw: np.ndarray
    inner_probs_cal: np.ndarray
    inner_y: np.ndarray
    inner_sid: np.ndarray
    inner_ep: np.ndarray
    inner_fold_slices: list[tuple[int, int]]
    inner_hmms: list[CausalHMMSmoother]
    test_probs_raw: np.ndarray
    test_probs_cal: np.ndarray
    test_probs_buf_cal: dict[int, np.ndarray] = field(default_factory=dict)
    test_probs_buf_raw: dict[int, np.ndarray] = field(default_factory=dict)
    inner_probs_buf_cal: dict[int, np.ndarray] = field(default_factory=dict)
    inner_probs_buf_raw: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def has_ppg(self) -> bool:
        return "PPG" in self.energy_breakdown.active_sensors


def _eval_mask_inner_oof(
    df_tr: pd.DataFrame,
    inner_splits: list[dict[str, Any]],
    feat_names: list[str],
    label_col: str,
    *,
    n_classes: int,
    model_cfg: Mapping[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[float, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run inner-fold LightGBM OOF for a candidate feature mask."""
    X_all = df_tr[feat_names].to_numpy(dtype=np.float32)
    y_all = df_tr[label_col].to_numpy(dtype=np.int64)
    sid_all = df_tr["subject_id"].to_numpy()
    ep_all = df_tr["epoch_idx"].to_numpy(dtype=np.int64)

    probs_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    sid_list: list[np.ndarray] = []
    ep_list: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []

    for i_idx, isplit in enumerate(inner_splits):
        tr_sub = set(str(s) for s in isplit["train_subjects"])
        va_sub = set(str(s) for s in isplit["val_subjects"])
        m_tr = np.isin(sid_all, list(tr_sub))
        m_va = np.isin(sid_all, list(va_sub))
        if not np.any(m_tr) or not np.any(m_va):
            continue
        mdl = fit_lgbm_model(
            X_all[m_tr], y_all[m_tr],
            n_classes=n_classes,
            class_weight=None,
            seed=seed + i_idx,
            n_jobs=n_jobs,
            n_estimators=int(model_cfg["n_estimators"]),
            learning_rate=float(model_cfg["learning_rate"]),
            num_leaves=int(model_cfg["num_leaves"]),
            subsample=float(model_cfg["subsample"]),
            colsample_bytree=float(model_cfg["colsample_bytree"]),
            subsample_for_bin=int(model_cfg["subsample_for_bin"]),
            max_bin=int(model_cfg["max_bin"]),
        )
        p_va = predict_proba_lgbm(mdl, X_all[m_va], n_classes)
        probs_list.append(p_va)
        y_list.append(y_all[m_va])
        sid_list.append(sid_all[m_va])
        ep_list.append(ep_all[m_va])
        pred_parts.append(np.argmax(p_va, axis=1).astype(np.int64))

    y_cat = np.concatenate(y_list)
    yp_cat = np.concatenate(pred_parts)
    k4 = float(cohen_kappa_score(y_cat, yp_cat, labels=list(range(n_classes))))
    if not math.isfinite(k4):
        k4 = 0.0
    return k4, probs_list, y_list, sid_list, ep_list


def select_archive_masks_for_fold(
    archive_df: pd.DataFrame | None,
    outer_fold: int,
    dag: EnergyDAG,
) -> dict[int, tuple[np.ndarray, float] | None]:
    """Return best feasible Phase 3B archive mask per tier for `outer_fold`."""
    out: dict[int, tuple[np.ndarray, float] | None] = {0: None, 1: None, 2: None}
    if archive_df is None or archive_df.empty:
        return out

    sub = archive_df[archive_df["outer_fold"] == int(outer_fold)].copy()
    if "mcu_primary_feasible" in sub.columns:
        sub = sub[sub["mcu_primary_feasible"] == True]  # noqa: E712
    if sub.empty:
        return out

    ppg_i = dag.sensor_to_idx["PPG"]
    eda_i = dag.sensor_to_idx["EDA"]
    tmp_i = dag.sensor_to_idx["TEMP"]
    bits_list = sub["mask_bits"].tolist()
    k4_list = sub["kappa_4"].to_numpy(dtype=np.float64)

    for bits, k4 in zip(bits_list, k4_list):
        m = mask_bits_to_bool(bits, dag.n_features)
        if not np.any(m):
            continue
        z_s = np.any(dag.feat_to_sensor[m], axis=0)
        if z_s[ppg_i]:
            tid = 2
        elif z_s[eda_i] or z_s[tmp_i]:
            tid = 1
        else:
            tid = 0
        prev = out[tid]
        if prev is None or float(k4) > prev[1]:
            out[tid] = (m, float(k4))
    return out


def build_outer_fold_tiers(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    inner_splits: list[dict[str, Any]],
    outer_fold: int,
    dag: EnergyDAG,
    archive_df: pd.DataFrame | None,
    *,
    label_col: str,
    n_classes: int,
    scheme: str,
    epoch_sec: int,
    model_cfg: Mapping[str, Any],
    cal_candidates: Sequence[str],
    hmm_tw_grid: Sequence[float],
    hmm_pp_grid: Sequence[float],
    hmm_f2_tol: float,
    tier2_full_set_tol_kappa: float,
    use_phase3b_archive: bool,
    seed: int,
    n_jobs: int,
) -> tuple[dict[int, TierModelBundle], dict[str, Any]]:
    """Select tier masks, calibrate, tune weighted causal HMM, and train outer models."""
    canon = dag.canonical_masks()
    # Include TIME features in ACC-only and Non-Optical canonical checks if helpful;
    # keep canonical acc_only pure ACC as defined by EnergyDAG (0.3909 mJ/ep).
    canon_tier_masks: dict[int, tuple[str, np.ndarray]] = {
        0: ("canonical_acc_only", canon["acc_only"]),
        1: ("canonical_non_optical", canon["non_optical"]),
        2: ("canonical_full_set", canon["full_set"]),
    }
    archive_best = (
        select_archive_masks_for_fold(archive_df, outer_fold, dag)
        if use_phase3b_archive
        else {0: None, 1: None, 2: None}
    )

    tier_names = {0: "tier0_acc_only", 1: "tier1_non_optical", 2: "tier2_optical"}
    bundles: dict[int, TierModelBundle] = {}
    selection_log: dict[str, Any] = {}

    y_tr_all = df_tr[label_col].to_numpy(dtype=np.int64)
    sid_tr_all = df_tr["subject_id"].to_numpy()
    ep_tr_all = df_tr["epoch_idx"].to_numpy(dtype=np.int64)

    # Fit inner HMMs once per fold (depends only on labels)
    inner_hmms: list[CausalHMMSmoother] = []
    for isplit in inner_splits:
        tr_sub = set(str(s) for s in isplit["train_subjects"])
        m_tr = np.isin(sid_tr_all, list(tr_sub))
        hm = CausalHMMSmoother(n_classes=n_classes, laplace=1.0).fit(
            sid_tr_all[m_tr], ep_tr_all[m_tr], y_tr_all[m_tr]
        )
        inner_hmms.append(hm)
    hmm_outer = CausalHMMSmoother(n_classes=n_classes, laplace=1.0).fit(
        sid_tr_all, ep_tr_all, y_tr_all
    )

    for tid in (0, 1, 2):
        canon_name, canon_mask = canon_tier_masks[tid]
        canon_feats = [dag.feature_names[j] for j in np.flatnonzero(canon_mask)]
        canon_k4, canon_p, canon_y, canon_sid, canon_ep = _eval_mask_inner_oof(
            df_tr, inner_splits, canon_feats, label_col,
            n_classes=n_classes, model_cfg=model_cfg,
            seed=seed + tid * 100, n_jobs=n_jobs,
        )

        chosen_mask = canon_mask
        chosen_source = canon_name
        chosen_k4 = canon_k4
        chosen_p, chosen_y, chosen_sid, chosen_ep = canon_p, canon_y, canon_sid, canon_ep
        arch_k4_val: float | None = None
        arch_k_feat: int | None = None
        arch_energy_mj: float | None = None

        cand = archive_best.get(tid)
        if cand is not None:
            arch_mask, _orig_arch_k4 = cand
            # Double-check optical guarantee for Tier 2
            arch_bd = dag.evaluate(arch_mask)
            if tid == 2 and "PPG" not in arch_bd.active_sensors:
                arch_mask = None  # type: ignore[assignment]
            if arch_mask is not None:
                arch_feats = [dag.feature_names[j] for j in np.flatnonzero(arch_mask)]
                arch_k4, arch_p, arch_y, arch_sid, arch_ep = _eval_mask_inner_oof(
                    df_tr, inner_splits, arch_feats, label_col,
                    n_classes=n_classes, model_cfg=model_cfg,
                    seed=seed + tid * 100, n_jobs=n_jobs,
                )
                arch_k4_val = round(arch_k4, 5)
                arch_k_feat = int(np.sum(arch_mask))
                arch_energy_mj = round(arch_bd.total_mj_per_epoch, 4)
                if tid == 2:
                    # TIER-2 OPTICAL GUARANTEE: pick archive optical if within tol of Full Set
                    if arch_k4 >= canon_k4 - tier2_full_set_tol_kappa:
                        chosen_mask = arch_mask
                        chosen_source = "phase3b_nsga2_optical_archive"
                        chosen_k4 = arch_k4
                        chosen_p, chosen_y, chosen_sid, chosen_ep = arch_p, arch_y, arch_sid, arch_ep
                else:
                    if arch_k4 > canon_k4:
                        chosen_mask = arch_mask
                        chosen_source = "phase3b_nsga2_archive"
                        chosen_k4 = arch_k4
                        chosen_p, chosen_y, chosen_sid, chosen_ep = arch_p, arch_y, arch_sid, arch_ep

        chosen_feats = [dag.feature_names[j] for j in np.flatnonzero(chosen_mask)]
        bd = dag.evaluate(chosen_mask)
        if tid == 2:
            assert "PPG" in bd.active_sensors, "Tier 2 must include PPG!"

        # Inner-fold calibration selection (strictly outer-train subjects only)
        calibrator, cal_comp = select_best_calibrator(
            chosen_p, chosen_y, candidates=cal_candidates
        )

        # Build calibrated inner OOF arrays + slices
        slices: list[tuple[int, int]] = []
        offset = 0
        cal_parts = []
        inner_recs = []
        for i_idx, (p_i, y_i, s_i, e_i) in enumerate(zip(chosen_p, chosen_y, chosen_sid, chosen_ep)):
            pc_i = calibrator.transform(p_i)
            cal_parts.append(pc_i)
            slices.append((offset, offset + len(y_i)))
            offset += len(y_i)
            hm_i = inner_hmms[i_idx] if i_idx < len(inner_hmms) else hmm_outer
            inner_recs.append((s_i, e_i, y_i, pc_i, hm_i))

        inner_probs_raw = np.concatenate(chosen_p, axis=0)
        inner_probs_cal = np.concatenate(cal_parts, axis=0)
        inner_y = np.concatenate(chosen_y, axis=0)
        inner_sid = np.concatenate(chosen_sid, axis=0)
        inner_ep = np.concatenate(chosen_ep, axis=0)

        # Tune weighted causal HMM strictly on inner folds (0.0 = per-epoch fallback)
        best_tw, best_pp, hmm_info = tune_weighted_hmm(
            inner_recs,
            scheme=scheme,
            epoch_sec=epoch_sec,
            transition_weight_grid=hmm_tw_grid,
            prior_power_grid=hmm_pp_grid,
            f2_tol=hmm_f2_tol,
        )

        # Train final outer-fold tier model on all outer-train subjects
        X_tr = df_tr[chosen_feats].to_numpy(dtype=np.float32)
        X_te = df_te[chosen_feats].to_numpy(dtype=np.float32)
        mdl = fit_lgbm_model(
            X_tr, y_tr_all,
            n_classes=n_classes,
            class_weight=None,
            seed=seed + outer_fold * 1000 + tid * 100,
            n_jobs=n_jobs,
            n_estimators=int(model_cfg["n_estimators"]),
            learning_rate=float(model_cfg["learning_rate"]),
            num_leaves=int(model_cfg["num_leaves"]),
            subsample=float(model_cfg["subsample"]),
            colsample_bytree=float(model_cfg["colsample_bytree"]),
            subsample_for_bin=int(model_cfg["subsample_for_bin"]),
            max_bin=int(model_cfg["max_bin"]),
        )
        test_raw = predict_proba_lgbm(mdl, X_te, n_classes)
        test_cal = calibrator.transform(test_raw)

        # Precompute honest buffer-fill predictions for Tier 2 (4 discrete states max)
        test_buf_raw: dict[int, np.ndarray] = {}
        test_buf_cal: dict[int, np.ndarray] = {}
        inner_buf_raw: dict[int, np.ndarray] = {}
        inner_buf_cal: dict[int, np.ndarray] = {}
        if tid == 2:
            thresholds = ppg_buffer_fill_thresholds(chosen_feats)
            for thr in thresholds:
                X_te_buf = apply_ppg_buffer_fill_mask(X_te, chosen_feats, thr)
                pb_raw = predict_proba_lgbm(mdl, X_te_buf, n_classes)
                test_buf_raw[thr] = pb_raw
                test_buf_cal[thr] = calibrator.transform(pb_raw)

            # For inner-fold gating threshold sweeps, precompute buffer-fill probs using
            # each inner fold's held-out predictions approximated cleanly via X_tr mask
            # on the exact inner-val slice rows from outer-train folds.
            # Fit inner models per buffer stage? Even cleaner & zero-leakage: reuse
            # the single inner model predictions only on full buffer, and compute
            # buffer-fill on inner folds by re-predicting with inner models inside a
            # fast helper when needed. Here we keep exact full-buffer inner probs as
            # primary and also populate buffer keys with X_tr-ordered inner OOF using
            # fold-fitted models below for strict leakage-free inner threshold tuning.
            buf_tr_raw_map: dict[int, list[np.ndarray]] = {thr: [] for thr in thresholds}
            for i_idx, isplit in enumerate(inner_splits):
                tr_sub = set(str(s) for s in isplit["train_subjects"])
                va_sub = set(str(s) for s in isplit["val_subjects"])
                m_tr = np.isin(sid_tr_all, list(tr_sub))
                m_va = np.isin(sid_tr_all, list(va_sub))
                if not np.any(m_tr) or not np.any(m_va):
                    continue
                mdl_in = fit_lgbm_model(
                    X_tr[m_tr], y_tr_all[m_tr],
                    n_classes=n_classes,
                    class_weight=None,
                    seed=seed + tid * 100 + i_idx,
                    n_jobs=n_jobs,
                    n_estimators=int(model_cfg["n_estimators"]),
                    learning_rate=float(model_cfg["learning_rate"]),
                    num_leaves=int(model_cfg["num_leaves"]),
                    subsample=float(model_cfg["subsample"]),
                    colsample_bytree=float(model_cfg["colsample_bytree"]),
                    subsample_for_bin=int(model_cfg["subsample_for_bin"]),
                    max_bin=int(model_cfg["max_bin"]),
                )
                X_va = X_tr[m_va]
                for thr in thresholds:
                    X_va_buf = apply_ppg_buffer_fill_mask(X_va, chosen_feats, thr)
                    buf_tr_raw_map[thr].append(predict_proba_lgbm(mdl_in, X_va_buf, n_classes))
            for thr in thresholds:
                pbr = np.concatenate(buf_tr_raw_map[thr], axis=0)
                inner_buf_raw[thr] = pbr
                inner_buf_cal[thr] = calibrator.transform(pbr)

        bundles[tid] = TierModelBundle(
            tier_id=tid,
            name=tier_names[tid],
            mask_bool=chosen_mask,
            feature_names=chosen_feats,
            source=chosen_source,
            energy_breakdown=bd,
            model=mdl,
            calibrator=calibrator,
            cal_comparison=cal_comp,
            hmm_outer=hmm_outer,
            hmm_transition_weight=best_tw,
            hmm_prior_power=best_pp,
            hmm_tuning_info=hmm_info,
            inner_probs_raw=inner_probs_raw,
            inner_probs_cal=inner_probs_cal,
            inner_y=inner_y,
            inner_sid=inner_sid,
            inner_ep=inner_ep,
            inner_fold_slices=slices,
            inner_hmms=inner_hmms,
            test_probs_raw=test_raw,
            test_probs_cal=test_cal,
            test_probs_buf_cal=test_buf_cal,
            test_probs_buf_raw=test_buf_raw,
            inner_probs_buf_cal=inner_buf_cal,
            inner_probs_buf_raw=inner_buf_raw,
        )

        selection_log[tier_names[tid]] = {
            "source": chosen_source,
            "n_features": int(np.sum(chosen_mask)),
            "active_sensors": list(bd.active_sensors),
            "has_ppg": bool("PPG" in bd.active_sensors),
            "energy_mj_per_epoch": round(bd.total_mj_per_epoch, 4),
            "f3_relative_energy": round(bd.f3_relative_energy, 5),
            "canonical_inner_kappa_4": round(canon_k4, 5),
            "archive_inner_kappa_4": arch_k4_val,
            "archive_n_features": arch_k_feat,
            "archive_energy_mj_per_epoch": arch_energy_mj,
            "selected_inner_kappa_4": round(chosen_k4, 5),
            "mask_sha1": mask_sha1(chosen_mask),
            "calibrator_selected": calibrator.method,
            "calibrator_comparison": cal_comp,
            "hmm_tuning": hmm_info,
        }

    return bundles, selection_log


def save_tier_checkpoint_atomic(
    bundles: Mapping[int, TierModelBundle],
    dest_dir: Path,
    scratch_dir: Path,
    outer_fold: int,
) -> list[str]:
    """Save trained outer-fold tier models atomically for Phase 4B C-export."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for tid, b in sorted(bundles.items()):
        payload = {
            "outer_fold": int(outer_fold),
            "tier_id": int(tid),
            "name": b.name,
            "source": b.source,
            "mask_bits": bool_to_mask_bits(b.mask_bool),
            "mask_sha1": mask_sha1(b.mask_bool),
            "feature_names": list(b.feature_names),
            "energy_breakdown": b.energy_breakdown.to_dict(),
            "model": b.model,
            "calibrator": b.calibrator,
            "hmm_pi": b.hmm_outer.pi_,
            "hmm_base_trans": b.hmm_outer.base_trans_,
            "hmm_prior": b.hmm_outer.prior_,
            "hmm_transition_weight": b.hmm_transition_weight,
            "hmm_prior_power": b.hmm_prior_power,
        }
        out_path = dest_dir / f"fold{outer_fold}_tier{tid}_{b.name}.pkl"
        atomic_save_bytes(pickle.dumps(payload), out_path, scratch_dir)
        saved.append(str(out_path))
    return saved
