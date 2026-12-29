"""Leak-free subject-grouped tabular baselines and calibration for Phase 2.

Evaluates on frozen nested CV splits (`OUTPUT_DIR/splits/dreamt_cv_splits.json`):
- A0: Majority class + ACC activity heuristic (threshold fitted on train fold only)
- A1: Single-sensor LightGBM (ACC, PPG, EDA, TEMP)
- A2: ACC + PPG LightGBM
- A3: Non-Optical (ACC + EDA + TEMP) LightGBM
- A4: Full features — LightGBM balanced vs. unweighted natural priors vs.
      inner-fold temperature-scaled calibrated LightGBM, plus RF, XGBoost, LogReg
      (median imputation + scaling fitted strictly inside train fold only)
- Ablation: WITH vs. WITHOUT time features (`time_since_start_min`, `night_block_id`)
- Temporal smoothers: per_epoch, causal_hmm_forward, causal_hmm_viterbi,
  noncausal_centered_5ep (with exact decision_delay_epochs & decision_delay_sec).
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.audit.label_maps import get_class_names
from src.eval.metrics import (
    compute_mean_predictor_mae,
    compute_subject_and_pooled_metrics,
)
from src.features.registry import all_feature_names, features_by_groups
from src.models.temporal_smoother import (
    CausalHMMSmoother,
    apply_smoother_by_subject,
    get_decision_delay,
    tune_hmm_prior_power,
)
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers

LOGGER = logging.getLogger(__name__)
_EPS = 1e-12


def _nll_temperature(temp: float, logits: np.ndarray, y: np.ndarray) -> float:
    scaled = logits / max(temp, 1e-3)
    p = softmax(scaled, axis=1)
    p_true = np.clip(p[np.arange(y.size), y], _EPS, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature_scaling(probs: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on inner-fold validation probs via NLL minimization."""
    logits = np.log(np.clip(probs, _EPS, 1.0))
    res = minimize_scalar(
        _nll_temperature,
        bounds=(0.25, 5.0),
        method="bounded",
        args=(logits, y),
    )
    return float(res.x) if res.success and math.isfinite(res.x) else 1.0


def apply_temperature_scaling(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs, _EPS, 1.0))
    return softmax(logits / max(temp, 1e-3), axis=1)


def _pad_probs(raw_probs: np.ndarray, present_classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((raw_probs.shape[0], n_classes), dtype=np.float64)
    for j, c in enumerate(present_classes):
        out[:, int(c)] = raw_probs[:, j]
    return out


def _fit_predict_proba_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    n_classes: int,
    class_weight: str | None,
    seed: int,
    n_jobs: int,
    n_estimators: int = 200,
) -> np.ndarray:
    present = np.unique(y_tr)
    if present.size == 1:
        out = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)
        out[:, int(present[0])] = 1.0
        return out
    model = lgb.LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        num_class=n_classes if n_classes > 2 else None,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    raw = np.asarray(model.predict_proba(X_te), dtype=np.float64)
    return _pad_probs(raw, np.asarray(model.classes_), n_classes)


def _fit_predict_proba_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    n_classes: int,
    seed: int,
    n_jobs: int,
    n_estimators: int = 200,
) -> np.ndarray:
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=16,
                    min_samples_leaf=5,
                    random_state=seed,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr)
    clf = pipe.named_steps["clf"]
    raw = np.asarray(pipe.predict_proba(X_te), dtype=np.float64)
    return _pad_probs(raw, np.asarray(clf.classes_), n_classes)


def _fit_predict_proba_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    n_classes: int,
    seed: int,
    n_jobs: int,
    n_estimators: int = 200,
) -> np.ndarray:
    present = np.unique(y_tr)
    if present.size == 1:
        out = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)
        out[:, int(present[0])] = 1.0
        return out
    # Map present classes densely to handle rare missing classes in tiny smoke folds.
    cls_to_dense = {int(c): i for i, c in enumerate(present)}
    y_dense = np.asarray([cls_to_dense[int(v)] for v in y_tr], dtype=np.int64)
    clf = xgb.XGBClassifier(
        objective="multi:softprob" if present.size > 2 else "binary:logistic",
        num_class=int(present.size) if present.size > 2 else None,
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
        eval_metric="mlogloss" if present.size > 2 else "logloss",
        verbosity=0,
    )
    clf.fit(X_tr, y_dense)
    raw = np.asarray(clf.predict_proba(X_te), dtype=np.float64)
    if raw.ndim == 1:
        raw = np.column_stack([1.0 - raw, raw])
    return _pad_probs(raw, present, n_classes)


def _fit_predict_proba_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    n_classes: int,
    seed: int,
) -> np.ndarray:
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr)
    clf = pipe.named_steps["clf"]
    raw = np.asarray(pipe.predict_proba(X_te), dtype=np.float64)
    return _pad_probs(raw, np.asarray(clf.classes_), n_classes)


def _fit_predict_proba_acc_heuristic(
    act_tr: np.ndarray,
    y_tr: np.ndarray,
    act_te: np.ndarray,
    *,
    n_classes: int,
) -> np.ndarray:
    """Simple ACC activity threshold heuristic fitted on train fold only (Wake=0 vs Light/NREM=1)."""
    finite_mask = np.isfinite(act_tr)
    if not np.any(finite_mask):
        thr = 10.0
    else:
        # Quantile matching the training-fold sleep fraction
        sleep_frac = float(np.mean(y_tr != 0))
        thr = float(np.quantile(act_tr[finite_mask], np.clip(sleep_frac, 0.05, 0.95)))
    is_wake = np.where(np.isfinite(act_te), act_te > thr, False)
    out = np.full((act_te.size, n_classes), 0.01 / max(1, n_classes - 1), dtype=np.float64)
    for i in range(act_te.size):
        out[i] = 0.01 / max(1, n_classes - 1)
        if is_wake[i]:
            out[i, 0] = 0.99
        else:
            out[i, 1] = 0.99
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def _load_or_make_splits(
    subjects: list[str],
    splits_path: Path | None,
    *,
    smoke_test: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """Load frozen outer/inner splits JSON or build a tiny smoke-test subject split."""
    if not smoke_test and splits_path is not None and splits_path.is_file():
        payload = json.loads(splits_path.read_text(encoding="utf-8"))
        return payload["outer_folds"], False

    # Smoke test (or tiny subset): deterministic 2-fold subject-grouped split
    subjs = sorted(set(subjects))
    if len(subjs) < 2:
        raise ValueError(f"Need >= 2 subjects for baseline CV, got {len(subjs)}")
    folds: list[dict[str, Any]] = []
    n_folds = min(2, len(subjs))
    for f in range(n_folds):
        te = [s for i, s in enumerate(subjs) if i % n_folds == f]
        tr = [s for s in subjs if s not in te]
        inner = []
        if len(tr) >= 2:
            val_in = [tr[0]]
            tr_in = tr[1:]
            inner.append({"inner_fold": 0, "train_subjects": tr_in, "val_subjects": val_in})
        folds.append(
            {
                "outer_fold": f,
                "train_subjects": tr,
                "test_subjects": te,
                "inner_folds": inner,
            }
        )
    return folds, True


def _build_model_specs(include_all: bool = True) -> dict[str, dict[str, Any]]:
    """Define baseline experiment matrix."""
    specs: dict[str, dict[str, Any]] = {
        "A0_majority": {"kind": "majority", "cols": []},
        "A0_acc_heuristic": {"kind": "acc_heuristic", "cols": ["acc_activity_count"]},
        "A1_acc": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["ACC"], include_time=False)},
        "A1_ppg": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["PPG"], include_time=False)},
        "A1_eda": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["EDA"], include_time=False)},
        "A1_temp": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["TEMP"], include_time=False)},
        "A2_acc_ppg": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["ACC", "PPG"], include_time=False)},
        "A3_nonoptical": {"kind": "lgbm", "class_weight": None, "cols": features_by_groups(["ACC", "EDA", "TEMP"], include_time=False)},
        "A4_lgbm_balanced": {"kind": "lgbm", "class_weight": "balanced", "cols": all_feature_names(include_time=True)},
        "A4_lgbm_natural": {"kind": "lgbm", "class_weight": None, "cols": all_feature_names(include_time=True)},
        "A4_lgbm_natural_notime": {"kind": "lgbm", "class_weight": None, "cols": all_feature_names(include_time=False)},
        "A4_lgbm_natural_calibrated": {"kind": "lgbm_cal", "class_weight": None, "cols": all_feature_names(include_time=True)},
    }
    if include_all:
        specs["A4_rf"] = {"kind": "rf", "cols": all_feature_names(include_time=True)}
        specs["A4_xgb"] = {"kind": "xgb", "cols": all_feature_names(include_time=True)}
        specs["A4_logreg"] = {"kind": "logreg", "cols": all_feature_names(include_time=True)}
    return specs


def run_baselines(
    *,
    features_parquet: Path | str,
    output_dir: Path | str,
    scratch_dir: Path | str,
    splits_json: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
    max_workers: int = 8,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    scheme: str = "primary_4class",
    seed: int = 42,
) -> dict[str, Any]:
    """Run leak-free subject-grouped baselines and save compact OOF outputs."""
    t_start = time.perf_counter()
    cfg = cfg or {}
    epoch_sec = int(cfg.get("epoch_sec", 30))
    workers = cap_workers(min(int(max_workers), 8))
    n_estimators = 40 if smoke_test else 200

    df = pd.read_parquet(features_parquet)
    if limit_subjects is not None:
        keep_subjs = sorted(df["subject_id"].unique())[:limit_subjects]
        df = df[df["subject_id"].isin(keep_subjs)].reset_index(drop=True)

    target_col = {
        "primary_4class": "stage_4",
        "secondary_3class": "stage_3",
        "secondary_5class": "stage_5",
    }[scheme]
    class_names = get_class_names(scheme)
    n_classes = len(class_names)

    subjects = sorted(df["subject_id"].unique().tolist())
    outer_folds, used_smoke_split = _load_or_make_splits(
        subjects,
        Path(splits_json) if splits_json is not None else None,
        smoke_test=smoke_test,
    )

    LOGGER.info(
        "Running Phase 2 baselines: scheme=%s, n_subjects=%d, n_epochs=%d, folds=%d, smoke_test=%s",
        scheme,
        len(subjects),
        len(df),
        len(outer_folds),
        smoke_test,
    )

    model_specs = _build_model_specs(include_all=True)
    y_all = df[target_col].to_numpy(dtype=np.int64)
    sid_all = df["subject_id"].to_numpy(dtype=object)
    ep_all = df["epoch_idx"].to_numpy(dtype=np.int64)

    n_rows = len(df)
    oof_probs: dict[str, np.ndarray] = {
        name: np.zeros((n_rows, n_classes), dtype=np.float64) for name in model_specs
    }
    oof_temps: dict[str, list[float]] = {"A4_lgbm_natural_calibrated": []}
    oof_hmm_tuning: dict[str, list[dict[str, Any]]] = {
        "A4_lgbm_natural": [],
        "A4_lgbm_natural_calibrated": [],
    }
    # Store fold-fitted HMM smoothers for outer test folds (zero leakage)
    oof_hmm_probs: dict[str, dict[str, np.ndarray]] = {
        m: {
            s: np.zeros((n_rows, n_classes), dtype=np.float64)
            for s in ("causal_hmm_forward", "causal_hmm_viterbi", "noncausal_centered_5ep")
        }
        for m in ("A4_lgbm_natural", "A4_lgbm_natural_calibrated")
    }
    oof_hmm_preds: dict[str, dict[str, np.ndarray]] = {
        m: {
            s: np.zeros(n_rows, dtype=np.int64)
            for s in ("causal_hmm_forward", "causal_hmm_viterbi", "noncausal_centered_5ep")
        }
        for m in ("A4_lgbm_natural", "A4_lgbm_natural_calibrated")
    }
    # Leak-free mean-predictor ref MAE averaged over outer training folds
    fold_ref_maes: list[dict[str, float]] = []

    for fold in outer_folds:
        tr_set = set(fold["train_subjects"])
        te_set = set(fold["test_subjects"])
        tr_mask = df["subject_id"].isin(tr_set).to_numpy()
        te_mask = df["subject_id"].isin(te_set).to_numpy()
        if not np.any(tr_mask) or not np.any(te_mask):
            continue

        y_tr, y_te = y_all[tr_mask], y_all[te_mask]
        sid_tr, sid_te = sid_all[tr_mask], sid_all[te_mask]
        ep_tr, ep_te = ep_all[tr_mask], ep_all[te_mask]
        fold_ref_maes.append(
            compute_mean_predictor_mae(sid_tr, ep_tr, y_tr, scheme=scheme, epoch_sec=epoch_sec)
        )

        # Fit base Causal HMM strictly on outer training fold (prior_power tuned on inner folds below)
        hmm_base = CausalHMMSmoother(n_classes=n_classes, laplace=1.0, prior_power=0.0).fit(
            sid_tr, ep_tr, y_tr
        )
        fold_hmm_tuned: dict[str, CausalHMMSmoother] = {
            "A4_lgbm_natural": hmm_base,
            "A4_lgbm_natural_calibrated": hmm_base,
        }

        for name, spec in model_specs.items():
            kind = spec["kind"]
            cols = spec["cols"]
            if kind == "majority":
                counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
                priors = counts / np.sum(counts)
                probs_te = np.tile(priors[None, :], (int(np.sum(te_mask)), 1))
            elif kind == "acc_heuristic":
                act_tr = df.loc[tr_mask, "acc_activity_count"].to_numpy(dtype=np.float64)
                act_te = df.loc[te_mask, "acc_activity_count"].to_numpy(dtype=np.float64)
                probs_te = _fit_predict_proba_acc_heuristic(act_tr, y_tr, act_te, n_classes=n_classes)
            elif kind == "lgbm":
                X_tr = df.loc[tr_mask, cols].to_numpy(dtype=np.float64)
                X_te = df.loc[te_mask, cols].to_numpy(dtype=np.float64)
                probs_te = _fit_predict_proba_lgbm(
                    X_tr, y_tr, X_te,
                    n_classes=n_classes,
                    class_weight=spec["class_weight"],
                    seed=seed,
                    n_jobs=workers,
                    n_estimators=n_estimators,
                )
            elif kind == "lgbm_cal":
                # Inner-fold temperature scaling + HMM prior_power tuning fitted ONLY on outer train fold
                inner_folds = fold.get("inner_folds", [])
                in_temps: list[float] = []
                inner_val_raw: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CausalHMMSmoother]] = []
                for inf in inner_folds:
                    itr = df["subject_id"].isin(set(inf["train_subjects"])).to_numpy()
                    iva = df["subject_id"].isin(set(inf["val_subjects"])).to_numpy()
                    if not np.any(itr) or not np.any(iva):
                        continue
                    Xi_tr = df.loc[itr, cols].to_numpy(dtype=np.float64)
                    Xi_va = df.loc[iva, cols].to_numpy(dtype=np.float64)
                    p_va = _fit_predict_proba_lgbm(
                        Xi_tr, y_all[itr], Xi_va,
                        n_classes=n_classes,
                        class_weight=None,
                        seed=seed,
                        n_jobs=workers,
                        n_estimators=n_estimators,
                    )
                    in_temps.append(fit_temperature_scaling(p_va, y_all[iva]))
                    hmm_in = CausalHMMSmoother(n_classes=n_classes, laplace=1.0, prior_power=0.0).fit(
                        sid_all[itr], ep_all[itr], y_all[itr]
                    )
                    inner_val_raw.append((sid_all[iva], ep_all[iva], y_all[iva], p_va, hmm_in))
                temp_opt = float(np.median(in_temps)) if in_temps else 1.0
                oof_temps[name].append(round(temp_opt, 4))

                # Tune prior_power in {0.0, 0.15, 0.30, 0.50} strictly on inner validation folds
                if inner_val_raw:
                    pp_raw, damp_raw, info_raw = tune_hmm_prior_power(
                        inner_val_raw,
                        scheme=scheme,
                        epoch_sec=epoch_sec,
                        prior_power_grid=(0.0, 0.15, 0.30, 0.50),
                        trans_damping_grid=(0.0, 0.25),
                    )
                    fold_hmm_tuned["A4_lgbm_natural"] = hmm_base.with_hyperparams(
                        prior_power=pp_raw, trans_damping=damp_raw
                    )
                    oof_hmm_tuning["A4_lgbm_natural"].append(info_raw)

                    inner_val_cal = [
                        (s, e, yv, apply_temperature_scaling(pv, temp_opt), hi)
                        for s, e, yv, pv, hi in inner_val_raw
                    ]
                    pp_cal, damp_cal, info_cal = tune_hmm_prior_power(
                        inner_val_cal,
                        scheme=scheme,
                        epoch_sec=epoch_sec,
                        prior_power_grid=(0.0, 0.15, 0.30, 0.50),
                        trans_damping_grid=(0.0, 0.25),
                    )
                    fold_hmm_tuned["A4_lgbm_natural_calibrated"] = hmm_base.with_hyperparams(
                        prior_power=pp_cal, trans_damping=damp_cal
                    )
                    oof_hmm_tuning["A4_lgbm_natural_calibrated"].append(info_cal)

                # Reuse unweighted A4_lgbm_natural probs on test fold if already computed
                base_te = oof_probs["A4_lgbm_natural"][te_mask]
                if np.any(base_te.sum(axis=1) > 0):
                    probs_te = apply_temperature_scaling(base_te, temp_opt)
                else:
                    X_tr = df.loc[tr_mask, cols].to_numpy(dtype=np.float64)
                    X_te = df.loc[te_mask, cols].to_numpy(dtype=np.float64)
                    raw_te = _fit_predict_proba_lgbm(
                        X_tr, y_tr, X_te,
                        n_classes=n_classes,
                        class_weight=None,
                        seed=seed,
                        n_jobs=workers,
                        n_estimators=n_estimators,
                    )
                    probs_te = apply_temperature_scaling(raw_te, temp_opt)
            elif kind == "rf":
                X_tr = df.loc[tr_mask, cols].to_numpy(dtype=np.float64)
                X_te = df.loc[te_mask, cols].to_numpy(dtype=np.float64)
                probs_te = _fit_predict_proba_rf(
                    X_tr, y_tr, X_te,
                    n_classes=n_classes,
                    seed=seed,
                    n_jobs=workers,
                    n_estimators=max(40, n_estimators // 2),
                )
            elif kind == "xgb":
                X_tr = df.loc[tr_mask, cols].to_numpy(dtype=np.float64)
                X_te = df.loc[te_mask, cols].to_numpy(dtype=np.float64)
                probs_te = _fit_predict_proba_xgb(
                    X_tr, y_tr, X_te,
                    n_classes=n_classes,
                    seed=seed,
                    n_jobs=workers,
                    n_estimators=n_estimators,
                )
            elif kind == "logreg":
                X_tr = df.loc[tr_mask, cols].to_numpy(dtype=np.float64)
                X_te = df.loc[te_mask, cols].to_numpy(dtype=np.float64)
                probs_te = _fit_predict_proba_logreg(
                    X_tr, y_tr, X_te,
                    n_classes=n_classes,
                    seed=seed,
                )
            else:
                raise ValueError(f"Unknown baseline kind: {kind!r}")

            oof_probs[name][te_mask] = probs_te

        # Apply outer-fold-fitted + inner-fold-tuned HMM smoothers after lgbm_cal finishes tuning
        for m_name in oof_hmm_probs:
            p_te_m = oof_probs[m_name][te_mask]
            hm_m = fold_hmm_tuned[m_name]
            for sm in ("causal_hmm_forward", "causal_hmm_viterbi", "noncausal_centered_5ep"):
                sp, yp = apply_smoother_by_subject(
                    sid_te, ep_te, p_te_m, method=sm, hmm=hm_m
                )
                oof_hmm_probs[m_name][sm][te_mask] = sp
                oof_hmm_preds[m_name][sm][te_mask] = yp

    # Aggregate mean-predictor reference MAE across outer train folds
    ref_mae: dict[str, float] = {}
    if fold_ref_maes:
        keys = set().union(*[d.keys() for d in fold_ref_maes])
        for k in keys:
            vals = [d[k] for d in fold_ref_maes if k in d and math.isfinite(d[k])]
            if vals:
                ref_mae[k] = float(np.mean(vals))

    # Evaluate every baseline
    results: dict[str, Any] = {}
    for name in model_specs:
        probs = oof_probs[name]
        preds = np.argmax(probs, axis=1).astype(np.int64)
        res = compute_subject_and_pooled_metrics(
            sid_all, ep_all, y_all, preds,
            scheme=scheme, epoch_sec=epoch_sec,
            probs=probs,
            ref_mean_predictor_mae=ref_mae,
        )
        res.pop("per_subject_table", None)
        res["delay"] = get_decision_delay("per_epoch", epoch_sec=epoch_sec)
        results[name] = res

    # Temporal smoothing comparison
    smoothing_results: dict[str, Any] = {}
    for m_name in ("A4_lgbm_natural", "A4_lgbm_natural_calibrated"):
        smoothing_results[m_name] = {
            "per_epoch": {
                "cohen_kappa": results[m_name]["pooled"]["cohen_kappa"],
                "macro_f1": results[m_name]["pooled"]["macro_f1"],
                "f2": results[m_name]["f2_composite_normalized_error"],
                "tst_mae_min": results[m_name]["endpoint_mae"].get("tst_min"),
                **get_decision_delay("per_epoch", epoch_sec=epoch_sec),
            }
        }
        for sm in ("causal_hmm_forward", "causal_hmm_viterbi", "noncausal_centered_5ep"):
            s_res = compute_subject_and_pooled_metrics(
                sid_all, ep_all, y_all, oof_hmm_preds[m_name][sm],
                scheme=scheme, epoch_sec=epoch_sec,
                probs=oof_hmm_probs[m_name][sm],
                ref_mean_predictor_mae=ref_mae,
            )
            smoothing_results[m_name][sm] = {
                "cohen_kappa": s_res["pooled"]["cohen_kappa"],
                "macro_f1": s_res["pooled"]["macro_f1"],
                "weighted_f1": s_res["pooled"]["weighted_f1"],
                "balanced_acc": s_res["pooled"]["balanced_acc"],
                "f2": s_res["f2_composite_normalized_error"],
                "endpoint_mae": s_res["endpoint_mae"],
                "calibration": s_res["calibration"],
                **get_decision_delay(sm, epoch_sec=epoch_sec),
            }

    # Save compact OOF Parquet (metadata + primary calibrated/uncalibrated probs & preds)
    base_dir = Path(output_dir) / "baselines"
    oof_df = pd.DataFrame(
        {
            "subject_id": sid_all,
            "epoch_idx": ep_all,
            "y_true": y_all,
            "pred_lgbm_natural": np.argmax(oof_probs["A4_lgbm_natural"], axis=1).astype(np.int8),
            "pred_lgbm_balanced": np.argmax(oof_probs["A4_lgbm_balanced"], axis=1).astype(np.int8),
            "pred_lgbm_cal": np.argmax(oof_probs["A4_lgbm_natural_calibrated"], axis=1).astype(np.int8),
            "pred_lgbm_cal_hmm_fwd": oof_hmm_preds["A4_lgbm_natural_calibrated"]["causal_hmm_forward"].astype(np.int8),
        }
    )
    for c in range(n_classes):
        oof_df[f"prob_cal_c{c}"] = oof_probs["A4_lgbm_natural_calibrated"][:, c].astype(np.float32)
    oof_path = base_dir / f"oof_predictions_{scheme}.parquet"
    atomic_save_parquet(oof_df, oof_path, scratch_dir, index=False)

    summary = {
        "scheme": scheme,
        "smoke_test": smoke_test,
        "used_smoke_split": used_smoke_split,
        "n_subjects": len(subjects),
        "n_epochs": n_rows,
        "n_outer_folds": len(outer_folds),
        "class_names": list(class_names),
        "inner_fold_temperatures": oof_temps,
        "inner_fold_hmm_tuning": oof_hmm_tuning,
        "baselines": results,
        "temporal_smoothing": smoothing_results,
        "oof_parquet": str(oof_path),
        "runtime_sec": round(time.perf_counter() - t_start, 3),
    }
    summary_path = base_dir / f"baseline_summary_{scheme}.json"
    atomic_save_json(summary, summary_path, scratch_dir)
    summary["summary_json"] = str(summary_path)
    return summary
