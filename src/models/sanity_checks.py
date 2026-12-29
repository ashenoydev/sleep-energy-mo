"""Sanity checks for Phase 2 baselines: shuffled labels & +10-epoch time-shifted labels."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.label_maps import get_class_names
from src.eval.metrics import compute_classification_metrics
from src.features.registry import all_feature_names
from src.models.baselines import _fit_predict_proba_lgbm, _load_or_make_splits
from src.utils.io_atomic import atomic_save_json
from src.utils.paths import cap_workers

LOGGER = logging.getLogger(__name__)


def _shift_labels_within_subject(
    df: pd.DataFrame,
    target_col: str,
    shift_epochs: int = 10,
) -> np.ndarray:
    """Shift labels forward by +shift_epochs within each subject (circular roll)."""
    y_shifted = df[target_col].to_numpy(dtype=np.int64).copy()
    for _, grp in df.groupby("subject_id", sort=False):
        g_sorted = grp.sort_values("epoch_idx")
        idx = g_sorted.index.to_numpy()
        vals = g_sorted[target_col].to_numpy(dtype=np.int64)
        y_shifted[idx] = np.roll(vals, shift_epochs)
    return y_shifted


def run_sanity_checks(
    *,
    features_parquet: Path | str,
    output_dir: Path | str,
    scratch_dir: Path | str,
    splits_json: Path | str | None = None,
    max_workers: int = 8,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    scheme: str = "primary_4class",
    seed: int = 42,
    shift_epochs: int = 10,
    shift_epochs_long: int = 120,
) -> dict[str, Any]:
    """Run shuffled-label (kappa ~ 0), +10-epoch (5 min), and +120-epoch (60 min) shift checks."""
    t0 = time.perf_counter()
    workers = cap_workers(min(int(max_workers), 8))
    n_estimators = 30 if smoke_test else 150

    df = pd.read_parquet(features_parquet)
    if limit_subjects is not None:
        keep_subjs = sorted(df["subject_id"].unique())[:limit_subjects]
        df = df[df["subject_id"].isin(keep_subjs)].reset_index(drop=True)

    target_col = {
        "primary_4class": "stage_4",
        "secondary_3class": "stage_3",
        "secondary_5class": "stage_5",
    }[scheme]
    n_classes = len(get_class_names(scheme))
    cols = all_feature_names(include_time=True)

    subjects = sorted(df["subject_id"].unique().tolist())
    outer_folds, used_smoke_split = _load_or_make_splits(
        subjects,
        Path(splits_json) if splits_json is not None else None,
        smoke_test=smoke_test,
    )

    rng = np.random.default_rng(seed)
    y_true = df[target_col].to_numpy(dtype=np.int64)
    y_shuf = rng.permutation(y_true)
    y_shift = _shift_labels_within_subject(df, target_col, shift_epochs=shift_epochs)
    y_shift_long = _shift_labels_within_subject(df, target_col, shift_epochs=shift_epochs_long)

    X_all = df[cols].to_numpy(dtype=np.float64)

    def _eval_target(y_target: np.ndarray) -> dict[str, Any]:
        oof = np.zeros((len(df), n_classes), dtype=np.float64)
        for fold in outer_folds:
            tr = df["subject_id"].isin(set(fold["train_subjects"])).to_numpy()
            te = df["subject_id"].isin(set(fold["test_subjects"])).to_numpy()
            if not np.any(tr) or not np.any(te):
                continue
            oof[te] = _fit_predict_proba_lgbm(
                X_all[tr], y_target[tr], X_all[te],
                n_classes=n_classes,
                class_weight=None,
                seed=seed,
                n_jobs=workers,
                n_estimators=n_estimators,
            )
        preds = np.argmax(oof, axis=1).astype(np.int64)
        return compute_classification_metrics(y_target, preds, scheme=scheme)

    res_real = _eval_target(y_true)
    res_shuf = _eval_target(y_shuf)
    res_shift = _eval_target(y_shift)
    res_shift_long = _eval_target(y_shift_long)

    summary = {
        "scheme": scheme,
        "smoke_test": smoke_test,
        "used_smoke_split": used_smoke_split,
        "n_subjects": len(subjects),
        "n_epochs": len(df),
        "shift_epochs": shift_epochs,
        "shift_epochs_long": shift_epochs_long,
        "real": {
            "cohen_kappa": res_real["cohen_kappa"],
            "macro_f1": res_real["macro_f1"],
        },
        "shuffled_labels": {
            "cohen_kappa": res_shuf["cohen_kappa"],
            "macro_f1": res_shuf["macro_f1"],
        },
        "time_shifted_plus10": {
            "cohen_kappa": res_shift["cohen_kappa"],
            "macro_f1": res_shift["macro_f1"],
        },
        "time_shifted_plus120": {
            "cohen_kappa": res_shift_long["cohen_kappa"],
            "macro_f1": res_shift_long["macro_f1"],
        },
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(output_dir) / "baselines" / f"sanity_checks_{scheme}.json"
    atomic_save_json(summary, out_path, scratch_dir)
    summary["summary_json"] = str(out_path)
    return summary
