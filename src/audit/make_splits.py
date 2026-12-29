"""Deterministic nested subject-grouped CV split generator for DREAMT v2.2.0."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.io_atomic import atomic_save_json

LOGGER = logging.getLogger(__name__)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_qcut_labels(series: pd.Series, q: int, prefix: str) -> pd.Series | None:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() < q * 2:
        return None
    # Fill NaNs temporarily into a dedicated 'missing' bin rather than imputing values.
    binned = pd.Series("missing", index=series.index, dtype=object)
    valid_mask = numeric.notna()
    try:
        cats = pd.qcut(numeric[valid_mask], q=q, labels=False, duplicates="drop")
    except ValueError:
        return None
    if cats.nunique() < 2:
        return None
    binned.loc[valid_mask] = cats.astype(int).map(lambda x: f"{prefix}_q{x}")
    return binned


def _build_strata(df: pd.DataFrame, n_splits: int) -> tuple[np.ndarray, str]:
    """Build deterministic stratification labels balancing AHI / SE / N3 presence.

    Primary: AHI quartile (combined with has_n3 when all strata stay >= n_splits).
    Fallback: SE quartile + has_n3 -> SE median + has_n3 -> has_n3 -> uniform.
    """
    candidates: list[tuple[str, pd.Series | None]] = []

    has_n3 = (
        df["has_n3"].fillna(False).astype(bool).map({True: "n3p", False: "n3m"})
        if "has_n3" in df.columns
        else pd.Series("n3u", index=df.index, dtype=object)
    )

    if "ahi" in df.columns:
        ahi_q = _safe_qcut_labels(df["ahi"], q=4, prefix="ahi")
        if ahi_q is not None:
            candidates.append(("ahi_quartile_x_n3", ahi_q + "_" + has_n3))
            candidates.append(("ahi_quartile", ahi_q))
        ahi_h = _safe_qcut_labels(df["ahi"], q=2, prefix="ahi")
        if ahi_h is not None:
            candidates.append(("ahi_median_x_n3", ahi_h + "_" + has_n3))

    if "se_pct" in df.columns:
        se_q = _safe_qcut_labels(df["se_pct"], q=4, prefix="se")
        if se_q is not None:
            candidates.append(("se_quartile_x_n3", se_q + "_" + has_n3))
            candidates.append(("se_quartile", se_q))
        se_h = _safe_qcut_labels(df["se_pct"], q=2, prefix="se")
        if se_h is not None:
            candidates.append(("se_median_x_n3", se_h + "_" + has_n3))

    candidates.append(("has_n3_only", has_n3))
    candidates.append(("uniform_fallback", pd.Series("all", index=df.index, dtype=object)))

    for name, series in candidates:
        if series is None:
            continue
        vc = series.value_counts()
        if name == "uniform_fallback" or (len(vc) >= 2 and int(vc.min()) >= n_splits):
            return series.to_numpy(dtype=str), name

    return np.full(len(df), "all", dtype=str), "uniform_fallback"


def _compute_descriptive_terciles(series: pd.Series) -> dict[str, Any]:
    """Compute cohort-descriptive terciles strictly as metadata (never used for training)."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 3:
        return {"available": False, "n_valid": int(len(numeric))}
    q33, q67 = np.quantile(numeric.to_numpy(dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0])
    return {
        "available": True,
        "n_valid": int(len(numeric)),
        "t1_upper": round(float(q33), 4),
        "t2_upper": round(float(q67), 4),
        "min": round(float(numeric.min()), 4),
        "median": round(float(numeric.median()), 4),
        "max": round(float(numeric.max()), 4),
        "note": "Cohort descriptive metadata only; recompute inside training folds during modeling.",
    }


def build_nested_splits(
    inventory_df: pd.DataFrame,
    *,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
    group_col: str = "subject_id",
) -> dict[str, Any]:
    """Generate deterministic Outer x Inner StratifiedGroupKFold splits by subject_id."""
    if group_col not in inventory_df.columns:
        raise ValueError(f"inventory_df missing required group column {group_col!r}")

    df = inventory_df.sort_values(group_col).reset_index(drop=True).copy()
    groups = df[group_col].astype(str).to_numpy()

    if len(np.unique(groups)) != len(df):
        raise ValueError(
            f"Expected one row per {group_col} in subject inventory; found duplicates."
        )

    n_subjects = int(len(df))
    if n_subjects < outer_folds:
        raise ValueError(
            f"Cannot build {outer_folds} outer folds with only {n_subjects} subjects."
        )

    outer_y, outer_strategy = _build_strata(df, n_splits=outer_folds)
    outer_splitter = StratifiedGroupKFold(
        n_splits=outer_folds,
        shuffle=True,
        random_state=seed,
    )

    outer_records: list[dict[str, Any]] = []
    for outer_idx, (train_idx, test_idx) in enumerate(
        outer_splitter.split(np.zeros(n_subjects), outer_y, groups)
    ):
        train_subjects = sorted(groups[train_idx].tolist())
        test_subjects = sorted(groups[test_idx].tolist())

        # Inner StratifiedGroupKFold strictly inside the outer training fold.
        inner_df = df.iloc[train_idx].sort_values(group_col).reset_index(drop=True)
        inner_groups = inner_df[group_col].astype(str).to_numpy()
        if len(inner_groups) < inner_folds:
            raise ValueError(
                f"Outer fold {outer_idx} train size ({len(inner_groups)}) < inner_folds ({inner_folds})."
            )
        inner_y, inner_strategy = _build_strata(inner_df, n_splits=inner_folds)
        inner_splitter = StratifiedGroupKFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed + 100 + outer_idx,
        )

        inner_records: list[dict[str, Any]] = []
        for inner_idx, (in_tr_idx, in_val_idx) in enumerate(
            inner_splitter.split(np.zeros(len(inner_df)), inner_y, inner_groups)
        ):
            inner_records.append(
                {
                    "inner_fold": inner_idx,
                    "train_subjects": sorted(inner_groups[in_tr_idx].tolist()),
                    "val_subjects": sorted(inner_groups[in_val_idx].tolist()),
                    "n_train": int(len(in_tr_idx)),
                    "n_val": int(len(in_val_idx)),
                }
            )

        outer_test_df = df.iloc[test_idx]
        outer_records.append(
            {
                "outer_fold": outer_idx,
                "train_subjects": train_subjects,
                "test_subjects": test_subjects,
                "n_train": int(len(train_subjects)),
                "n_test": int(len(test_subjects)),
                "test_has_n3_count": (
                    int(outer_test_df["has_n3"].fillna(False).astype(bool).sum())
                    if "has_n3" in outer_test_df.columns
                    else None
                ),
                "test_severe_osa_count": (
                    int(outer_test_df["flag_ahi_ge30"].fillna(False).astype(bool).sum())
                    if "flag_ahi_ge30" in outer_test_df.columns
                    else None
                ),
                "inner_stratify_used": inner_strategy,
                "inner_folds": inner_records,
            }
        )

    descriptive_meta = {
        "waso_min_terciles": (
            _compute_descriptive_terciles(df["waso_min"])
            if "waso_min" in df.columns
            else {"available": False}
        ),
        "se_pct_terciles": (
            _compute_descriptive_terciles(df["se_pct"])
            if "se_pct" in df.columns
            else {"available": False}
        ),
    }

    manifest_body: dict[str, Any] = {
        "dataset": "dreamt_v2_2_0",
        "method": "StratifiedGroupKFold",
        "group_col": group_col,
        "seed": seed,
        "n_subjects": n_subjects,
        "outer_folds_count": outer_folds,
        "inner_folds_count": inner_folds,
        "outer_stratify_used": outer_strategy,
        "cohort_descriptive_metadata_only": descriptive_meta,
        "outer_folds": outer_records,
    }
    sha256 = _canonical_sha256(manifest_body)
    manifest = dict(manifest_body)
    manifest["manifest_sha256"] = sha256
    return manifest


def run_make_splits(
    inventory_df: pd.DataFrame,
    *,
    output_dir: Path | str,
    code_dir: Path | str,
    scratch_dir: Path | str,
    cfg: dict[str, Any],
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Generate and persist frozen nested CV split manifest + compact meta summary."""
    splits_cfg = cfg.get("splits", {}) or {}
    outer_folds = int(splits_cfg.get("outer_folds", cfg.get("outer_folds", 5)))
    inner_folds = int(splits_cfg.get("inner_folds", cfg.get("inner_folds", 3)))
    seed = int(cfg.get("seed", 42))
    group_col = str(splits_cfg.get("group_col", "subject_id"))

    splits_out_dir = Path(output_dir) / "splits"
    manifest_path = splits_out_dir / "dreamt_cv_splits.json"
    meta_path = (
        splits_out_dir / "dreamt_split_meta.json"
        if smoke_test
        else Path(code_dir) / "configs" / "splits" / "dreamt_split_meta.json"
    )

    n_subjects = int(len(inventory_df))
    if smoke_test and n_subjects < outer_folds:
        skipped = {
            "skipped_insufficient_subjects": True,
            "reason": f"smoke_test n_subjects={n_subjects} < outer_folds={outer_folds}",
            "n_subjects": n_subjects,
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "seed": seed,
        }
        atomic_save_json(skipped, meta_path, scratch_dir)
        LOGGER.info("Skipping full nested split generation in smoke-test (%s).", skipped["reason"])
        return skipped

    manifest = build_nested_splits(
        inventory_df,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        seed=seed,
        group_col=group_col,
    )
    atomic_save_json(manifest, manifest_path, scratch_dir)

    meta = {
        "dataset": manifest["dataset"],
        "method": manifest["method"],
        "seed": manifest["seed"],
        "n_subjects": manifest["n_subjects"],
        "outer_folds": manifest["outer_folds_count"],
        "inner_folds": manifest["inner_folds_count"],
        "outer_stratify_used": manifest["outer_stratify_used"],
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_path": str(manifest_path),
        "cohort_descriptive_metadata_only": manifest["cohort_descriptive_metadata_only"],
        "fold_summary": [
            {
                "outer_fold": f["outer_fold"],
                "n_train": f["n_train"],
                "n_test": f["n_test"],
                "test_has_n3_count": f["test_has_n3_count"],
                "test_severe_osa_count": f["test_severe_osa_count"],
                "inner_stratify_used": f["inner_stratify_used"],
            }
            for f in manifest["outer_folds"]
        ],
    }
    atomic_save_json(meta, meta_path, scratch_dir)
    return meta
