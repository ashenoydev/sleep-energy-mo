"""Unit tests verifying zero subject leakage across nested CV folds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit.make_splits import build_nested_splits


def _make_synthetic_inventory(n_subjects: int = 30, *, include_ahi: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_subjects):
        ahi = float(rng.uniform(1.0, 55.0)) if include_ahi else float("nan")
        rows.append(
            {
                "subject_id": f"S{i + 1:03d}",
                "ahi": ahi,
                "flag_ahi_ge30": bool(np.isfinite(ahi) and ahi >= 30.0),
                "se_pct": float(rng.uniform(55.0, 95.0)),
                "waso_min": float(rng.uniform(10.0, 140.0)),
                "has_n3": bool(i % 3 == 0),  # ~33% N3 presence mirroring DREAMT clinical cohort
            }
        )
    return pd.DataFrame(rows)


def test_nested_splits_zero_subject_leakage_and_determinism() -> None:
    inv = _make_synthetic_inventory(30, include_ahi=True)
    all_subjects = set(inv["subject_id"])

    m1 = build_nested_splits(inv, outer_folds=5, inner_folds=3, seed=42)
    m2 = build_nested_splits(inv, outer_folds=5, inner_folds=3, seed=42)

    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["outer_folds_count"] == 5

    seen_outer_test: list[str] = []
    for outer in m1["outer_folds"]:
        tr = set(outer["train_subjects"])
        te = set(outer["test_subjects"])
        assert tr.isdisjoint(te), "Outer train and test subjects overlap!"
        assert tr | te == all_subjects
        seen_outer_test.extend(outer["test_subjects"])

        seen_inner_val: list[str] = []
        assert len(outer["inner_folds"]) == 3
        for inner in outer["inner_folds"]:
            in_tr = set(inner["train_subjects"])
            in_val = set(inner["val_subjects"])
            assert in_tr.isdisjoint(in_val), "Inner train and val subjects overlap!"
            assert (in_tr | in_val) == tr, "Inner fold leaks outside parent outer train fold!"
            assert in_val.isdisjoint(te), "Inner val overlaps outer test fold!"
            seen_inner_val.extend(inner["val_subjects"])

        assert len(seen_inner_val) == len(set(seen_inner_val))
        assert set(seen_inner_val) == tr

    # Every subject appears in exactly one outer test fold.
    assert len(seen_outer_test) == len(all_subjects)
    assert set(seen_outer_test) == all_subjects


def test_nested_splits_fallback_when_ahi_missing() -> None:
    inv = _make_synthetic_inventory(25, include_ahi=False)
    manifest = build_nested_splits(inv, outer_folds=5, inner_folds=3, seed=42)
    assert manifest["outer_stratify_used"] != "ahi_quartile"
    assert manifest["outer_stratify_used"] in {
        "se_quartile_x_n3",
        "se_quartile",
        "se_median_x_n3",
        "has_n3_only",
        "uniform_fallback",
    }
    assert len(manifest["outer_folds"]) == 5
