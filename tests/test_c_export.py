"""Unit tests for pure-C LightGBM exporter (`src/energy/c_export.py`).

Verifies:
1. Valid C99 syntax & clean compilation (`-std=c99 -Wall -Wextra -Werror`) via host `gcc`.
2. Exact NaN missing-value routing (`default_left=True` and `default_left=False`).
3. Numerical agreement vs. Python LightGBM on synthetic multiclass trees with NaNs for:
   - `naive_unrolled_fp64` (< 1e-5, 100% class match)
   - `soa_fp32`            (< 1e-4, 100% class match)
   - `soa_int16`           (quantized check, NaN -> -32768, high class agreement)
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from src.energy.c_export import (
    _emit_tree_node,
    export_lgbm_model_to_c,
    export_lgbm_soa_fp32_to_c,
    export_lgbm_soa_int16_to_c,
    verify_c_model_with_gcc,
)


def _train_synth_lgbm() -> tuple[lgb.LGBMClassifier, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(123)
    n, d, k = 320, 6, 4
    X = rng.normal(size=(n, d)).astype(np.float64)
    X[rng.random(X.shape) < 0.15] = np.nan
    y = rng.integers(0, k, size=n)
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=k,
        n_estimators=12,
        num_leaves=7,
        learning_rate=0.1,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )
    clf.fit(X, y)

    X_te = rng.normal(size=(80, d)).astype(np.float64)
    X_te[rng.random(X_te.shape) < 0.25] = np.nan
    X_te[0, :] = np.nan  # all-NaN stress row
    y_te = rng.integers(0, k, size=80)
    return clf, X_te, y_te, [f"f{i}" for i in range(d)]


def test_nan_routing_default_left_and_right_syntax() -> None:
    tree_left = {
        "split_feature": 0,
        "threshold": 0.5,
        "default_left": True,
        "missing_type": "NaN",
        "decision_type": "<=",
        "left_child": {"leaf_value": -1.25},
        "right_child": {"leaf_value": 2.5},
    }
    lines_l: list[str] = []
    _emit_tree_node(tree_left, lines_l, indent=0)
    assert "isnan(x[0]) || (x[0] <= 0.5)" in "\n".join(lines_l)

    tree_right = dict(tree_left, default_left=False)
    lines_r: list[str] = []
    _emit_tree_node(tree_right, lines_r, indent=0)
    assert "!isnan(x[0]) && (x[0] <= 0.5)" in "\n".join(lines_r)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_naive_fp64_matches_lightgbm_with_nans(tmp_path: Path) -> None:
    clf, X_te, _, fnames = _train_synth_lgbm()
    meta = export_lgbm_model_to_c(clf, prefix="synth_tier", n_classes=4, feature_names=fnames, out_dir=tmp_path)
    res = verify_c_model_with_gcc(meta, clf, X_te, tol=1e-5)
    assert res["verified"] is True, f"Naive FP64 mismatch: {res}"
    assert res["class_match_pct"] == 100.0
    assert res["max_prob_abs_diff"] < 1e-5
    assert res["n_nan_bearing_rows"] >= 1


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_soa_fp32_strict_c99_and_matches_lightgbm_with_nans(tmp_path: Path) -> None:
    clf, X_te, y_te, fnames = _train_synth_lgbm()
    meta = export_lgbm_soa_fp32_to_c(clf, prefix="synth_tier", n_classes=4, feature_names=fnames, out_dir=tmp_path)
    assert meta["child_ctype"] == "int8_t"
    res = verify_c_model_with_gcc(meta, clf, X_te, y_true=y_te, tol=1e-4)
    assert res["verified"] is True, f"soa_fp32 mismatch: {res}"
    assert res["class_match_pct"] == 100.0
    assert res["max_prob_abs_diff"] < 1e-4
    assert res["n_nan_bearing_rows"] >= 1


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_soa_int16_strict_c99_nan_sentinel_and_accuracy(tmp_path: Path) -> None:
    clf, X_te, y_te, fnames = _train_synth_lgbm()
    meta = export_lgbm_soa_int16_to_c(clf, prefix="synth_tier", n_classes=4, feature_names=fnames, out_dir=tmp_path)
    assert meta["child_ctype"] == "int8_t"
    src_text = Path(meta["source_path"]).read_text(encoding="utf-8")
    assert "-32768" in src_text
    res = verify_c_model_with_gcc(meta, clf, X_te, y_true=y_te, tol=1e-2)
    assert res["class_match_pct"] >= 97.5, f"soa_int16 low agreement: {res}"
    assert res["max_prob_abs_diff"] < 0.05
    assert res["n_nan_bearing_rows"] >= 1


@pytest.mark.skipif(shutil.which("gcc") is None, reason="host gcc not available")
def test_c_export_strict_syntax_wall_wextra(tmp_path: Path) -> None:
    clf, _, _, fnames = _train_synth_lgbm()
    for fn in (export_lgbm_model_to_c, export_lgbm_soa_fp32_to_c, export_lgbm_soa_int16_to_c):
        meta = fn(clf, prefix="strict_chk", n_classes=4, feature_names=fnames, out_dir=tmp_path)
        proc = subprocess.run(
            [
                "gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
                "-c", meta["source_path"], "-I", str(tmp_path),
                "-o", str(tmp_path / f"{meta['prefix']}.o"),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Strict C99 failed for {meta['format']}:\n{proc.stderr}"
