"""Unit tests for v2.5 statistical, clinical, and parity upgrades."""
from __future__ import annotations

import numpy as np

from src.eval.v25_upgrades import (
    benchmark_architecture_estimators,
    collapse_4_to_3,
    compute_3class_parity_from_4class,
    compute_per_stage_pooled_and_subject,
    compute_probabilistic_night_endpoints,
    subgroup_interaction_test,
)


def test_collapse_4_to_3_mapping() -> None:
    y4 = np.array([0, 1, 2, 3, 2, 1, 0, 3], dtype=np.int64)
    y3 = collapse_4_to_3(y4)
    assert np.array_equal(y3, np.array([0, 1, 1, 2, 1, 1, 0, 2], dtype=np.int64))


def test_3class_parity_perfect_prediction() -> None:
    sids = np.array(["S1"] * 12 + ["S2"] * 12)
    eps = np.tile(np.arange(12), 2)
    y4 = np.tile(np.array([0, 0, 1, 1, 2, 2, 1, 2, 3, 3, 0, 1]), 2)
    res = compute_3class_parity_from_4class(sids, eps, y4, y4)
    assert abs(res["pooled_k3"] - 1.0) < 1e-6
    assert abs(res["pooled_mf1_3c"] - 1.0) < 1e-6
    assert abs(res["subj_k3_mean"] - 1.0) < 1e-6


def test_probabilistic_night_endpoints_exact_one_hot() -> None:
    # 10 epochs: [W, W, L, L, D, D, R, R, W, L] -> 3 W, 7 sleep (TST=3.5 min), SOL=1.0 min, WASO=0.5 min
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1], dtype=np.int64)
    probs = np.eye(4, dtype=np.float64)[y]
    ep = compute_probabilistic_night_endpoints(probs, epoch_sec=30)
    assert abs(ep["tst_min"] - 3.5) < 1e-9
    assert abs(ep["se_pct"] - 70.0) < 1e-9
    assert abs(ep["sol_min"] - 1.0) < 1e-9
    assert abs(ep["waso_min"] - 0.5) < 1e-9
    assert abs(ep["rem_pct_tst"] - (2.0 / 7.0 * 100.0)) < 1e-9
    assert abs(ep["n3_pct_tst"] - (2.0 / 7.0 * 100.0)) < 1e-9


def test_probabilistic_night_endpoints_soft_probs() -> None:
    # 4 epochs, constant p_Wake = 0.25, p_Light = 0.25, p_Deep = 0.25, p_REM = 0.25
    probs = np.full((4, 4), 0.25, dtype=np.float64)
    ep = compute_probabilistic_night_endpoints(probs, epoch_sec=30)
    # E[TST] = 0.5 * 4 * 0.75 = 1.5 min
    assert abs(ep["tst_min"] - 1.5) < 1e-9
    assert abs(ep["se_pct"] - 75.0) < 1e-9
    assert abs(ep["rem_pct_tst"] - (100.0 / 3.0)) < 1e-6
    assert abs(ep["n3_pct_tst"] - (100.0 / 3.0)) < 1e-6


def test_training_mean_baseline_fold_isolation() -> None:
    # Construct 6 subjects across 3 folds (2 per fold), 10 epochs each
    sids, eps, folds, yt, yp, prs = [], [], [], [], [], []
    # Fold 0 subjects have all Wake except 1 epoch; folds 1 & 2 have mostly sleep
    patterns = {
        "S0": (0, [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]),
        "S1": (0, [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]),
        "S2": (1, [1, 1, 1, 2, 2, 3, 3, 1, 1, 1]),
        "S3": (1, [1, 1, 2, 2, 2, 3, 3, 3, 1, 1]),
        "S4": (2, [1, 1, 1, 1, 2, 2, 3, 3, 1, 1]),
        "S5": (2, [1, 1, 1, 2, 2, 3, 3, 3, 1, 0]),
    }
    for sid, (f, seq) in patterns.items():
        sids.extend([sid] * 10)
        eps.extend(range(10))
        folds.extend([f] * 10)
        yt.extend(seq)
        yp.extend(seq)
        prs.append(np.eye(4, dtype=np.float64)[np.array(seq)])
    probs = np.vstack(prs)

    res = benchmark_architecture_estimators(
        np.array(sids), np.array(eps), np.array(folds), np.array(yt), np.array(yp), probs, n_boot=50, seed=42
    )
    # Hard & prob exact match -> MAE == 0
    assert abs(res["endpoints"]["tst_min"]["hard"]["mae"]) < 1e-9
    assert abs(res["endpoints"]["tst_min"]["prob"]["mae"]) < 1e-9
    # Training-mean baseline must have strictly positive MAE (>0)
    assert res["endpoints"]["tst_min"]["trainmean"]["mae"] > 1.0


def test_subgroup_interaction_test_detects_shift() -> None:
    rng = np.random.default_rng(7)
    delta = np.concatenate([rng.normal(0.0, 0.01, 20), rng.normal(0.08, 0.01, 20)])
    groups = np.array(["F"] * 20 + ["M"] * 20)
    res = subgroup_interaction_test(delta, groups, low_group="F", high_group="M", n_perm=500, n_boot=500, seed=42)
    c = res["contrast"]
    assert c is not None
    assert c["diff_of_diff_mean"] > 0.06
    assert c["ci95_diff_of_diff"][0] > 0.04
    assert c["perm_p_value"] < 0.01
    assert c["mann_whitney_p"] < 0.001


def test_per_stage_pooled_and_subject_separation() -> None:
    sids = np.array(["S1"] * 8 + ["S2"] * 8)
    eps = np.tile(np.arange(8), 2)
    yt = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 1, 1, 3, 3], dtype=np.int64)
    yp = yt.copy()
    out = compute_per_stage_pooled_and_subject(sids, eps, yt, yp)
    assert abs(out["pooled"]["f1_deep_n3"] - 1.0) < 1e-6
    assert abs(out["pooled"]["macro_f1"] - 1.0) < 1e-6
    assert "subject_mean" in out and "f1_rem_mean" in out["subject_mean"]
