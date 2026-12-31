"""Unit tests for MOFS v2.2 Pareto indicators and CAFS-inspired marginal DAG gain."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.search.indicators import (
    build_unified_reference,
    cafs_marginal_gain,
    compute_coverage,
    compute_epsilon_additive,
    compute_igd_plus,
    evaluate_front_indicators,
    extract_convergence_curve,
)


def test_igd_plus_basic_properties() -> None:
    R = np.array([[0.2, 0.4, 0.1], [0.5, 0.2, 0.3]])
    # Identical front -> 0
    assert compute_igd_plus(R, R) == pytest.approx(0.0, abs=1e-12)
    # Strictly better (dominating) front -> 0 (max(a-r, 0) == 0)
    A_better = R - 0.1
    assert compute_igd_plus(A_better, R) == pytest.approx(0.0, abs=1e-12)
    # Uniformly worse front by +0.1 in each of 3 objectives -> sqrt(3)*0.1
    A_worse = R + 0.1
    assert compute_igd_plus(A_worse, R) == pytest.approx(math.sqrt(3.0) * 0.1, abs=1e-9)
    # Empty front -> NaN
    assert math.isnan(compute_igd_plus(np.zeros((0, 3)), R))


def test_epsilon_additive_basic_properties() -> None:
    R = np.array([[0.2, 0.5, 0.1], [0.4, 0.2, 0.4]])
    # Identical front -> 0
    assert compute_epsilon_additive(R, R) == pytest.approx(0.0, abs=1e-12)
    # Shifted worse by 0.05 in obj 0, 0.12 in obj 1 -> max = 0.12
    A_shift = R + np.array([0.05, 0.12, 0.01])
    assert compute_epsilon_additive(A_shift, R) == pytest.approx(0.12, abs=1e-9)
    # Strictly dominating front -> negative epsilon
    A_dom = R - 0.05
    assert compute_epsilon_additive(A_dom, R) == pytest.approx(-0.05, abs=1e-9)
    # Dimension mismatch raises
    with pytest.raises(ValueError):
        compute_epsilon_additive(np.zeros((1, 2)), R)


def test_coverage_c_metric() -> None:
    A = np.array([[0.2, 0.2, 0.2], [0.6, 0.1, 0.5]])
    B = np.array([[0.3, 0.3, 0.3], [0.2, 0.2, 0.2], [0.1, 0.9, 0.1]])
    # Weak dominance: A dominates first two points of B (2/3)
    assert compute_coverage(A, B, strict=False) == pytest.approx(2.0 / 3.0, abs=1e-9)
    # Strict dominance: A strictly dominates only the first point of B (1/3)
    assert compute_coverage(A, B, strict=True) == pytest.approx(1.0 / 3.0, abs=1e-9)
    # Self coverage (weak) == 1.0, reverse coverage == 0.0
    assert compute_coverage(A, A) == pytest.approx(1.0, abs=1e-9)
    assert compute_coverage(B, A, strict=True) == pytest.approx(0.0, abs=1e-9)
    # Empty A covers 0.0 of non-empty B
    assert compute_coverage(np.zeros((0, 3)), B) == pytest.approx(0.0, abs=1e-9)


def test_cafs_marginal_gain() -> None:
    g1 = cafs_marginal_gain(0.05, 0.10, eps=1e-6)
    assert g1 == pytest.approx(0.05 / (0.10 + 1e-6), rel=1e-6)
    # Shared zero-energy marginal feature stays finite and positive
    g_zero = cafs_marginal_gain(0.02, 0.0, eps=1e-4)
    assert math.isfinite(g_zero) and g_zero == pytest.approx(200.0, rel=1e-6)
    # Negative delta_e clamped to 0
    g_neg = cafs_marginal_gain(0.02, -0.5, eps=1e-4)
    assert g_neg == pytest.approx(g_zero, rel=1e-6)
    # Lower DAG energy delta strictly beats higher DAG energy delta for same accuracy gain
    assert cafs_marginal_gain(0.03, 0.01) > cafs_marginal_gain(0.03, 0.50)


def test_unified_reference_and_evaluate_indicators() -> None:
    f_a = np.array([[0.65, 0.90, 0.02], [0.68, 0.85, 0.80]])
    f_b = np.array([[0.70, 1.10, 0.05], [0.69, 0.95, 0.90]])
    ref = build_unified_reference([f_a, f_b])
    assert ref["hv_ref_point"][0] == pytest.approx(1.0)
    assert ref["hv_ref_point"][1] >= 1.25
    assert ref["hv_ref_point"][2] == pytest.approx(1.05)

    ind_a = evaluate_front_indicators(f_a, ref)
    ind_b = evaluate_front_indicators(f_b, ref)
    # A dominates B so HV(A) > HV(B), IGD+(A) <= IGD+(B), eps+(A) <= eps+(B)
    assert ind_a["hv_raw"] > ind_b["hv_raw"]
    assert ind_a["igd_plus"] <= ind_b["igd_plus"]
    assert ind_a["eps_additive"] <= ind_b["eps_additive"]


def test_extract_convergence_curve_monotone() -> None:
    hist = [
        {"evals": 10, "best_k4": 0.25, "min_f3": 0.02},
        {"evals": 20, "best_k4": 0.22, "min_f3": 0.05},
        {"evals": 30, "best_k4": 0.30, "min_f3": 0.01},
    ]
    curve = extract_convergence_curve(hist)
    assert [c["best_k4"] for c in curve] == [0.25, 0.25, 0.30]
    assert [c["min_f3"] for c in curve] == [0.02, 0.02, 0.01]
