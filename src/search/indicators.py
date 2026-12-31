"""Unified multi-indicator Pareto benchmark utilities for MOFS v2.2.

Provides strictly consistent objective normalization and reference points across
ALL optimizers (NSGA-II, MOEA/D, equal-budget Random Search, ablations, CAFS-
inspired greedy DAG, scalarized greedy DAG, and classical selectors):
- Exact 2D/3D Hypervolume (HV) — per-seed mean±SD and 3-seed union
- IGD+ (Ishibuchi et al., 2015) — Pareto-compliant inverted generational distance
- Additive Epsilon Indicator (I_eps+) — worst-case additive gap to reference front
- Pareto Coverage (C-metric, Zitzler & Thiele) — fraction of B dominated by A
- Raw-Feature / Modality / DSP-Node Jaccard stability
- CAFS-inspired marginal accuracy-per-DAG-energy ratio
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from src.energy.dag import EnergyDAG
from src.search.operators import hypervolume, jaccard_stability, non_dominated_indices

_EPS = 1e-12


def compute_igd_plus(front: np.ndarray, ref_front: np.ndarray) -> float:
    """Modified Inverted Generational Distance (IGD+, minimization).

    For each reference point ``r`` in ``ref_front`` and candidate ``a`` in
    ``front``, uses the weakly Pareto-compliant distance:
        d+(a, r) = sqrt(sum_m max(a_m - r_m, 0)^2)
    """
    A = np.asarray(front, dtype=np.float64)
    R = np.asarray(ref_front, dtype=np.float64)
    if A.ndim != 2 or R.ndim != 2 or A.shape[0] == 0 or R.shape[0] == 0:
        return float("nan")
    if A.shape[1] != R.shape[1]:
        raise ValueError(f"Dimension mismatch: front has {A.shape[1]}, ref_front has {R.shape[1]}")
    # Shape: (|R|, |A|, M)
    diff = np.maximum(A[None, :, :] - R[:, None, :], 0.0)
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    return float(np.mean(np.min(dists, axis=1)))


def compute_epsilon_additive(front: np.ndarray, ref_front: np.ndarray) -> float:
    """Additive unary epsilon indicator I_eps+(A, R) for minimization.

    Returns the minimum scalar ``eps >= -inf`` such that for every ``r in R``
    there exists ``a in A`` satisfying ``a_m - eps <= r_m`` for all ``m``.
    Lower is better; ``<= 0`` means ``A`` weakly dominates all of ``R``.
    """
    A = np.asarray(front, dtype=np.float64)
    R = np.asarray(ref_front, dtype=np.float64)
    if A.ndim != 2 or R.ndim != 2 or A.shape[0] == 0 or R.shape[0] == 0:
        return float("nan")
    if A.shape[1] != R.shape[1]:
        raise ValueError(f"Dimension mismatch: front has {A.shape[1]}, ref_front has {R.shape[1]}")
    # max_m (a_m - r_m), shape (|R|, |A|)
    max_diff = np.max(A[None, :, :] - R[:, None, :], axis=2)
    return float(np.max(np.min(max_diff, axis=1)))


def compute_coverage(front_a: np.ndarray, front_b: np.ndarray, *, strict: bool = False) -> float:
    """Pareto Coverage C(A, B): fraction of points in B dominated by at least one point in A.

    Uses weak dominance ``all(a <= b)`` by default (Zitzler & Thiele), or
    strict Pareto dominance ``all(a <= b) and any(a < b)`` if ``strict=True``.
    """
    A = np.asarray(front_a, dtype=np.float64)
    B = np.asarray(front_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or B.shape[0] == 0:
        return float("nan")
    if A.shape[0] == 0:
        return 0.0
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Dimension mismatch: A has {A.shape[1]}, B has {B.shape[1]}")
    le = np.all(A[None, :, :] <= B[:, None, :] + _EPS, axis=2)  # (|B|, |A|)
    if strict:
        lt = np.any(A[None, :, :] < B[:, None, :] - _EPS, axis=2)
        dom = le & lt
    else:
        dom = le
    return float(np.mean(np.any(dom, axis=1)))


def cafs_marginal_gain(delta_acc: float, delta_e_dag: float, eps: float = 1e-6) -> float:
    """CAFS-inspired marginal accuracy gain per marginal DAG energy delta.

    Defined as:
        score = delta_acc / (max(delta_e_dag, 0.0) + eps)

    Inspired by CAFS (IEEE TBME 2022) cost-aware feature selection, adapted to
    our shared-cost 13-node DAG energy delta ``Delta_E_DAG`` (in relative f3 or mJ).
    """
    return float(delta_acc) / (max(float(delta_e_dag), 0.0) + float(eps))


def build_unified_reference(
    fronts: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Build a single shared reference front, normalization bounds, and HV ref point.

    Identical reference front and normalization are applied across ALL optimizers
    to eliminate v1.0.0's mismatched HV reference points (`[1.0, 1.25, 1.05]` vs
    `[1.0, 1.5, 1.05]`).
    """
    non_empty = [np.asarray(F, dtype=np.float64) for F in fronts if F is not None and np.asarray(F).size > 0]
    if not non_empty:
        return {
            "ref_front": np.zeros((0, 3), dtype=np.float64),
            "ideal": np.zeros(3, dtype=np.float64),
            "nadir": np.ones(3, dtype=np.float64),
            "span": np.ones(3, dtype=np.float64),
            "hv_ref_point": (1.0, 1.5, 1.05),
            "norm_ref_front": np.zeros((0, 3), dtype=np.float64),
            "norm_hv_ref_point": (1.05, 1.05, 1.05),
        }

    pooled = np.vstack(non_empty)
    nd_idx = non_dominated_indices(pooled)
    ref_front = pooled[nd_idx]

    ideal = np.min(ref_front, axis=0)
    nadir = np.max(ref_front, axis=0)
    span = np.maximum(nadir - ideal, 1e-9)

    max_f2 = float(np.max(ref_front[:, 1]))
    f2_ref = max(1.25, math.ceil(max_f2 * 1.05 * 20.0) / 20.0)
    hv_ref_point = (1.0, f2_ref, 1.05)

    norm_ref_front = (ref_front - ideal[None, :]) / span[None, :]
    norm_hv_ref_point = (1.05, 1.05, 1.05)

    return {
        "ref_front": ref_front,
        "ideal": ideal,
        "nadir": nadir,
        "span": span,
        "hv_ref_point": hv_ref_point,
        "norm_ref_front": norm_ref_front,
        "norm_hv_ref_point": norm_hv_ref_point,
    }


def normalize_objectives(F: np.ndarray, ideal: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Apply shared min-max normalization ``(F - ideal) / span``."""
    arr = np.asarray(F, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, ideal.size), dtype=np.float64)
    return (arr - ideal[None, :]) / np.maximum(span, 1e-9)[None, :]


def evaluate_front_indicators(
    F: np.ndarray,
    ref: dict[str, Any],
) -> dict[str, float]:
    """Compute HV (raw & normalized), IGD+, and I_eps+ against the shared reference."""
    arr = np.asarray(F, dtype=np.float64)
    if arr.size == 0 or ref["ref_front"].size == 0:
        return {
            "hv_raw": 0.0,
            "hv_norm_box": 0.0,
            "hv_norm_unit": 0.0,
            "igd_plus": float("nan"),
            "igd_plus_norm": float("nan"),
            "eps_additive": float("nan"),
            "eps_additive_norm": float("nan"),
        }
    hv_raw = hypervolume(arr, ref=ref["hv_ref_point"])
    box_vol = float(np.prod(ref["hv_ref_point"]))
    F_norm = normalize_objectives(arr, ref["ideal"], ref["span"])
    hv_unit = hypervolume(F_norm, ref=ref["norm_hv_ref_point"])
    unit_vol = float(np.prod(ref["norm_hv_ref_point"]))
    return {
        "hv_raw": round(float(hv_raw), 6),
        "hv_norm_box": round(float(hv_raw / max(box_vol, _EPS)), 6),
        "hv_norm_unit": round(float(hv_unit / max(unit_vol, _EPS)), 6),
        "igd_plus": round(compute_igd_plus(arr, ref["ref_front"]), 6),
        "igd_plus_norm": round(compute_igd_plus(F_norm, ref["norm_ref_front"]), 6),
        "eps_additive": round(compute_epsilon_additive(arr, ref["ref_front"]), 6),
        "eps_additive_norm": round(compute_epsilon_additive(F_norm, ref["norm_ref_front"]), 6),
    }


def compute_three_level_jaccard(
    masks: Sequence[np.ndarray],
    dag: EnergyDAG,
) -> dict[str, float | None]:
    """Compute pairwise Jaccard stability at Raw-Feature, Modality, and DSP-Node levels."""
    if len(masks) < 2:
        val = 1.0 if len(masks) == 1 else None
        return {
            "raw_feature_jaccard": val,
            "modality_jaccard": val,
            "dsp_node_jaccard": val,
        }
    raw_masks = [np.asarray(m, dtype=np.bool_) for m in masks]
    mod_masks = [
        np.any(dag.feat_to_sensor[m], axis=0) if np.any(m) else np.zeros(len(dag.sensor_names), dtype=bool)
        for m in raw_masks
    ]
    dsp_masks = [
        np.any(dag.feat_to_dsp[m], axis=0) if np.any(m) else np.zeros(len(dag.dsp_nodes), dtype=bool)
        for m in raw_masks
    ]
    return {
        "raw_feature_jaccard": round(float(jaccard_stability(raw_masks)), 4),
        "modality_jaccard": round(float(jaccard_stability(mod_masks)), 4),
        "dsp_node_jaccard": round(float(jaccard_stability(dsp_masks)), 4),
    }


def extract_convergence_curve(
    history: Sequence[dict[str, Any]],
    eval_grid: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Standardize a run's per-generation/batch history into a monotone curve vs evals."""
    if not history:
        return []
    pts = sorted(history, key=lambda r: int(r.get("evals", 0)))
    grid = list(eval_grid) if eval_grid is not None else [int(p.get("evals", 0)) for p in pts]
    out: list[dict[str, Any]] = []
    best_k4 = -np.inf
    min_f3 = np.inf
    idx = 0
    for g_eval in grid:
        while idx < len(pts) and int(pts[idx].get("evals", 0)) <= g_eval:
            k4_v = pts[idx].get("best_k4")
            f3_v = pts[idx].get("min_f3")
            if k4_v is not None and math.isfinite(float(k4_v)):
                best_k4 = max(best_k4, float(k4_v))
            if f3_v is not None and math.isfinite(float(f3_v)):
                min_f3 = min(min_f3, float(f3_v))
            idx += 1
        if math.isfinite(best_k4):
            out.append({
                "evals": int(g_eval),
                "best_k4": round(float(best_k4), 5),
                "min_f3": round(float(min_f3), 5) if math.isfinite(min_f3) else None,
            })
    return out
