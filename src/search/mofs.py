"""Resumable, leak-free, nested tri-objective MOFS engine (Phase 3B, Stage `optimize`).

Implements:
- Modality-Aware NSGA-II (proposed, 3-obj DAG + MCU Deb constraints)
- MOEA/D (3-obj DAG, Tchebycheff decomposition, matched eval budget)
- Optional Binary MO-GWO (V-shaped transfer + crowding archive, --include-mogwo)
- Matched-budget Random Search (stratified non-optical + uniform mix)
- Single-objective baselines: budgeted mRMR, L1/elastic-net logistic importance,
  and cost-aware Greedy MI/Delta-E at [5%, 25%, 50%, 75%] energy budgets
- Ablations:
    A8a: nsga2_no_night (2-obj: f1, f3)
    A8b: nsga2_additive (additive per-feature costs, ignoring shared DAG)
    A8c: nsga2_no_mod_mut (p_mod=0.0, disabling modality group-block mutation)
- Pre-registered inner-fold operating-point selection (zero test peeking) +
  outer-test evaluation with inner-fold temperature calibration & causal HMM.
- Independent per-component ±50% Monte Carlo sensitivity across empirical Pareto archive.
"""
from __future__ import annotations

import datetime
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.audit.label_maps import get_class_names
from src.energy.dag import (
    LOW_POWER_SENSORS,
    SENSOR_FRONTS,
    AdditiveEnergyModel,
    EnergyDAG,
    MCUProfile,
    load_yaml_file,
)
from src.energy.mcu_constraints import check_mcu_constraints
from src.eval.metrics import (
    compute_mean_predictor_mae,
    compute_subject_and_pooled_metrics,
)
from src.features.registry import all_feature_names
from src.models.baselines import apply_temperature_scaling, fit_temperature_scaling
from src.models.temporal_smoother import (
    CausalHMMSmoother,
    apply_smoother_by_subject,
    tune_hmm_prior_power,
)
from src.search.operators import (
    LRUFitnessCache,
    binary_tournament_select,
    build_feature_blocks,
    build_seeded_population,
    compute_igd,
    compute_spread,
    crowding_distance,
    deb_dominates,
    fast_non_dominated_sort,
    hypervolume,
    jaccard_stability,
    mask_sha1,
    mutate_mask,
    non_dominated_indices,
    repair_mask,
    uniform_crossover,
)
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers
from src.utils.progress import ProgressHeartbeat, _format_duration, enable_live_console

_EPS = 1e-12


def _now_hms() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _mask_to_bitstr(mask: np.ndarray) -> str:
    return "".join("1" if b else "0" for b in np.asarray(mask, dtype=np.bool_))


def _bitstr_to_mask(s: str) -> np.ndarray:
    return np.fromiter((ch == "1" for ch in s), dtype=np.bool_, count=len(s))


def _pad_probs(raw_probs: np.ndarray, present_classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((raw_probs.shape[0], n_classes), dtype=np.float64)
    for j, c in enumerate(present_classes):
        out[:, int(c)] = raw_probs[:, j]
    return out


def _update_live_progress(
    output_dir: Path,
    scratch_dir: Path,
    payload: dict[str, Any],
) -> None:
    """Atomically write tiny status JSON for monitoring from another tmux tab."""
    status = {
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        **payload,
    }
    atomic_save_json(status, output_dir / "search" / "live_progress.json", scratch_dir, indent=2)


def _format_gen_heartbeat(
    *,
    tag: str,
    gen: int,
    n_gen: int,
    evals: int,
    cache_hit_pct: float,
    best_k4: float,
    min_f3: float,
    front_sz: int,
    elapsed_sec: float,
    eta_sec: float | None,
) -> str:
    pct = int(round(100.0 * gen / max(n_gen, 1)))
    eta_str = _format_duration(eta_sec) if (eta_sec is not None and math.isfinite(eta_sec)) else "calc"
    return (
        f"[{_now_hms()}] [{tag}] gen {gen}/{n_gen} ({pct}%) | "
        f"evals={evals} | cache_hit={cache_hit_pct:.1f}% | "
        f"best_k4={best_k4:.3f} | min_f3={min_f3:.3f} | "
        f"front_sz={front_sz} | elapsed={_format_duration(elapsed_sec)} | ETA={eta_str}"
    )


@dataclass
class FoldView:
    outer_fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    inner_splits: list[tuple[np.ndarray, np.ndarray]]
    ref_mae: dict[str, float]


@dataclass
class DREAMTDataBundle:
    X: np.ndarray  # float32 (N, 77)
    y: np.ndarray  # int64 (N,)
    subject_ids: np.ndarray  # object (N,)
    epoch_idx: np.ndarray  # int64 (N,)
    feature_names: tuple[str, ...]
    scheme: str
    n_classes: int
    epoch_sec: int
    folds: list[FoldView]


def load_dreamt_bundle(
    *,
    features_parquet: Path,
    splits_json: Path | None,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
    max_outer_folds: int | None = None,
    smoke_test: bool = False,
) -> DREAMTDataBundle:
    """Preload feature matrix in RAM and precompute leak-free nested fold indices."""
    feat_names = tuple(all_feature_names(include_time=True))
    target_col = {
        "primary_4class": "stage_4",
        "secondary_3class": "stage_3",
        "secondary_5class": "stage_5",
    }[scheme]
    n_classes = len(get_class_names(scheme))

    cols_to_read = ["subject_id", "epoch_idx", target_col, *feat_names]
    df = pd.read_parquet(features_parquet, columns=cols_to_read)
    X = np.ascontiguousarray(df[list(feat_names)].to_numpy(dtype=np.float32))
    y = np.ascontiguousarray(df[target_col].to_numpy(dtype=np.int64))
    sid = df["subject_id"].astype(str).to_numpy(dtype=object)
    ep = np.ascontiguousarray(df["epoch_idx"].to_numpy(dtype=np.int64))

    subjects = sorted(set(sid.tolist()))
    if splits_json is not None and splits_json.is_file():
        payload = json.loads(splits_json.read_text(encoding="utf-8"))
        raw_folds = payload["outer_folds"]
    else:
        # Deterministic fallback only if splits JSON missing (e.g. isolated unit test)
        raw_folds = []
        n_f = min(2, len(subjects))
        for f in range(n_f):
            te = [s for i, s in enumerate(subjects) if i % n_f == f]
            tr = [s for s in subjects if s not in te]
            inner = []
            if len(tr) >= 3:
                for k in range(3):
                    va_in = [s for i, s in enumerate(tr) if i % 3 == k]
                    tr_in = [s for s in tr if s not in va_in]
                    inner.append({"inner_fold": k, "train_subjects": tr_in, "val_subjects": va_in})
            elif len(tr) >= 2:
                inner.append({"inner_fold": 0, "train_subjects": tr[1:], "val_subjects": [tr[0]]})
            raw_folds.append({"outer_fold": f, "train_subjects": tr, "test_subjects": te, "inner_folds": inner})

    if max_outer_folds is not None:
        raw_folds = raw_folds[: max(1, int(max_outer_folds))]
    elif smoke_test:
        raw_folds = raw_folds[:1]

    sid_series = pd.Series(sid)
    folds: list[FoldView] = []
    for rf in raw_folds:
        tr_idx = np.flatnonzero(sid_series.isin(set(rf["train_subjects"])).to_numpy())
        te_idx = np.flatnonzero(sid_series.isin(set(rf["test_subjects"])).to_numpy())
        if tr_idx.size == 0 or te_idx.size == 0:
            continue
        inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
        for inf in rf.get("inner_folds", []):
            itr = np.flatnonzero(sid_series.isin(set(inf["train_subjects"])).to_numpy())
            iva = np.flatnonzero(sid_series.isin(set(inf["val_subjects"])).to_numpy())
            if itr.size > 0 and iva.size > 0:
                inner_splits.append((itr, iva))
        # Leak-free mean-predictor MAE denominators computed STRICTLY on outer train fold
        ref_mae = compute_mean_predictor_mae(
            sid[tr_idx], ep[tr_idx], y[tr_idx], scheme=scheme, epoch_sec=epoch_sec
        )
        folds.append(
            FoldView(
                outer_fold=int(rf["outer_fold"]),
                train_idx=tr_idx,
                test_idx=te_idx,
                inner_splits=inner_splits,
                ref_mae=ref_mae,
            )
        )

    return DREAMTDataBundle(
        X=X,
        y=y,
        subject_ids=sid,
        epoch_idx=ep,
        feature_names=feat_names,
        scheme=scheme,
        n_classes=n_classes,
        epoch_sec=epoch_sec,
        folds=folds,
    )


def _fit_predict_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    n_classes: int,
    class_weight: str | None,
    seed: int,
    n_jobs: int,
    n_estimators: int,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    max_bin: int = 255,
    force_col_wise: bool = False,
    subsample_for_bin: int = 50000,
    subsample: float = 0.8,
    subsample_freq: int = 0,
    colsample_bytree: float = 0.8,
    min_child_samples: int = 20,
) -> np.ndarray:
    present = np.unique(y_tr)
    if present.size == 1:
        out = np.zeros((X_va.shape[0], n_classes), dtype=np.float64)
        out[:, int(present[0])] = 1.0
        return out
    model = lgb.LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        num_class=n_classes if n_classes > 2 else None,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_bin=max_bin,
        force_col_wise=force_col_wise,
        subsample_for_bin=subsample_for_bin,
        subsample=subsample,
        subsample_freq=subsample_freq,
        colsample_bytree=colsample_bytree,
        min_child_samples=min_child_samples,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr)
        raw = np.asarray(model.predict_proba(X_va), dtype=np.float64)
    return _pad_probs(raw, np.asarray(model.classes_), n_classes)


def evaluate_mask_inner_cv(
    mask: np.ndarray,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    *,
    use_additive: bool = False,
    class_weight: str | None = None,
    n_estimators: int = 120,
    lgbm_n_jobs: int = 2,
    seed: int = 42,
    eval_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a single boolean feature mask via strictly nested inner subject-grouped CV."""
    ec = eval_cfg or {}
    m = repair_mask(mask, dag.registry)
    cols = np.flatnonzero(m)

    sid_parts: list[np.ndarray] = []
    ep_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []

    for inf_i, (itr, iva) in enumerate(fold.inner_splits):
        X_tr = bundle.X[itr][:, cols]
        X_va = bundle.X[iva][:, cols]
        p_va = _fit_predict_lgbm(
            X_tr,
            bundle.y[itr],
            X_va,
            n_classes=bundle.n_classes,
            class_weight=class_weight,
            seed=seed + inf_i * 17,
            n_jobs=lgbm_n_jobs,
            n_estimators=n_estimators,
            learning_rate=float(ec.get("learning_rate", 0.08)),
            num_leaves=int(ec.get("num_leaves", 31)),
            max_bin=int(ec.get("max_bin", 63)),
            force_col_wise=bool(ec.get("force_col_wise", True)),
            subsample_for_bin=int(ec.get("subsample_for_bin", 50000)),
            subsample=float(ec.get("subsample", 0.8)),
            subsample_freq=int(ec.get("subsample_freq", 1)),
            colsample_bytree=float(ec.get("colsample_bytree", 0.8)),
            min_child_samples=int(ec.get("min_child_samples", 40)),
        )
        sid_parts.append(bundle.subject_ids[iva])
        ep_parts.append(bundle.epoch_idx[iva])
        y_parts.append(bundle.y[iva])
        pred_parts.append(np.argmax(p_va, axis=1).astype(np.int64))

    sid_oof = np.concatenate(sid_parts)
    ep_oof = np.concatenate(ep_parts)
    y_oof = np.concatenate(y_parts)
    yp_oof = np.concatenate(pred_parts)

    metrics = compute_subject_and_pooled_metrics(
        sid_oof,
        ep_oof,
        y_oof,
        yp_oof,
        scheme=bundle.scheme,
        epoch_sec=bundle.epoch_sec,
        ref_mean_predictor_mae=fold.ref_mae,
    )
    k4 = float(metrics["pooled"]["cohen_kappa"])
    if not math.isfinite(k4):
        k4 = 0.0
    f1 = 1.0 - k4
    f2 = float(metrics["f2_composite_normalized_error"])
    if not math.isfinite(f2):
        f2 = 2.0

    bd = dag.evaluate(m)
    f3_dag = float(bd.f3_relative_energy)
    f3_add = float(additive_model.f3(m))
    f3 = f3_add if use_additive else f3_dag

    mcu_p = check_mcu_constraints(m, dag, primary_mcu)
    mcu_c = check_mcu_constraints(m, dag, comparison_mcu) if comparison_mcu is not None else None

    return {
        "mask_sha1": mask_sha1(m),
        "n_features": int(np.sum(m)),
        "kappa_4": round(k4, 6),
        "macro_f1": round(float(metrics["pooled"]["macro_f1"]), 6),
        "f1": round(f1, 6),
        "f2": round(f2, 6),
        "f3": round(f3, 6),
        "f3_dag": round(f3_dag, 6),
        "f3_additive": round(f3_add, 6),
        "energy_mj_per_epoch": round(float(bd.total_mj_per_epoch), 6),
        "active_sensors": list(bd.active_sensors),
        "n_active_dsp_nodes": len(bd.active_dsp_nodes),
        "mcu_primary_feasible": bool(mcu_p.is_feasible),
        "mcu_primary_violation": round(float(mcu_p.total_violation), 6),
        "mcu_comparison_feasible": bool(mcu_c.is_feasible) if mcu_c is not None else None,
        "mcu_comparison_violation": round(float(mcu_c.total_violation), 6) if mcu_c is not None else None,
        "class_weight": class_weight or "natural",
        "use_additive": bool(use_additive),
    }


def _materialize_f3(entry: dict[str, Any], *, use_additive: bool) -> dict[str, Any]:
    """Return a shallow copy of a shared-cache entry with active f3 set for DAG or additive."""
    out = dict(entry)
    out["f3"] = out["f3_additive"] if use_additive else out["f3_dag"]
    out["use_additive"] = bool(use_additive)
    return out


def _evaluate_batch(
    masks: Sequence[np.ndarray],
    cache: LRUFitnessCache,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    *,
    use_additive: bool,
    n_obj: int,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    seed: int,
    eval_cfg: dict[str, Any],
    heartbeat_tag: str,
    heartbeat_every_sec: float = 15.0,
) -> tuple[list[dict[str, Any]], int, int]:
    """Evaluate a batch of masks using shared cross-method LRU cache + unordered joblib Parallel.

    Cache is keyed strictly by `(outer_fold, bitmask_sha1)` (natural priors) so
    `f1`, `f2`, `kappa_4`, `macro_f1`, `tst_mae_min` are reused across `nsga2`,
    `moead`, `nsga2_additive`, `nsga2_no_night`, and `nsga2_no_mod_mut`, while
    `f3` is materialized instantaneously from `f3_dag` or `f3_additive`.

    Returns ``(results_aligned_to_masks, n_cross_cache_hits, n_new_unique_evals)``.
    """
    n_masks = len(masks)
    results: list[dict[str, Any] | None] = [None] * n_masks
    pending_by_hash: dict[str, tuple[np.ndarray, list[int]]] = {}
    n_hits = 0

    for i, raw_m in enumerate(masks):
        m = repair_mask(raw_m, dag.registry)
        h = mask_sha1(m)
        cached = cache.get(h)
        if cached is not None:
            results[i] = _materialize_f3(cached, use_additive=use_additive)
            n_hits += 1
        elif h in pending_by_hash:
            pending_by_hash[h][1].append(i)
            n_hits += 1
        else:
            pending_by_hash[h] = (m, [i])

    n_new = len(pending_by_hash)
    if n_new > 0:
        unique_items = list(pending_by_hash.items())
        workers = max(1, min(int(joblib_workers), n_new))

        def _worker(h_key: str, m_arr: np.ndarray) -> tuple[str, dict[str, Any]]:
            res = evaluate_mask_inner_cv(
                m_arr,
                bundle,
                fold,
                dag,
                additive_model,
                primary_mcu,
                comparison_mcu,
                use_additive=False,
                class_weight=eval_cfg.get("class_weight"),
                n_estimators=n_estimators,
                lgbm_n_jobs=lgbm_n_jobs,
                seed=seed,
                eval_cfg=eval_cfg,
            )
            return h_key, res

        show_inner_hb = n_new >= 4
        hb = ProgressHeartbeat(
            total=n_new,
            desc=f"{heartbeat_tag} batch",
            every_sec=heartbeat_every_sec,
            disable_tqdm=True,
        )
        try:
            gen_iter = Parallel(
                n_jobs=workers,
                prefer="threads",
                return_as="generator_unordered",
            )(delayed(_worker)(h_key, m_arr) for h_key, (m_arr, _idxs) in unique_items)
            for h_key, res in gen_iter:
                cache.put(h_key, res)
                mat = _materialize_f3(res, use_additive=use_additive)
                for idx in pending_by_hash[h_key][1]:
                    results[idx] = mat
                if show_inner_hb:
                    hb.update(
                        1,
                        extra_kv=f"k4={mat['kappa_4']:.3f} f3={mat['f3']:.3f} k={mat['n_features']}",
                    )
        finally:
            hb.close()

    final_results = [r for r in results if r is not None]
    assert len(final_results) == n_masks
    return final_results, n_hits, n_new


def _extract_F_V(results: Sequence[dict[str, Any]], n_obj: int) -> tuple[np.ndarray, np.ndarray]:
    if n_obj == 2:
        F = np.array([[r["f1"], r["f3"]] for r in results], dtype=np.float64)
    else:
        F = np.array([[r["f1"], r["f2"], r["f3"]] for r in results], dtype=np.float64)
    V = np.array([r["mcu_primary_violation"] for r in results], dtype=np.float64)
    return F, V


def _cache_path(scratch_dir: Path, data_dir: Path, outer_fold: int, obj_mode: str = "shared") -> tuple[Path, Path]:
    # Always key shared cross-method cache strictly by outer_fold so nsga2, moead,
    # nsga2_additive, nsga2_no_night, and nsga2_no_mod_mut reuse identical inner-CV fits.
    _ = obj_mode
    return (
        scratch_dir / "search_cache" / f"cache_F{outer_fold}_shared.json",
        data_dir / "search_checkpoints" / f"cache_F{outer_fold}_shared.json",
    )


def _load_cache(scratch_dir: Path, data_dir: Path, outer_fold: int, obj_mode: str, max_size: int) -> LRUFitnessCache:
    p_scr, p_ckpt = _cache_path(scratch_dir, data_dir, outer_fold, obj_mode)
    if p_scr.is_file():
        return LRUFitnessCache.load(p_scr, max_size=max_size)
    if p_ckpt.is_file():
        return LRUFitnessCache.load(p_ckpt, max_size=max_size)
    return LRUFitnessCache(max_size=max_size)


def _save_cache(cache: LRUFitnessCache, scratch_dir: Path, data_dir: Path, outer_fold: int, obj_mode: str) -> None:
    p_scr, p_ckpt = _cache_path(scratch_dir, data_dir, outer_fold, obj_mode)
    cache.save_atomic(p_scr, scratch_dir)
    cache.save_atomic(p_ckpt, scratch_dir)


def _select_operating_point(
    archive_rows: list[dict[str, Any]],
    full_ref: dict[str, Any],
    *,
    kappa_tol: float = 0.02,
    f2_tol: float = 0.05,
    n_obj: int = 3,
) -> dict[str, Any]:
    """Pre-registered inner-fold operating-point selection rule (zero test peeking).

    Rule:
      1. Filter to MCU-feasible Pareto-front solutions.
      2. Prefer lowest-f3 point with kappa_4 >= k4_full - kappa_tol AND f2 <= f2_full + f2_tol.
      3. Fallback to knee point (min normalized Euclidean distance to ideal) if none qualify.
    """
    feas = [r for r in archive_rows if r.get("mcu_primary_feasible", True)]
    pool = feas if feas else list(archive_rows)
    if not pool:
        raise ValueError("Empty archive passed to _select_operating_point")

    F = np.array(
        [[r["f1"], r["f3"]] if n_obj == 2 else [r["f1"], r["f2"], r["f3"]] for r in pool],
        dtype=np.float64,
    )
    V = np.zeros(len(pool), dtype=np.float64)
    nd_idx = non_dominated_indices(F, V)
    nd_pool = [pool[int(i)] for i in nd_idx]

    k4_min = float(full_ref["kappa_4"]) - kappa_tol
    f2_max = float(full_ref["f2"]) + f2_tol

    qualified = [
        r for r in nd_pool
        if float(r["kappa_4"]) >= k4_min and float(r["f2"]) <= f2_max
    ]
    if qualified:
        chosen = min(qualified, key=lambda r: (float(r["f3"]), -float(r["kappa_4"])))
        return {
            **chosen,
            "selection_rule": "lowest_f3_within_tol",
            "fallback_used": False,
            "n_qualified": len(qualified),
        }

    # Knee fallback: min normalized distance to ideal point on the non-dominated front
    nd_F = F[nd_idx]
    mins = np.min(nd_F, axis=0)
    maxs = np.max(nd_F, axis=0)
    spans = np.maximum(maxs - mins, 1e-12)
    norm_F = (nd_F - mins[None, :]) / spans[None, :]
    dists = np.sqrt(np.sum(norm_F * norm_F, axis=1))
    knee_pos = int(np.argmin(dists))
    chosen = nd_pool[knee_pos]
    return {
        **chosen,
        "selection_rule": "knee_fallback",
        "fallback_used": True,
        "n_qualified": 0,
    }


def _evaluate_outer_test(
    mask: np.ndarray,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    dag: EnergyDAG,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    *,
    final_n_estimators: int,
    lgbm_n_jobs: int,
    seed: int,
    eval_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Retrain selected mask on full outer train fold, fit inner cal + HMM, evaluate ONCE on test."""
    m = repair_mask(mask, dag.registry)
    cols = np.flatnonzero(m)

    # Inner-fold calibration & HMM prior_power tuning (strictly on outer train fold)
    inner_temps: list[float] = []
    inner_val_raw: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CausalHMMSmoother]] = []
    for inf_i, (itr, iva) in enumerate(fold.inner_splits):
        p_va = _fit_predict_lgbm(
            bundle.X[itr][:, cols],
            bundle.y[itr],
            bundle.X[iva][:, cols],
            n_classes=bundle.n_classes,
            class_weight=None,
            seed=seed + inf_i * 31,
            n_jobs=lgbm_n_jobs,
            n_estimators=max(40, final_n_estimators // 2),
        )
        inner_temps.append(fit_temperature_scaling(p_va, bundle.y[iva]))
        hmm_in = CausalHMMSmoother(n_classes=bundle.n_classes, laplace=1.0, prior_power=0.0).fit(
            bundle.subject_ids[itr], bundle.epoch_idx[itr], bundle.y[itr]
        )
        inner_val_raw.append((bundle.subject_ids[iva], bundle.epoch_idx[iva], bundle.y[iva], p_va, hmm_in))

    temp_opt = float(np.median(inner_temps)) if inner_temps else 1.0
    hmm_base = CausalHMMSmoother(n_classes=bundle.n_classes, laplace=1.0, prior_power=0.0).fit(
        bundle.subject_ids[fold.train_idx],
        bundle.epoch_idx[fold.train_idx],
        bundle.y[fold.train_idx],
    )
    if inner_val_raw:
        inner_val_cal = [
            (s, e, yv, apply_temperature_scaling(pv, temp_opt), hi)
            for s, e, yv, pv, hi in inner_val_raw
        ]
        pp_cal, damp_cal, _ = tune_hmm_prior_power(
            inner_val_cal,
            scheme=bundle.scheme,
            epoch_sec=bundle.epoch_sec,
            prior_power_grid=(0.0, 0.15, 0.30, 0.50),
            trans_damping_grid=(0.0, 0.25),
        )
        hmm_tuned = hmm_base.with_hyperparams(prior_power=pp_cal, trans_damping=damp_cal)
    else:
        pp_cal, damp_cal = 0.0, 0.0
        hmm_tuned = hmm_base

    # Retrain on full outer train fold, evaluate ONCE on outer test fold
    raw_te = _fit_predict_lgbm(
        bundle.X[fold.train_idx][:, cols],
        bundle.y[fold.train_idx],
        bundle.X[fold.test_idx][:, cols],
        n_classes=bundle.n_classes,
        class_weight=None,
        seed=seed,
        n_jobs=lgbm_n_jobs,
        n_estimators=final_n_estimators,
    )
    cal_te = apply_temperature_scaling(raw_te, temp_opt)
    pred_cal = np.argmax(cal_te, axis=1).astype(np.int64)
    hmm_probs_te, pred_hmm = apply_smoother_by_subject(
        bundle.subject_ids[fold.test_idx],
        bundle.epoch_idx[fold.test_idx],
        cal_te,
        method="causal_hmm_forward",
        hmm=hmm_tuned,
    )

    res_cal = compute_subject_and_pooled_metrics(
        bundle.subject_ids[fold.test_idx],
        bundle.epoch_idx[fold.test_idx],
        bundle.y[fold.test_idx],
        pred_cal,
        scheme=bundle.scheme,
        epoch_sec=bundle.epoch_sec,
        probs=cal_te,
        ref_mean_predictor_mae=fold.ref_mae,
    )
    res_hmm = compute_subject_and_pooled_metrics(
        bundle.subject_ids[fold.test_idx],
        bundle.epoch_idx[fold.test_idx],
        bundle.y[fold.test_idx],
        pred_hmm,
        scheme=bundle.scheme,
        epoch_sec=bundle.epoch_sec,
        probs=hmm_probs_te,
        ref_mean_predictor_mae=fold.ref_mae,
    )
    bd = dag.evaluate(m)
    mcu_p = check_mcu_constraints(m, dag, primary_mcu)
    mcu_c = check_mcu_constraints(m, dag, comparison_mcu) if comparison_mcu is not None else None

    return {
        "n_features": int(np.sum(m)),
        "active_sensors": list(bd.active_sensors),
        "f3_dag": round(float(bd.f3_relative_energy), 6),
        "energy_mj_per_epoch": round(float(bd.total_mj_per_epoch), 6),
        "projected_battery_nights": round(float(bd.projected_battery_nights), 2),
        "mcu_primary_feasible": bool(mcu_p.is_feasible),
        "mcu_comparison_feasible": bool(mcu_c.is_feasible) if mcu_c is not None else None,
        "temperature": round(temp_opt, 4),
        "hmm_prior_power": float(pp_cal),
        "hmm_trans_damping": float(damp_cal),
        "cal_per_epoch": {
            "kappa_4": res_cal["pooled"]["cohen_kappa"],
            "macro_f1": res_cal["pooled"]["macro_f1"],
            "f1": round(1.0 - float(res_cal["pooled"]["cohen_kappa"]), 6),
            "f2": res_cal["f2_composite_normalized_error"],
            "brier": res_cal["calibration"]["brier"],
            "ece": res_cal["calibration"]["ece"],
            "tst_mae_min": res_cal["endpoint_mae"].get("tst_min"),
        },
        "cal_hmm_fwd": {
            "kappa_4": res_hmm["pooled"]["cohen_kappa"],
            "macro_f1": res_hmm["pooled"]["macro_f1"],
            "f1": round(1.0 - float(res_hmm["pooled"]["cohen_kappa"]), 6),
            "f2": res_hmm["f2_composite_normalized_error"],
            "brier": res_hmm["calibration"]["brier"],
            "ece": res_hmm["calibration"]["ece"],
            "tst_mae_min": res_hmm["endpoint_mae"].get("tst_min"),
        },
    }


def _run_nsga2_single(
    *,
    method: str,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    fold_pos: int,
    n_folds: int,
    seed: int,
    seed_pos: int,
    n_seeds: int,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    pop_size: int,
    n_gen: int,
    p_cross: float,
    p_mod: float,
    p_bit: float | None,
    use_additive: bool,
    n_obj: int,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    checkpoint_every_gen: int = 1,
    heartbeat_every_sec: float = 15.0,
) -> dict[str, Any]:
    """Run one resumable (method, outer_fold, seed) NSGA-II trajectory."""
    obj_mode = f"add_{n_obj}obj" if use_additive else f"dag_{n_obj}obj"
    tag = f"{method.upper()} F{fold.outer_fold}/{n_folds} S{seed_pos + 1}/{n_seeds}"
    ckpt_path = data_dir / "search_checkpoints" / f"{method}_F{fold.outer_fold}_S{seed}.json"

    cache = _load_cache(
        scratch_dir, data_dir, fold.outer_fold, obj_mode, int(eval_cfg.get("cache_max_size", 50000))
    )
    blocks = build_feature_blocks(dag.registry)
    rng = np.random.default_rng(seed * 1009 + fold.outer_fold * 97)

    # Resume check
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("completed", False) and int(ck.get("pop_size", -1)) == pop_size and int(ck.get("n_gen", -1)) == n_gen:
            print(f"[{_now_hms()}] [{tag}] RESUME skip (already completed, evals={ck['total_evals']}, cache_hit={ck['cache_hit_pct']:.1f}%)", flush=True)
            return ck
        if int(ck.get("pop_size", -1)) == pop_size and int(ck.get("n_gen", -1)) == n_gen and ck.get("population"):
            start_gen = int(ck["last_completed_gen"]) + 1
            pop = [_bitstr_to_mask(s) for s in ck["population"]]
            pop_res = list(ck["pop_results"])
            archive_map: dict[str, dict[str, Any]] = dict(ck.get("archive_map", {}))
            history: list[dict[str, Any]] = list(ck.get("history", []))
            total_evals = int(ck.get("total_evals", 0))
            unique_evals = int(ck.get("unique_evals", 0))
            prior_elapsed = float(ck.get("elapsed_sec", 0.0))
            print(f"[{_now_hms()}] [{tag}] RESUME from gen {start_gen}/{n_gen} (cache={len(cache)} entries)", flush=True)
        else:
            start_gen = 0
            pop = []
            pop_res = []
            archive_map = {}
            history = []
            total_evals = 0
            unique_evals = 0
            prior_elapsed = 0.0
    else:
        start_gen = 0
        pop = []
        pop_res = []
        archive_map = {}
        history = []
        total_evals = 0
        unique_evals = 0
        prior_elapsed = 0.0

    t0 = time.perf_counter()

    # Track both per-method logical hits and cross-method wall-clock hits
    method_seen_hashes: set[str] = set(archive_map.keys())
    within_method_hits = 0
    cross_method_hits = 0

    # Initial population (gen 0)
    if start_gen == 0:
        pop = build_seeded_population(pop_size, dag, rng)
        for m_arr in pop:
            h_m = mask_sha1(repair_mask(m_arr, dag.registry))
            if h_m in method_seen_hashes:
                within_method_hits += 1
            else:
                method_seen_hashes.add(h_m)
        pop_res, n_hits, n_new = _evaluate_batch(
            pop, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
            use_additive=use_additive, n_obj=n_obj, n_estimators=n_estimators,
            joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
            eval_cfg=eval_cfg, heartbeat_tag=tag, heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(pop)
        unique_evals += n_new
        cross_method_hits += n_hits
        for m_arr, r in zip(pop, pop_res):
            archive_map[r["mask_sha1"]] = {**r, "mask_bits": _mask_to_bitstr(m_arr)}
        start_gen = 1

    F, V = _extract_F_V(pop_res, n_obj)
    fronts = fast_non_dominated_sort(F, V)
    ranks = np.zeros(len(pop), dtype=np.int64)
    crowd = np.zeros(len(pop), dtype=np.float64)
    for r_idx, fr in enumerate(fronts):
        cd = crowding_distance(F, fr)
        for pos, i in enumerate(fr):
            ranks[i] = r_idx
            crowd[i] = cd[pos]

    # Evolution loop
    for gen in range(start_gen, n_gen + 1):
        # Generate offspring
        offspring: list[np.ndarray] = []
        while len(offspring) < pop_size:
            i1 = binary_tournament_select(ranks, crowd, rng)
            i2 = binary_tournament_select(ranks, crowd, rng)
            c1, c2 = uniform_crossover(pop[i1], pop[i2], rng, p_cross=p_cross)
            c1 = mutate_mask(c1, blocks, rng, p_mod=p_mod, p_bit=p_bit, registry=dag.registry)
            c2 = mutate_mask(c2, blocks, rng, p_mod=p_mod, p_bit=p_bit, registry=dag.registry)
            offspring.append(c1)
            if len(offspring) < pop_size:
                offspring.append(c2)

        for m_arr in offspring:
            h_m = mask_sha1(repair_mask(m_arr, dag.registry))
            if h_m in method_seen_hashes:
                within_method_hits += 1
            else:
                method_seen_hashes.add(h_m)

        off_res, n_hits, n_new = _evaluate_batch(
            offspring, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
            use_additive=use_additive, n_obj=n_obj, n_estimators=n_estimators,
            joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
            eval_cfg=eval_cfg, heartbeat_tag=f"{tag} g{gen}", heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(offspring)
        unique_evals += n_new
        cross_method_hits += n_hits
        for m_arr, r in zip(offspring, off_res):
            archive_map[r["mask_sha1"]] = {**r, "mask_bits": _mask_to_bitstr(m_arr)}

        # Environmental selection (mu + lambda)
        comb_pop = pop + offspring
        comb_res = pop_res + off_res
        comb_F, comb_V = _extract_F_V(comb_res, n_obj)
        comb_fronts = fast_non_dominated_sort(comb_F, comb_V)

        next_idx: list[int] = []
        next_ranks: list[int] = []
        next_crowd: list[float] = []
        for r_idx, fr in enumerate(comb_fronts):
            cd = crowding_distance(comb_F, fr)
            if len(next_idx) + len(fr) <= pop_size:
                for pos, i in enumerate(fr):
                    next_idx.append(i)
                    next_ranks.append(r_idx)
                    next_crowd.append(float(cd[pos]))
            else:
                need = pop_size - len(next_idx)
                order = np.argsort(-cd)
                for p_i in order[:need]:
                    next_idx.append(fr[int(p_i)])
                    next_ranks.append(r_idx)
                    next_crowd.append(float(cd[int(p_i)]))
                break

        pop = [comb_pop[i] for i in next_idx]
        pop_res = [comb_res[i] for i in next_idx]
        F, V = _extract_F_V(pop_res, n_obj)
        ranks = np.asarray(next_ranks, dtype=np.int64)
        crowd = np.asarray(next_crowd, dtype=np.float64)

        nd = non_dominated_indices(F, V)
        best_k4 = max(float(pop_res[i]["kappa_4"]) for i in range(len(pop_res)))
        min_f3 = min(float(pop_res[int(i)]["f3"]) for i in nd) if nd.size > 0 else float("nan")
        elapsed = prior_elapsed + (time.perf_counter() - t0)
        gens_done = gen
        rate = gens_done / max(elapsed, 1e-6)
        eta = (n_gen - gen) / rate if rate > 0 else float("nan")
        cache_hit_pct = 100.0 * max(0, cross_method_hits) / max(total_evals, 1)
        within_hit_pct = 100.0 * max(0, within_method_hits) / max(total_evals, 1)

        gen_row = {
            "gen": gen,
            "evals": total_evals,
            "unique_evals": unique_evals,
            "within_method_cache_hit_pct": round(within_hit_pct, 2),
            "cross_method_cache_hit_pct": round(cache_hit_pct, 2),
            "cache_hit_pct": round(cache_hit_pct, 2),
            "best_k4": round(best_k4, 5),
            "min_f3": round(min_f3, 5),
            "front_sz": int(nd.size),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(gen_row)

        print(
            _format_gen_heartbeat(
                tag=tag,
                gen=gen,
                n_gen=n_gen,
                evals=total_evals,
                cache_hit_pct=cache_hit_pct,
                best_k4=best_k4,
                min_f3=min_f3,
                front_sz=int(nd.size),
                elapsed_sec=elapsed,
                eta_sec=eta,
            ),
            flush=True,
        )
        _update_live_progress(
            output_dir,
            scratch_dir,
            {
                "method": method,
                "outer_fold": fold.outer_fold,
                "fold_progress": f"{fold_pos + 1}/{n_folds}",
                "seed": seed,
                "seed_progress": f"{seed_pos + 1}/{n_seeds}",
                "gen": gen,
                "n_gen": n_gen,
                "total_evals": total_evals,
                "unique_evals": unique_evals,
                "cache_hit_pct": round(cache_hit_pct, 2),
                "best_k4": round(best_k4, 5),
                "min_f3": round(min_f3, 5),
                "front_sz": int(nd.size),
                "elapsed_sec": round(elapsed, 2),
                "eta_sec": round(eta, 2) if math.isfinite(eta) else None,
            },
        )

        if gen % max(1, checkpoint_every_gen) == 0 or gen == n_gen:
            _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, obj_mode)
            ckpt_payload = {
                "method": method,
                "outer_fold": fold.outer_fold,
                "seed": seed,
                "pop_size": pop_size,
                "n_gen": n_gen,
                "n_obj": n_obj,
                "p_mod": p_mod,
                "use_additive": use_additive,
                "last_completed_gen": gen,
                "completed": (gen == n_gen),
                "total_evals": total_evals,
                "unique_evals": unique_evals,
                "cache_hit_pct": round(cache_hit_pct, 2),
                "elapsed_sec": round(elapsed, 3),
                "population": [_mask_to_bitstr(m) for m in pop],
                "pop_results": pop_res,
                "archive_map": archive_map,
                "history": history,
            }
            atomic_save_json(ckpt_payload, ckpt_path, scratch_dir, indent=None, sort_keys=False)

    # Extract final non-dominated archive from all evaluated unique masks in this run
    all_rows = list(archive_map.values())
    all_F, all_V = _extract_F_V(all_rows, n_obj)
    nd_idx = non_dominated_indices(all_F, all_V)
    pareto_rows = [all_rows[int(i)] for i in nd_idx]
    elapsed_final = prior_elapsed + (time.perf_counter() - t0)
    cache_hit_pct = 100.0 * max(0, cross_method_hits) / max(total_evals, 1)
    within_hit_pct = 100.0 * max(0, within_method_hits) / max(total_evals, 1)

    ckpt_final = {
        "method": method,
        "outer_fold": fold.outer_fold,
        "seed": seed,
        "pop_size": pop_size,
        "n_gen": n_gen,
        "n_obj": n_obj,
        "p_mod": p_mod,
        "use_additive": use_additive,
        "last_completed_gen": n_gen,
        "completed": True,
        "total_evals": total_evals,
        "unique_evals": unique_evals,
        "within_method_cache_hit_pct": round(within_hit_pct, 2),
        "cross_method_cache_hit_pct": round(cache_hit_pct, 2),
        "cache_hit_pct": round(cache_hit_pct, 2),
        "elapsed_sec": round(elapsed_final, 3),
        "population": [_mask_to_bitstr(m) for m in pop],
        "pop_results": pop_res,
        "pareto_rows": pareto_rows,
        "archive_map": archive_map,
        "history": history,
    }
    _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, obj_mode)
    atomic_save_json(ckpt_final, ckpt_path, scratch_dir, indent=None, sort_keys=False)
    return ckpt_final


def _generate_simplex_weights(n: int, n_obj: int = 3) -> np.ndarray:
    """Generate roughly n well-spread weight vectors on the (n_obj-1)-simplex."""
    if n_obj == 2:
        t = np.linspace(0.0, 1.0, max(2, n))
        return np.column_stack([t, 1.0 - t])
    # Lattice points with H chosen so C(H+2, 2) >= n
    H = 1
    while (H + 2) * (H + 1) // 2 < n:
        H += 1
    pts: list[list[float]] = []
    for i in range(H + 1):
        for j in range(H + 1 - i):
            k = H - i - j
            pts.append([i / H, j / H, k / H])
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] > n:
        pick = np.linspace(0, arr.shape[0] - 1, n, dtype=int)
        arr = arr[pick]
    return np.maximum(arr, 1e-4)


def _run_moead_single(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    fold_pos: int,
    n_folds: int,
    seed: int,
    seed_pos: int,
    n_seeds: int,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    pop_size: int,
    n_gen: int,
    n_neighbors: int,
    p_cross: float,
    p_mod: float,
    p_bit: float | None,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    heartbeat_every_sec: float = 15.0,
) -> dict[str, Any]:
    """Run one MOEA/D (Tchebycheff decomposition) trajectory with matched eval budget."""
    obj_mode = "dag_3obj"
    tag = f"MOEAD F{fold.outer_fold}/{n_folds} S{seed_pos + 1}/{n_seeds}"
    ckpt_path = data_dir / "search_checkpoints" / f"moead_F{fold.outer_fold}_S{seed}.json"
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("completed", False) and int(ck.get("pop_size", -1)) == pop_size and int(ck.get("n_gen", -1)) == n_gen:
            print(f"[{_now_hms()}] [{tag}] RESUME skip (completed)", flush=True)
            return ck

    cache = _load_cache(
        scratch_dir, data_dir, fold.outer_fold, obj_mode, int(eval_cfg.get("cache_max_size", 50000))
    )
    blocks = build_feature_blocks(dag.registry)
    rng = np.random.default_rng(seed * 1013 + fold.outer_fold * 89)
    weights = _generate_simplex_weights(pop_size, n_obj=3)
    T = max(2, min(n_neighbors, pop_size))
    w_dists = np.sqrt(np.sum((weights[:, None, :] - weights[None, :, :]) ** 2, axis=2))
    neighbors = np.argsort(w_dists, axis=1)[:, :T]

    t0 = time.perf_counter()
    pop = build_seeded_population(pop_size, dag, rng)
    pop_res, _, n_new = _evaluate_batch(
        pop, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
        use_additive=False, n_obj=3, n_estimators=n_estimators,
        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
        eval_cfg=eval_cfg, heartbeat_tag=tag, heartbeat_every_sec=heartbeat_every_sec,
    )
    total_evals = len(pop)
    unique_evals = n_new
    F, V = _extract_F_V(pop_res, 3)
    z_ideal = np.min(F, axis=0)
    archive_map: dict[str, dict[str, Any]] = {
        r["mask_sha1"]: {**r, "mask_bits": _mask_to_bitstr(m)} for m, r in zip(pop, pop_res)
    }
    history: list[dict[str, Any]] = []

    def _tcheb(f_vec: np.ndarray, w_vec: np.ndarray) -> float:
        return float(np.max(w_vec * np.abs(f_vec - z_ideal)))

    for gen in range(1, n_gen + 1):
        offspring: list[np.ndarray] = []
        for i in range(pop_size):
            nbs = neighbors[i]
            p1_i, p2_i = int(rng.choice(nbs)), int(rng.choice(nbs))
            c1, _ = uniform_crossover(pop[p1_i], pop[p2_i], rng, p_cross=p_cross)
            c1 = mutate_mask(c1, blocks, rng, p_mod=p_mod, p_bit=p_bit, registry=dag.registry)
            offspring.append(c1)

        off_res, _, n_new = _evaluate_batch(
            offspring, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
            eval_cfg=eval_cfg, heartbeat_tag=f"{tag} g{gen}", heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(offspring)
        unique_evals += n_new
        off_F, off_V = _extract_F_V(off_res, 3)
        z_ideal = np.minimum(z_ideal, np.min(off_F, axis=0))

        for i in range(pop_size):
            archive_map[off_res[i]["mask_sha1"]] = {**off_res[i], "mask_bits": _mask_to_bitstr(offspring[i])}
            for j in neighbors[i]:
                f_new, v_new = off_F[i], float(off_V[i])
                f_old, v_old = F[j], float(V[j])
                replace = False
                if v_new <= 0.0 and v_old > 0.0:
                    replace = True
                elif v_new > 0.0 and v_old > 0.0:
                    replace = v_new < v_old
                elif v_new <= 0.0 and v_old <= 0.0:
                    replace = _tcheb(f_new, weights[j]) < _tcheb(f_old, weights[j])
                if replace:
                    pop[j] = offspring[i]
                    pop_res[j] = off_res[i]
                    F[j] = f_new
                    V[j] = v_new

        nd = non_dominated_indices(F, V)
        best_k4 = max(float(r["kappa_4"]) for r in pop_res)
        min_f3 = min(float(pop_res[int(i)]["f3"]) for i in nd) if nd.size > 0 else float("nan")
        elapsed = time.perf_counter() - t0
        eta = (n_gen - gen) * (elapsed / max(gen, 1))
        cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
        history.append({
            "gen": gen, "evals": total_evals, "unique_evals": unique_evals,
            "cache_hit_pct": round(cache_hit_pct, 2), "best_k4": round(best_k4, 5),
            "min_f3": round(min_f3, 5), "front_sz": int(nd.size), "elapsed_sec": round(elapsed, 2),
        })
        print(
            _format_gen_heartbeat(
                tag=tag, gen=gen, n_gen=n_gen, evals=total_evals,
                cache_hit_pct=cache_hit_pct, best_k4=best_k4, min_f3=min_f3,
                front_sz=int(nd.size), elapsed_sec=elapsed, eta_sec=eta,
            ),
            flush=True,
        )
        _update_live_progress(
            output_dir, scratch_dir,
            {
                "method": "moead", "outer_fold": fold.outer_fold,
                "fold_progress": f"{fold_pos + 1}/{n_folds}", "seed": seed,
                "gen": gen, "n_gen": n_gen, "total_evals": total_evals,
                "unique_evals": unique_evals, "cache_hit_pct": round(cache_hit_pct, 2),
                "best_k4": round(best_k4, 5), "min_f3": round(min_f3, 5),
                "front_sz": int(nd.size), "elapsed_sec": round(elapsed, 2),
                "eta_sec": round(eta, 2),
            },
        )

    all_rows = list(archive_map.values())
    all_F, all_V = _extract_F_V(all_rows, 3)
    nd_idx = non_dominated_indices(all_F, all_V)
    pareto_rows = [all_rows[int(i)] for i in nd_idx]
    elapsed_final = time.perf_counter() - t0
    cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)

    res_out = {
        "method": "moead", "outer_fold": fold.outer_fold, "seed": seed,
        "pop_size": pop_size, "n_gen": n_gen, "completed": True,
        "total_evals": total_evals, "unique_evals": unique_evals,
        "cache_hit_pct": round(cache_hit_pct, 2), "elapsed_sec": round(elapsed_final, 3),
        "pareto_rows": pareto_rows, "history": history,
    }
    _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, obj_mode)
    atomic_save_json(res_out, ckpt_path, scratch_dir, indent=None, sort_keys=False)
    return res_out


def _run_mogwo_single(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    fold_pos: int,
    n_folds: int,
    seed: int,
    seed_pos: int,
    n_seeds: int,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    pop_size: int,
    n_gen: int,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    heartbeat_every_sec: float = 15.0,
) -> dict[str, Any]:
    """Optional Binary MO-GWO with V-shaped transfer ``|tanh(v)|`` and crowding archive."""
    obj_mode = "dag_3obj"
    tag = f"MOGWO F{fold.outer_fold}/{n_folds} S{seed_pos + 1}/{n_seeds}"
    cache = _load_cache(
        scratch_dir, data_dir, fold.outer_fold, obj_mode, int(eval_cfg.get("cache_max_size", 50000))
    )
    rng = np.random.default_rng(seed * 1021 + fold.outer_fold * 83)
    t0 = time.perf_counter()

    pop = build_seeded_population(pop_size, dag, rng)
    pop_res, _, n_new = _evaluate_batch(
        pop, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
        use_additive=False, n_obj=3, n_estimators=n_estimators,
        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
        eval_cfg=eval_cfg, heartbeat_tag=tag, heartbeat_every_sec=heartbeat_every_sec,
    )
    total_evals = len(pop)
    unique_evals = n_new
    archive_map: dict[str, dict[str, Any]] = {
        r["mask_sha1"]: {**r, "mask_bits": _mask_to_bitstr(m)} for m, r in zip(pop, pop_res)
    }
    history: list[dict[str, Any]] = []

    for gen in range(1, n_gen + 1):
        a = 2.0 * (1.0 - gen / max(n_gen, 1))
        F, V = _extract_F_V(pop_res, 3)
        nd = non_dominated_indices(F, V)
        leaders = nd if nd.size >= 3 else np.arange(len(pop))
        cd = crowding_distance(F, leaders.tolist()) if leaders.size > 0 else np.ones(1)
        order = np.argsort(-cd)
        l_idx = [int(leaders[order[k % len(order)]]) for k in range(3)]
        alpha_x = pop[l_idx[0]].astype(np.float64)
        beta_x = pop[l_idx[1]].astype(np.float64)
        delta_x = pop[l_idx[2]].astype(np.float64)

        next_pop: list[np.ndarray] = []
        for i in range(pop_size):
            x_cur = pop[i].astype(np.float64)
            step = np.zeros_like(x_cur)
            for lx in (alpha_x, beta_x, delta_x):
                A = 2.0 * a * rng.random(x_cur.size) - a
                C = 2.0 * rng.random(x_cur.size)
                D = np.abs(C * lx - x_cur)
                step += (lx - A * D)
            x_cont = step / 3.0
            prob_flip = np.abs(np.tanh(x_cont))
            flips = rng.random(x_cur.size) < prob_flip
            m_new = pop[i].copy()
            m_new[flips] = ~m_new[flips]
            next_pop.append(repair_mask(m_new, dag.registry))

        next_res, _, n_new = _evaluate_batch(
            next_pop, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
            eval_cfg=eval_cfg, heartbeat_tag=f"{tag} g{gen}", heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(next_pop)
        unique_evals += n_new
        for m_arr, r in zip(next_pop, next_res):
            archive_map[r["mask_sha1"]] = {**r, "mask_bits": _mask_to_bitstr(m_arr)}
        pop, pop_res = next_pop, next_res
        F, V = _extract_F_V(pop_res, 3)
        nd = non_dominated_indices(F, V)
        best_k4 = max(float(r["kappa_4"]) for r in pop_res)
        min_f3 = min(float(pop_res[int(i)]["f3"]) for i in nd) if nd.size > 0 else float("nan")
        elapsed = time.perf_counter() - t0
        eta = (n_gen - gen) * (elapsed / max(gen, 1))
        cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
        history.append({
            "gen": gen, "evals": total_evals, "unique_evals": unique_evals,
            "cache_hit_pct": round(cache_hit_pct, 2), "best_k4": round(best_k4, 5),
            "min_f3": round(min_f3, 5), "front_sz": int(nd.size), "elapsed_sec": round(elapsed, 2),
        })
        print(
            _format_gen_heartbeat(
                tag=tag, gen=gen, n_gen=n_gen, evals=total_evals,
                cache_hit_pct=cache_hit_pct, best_k4=best_k4, min_f3=min_f3,
                front_sz=int(nd.size), elapsed_sec=elapsed, eta_sec=eta,
            ),
            flush=True,
        )

    all_rows = list(archive_map.values())
    all_F, all_V = _extract_F_V(all_rows, 3)
    nd_idx = non_dominated_indices(all_F, all_V)
    pareto_rows = [all_rows[int(i)] for i in nd_idx]
    elapsed_final = time.perf_counter() - t0
    cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
    _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, obj_mode)
    return {
        "method": "mogwo", "outer_fold": fold.outer_fold, "seed": seed,
        "pop_size": pop_size, "n_gen": n_gen, "completed": True,
        "total_evals": total_evals, "unique_evals": unique_evals,
        "cache_hit_pct": round(cache_hit_pct, 2), "elapsed_sec": round(elapsed_final, 3),
        "pareto_rows": pareto_rows, "history": history,
    }


def _run_random_search(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    fold_pos: int,
    n_folds: int,
    seed: int,
    target_unique_evals: int,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    batch_size: int,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    heartbeat_every_sec: float = 15.0,
) -> dict[str, Any]:
    """Matched-budget Random Search (stratified non-optical + uniform mix)."""
    obj_mode = "dag_3obj"
    tag = f"RANDOM F{fold.outer_fold}/{n_folds}"
    cache = _load_cache(
        scratch_dir, data_dir, fold.outer_fold, obj_mode, int(eval_cfg.get("cache_max_size", 50000))
    )
    rng = np.random.default_rng(seed * 1031 + fold.outer_fold * 71)
    t0 = time.perf_counter()

    # Stratified + uniform pool sized to exact target unique budget
    masks = build_seeded_population(max(5, target_unique_evals), dag, rng, include_random_tail=True)
    archive_map: dict[str, dict[str, Any]] = {}
    n_batches = max(1, math.ceil(len(masks) / max(1, batch_size)))
    total_evals = 0
    unique_evals = 0

    for b in range(n_batches):
        lo = b * batch_size
        hi = min(len(masks), (b + 1) * batch_size)
        batch = masks[lo:hi]
        b_res, _, n_new = _evaluate_batch(
            batch, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
            eval_cfg=eval_cfg, heartbeat_tag=f"{tag} b{b + 1}", heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(batch)
        unique_evals += n_new
        for m_arr, r in zip(batch, b_res):
            archive_map[r["mask_sha1"]] = {**r, "mask_bits": _mask_to_bitstr(m_arr)}
        all_rows = list(archive_map.values())
        all_F, all_V = _extract_F_V(all_rows, 3)
        nd = non_dominated_indices(all_F, all_V)
        best_k4 = max(float(r["kappa_4"]) for r in all_rows)
        min_f3 = min(float(all_rows[int(i)]["f3"]) for i in nd) if nd.size > 0 else float("nan")
        elapsed = time.perf_counter() - t0
        eta = (n_batches - (b + 1)) * (elapsed / max(b + 1, 1))
        cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
        print(
            _format_gen_heartbeat(
                tag=tag, gen=b + 1, n_gen=n_batches, evals=total_evals,
                cache_hit_pct=cache_hit_pct, best_k4=best_k4, min_f3=min_f3,
                front_sz=int(nd.size), elapsed_sec=elapsed, eta_sec=eta,
            ),
            flush=True,
        )

    all_rows = list(archive_map.values())
    all_F, all_V = _extract_F_V(all_rows, 3)
    nd_idx = non_dominated_indices(all_F, all_V)
    pareto_rows = [all_rows[int(i)] for i in nd_idx]
    elapsed_final = time.perf_counter() - t0
    cache_hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
    _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, obj_mode)
    return {
        "method": "random", "outer_fold": fold.outer_fold, "seed": seed,
        "completed": True, "total_evals": total_evals, "unique_evals": unique_evals,
        "cache_hit_pct": round(cache_hit_pct, 2), "elapsed_sec": round(elapsed_final, 3),
        "pareto_rows": pareto_rows,
    }


def _select_under_energy_budget(
    scores: np.ndarray,
    dag: EnergyDAG,
    budget_frac: float,
    *,
    cost_aware: bool = False,
) -> np.ndarray:
    """Greedy subset builder respecting ``E(x) / E(1) <= budget_frac``."""
    n_feat = dag.n_features
    selected = np.zeros(n_feat, dtype=np.bool_)
    remaining = set(range(n_feat))
    order_fallback = np.argsort(-scores)

    while remaining:
        cur_f3 = dag.f3(selected) if np.any(selected) else 0.0
        best_j = -1
        best_val = -np.inf
        for j in remaining:
            cand = selected.copy()
            cand[j] = True
            new_f3 = dag.f3(cand)
            if new_f3 > budget_frac + 1e-12:
                continue
            if cost_aware:
                delta_e = max(new_f3 - cur_f3, 1e-6)
                val = float(scores[j]) / delta_e
            else:
                val = float(scores[j])
            if val > best_val:
                best_val = val
                best_j = j
        if best_j < 0:
            break
        selected[best_j] = True
        remaining.remove(best_j)

    if not np.any(selected):
        # Fallback: pick top non-optical feature or lowest-cost ACC feature
        selected[int(order_fallback[0])] = True
    return repair_mask(selected, dag.registry)


def _run_single_obj_baselines(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    dag: EnergyDAG,
    additive_model: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comparison_mcu: MCUProfile | None,
    budgets: Sequence[float],
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    seed: int,
    eval_cfg: dict[str, Any],
    scratch_dir: Path,
    data_dir: Path,
) -> dict[str, Any]:
    """Budgeted mRMR, L1/elastic-net logistic importance, and cost-aware Greedy MI/Delta-E.

    All feature rankings are fitted STRICTLY on outer training fold only (zero leakage).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + fold.outer_fold * 13)
    tr = fold.train_idx
    X_tr_raw = bundle.X[tr]
    y_tr = bundle.y[tr]

    # Subsample deterministically for fast MI computation if >15k rows
    if X_tr_raw.shape[0] > 15000:
        sub_i = rng.choice(X_tr_raw.shape[0], size=15000, replace=False)
        X_mi = X_tr_raw[sub_i]
        y_mi = y_tr[sub_i]
    else:
        X_mi = X_tr_raw
        y_mi = y_tr

    imp = SimpleImputer(strategy="median")
    X_mi_imp = imp.fit_transform(X_mi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi = np.maximum(mutual_info_classif(X_mi_imp, y_mi, random_state=seed), 0.0)

    # mRMR score (using correlation redundancy against already-selected features)
    corr = np.abs(np.corrcoef(X_mi_imp, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    mrmr_scores = mi.copy()
    picked: list[int] = []
    avail = set(range(dag.n_features))
    while avail:
        best_j = -1
        best_s = -np.inf
        for j in avail:
            red = float(np.mean(corr[j, picked])) if picked else 0.0
            s = float(mi[j]) - red
            if s > best_s:
                best_s = s
                best_j = j
        picked.append(best_j)
        avail.remove(best_j)
        # Convert rank position into strictly decreasing score
        mrmr_scores[best_j] = float(dag.n_features - len(picked) + 1)

    # L1/elastic-net logistic importance
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_mi_imp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(
            alpha=5.0, l1_ratio=1.0, solver="saga", max_iter=200, random_state=seed
        )
        clf.fit(X_sc, y_mi)
    l1_scores = np.mean(np.abs(clf.coef_), axis=0)

    masks: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for method_name, sc, c_aware in (
        ("mrmr", mrmr_scores, False),
        ("l1_elasticnet", l1_scores, False),
        ("greedy_mi_deltae", mi + 1e-6, True),
    ):
        for b in budgets:
            m = _select_under_energy_budget(sc, dag, float(b), cost_aware=c_aware)
            masks.append(m)
            meta.append({"method": method_name, "budget_frac": float(b)})

    cache = _load_cache(
        scratch_dir, data_dir, fold.outer_fold, "dag_3obj", int(eval_cfg.get("cache_max_size", 50000))
    )
    res_list, _, n_new = _evaluate_batch(
        masks, cache, bundle, fold, dag, additive_model, primary_mcu, comparison_mcu,
        use_additive=False, n_obj=3, n_estimators=n_estimators,
        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
        eval_cfg=eval_cfg, heartbeat_tag=f"SINGLE_OBJ F{fold.outer_fold}",
    )
    _save_cache(cache, scratch_dir, data_dir, fold.outer_fold, "dag_3obj")

    rows: list[dict[str, Any]] = []
    for mt, m_arr, r in zip(meta, masks, res_list):
        rows.append({**mt, **r, "mask_bits": _mask_to_bitstr(m_arr)})
        print(
            f"[{_now_hms()}] [SINGLE_OBJ F{fold.outer_fold}] {mt['method']}@{int(100*mt['budget_frac'])}% "
            f"| k={r['n_features']} k4={r['kappa_4']:.3f} f2={r['f2']:.3f} f3={r['f3']:.4f}",
            flush=True,
        )

    return {
        "outer_fold": fold.outer_fold,
        "rows": rows,
        "unique_evals": n_new,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_mc_sensitivity_empirical_archive(
    archive_masks: Sequence[np.ndarray],
    dag: EnergyDAG,
    *,
    n_draws: int = 500,
    perturb_frac: float = 0.50,
    seed: int = 42,
) -> dict[str, Any]:
    """Independent per-component ±50% Monte Carlo sensitivity over the empirical Pareto archive.

    Perturbs each sensor AFE, PPG LED drive, each of the 13 shared DSP nodes,
    and MCU eps_op/eps_cmp/sleep_power INDEPENDENTLY (NOT global scaling).
    Reports pairwise rank flips among near-Pareto masks separately from the
    3 canonical tiers (acc_only, non_optical, full_set).
    """
    rng = np.random.default_rng(seed)
    canon = dag.canonical_masks()
    tier_masks = [canon["acc_only"], canon["non_optical"], canon["full_set"]]

    # Deduplicate archive masks
    uniq: dict[str, np.ndarray] = {}
    for m in archive_masks:
        mb = np.asarray(m, dtype=np.bool_)
        uniq[mask_sha1(mb)] = mb
    arch = list(uniq.values())
    n_arch = len(arch)

    def _draw_energies(mask_list: Sequence[np.ndarray], draw_rng: np.random.Generator) -> np.ndarray:
        lo, hi = 1.0 - perturb_frac, 1.0 + perturb_frac
        s_scale = {s: float(draw_rng.uniform(lo, hi)) for s in SENSOR_FRONTS}
        led_scale = float(draw_rng.uniform(lo, hi))
        dsp_scale = draw_rng.uniform(lo, hi, size=len(dag.dsp_nodes))
        op_scale = float(draw_rng.uniform(lo, hi))
        cmp_scale = float(draw_rng.uniform(lo, hi))
        idle_scale = float(draw_rng.uniform(lo, hi))

        out = np.zeros(len(mask_list), dtype=np.float64)
        for i, m in enumerate(mask_list):
            if not np.any(m):
                out[i] = dag.idle_mj * idle_scale
                continue
            z_s = np.any(dag.feat_to_sensor[m], axis=0)
            z_p = np.any(dag.feat_to_dsp[m], axis=0)
            e_ppg = (
                dag.sensor_afe_mj["PPG"] * s_scale["PPG"] + dag.ppg_led_mj * led_scale
                if z_s[dag.sensor_to_idx["PPG"]]
                else 0.0
            )
            e_low = sum(
                dag.sensor_afe_mj[s] * s_scale[s]
                for s in LOW_POWER_SENSORS
                if z_s[dag.sensor_to_idx[s]]
            )
            e_dsp = float(np.sum(dag.dsp_energy_mj[z_p] * dsp_scale[z_p]))
            e_feat = float(np.sum(dag.feat_energy_mj[m])) * op_scale
            e_clf = dag.clf_energy_mj * cmp_scale
            out[i] = e_ppg + e_low + e_dsp + e_feat + e_clf + dag.idle_mj * idle_scale
        return out

    base_tier = np.array([dag.energy_mj(m) for m in tier_masks], dtype=np.float64)
    base_arch = np.array([dag.energy_mj(m) for m in arch], dtype=np.float64) if n_arch > 0 else np.zeros(0)

    tier_taus: list[float] = []
    tier_exact_surv = 0
    arch_taus: list[float] = []
    arch_pair_flip_rates: list[float] = []

    n_pairs = n_arch * (n_arch - 1) // 2
    base_signs = np.sign(base_arch[:, None] - base_arch[None, :]) if n_arch >= 2 else np.zeros((0, 0))
    tri_i, tri_j = np.triu_indices(n_arch, k=1) if n_arch >= 2 else (np.zeros(0, dtype=int), np.zeros(0, dtype=int))

    # Identify within-tier pairs sharing the EXACT same active sensor set z_s(x)
    arch_sensor_sets: list[tuple[bool, ...]] = [
        tuple(bool(v) for v in np.any(dag.feat_to_sensor[m], axis=0)) if np.any(m) else tuple(False for _ in SENSOR_FRONTS)
        for m in arch
    ]
    same_tier_mask = np.array(
        [arch_sensor_sets[int(i)] == arch_sensor_sets[int(j)] for i, j in zip(tri_i, tri_j)],
        dtype=bool,
    ) if n_arch >= 2 else np.zeros(0, dtype=bool)
    n_within_tier_pairs = int(np.sum(same_tier_mask))
    within_tier_flip_rates: list[float] = []

    for _ in range(n_draws):
        dt = _draw_energies(tier_masks, rng)
        tau_t, _ = kendalltau(base_tier, dt)
        tier_taus.append(float(tau_t) if math.isfinite(tau_t) else 1.0)
        if np.array_equal(np.argsort(base_tier), np.argsort(dt)):
            tier_exact_surv += 1

        if n_arch >= 2:
            da = _draw_energies(arch, rng)
            tau_a, _ = kendalltau(base_arch, da)
            arch_taus.append(float(tau_a) if math.isfinite(tau_a) else 1.0)
            new_signs = np.sign(da[:, None] - da[None, :])
            flipped_vec = base_signs[tri_i, tri_j] != new_signs[tri_i, tri_j]
            flips = int(np.sum(flipped_vec))
            arch_pair_flip_rates.append(flips / max(n_pairs, 1))
            if n_within_tier_pairs > 0:
                within_tier_flip_rates.append(int(np.sum(flipped_vec[same_tier_mask])) / n_within_tier_pairs)

    return {
        "n_draws": int(n_draws),
        "perturb_frac": float(perturb_frac),
        "mode": "independent_per_component",
        "canonical_tiers": {
            "n_masks": len(tier_masks),
            "mean_tau": round(float(np.mean(tier_taus)), 5),
            "p5_tau": round(float(np.percentile(tier_taus, 5)), 5),
            "exact_rank_survival_pct": round(100.0 * tier_exact_surv / max(n_draws, 1), 2),
        },
        "empirical_pareto_archive": {
            "n_unique_masks": n_arch,
            "n_pairs": int(n_pairs),
            "n_within_tier_pairs": int(n_within_tier_pairs),
            "mean_tau": round(float(np.mean(arch_taus)), 5) if arch_taus else None,
            "p5_tau": round(float(np.percentile(arch_taus, 5)), 5) if arch_taus else None,
            "overall_flip_pct": round(100.0 * float(np.mean(arch_pair_flip_rates)), 2) if arch_pair_flip_rates else None,
            "overall_p95_flip_pct": round(100.0 * float(np.percentile(arch_pair_flip_rates, 95)), 2) if arch_pair_flip_rates else None,
            "within_tier_flip_pct": round(100.0 * float(np.mean(within_tier_flip_rates)), 2) if within_tier_flip_rates else None,
            "within_tier_p95_flip_pct": round(100.0 * float(np.percentile(within_tier_flip_rates, 95)), 2) if within_tier_flip_rates else None,
        },
    }


def benchmark_single_fit(
    config_path: Path,
    *,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Benchmark parallel layouts (16x1, 12x1, 8x2), 10-mask Spearman rank fidelity, and total wall time."""
    enable_live_console()
    cfg = load_yaml_file(config_path)
    energy_cfg = load_yaml_file(Path(cfg.get("energy_config", "configs/energy.yaml")))
    primary_mcu = MCUProfile.from_yaml(cfg.get("primary_mcu_profile", "configs/mcu_profiles/nrf52840.yaml"))
    comp_mcu = MCUProfile.from_yaml(cfg.get("comparison_mcu_profile", "configs/mcu_profiles/apollo4.yaml"))
    dag = EnergyDAG(energy_cfg, primary_mcu)
    additive = AdditiveEnergyModel(dag)

    features_parquet = data_dir / "features" / "dreamt_causal_features.parquet"
    splits_json = output_dir / "splits" / "dreamt_cv_splits.json"
    bundle = load_dreamt_bundle(
        features_parquet=features_parquet,
        splits_json=splits_json,
        scheme=str(cfg.get("scheme", "primary_4class")),
        epoch_sec=int(cfg.get("epoch_sec", 30)),
        max_outer_folds=1,
    )
    search_lgbm = dict(cfg.get("search_lgbm", {}))
    fast_n_est = int(search_lgbm.get("n_estimators", 60))
    full_eval_cfg = {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_bin": 255,
        "force_col_wise": False,
        "subsample_for_bin": 50000,
        "subsample": 0.8,
        "subsample_freq": 0,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "class_weight": None,
    }
    seed = int(cfg.get("seed", 42))

    # 1. Parallel layout sweep on Fold 0: 16x1 vs 12x1 vs 8x2 (<=16 threads total)
    rng = np.random.default_rng(42)
    batch_masks = build_seeded_population(16, dag, rng)
    layout_results: list[dict[str, Any]] = []
    for jw, lj in ((16, 1), (12, 1), (8, 2)):
        tmp_cache = LRUFitnessCache(max_size=100)
        t0 = time.perf_counter()
        _evaluate_batch(
            batch_masks, tmp_cache, bundle, bundle.folds[0], dag, additive, primary_mcu, comp_mcu,
            use_additive=False, n_obj=3, n_estimators=fast_n_est, joblib_workers=jw,
            lgbm_n_jobs=lj, seed=seed, eval_cfg=search_lgbm, heartbeat_tag=f"BENCH_{jw}x{lj}",
            heartbeat_every_sec=15.0,
        )
        dt = time.perf_counter() - t0
        eff = dt / len(batch_masks)
        layout_results.append({
            "layout": f"{jw}x{lj}",
            "joblib_workers": jw,
            "lgbm_n_jobs": lj,
            "batch_size": len(batch_masks),
            "batch_wall_sec": round(dt, 3),
            "effective_sec_per_eval": round(eff, 3),
        })
        print(f"[{_now_hms()}] [BENCH] layout {jw}x{lj} | batch_16={dt:.2f}s | eff={eff:.3f}s/eval", flush=True)

    best_layout = min(layout_results, key=lambda d: d["effective_sec_per_eval"])
    eff_best = float(best_layout["effective_sec_per_eval"])

    # 2. 10-mask rank-fidelity check: search_lgbm vs full n_est=120
    fid_masks = build_seeded_population(10, dag, np.random.default_rng(99))
    fast_f1, fast_f2, full_f1, full_f2 = [], [], [], []
    tmp_fast = LRUFitnessCache(max_size=50)
    tmp_full = LRUFitnessCache(max_size=50)
    r_fast, _, _ = _evaluate_batch(
        fid_masks, tmp_fast, bundle, bundle.folds[0], dag, additive, primary_mcu, comp_mcu,
        use_additive=False, n_obj=3, n_estimators=fast_n_est,
        joblib_workers=best_layout["joblib_workers"], lgbm_n_jobs=best_layout["lgbm_n_jobs"],
        seed=seed, eval_cfg=search_lgbm, heartbeat_tag="FID_FAST",
    )
    r_full, _, _ = _evaluate_batch(
        fid_masks, tmp_full, bundle, bundle.folds[0], dag, additive, primary_mcu, comp_mcu,
        use_additive=False, n_obj=3, n_estimators=120,
        joblib_workers=best_layout["joblib_workers"], lgbm_n_jobs=best_layout["lgbm_n_jobs"],
        seed=seed, eval_cfg=full_eval_cfg, heartbeat_tag="FID_FULL",
    )
    for rf, ru in zip(r_fast, r_full):
        fast_f1.append(rf["f1"])
        fast_f2.append(rf["f2"])
        full_f1.append(ru["f1"])
        full_f2.append(ru["f2"])
    sp_f1 = float(spearmanr(fast_f1, full_f1).statistic)
    sp_f2 = float(spearmanr(fast_f2, full_f2).statistic)

    # 3. Total combined projected wall time for ALL 7 methods:
    #    nsga2, moead, random, single_obj, nsga2_no_night, nsga2_additive, nsga2_no_mod_mut
    def _project_all(pop: int, gen: int, seeds: int, folds: int = 5) -> dict[str, Any]:
        per_run = pop * (gen + 1)
        # 5 EA methods (nsga2, moead, A8a, A8b, A8c) x seeds x folds + random (1x matched/fold) + single_obj (~12/fold)
        ea_evals = 5 * folds * seeds * per_run
        rand_evals = folds * int(round(per_run * 0.65))
        single_evals = folds * 12
        total_logical = ea_evals + rand_evals + single_evals
        # Conservative vs optimistic cross-method + within-method unique fraction
        # (within-method ~35% hit; cross-method adds ~20-30% overlap on shared seeded/converged masks)
        uniq_45pct = total_logical * 0.55
        uniq_60pct = total_logical * 0.40
        return {
            "budget": f"pop={pop}, gen={gen}, seeds={seeds}, folds={folds}",
            "nsga2_only_evals": int(folds * seeds * per_run),
            "nsga2_only_est_min_35hit": round((folds * seeds * per_run * 0.65 * eff_best) / 60.0, 1),
            "all_7_methods_logical_evals": int(total_logical),
            "all_7_est_min_45pct_cross_hit": round((uniq_45pct * eff_best) / 60.0, 1),
            "all_7_est_hr_45pct_cross_hit": round((uniq_45pct * eff_best) / 3600.0, 2),
            "all_7_est_min_60pct_cross_hit": round((uniq_60pct * eff_best) / 60.0, 1),
            "all_7_est_hr_60pct_cross_hit": round((uniq_60pct * eff_best) / 3600.0, 2),
        }

    out = {
        "n_epochs": int(bundle.X.shape[0]),
        "n_features": int(bundle.X.shape[1]),
        "search_lgbm": search_lgbm,
        "layouts": layout_results,
        "fastest_layout": best_layout,
        "rank_fidelity_10_masks": {
            "n_masks": len(fid_masks),
            "fast_n_est": fast_n_est,
            "full_n_est": 120,
            "spearman_r_f1": round(sp_f1, 4),
            "spearman_r_f2": round(sp_f2, 4),
            "meets_target_0_90": bool(sp_f1 >= 0.90 and sp_f2 >= 0.90),
        },
        "projection_48_35_3": _project_all(48, 35, 3, 5),
        "projection_40_30_3": _project_all(40, 30, 3, 5),
    }
    print("=== Single-Fit & Multi-Fidelity Benchmark ===")
    print(json.dumps(out, indent=2), flush=True)
    return out


def run_mofs_stage(
    *,
    config_path: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    methods: Sequence[str] = ("nsga2",),
    smoke_test: bool = False,
    pop_override: int | None = None,
    gen_override: int | None = None,
    seeds_override: int | None = None,
    folds_override: int | None = None,
    include_mogwo: bool = False,
) -> dict[str, Any]:
    """Main entrypoint for Phase 3B Stage `optimize`."""
    enable_live_console()
    t_stage = time.perf_counter()

    cfg = load_yaml_file(config_path)
    energy_cfg = load_yaml_file(Path(cfg.get("energy_config", "configs/energy.yaml")))
    primary_mcu = MCUProfile.from_yaml(cfg.get("primary_mcu_profile", "configs/mcu_profiles/nrf52840.yaml"))
    comp_mcu = MCUProfile.from_yaml(cfg.get("comparison_mcu_profile", "configs/mcu_profiles/apollo4.yaml"))
    dag = EnergyDAG(energy_cfg, primary_mcu)
    additive = AdditiveEnergyModel(dag)

    # Always read source feature cache & splits from real DATA_DIR/OUTPUT_DIR
    # while routing smoke-test outputs to smoke_test subfolders!
    src_data_dir = data_dir.parent if (smoke_test and data_dir.name == "smoke_test") else data_dir
    src_out_dir = output_dir.parent if (smoke_test and output_dir.name == "smoke_test") else output_dir
    features_parquet = src_data_dir / "features" / "dreamt_causal_features.parquet"
    splits_json = src_out_dir / "splits" / "dreamt_cv_splits.json"

    s_cfg = dict(cfg.get("search", {}))
    sm_cfg = dict(cfg.get("smoke_test", {}))
    eval_cfg = dict(cfg.get("search_lgbm", cfg.get("evaluator", {})))
    eval_cfg.setdefault("cache_max_size", cfg.get("evaluator", {}).get("cache_max_size", 50000))
    eval_cfg.setdefault("heartbeat_every_sec", cfg.get("evaluator", {}).get("heartbeat_every_sec", 15.0))
    final_cfg = dict(cfg.get("final_lgbm", {}))
    ev_meta = dict(cfg.get("evaluator", {}))
    par_cfg = dict(cfg.get("parallel", {}))
    sel_cfg = dict(cfg.get("selection", {}))

    pop_size = int(pop_override or (sm_cfg.get("population_size", 8) if smoke_test else s_cfg.get("population_size", 48)))
    n_gen = int(gen_override or (sm_cfg.get("n_generations", 3) if smoke_test else s_cfg.get("n_generations", 35)))
    n_seeds = int(seeds_override or (sm_cfg.get("n_seeds", 1) if smoke_test else s_cfg.get("n_seeds", 3)))
    n_folds_req = int(folds_override or (sm_cfg.get("n_outer_folds", 1) if smoke_test else s_cfg.get("n_outer_folds", 5)))

    joblib_workers = cap_workers(min(int(par_cfg.get("joblib_workers", 16)), 16))
    lgbm_n_jobs = max(1, min(int(par_cfg.get("lgbm_n_jobs", 1)), 16 // max(joblib_workers, 1)))
    n_estimators = int(ev_meta.get("smoke_n_estimators", 30) if smoke_test else eval_cfg.get("n_estimators", 60))
    final_n_estimators = int(ev_meta.get("final_smoke_n_estimators", 40) if smoke_test else final_cfg.get("n_estimators", 200))
    base_seed = int(cfg.get("seed", 42))
    p_cross = float(s_cfg.get("crossover_prob", 0.90))
    p_mod_default = float(s_cfg.get("modality_mut_prob", 0.10))
    p_bit = s_cfg.get("bitflip_prob", None)
    p_bit = float(p_bit) if p_bit is not None else None
    ckpt_every = int(s_cfg.get("checkpoint_every_gen", 1))
    hb_every = float(eval_cfg.get("heartbeat_every_sec", 15.0))

    bundle = load_dreamt_bundle(
        features_parquet=features_parquet,
        splits_json=splits_json,
        scheme=str(cfg.get("scheme", "primary_4class")),
        epoch_sec=int(cfg.get("epoch_sec", 30)),
        max_outer_folds=n_folds_req,
        smoke_test=smoke_test,
    )

    method_list = list(methods)
    if include_mogwo and "mogwo" not in method_list:
        method_list.append("mogwo")

    print(
        f"[{_now_hms()}] [MOFS] start | methods={method_list} | folds={len(bundle.folds)} | "
        f"seeds={n_seeds} | pop={pop_size} | gen={n_gen} | n_est={n_estimators} | "
        f"workers={joblib_workers}x{lgbm_n_jobs} | smoke_test={smoke_test}",
        flush=True,
    )

    all_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in method_list}
    outer_test_records: list[dict[str, Any]] = []
    natural_vs_balanced_checks: list[dict[str, Any]] = []
    merged_archive_masks: list[np.ndarray] = []
    merged_archive_F3: list[np.ndarray] = []
    canon = dag.canonical_masks()

    for f_pos, fold in enumerate(bundle.folds):
        # Reference Full Set inner CV (cached for reuse)
        cache_ref = _load_cache(
            scratch_dir, data_dir, fold.outer_fold, "dag_3obj", int(eval_cfg.get("cache_max_size", 50000))
        )
        full_res_list, _, _ = _evaluate_batch(
            [canon["full_set"]], cache_ref, bundle, fold, dag, additive, primary_mcu, comp_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=1, lgbm_n_jobs=lgbm_n_jobs, seed=base_seed,
            eval_cfg=eval_cfg, heartbeat_tag=f"REF_FULL F{fold.outer_fold}",
        )
        full_ref = full_res_list[0]
        _save_cache(cache_ref, scratch_dir, data_dir, fold.outer_fold, "dag_3obj")

        nsga2_selected_mask: np.ndarray | None = None
        # Default matched budget = full EA per-seed budget pop * (gen + 1).
        # If completed NSGA-II checkpoints exist on disk for this fold (e.g. when
        # running run_mofs_comparators.py separately), match their exact unique_evals.
        nsga2_unique_evals_fold = pop_size * (n_gen + 1)
        ns_ckpts = sorted(
            (data_dir / "search_checkpoints").glob(f"nsga2_F{fold.outer_fold}_S*.json")
        )
        # Prefer base_seed checkpoint when present for deterministic matching
        preferred = data_dir / "search_checkpoints" / f"nsga2_F{fold.outer_fold}_S{base_seed}.json"
        if preferred.is_file():
            ns_ckpts = [preferred] + [p for p in ns_ckpts if p != preferred]
        for ck_p in ns_ckpts:
            try:
                ck_ns = json.loads(ck_p.read_text(encoding="utf-8"))
                if ck_ns.get("completed", False) and int(ck_ns.get("unique_evals", 0)) > pop_size:
                    nsga2_unique_evals_fold = int(ck_ns["unique_evals"])
                    break
            except Exception:
                continue

        for method in method_list:
            if method in ("nsga2", "nsga2_no_night", "nsga2_additive", "nsga2_no_mod_mut"):
                use_add = (method == "nsga2_additive")
                n_obj = 2 if (method == "nsga2_no_night") else 3
                p_mod = 0.0 if (method == "nsga2_no_mod_mut") else p_mod_default
                for s_pos in range(n_seeds):
                    seed_val = base_seed + s_pos * 100
                    run = _run_nsga2_single(
                        method=method, bundle=bundle, fold=fold, fold_pos=f_pos, n_folds=len(bundle.folds),
                        seed=seed_val, seed_pos=s_pos, n_seeds=n_seeds,
                        dag=dag, additive_model=additive, primary_mcu=primary_mcu, comparison_mcu=comp_mcu,
                        pop_size=pop_size, n_gen=n_gen, p_cross=p_cross, p_mod=p_mod, p_bit=p_bit,
                        use_additive=use_add, n_obj=n_obj, n_estimators=n_estimators,
                        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, eval_cfg=eval_cfg,
                        output_dir=output_dir, data_dir=data_dir, scratch_dir=scratch_dir,
                        checkpoint_every_gen=ckpt_every, heartbeat_every_sec=hb_every,
                    )
                    all_runs[method].append(run)
                    if method == "nsga2" and s_pos == 0:
                        nsga2_unique_evals_fold = max(int(run["unique_evals"]), pop_size)

                    prows = run.get("pareto_rows", [])
                    if prows:
                        for pr in prows:
                            merged_archive_masks.append(_bitstr_to_mask(pr["mask_bits"]))
                            merged_archive_F3.append(np.array([pr["f1"], pr["f2"], pr["f3_dag"]], dtype=np.float64))
                        sel = _select_operating_point(
                            prows, full_ref,
                            kappa_tol=float(sel_cfg.get("kappa_tol_vs_full", 0.02)),
                            f2_tol=float(sel_cfg.get("f2_tol_vs_full", 0.05)),
                            n_obj=n_obj,
                        )
                        sel_mask = _bitstr_to_mask(sel["mask_bits"])
                        if method == "nsga2" and nsga2_selected_mask is None:
                            nsga2_selected_mask = sel_mask
                        te_eval = _evaluate_outer_test(
                            sel_mask, bundle, fold, dag, primary_mcu, comp_mcu,
                            final_n_estimators=final_n_estimators, lgbm_n_jobs=lgbm_n_jobs,
                            seed=seed_val, eval_cfg=eval_cfg,
                        )
                        outer_test_records.append({
                            "method": method, "outer_fold": fold.outer_fold, "seed": seed_val,
                            "total_evals": run["total_evals"], "unique_evals": run["unique_evals"],
                            "cache_hit_pct": run["cache_hit_pct"], "elapsed_sec": run["elapsed_sec"],
                            "selection_rule": sel["selection_rule"], "fallback_used": sel["fallback_used"],
                            "inner_kappa_4": sel["kappa_4"], "inner_f2": sel["f2"], "inner_f3": sel["f3"],
                            "selected_mask_bits": sel["mask_bits"],
                            "outer_test": te_eval,
                        })

            elif method == "moead":
                for s_pos in range(n_seeds):
                    seed_val = base_seed + s_pos * 100
                    run = _run_moead_single(
                        bundle=bundle, fold=fold, fold_pos=f_pos, n_folds=len(bundle.folds),
                        seed=seed_val, seed_pos=s_pos, n_seeds=n_seeds,
                        dag=dag, additive_model=additive, primary_mcu=primary_mcu, comparison_mcu=comp_mcu,
                        pop_size=pop_size, n_gen=n_gen,
                        n_neighbors=int(cfg.get("moead", {}).get("n_neighbors", 12)),
                        p_cross=p_cross, p_mod=p_mod_default, p_bit=p_bit,
                        n_estimators=n_estimators, joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs,
                        eval_cfg=eval_cfg, output_dir=output_dir, data_dir=data_dir,
                        scratch_dir=scratch_dir, heartbeat_every_sec=hb_every,
                    )
                    all_runs[method].append(run)
                    prows = run.get("pareto_rows", [])
                    if prows:
                        for pr in prows:
                            merged_archive_masks.append(_bitstr_to_mask(pr["mask_bits"]))
                            merged_archive_F3.append(np.array([pr["f1"], pr["f2"], pr["f3_dag"]], dtype=np.float64))
                        sel = _select_operating_point(
                            prows, full_ref,
                            kappa_tol=float(sel_cfg.get("kappa_tol_vs_full", 0.02)),
                            f2_tol=float(sel_cfg.get("f2_tol_vs_full", 0.05)),
                        )
                        te_eval = _evaluate_outer_test(
                            _bitstr_to_mask(sel["mask_bits"]), bundle, fold, dag, primary_mcu, comp_mcu,
                            final_n_estimators=final_n_estimators, lgbm_n_jobs=lgbm_n_jobs,
                            seed=seed_val, eval_cfg=eval_cfg,
                        )
                        outer_test_records.append({
                            "method": method, "outer_fold": fold.outer_fold, "seed": seed_val,
                            "total_evals": run["total_evals"], "unique_evals": run["unique_evals"],
                            "cache_hit_pct": run["cache_hit_pct"], "elapsed_sec": run["elapsed_sec"],
                            "selection_rule": sel["selection_rule"], "fallback_used": sel["fallback_used"],
                            "inner_kappa_4": sel["kappa_4"], "inner_f2": sel["f2"], "inner_f3": sel["f3"],
                            "selected_mask_bits": sel["mask_bits"],
                            "outer_test": te_eval,
                        })

            elif method == "mogwo":
                for s_pos in range(n_seeds):
                    seed_val = base_seed + s_pos * 100
                    run = _run_mogwo_single(
                        bundle=bundle, fold=fold, fold_pos=f_pos, n_folds=len(bundle.folds),
                        seed=seed_val, seed_pos=s_pos, n_seeds=n_seeds,
                        dag=dag, additive_model=additive, primary_mcu=primary_mcu, comparison_mcu=comp_mcu,
                        pop_size=pop_size, n_gen=n_gen, n_estimators=n_estimators,
                        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, eval_cfg=eval_cfg,
                        output_dir=output_dir, data_dir=data_dir, scratch_dir=scratch_dir,
                        heartbeat_every_sec=hb_every,
                    )
                    all_runs[method].append(run)
                    for pr in run.get("pareto_rows", []):
                        merged_archive_masks.append(_bitstr_to_mask(pr["mask_bits"]))
                        merged_archive_F3.append(np.array([pr["f1"], pr["f2"], pr["f3_dag"]], dtype=np.float64))

            elif method == "random":
                run = _run_random_search(
                    bundle=bundle, fold=fold, fold_pos=f_pos, n_folds=len(bundle.folds),
                    seed=base_seed, target_unique_evals=nsga2_unique_evals_fold,
                    dag=dag, additive_model=additive, primary_mcu=primary_mcu, comparison_mcu=comp_mcu,
                    batch_size=pop_size, n_estimators=n_estimators,
                    joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, eval_cfg=eval_cfg,
                    output_dir=output_dir, data_dir=data_dir, scratch_dir=scratch_dir,
                    heartbeat_every_sec=hb_every,
                )
                all_runs[method].append(run)
                for pr in run.get("pareto_rows", []):
                    merged_archive_masks.append(_bitstr_to_mask(pr["mask_bits"]))
                    merged_archive_F3.append(np.array([pr["f1"], pr["f2"], pr["f3_dag"]], dtype=np.float64))

            elif method == "single_obj":
                budgets = [float(b) for b in cfg.get("single_obj_budgets", [0.05, 0.25, 0.50, 0.75])]
                run = _run_single_obj_baselines(
                    bundle=bundle, fold=fold, dag=dag, additive_model=additive,
                    primary_mcu=primary_mcu, comparison_mcu=comp_mcu,
                    budgets=budgets, n_estimators=n_estimators,
                    joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs,
                    seed=base_seed, eval_cfg=eval_cfg, scratch_dir=scratch_dir, data_dir=data_dir,
                )
                all_runs[method].append(run)
                for r in run.get("rows", []):
                    merged_archive_masks.append(_bitstr_to_mask(r["mask_bits"]))
                    merged_archive_F3.append(np.array([r["f1"], r["f2"], r["f3_dag"]], dtype=np.float64))
            else:
                raise ValueError(f"Unknown MOFS method: {method!r}")

        # Quick inner-fold consistency check: natural_prior vs balanced on Full Set and selected NSGA-II mask
        if nsga2_selected_mask is not None:
            for lbl, m_chk in (("full_set", canon["full_set"]), ("nsga2_selected", nsga2_selected_mask)):
                r_nat = evaluate_mask_inner_cv(
                    m_chk, bundle, fold, dag, additive, primary_mcu, comp_mcu,
                    class_weight=None, n_estimators=n_estimators, lgbm_n_jobs=lgbm_n_jobs,
                    seed=base_seed, eval_cfg=eval_cfg,
                )
                r_bal = evaluate_mask_inner_cv(
                    m_chk, bundle, fold, dag, additive, primary_mcu, comp_mcu,
                    class_weight="balanced", n_estimators=n_estimators, lgbm_n_jobs=lgbm_n_jobs,
                    seed=base_seed, eval_cfg=eval_cfg,
                )
                natural_vs_balanced_checks.append({
                    "outer_fold": fold.outer_fold,
                    "mask_label": lbl,
                    "n_features": int(np.sum(m_chk)),
                    "natural_k4": r_nat["kappa_4"],
                    "natural_f2": r_nat["f2"],
                    "balanced_k4": r_bal["kappa_4"],
                    "balanced_f2": r_bal["f2"],
                    "delta_f2_bal_minus_nat": round(r_bal["f2"] - r_nat["f2"], 5),
                })

    # Compute merged empirical reference front across ALL methods (DAG 3-obj space)
    if merged_archive_F3:
        M_F = np.vstack(merged_archive_F3)
        ref_idx = non_dominated_indices(M_F)
        ref_front = M_F[ref_idx]
    else:
        ref_front = np.zeros((0, 3), dtype=np.float64)

    # Shared global nadir HV reference point across merged empirical front of ALL methods
    # Never hardcode f2_ref = 1.0 (non-optical/ACC Pareto points can have f2 > 1.0)
    if ref_front.size > 0:
        max_f2 = float(np.max(ref_front[:, 1]))
        f2_ref = max(1.25, math.ceil(max_f2 * 1.05 * 20.0) / 20.0)
    else:
        f2_ref = 1.25
    ref_point = (1.0, f2_ref, 1.05)
    ref_box_vol = float(ref_point[0] * ref_point[1] * ref_point[2])
    hv_ref_raw = float(hypervolume(ref_front, ref=ref_point)) if ref_front.size > 0 else 0.0

    # Per-method aggregate metrics (HV, IGD, spread, Jaccard stability, evals, runtime)
    method_summaries: dict[str, Any] = {}
    for method, runs in all_runs.items():
        if not runs:
            continue
        if method == "single_obj":
            method_summaries[method] = {
                "n_folds": len(runs),
                "total_rows": sum(len(r.get("rows", [])) for r in runs),
                "elapsed_sec": round(sum(float(r.get("elapsed_sec", 0.0)) for r in runs), 3),
            }
            continue
        hvs: list[float] = []
        igds: list[float] = []
        spreads: list[float] = []
        sel_masks: list[np.ndarray] = []
        within_hits_list: list[float] = []
        cross_hits_list: list[float] = []
        tot_evals = 0
        uniq_evals = 0
        tot_sec = 0.0
        for r in runs:
            tot_evals += int(r.get("total_evals", 0))
            uniq_evals += int(r.get("unique_evals", 0))
            tot_sec += float(r.get("elapsed_sec", 0.0))
            if "within_method_cache_hit_pct" in r:
                within_hits_list.append(float(r["within_method_cache_hit_pct"]))
            if "cross_method_cache_hit_pct" in r:
                cross_hits_list.append(float(r["cross_method_cache_hit_pct"]))
            prows = r.get("pareto_rows", [])
            if prows:
                pF = np.array([[p["f1"], p["f2"], p["f3_dag"]] for p in prows], dtype=np.float64)
                hvs.append(hypervolume(pF, ref=ref_point))
                if ref_front.size > 0:
                    igds.append(compute_igd(pF, ref_front))
                spreads.append(compute_spread(pF))
        for rec in outer_test_records:
            if rec["method"] == method:
                sel_masks.append(_bitstr_to_mask(rec["selected_mask_bits"]))
        hit_pct = 100.0 * max(0, tot_evals - uniq_evals) / max(tot_evals, 1)
        hv_mean = float(np.mean(hvs)) if hvs else 0.0
        method_summaries[method] = {
            "n_runs": len(runs),
            "total_evals": tot_evals,
            "unique_evals": uniq_evals,
            "within_method_cache_hit_pct": round(float(np.mean(within_hits_list)), 2) if within_hits_list else round(hit_pct, 2),
            "cross_method_cache_hit_pct": round(float(np.mean(cross_hits_list)), 2) if cross_hits_list else round(hit_pct, 2),
            "cache_hit_pct": round(hit_pct, 2),
            "elapsed_sec": round(tot_sec, 3),
            "hv_mean": round(hv_mean, 5),
            "hv_norm": round(hv_mean / max(ref_box_vol, 1e-12), 5),
            "igd_mean": round(float(np.mean(igds)), 5) if igds else None,
            "spread_mean": round(float(np.mean(spreads)), 5) if spreads else None,
            "jaccard_stability": round(jaccard_stability(sel_masks), 4) if sel_masks else None,
        }

    # Independent per-component ±50% MC sensitivity over empirical Pareto archive
    mc_cfg = dict(cfg.get("mc_sensitivity", {}))
    mc_res = run_mc_sensitivity_empirical_archive(
        merged_archive_masks,
        dag,
        n_draws=int(mc_cfg.get("n_draws", 500)),
        perturb_frac=float(mc_cfg.get("perturb_frac", 0.50)),
        seed=base_seed,
    )

    # Save heavy archives atomically to DATA_DIR/search/
    search_data_dir = data_dir / "search"
    archive_rows_flat: list[dict[str, Any]] = []
    for method, runs in all_runs.items():
        for r in runs:
            for pr in r.get("pareto_rows", []) or r.get("rows", []):
                archive_rows_flat.append({
                    "method": pr.get("method", method),
                    "outer_fold": r.get("outer_fold"),
                    "seed": r.get("seed"),
                    "mask_sha1": pr.get("mask_sha1"),
                    "n_features": pr.get("n_features"),
                    "kappa_4": pr.get("kappa_4"),
                    "macro_f1": pr.get("macro_f1"),
                    "f1": pr.get("f1"),
                    "f2": pr.get("f2"),
                    "f3": pr.get("f3"),
                    "f3_dag": pr.get("f3_dag"),
                    "energy_mj_per_epoch": pr.get("energy_mj_per_epoch"),
                    "mcu_primary_feasible": pr.get("mcu_primary_feasible"),
                    "mcu_comparison_feasible": pr.get("mcu_comparison_feasible"),
                    "mask_bits": pr.get("mask_bits"),
                })
    archive_parquet = search_data_dir / f"mofs_archive_{'_'.join(method_list)}.parquet"
    if archive_rows_flat:
        atomic_save_parquet(pd.DataFrame(archive_rows_flat), archive_parquet, scratch_dir, index=False)

    # Compact summary to OUTPUT_DIR/search/
    search_out_dir = output_dir / "search"
    summary = {
        "stage": "optimize",
        "smoke_test": smoke_test,
        "methods": method_list,
        "budget": {
            "pop_size": pop_size,
            "n_generations": n_gen,
            "n_seeds": n_seeds,
            "n_outer_folds": len(bundle.folds),
            "n_estimators": n_estimators,
            "joblib_workers": joblib_workers,
            "lgbm_n_jobs": lgbm_n_jobs,
        },
        "hv_ref_point": [round(float(x), 4) for x in ref_point],
        "ref_hv_3d": round(hv_ref_raw, 5),
        "ref_hv_norm": round(hv_ref_raw / max(ref_box_vol, 1e-12), 5),
        "merged_ref_front_size": int(ref_front.shape[0]),
        "method_summaries": method_summaries,
        "natural_vs_balanced_check": natural_vs_balanced_checks,
        "mc_sensitivity_empirical_archive": mc_res,
        "outer_test_records": outer_test_records,
        "archive_parquet": str(archive_parquet) if archive_rows_flat else None,
        "runtime_sec": round(time.perf_counter() - t_stage, 3),
    }
    summary_path = search_out_dir / f"mofs_summary_{'_'.join(method_list)}.json"
    atomic_save_json(summary, summary_path, scratch_dir, indent=2)
    summary["summary_json"] = str(summary_path)

    _update_live_progress(
        output_dir, scratch_dir,
        {
            "status": "completed",
            "methods": method_list,
            "runtime_sec": summary["runtime_sec"],
            "summary_json": str(summary_path),
        },
    )
    print(
        f"[{_now_hms()}] [MOFS] DONE | methods={method_list} | elapsed={_format_duration(summary['runtime_sec'])} | summary={summary_path}",
        flush=True,
    )
    return summary
