"""MOFS v2.2 Benchmark: Equal-Budget Random Search, CAFS-Inspired & Classical Comparators.

Addresses all v1.0.0 multi-objective optimization critiques on DREAMT without
re-running the ~23 h NSGA-II / MOEA/D sweeps:
  1. Reuses saved v1.0.0 checkpoints under `DATA_DIR/search_checkpoints/`
     (`nsga2`, `moead`, `nsga2_no_night`, `nsga2_additive`, `nsga2_no_mod_mut`).
  2. Runs equal-budget Random Search (`3 seeds x 5 outer folds x 1,728 = 25,920`
     total evaluations), eliminating v1.0.0's 8,239 1-seed asymmetry.
  3. Adds CAFS-inspired cost-aware greedy forward selection (citing CAFS,
     IEEE TBME 2022, while contrasting our shared-cost 13-node DAG, sleep-
     specific night objectives, and cold-start warm-up accounting).
  4. Adds scalarized Greedy Energy-Aware DAG forward selection sweeping
     `alpha in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]`.
  5. Adds classical selectors: mRMR, MI top-k, L1-penalized top-k, and RFE
     for `k in {5, 10, 15, 20, 30, 45}`.
  6. Computes unified multi-indicator Pareto benchmark (HV per-seed mean±SD and
     3-seed union, IGD+, additive epsilon indicator, pairwise C-metric,
     convergence curves, runtime, and Raw/Modality/DSP-node Jaccard stability)
     under a single shared objective normalization and nadir reference point.
"""
from __future__ import annotations

import datetime
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.energy.dag import (
    AdditiveEnergyModel,
    EnergyDAG,
    MCUProfile,
    load_yaml_file,
)
from src.search.indicators import (
    build_unified_reference,
    cafs_marginal_gain,
    compute_coverage,
    compute_three_level_jaccard,
    evaluate_front_indicators,
    extract_convergence_curve,
)
from src.search.mofs import (
    DREAMTDataBundle,
    FoldView,
    _bitstr_to_mask,
    _evaluate_batch,
    _extract_F_V,
    _format_gen_heartbeat,
    _mask_to_bitstr,
    _select_operating_point,
    load_dreamt_bundle,
)
from src.search.operators import (
    LRUFitnessCache,
    build_seeded_population,
    mask_sha1,
    non_dominated_indices,
    repair_mask,
)
from src.utils.io_atomic import atomic_save_bytes, atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers
from src.utils.progress import ProgressHeartbeat, _format_duration, enable_live_console

CAFS_CITATION_NOTE = (
    "Inspired by CAFS (Cost-Aware Feature Selection, IEEE TBME 2022). "
    "Key differences here: (1) shared-cost 13-node Energy DAG capturing submodular "
    "sensor + DSP sharing instead of independent per-feature costs; (2) sleep-specific "
    "night-level staging/TST composite error objective f2; (3) cold-start optical "
    "warm-up and dwell-amortized buffer-fill state cost accounting in the cascade."
)

V1_REUSED_METHODS: tuple[str, ...] = (
    "nsga2",
    "moead",
    "nsga2_no_night",
    "nsga2_additive",
    "nsga2_no_mod_mut",
)

CLASSICAL_K_GRID: tuple[int, ...] = (5, 10, 15, 20, 30, 45)
GREEDY_ALPHA_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _now_hms() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _v2_cache_path(scratch_dir: Path, data_dir: Path, outer_fold: int) -> tuple[Path, Path]:
    return (
        scratch_dir / "search_v2_cache" / f"cache_F{outer_fold}_v2.json",
        data_dir / "search_v2" / "cache" / f"cache_F{outer_fold}_v2.json",
    )


def _load_v2_cache(
    scratch_dir: Path,
    data_dir: Path,
    src_data_dir: Path,
    outer_fold: int,
    max_size: int = 80000,
) -> LRUFitnessCache:
    """Load v2 cache if present; otherwise seed read-only from v1.0.0 shared cache."""
    p_scr, p_ckpt = _v2_cache_path(scratch_dir, data_dir, outer_fold)
    if p_scr.is_file():
        return LRUFitnessCache.load(p_scr, max_size=max_size)
    if p_ckpt.is_file():
        return LRUFitnessCache.load(p_ckpt, max_size=max_size)
    v1_cache = src_data_dir / "search_checkpoints" / f"cache_F{outer_fold}_shared.json"
    if v1_cache.is_file():
        cache = LRUFitnessCache.load(v1_cache, max_size=max_size)
        cache.reset_counters()
        return cache
    return LRUFitnessCache(max_size=max_size)


def _save_v2_cache(
    cache: LRUFitnessCache,
    scratch_dir: Path,
    data_dir: Path,
    outer_fold: int,
) -> None:
    p_scr, p_ckpt = _v2_cache_path(scratch_dir, data_dir, outer_fold)
    cache.save_atomic(p_scr, scratch_dir)
    cache.save_atomic(p_ckpt, scratch_dir)


def _update_v2_live_progress(
    output_dir: Path,
    scratch_dir: Path,
    payload: dict[str, Any],
) -> None:
    status = {
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        **payload,
    }
    atomic_save_json(status, output_dir / "search_v2" / "live_progress.json", scratch_dir, indent=2)


def _extract_pareto_rows(archive_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(archive_map.values())
    if not rows:
        return []
    F = np.array([[r["f1"], r["f2"], r["f3_dag"]] for r in rows], dtype=np.float64)
    V = np.array([r.get("mcu_primary_violation", 0.0) for r in rows], dtype=np.float64)
    nd_idx = non_dominated_indices(F, V)
    return [rows[int(i)] for i in nd_idx]


def _run_random_eq_single(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    fold_pos: int,
    n_folds: int,
    seed: int,
    seed_pos: int,
    n_seeds: int,
    target_evals: int,
    batch_size: int,
    dag: EnergyDAG,
    additive: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comp_mcu: MCUProfile | None,
    cache: LRUFitnessCache,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    heartbeat_every_sec: float = 15.0,
) -> dict[str, Any]:
    """Resumable equal-budget Random Search for one (outer_fold, seed)."""
    tag = f"RAND_EQ F{fold.outer_fold}/{n_folds} S{seed_pos + 1}/{n_seeds}"
    ckpt_path = data_dir / "search_v2" / "checkpoints" / f"random_eq25920_F{fold.outer_fold}_S{seed}.json"

    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("completed", False) and int(ck.get("target_evals", -1)) == target_evals:
            print(
                f"[{_now_hms()}] [{tag}] RESUME skip (completed, evals={ck['total_evals']})",
                flush=True,
            )
            return ck

    rng = np.random.default_rng(seed * 1031 + fold.outer_fold * 71 + 17)
    masks = build_seeded_population(max(5, target_evals), dag, rng, include_random_tail=True)

    archive_map: dict[str, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []
    start_batch = 0
    total_evals = 0
    unique_evals = 0
    prior_elapsed = 0.0

    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(ck.get("target_evals", -1)) == target_evals and ck.get("archive_map"):
            start_batch = int(ck.get("last_completed_batch", -1)) + 1
            archive_map = dict(ck["archive_map"])
            history = list(ck.get("history", []))
            total_evals = int(ck.get("total_evals", 0))
            unique_evals = int(ck.get("unique_evals", 0))
            prior_elapsed = float(ck.get("elapsed_sec", 0.0))
            print(f"[{_now_hms()}] [{tag}] RESUME from batch {start_batch}", flush=True)

    n_batches = max(1, math.ceil(len(masks) / max(1, batch_size)))
    t0 = time.perf_counter()

    for b in range(start_batch, n_batches):
        lo = b * batch_size
        hi = min(len(masks), (b + 1) * batch_size)
        batch = masks[lo:hi]
        b_res, _, n_new = _evaluate_batch(
            batch,
            cache,
            bundle,
            fold,
            dag,
            additive,
            primary_mcu,
            comp_mcu,
            use_additive=False,
            n_obj=3,
            n_estimators=n_estimators,
            joblib_workers=joblib_workers,
            lgbm_n_jobs=lgbm_n_jobs,
            seed=seed,
            eval_cfg=eval_cfg,
            heartbeat_tag=f"{tag} b{b + 1}/{n_batches}",
            heartbeat_every_sec=heartbeat_every_sec,
        )
        total_evals += len(batch)
        unique_evals += n_new
        for m_arr, r in zip(batch, b_res):
            archive_map[r["mask_sha1"]] = {**r, "mask_bits": _mask_to_bitstr(m_arr)}

        pareto_now = _extract_pareto_rows(archive_map)
        best_k4 = max(float(r["kappa_4"]) for r in archive_map.values())
        min_f3 = min(float(r["f3_dag"]) for r in pareto_now) if pareto_now else float("nan")
        elapsed = prior_elapsed + (time.perf_counter() - t0)
        done_batches = b + 1
        eta = (n_batches - done_batches) * (elapsed / max(done_batches - start_batch, 1)) if done_batches > start_batch else float("nan")
        hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)

        history.append({
            "gen": done_batches,
            "evals": total_evals,
            "unique_evals": unique_evals,
            "cache_hit_pct": round(hit_pct, 2),
            "best_k4": round(best_k4, 5),
            "min_f3": round(min_f3, 5),
            "front_sz": len(pareto_now),
            "elapsed_sec": round(elapsed, 2),
        })
        print(
            _format_gen_heartbeat(
                tag=tag,
                gen=done_batches,
                n_gen=n_batches,
                evals=total_evals,
                cache_hit_pct=hit_pct,
                best_k4=best_k4,
                min_f3=min_f3,
                front_sz=len(pareto_now),
                elapsed_sec=elapsed,
                eta_sec=eta,
            ),
            flush=True,
        )
        _update_v2_live_progress(
            output_dir,
            scratch_dir,
            {
                "method": "random_eq25920",
                "outer_fold": fold.outer_fold,
                "fold_progress": f"{fold_pos + 1}/{n_folds}",
                "seed": seed,
                "seed_progress": f"{seed_pos + 1}/{n_seeds}",
                "batch": done_batches,
                "n_batches": n_batches,
                "total_evals": total_evals,
                "unique_evals": unique_evals,
                "best_k4": round(best_k4, 5),
                "min_f3": round(min_f3, 5),
                "front_sz": len(pareto_now),
                "elapsed_sec": round(elapsed, 2),
            },
        )
        # Checkpoint every 4 batches (or final batch) to avoid excessive disk churn
        if done_batches % 4 == 0 or done_batches == n_batches:
            _save_v2_cache(cache, scratch_dir, data_dir, fold.outer_fold)
            atomic_save_json(
                {
                    "method": "random_eq25920",
                    "outer_fold": fold.outer_fold,
                    "seed": seed,
                    "target_evals": target_evals,
                    "last_completed_batch": b,
                    "completed": (done_batches == n_batches),
                    "total_evals": total_evals,
                    "unique_evals": unique_evals,
                    "cache_hit_pct": round(hit_pct, 2),
                    "elapsed_sec": round(elapsed, 3),
                    "archive_map": archive_map,
                    "history": history,
                },
                ckpt_path,
                scratch_dir,
                indent=None,
                sort_keys=False,
            )

    pareto_rows = _extract_pareto_rows(archive_map)
    elapsed_final = prior_elapsed + (time.perf_counter() - t0)
    hit_pct = 100.0 * max(0, total_evals - unique_evals) / max(total_evals, 1)
    res_out = {
        "method": "random_eq25920",
        "outer_fold": fold.outer_fold,
        "seed": seed,
        "target_evals": target_evals,
        "completed": True,
        "total_evals": total_evals,
        "unique_evals": unique_evals,
        "cache_hit_pct": round(hit_pct, 2),
        "elapsed_sec": round(elapsed_final, 3),
        "pareto_rows": pareto_rows,
        "history": history,
    }
    _save_v2_cache(cache, scratch_dir, data_dir, fold.outer_fold)
    atomic_save_json(res_out, ckpt_path, scratch_dir, indent=None, sort_keys=False)
    return res_out


def _compute_feature_rankings_train_only(
    bundle: DREAMTDataBundle,
    fold: FoldView,
    *,
    seed: int,
    max_sub_rows: int = 15000,
) -> dict[str, np.ndarray]:
    """Compute strictly leak-free MI, mRMR, L1, and RFE rankings on outer train fold only."""
    rng = np.random.default_rng(seed + fold.outer_fold * 19)
    X_tr = bundle.X[fold.train_idx]
    y_tr = bundle.y[fold.train_idx]
    if X_tr.shape[0] > max_sub_rows:
        idx = rng.choice(X_tr.shape[0], size=max_sub_rows, replace=False)
        X_sub, y_sub = X_tr[idx], y_tr[idx]
    else:
        X_sub, y_sub = X_tr, y_tr

    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X_sub)
    n_feat = X_imp.shape[1]

    # 1. Mutual Information
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi = np.maximum(mutual_info_classif(X_imp, y_sub, random_state=seed), 0.0)

    # 2. mRMR ordering (relevance - mean |corr| redundancy)
    corr = np.abs(np.corrcoef(X_imp, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    mrmr_order: list[int] = []
    avail = set(range(n_feat))
    while avail:
        best_j = -1
        best_s = -np.inf
        for j in avail:
            red = float(np.mean(corr[j, mrmr_order])) if mrmr_order else 0.0
            s = float(mi[j]) - red
            if s > best_s:
                best_s = s
                best_j = j
        mrmr_order.append(best_j)
        avail.remove(best_j)

    # 3. L1-penalized Logistic Regression importance
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_imp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(
            C=0.2, l1_ratio=1.0, solver="saga", max_iter=200, random_state=seed
        )
        clf.fit(X_sc, y_sub)
    l1_scores = np.mean(np.abs(clf.coef_), axis=0)

    # 4. Recursive Feature Elimination (LGBM importance-based backward elimination)
    active = list(range(n_feat))
    elim_order: list[int] = []
    n_rounds = 0
    while len(active) > 1:
        n_rounds += 1
        drop_n = max(1, len(active) // 5) if len(active) > 10 else 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = lgb.LGBMClassifier(
                objective="multiclass" if bundle.n_classes > 2 else "binary",
                num_class=bundle.n_classes if bundle.n_classes > 2 else None,
                n_estimators=30,
                learning_rate=0.1,
                num_leaves=15,
                max_bin=63,
                random_state=seed + n_rounds,
                n_jobs=4,
                verbose=-1,
            )
            est.fit(X_imp[:, active], y_sub)
            imp_w = np.asarray(est.feature_importances_, dtype=np.float64)
        worst_pos = np.argsort(imp_w, kind="mergesort")[:drop_n]
        to_drop = [active[int(p)] for p in worst_pos]
        for j in to_drop:
            elim_order.append(j)
        drop_set = set(to_drop)
        active = [j for j in active if j not in drop_set]
    if active:
        elim_order.append(active[0])
    rfe_order = list(reversed(elim_order))

    return {
        "mi_scores": mi,
        "mi_order": np.argsort(-mi, kind="mergesort"),
        "mrmr_order": np.asarray(mrmr_order, dtype=np.int64),
        "l1_order": np.argsort(-l1_scores, kind="mergesort"),
        "rfe_order": np.asarray(rfe_order, dtype=np.int64),
    }


def _run_classical_and_cafs_fold(
    *,
    bundle: DREAMTDataBundle,
    fold: FoldView,
    dag: EnergyDAG,
    additive: AdditiveEnergyModel,
    primary_mcu: MCUProfile,
    comp_mcu: MCUProfile | None,
    cache: LRUFitnessCache,
    k_grid: Sequence[int],
    alpha_grid: Sequence[float],
    cafs_max_steps: int,
    cafs_screen_top_m: int,
    n_estimators: int,
    joblib_workers: int,
    lgbm_n_jobs: int,
    seed: int,
    eval_cfg: dict[str, Any],
    data_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Run CAFS-inspired, scalarized Greedy-DAG, and classical selectors on one fold."""
    ckpt_path = data_dir / "search_v2" / "checkpoints" / f"comparators_F{fold.outer_fold}.json"
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("completed", False):
            print(f"[{_now_hms()}] [COMP F{fold.outer_fold}] RESUME skip (completed)", flush=True)
            return ck

    t0 = time.perf_counter()
    rankings = _compute_feature_rankings_train_only(bundle, fold, seed=seed)
    mi = rankings["mi_scores"]
    total_evals = 0
    unique_evals = 0
    results_by_method: dict[str, dict[str, Any]] = {}

    # --- A. Classical selectors: mRMR, MI top-k, L1 top-k, RFE ---
    class_masks: list[np.ndarray] = []
    class_meta: list[tuple[str, int]] = []
    for m_name, ord_key in (
        ("mrmr", "mrmr_order"),
        ("mi_topk", "mi_order"),
        ("l1_topk", "l1_order"),
        ("rfe", "rfe_order"),
    ):
        order = rankings[ord_key]
        for k in k_grid:
            m = np.zeros(dag.n_features, dtype=bool)
            m[order[: min(int(k), dag.n_features)]] = True
            class_masks.append(repair_mask(m, dag.registry))
            class_meta.append((m_name, int(k)))

    class_res, _, n_new = _evaluate_batch(
        class_masks, cache, bundle, fold, dag, additive, primary_mcu, comp_mcu,
        use_additive=False, n_obj=3, n_estimators=n_estimators,
        joblib_workers=joblib_workers, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
        eval_cfg=eval_cfg, heartbeat_tag=f"CLASSICAL F{fold.outer_fold}",
    )
    total_evals += len(class_masks)
    unique_evals += n_new
    for (m_name, k_val), m_arr, r in zip(class_meta, class_masks, class_res):
        bucket = results_by_method.setdefault(
            m_name,
            {"method": m_name, "outer_fold": fold.outer_fold, "seed": seed, "rows": [], "total_evals": 0, "unique_evals": 0},
        )
        bucket["rows"].append({**r, "k_target": k_val, "mask_bits": _mask_to_bitstr(m_arr)})
        bucket["total_evals"] += 1

    # --- B. CAFS-inspired cost-aware greedy forward selection ---
    # Optimizes Delta_acc / (Delta_E_DAG + eps) using exact inner-CV kappa_4 gain
    # screened by MI / (Delta_E_DAG + eps) for tractability.
    t_cafs = time.perf_counter()
    cafs_rows: list[dict[str, Any]] = []
    cafs_hist: list[dict[str, Any]] = []
    cur_mask = np.zeros(dag.n_features, dtype=bool)
    # Start from best MI non-optical feature
    non_opt_idx = [i for i, sp in enumerate(dag.registry) if sp.sensor_group in ("ACC", "EDA", "TEMP", "TIME")]
    start_j = max(non_opt_idx, key=lambda i: float(mi[i])) if non_opt_idx else int(rankings["mi_order"][0])
    cur_mask[start_j] = True
    cur_mask = repair_mask(cur_mask, dag.registry)

    init_res, _, n_new = _evaluate_batch(
        [cur_mask], cache, bundle, fold, dag, additive, primary_mcu, comp_mcu,
        use_additive=False, n_obj=3, n_estimators=n_estimators,
        joblib_workers=1, lgbm_n_jobs=lgbm_n_jobs, seed=seed,
        eval_cfg=eval_cfg, heartbeat_tag=f"CAFS_INIT F{fold.outer_fold}",
    )
    cafs_evals = 1
    cafs_uniq = n_new
    cur_res = init_res[0]
    cafs_rows.append({**cur_res, "step": 0, "mask_bits": _mask_to_bitstr(cur_mask)})
    cafs_hist.append({"evals": cafs_evals, "best_k4": cur_res["kappa_4"], "min_f3": cur_res["f3_dag"]})

    hb_cafs = ProgressHeartbeat(total=cafs_max_steps, desc=f"CAFS F{fold.outer_fold}", every_sec=10.0, disable_tqdm=True)
    for step in range(1, cafs_max_steps + 1):
        cur_f3 = float(cur_res["f3_dag"])
        rem = np.flatnonzero(~cur_mask)
        if rem.size == 0:
            break
        # Screen candidates by MI / (Delta_E_DAG + eps)
        scored: list[tuple[float, int]] = []
        for j in rem:
            cand = cur_mask.copy()
            cand[int(j)] = True
            cand = repair_mask(cand, dag.registry)
            de = max(dag.f3(cand) - cur_f3, 0.0)
            scored.append((cafs_marginal_gain(float(mi[int(j)]), de, eps=1e-4), int(j)))
        scored.sort(key=lambda t: t[0], reverse=True)
        top_cands: list[np.ndarray] = []
        seen_c: set[str] = set()
        for _, j in scored[:cafs_screen_top_m]:
            cm = cur_mask.copy()
            cm[j] = True
            cm = repair_mask(cm, dag.registry)
            h = mask_sha1(cm)
            if h not in seen_c:
                seen_c.add(h)
                top_cands.append(cm)
        if not top_cands:
            break
        c_res_list, _, n_new = _evaluate_batch(
            top_cands, cache, bundle, fold, dag, additive, primary_mcu, comp_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=min(joblib_workers, len(top_cands)), lgbm_n_jobs=lgbm_n_jobs,
            seed=seed, eval_cfg=eval_cfg, heartbeat_tag=f"CAFS F{fold.outer_fold} s{step}",
        )
        cafs_evals += len(top_cands)
        cafs_uniq += n_new
        best_ratio = -np.inf
        best_pair: tuple[np.ndarray, dict[str, Any]] | None = None
        for cm, cr in zip(top_cands, c_res_list):
            cafs_rows.append({**cr, "step": step, "mask_bits": _mask_to_bitstr(cm)})
            d_acc = float(cr["kappa_4"]) - float(cur_res["kappa_4"])
            d_e = max(float(cr["f3_dag"]) - cur_f3, 0.0)
            ratio = cafs_marginal_gain(d_acc, d_e, eps=1e-4)
            if ratio > best_ratio:
                best_ratio = ratio
                best_pair = (cm, cr)
        if best_pair is None or float(best_pair[1]["kappa_4"]) <= float(cur_res["kappa_4"]) - 0.01:
            hb_cafs.update(1, extra_kv=f"stop d_ratio={best_ratio:.3f}")
            break
        cur_mask, cur_res = best_pair
        best_k4_now = max(float(r["kappa_4"]) for r in cafs_rows)
        min_f3_now = min(float(r["f3_dag"]) for r in cafs_rows)
        cafs_hist.append({"evals": cafs_evals, "best_k4": best_k4_now, "min_f3": min_f3_now})
        hb_cafs.update(1, extra_kv=f"k={int(np.sum(cur_mask))} k4={cur_res['kappa_4']:.3f} f3={cur_res['f3_dag']:.3f}")
    hb_cafs.close()

    total_evals += cafs_evals
    unique_evals += cafs_uniq
    results_by_method["cafs_greedy"] = {
        "method": "cafs_greedy",
        "outer_fold": fold.outer_fold,
        "seed": seed,
        "rows": cafs_rows,
        "history": cafs_hist,
        "total_evals": cafs_evals,
        "unique_evals": cafs_uniq,
        "elapsed_sec": round(time.perf_counter() - t_cafs, 3),
    }

    # --- C. Greedy energy-aware DAG forward sweep over alpha in [0, 1] ---
    # Minimizes J_alpha(m) = (1 - alpha) * 0.5 * (f1 + f2) + alpha * f3_dag
    t_gr = time.perf_counter()
    gd_rows: list[dict[str, Any]] = []
    gd_evals = 0
    gd_uniq = 0
    mi_norm = mi / max(float(np.max(mi)), 1e-9)

    for alpha in alpha_grid:
        a = float(alpha)
        # Construct subset maximizing scalarized MI relevance minus alpha * DAG energy delta
        sel = np.zeros(dag.n_features, dtype=bool)
        sel[start_j] = True
        sel = repair_mask(sel, dag.registry)
        best_m_for_a = sel.copy()
        cand_list: list[np.ndarray] = [sel.copy()]
        for _ in range(min(cafs_max_steps, 12)):
            cur_e = dag.f3(sel)
            rem = np.flatnonzero(~sel)
            if rem.size == 0:
                break
            best_j = -1
            best_sc = -np.inf
            for j in rem:
                cm = sel.copy()
                cm[int(j)] = True
                cm = repair_mask(cm, dag.registry)
                de = max(dag.f3(cm) - cur_e, 0.0)
                sc = (1.0 - a) * float(mi_norm[int(j)]) - a * de
                if sc > best_sc:
                    best_sc = sc
                    best_j = int(j)
            if best_j < 0:
                break
            sel = sel.copy()
            sel[best_j] = True
            sel = repair_mask(sel, dag.registry)
            cand_list.append(sel.copy())
        c_res, _, n_new = _evaluate_batch(
            cand_list, cache, bundle, fold, dag, additive, primary_mcu, comp_mcu,
            use_additive=False, n_obj=3, n_estimators=n_estimators,
            joblib_workers=min(joblib_workers, len(cand_list)), lgbm_n_jobs=lgbm_n_jobs,
            seed=seed, eval_cfg=eval_cfg, heartbeat_tag=f"GREEDY_DAG a={a:.1f} F{fold.outer_fold}",
        )
        gd_evals += len(cand_list)
        gd_uniq += n_new
        best_obj = np.inf
        best_row = None
        for cm, cr in zip(cand_list, c_res):
            j_val = (1.0 - a) * 0.5 * (float(cr["f1"]) + float(cr["f2"])) + a * float(cr["f3_dag"])
            row = {**cr, "alpha": a, "scalarized_obj": round(j_val, 6), "mask_bits": _mask_to_bitstr(cm)}
            gd_rows.append(row)
            if j_val < best_obj:
                best_obj = j_val
                best_row = row
                best_m_for_a = cm
        _ = (best_row, best_m_for_a)

    total_evals += gd_evals
    unique_evals += gd_uniq
    results_by_method["greedy_dag_alpha"] = {
        "method": "greedy_dag_alpha",
        "outer_fold": fold.outer_fold,
        "seed": seed,
        "rows": gd_rows,
        "total_evals": gd_evals,
        "unique_evals": gd_uniq,
        "elapsed_sec": round(time.perf_counter() - t_gr, 3),
    }

    # Finalize pareto_rows & elapsed for classical buckets
    for m_name in ("mrmr", "mi_topk", "l1_topk", "rfe", "cafs_greedy", "greedy_dag_alpha"):
        bucket = results_by_method[m_name]
        amap = {r["mask_sha1"]: r for r in bucket["rows"]}
        bucket["pareto_rows"] = _extract_pareto_rows(amap)
        bucket.setdefault("elapsed_sec", round(time.perf_counter() - t0, 3))

    _save_v2_cache(cache, scratch_dir, data_dir, fold.outer_fold)
    out = {
        "outer_fold": fold.outer_fold,
        "completed": True,
        "total_evals": total_evals,
        "unique_evals": unique_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "methods": results_by_method,
    }
    atomic_save_json(out, ckpt_path, scratch_dir, indent=None, sort_keys=False)
    return out


def _load_v1_checkpoints(src_data_dir: Path, folds: Sequence[int]) -> dict[str, list[dict[str, Any]]]:
    """Load saved v1.0.0 checkpoints (NSGA-II, MOEA/D, ablations, random_v1) read-only."""
    ckpt_dir = src_data_dir / "search_checkpoints"
    out: dict[str, list[dict[str, Any]]] = {}
    if not ckpt_dir.is_dir():
        return out
    fold_set = set(int(f) for f in folds)
    for method in V1_REUSED_METHODS:
        runs: list[dict[str, Any]] = []
        for p in sorted(ckpt_dir.glob(f"{method}_F*_S*.json")):
            try:
                ck = json.loads(p.read_text(encoding="utf-8"))
                if int(ck.get("outer_fold", -1)) in fold_set and ck.get("completed", False):
                    runs.append(ck)
            except Exception:
                continue
        if runs:
            out[method] = runs
    return out


def run_mofs_v2_stage(
    *,
    config_path: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
    folds_limit: int | None = None,
    skip_random_eq: bool = False,
) -> dict[str, Any]:
    """Main entrypoint for v2.2 Stage `optimize_v2`."""
    enable_live_console()
    t_stage = time.perf_counter()

    cfg = load_yaml_file(config_path)
    search_cfg_path = Path(cfg.get("includes", {}).get("search", "configs/search.yaml"))
    s_all = load_yaml_file(search_cfg_path) if search_cfg_path.is_file() else cfg
    energy_cfg = load_yaml_file(Path(s_all.get("energy_config", "configs/energy.yaml")))
    primary_mcu = MCUProfile.from_yaml(s_all.get("primary_mcu_profile", "configs/mcu_profiles/nrf52840.yaml"))
    comp_mcu = MCUProfile.from_yaml(s_all.get("comparison_mcu_profile", "configs/mcu_profiles/apollo4.yaml"))
    dag = EnergyDAG(energy_cfg, primary_mcu)
    additive = AdditiveEnergyModel(dag)

    # Read source data & v1.0.0 archives read-only from real DATA_DIR / OUTPUT_DIR
    src_data_dir = data_dir.parent if (smoke_test and data_dir.name == "smoke_test") else data_dir
    src_out_dir = output_dir.parent if (smoke_test and output_dir.name == "smoke_test") else output_dir
    features_parquet = src_data_dir / "features" / "dreamt_causal_features.parquet"
    splits_json = src_out_dir / "splits" / "dreamt_cv_splits.json"

    s_cfg = dict(s_all.get("search", {}))
    eval_cfg = dict(s_all.get("search_lgbm", {}))
    par_cfg = dict(s_all.get("parallel", {}))
    sel_cfg = dict(s_all.get("selection", {}))

    base_seed = int(s_all.get("seed", cfg.get("seed", 42)))
    if smoke_test:
        pop_size = 6
        n_gen = 1
        target_evals = 12
        n_seeds = 1
        n_folds_req = int(folds_limit or 1)
        n_estimators = 20
        k_grid: tuple[int, ...] = (5, 10, 20)
        alpha_grid: tuple[float, ...] = (0.0, 0.5, 1.0)
        cafs_steps = 2
        cafs_top_m = 2
    else:
        pop_size = int(s_cfg.get("population_size", 48))
        n_gen = int(s_cfg.get("n_generations", 35))
        target_evals = pop_size * (n_gen + 1)  # 48 * 36 = 1,728 per (fold, seed) -> 25,920 total
        n_seeds = int(s_cfg.get("n_seeds", 3))
        n_folds_req = int(folds_limit or s_cfg.get("n_outer_folds", 5))
        n_estimators = int(eval_cfg.get("n_estimators", 60))
        k_grid = CLASSICAL_K_GRID
        alpha_grid = GREEDY_ALPHA_GRID
        cafs_steps = 12
        cafs_top_m = 6

    joblib_workers = cap_workers(min(int(par_cfg.get("joblib_workers", 8)), 16))
    lgbm_n_jobs = max(1, min(int(par_cfg.get("lgbm_n_jobs", 2)), 16 // max(joblib_workers, 1)))
    hb_every = float(s_all.get("evaluator", {}).get("heartbeat_every_sec", 15.0))

    bundle = load_dreamt_bundle(
        features_parquet=features_parquet,
        splits_json=splits_json,
        scheme=str(s_all.get("scheme", "primary_4class")),
        epoch_sec=int(s_all.get("epoch_sec", 30)),
        max_outer_folds=n_folds_req,
        smoke_test=smoke_test,
    )
    active_folds = [f.outer_fold for f in bundle.folds]
    print(
        f"[{_now_hms()}] [MOFS_V2] start | folds={active_folds} | seeds={n_seeds} | "
        f"target_evals/run={target_evals} | total_random_eq={len(active_folds)*n_seeds*target_evals} | "
        f"workers={joblib_workers}x{lgbm_n_jobs} | smoke_test={smoke_test}",
        flush=True,
    )

    all_method_runs: dict[str, list[dict[str, Any]]] = {}

    # 1. Reuse v1.0.0 NSGA-II / MOEA/D / ablations (NO re-running 23h search!)
    reused = _load_v1_checkpoints(src_data_dir, active_folds)
    for m_name, runs in reused.items():
        all_method_runs[m_name] = runs
        print(
            f"[{_now_hms()}] [MOFS_V2] reused v1.0.0 {m_name}: {len(runs)} checkpoints",
            flush=True,
        )

    # 2. Run new comparators + equal-budget Random Search per fold
    for f_pos, fold in enumerate(bundle.folds):
        cache = _load_v2_cache(scratch_dir, data_dir, src_data_dir, fold.outer_fold)

        # Classical + CAFS-inspired + Greedy-DAG
        comp_out = _run_classical_and_cafs_fold(
            bundle=bundle,
            fold=fold,
            dag=dag,
            additive=additive,
            primary_mcu=primary_mcu,
            comp_mcu=comp_mcu,
            cache=cache,
            k_grid=k_grid,
            alpha_grid=alpha_grid,
            cafs_max_steps=cafs_steps,
            cafs_screen_top_m=cafs_top_m,
            n_estimators=n_estimators,
            joblib_workers=joblib_workers,
            lgbm_n_jobs=lgbm_n_jobs,
            seed=base_seed,
            eval_cfg=eval_cfg,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
        )
        for m_name, m_run in comp_out.get("methods", {}).items():
            all_method_runs.setdefault(m_name, []).append(m_run)

        # Equal-budget Random Search (3 seeds x 5 folds x 1,728 = 25,920 evals)
        if not skip_random_eq:
            for s_pos in range(n_seeds):
                seed_val = base_seed + s_pos * 100
                r_run = _run_random_eq_single(
                    bundle=bundle,
                    fold=fold,
                    fold_pos=f_pos,
                    n_folds=len(bundle.folds),
                    seed=seed_val,
                    seed_pos=s_pos,
                    n_seeds=n_seeds,
                    target_evals=target_evals,
                    batch_size=pop_size,
                    dag=dag,
                    additive=additive,
                    primary_mcu=primary_mcu,
                    comp_mcu=comp_mcu,
                    cache=cache,
                    n_estimators=n_estimators,
                    joblib_workers=joblib_workers,
                    lgbm_n_jobs=lgbm_n_jobs,
                    eval_cfg=eval_cfg,
                    output_dir=output_dir,
                    data_dir=data_dir,
                    scratch_dir=scratch_dir,
                    heartbeat_every_sec=hb_every,
                )
                all_method_runs.setdefault("random_eq25920", []).append(r_run)

    # 3. Build unified reference front & normalization across ALL optimizers
    all_fronts_F: list[np.ndarray] = []
    method_union_F: dict[str, np.ndarray] = {}
    for m_name, runs in all_method_runs.items():
        pts: list[list[float]] = []
        for r in runs:
            for pr in r.get("pareto_rows", []) or r.get("rows", []):
                pts.append([float(pr["f1"]), float(pr["f2"]), float(pr["f3_dag"])])
        if pts:
            arr = np.asarray(pts, dtype=np.float64)
            nd_i = non_dominated_indices(arr)
            u_front = arr[nd_i]
            method_union_F[m_name] = u_front
            all_fronts_F.append(u_front)

    unified_ref = build_unified_reference(all_fronts_F)

    # 4. Compute unified indicators per method (per-seed mean±SD AND 3-seed union)
    indicator_rows: list[dict[str, Any]] = []
    jaccard_rows: list[dict[str, Any]] = []
    conv_rows: list[dict[str, Any]] = []
    method_summaries: dict[str, Any] = {}

    for m_name, runs in sorted(all_method_runs.items()):
        u_F = method_union_F.get(m_name, np.zeros((0, 3), dtype=np.float64))
        union_ind = evaluate_front_indicators(u_F, unified_ref)

        # Group per-run indicators
        per_run_hv: list[float] = []
        per_run_hv_unit: list[float] = []
        per_run_igdp: list[float] = []
        per_run_eps: list[float] = []
        sel_masks: list[np.ndarray] = []
        tot_evals = 0
        uniq_evals = 0
        tot_sec = 0.0

        for r in runs:
            tot_evals += int(r.get("total_evals", 0))
            uniq_evals += int(r.get("unique_evals", 0))
            tot_sec += float(r.get("elapsed_sec", 0.0))
            prows = r.get("pareto_rows", []) or r.get("rows", [])
            if prows:
                pF = np.array([[float(p["f1"]), float(p["f2"]), float(p["f3_dag"])] for p in prows], dtype=np.float64)
                ind_r = evaluate_front_indicators(pF, unified_ref)
                per_run_hv.append(ind_r["hv_raw"])
                per_run_hv_unit.append(ind_r["hv_norm_unit"])
                if math.isfinite(ind_r["igd_plus"]):
                    per_run_igdp.append(ind_r["igd_plus"])
                if math.isfinite(ind_r["eps_additive"]):
                    per_run_eps.append(ind_r["eps_additive"])
                # Select representative operating point for Jaccard stability (lowest f3 within tol or knee)
                full_approx = {"kappa_4": max(float(p["kappa_4"]) for p in prows), "f2": min(float(p["f2"]) for p in prows)}
                try:
                    sel = _select_operating_point(
                        prows,
                        full_approx,
                        kappa_tol=float(sel_cfg.get("kappa_tol_vs_full", 0.02)),
                        f2_tol=float(sel_cfg.get("f2_tol_vs_full", 0.05)),
                    )
                    if sel.get("mask_bits"):
                        sel_masks.append(_bitstr_to_mask(sel["mask_bits"]))
                except Exception:
                    pass
            hist = r.get("history", [])
            if hist:
                for cp in extract_convergence_curve(hist):
                    conv_rows.append({
                        "method": m_name,
                        "outer_fold": r.get("outer_fold"),
                        "seed": r.get("seed"),
                        **cp,
                    })

        jacc = compute_three_level_jaccard(sel_masks, dag)
        row = {
            "method": m_name,
            "n_runs": len(runs),
            "total_evals": tot_evals,
            "unique_evals": uniq_evals,
            "runtime_sec": round(tot_sec, 2),
            "hv_mean": round(float(np.mean(per_run_hv)), 6) if per_run_hv else 0.0,
            "hv_std": round(float(np.std(per_run_hv, ddof=1)), 6) if len(per_run_hv) > 1 else 0.0,
            "hv_unit_mean": round(float(np.mean(per_run_hv_unit)), 6) if per_run_hv_unit else 0.0,
            "hv_union": union_ind["hv_raw"],
            "hv_union_unit": union_ind["hv_norm_unit"],
            "igd_plus_mean": round(float(np.mean(per_run_igdp)), 6) if per_run_igdp else None,
            "igd_plus_union": union_ind["igd_plus"],
            "eps_add_mean": round(float(np.mean(per_run_eps)), 6) if per_run_eps else None,
            "eps_add_union": union_ind["eps_additive"],
            "union_front_size": int(u_F.shape[0]),
            **jacc,
        }
        indicator_rows.append(row)
        jaccard_rows.append({"method": m_name, "n_selected_masks": len(sel_masks), **jacc})
        method_summaries[m_name] = row

    # 5. Pairwise Pareto Coverage (C-metric) matrix on union fronts
    m_names_sorted = sorted(method_union_F.keys())
    c_rows: list[dict[str, Any]] = []
    for a in m_names_sorted:
        row_c: dict[str, Any] = {"method_A": a}
        for b in m_names_sorted:
            val = 1.0 if a == b else compute_coverage(method_union_F[a], method_union_F[b])
            row_c[b] = round(float(val), 4)
        c_rows.append(row_c)

    # 6. Save outputs atomically
    out_v2 = output_dir / "search_v2"
    data_v2 = data_dir / "search_v2"
    ind_df = pd.DataFrame(indicator_rows)
    c_df = pd.DataFrame(c_rows)
    jacc_df = pd.DataFrame(jaccard_rows)
    conv_df = pd.DataFrame(conv_rows)

    atomic_save_bytes(ind_df.to_csv(index=False).encode("utf-8"), out_v2 / "mofs_v2_indicators.csv", scratch_dir)
    atomic_save_bytes(c_df.to_csv(index=False).encode("utf-8"), out_v2 / "mofs_v2_c_metric.csv", scratch_dir)
    atomic_save_bytes(jacc_df.to_csv(index=False).encode("utf-8"), out_v2 / "mofs_v2_jaccard.csv", scratch_dir)
    if not conv_df.empty:
        atomic_save_bytes(conv_df.to_csv(index=False).encode("utf-8"), out_v2 / "mofs_v2_convergence.csv", scratch_dir)

    # Save flat archive parquet to DATA_DIR/search_v2/
    flat_rows: list[dict[str, Any]] = []
    for m_name, runs in all_method_runs.items():
        for r in runs:
            for pr in r.get("pareto_rows", []) or r.get("rows", []):
                flat_rows.append({
                    "method": m_name,
                    "outer_fold": r.get("outer_fold"),
                    "seed": r.get("seed"),
                    "mask_sha1": pr.get("mask_sha1"),
                    "n_features": pr.get("n_features"),
                    "kappa_4": pr.get("kappa_4"),
                    "macro_f1": pr.get("macro_f1"),
                    "f1": pr.get("f1"),
                    "f2": pr.get("f2"),
                    "f3_dag": pr.get("f3_dag"),
                    "energy_mj_per_epoch": pr.get("energy_mj_per_epoch"),
                    "mcu_primary_feasible": pr.get("mcu_primary_feasible"),
                    "mask_bits": pr.get("mask_bits"),
                })
    archive_path = data_v2 / "mofs_v2_archive.parquet"
    if flat_rows:
        atomic_save_parquet(pd.DataFrame(flat_rows), archive_path, scratch_dir, index=False)

    summary = {
        "stage": "optimize_v2",
        "version": "v2.2.0",
        "smoke_test": smoke_test,
        "folds_evaluated": active_folds,
        "n_seeds": n_seeds,
        "target_evals_per_run": target_evals,
        "cafs_citation_note": CAFS_CITATION_NOTE,
        "unified_reference": {
            "hv_ref_point": [round(float(x), 6) for x in unified_ref["hv_ref_point"]],
            "norm_hv_ref_point": [round(float(x), 6) for x in unified_ref["norm_hv_ref_point"]],
            "ideal": [round(float(x), 6) for x in unified_ref["ideal"]],
            "nadir": [round(float(x), 6) for x in unified_ref["nadir"]],
            "ref_front_size": int(unified_ref["ref_front"].shape[0]),
        },
        "methods": list(sorted(all_method_runs.keys())),
        "method_summaries": method_summaries,
        "outputs": {
            "summary_json": str(out_v2 / "mofs_v2_summary.json"),
            "indicators_csv": str(out_v2 / "mofs_v2_indicators.csv"),
            "c_metric_csv": str(out_v2 / "mofs_v2_c_metric.csv"),
            "jaccard_csv": str(out_v2 / "mofs_v2_jaccard.csv"),
            "convergence_csv": str(out_v2 / "mofs_v2_convergence.csv") if not conv_df.empty else None,
            "archive_parquet": str(archive_path) if flat_rows else None,
        },
        "runtime_sec": round(time.perf_counter() - t_stage, 3),
    }
    atomic_save_json(summary, out_v2 / "mofs_v2_summary.json", scratch_dir, indent=2)
    _update_v2_live_progress(
        output_dir,
        scratch_dir,
        {"status": "completed", "runtime_sec": summary["runtime_sec"], "n_methods": len(all_method_runs)},
    )
    print(
        f"[{_now_hms()}] [MOFS_V2] DONE | methods={len(all_method_runs)} | "
        f"ref_front={unified_ref['ref_front'].shape[0]} | elapsed={_format_duration(summary['runtime_sec'])}",
        flush=True,
    )
    return summary
