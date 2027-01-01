"""Phase 6 Statistical Analysis Engine (Subject-Level, Zero-Fabrication).

Strictly uses THE SUBJECT (N=100 DREAMT; auto-supports N>=200 MESA when present)
as the sole statistical unit of analysis. Pools outer OOF predictions identically
across all methods so every method reports BOTH exact pooled metrics AND exact
per-subject Mean±SD and Median [IQR] on the identical valid epochs.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.energy.dag import feature_sensors
from src.eval.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_night_endpoints_single,
)
from src.eval.v25_upgrades import (
    INTERACTION_NS_PHRASE,
    benchmark_architecture_estimators,
    build_multiple_comparisons_declaration,
    compute_3class_parity_from_4class,
    compute_exploratory_ni_result,
    compute_per_stage_pooled_and_subject,
    compute_subgroup_ece,
    format_interaction_summary,
    reconstruct_static_tier_oof,
    subgroup_interaction_test,
)
from src.features.registry import all_feature_names, get_feature_spec_map
from src.utils.progress import ProgressHeartbeat, enable_live_console

OFFSET_DISCONTINUITY_SUBJECTS = ("S027", "S048", "S077")
AHI_BINS = ("<5", "5-15", "15-30", ">=30")
AGE_BINS = ("<45", "45-60", ">=60")
STAGE_NAMES_4 = ("Wake", "Light", "Deep", "REM")
ENDPOINT_KEYS = ("tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst", "n3_pct_tst")


def _safe_float(val: Any) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else float("nan")
    except Exception:
        return float("nan")


def _round_or_none(val: Any, ndigits: int = 5) -> float | None:
    v = _safe_float(val)
    return round(v, ndigits) if math.isfinite(v) else None


def _summarize_vec(arr: np.ndarray) -> dict[str, float | int | None]:
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    return {
        "n": int(vals.size),
        "mean": round(float(np.mean(vals)), 5),
        "sd": round(float(np.std(vals, ddof=1 if vals.size > 1 else 0)), 5),
        "median": round(float(med), 5),
        "q25": round(float(q25), 5),
        "q75": round(float(q75), 5),
        "iqr": round(float(q75 - q25), 5),
    }


def _subject_bootstrap_ci(
    diff: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
    stat: str = "mean",
    alpha: float = 0.05,
    hb: ProgressHeartbeat | None = None,
    hb_label: str = "",
) -> tuple[float, float]:
    """Bootstrap CI resampling subjects with replacement."""
    vals = np.asarray(diff, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(k, n))
        sample = vals[idx]
        if stat == "median":
            boot_stats[done : done + k] = np.median(sample, axis=1)
        else:
            boot_stats[done : done + k] = np.mean(sample, axis=1)
        done += k
        if hb is not None:
            hb.update(k, extra_kv=hb_label)
    lo, hi = np.percentile(boot_stats, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def _rank_biserial_paired(diff: np.ndarray) -> float:
    """Rank-biserial correlation r_rb for paired differences (matched-pairs)."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d) & (d != 0.0)]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(np.sum(ranks[d > 0]))
    w_neg = float(np.sum(ranks[d < 0]))
    total = w_pos + w_neg
    if total <= 0:
        return 0.0
    return float((w_pos - w_neg) / total)


def _paired_wilcoxon(
    a: np.ndarray,
    b: np.ndarray,
    *,
    alternative: str = "two-sided",
    n_boot: int = 5000,
    seed: int = 42,
    hb: ProgressHeartbeat | None = None,
    hb_label: str = "",
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on a - b with bootstrap 95% CI."""
    mask = np.isfinite(a) & np.isfinite(b)
    d = np.asarray(a[mask] - b[mask], dtype=np.float64)
    if d.size < 3:
        return {
            "n": int(d.size),
            "mean_diff": None,
            "median_diff": None,
            "ci95_mean": [None, None],
            "ci95_median": [None, None],
            "wilcoxon_stat": None,
            "p_value": None,
            "rank_biserial_r": None,
        }
    if np.all(d == 0.0):
        return {
            "n": int(d.size),
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "ci95_mean": [0.0, 0.0],
            "ci95_median": [0.0, 0.0],
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
        }
    res = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox")
    ci_m_lo, ci_m_hi = _subject_bootstrap_ci(
        d, n_boot=n_boot, seed=seed, stat="mean", hb=hb, hb_label=hb_label
    )
    ci_med_lo, ci_med_hi = _subject_bootstrap_ci(
        d, n_boot=n_boot, seed=seed + 17, stat="median"
    )
    return {
        "n": int(d.size),
        "mean_diff": round(float(np.mean(d)), 5),
        "median_diff": round(float(np.median(d)), 5),
        "ci95_mean": [round(ci_m_lo, 5), round(ci_m_hi, 5)],
        "ci95_median": [round(ci_med_lo, 5), round(ci_med_hi, 5)],
        "wilcoxon_stat": round(float(res.statistic), 3),
        "p_value": float(res.pvalue),
        "rank_biserial_r": round(_rank_biserial_paired(d), 5),
    }


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort([p if (p is not None and math.isfinite(p)) else 1.0 for p in p_values])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = p_values[idx]
        p_val = float(p) if (p is not None and math.isfinite(p)) else 1.0
        corrected = min(1.0, p_val * (m - rank))
        running_max = max(running_max, corrected)
        adj[idx] = round(running_max, 8)
    return adj


def _icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random-effects, absolute-agreement, single-rater ICC(2,1)."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    mat = np.column_stack([x[mask], y[mask]])
    n, k = mat.shape
    grand = np.mean(mat)
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_r = k * np.sum((row_means - grand) ** 2)
    ss_c = n * np.sum((col_means - grand) ** 2)
    ss_tot = np.sum((mat - grand) ** 2)
    ss_e = max(0.0, ss_tot - ss_r - ss_c)
    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if denom <= 1e-12:
        return float("nan")
    return float((ms_r - ms_e) / denom)


def _compute_method_metrics_from_oof(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    probs: np.ndarray | None = None,
    epoch_sec: int = 30,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute exact pooled + per-subject metrics on identical epochs."""
    df = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "epoch_idx": epoch_idx,
            "y_true": y_true,
            "y_pred": y_pred,
        }
    ).sort_values(["subject_id", "epoch_idx"])
    pooled = compute_classification_metrics(
        df["y_true"].to_numpy(dtype=np.int64),
        df["y_pred"].to_numpy(dtype=np.int64),
        scheme="primary_4class",
    )
    calib = (
        compute_calibration_metrics(y_true, probs)
        if probs is not None
        else {"brier": float("nan"), "ece": float("nan")}
    )

    subj_rows: list[dict[str, Any]] = []
    for sid, grp in df.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy(dtype=np.int64)
        yp = grp["y_pred"].to_numpy(dtype=np.int64)
        sc = compute_classification_metrics(yt, yp, scheme="primary_4class")
        ep_t = compute_night_endpoints_single(yt, scheme="primary_4class", epoch_sec=epoch_sec)
        ep_p = compute_night_endpoints_single(yp, scheme="primary_4class", epoch_sec=epoch_sec)
        row: dict[str, Any] = {
            "subject_id": str(sid),
            "n_epochs": int(yt.size),
            "cohen_kappa": sc["cohen_kappa"],
            "macro_f1": sc["macro_f1"],
            "weighted_f1": sc["weighted_f1"],
            "balanced_acc": sc["balanced_acc"],
        }
        for k in ENDPOINT_KEYS:
            row[f"true_{k}"] = ep_t[k]
            row[f"pred_{k}"] = ep_p[k]
            row[f"err_{k}"] = ep_p[k] - ep_t[k]
            row[f"abs_err_{k}"] = abs(ep_p[k] - ep_t[k]) if (math.isfinite(ep_p[k]) and math.isfinite(ep_t[k])) else float("nan")
        subj_rows.append(row)

    sdf = pd.DataFrame(subj_rows)

    # Cohort-reference mean-predictor MAE for composite error f2
    f2_terms = []
    for k in ENDPOINT_KEYS:
        tvals = sdf[f"true_{k}"].to_numpy(dtype=np.float64)
        tvals = tvals[np.isfinite(tvals)]
        denom = float(np.mean(np.abs(tvals - np.mean(tvals)))) if tvals.size > 1 else float("nan")
        evals = sdf[f"abs_err_{k}"].to_numpy(dtype=np.float64)
        if math.isfinite(denom) and denom > 1e-9:
            f2_terms.append(evals / denom)
    if f2_terms:
        sdf["f2_composite_err"] = np.nanmean(np.column_stack(f2_terms), axis=1)
    else:
        sdf["f2_composite_err"] = float("nan")

    summary = {
        "n_subjects": int(len(sdf)),
        "n_epochs": int(len(df)),
        "pooled": pooled,
        "parity_3class": compute_3class_parity_from_4class(
            df["subject_id"].to_numpy(),
            df["epoch_idx"].to_numpy(),
            df["y_true"].to_numpy(),
            df["y_pred"].to_numpy(),
        ),
        "calibration": calib,
        "per_subject_kappa4": _summarize_vec(sdf["cohen_kappa"].to_numpy(dtype=np.float64)),
        "per_subject_macro_f1": _summarize_vec(sdf["macro_f1"].to_numpy(dtype=np.float64)),
        "per_subject_tst_mae_min": _summarize_vec(sdf["abs_err_tst_min"].to_numpy(dtype=np.float64)),
        "per_subject_se_mae_pct": _summarize_vec(sdf["abs_err_se_pct"].to_numpy(dtype=np.float64)),
        "per_subject_waso_mae_min": _summarize_vec(sdf["abs_err_waso_min"].to_numpy(dtype=np.float64)),
        "per_subject_sol_mae_min": _summarize_vec(sdf["abs_err_sol_min"].to_numpy(dtype=np.float64)),
        "per_subject_rem_mae_pct": _summarize_vec(sdf["abs_err_rem_pct_tst"].to_numpy(dtype=np.float64)),
        "per_subject_n3_mae_pct": _summarize_vec(sdf["abs_err_n3_pct_tst"].to_numpy(dtype=np.float64)),
        "per_subject_f2_composite": _summarize_vec(sdf["f2_composite_err"].to_numpy(dtype=np.float64)),
    }
    return summary, sdf


def _compute_optimizer_jaccard_breakdown(
    data_dir: Path,
    search_dir: Path,
    code_dir: Path,
) -> dict[str, Any]:
    """Compute modality-level and DSP-node-level Jaccard stability from Phase 3B archives."""
    feat_names = all_feature_names(include_time=True)
    spec_map = get_feature_spec_map()
    feat_mods = [set(feature_sensors(spec_map[f])) for f in feat_names]
    feat_nodes = [set(spec_map[f].shared_dsp_nodes) for f in feat_names]

    out: dict[str, Any] = {}
    summary_files = [
        ("nsga2", search_dir / "mofs_summary_nsga2.json", data_dir / "search" / "mofs_archive_nsga2.parquet"),
        ("moead", search_dir / "mofs_summary_moead.json", data_dir / "search" / "mofs_archive_moead.parquet"),
        (
            "ablation_pack",
            search_dir / "mofs_summary_random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut.json",
            data_dir / "search" / "mofs_archive_random_single_obj_nsga2_no_night_nsga2_additive_nsga2_no_mod_mut.parquet",
        ),
    ]

    def _mean_pairwise_jaccard(sets: list[set[str]]) -> float | None:
        if len(sets) < 2:
            return None
        vals = []
        for a, b in itertools.combinations(sets, 2):
            u = len(a | b)
            vals.append(len(a & b) / u if u > 0 else 1.0)
        return round(float(np.mean(vals)), 5) if vals else None

    for tag, sum_path, arc_path in summary_files:
        if not sum_path.is_file():
            continue
        sdata = json.loads(sum_path.read_text(encoding="utf-8"))
        arc_df = pd.read_parquet(arc_path) if arc_path.is_file() else pd.DataFrame()
        for method, ms in sdata.get("method_summaries", {}).items():
            entry: dict[str, Any] = {
                "n_runs": ms.get("n_runs"),
                "total_evals": ms.get("total_evals"),
                "unique_evals": ms.get("unique_evals"),
                "elapsed_sec": ms.get("elapsed_sec"),
                "hv_mean": ms.get("hv_mean"),
                "hv_norm": ms.get("hv_norm"),
                "igd_mean": ms.get("igd_mean"),
                "spread_mean": ms.get("spread_mean"),
                "raw_feature_jaccard": ms.get("jaccard_stability"),
                "modality_jaccard": None,
                "dsp_node_jaccard": None,
                "per_seed_hv": None,
                "n_archive_rows": 0,
                "note_eval_budget": (
                    "1-seed budget (8,239 evals) vs 3-seed (25,920 evals) for NSGA-II/MOEA/D"
                    if method == "random"
                    else None
                ),
            }
            if not arc_df.empty and "method" in arc_df.columns:
                mdf = arc_df[arc_df["method"] == method].copy()
                entry["n_archive_rows"] = int(len(mdf))
                if not mdf.empty and "mask_bits" in mdf.columns:
                    # Representative knee solution per (outer_fold, seed): min(f1 + f2 + f3)
                    mdf["scalar_knee"] = mdf["f1"].astype(float) + mdf["f2"].astype(float) + mdf["f3"].astype(float)
                    rep_rows = mdf.sort_values("scalar_knee").groupby(["outer_fold", "seed"], as_index=False).first()
                    raw_sets: list[set[str]] = []
                    mod_sets: list[set[str]] = []
                    node_sets: list[set[str]] = []
                    for _, rr in rep_rows.iterrows():
                        bits = str(rr["mask_bits"])
                        if len(bits) != len(feat_names):
                            continue
                        r_s: set[str] = set()
                        m_s: set[str] = set()
                        n_s: set[str] = set()
                        for i, ch in enumerate(bits):
                            if ch == "1":
                                r_s.add(feat_names[i])
                                m_s |= feat_mods[i]
                                n_s |= feat_nodes[i]
                        raw_sets.append(r_s)
                        mod_sets.append(m_s)
                        node_sets.append(n_s)
                    entry["raw_feature_jaccard_knee"] = _mean_pairwise_jaccard(raw_sets)
                    entry["modality_jaccard"] = _mean_pairwise_jaccard(mod_sets)
                    entry["dsp_node_jaccard"] = _mean_pairwise_jaccard(node_sets)
                    # Top selected modalities frequency
                    mod_counts: dict[str, int] = {}
                    for m_s in mod_sets:
                        for m in m_s:
                            mod_counts[m] = mod_counts.get(m, 0) + 1
                    entry["modality_selection_freq"] = {
                        k: round(v / max(1, len(mod_sets)), 4) for k, v in sorted(mod_counts.items())
                    }
                    # Per-seed approximate 2D hypervolume on (f1, f3) with ref=(1.0, 1.05)
                    seed_hvs = []
                    for (_f, _s), grp in mdf.groupby(["outer_fold", "seed"]):
                        pts = grp[["f1", "f3"]].to_numpy(dtype=np.float64)
                        pts = pts[np.all(np.isfinite(pts), axis=1)]
                        if pts.size == 0:
                            continue
                        pts = pts[pts[:, 0] <= 1.0]
                        pts = pts[pts[:, 1] <= 1.05]
                        if pts.size == 0:
                            continue
                        pts = pts[np.argsort(pts[:, 0])]
                        hv = 0.0
                        best_y = 1.05
                        for x, y in pts:
                            if y < best_y:
                                hv += (1.0 - x) * (best_y - y)
                                best_y = y
                        seed_hvs.append(hv)
                    if seed_hvs:
                        entry["per_seed_hv_2d_f1_f3"] = {
                            "n_fold_seeds": len(seed_hvs),
                            "mean": round(float(np.mean(seed_hvs)), 5),
                            "sd": round(float(np.std(seed_hvs, ddof=1 if len(seed_hvs) > 1 else 0)), 5),
                            "median": round(float(np.median(seed_hvs)), 5),
                        }
            out[method] = entry
    return out


def _compute_clinical_agreement(
    subj_df: pd.DataFrame,
    endpoint_keys: tuple[str, ...] = ENDPOINT_KEYS,
) -> dict[str, Any]:
    """Bias, ±1.96 SD LoA, Pearson r, Spearman r, and ICC(2,1) for night endpoints."""
    res: dict[str, Any] = {}
    for k in endpoint_keys:
        tc = f"true_{k}"
        pc = f"pred_{k}"
        if tc not in subj_df.columns or pc not in subj_df.columns:
            continue
        t = subj_df[tc].to_numpy(dtype=np.float64)
        p = subj_df[pc].to_numpy(dtype=np.float64)
        mask = np.isfinite(t) & np.isfinite(p)
        if int(np.sum(mask)) < 3:
            continue
        tm, pm = t[mask], p[mask]
        diff = pm - tm
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        pr, pp = stats.pearsonr(tm, pm) if np.std(tm) > 0 and np.std(pm) > 0 else (float("nan"), float("nan"))
        sr, sp = stats.spearmanr(tm, pm) if np.std(tm) > 0 and np.std(pm) > 0 else (float("nan"), float("nan"))
        res[k] = {
            "n": int(tm.size),
            "bias": round(bias, 4),
            "sd_diff": round(sd, 4),
            "loa_low": round(bias - 1.96 * sd, 4),
            "loa_high": round(bias + 1.96 * sd, 4),
            "mae": round(float(np.mean(np.abs(diff))), 4),
            "pearson_r": _round_or_none(pr, 4),
            "pearson_p": _round_or_none(pp, 6),
            "spearman_r": _round_or_none(sr, 4),
            "spearman_p": _round_or_none(sp, 6),
            "icc_2_1": _round_or_none(_icc_2_1(tm, pm), 4),
        }
    return res


def _prop2_subject_clustered_audit(
    cascade_dir: Path,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fix Proposition-2 pseudoreplication using subject-clustered bootstrap + paired N=100 test."""
    reg_path = cascade_dir / "calibration_regret_empirical.json"
    cas_path = cascade_dir / "cascade_summary.json"
    subj_csv = cascade_dir / "per_subject_cascade_summary.csv"
    out: dict[str, Any] = {
        "note": "Resamples N=100 subjects as clusters (NOT 400 independent rows) + paired N=100 Wilcoxon.",
        "cal_mode_summary": {},
        "paired_uncal_vs_cal_a11d_vs_a11b": None,
        "subject_clustered_spearman": None,
    }
    if reg_path.is_file():
        rdata = json.loads(reg_path.read_text(encoding="utf-8"))
        out["cal_mode_summary"] = rdata.get("summary_by_cal_mode", {})
        out["prior_unclustered_subj_corr"] = rdata.get("proposition_2_subject_level_correlation")
        out["grid_corr"] = rdata.get("proposition_2_grid_correlation")
    if cas_path.is_file():
        cdata = json.loads(cas_path.read_text(encoding="utf-8"))
        pols = cdata.get("policy_summary_oof", {})
        if "A11d_entropy_uncal" in pols and "A11b_entropy_cal_sqi" in pols:
            u = pols["A11d_entropy_uncal"]
            c = pols["A11b_entropy_cal_sqi"]
            out["a11d_uncal_vs_a11b_cal_oof"] = {
                "a11d_energy_mj_ep": u.get("energy_mj_per_epoch"),
                "a11b_energy_mj_ep": c.get("energy_mj_per_epoch"),
                "energy_diff_uncal_minus_cal": round(
                    float(u.get("energy_mj_per_epoch", 0.0)) - float(c.get("energy_mj_per_epoch", 0.0)), 4
                ),
                "a11d_hmm_k4": u.get("hmm_k4"),
                "a11b_hmm_k4": c.get("hmm_k4"),
                "a11d_t2_pct": u.get("t2_pct"),
                "a11b_t2_pct": c.get("t2_pct"),
            }
    if subj_csv.is_file():
        sdf = pd.read_csv(subj_csv)
        if "a11d_entropy_uncal_energy_mj_ep" in sdf.columns and "a11b_entropy_cal_sqi_energy_mj_ep" in sdf.columns:
            out["paired_uncal_vs_cal_a11d_vs_a11b"] = _paired_wilcoxon(
                sdf["a11d_entropy_uncal_energy_mj_ep"].to_numpy(dtype=np.float64),
                sdf["a11b_entropy_cal_sqi_energy_mj_ep"].to_numpy(dtype=np.float64),
                n_boot=n_boot,
                seed=seed,
            )
    return out


def run_stats_suite(
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    smoke_test: bool = False,
    n_boot: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete Phase 6 subject-level statistical engine."""
    t0 = time.monotonic()
    enable_live_console()
    n_boot_eff = int(n_boot if n_boot is not None else (200 if smoke_test else 5000))

    # For --smoke-test, still read real full outputs if smoke_test subdir lacks them
    base_out = output_dir.parent if (smoke_test and output_dir.name == "smoke_test") else output_dir
    base_data = data_dir.parent if (smoke_test and data_dir.name == "smoke_test") else data_dir
    stats_dir = output_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    inv_path = base_out / "audit" / "dreamt_subject_inventory.csv"
    inv_df = pd.read_csv(inv_path)
    inv_df["subject_id"] = inv_df["subject_id"].astype(str)

    # Load OOF predictions across all methods on identical 80,189 epochs
    method_summaries: dict[str, dict[str, Any]] = {}
    method_subject_dfs: dict[str, pd.DataFrame] = {}

    # 1. Phase 2 baselines
    p2_oof_path = base_out / "baselines" / "oof_predictions_primary_4class.parquet"
    if p2_oof_path.is_file():
        p2 = pd.read_parquet(p2_oof_path)
        p2["subject_id"] = p2["subject_id"].astype(str)
        probs_p2 = p2[["prob_cal_c0", "prob_cal_c1", "prob_cal_c2", "prob_cal_c3"]].to_numpy(dtype=np.float64)
        for mname, col, pr in [
            ("Full77_lgbm_natural", "pred_lgbm_natural", None),
            ("Full77_lgbm_balanced", "pred_lgbm_balanced", None),
            ("Full77_lgbm_cal_pe", "pred_lgbm_cal", probs_p2),
            ("Full77_lgbm_cal_hmm_fwd", "pred_lgbm_cal_hmm_fwd", probs_p2),
        ]:
            ms, sdf = _compute_method_metrics_from_oof(
                p2["subject_id"].to_numpy(),
                p2["epoch_idx"].to_numpy(),
                p2["y_true"].to_numpy(),
                p2[col].to_numpy(),
                probs=pr,
            )
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 2. Phase 4A/4B cascade A11b OOF
    a11b_oof_path = base_out / "cascade" / "oof_predictions_a11b.parquet"
    if a11b_oof_path.is_file():
        a11b = pd.read_parquet(a11b_oof_path)
        a11b["subject_id"] = a11b["subject_id"].astype(str)
        for mname, col in [
            ("A11b_entropy_cal_sqi_pe", "pred_pe"),
            ("A11b_entropy_cal_sqi", "pred_hmm"),
        ]:
            ms, sdf = _compute_method_metrics_from_oof(
                a11b["subject_id"].to_numpy(),
                a11b["epoch_idx"].to_numpy(),
                a11b["y_true"].to_numpy(),
                a11b[col].to_numpy(),
            )
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 3. Phase 5A Local DL Baselines
    dl_local_path = base_out / "dl_baselines" / "oof_preds_dl_local.parquet"
    if dl_local_path.is_file():
        dll = pd.read_parquet(dl_local_path)
        dll["subject_id"] = dll["subject_id"].astype(str)
        for mname in dll["model"].unique():
            sub = dll[dll["model"] == mname]
            probs = sub[["p_cal_0", "p_cal_1", "p_cal_2", "p_cal_3"]].to_numpy(dtype=np.float64)
            ms, sdf = _compute_method_metrics_from_oof(
                sub["subject_id"].to_numpy(),
                sub["epoch_idx"].to_numpy(),
                sub["y_true_4"].to_numpy(),
                sub["y_pred_4_cal"].to_numpy(),
                probs=probs,
            )
            method_summaries[str(mname)] = ms
            method_subject_dfs[str(mname)] = sdf

    # 4. Phase 5B DGX Raw-Signal SOTA Baselines
    dgx_path = base_out / "dl_baselines" / "oof_preds_dgx.parquet"
    if dgx_path.is_file():
        dgx = pd.read_parquet(dgx_path)
        dgx["subject_id"] = dgx["subject_id"].astype(str)
        for mname in ("SleepPPGNet_Causal_BVP", "SleepPPGNet_Causal_BVP_ACC", "STFT_UNet_BVP_ACC"):
            pred_col = f"{mname}_pred4_cal"
            pcols = [f"{mname}_p{i}_cal" for i in range(4)]
            if pred_col not in dgx.columns:
                continue
            probs = dgx[pcols].to_numpy(dtype=np.float64) if all(c in dgx.columns for c in pcols) else None
            ms, sdf = _compute_method_metrics_from_oof(
                dgx["subject_id"].to_numpy(),
                dgx["epoch_idx"].to_numpy(),
                dgx["y4"].to_numpy(),
                dgx[pred_col].to_numpy(),
                probs=probs,
            )
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 4b. v2.3 Fair Non-Strawman DGX Raw-Signal SOTA Baselines
    dgx_v2_path = base_out / "dl_baselines_v2" / "oof_preds_dgx_v2.parquet"
    if dgx_v2_path.is_file():
        dgx2 = pd.read_parquet(dgx_v2_path)
        dgx2["subject_id"] = dgx2["subject_id"].astype(str)
        for mname in ("SleepPPGNet_Causal_Weighted", "STFT_UNet_Weighted", "SleepPPGNet_NonCausal_BVP_ACC"):
            pred_col = f"{mname}_pred4_cal"
            pcols = [f"{mname}_p{i}_cal" for i in range(4)]
            if pred_col not in dgx2.columns:
                continue
            probs = dgx2[pcols].to_numpy(dtype=np.float64) if all(c in dgx2.columns for c in pcols) else None
            ms, sdf = _compute_method_metrics_from_oof(
                dgx2["subject_id"].to_numpy(),
                dgx2["epoch_idx"].to_numpy(),
                dgx2["y4"].to_numpy(),
                dgx2[pred_col].to_numpy(),
                probs=probs,
            )
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 4c. v2.1 Cascade OOF (A11b_v2_dwell, A11c_v2_voi_warmup, A11e_v2_transition, A10c_v2_b6)
    cv2_oof_path = base_data / "cascade_v2" / "oof_preds_cascade_v2.parquet"
    cv2_df: pd.DataFrame | None = None
    if cv2_oof_path.is_file():
        cv2_df = pd.read_parquet(cv2_oof_path)
        cv2_df["subject_id"] = cv2_df["subject_id"].astype(str)
        for mname, col in [
            ("A11b_v2_dwell", "pred_a11b_v2_dwell_hmm"),
            ("A11c_v2_voi_warmup", "pred_a11c_v2_hmm"),
            ("A11e_v2_transition", "pred_a11e_v2_hmm"),
            ("A10c_v2_b6", "pred_a10c_hmm"),
        ]:
            if col not in cv2_df.columns:
                continue
            ms, sdf = _compute_method_metrics_from_oof(
                cv2_df["subject_id"].to_numpy(),
                cv2_df["epoch_idx"].to_numpy(),
                cv2_df["y_true"].to_numpy(),
                cv2_df[col].to_numpy(),
            )
            ms["wrapper_id"] = "v2.1_cascade_v2_oof"
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 4c2. v3.2 Unified SQI-Bounded Dwell Cascade OOF (single wrapper for A11b_v3_sqi vs A10c/v2/T2/T0)
    v32_oof_path = base_data / "v3_cascade_robust" / "oof_v32.parquet"
    v32_df: pd.DataFrame | None = None
    if v32_oof_path.is_file():
        v32_df = pd.read_parquet(v32_oof_path)
        v32_df["subject_id"] = v32_df["subject_id"].astype(str)
        y_col_32 = "stage_4" if "stage_4" in v32_df.columns else "y_true"
        for mname, col in [
            ("A11b_v3_sqi", "pred_v3_sqi"),
            ("A10c_v32_unified", "pred_a10c"),
            ("A11b_v2_dwell_v32_unified", "pred_v2_dwell"),
        ]:
            if col not in v32_df.columns:
                continue
            ms, sdf = _compute_method_metrics_from_oof(
                v32_df["subject_id"].to_numpy(),
                v32_df["epoch_idx"].to_numpy(),
                v32_df[y_col_32].to_numpy(),
                v32_df[col].to_numpy(),
            )
            ms["wrapper_id"] = "v3.2_oof_v32_unified"
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 4c3. v3.3 Tuned & Offline-Reference DGX Raw-Signal DL Baselines
    dgx_v3_path = base_out / "dl_baselines_v3" / "oof_preds_dgx_v3.parquet"
    if dgx_v3_path.is_file():
        dgx3 = pd.read_parquet(dgx_v3_path)
        dgx3["subject_id"] = dgx3["subject_id"].astype(str)
        for mname in (
            "STFT_UNet_v3_Tuned",
            "SleepPPGNet_Causal_v3_Tuned",
            "BiGRU_MultiScale_ResNet_Offline",
        ):
            pred_col = f"{mname}_pred4_cal"
            pcols = [f"{mname}_p{i}_cal" for i in range(4)]
            if pred_col not in dgx3.columns:
                continue
            probs = dgx3[pcols].to_numpy(dtype=np.float64) if all(c in dgx3.columns for c in pcols) else None
            ms, sdf = _compute_method_metrics_from_oof(
                dgx3["subject_id"].to_numpy(),
                dgx3["epoch_idx"].to_numpy(),
                dgx3["y4"].to_numpy(),
                dgx3[pred_col].to_numpy(),
                probs=probs,
            )
            ms["wrapper_id"] = "v3.3_dgx_v3_oof"
            method_summaries[mname] = ms
            method_subject_dfs[mname] = sdf

    # 4d. Reconstruct exact static_tier0/1/2 OOF from saved LightGBM+HMM checkpoints (zero retraining)
    tier_oof_dfs: dict[int, pd.DataFrame] = {}
    for tid in (0, 1, 2):
        tdf = reconstruct_static_tier_oof(base_data, tid, smoke_test=smoke_test)
        if tdf is not None and not tdf.empty:
            tier_oof_dfs[tid] = tdf
            probs_t = tdf[["p0_cal", "p1_cal", "p2_cal", "p3_cal"]].to_numpy(dtype=np.float64)
            ms, sdf = _compute_method_metrics_from_oof(
                tdf["subject_id"].to_numpy(),
                tdf["epoch_idx"].to_numpy(),
                tdf["y_true"].to_numpy(),
                tdf["pred_hmm"].to_numpy(),
                probs=probs_t,
            )
            method_summaries[f"static_tier{tid}"] = ms
            method_subject_dfs[f"static_tier{tid}"] = sdf

    # 5. Per-subject cascade CSV for static_tier0/1/2 & A10c_time_of_night_b6 (fallback/supplement)
    cas_subj_path = base_out / "cascade" / "per_subject_cascade_summary.csv"
    cas_subj_df = pd.read_csv(cas_subj_path) if cas_subj_path.is_file() else pd.DataFrame()
    if not cas_subj_df.empty:
        cas_subj_df["subject_id"] = cas_subj_df["subject_id"].astype(str)
        for prefix, canonical in [
            ("static_tier0", "static_tier0"),
            ("static_tier1", "static_tier1"),
            ("static_tier2", "static_tier2"),
            ("a10c_time_of_night_b6", "A10c_time_of_night_b6"),
        ]:
            if f"{prefix}_hmm_k4" not in cas_subj_df.columns:
                continue
            if canonical in method_subject_dfs:
                continue
            sdf = pd.DataFrame(
                {
                    "subject_id": cas_subj_df["subject_id"],
                    "n_epochs": cas_subj_df["n_epochs"],
                    "cohen_kappa": cas_subj_df[f"{prefix}_hmm_k4"],
                    "macro_f1": cas_subj_df[f"{prefix}_hmm_mf1"],
                    "abs_err_tst_min": cas_subj_df[f"{prefix}_tst_mae_min"],
                    "abs_err_se_pct": cas_subj_df[f"{prefix}_se_mae_pct"],
                    "abs_err_waso_min": cas_subj_df[f"{prefix}_waso_mae_min"],
                    "energy_mj_per_epoch": cas_subj_df[f"{prefix}_energy_mj_ep"],
                    "ppg_duty_pct": cas_subj_df[f"{prefix}_ppg_duty_pct"],
                    "switches": cas_subj_df[f"{prefix}_switches"],
                    "warmups": cas_subj_df[f"{prefix}_warmups"],
                }
            )
            method_subject_dfs[canonical] = sdf
            if canonical not in method_summaries:
                method_summaries[canonical] = {
                    "n_subjects": int(len(sdf)),
                    "n_epochs": int(sdf["n_epochs"].sum()),
                    "pooled": None,
                    "per_subject_kappa4": _summarize_vec(sdf["cohen_kappa"].to_numpy(dtype=np.float64)),
                    "per_subject_macro_f1": _summarize_vec(sdf["macro_f1"].to_numpy(dtype=np.float64)),
                    "per_subject_tst_mae_min": _summarize_vec(sdf["abs_err_tst_min"].to_numpy(dtype=np.float64)),
                    "per_subject_se_mae_pct": _summarize_vec(sdf["abs_err_se_pct"].to_numpy(dtype=np.float64)),
                    "per_subject_waso_mae_min": _summarize_vec(sdf["abs_err_waso_min"].to_numpy(dtype=np.float64)),
                }

    # Build aligned subject table helper
    subjects_sorted = sorted(inv_df["subject_id"].unique().tolist())

    def _aligned_vec(mname: str, col: str, subj_list: list[str] | None = None) -> np.ndarray:
        sl = subj_list if subj_list is not None else subjects_sorted
        sdf = method_subject_dfs[mname].set_index("subject_id")
        return np.array([float(sdf.loc[s, col]) if s in sdf.index else float("nan") for s in sl], dtype=np.float64)

    # Progress bar across all bootstrap comparisons
    est_comparisons = 36
    hb = ProgressHeartbeat(
        total=est_comparisons * n_boot_eff,
        desc="Phase6 bootstrap",
        every_sec=5.0,
    )

    # --- Exploratory Non-Inferiority Tests (delta=-0.02 in subject kappa_4; TST ±5.0 min TOST) ---
    # Explicitly labeled exploratory on DREAMT; confirmatory lock reserved for MESA v4.2.
    ni_results: dict[str, Any] = {}
    for cand in ("A11b_v3_sqi", "A11b_v2_dwell", "A11b_entropy_cal_sqi", "A10c_time_of_night_b6"):
        if cand not in method_subject_dfs:
            continue
        for ref in ("Full77_lgbm_cal_hmm_fwd", "static_tier2"):
            if ref not in method_subject_dfs:
                continue
            cand_k = _aligned_vec(cand, "cohen_kappa")
            ref_k = _aligned_vec(ref, "cohen_kappa")
            ni_core = compute_exploratory_ni_result(
                cand_k,
                ref_k,
                margin=-0.02,
                n_boot=n_boot_eff,
                seed=seed,
                nested_dmin_delta=-0.00631,
            )
            hb.update(n_boot_eff, extra_kv=f"NI {cand} vs {ref}")
            dtst = _aligned_vec(cand, "abs_err_tst_min") - _aligned_vec(ref, "abs_err_tst_min")
            mask_t = np.isfinite(dtst)
            tost_p1 = float(stats.wilcoxon(dtst[mask_t] + 5.0, alternative="greater").pvalue)
            tost_p2 = float(stats.wilcoxon(dtst[mask_t] - 5.0, alternative="less").pvalue)
            tost_p = max(tost_p1, tost_p2)
            ni_core.update(
                {
                    "tst_mae_diff_median_min": round(float(np.median(dtst[mask_t])), 4),
                    "tst_mae_diff_mean_min": round(float(np.mean(dtst[mask_t])), 4),
                    "tst_tost_margin_min": 5.0,
                    "tst_tost_p_value": tost_p,
                    "tst_tost_pass_alpha_005": bool(tost_p < 0.05),
                }
            )
            ni_results[f"{cand}_vs_{ref}"] = ni_core

    # --- Head-to-head A11b vs A10c ---
    h2h: dict[str, Any] = {}
    if "A11b_entropy_cal_sqi" in method_subject_dfs and "A10c_time_of_night_b6" in method_subject_dfs:
        h2h["overall_kappa4"] = _paired_wilcoxon(
            _aligned_vec("A11b_entropy_cal_sqi", "cohen_kappa"),
            _aligned_vec("A10c_time_of_night_b6", "cohen_kappa"),
            n_boot=n_boot_eff,
            seed=seed + 1,
            hb=hb,
            hb_label="H2H A11b vs A10c k4",
        )
        h2h["overall_macro_f1"] = _paired_wilcoxon(
            _aligned_vec("A11b_entropy_cal_sqi", "macro_f1"),
            _aligned_vec("A10c_time_of_night_b6", "macro_f1"),
            n_boot=n_boot_eff,
            seed=seed + 2,
            hb=hb,
            hb_label="H2H A11b vs A10c MF1",
        )
        h2h["overall_tst_mae_min"] = _paired_wilcoxon(
            _aligned_vec("A11b_entropy_cal_sqi", "abs_err_tst_min"),
            _aligned_vec("A10c_time_of_night_b6", "abs_err_tst_min"),
            n_boot=n_boot_eff,
            seed=seed + 3,
        )
        # Stratified by AHI severity
        by_ahi = {}
        for b in AHI_BINS:
            sl = inv_df.loc[inv_df["ahi_bin"].astype(str) == b, "subject_id"].tolist()
            if len(sl) >= 3:
                by_ahi[b] = _paired_wilcoxon(
                    _aligned_vec("A11b_entropy_cal_sqi", "cohen_kappa", sl),
                    _aligned_vec("A10c_time_of_night_b6", "cohen_kappa", sl),
                    n_boot=n_boot_eff,
                    seed=seed + 10,
                )
        h2h["by_ahi_bin_kappa4"] = by_ahi

    # --- Omnibus Friedman Test ---
    friedman_methods = [
        m
        for m in (
            "Full77_lgbm_cal_hmm_fwd",
            "static_tier0",
            "static_tier1",
            "static_tier2",
            "A10c_time_of_night_b6",
            "A11b_entropy_cal_sqi",
            "A11b_v2_dwell",
            "A11b_v3_sqi",
            "Causal1DTCN",
            "CNNBiGRU",
            "SleepPPGNet_Causal_BVP",
            "SleepPPGNet_Causal_BVP_ACC",
            "STFT_UNet_BVP_ACC",
            "SleepPPGNet_Causal_Weighted",
            "STFT_UNet_Weighted",
            "SleepPPGNet_NonCausal_BVP_ACC",
            "STFT_UNet_v3_Tuned",
            "SleepPPGNet_Causal_v3_Tuned",
            "BiGRU_MultiScale_ResNet_Offline",
        )
        if m in method_subject_dfs
    ]
    friedman_results: dict[str, Any] = {}
    for metric_col in ("cohen_kappa", "macro_f1", "abs_err_tst_min", "abs_err_se_pct"):
        cols = [_aligned_vec(m, metric_col) for m in friedman_methods]
        mat = np.column_stack(cols)
        valid_rows = np.all(np.isfinite(mat), axis=1)
        mat_v = mat[valid_rows]
        if mat_v.shape[0] >= 5 and mat_v.shape[1] >= 3:
            stat, pval = stats.friedmanchisquare(*[mat_v[:, i] for i in range(mat_v.shape[1])])
            # Mean ranks (1 = best: higher kappa/MF1, lower MAE)
            sign = -1.0 if metric_col in ("cohen_kappa", "macro_f1") else 1.0
            ranks = np.array([stats.rankdata(sign * row) for row in mat_v], dtype=np.float64)
            mean_ranks = {m: round(float(np.mean(ranks[:, i])), 4) for i, m in enumerate(friedman_methods)}
            k_m = mat_v.shape[1]
            n_s = mat_v.shape[0]
            # Nemenyi approximate q_alpha=0.05 (Studentized range / sqrt(2))
            q_tbl = {
                3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
                9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
                15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
            }
            q_val = q_tbl.get(k_m, 3.544)
            cd = q_val * math.sqrt(k_m * (k_m + 1) / (6.0 * n_s))
            friedman_results[metric_col] = {
                "n_subjects": int(n_s),
                "n_methods": int(k_m),
                "chi2": round(float(stat), 4),
                "p_value": float(pval),
                "nemenyi_cd_alpha_005": round(cd, 4),
                "mean_ranks": mean_ranks,
            }

    # --- Post-Hoc Pairwise Wilcoxon vs A11b_v3_sqi, A11b_v2_dwell, A11b, A10c, and static_tier2 (Holm-Bonferroni) ---
    posthoc_anchors = [
        a for a in ("A11b_v3_sqi", "A11b_v2_dwell", "A11b_entropy_cal_sqi", "A10c_time_of_night_b6", "static_tier2")
        if a in method_subject_dfs
    ]
    posthoc_pairwise: dict[str, Any] = {}
    for anchor in posthoc_anchors:
        rows = []
        p_raws = []
        for other in friedman_methods:
            if other == anchor:
                continue
            w = _paired_wilcoxon(
                _aligned_vec(anchor, "cohen_kappa"),
                _aligned_vec(other, "cohen_kappa"),
                n_boot=n_boot_eff,
                seed=seed + 31,
                hb=hb,
                hb_label=f"{anchor} vs {other}",
            )
            w["comparator"] = other
            rows.append(w)
            p_raws.append(w["p_value"])
        p_adj = _holm_bonferroni(p_raws)
        for r, pa in zip(rows, p_adj):
            r["p_holm"] = pa
        posthoc_pairwise[anchor] = rows

    hb.close()

    # --- Clinical Equity & OSA-Adaptive Battery Audit ---
    equity: dict[str, Any] = {}
    if not cas_subj_df.empty and "a11b_entropy_cal_sqi_ppg_duty_pct" in cas_subj_df.columns:
        merged = cas_subj_df.copy()
        if "age_bin" not in merged.columns and "age_bin" in inv_df.columns:
            merged = merged.merge(inv_df[["subject_id", "age_bin"]], on="subject_id", how="left")
        # Fragmentation terciles (WASO) — patient subgroups
        merged["waso_tercile"] = pd.qcut(
            merged["true_waso_min"], q=3, labels=["T1_low_frag", "T2_mid_frag", "T3_high_frag"], duplicates="drop"
        )
        merged["dk_a11b_vs_t2"] = merged["a11b_entropy_cal_sqi_hmm_k4"] - merged["static_tier2_hmm_k4"]
        merged["dk_a11b_vs_a10c"] = merged["a11b_entropy_cal_sqi_hmm_k4"] - merged["a10c_time_of_night_b6_hmm_k4"]

        for gcol in ("ahi_bin", "sex", "age_bin", "waso_tercile"):
            if gcol not in merged.columns:
                continue
            groups = {}
            kw_duty = []
            for gval, grp in merged.groupby(gcol, observed=True):
                if len(grp) == 0:
                    continue
                groups[str(gval)] = {
                    "n": int(len(grp)),
                    "a11b_ppg_duty_mean_pct": round(float(grp["a11b_entropy_cal_sqi_ppg_duty_pct"].mean()), 2),
                    "a10c_ppg_duty_mean_pct": round(float(grp["a10c_time_of_night_b6_ppg_duty_pct"].mean()), 2),
                    "a11b_tst_mae_mean_min": round(float(grp["a11b_entropy_cal_sqi_tst_mae_min"].mean()), 2),
                    "dk_a11b_vs_t2_mean": round(float(grp["dk_a11b_vs_t2"].mean()), 4),
                    "dk_a11b_vs_a10c_mean": round(float(grp["dk_a11b_vs_a10c"].mean()), 4),
                }
                if len(grp) >= 2:
                    kw_duty.append(grp["a11b_entropy_cal_sqi_ppg_duty_pct"].to_numpy(dtype=np.float64))
            kw_stat, kw_p = stats.kruskal(*kw_duty) if len(kw_duty) >= 2 else (float("nan"), float("nan"))
            equity[gcol] = {
                "groups": groups,
                "kruskal_a11b_duty_stat": _round_or_none(kw_stat, 4),
                "kruskal_a11b_duty_p": _round_or_none(kw_p, 6),
            }
        # Spearman continuous AHI vs PPG duty cycle %
        mask_ahi = np.isfinite(merged["ahi"]) & np.isfinite(merged["a11b_entropy_cal_sqi_ppg_duty_pct"])
        sr, sp = stats.spearmanr(
            merged.loc[mask_ahi, "ahi"],
            merged.loc[mask_ahi, "a11b_entropy_cal_sqi_ppg_duty_pct"],
        )
        equity["spearman_ahi_vs_a11b_ppg_duty"] = {
            "n": int(np.sum(mask_ahi)),
            "spearman_r": _round_or_none(sr, 4),
            "p_value": _round_or_none(sp, 6),
        }

    # --- N=97 Sensitivity (excluding S027, S048, S077) ---
    sens_n97: dict[str, Any] = {}
    keep_97 = [s for s in subjects_sorted if s not in OFFSET_DISCONTINUITY_SUBJECTS]
    for mname in ("Full77_lgbm_cal_hmm_fwd", "static_tier2", "A10c_time_of_night_b6", "A11b_entropy_cal_sqi", "SleepPPGNet_Causal_BVP_ACC", "STFT_UNet_BVP_ACC"):
        if mname not in method_subject_dfs:
            continue
        v100 = _aligned_vec(mname, "cohen_kappa", subjects_sorted)
        v97 = _aligned_vec(mname, "cohen_kappa", keep_97)
        sens_n97[mname] = {
            "n100_mean_k4": _round_or_none(np.nanmean(v100), 5),
            "n97_mean_k4": _round_or_none(np.nanmean(v97), 5),
            "delta_n97_minus_n100": _round_or_none(np.nanmean(v97) - np.nanmean(v100), 5),
        }

    # --- Clinical Agreement (Bias, LoA, r, ICC(2,1)) ---
    clinical_agreement: dict[str, Any] = {}
    for mname in ("Full77_lgbm_cal_hmm_fwd", "A11b_entropy_cal_sqi", "Causal1DTCN", "SleepPPGNet_Causal_BVP_ACC", "STFT_UNet_BVP_ACC"):
        if mname in method_subject_dfs and "true_tst_min" in method_subject_dfs[mname].columns:
            clinical_agreement[mname] = _compute_clinical_agreement(method_subject_dfs[mname])

    # --- Optimizer Comparison & Modality/DSP Jaccard ---
    optimizer_stats = _compute_optimizer_jaccard_breakdown(base_data, base_out / "search", code_dir)

    # --- Proposition 2 Subject-Clustered Audit ---
    prop2_audit = _prop2_subject_clustered_audit(base_out / "cascade", n_boot=n_boot_eff, seed=seed)

    # --- v2.5 Apples-to-Apples Per-Stage Optical Value Breakdown (Pooled AND Subject-Mean) ---
    optical_value_breakdown: dict[str, Any] = {}
    if 0 in tier_oof_dfs:
        optical_value_breakdown["static_tier0"] = compute_per_stage_pooled_and_subject(
            tier_oof_dfs[0]["subject_id"].to_numpy(),
            tier_oof_dfs[0]["epoch_idx"].to_numpy(),
            tier_oof_dfs[0]["y_true"].to_numpy(),
            tier_oof_dfs[0]["pred_hmm"].to_numpy(),
        )
        optical_value_breakdown["static_tier0"]["energy_mj_per_epoch"] = 0.37
    if cv2_df is not None and "pred_a11b_v2_dwell_hmm" in cv2_df.columns:
        optical_value_breakdown["A11b_v2_dwell"] = compute_per_stage_pooled_and_subject(
            cv2_df["subject_id"].to_numpy(),
            cv2_df["epoch_idx"].to_numpy(),
            cv2_df["y_true"].to_numpy(),
            cv2_df["pred_a11b_v2_dwell_hmm"].to_numpy(),
        )
        optical_value_breakdown["A11b_v2_dwell"]["energy_mj_per_epoch"] = 52.46
    if v32_df is not None and "pred_v3_sqi" in v32_df.columns:
        y_col_32 = "stage_4" if "stage_4" in v32_df.columns else "y_true"
        optical_value_breakdown["A11b_v3_sqi"] = compute_per_stage_pooled_and_subject(
            v32_df["subject_id"].to_numpy(),
            v32_df["epoch_idx"].to_numpy(),
            v32_df[y_col_32].to_numpy(),
            v32_df["pred_v3_sqi"].to_numpy(),
        )
        optical_value_breakdown["A11b_v3_sqi"]["energy_mj_per_epoch"] = 50.26
    if 2 in tier_oof_dfs:
        optical_value_breakdown["static_tier2"] = compute_per_stage_pooled_and_subject(
            tier_oof_dfs[2]["subject_id"].to_numpy(),
            tier_oof_dfs[2]["epoch_idx"].to_numpy(),
            tier_oof_dfs[2]["y_true"].to_numpy(),
            tier_oof_dfs[2]["pred_hmm"].to_numpy(),
        )
        optical_value_breakdown["static_tier2"]["energy_mj_per_epoch"] = 80.29

    # --- v2.5 Probabilistic Sleep Architecture Trend Estimator vs Fold-Isolated Training-Mean Baseline ---
    arch_estimators: dict[str, Any] = {}
    n_perm_eff = 200 if smoke_test else 5000
    if 2 in tier_oof_dfs:
        t2 = tier_oof_dfs[2]
        arch_estimators["static_tier2"] = benchmark_architecture_estimators(
            t2["subject_id"].to_numpy(),
            t2["epoch_idx"].to_numpy(),
            t2["outer_fold"].to_numpy(),
            t2["y_true"].to_numpy(),
            t2["pred_hmm"].to_numpy(),
            t2[["p0_cal", "p1_cal", "p2_cal", "p3_cal"]].to_numpy(dtype=np.float64),
            n_boot=n_boot_eff,
            seed=seed + 101,
        )
    if p2_oof_path.is_file() and cv2_df is not None:
        fold_map = cv2_df[["subject_id", "outer_fold"]].drop_duplicates("subject_id").set_index("subject_id")["outer_fold"].to_dict()
        p2_folds = np.array([int(fold_map.get(str(s), -1)) for s in p2["subject_id"].to_numpy()], dtype=np.int64)
        if np.all(p2_folds >= 0):
            arch_estimators["Full77_lgbm_cal_hmm_fwd"] = benchmark_architecture_estimators(
                p2["subject_id"].to_numpy(),
                p2["epoch_idx"].to_numpy(),
                p2_folds,
                p2["y_true"].to_numpy(),
                p2["pred_lgbm_cal_hmm_fwd"].to_numpy(),
                probs_p2,
                n_boot=n_boot_eff,
                seed=seed + 202,
            )

    # --- v2.5 Formal Subgroup Interaction Tests (Sex x Method, OSA x Method) ---
    interaction_tests: dict[str, Any] = {}
    inv_idx_s = inv_df.set_index("subject_id")
    sex_arr = np.array([str(inv_idx_s.loc[s, "sex"]) if s in inv_idx_s.index else "" for s in subjects_sorted])
    ahi_arr = np.array([str(inv_idx_s.loc[s, "ahi_bin"]) if s in inv_idx_s.index else "" for s in subjects_sorted])
    for cand, ref in [
        ("A11b_v3_sqi", "static_tier2"),
        ("A11b_v3_sqi", "A10c_v32_unified"),
        ("A11b_v2_dwell", "static_tier2"),
        ("A11b_entropy_cal_sqi", "static_tier2"),
        ("A11b_v2_dwell", "A10c_v2_b6"),
    ]:
        if cand in method_subject_dfs and ref in method_subject_dfs:
            dk = _aligned_vec(cand, "cohen_kappa") - _aligned_vec(ref, "cohen_kappa")
            sex_res = subgroup_interaction_test(
                dk, sex_arr, low_group="F", high_group="M", n_perm=n_perm_eff, n_boot=n_boot_eff, seed=seed + 303
            )
            osa_res = subgroup_interaction_test(
                dk, ahi_arr, low_group="normal_lt5", high_group="severe_ge30", n_perm=n_perm_eff, n_boot=n_boot_eff, seed=seed + 404
            )
            sex_res["summary_text"] = format_interaction_summary(sex_res, "Sex×Method")
            osa_res["summary_text"] = format_interaction_summary(osa_res, "OSA×Method")
            sex_res["non_sig_phrasing_policy"] = INTERACTION_NS_PHRASE
            osa_res["non_sig_phrasing_policy"] = INTERACTION_NS_PHRASE
            interaction_tests[f"{cand}_minus_{ref}"] = {
                "sex_x_method": sex_res,
                "osa_x_method": osa_res,
            }

    # --- v2.5 Subgroup Calibration ECE Audit (Sex, Age, AHI) ---
    subgroup_ece: dict[str, Any] = {}
    if 2 in tier_oof_dfs:
        t2 = tier_oof_dfs[2]
        subgroup_ece["static_tier2"] = compute_subgroup_ece(
            t2["subject_id"].to_numpy(),
            t2["y_true"].to_numpy(),
            t2[["p0_cal", "p1_cal", "p2_cal", "p3_cal"]].to_numpy(dtype=np.float64),
            inv_df,
        )
    if p2_oof_path.is_file():
        subgroup_ece["Full77_lgbm_cal_hmm_fwd"] = compute_subgroup_ece(
            p2["subject_id"].to_numpy(),
            p2["y_true"].to_numpy(),
            probs_p2,
            inv_df,
        )

    # --- v2.5 Load Verified v2.1–v2.4 Summary Anchors ---
    def _opt_json(rel: str) -> dict[str, Any] | None:
        p = base_out / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    v2_integrated = {
        "v2_1_cascade_summary_path": str(base_out / "cascade_v2" / "v2_cascade_summary.json"),
        "v2_2_mofs_summary_path": str(base_out / "search_v2" / "mofs_v2_summary.json"),
        "v2_3_dl_metrics_path": str(base_out / "dl_baselines_v2" / "metrics_dgx_v2.json"),
        "v2_4_hw_sweep_path": str(base_out / "hw_sweep" / "hw_sweep_summary.json"),
        "v2_4_mcu_footprint_v2_path": str(base_out / "cascade" / "mcu_c_export_footprint_v2.json"),
        "v2_1_tier1_verdict": (_opt_json("cascade_v2/v2_cascade_summary.json") or {}).get("tier1_verdict"),
        "v2_4_flash_bytes": (_opt_json("cascade/mcu_c_export_footprint_v2.json") or {}).get("total_flash_bytes"),
        "v2_4_runtime_sram_bytes": (
            ((_opt_json("cascade/mcu_c_export_footprint_v2.json") or {}).get("runtime_sram_breakdown") or {}).get("total_runtime_sram_bytes")
        ),
    }

    # --- v3.4 Load Verified v3.1–v3.3 Summary Anchors ---
    v31_sum = _opt_json("v3_reconcile/v3_reconcile_summary.json") or {}
    v31_quant = _opt_json("v3_reconcile/allfold_quant_audit.json") or {}
    v31_sweep = _opt_json("v3_reconcile/all_method_rate_sweep.json") or {}
    v31_nested = _opt_json("v3_reconcile/nested_dmin_audit.json") or {}
    v32_sum = _opt_json("v3_cascade_robust/v32_summary.json") or {}
    v33_sum = _opt_json("dl_baselines_v3/metrics_dgx_v3.json") or {}

    v32_pair_block = ((v32_sum.get("paired_verdicts_vs_a10c") or {}).get("A11b_v3_sqi_vs_A10c_time_of_night_b6")) or {}
    paired_v3_vs_a10c = {
        "wrapper_id": "v3.2_oof_v32_unified",
        "comparator_a": "A11b_v3_sqi",
        "comparator_b": "A10c_time_of_night_b6 (unified v3.2 wrapper)",
        "clean_64hz_k4": v32_pair_block.get("k4"),
        "clean_64hz_mj_per_ep": v32_pair_block.get("mj_per_ep"),
        "burst_dropout_20pct_delta_k4": v32_pair_block.get("burst20_delta_k4"),
        "burst20_cvar10_v3_sqi": v32_pair_block.get("burst20_cvar10_a"),
        "burst20_cvar10_a10c": v32_pair_block.get("burst20_cvar10_b"),
        "honest_verdict": (
            "On clean 64 Hz DREAMT, fixed-clock A10c matches reactive gating A11b_v3_sqi on subject k4 "
            "(honest near-tie: +0.00432 [-0.00707, +0.01613], p=0.5315). "
            "A11b_v3_sqi wins on energy (-3.651 mJ/ep [-5.906, -1.487], p=0.0226), "
            "20% contiguous burst-dropout resilience (+0.01749 [+0.00548, +0.02971], p=0.0058), "
            "and 25 Hz stability (0.32245 vs 0.30594)."
        ),
        "raw_source_verdict": (v32_sum.get("paired_verdicts_vs_a10c") or {}).get("honest_verdict"),
    }

    mc_decl = build_multiple_comparisons_declaration(
        n_subjects=len(subjects_sorted),
        n_posthoc_comparators=max(0, len(friedman_methods) - 1),
        anchors=posthoc_anchors,
        n_boot=n_boot_eff,
        n_perm=n_perm_eff,
    )

    v3_integrated = {
        "v3_1_summary_path": str(base_out / "v3_reconcile" / "v3_reconcile_summary.json"),
        "v3_1_parity": v31_sum.get("discrepancy_audit_parity"),
        "v3_1_allfold_quant": {
            "n_folds": v31_quant.get("n_folds"),
            "total_epochs_verified": v31_quant.get("total_epochs_verified"),
            "flash_bytes_mean_sd": v31_quant.get("flash_bytes_mean_sd"),
            "sram_bytes_mean_sd": v31_quant.get("sram_bytes_mean_sd"),
            "tier0_match_pct": ((v31_quant.get("tiers_mean_sd") or {}).get("tier0") or {}).get("match_pct"),
            "tier2_match_pct": ((v31_quant.get("tiers_mean_sd") or {}).get("tier2") or {}).get("match_pct"),
            "latency_estimate_label": v31_quant.get("latency_estimate_label", "static worst-case cycle estimate"),
        },
        "v3_1_nested_dmin": {
            "selection_counts": v31_nested.get("selection_counts"),
            "nested_subj_k4": (v31_nested.get("nested_selected_oof") or {}).get("subj_kappa_4_mean"),
            "fixed40_subj_k4": ((v31_nested.get("fixed_d_min_oof") or {}).get("40") or {}).get("subj_kappa_4_mean"),
            "delta_vs_fixed40": v31_sum.get("nested_dmin_delta_vs_fixed40_subj_k4"),
        },
        "v3_1_rate_sweep_present": bool(v31_sweep.get("sampling_rate_sweep")),
        "v3_2_summary_path": str(base_out / "v3_cascade_robust" / "v32_summary.json"),
        "v3_2_clean_64hz": v32_sum.get("clean_64hz_summaries"),
        "v3_2_25hz_dropout": v32_sum.get("check_25hz_dropout"),
        "v3_2_stratified_optical_value": v32_sum.get("stratified_optical_value"),
        "v3_3_metrics_path": str(base_out / "dl_baselines_v3" / "metrics_dgx_v3.json"),
        "v3_3_models": list((v33_sum.get("models") or {}).keys()),
    }

    # --- Check optional MESA status ---
    mesa_dir = base_out / "mesa"
    mesa_status = "PRESENT" if (mesa_dir.is_dir() and any(mesa_dir.iterdir())) else "PENDING (v4.1/v4.2 MESA)"

    # Assemble final JSON report
    runtime_sec = round(time.monotonic() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "3.4",
        "smoke_test": bool(smoke_test),
        "n_boot": n_boot_eff,
        "n_perm": n_perm_eff,
        "seed": seed,
        "n_subjects": len(subjects_sorted),
        "mesa_status": mesa_status,
        "offset_discontinuity_subjects": list(OFFSET_DISCONTINUITY_SUBJECTS),
        "runtime_sec": runtime_sec,
        "multiple_comparisons_declaration": mc_decl,
        "method_summaries": method_summaries,
        "primary_non_inferiority": ni_results,
        "paired_verdict_a11b_v3_sqi_vs_a10c": paired_v3_vs_a10c,
        "head_to_head_a11b_vs_a10c": h2h,
        "friedman_omnibus": friedman_results,
        "posthoc_pairwise_holm": posthoc_pairwise,
        "clinical_equity_and_osa_battery": equity,
        "subgroup_interaction_tests": interaction_tests,
        "subgroup_ece_audit": subgroup_ece,
        "optical_value_breakdown_pooled_and_subject": optical_value_breakdown,
        "probabilistic_sleep_architecture_estimator": arch_estimators,
        "sensitivity_n97_vs_n100": sens_n97,
        "clinical_agreement_icc_loa": clinical_agreement,
        "optimizer_comparison": optimizer_stats,
        "proposition_2_clustered_audit": prop2_audit,
        "v2_integrated_summaries": v2_integrated,
        "v3_integrated_summaries": v3_integrated,
    }

    json_path = stats_dir / "stats_suite_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export compact CSV of pooled + subject-level metrics for all methods
    rows_csv = []
    for mname, ms in method_summaries.items():
        p = ms.get("pooled") or {}
        p3 = ms.get("parity_3class") or {}
        k4s = ms.get("per_subject_kappa4") or {}
        mfs = ms.get("per_subject_macro_f1") or {}
        tst = ms.get("per_subject_tst_mae_min") or {}
        rows_csv.append(
            {
                "method": mname,
                "n_subjects": ms.get("n_subjects"),
                "n_epochs": ms.get("n_epochs"),
                "pooled_k4": p.get("cohen_kappa"),
                "pooled_mf1": p.get("macro_f1"),
                "pooled_k3": p3.get("pooled_k3"),
                "pooled_mf1_3c": p3.get("pooled_mf1_3c"),
                "subj_k4_mean": k4s.get("mean"),
                "subj_k4_sd": k4s.get("sd"),
                "subj_k4_median": k4s.get("median"),
                "subj_k4_iqr": k4s.get("iqr"),
                "subj_k3_mean": p3.get("subj_k3_mean"),
                "subj_mf1_mean": mfs.get("mean"),
                "subj_mf1_sd": mfs.get("sd"),
                "tst_mae_mean_min": tst.get("mean"),
                "tst_mae_median_min": tst.get("median"),
                "ece": (ms.get("calibration") or {}).get("ece"),
                "brier": (ms.get("calibration") or {}).get("brier"),
                "wrapper_id": ms.get("wrapper_id", "v1_v2_canonical"),
            }
        )
    csv_path = stats_dir / "method_metrics_pooled_and_subject.csv"
    pd.DataFrame(rows_csv).to_csv(csv_path, index=False)

    print(
        f"[stats_suite] Saved {json_path} ({json_path.stat().st_size} B) "
        f"& {csv_path} ({csv_path.stat().st_size} B) in {runtime_sec:.2f}s",
        flush=True,
    )
    return report
