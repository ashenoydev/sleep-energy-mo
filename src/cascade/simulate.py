"""Phase 4A orchestration: 3-tier causal cascade, ablations A10-A12, and reporting.

Implements:
- A10a: Periodic Clock Duty Cycle (matched PPG duty cycle to A11b)
- A10b: Random Escalation (matched PPG duty cycle, 5 seeds)
- A10c: Time-of-Night Block Schedule (fixed B=6 blocks optimized on inner folds)
- A11a: Causal Calibrated Entropy + Hysteresis (no SQI gate)
- A11b: Causal Calibrated Entropy + Hysteresis + SQI Gating (primary proposed cascade)
- A11c: Value-of-Information Utility U = (H_tilde_t - E[H_{t+1}|k',o_t]) / (E(k') + E_switch)
- A11d: Uncalibrated Causal Entropy + Hysteresis (isolates Proposition 2 calibration effect)
- A12 : Non-Causal Reference (non-causal feature cache + centered 5-ep & whole-night smoothing)

Also logs:
- Both per-epoch and tuned weighted causal-HMM (decision_delay_sec=0) metrics for every policy.
- Full-Set `balanced` reference row.
- Matched-energy static comparison (interpolated outer-test anchors).
- Battery life sensitivity under +0 uW, +50 uW, +100 uW platform overhead floors (ASSUMPTION).
- Live tmux progress lines + atomic `OUTPUT_DIR/cascade/live_progress.json`.
"""
from __future__ import annotations

import datetime
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.audit.label_maps import get_class_names
from src.cascade.gate import (
    COUNTERFACTUAL_STAMP,
    CascadeCosts,
    GateConfig,
    SimulationResult,
    compute_ppg_warmup_penalty_mj,
    normalized_entropy,
    project_battery_nights,
    simulate_cohort_entropy_gate,
    simulate_cohort_schedule,
    simulate_cohort_voi_gate,
)
from src.cascade.tiers import (
    TierModelBundle,
    apply_weighted_hmm_by_subject,
    build_outer_fold_tiers,
    compute_partial_ppg_abort_energy_mj,
    fit_lgbm_model,
    predict_proba_lgbm,
    save_tier_checkpoint_atomic,
    tune_weighted_hmm,
)
from src.energy.dag import ESTIMATE_STAMP, EnergyDAG, MCUProfile, load_yaml_file
from src.eval.metrics import (
    compute_mean_predictor_mae,
    compute_subject_and_pooled_metrics,
)
from src.features.registry import all_feature_names
from src.models.temporal_smoother import (
    CausalHMMSmoother,
    apply_smoother_by_subject,
    centered_moving_average_smooth,
)
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers
from src.utils.progress import ProgressHeartbeat, _format_duration, enable_live_console

_LABEL_COL_BY_SCHEME = {
    "primary_4class": "stage_4",
    "secondary_3class": "stage_3",
    "secondary_5class": "stage_5",
}


def _update_live_progress(
    path: Path,
    scratch_dir: Path,
    payload: dict[str, Any],
) -> None:
    payload = dict(payload)
    payload["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    atomic_save_json(payload, path, scratch_dir, indent=2, sort_keys=False)


def _emit_cascade_line(
    fold_idx: int,
    n_folds: int,
    policy: str,
    step: int,
    total: int,
    *,
    ppg_duty_pct: float,
    k4: float,
    elapsed_sec: float,
    label: str = "grid",
) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    pct = int(round(100.0 * min(step, max(1, total)) / max(1, total)))
    rate = step / elapsed_sec if elapsed_sec > 1e-6 and step > 0 else 0.0
    rem = max(0, total - step)
    eta = _format_duration(rem / rate) if rate > 1e-6 else "calc"
    print(
        f"[{ts}] [Cascade F{fold_idx + 1}/{n_folds} | {policy}] "
        f"{label} {step}/{total} ({pct}%) | "
        f"ppg_duty={ppg_duty_pct:.1f}% | k4={k4:.4f} | "
        f"elapsed={_format_duration(elapsed_sec)} | ETA={eta}",
        flush=True,
    )


def _build_gate_grid(
    ent_values: np.ndarray,
    quantile_grid: Sequence[float],
    ema_lambda_grid: Sequence[float],
    dwell_epochs_grid: Sequence[int],
    *,
    use_motion_sqi_pregate: bool,
    use_ppg_sqi_fallback: bool,
) -> list[tuple[dict[str, float | int], GateConfig]]:
    qs = sorted(float(q) for q in quantile_grid)
    q_vals = {q: float(np.quantile(ent_values, q)) for q in qs}
    combos: list[tuple[dict[str, float | int], GateConfig]] = []
    for i, q_down in enumerate(qs):
        for q_up in qs[i + 1 :]:
            tau_down_21 = q_vals[q_down]
            tau_up_12 = max(q_vals[q_up], tau_down_21 + 1e-4)
            q_up_01 = max(0.05, q_up - 0.30)
            q_down_10 = max(0.02, q_up_01 - 0.12)
            tau_up_01 = float(np.quantile(ent_values, q_up_01))
            tau_down_10 = min(float(np.quantile(ent_values, q_down_10)), tau_up_01 - 1e-4)
            for lam in ema_lambda_grid:
                for dwell in dwell_epochs_grid:
                    meta = {
                        "q_down_21": round(q_down, 3),
                        "q_up_12": round(q_up, 3),
                        "ema_lambda": float(lam),
                        "dwell_epochs": int(dwell),
                    }
                    gc = GateConfig(
                        tau_up_01=tau_up_01,
                        tau_down_10=tau_down_10,
                        tau_up_12=tau_up_12,
                        tau_down_21=tau_down_21,
                        ema_lambda=float(lam),
                        dwell_epochs=int(dwell),
                        use_motion_sqi_pregate=use_motion_sqi_pregate,
                        use_ppg_sqi_fallback=use_ppg_sqi_fallback,
                    )
                    combos.append((meta, gc))
    return combos


def _select_operating_point(
    sweep_rows: list[dict[str, Any]],
    target_kappa: float,
) -> dict[str, Any]:
    """Select lowest-energy config meeting inner-fold k4 >= target_kappa, else highest k4."""
    feasible = [r for r in sweep_rows if r["inner_kappa_4"] >= target_kappa]
    if feasible:
        return min(feasible, key=lambda r: (r["inner_energy_mj"], -r["inner_kappa_4"]))
    # Fallback: Pareto-balanced highest kappa (tie-break lower energy)
    return max(sweep_rows, key=lambda r: (r["inner_kappa_4"], -r["inner_energy_mj"]))


def _evaluate_policy_metrics(
    sid: np.ndarray,
    ep: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    energies_mj: np.ndarray,
    tiers: np.ndarray,
    *,
    hmm_outer: CausalHMMSmoother,
    hmm_tw: float,
    hmm_pp: float,
    scheme: str,
    epoch_sec: float,
    night_hours: float,
    battery_energy_j: float,
    overhead_uW_list: Sequence[float],
    ref_mae: dict[str, float] | None,
    warmup_events: int = 0,
    sqi_aborts: int = 0,
    motion_blocks: int = 0,
    full_set_energy_mj: float = 81.9017,
) -> dict[str, Any]:
    """Compute both per-epoch and weighted causal-HMM (delay=0s) metrics plus energy/battery."""
    pred_pe = np.argmax(probs, axis=1).astype(np.int64)
    pe_res = compute_subject_and_pooled_metrics(
        sid, ep, y_true, pred_pe,
        scheme=scheme, epoch_sec=int(epoch_sec),
        probs=probs, ref_mean_predictor_mae=ref_mae,
    )
    sp_hmm, pred_hmm = apply_weighted_hmm_by_subject(
        sid, ep, probs, hmm=hmm_outer,
        transition_weight=hmm_tw, prior_power=hmm_pp,
    )
    hmm_res = compute_subject_and_pooled_metrics(
        sid, ep, y_true, pred_hmm,
        scheme=scheme, epoch_sec=int(epoch_sec),
        probs=sp_hmm, ref_mean_predictor_mae=ref_mae,
    )
    mean_e = float(np.mean(energies_mj)) if energies_mj.size > 0 else 0.0
    n = max(1, int(tiers.size))
    occ = {
        "tier0_pct": round(100.0 * float(np.sum(tiers == 0)) / n, 3),
        "tier1_pct": round(100.0 * float(np.sum(tiers == 1)) / n, 3),
        "tier2_pct": round(100.0 * float(np.sum(tiers == 2)) / n, 3),
    }
    battery_nights = {
        f"overhead_{int(uw)}uW": round(
            project_battery_nights(
                mean_e,
                battery_energy_j=battery_energy_j,
                epoch_sec=epoch_sec,
                night_hours=night_hours,
                overhead_uw=float(uw),
            ),
            2,
        )
        for uw in overhead_uW_list
    }
    return {
        "mean_energy_mj_per_epoch": round(mean_e, 4),
        "f3_relative_to_full": round(mean_e / max(full_set_energy_mj, 1e-6), 5),
        "energy_reduction_vs_full_x": round(full_set_energy_mj / max(mean_e, 1e-6), 3),
        "tier_occupancy": occ,
        "warmup_events": int(warmup_events),
        "sqi_aborts": int(sqi_aborts),
        "motion_blocks": int(motion_blocks),
        "battery_nights_150mah_3p7v": battery_nights,
        "per_epoch": {
            "kappa_4": pe_res["pooled"]["cohen_kappa"],
            "macro_f1": pe_res["pooled"]["macro_f1"],
            "subj_kappa_mean": pe_res["per_subject_mean"]["cohen_kappa"],
            "subj_kappa_std": pe_res["per_subject_mean"]["cohen_kappa_std"],
            "tst_mae_min": pe_res["endpoint_mae"].get("tst_min"),
            "f2": pe_res["f2_composite_normalized_error"],
            "ece": pe_res["calibration"]["ece"],
            "brier": pe_res["calibration"]["brier"],
            "decision_delay_sec": 0.0,
        },
        "causal_hmm": {
            "transition_weight": float(hmm_tw),
            "prior_power": float(hmm_pp),
            "kappa_4": hmm_res["pooled"]["cohen_kappa"],
            "macro_f1": hmm_res["pooled"]["macro_f1"],
            "subj_kappa_mean": hmm_res["per_subject_mean"]["cohen_kappa"],
            "subj_kappa_std": hmm_res["per_subject_mean"]["cohen_kappa_std"],
            "tst_mae_min": hmm_res["endpoint_mae"].get("tst_min"),
            "f2": hmm_res["f2_composite_normalized_error"],
            "ece": hmm_res["calibration"]["ece"],
            "brier": hmm_res["calibration"]["brier"],
            "decision_delay_sec": 0.0,
        },
        "estimate_stamp": ESTIMATE_STAMP,
        "counterfactual_stamp": COUNTERFACTUAL_STAMP,
    }


def _interpolate_static_kappa(energy_mj: float, anchors: list[tuple[float, float]]) -> float:
    """Linearly interpolate static outer-test kappa_4 at exact `energy_mj`."""
    pts = sorted(anchors, key=lambda x: x[0])
    if energy_mj <= pts[0][0]:
        return float(pts[0][1])
    if energy_mj >= pts[-1][0]:
        return float(pts[-1][1])
    for (e0, k0), (e1, k1) in zip(pts[:-1], pts[1:]):
        if e0 <= energy_mj <= e1:
            t = (energy_mj - e0) / max(e1 - e0, 1e-9)
            return float(k0 + t * (k1 - k0))
    return float(pts[-1][1])


def _make_periodic_schedule(n: int, duty_frac: float, block_len: int = 5) -> np.ndarray:
    """Periodic clock duty cycle switching between Tier 1 and Tier 2."""
    tiers = np.ones(n, dtype=np.int8)
    d = float(np.clip(duty_frac, 0.0, 1.0))
    if d <= 0.0:
        return tiers
    if d >= 1.0:
        return np.full(n, 2, dtype=np.int8)
    period = max(block_len + 1, int(round(block_len / d)))
    for i in range(n):
        if (i % period) < block_len:
            tiers[i] = 2
    return tiers


def _make_random_schedule(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    duty_frac: float,
    seed: int,
    dwell: int = 5,
) -> np.ndarray:
    """Random escalation matched to `duty_frac` using block-level draws (length=dwell)."""
    rng = np.random.default_rng(seed)
    n = subject_ids.size
    tiers = np.ones(n, dtype=np.int8)
    d = float(np.clip(duty_frac, 0.0, 1.0))
    if d <= 0.0:
        return tiers
    if d >= 1.0:
        return np.full(n, 2, dtype=np.int8)
    order = np.lexsort((epoch_idx, subject_ids))
    sid_s = subject_ids[order]
    bounds = np.flatnonzero(sid_s[1:] != sid_s[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    for s, e in zip(starts, ends):
        pos = order[s:e]
        t_len = pos.size
        blk = 0
        while blk < t_len:
            end_b = min(t_len, blk + max(1, dwell))
            if rng.random() < d:
                tiers[pos[blk:end_b]] = 2
            blk = end_b
    return tiers


def _make_night_block_schedule(
    epoch_idx: np.ndarray,
    n_blocks: int,
    active_blocks: set[int],
    max_epoch_per_subject: np.ndarray,
) -> np.ndarray:
    """Assign each epoch to night block b in [0, B-1]; Tier 2 if b in active_blocks else Tier 1."""
    frac = np.clip(epoch_idx / np.maximum(max_epoch_per_subject, 1.0), 0.0, 0.999999)
    b_ids = np.floor(frac * n_blocks).astype(np.int64)
    return np.where(np.isin(b_ids, list(active_blocks)), 2, 1).astype(np.int8)


def _subject_max_epoch(subject_ids: np.ndarray, epoch_idx: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"sid": subject_ids, "ep": epoch_idx})
    max_map = df.groupby("sid")["ep"].transform("max").to_numpy(dtype=np.float64)
    return np.maximum(max_map, 1.0)


def _tune_policy_hmm(
    bundles: Mapping[int, TierModelBundle],
    inner_res: SimulationResult,
    *,
    scheme: str,
    epoch_sec: int,
    tw_grid: Sequence[float],
    pp_grid: Sequence[float],
    f2_tol: float,
) -> tuple[float, float, dict[str, Any]]:
    b0 = bundles[0]
    recs = []
    for i_idx, (s, e) in enumerate(b0.inner_fold_slices):
        hm_i = b0.inner_hmms[i_idx] if i_idx < len(b0.inner_hmms) else b0.hmm_outer
        recs.append((b0.inner_sid[s:e], b0.inner_ep[s:e], b0.inner_y[s:e], inner_res.probs[s:e], hm_i))
    return tune_weighted_hmm(
        recs, scheme=scheme, epoch_sec=epoch_sec,
        transition_weight_grid=tw_grid, prior_power_grid=pp_grid, f2_tol=f2_tol,
    )


def _fit_voi_predictor(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    inner_y: np.ndarray,
    b0: TierModelBundle,
    b1: TierModelBundle,
    b2: TierModelBundle,
    *,
    voi_cfg: Mapping[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit inner-fold LightGBM regressor predicting E[H_{t+1} | k'=2, o_t] from Tier-1 features + SQI."""
    feat_cols = list(dict.fromkeys(list(b1.feature_names) + ["acc_motion_sqi_flag"]))
    feat_cols = [c for c in feat_cols if c in df_tr.columns]
    X_tr_raw = df_tr[feat_cols].to_numpy(dtype=np.float32)
    X_te_raw = df_te[feat_cols].to_numpy(dtype=np.float32)

    # Align target entropy H(p_t2_cal) with inner_sid/inner_ep order
    tr_key = pd.DataFrame(
        {"subject_id": df_tr["subject_id"].to_numpy(), "epoch_idx": df_tr["epoch_idx"].to_numpy(dtype=np.int64)}
    )
    tr_key["_row"] = np.arange(len(df_tr), dtype=np.int64)
    in_key = pd.DataFrame(
        {"subject_id": b0.inner_sid, "epoch_idx": b0.inner_ep.astype(np.int64)}
    )
    merged = in_key.merge(tr_key, on=["subject_id", "epoch_idx"], how="left")
    row_idx = merged["_row"].fillna(0).to_numpy(dtype=np.int64)
    X_in = X_tr_raw[row_idx]
    h2_in = normalized_entropy(b2.inner_probs_cal)
    h1_in = normalized_entropy(b1.inner_probs_cal)
    h0_in = normalized_entropy(b0.inner_probs_cal)
    X_in_aug = np.column_stack([X_in, h0_in, h1_in]).astype(np.float32)

    n_est = int(voi_cfg.get("n_estimators", 80))
    lr = float(voi_cfg.get("learning_rate", 0.05))
    leaves = int(voi_cfg.get("num_leaves", 15))

    pred_in = np.zeros(h2_in.size, dtype=np.float64)
    n_in = len(b0.inner_fold_slices)
    for i_idx, (s, e) in enumerate(b0.inner_fold_slices):
        mask = np.ones(h2_in.size, dtype=bool)
        mask[s:e] = False
        if not np.any(mask):
            pred_in[s:e] = float(np.mean(h2_in))
            continue
        reg = lgb.LGBMRegressor(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed + i_idx,
            n_jobs=cap_workers(n_jobs),
            verbose=-1,
        )
        reg.fit(X_in_aug[mask], h2_in[mask])
        pred_in[s:e] = np.clip(reg.predict(X_in_aug[s:e]), 0.0, 1.0)

    # Outer regressor on all outer-train rows
    reg_outer = lgb.LGBMRegressor(
        n_estimators=n_est,
        learning_rate=lr,
        num_leaves=leaves,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed + 99,
        n_jobs=cap_workers(n_jobs),
        verbose=-1,
    )
    reg_outer.fit(X_in_aug, h2_in)
    h0_te = normalized_entropy(b0.test_probs_cal)
    h1_te = normalized_entropy(b1.test_probs_cal)
    X_te_aug = np.column_stack([X_te_raw, h0_te, h1_te]).astype(np.float32)
    pred_te = np.clip(reg_outer.predict(X_te_aug), 0.0, 1.0)
    return pred_in, pred_te


def _extract_sqi_flags(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (motion_artifact, ppg_sqi_pass) boolean arrays.

    In `extract_dreamt.py` line 395, `acc_motion_sqi_flag = 1.0 if mag_std <= 0.15 else 0.0`.
    Thus raw 1.0 = CLEAN/low-motion (allows Tier-2 escalation) and 0.0 = HIGH-MOTION artifact
    (blocks Tier-2 escalation). We invert explicitly into `motion_artifact`.
    """
    if "acc_motion_sqi_flag" in df.columns:
        motion_artifact = (df["acc_motion_sqi_flag"].fillna(1).to_numpy(dtype=np.float64) < 0.5)
    else:
        motion_artifact = np.zeros(len(df), dtype=bool)
    if "ppg_sqi_pass" in df.columns:
        sqi_ok = (df["ppg_sqi_pass"].fillna(1).to_numpy(dtype=np.float64) > 0.5)
    else:
        sqi_ok = np.ones(len(df), dtype=bool)
    return motion_artifact, sqi_ok


def _align_sqi_to_inner(
    df_tr: pd.DataFrame,
    inner_sid: np.ndarray,
    inner_ep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    motion_art_tr, sqi_tr = _extract_sqi_flags(df_tr)
    key_df = pd.DataFrame({
        "subject_id": df_tr["subject_id"].to_numpy(),
        "epoch_idx": df_tr["epoch_idx"].to_numpy(dtype=np.int64),
        "_ma": motion_art_tr,
        "_sqi": sqi_tr,
    })
    in_df = pd.DataFrame({
        "subject_id": inner_sid,
        "epoch_idx": inner_ep.astype(np.int64),
    })
    m = in_df.merge(key_df, on=["subject_id", "epoch_idx"], how="left")
    return (
        m["_ma"].fillna(False).to_numpy(dtype=bool),
        m["_sqi"].fillna(True).to_numpy(dtype=bool),
    )


def _load_or_make_splits(
    subjects: list[str],
    splits_path: Path | None,
    *,
    smoke_test: bool,
) -> list[dict[str, Any]]:
    if splits_path is not None and splits_path.is_file():
        data = json.loads(splits_path.read_text(encoding="utf-8"))
        return list(data["outer_folds"])
    # Fallback synthetic grouping for smoke tests if manifest missing
    subs = sorted(subjects)
    n = len(subs)
    if n < 3:
        raise RuntimeError(f"Need at least 3 subjects for cascade splits, got {n}")
    k_outer = min(5, max(2, n // 2))
    chunks = [subs[i::k_outer] for i in range(k_outer)]
    outer = []
    for f in range(k_outer):
        te = chunks[f]
        tr = [s for i, ch in enumerate(chunks) if i != f for s in ch]
        in_splits = []
        k_in = min(3, max(2, len(tr) // 2))
        in_chunks = [tr[i::k_in] for i in range(k_in)]
        for j in range(k_in):
            va = in_chunks[j]
            it = [s for i, ch in enumerate(in_chunks) if i != j for s in ch]
            if it and va:
                in_splits.append({"inner_fold": j, "train_subjects": it, "val_subjects": va})
        outer.append({"outer_fold": f, "train_subjects": tr, "test_subjects": te, "inner_folds": in_splits})
    return outer


def run_cascade_stage(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
    folds_limit: int | None = None,
) -> dict[str, Any]:
    """Execute Phase 4A strictly causal 3-tier adaptive sensing cascade stage."""
    enable_live_console()
    t_stage0 = time.monotonic()

    seed = int(cfg.get("seed", 42))
    scheme = str(cfg.get("scheme", "primary_4class"))
    label_col = _LABEL_COL_BY_SCHEME[scheme]
    n_classes = len(get_class_names(scheme))
    epoch_sec = float(cfg.get("epoch_sec", 30.0))
    night_hours = float(cfg.get("night_hours", 8.0))
    heartbeat_sec = float(cfg.get("policies", {}).get("heartbeat_every_sec", 10.0))

    # Resolve inputs (always read verified full feature caches & archives even in smoke-test)
    from src.utils.paths import load_paths
    base_paths = load_paths()

    causal_path = Path(cfg["causal_features_path"]) if cfg.get("causal_features_path") else (
        base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    )
    noncausal_path = Path(cfg["noncausal_features_path"]) if cfg.get("noncausal_features_path") else (
        base_paths.data_dir / "features" / "dreamt_noncausal_features.parquet"
    )
    nsga2_arch_path = Path(cfg["nsga2_archive_path"]) if cfg.get("nsga2_archive_path") else (
        base_paths.data_dir / "search" / "mofs_archive_nsga2.parquet"
    )
    splits_path = Path(cfg["splits_path"]) if cfg.get("splits_path") else (
        base_paths.output_dir / "splits" / "dreamt_cv_splits.json"
    )

    energy_cfg_path = code_dir / str(cfg.get("energy_config", "configs/energy.yaml"))
    energy_cfg = load_yaml_file(energy_cfg_path)
    mcu = MCUProfile.from_yaml(code_dir / energy_cfg["mcu_profile"])
    dag = EnergyDAG(energy_cfg, mcu)
    battery_energy_j = float(energy_cfg.get("battery", {}).get("energy_j", 1998.0))

    ppg_afe_mw = dag.sensor_afe_mj["PPG"] / epoch_sec
    ppg_led_mw = dag.ppg_led_mj / epoch_sec
    warmup_sec = float(cfg.get("gate", {}).get("ppg_warmup_sec", 15.0))
    e_warmup_mj = compute_ppg_warmup_penalty_mj(ppg_afe_mw, ppg_led_mw, warmup_sec)

    print(
        f"[Cascade] EnergyDAG loaded ({mcu.name}): "
        f"full_set={dag.e_full_mj:.4f} mJ/ep | "
        f"ppg_warmup({warmup_sec:.0f}s)={e_warmup_mj:.4f} mJ",
        flush=True,
    )

    df_causal = pd.read_parquet(causal_path)
    df_noncausal = pd.read_parquet(noncausal_path) if noncausal_path.is_file() else None
    archive_df = pd.read_parquet(nsga2_arch_path) if nsga2_arch_path.is_file() else None

    all_subjects = sorted(df_causal["subject_id"].astype(str).unique().tolist())
    outer_folds = _load_or_make_splits(all_subjects, splits_path, smoke_test=smoke_test)
    if folds_limit is not None:
        outer_folds = outer_folds[: max(1, int(folds_limit))]

    if smoke_test:
        # Subsample subjects inside the requested fold(s) to guarantee <30 s smoke test
        keep_subs = set()
        for fobj in outer_folds:
            tr = sorted(fobj["train_subjects"])[:8]
            te = sorted(fobj["test_subjects"])[:4]
            fobj = dict(fobj)
            keep_subs.update(tr)
            keep_subs.update(te)
        df_causal = df_causal[df_causal["subject_id"].astype(str).isin(keep_subs)].reset_index(drop=True)
        if df_noncausal is not None:
            df_noncausal = df_noncausal[df_noncausal["subject_id"].astype(str).isin(keep_subs)].reset_index(drop=True)
        # Re-trim fold subject lists to match kept subjects
        trimmed_folds = []
        for fobj in outer_folds:
            tr = [s for s in fobj["train_subjects"] if str(s) in keep_subs]
            te = [s for s in fobj["test_subjects"] if str(s) in keep_subs]
            new_in = []
            for isplit in fobj.get("inner_folds", []):
                itr = [s for s in isplit["train_subjects"] if str(s) in keep_subs]
                iva = [s for s in isplit["val_subjects"] if str(s) in keep_subs]
                if itr and iva:
                    new_in.append({
                        "inner_fold": isplit.get("inner_fold", len(new_in)),
                        "train_subjects": itr,
                        "val_subjects": iva,
                    })
            if not new_in and len(tr) >= 2:
                mid = len(tr) // 2
                new_in = [
                    {"inner_fold": 0, "train_subjects": tr[:mid], "val_subjects": tr[mid:]},
                    {"inner_fold": 1, "train_subjects": tr[mid:], "val_subjects": tr[:mid]},
                ]
            trimmed_folds.append({
                "outer_fold": fobj["outer_fold"],
                "train_subjects": tr,
                "test_subjects": te,
                "inner_folds": new_in,
            })
        outer_folds = trimmed_folds

    # Output directories
    out_cascade_dir = output_dir / "cascade"
    data_cascade_dir = data_dir / "cascade"
    ckpt_dir = data_dir / "checkpoints" / "cascade_tiers"
    out_cascade_dir.mkdir(parents=True, exist_ok=True)
    data_cascade_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    live_path = out_cascade_dir / "live_progress.json"

    m_cfg_raw = cfg.get("model", {})
    model_cfg = {
        "n_estimators": int(m_cfg_raw["smoke_n_estimators" if smoke_test else "n_estimators"]),
        "learning_rate": float(m_cfg_raw.get("learning_rate", 0.05)),
        "num_leaves": int(m_cfg_raw.get("num_leaves", 31)),
        "subsample": float(m_cfg_raw.get("subsample", 0.8)),
        "colsample_bytree": float(m_cfg_raw.get("colsample_bytree", 0.8)),
        "subsample_for_bin": int(m_cfg_raw.get("subsample_for_bin", 50000)),
        "max_bin": int(m_cfg_raw["smoke_max_bin" if smoke_test else "max_bin"]),
    }
    n_jobs = cap_workers(int(m_cfg_raw.get("n_jobs_per_fit", 8)))
    cal_candidates = tuple(cfg.get("calibration", {}).get(
        "candidates", ["temperature_scaling", "isotonic_regression", "vector_scaling"]
    ))
    hmm_cfg = cfg.get("hmm", {})
    tw_grid = tuple(float(x) for x in hmm_cfg.get("transition_weight_grid", [0.0, 0.25, 0.50, 1.0]))
    pp_grid = tuple(float(x) for x in hmm_cfg.get("prior_power_grid", [0.0, 0.15, 0.30, 0.50]))
    hmm_f2_tol = float(hmm_cfg.get("f2_tol", 0.01))

    gate_cfg = cfg.get("gate", {})
    q_grid = tuple(float(x) for x in gate_cfg["smoke_quantile_grid" if smoke_test else "quantile_grid"])
    lam_grid = tuple(float(x) for x in gate_cfg["smoke_ema_lambda_grid" if smoke_test else "ema_lambda_grid"])
    dwell_grid = tuple(int(x) for x in gate_cfg["smoke_dwell_epochs_grid" if smoke_test else "dwell_epochs_grid"])
    overhead_uW_list = tuple(float(x) for x in gate_cfg.get("platform_overhead_uw", [0.0, 50.0, 100.0]))

    pol_cfg = cfg.get("policies", {})
    ni_margin = float(pol_cfg.get("non_inferiority_margin", 0.02))
    n_rand_seeds = int(pol_cfg.get("random_seeds", 5))
    n_night_blocks = int(pol_cfg.get("night_blocks", 6))

    voi_raw = cfg.get("voi", {})
    voi_cfg = {
        "n_estimators": int(voi_raw["smoke_n_estimators" if smoke_test else "n_estimators"]),
        "learning_rate": float(voi_raw.get("learning_rate", 0.05)),
        "num_leaves": int(voi_raw.get("num_leaves", 15)),
    }
    voi_q_grid = tuple(float(x) for x in voi_raw["smoke_utility_quantile_grid" if smoke_test else "utility_quantile_grid"])

    tier_sel_cfg = cfg.get("tier_selection", {})
    tier2_tol = float(tier_sel_cfg.get("tier2_full_set_tol_kappa", 0.005))
    use_arch = bool(tier_sel_cfg.get("use_phase3b_archive", True))

    # Anchors for matched-energy static comparison
    anchors_cfg = cfg.get("static_outer_anchors", {})
    static_anchors: list[tuple[float, float]] = [
        (float(v["energy_mj_per_epoch"]), float(v["kappa_4"]))
        for v in anchors_cfg.values()
    ]
    if not static_anchors:
        static_anchors = [(4.3747, 0.2717), (5.59, 0.2820), (5.63, 0.2874), (81.9017, 0.3181)]

    # Aggregators across outer folds
    n_folds = len(outer_folds)
    fold_tier_logs: list[dict[str, Any]] = []
    checkpoint_paths: list[str] = []
    sweep_rows_all: list[dict[str, Any]] = []
    trace_frames: list[pd.DataFrame] = []
    policy_oof: dict[str, dict[str, list[np.ndarray]]] = {}

    def _rec_oof(pol: str, sid: np.ndarray, ep: np.ndarray, y: np.ndarray, probs: np.ndarray,
                 e_mj: np.ndarray, tiers: np.ndarray, hmm_preds: np.ndarray) -> None:
        if pol not in policy_oof:
            policy_oof[pol] = {"sid": [], "ep": [], "y": [], "probs": [], "e_mj": [], "tiers": [], "hmm_preds": []}
        d = policy_oof[pol]
        d["sid"].append(sid)
        d["ep"].append(ep)
        d["y"].append(y)
        d["probs"].append(probs)
        d["e_mj"].append(e_mj)
        d["tiers"].append(tiers)
        d["hmm_preds"].append(hmm_preds)

    policy_fold_metrics: dict[str, list[dict[str, Any]]] = {}
    def _rec_fold_metric(pol: str, m: dict[str, Any]) -> None:
        policy_fold_metrics.setdefault(pol, []).append(m)

    # Track per-policy fold HMM hyperparams so OOF summary uses exact fold-tuned preds
    balanced_ref_oof: dict[str, list[np.ndarray]] = {"sid": [], "ep": [], "y": [], "probs": [], "e_mj": [], "tiers": [], "hmm_preds": []}
    a12_c5_oof: dict[str, list[np.ndarray]] = {"sid": [], "ep": [], "y": [], "probs": []}
    a12_wn_oof: dict[str, list[np.ndarray]] = {"sid": [], "ep": [], "y": [], "probs": []}
    a12_causal_hmm_oof: dict[str, list[np.ndarray]] = {"sid": [], "ep": [], "y": [], "probs": []}

    for f_idx, fobj in enumerate(outer_folds):
        f_num = int(fobj["outer_fold"])
        t_f0 = time.monotonic()
        tr_subs = set(str(s) for s in fobj["train_subjects"])
        te_subs = set(str(s) for s in fobj["test_subjects"])

        df_tr = df_causal[df_causal["subject_id"].astype(str).isin(tr_subs)].copy().reset_index(drop=True)
        df_te = df_causal[df_causal["subject_id"].astype(str).isin(te_subs)].copy().reset_index(drop=True)
        sid_te = df_te["subject_id"].to_numpy()
        ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
        y_te = df_te[label_col].to_numpy(dtype=np.int64)
        ref_mae_te = compute_mean_predictor_mae(
            df_tr["subject_id"].to_numpy(),
            df_tr["epoch_idx"].to_numpy(dtype=np.int64),
            df_tr[label_col].to_numpy(dtype=np.int64),
            scheme=scheme, epoch_sec=int(epoch_sec),
        )

        print(f"\n[Cascade F{f_idx + 1}/{n_folds}] outer_fold={f_num} train_subj={len(tr_subs)} test_subj={len(te_subs)}", flush=True)
        _update_live_progress(live_path, scratch_dir, {
            "stage": "cascade", "outer_fold": f_num, "fold_progress": f"{f_idx + 1}/{n_folds}",
            "policy": "tier_training", "status": "running", "elapsed_sec": round(time.monotonic() - t_stage0, 1),
        })

        # 1. Select tier masks, calibrate, tune weighted causal HMM, train outer models
        bundles, sel_log = build_outer_fold_tiers(
            df_tr, df_te, fobj["inner_folds"], f_num, dag, archive_df,
            label_col=label_col, n_classes=n_classes, scheme=scheme, epoch_sec=int(epoch_sec),
            model_cfg=model_cfg, cal_candidates=cal_candidates,
            hmm_tw_grid=tw_grid, hmm_pp_grid=pp_grid, hmm_f2_tol=hmm_f2_tol,
            tier2_full_set_tol_kappa=tier2_tol, use_phase3b_archive=use_arch,
            seed=seed + f_num * 1000, n_jobs=n_jobs,
        )
        ckpts = save_tier_checkpoint_atomic(bundles, ckpt_dir, scratch_dir, f_num)
        checkpoint_paths.extend(ckpts)

        b0, b1, b2 = bundles[0], bundles[1], bundles[2]
        assert b2.has_ppg, f"Fold {f_num} Tier 2 does NOT include PPG!"
        for tid in (0, 1, 2):
            bt = bundles[tid]
            print(
                f"  Tier {tid} ({bt.source}): k={len(bt.feature_names)} | "
                f"sensors={list(bt.energy_breakdown.active_sensors)} | "
                f"E={bt.energy_breakdown.total_mj_per_epoch:.4f} mJ/ep | "
                f"cal={bt.calibrator.method} (ECE={bt.calibrator.inner_ece:.4f}) | "
                f"hmm=(w={bt.hmm_transition_weight}, pp={bt.hmm_prior_power})",
                flush=True,
            )

        # Build physical cost struct for this fold
        costs = CascadeCosts(
            e_tier0_mj=float(b0.energy_breakdown.total_mj_per_epoch),
            e_tier1_mj=float(b1.energy_breakdown.total_mj_per_epoch),
            e_tier2_mj=float(b2.energy_breakdown.total_mj_per_epoch),
            e_ppg_warmup_mj=e_warmup_mj,
            e_partial_ppg_abort_t1_mj=compute_partial_ppg_abort_energy_mj(dag, b1.mask_bool),
            e_partial_ppg_abort_t0_mj=compute_partial_ppg_abort_energy_mj(dag, b0.mask_bool),
        )

        fold_tier_logs.append({
            "outer_fold": f_num,
            "tiers": sel_log,
            "costs": {
                "e_tier0_mj": round(costs.e_tier0_mj, 4),
                "e_tier1_mj": round(costs.e_tier1_mj, 4),
                "e_tier2_mj": round(costs.e_tier2_mj, 4),
                "e_ppg_warmup_mj": round(costs.e_ppg_warmup_mj, 4),
                "e_partial_ppg_abort_t1_mj": round(costs.e_partial_ppg_abort_t1_mj, 4),
            },
        })

        # Static tier reference metrics (T0, T1, T2)
        for tid, bt in ((0, b0), (1, b1), (2, b2)):
            pol_name = f"static_tier{tid}"
            e_arr = np.full(y_te.size, bt.energy_breakdown.total_mj_per_epoch, dtype=np.float64)
            t_arr = np.full(y_te.size, tid, dtype=np.int8)
            _, hp = apply_weighted_hmm_by_subject(
                sid_te, ep_te, bt.test_probs_cal, hmm=bt.hmm_outer,
                transition_weight=bt.hmm_transition_weight, prior_power=bt.hmm_prior_power,
            )
            _rec_oof(pol_name, sid_te, ep_te, y_te, bt.test_probs_cal, e_arr, t_arr, hp)
            _rec_fold_metric(pol_name, _evaluate_policy_metrics(
                sid_te, ep_te, y_te, bt.test_probs_cal, e_arr, t_arr,
                hmm_outer=bt.hmm_outer, hmm_tw=bt.hmm_transition_weight, hmm_pp=bt.hmm_prior_power,
                scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
                battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
                ref_mae=ref_mae_te, full_set_energy_mj=dag.e_full_mj,
            ))

        # Full-Set `balanced` reference row (for Phase 2/3B comparison)
        all_feats = all_feature_names(include_time=True)
        mdl_bal = fit_lgbm_model(
            df_tr[all_feats].to_numpy(dtype=np.float32),
            df_tr[label_col].to_numpy(dtype=np.int64),
            n_classes=n_classes, class_weight="balanced",
            seed=seed + f_num, n_jobs=n_jobs, **model_cfg,
        )
        p_bal = predict_proba_lgbm(mdl_bal, df_te[all_feats].to_numpy(dtype=np.float32), n_classes)
        _, hp_bal = apply_weighted_hmm_by_subject(
            sid_te, ep_te, p_bal, hmm=b2.hmm_outer, transition_weight=1.0, prior_power=0.0
        )
        balanced_ref_oof["sid"].append(sid_te)
        balanced_ref_oof["ep"].append(ep_te)
        balanced_ref_oof["y"].append(y_te)
        balanced_ref_oof["probs"].append(p_bal)
        balanced_ref_oof["e_mj"].append(np.full(y_te.size, dag.e_full_mj, dtype=np.float64))
        balanced_ref_oof["tiers"].append(np.full(y_te.size, 2, dtype=np.int8))
        balanced_ref_oof["hmm_preds"].append(hp_bal)

        # Align SQI flags for inner & outer test sets
        mf_in, sqi_in = _align_sqi_to_inner(df_tr, b0.inner_sid, b0.inner_ep)
        mf_te, sqi_te = _extract_sqi_flags(df_te)

        # Target inner-fold kappa_4 for non-inferiority operating point
        t2_inner_k4 = float(cohen_kappa_score(
            b2.inner_y, np.argmax(b2.inner_probs_cal, axis=1), labels=list(range(n_classes))
        ))
        target_inner_k4 = t2_inner_k4 - ni_margin

        # Helper to sweep entropy policies (A11a, A11b, A11d)
        def _run_entropy_policy(
            pol_name: str,
            *,
            calibrated: bool,
            use_sqi: bool,
        ) -> tuple[SimulationResult, dict[str, Any]]:
            p0_in = b0.inner_probs_cal if calibrated else b0.inner_probs_raw
            p1_in = b1.inner_probs_cal if calibrated else b1.inner_probs_raw
            p2_in_buf = b2.inner_probs_buf_cal if calibrated else b2.inner_probs_buf_raw
            p0_te = b0.test_probs_cal if calibrated else b0.test_probs_raw
            p1_te = b1.test_probs_cal if calibrated else b1.test_probs_raw
            p2_te_buf = b2.test_probs_buf_cal if calibrated else b2.test_probs_buf_raw

            ent_ref = normalized_entropy(p1_in)
            grid = _build_gate_grid(
                ent_ref, q_grid, lam_grid, dwell_grid,
                use_motion_sqi_pregate=use_sqi, use_ppg_sqi_fallback=use_sqi,
            )
            t_p0 = time.monotonic()
            last_hb = t_p0
            sweep: list[dict[str, Any]] = []
            for gi, (meta, gc) in enumerate(grid, start=1):
                sim_in = simulate_cohort_entropy_gate(
                    b0.inner_sid, b0.inner_ep, p0_in, p1_in, p2_in_buf,
                    mf_in, sqi_in, costs, gc,
                )
                k4_in = float(cohen_kappa_score(
                    b0.inner_y, np.argmax(sim_in.probs, axis=1), labels=list(range(n_classes))
                ))
                e_in = sim_in.mean_energy_mj
                occ_in = sim_in.tier_occupancy
                row = {
                    "outer_fold": f_num,
                    "policy": pol_name,
                    **meta,
                    "inner_kappa_4": round(k4_in, 5),
                    "inner_energy_mj": round(e_in, 4),
                    "inner_tier0_pct": occ_in["tier0_pct"],
                    "inner_tier1_pct": occ_in["tier1_pct"],
                    "inner_tier2_pct": occ_in["tier2_pct"],
                    "gc": gc,
                }
                sweep.append(row)
                sweep_rows_all.append({k: v for k, v in row.items() if k != "gc"})

                now = time.monotonic()
                if gi == 1 or gi == len(grid) or (now - last_hb) >= heartbeat_sec:
                    el = now - t_p0
                    _emit_cascade_line(
                        f_idx, n_folds, pol_name, gi, len(grid),
                        ppg_duty_pct=occ_in["tier2_pct"], k4=k4_in, elapsed_sec=el,
                    )
                    _update_live_progress(live_path, scratch_dir, {
                        "stage": "cascade", "outer_fold": f_num,
                        "fold_progress": f"{f_idx + 1}/{n_folds}",
                        "policy": pol_name, "grid": f"{gi}/{len(grid)}",
                        "ppg_duty_pct": occ_in["tier2_pct"], "inner_kappa_4": round(k4_in, 4),
                        "inner_energy_mj": round(e_in, 4),
                        "elapsed_sec": round(time.monotonic() - t_stage0, 1),
                    })
                    last_hb = now

            best_row = _select_operating_point(sweep, target_inner_k4)
            best_gc: GateConfig = best_row["gc"]

            # Re-simulate best config on inner folds to tune causal HMM (delay=0)
            sim_in_best = simulate_cohort_entropy_gate(
                b0.inner_sid, b0.inner_ep, p0_in, p1_in, p2_in_buf,
                mf_in, sqi_in, costs, best_gc,
            )
            hmm_tw, hmm_pp, hmm_info = _tune_policy_hmm(
                bundles, sim_in_best, scheme=scheme, epoch_sec=int(epoch_sec),
                tw_grid=tw_grid, pp_grid=pp_grid, f2_tol=hmm_f2_tol,
            )

            # Evaluate strictly ONCE on outer-test fold
            sim_te = simulate_cohort_entropy_gate(
                sid_te, ep_te, p0_te, p1_te, p2_te_buf,
                mf_te, sqi_te, costs, best_gc,
            )
            _, hp_te = apply_weighted_hmm_by_subject(
                sid_te, ep_te, sim_te.probs, hmm=b2.hmm_outer,
                transition_weight=hmm_tw, prior_power=hmm_pp,
            )
            _rec_oof(pol_name, sid_te, ep_te, y_te, sim_te.probs, sim_te.energies_mj, sim_te.tiers, hp_te)
            fm = _evaluate_policy_metrics(
                sid_te, ep_te, y_te, sim_te.probs, sim_te.energies_mj, sim_te.tiers,
                hmm_outer=b2.hmm_outer, hmm_tw=hmm_tw, hmm_pp=hmm_pp,
                scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
                battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
                ref_mae=ref_mae_te, warmup_events=sim_te.warmup_events,
                sqi_aborts=sim_te.sqi_aborts, motion_blocks=sim_te.motion_blocks,
                full_set_energy_mj=dag.e_full_mj,
            )
            fm["selected_gate_params"] = {k: v for k, v in best_row.items() if k != "gc"}
            fm["hmm_tuning"] = hmm_info
            _rec_fold_metric(pol_name, fm)
            return sim_te, fm

        # Run A11a (Calibrated, no SQI), A11b (Calibrated + SQI), A11d (Uncalibrated, no SQI)
        _sim_a11a, _fm_a11a = _run_entropy_policy("A11a_entropy_cal", calibrated=True, use_sqi=False)
        sim_a11b, fm_a11b = _run_entropy_policy("A11b_entropy_cal_sqi", calibrated=True, use_sqi=True)
        _sim_a11d, _fm_a11d = _run_entropy_policy("A11d_entropy_uncal", calibrated=False, use_sqi=False)

        # Save heavy per-epoch routing trace for A11b
        trace_frames.append(pd.DataFrame({
            "outer_fold": np.full(y_te.size, f_num, dtype=np.int16),
            "subject_id": sid_te,
            "epoch_idx": ep_te.astype(np.int32),
            "y_true": y_te.astype(np.int8),
            "tier_a11b": sim_a11b.tiers.astype(np.int8),
            "energy_mj_a11b": sim_a11b.energies_mj.astype(np.float32),
            "consec_ppg_a11b": sim_a11b.consec_ppg.astype(np.int16),
            "motion_artifact": mf_te.astype(np.int8),
            "ppg_sqi_pass": sqi_te.astype(np.int8),
        }))

        # Target PPG duty cycle from A11b (for matched-duty A10a & A10b baselines)
        matched_duty = float(np.mean(sim_a11b.tiers == 2))

        # A10a: Periodic Clock Duty Cycle (matched PPG duty cycle)
        sched_a10a = _make_periodic_schedule(y_te.size, matched_duty, block_len=5)
        sim_a10a = simulate_cohort_schedule(sid_te, ep_te, b0.test_probs_cal, b1.test_probs_cal, b2.test_probs_buf_cal, sched_a10a, costs)
        _, hp_a10a = apply_weighted_hmm_by_subject(
            sid_te, ep_te, sim_a10a.probs, hmm=b2.hmm_outer,
            transition_weight=b1.hmm_transition_weight, prior_power=b1.hmm_prior_power,
        )
        _rec_oof("A10a_periodic_duty", sid_te, ep_te, y_te, sim_a10a.probs, sim_a10a.energies_mj, sim_a10a.tiers, hp_a10a)
        _rec_fold_metric("A10a_periodic_duty", _evaluate_policy_metrics(
            sid_te, ep_te, y_te, sim_a10a.probs, sim_a10a.energies_mj, sim_a10a.tiers,
            hmm_outer=b2.hmm_outer, hmm_tw=b1.hmm_transition_weight, hmm_pp=b1.hmm_prior_power,
            scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
            battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
            ref_mae=ref_mae_te, warmup_events=sim_a10a.warmup_events, full_set_energy_mj=dag.e_full_mj,
        ))

        # A10b: Random Escalation (matched PPG duty cycle, 5 seeds)
        rand_k4s, rand_es, rand_hmms = [], [], []
        last_sim_rand = None
        last_hp_rand = None
        for r_i in range(n_rand_seeds):
            sc_r = _make_random_schedule(sid_te, ep_te, matched_duty, seed=seed + f_num * 100 + r_i, dwell=5)
            sr = simulate_cohort_schedule(sid_te, ep_te, b0.test_probs_cal, b1.test_probs_cal, b2.test_probs_buf_cal, sc_r, costs)
            _, hpr = apply_weighted_hmm_by_subject(
                sid_te, ep_te, sr.probs, hmm=b2.hmm_outer,
                transition_weight=b1.hmm_transition_weight, prior_power=b1.hmm_prior_power,
            )
            rand_k4s.append(float(cohen_kappa_score(y_te, np.argmax(sr.probs, axis=1), labels=list(range(n_classes)))))
            rand_es.append(sr.mean_energy_mj)
            rand_hmms.append(float(cohen_kappa_score(y_te, hpr, labels=list(range(n_classes)))))
            last_sim_rand = sr
            last_hp_rand = hpr
        assert last_sim_rand is not None and last_hp_rand is not None
        _rec_oof("A10b_random_duty", sid_te, ep_te, y_te, last_sim_rand.probs, last_sim_rand.energies_mj, last_sim_rand.tiers, last_hp_rand)
        fm_a10b = _evaluate_policy_metrics(
            sid_te, ep_te, y_te, last_sim_rand.probs, last_sim_rand.energies_mj, last_sim_rand.tiers,
            hmm_outer=b2.hmm_outer, hmm_tw=b1.hmm_transition_weight, hmm_pp=b1.hmm_prior_power,
            scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
            battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
            ref_mae=ref_mae_te, warmup_events=last_sim_rand.warmup_events, full_set_energy_mj=dag.e_full_mj,
        )
        fm_a10b["random_5seed_summary"] = {
            "pe_kappa_mean": round(float(np.mean(rand_k4s)), 5),
            "pe_kappa_std": round(float(np.std(rand_k4s)), 5),
            "hmm_kappa_mean": round(float(np.mean(rand_hmms)), 5),
            "energy_mean_mj": round(float(np.mean(rand_es)), 4),
        }
        _rec_fold_metric("A10b_random_duty", fm_a10b)

        # A10c: Time-of-Night Block Schedule (B=6 blocks optimized strictly on inner folds)
        max_ep_in = _subject_max_epoch(b0.inner_sid, b0.inner_ep)
        max_ep_te = _subject_max_epoch(sid_te, ep_te)
        # Rank blocks by inner-fold T2 - T1 kappa gain per block
        block_gains = []
        frac_in = np.clip(b0.inner_ep / np.maximum(max_ep_in, 1.0), 0.0, 0.999999)
        b_in = np.floor(frac_in * n_night_blocks).astype(np.int64)
        for bi in range(n_night_blocks):
            mb = (b_in == bi)
            if not np.any(mb):
                block_gains.append((bi, 0.0))
                continue
            k1_b = float(cohen_kappa_score(b0.inner_y[mb], np.argmax(b1.inner_probs_cal[mb], axis=1), labels=list(range(n_classes))))
            k2_b = float(cohen_kappa_score(b0.inner_y[mb], np.argmax(b2.inner_probs_cal[mb], axis=1), labels=list(range(n_classes))))
            block_gains.append((bi, k2_b - k1_b))
        block_gains.sort(key=lambda x: x[1], reverse=True)
        n_active_blk = max(0, min(n_night_blocks, int(round(matched_duty * n_night_blocks))))
        active_blocks = {bi for bi, _ in block_gains[:n_active_blk]}
        sched_a10c_in = _make_night_block_schedule(b0.inner_ep, n_night_blocks, active_blocks, max_ep_in)
        sim_a10c_in = simulate_cohort_schedule(b0.inner_sid, b0.inner_ep, b0.inner_probs_cal, b1.inner_probs_cal, b2.inner_probs_buf_cal, sched_a10c_in, costs)
        tw_c, pp_c, _ = _tune_policy_hmm(bundles, sim_a10c_in, scheme=scheme, epoch_sec=int(epoch_sec), tw_grid=tw_grid, pp_grid=pp_grid, f2_tol=hmm_f2_tol)

        sched_a10c_te = _make_night_block_schedule(ep_te, n_night_blocks, active_blocks, max_ep_te)
        sim_a10c = simulate_cohort_schedule(sid_te, ep_te, b0.test_probs_cal, b1.test_probs_cal, b2.test_probs_buf_cal, sched_a10c_te, costs)
        _, hp_a10c = apply_weighted_hmm_by_subject(sid_te, ep_te, sim_a10c.probs, hmm=b2.hmm_outer, transition_weight=tw_c, prior_power=pp_c)
        _rec_oof("A10c_time_of_night_b6", sid_te, ep_te, y_te, sim_a10c.probs, sim_a10c.energies_mj, sim_a10c.tiers, hp_a10c)
        fm_a10c = _evaluate_policy_metrics(
            sid_te, ep_te, y_te, sim_a10c.probs, sim_a10c.energies_mj, sim_a10c.tiers,
            hmm_outer=b2.hmm_outer, hmm_tw=tw_c, hmm_pp=pp_c,
            scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
            battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
            ref_mae=ref_mae_te, warmup_events=sim_a10c.warmup_events, full_set_energy_mj=dag.e_full_mj,
        )
        fm_a10c["active_blocks"] = sorted(active_blocks)
        _rec_fold_metric("A10c_time_of_night_b6", fm_a10c)

        # A11c: Value-of-Information Utility
        pred_h2_in, pred_h2_te = _fit_voi_predictor(
            df_tr, df_te, b0.inner_y, b0, b1, b2, voi_cfg=voi_cfg, seed=seed + f_num, n_jobs=n_jobs
        )
        h1_in = normalized_entropy(b1.inner_probs_cal)
        u_in = (h1_in - pred_h2_in) / max(costs.e_tier2_mj + costs.e_ppg_warmup_mj, 1e-6)
        u_vals = {q: float(np.quantile(u_in, q)) for q in voi_q_grid}
        voi_sweep = []
        t_v0 = time.monotonic()
        for qi, q_up in enumerate(sorted(voi_q_grid), start=1):
            u_up = u_vals[q_up]
            u_dn = float(np.quantile(u_in, max(0.0, q_up - 0.25)))
            sv_in = simulate_cohort_voi_gate(
                b0.inner_sid, b0.inner_ep, b0.inner_probs_cal, b1.inner_probs_cal,
                b2.inner_probs_buf_cal, pred_h2_in, mf_in, sqi_in, costs,
                u_thresh_up=u_up, u_thresh_down=min(u_dn, u_up - 1e-6),
                ema_lambda=0.5, dwell_epochs=5,
                use_motion_sqi_pregate=True, use_ppg_sqi_fallback=True,
            )
            kv = float(cohen_kappa_score(b0.inner_y, np.argmax(sv_in.probs, axis=1), labels=list(range(n_classes))))
            voi_sweep.append({
                "outer_fold": f_num, "policy": "A11c_voi_utility",
                "q_up": q_up, "u_up": u_up, "u_down": min(u_dn, u_up - 1e-6),
                "inner_kappa_4": round(kv, 5), "inner_energy_mj": round(sv_in.mean_energy_mj, 4),
                "inner_tier2_pct": sv_in.tier_occupancy["tier2_pct"],
            })
            _emit_cascade_line(
                f_idx, n_folds, "A11c_voi_utility", qi, len(voi_q_grid),
                ppg_duty_pct=sv_in.tier_occupancy["tier2_pct"], k4=kv,
                elapsed_sec=time.monotonic() - t_v0, label="voi",
            )
        best_v = _select_operating_point(voi_sweep, target_inner_k4)
        sv_in_best = simulate_cohort_voi_gate(
            b0.inner_sid, b0.inner_ep, b0.inner_probs_cal, b1.inner_probs_cal,
            b2.inner_probs_buf_cal, pred_h2_in, mf_in, sqi_in, costs,
            u_thresh_up=best_v["u_up"], u_thresh_down=best_v["u_down"],
            ema_lambda=0.5, dwell_epochs=5,
            use_motion_sqi_pregate=True, use_ppg_sqi_fallback=True,
        )
        tw_v, pp_v, _ = _tune_policy_hmm(bundles, sv_in_best, scheme=scheme, epoch_sec=int(epoch_sec), tw_grid=tw_grid, pp_grid=pp_grid, f2_tol=hmm_f2_tol)
        sim_v_te = simulate_cohort_voi_gate(
            sid_te, ep_te, b0.test_probs_cal, b1.test_probs_cal,
            b2.test_probs_buf_cal, pred_h2_te, mf_te, sqi_te, costs,
            u_thresh_up=best_v["u_up"], u_thresh_down=best_v["u_down"],
            ema_lambda=0.5, dwell_epochs=5,
            use_motion_sqi_pregate=True, use_ppg_sqi_fallback=True,
        )
        _, hp_v = apply_weighted_hmm_by_subject(sid_te, ep_te, sim_v_te.probs, hmm=b2.hmm_outer, transition_weight=tw_v, prior_power=pp_v)
        _rec_oof("A11c_voi_utility", sid_te, ep_te, y_te, sim_v_te.probs, sim_v_te.energies_mj, sim_v_te.tiers, hp_v)
        _rec_fold_metric("A11c_voi_utility", _evaluate_policy_metrics(
            sid_te, ep_te, y_te, sim_v_te.probs, sim_v_te.energies_mj, sim_v_te.tiers,
            hmm_outer=b2.hmm_outer, hmm_tw=tw_v, hmm_pp=pp_v,
            scheme=scheme, epoch_sec=epoch_sec, night_hours=night_hours,
            battery_energy_j=battery_energy_j, overhead_uW_list=overhead_uW_list,
            ref_mae=ref_mae_te, warmup_events=sim_v_te.warmup_events,
            sqi_aborts=sim_v_te.sqi_aborts, motion_blocks=sim_v_te.motion_blocks,
            full_set_energy_mj=dag.e_full_mj,
        ))

        # A12: Non-Causal Reference (non-causal feature cache + centered 5-ep & whole-night)
        if df_noncausal is not None:
            nc_tr = df_noncausal[df_noncausal["subject_id"].astype(str).isin(tr_subs)].reset_index(drop=True)
            nc_te = df_noncausal[df_noncausal["subject_id"].astype(str).isin(te_subs)].reset_index(drop=True)
            mdl_nc = fit_lgbm_model(
                nc_tr[all_feats].to_numpy(dtype=np.float32),
                nc_tr[label_col].to_numpy(dtype=np.int64),
                n_classes=n_classes, class_weight=None,
                seed=seed + f_num, n_jobs=n_jobs, **model_cfg,
            )
            p_nc_te = predict_proba_lgbm(mdl_nc, nc_te[all_feats].to_numpy(dtype=np.float32), n_classes)
            p_nc_c5, _ = apply_smoother_by_subject(
                nc_te["subject_id"].to_numpy(), nc_te["epoch_idx"].to_numpy(dtype=np.int64),
                p_nc_te, method="noncausal_centered_5ep",
            )
            # Whole-night reference: centered moving average over 11 epochs (~5.5 min)
            p_nc_wn = np.copy(p_nc_te)
            for _, grp in nc_te.groupby("subject_id", sort=False):
                pos = grp.sort_values("epoch_idx").index.to_numpy(dtype=np.int64)
                p_nc_wn[pos] = centered_moving_average_smooth(p_nc_te[pos], window=11)
            a12_c5_oof["sid"].append(nc_te["subject_id"].to_numpy())
            a12_c5_oof["ep"].append(nc_te["epoch_idx"].to_numpy(dtype=np.int64))
            a12_c5_oof["y"].append(nc_te[label_col].to_numpy(dtype=np.int64))
            a12_c5_oof["probs"].append(p_nc_c5)
            a12_wn_oof["sid"].append(nc_te["subject_id"].to_numpy())
            a12_wn_oof["ep"].append(nc_te["epoch_idx"].to_numpy(dtype=np.int64))
            a12_wn_oof["y"].append(nc_te[label_col].to_numpy(dtype=np.int64))
            a12_wn_oof["probs"].append(p_nc_wn)
            # Causal HMM on causal full-set for exact streaming-delay comparison
            p_c_hmm, _ = apply_weighted_hmm_by_subject(
                sid_te, ep_te, b2.test_probs_cal, hmm=b2.hmm_outer,
                transition_weight=1.0, prior_power=0.0,
            )
            a12_causal_hmm_oof["sid"].append(sid_te)
            a12_causal_hmm_oof["ep"].append(ep_te)
            a12_causal_hmm_oof["y"].append(y_te)
            a12_causal_hmm_oof["probs"].append(p_c_hmm)

        print(f"[Cascade F{f_idx + 1}/{n_folds}] done in {_format_duration(time.monotonic() - t_f0)}", flush=True)

    # -----------------------------------------------------------------------
    # Pooled OOF aggregation across all evaluated folds
    # -----------------------------------------------------------------------
    policy_summary: dict[str, Any] = {}
    for pol_name, d in policy_oof.items():
        sid_a = np.concatenate(d["sid"])
        ep_a = np.concatenate(d["ep"])
        y_a = np.concatenate(d["y"])
        p_a = np.concatenate(d["probs"], axis=0)
        e_a = np.concatenate(d["e_mj"])
        t_a = np.concatenate(d["tiers"])
        hp_a = np.concatenate(d["hmm_preds"])

        ref_mae_all = compute_mean_predictor_mae(sid_a, ep_a, y_a, scheme=scheme, epoch_sec=int(epoch_sec))
        pe_res = compute_subject_and_pooled_metrics(
            sid_a, ep_a, y_a, np.argmax(p_a, axis=1).astype(np.int64),
            scheme=scheme, epoch_sec=int(epoch_sec), probs=p_a, ref_mean_predictor_mae=ref_mae_all,
        )
        hmm_res = compute_subject_and_pooled_metrics(
            sid_a, ep_a, y_a, hp_a,
            scheme=scheme, epoch_sec=int(epoch_sec), ref_mean_predictor_mae=ref_mae_all,
        )
        mean_e = float(np.mean(e_a))
        matched_static_k4 = _interpolate_static_kappa(mean_e, static_anchors)
        n = max(1, int(t_a.size))
        policy_summary[pol_name] = {
            "mean_energy_mj_per_epoch": round(mean_e, 4),
            "f3_relative_to_full": round(mean_e / max(dag.e_full_mj, 1e-6), 5),
            "energy_reduction_vs_full_x": round(dag.e_full_mj / max(mean_e, 1e-6), 3),
            "matched_energy_static_kappa_4_interp": round(matched_static_k4, 5),
            "delta_vs_matched_static_pe_k4": round(float(pe_res["pooled"]["cohen_kappa"]) - matched_static_k4, 5),
            "delta_vs_matched_static_hmm_k4": round(float(hmm_res["pooled"]["cohen_kappa"]) - matched_static_k4, 5),
            "tier_occupancy": {
                "tier0_pct": round(100.0 * float(np.sum(t_a == 0)) / n, 3),
                "tier1_pct": round(100.0 * float(np.sum(t_a == 1)) / n, 3),
                "tier2_pct": round(100.0 * float(np.sum(t_a == 2)) / n, 3),
            },
            "battery_nights_150mah_3p7v": {
                f"overhead_{int(uw)}uW": round(
                    project_battery_nights(
                        mean_e, battery_energy_j=battery_energy_j,
                        epoch_sec=epoch_sec, night_hours=night_hours, overhead_uw=float(uw),
                    ),
                    2,
                )
                for uw in overhead_uW_list
            },
            "per_epoch": {
                "kappa_4": pe_res["pooled"]["cohen_kappa"],
                "macro_f1": pe_res["pooled"]["macro_f1"],
                "subj_kappa_mean": pe_res["per_subject_mean"]["cohen_kappa"],
                "subj_kappa_std": pe_res["per_subject_mean"]["cohen_kappa_std"],
                "tst_mae_min": pe_res["endpoint_mae"].get("tst_min"),
                "f2": pe_res["f2_composite_normalized_error"],
                "ece": pe_res["calibration"]["ece"],
                "brier": pe_res["calibration"]["brier"],
                "decision_delay_sec": 0.0,
            },
            "causal_hmm": {
                "kappa_4": hmm_res["pooled"]["cohen_kappa"],
                "macro_f1": hmm_res["pooled"]["macro_f1"],
                "subj_kappa_mean": hmm_res["per_subject_mean"]["cohen_kappa"],
                "subj_kappa_std": hmm_res["per_subject_mean"]["cohen_kappa_std"],
                "tst_mae_min": hmm_res["endpoint_mae"].get("tst_min"),
                "f2": hmm_res["f2_composite_normalized_error"],
                "decision_delay_sec": 0.0,
            },
        }

    # Full-set `balanced` reference row
    if balanced_ref_oof["y"]:
        sb = np.concatenate(balanced_ref_oof["sid"])
        eb = np.concatenate(balanced_ref_oof["ep"])
        yb = np.concatenate(balanced_ref_oof["y"])
        pb = np.concatenate(balanced_ref_oof["probs"], axis=0)
        hpb = np.concatenate(balanced_ref_oof["hmm_preds"])
        ref_b = compute_mean_predictor_mae(sb, eb, yb, scheme=scheme, epoch_sec=int(epoch_sec))
        b_pe = compute_subject_and_pooled_metrics(
            sb, eb, yb, np.argmax(pb, axis=1).astype(np.int64),
            scheme=scheme, epoch_sec=int(epoch_sec), probs=pb, ref_mean_predictor_mae=ref_b,
        )
        b_hm = compute_subject_and_pooled_metrics(
            sb, eb, yb, hpb, scheme=scheme, epoch_sec=int(epoch_sec), ref_mean_predictor_mae=ref_b,
        )
        balanced_summary = {
            "mean_energy_mj_per_epoch": round(dag.e_full_mj, 4),
            "per_epoch": {"kappa_4": b_pe["pooled"]["cohen_kappa"], "macro_f1": b_pe["pooled"]["macro_f1"], "f2": b_pe["f2_composite_normalized_error"], "tst_mae_min": b_pe["endpoint_mae"].get("tst_min")},
            "causal_hmm": {"kappa_4": b_hm["pooled"]["cohen_kappa"], "macro_f1": b_hm["pooled"]["macro_f1"], "f2": b_hm["f2_composite_normalized_error"], "tst_mae_min": b_hm["endpoint_mae"].get("tst_min")},
        }
    else:
        balanced_summary = {}

    # A12 Non-Causal Reference summary
    a12_summary: dict[str, Any] = {}
    if a12_c5_oof["y"]:
        s_a12 = np.concatenate(a12_c5_oof["sid"])
        e_a12 = np.concatenate(a12_c5_oof["ep"])
        y_a12 = np.concatenate(a12_c5_oof["y"])
        p_c5 = np.concatenate(a12_c5_oof["probs"], axis=0)
        p_wn = np.concatenate(a12_wn_oof["probs"], axis=0)
        p_ch = np.concatenate(a12_causal_hmm_oof["probs"], axis=0)
        r_a12 = compute_mean_predictor_mae(s_a12, e_a12, y_a12, scheme=scheme, epoch_sec=int(epoch_sec))
        m_ch = compute_subject_and_pooled_metrics(s_a12, e_a12, y_a12, np.argmax(p_ch, axis=1), scheme=scheme, epoch_sec=int(epoch_sec), ref_mean_predictor_mae=r_a12)
        m_c5 = compute_subject_and_pooled_metrics(s_a12, e_a12, y_a12, np.argmax(p_c5, axis=1), scheme=scheme, epoch_sec=int(epoch_sec), ref_mean_predictor_mae=r_a12)
        m_wn = compute_subject_and_pooled_metrics(s_a12, e_a12, y_a12, np.argmax(p_wn, axis=1), scheme=scheme, epoch_sec=int(epoch_sec), ref_mean_predictor_mae=r_a12)
        a12_summary = {
            "causal_hmm_0s": {"decision_delay_sec": 0.0, "kappa_4": m_ch["pooled"]["cohen_kappa"], "macro_f1": m_ch["pooled"]["macro_f1"], "f2": m_ch["f2_composite_normalized_error"], "tst_mae_min": m_ch["endpoint_mae"].get("tst_min")},
            "noncausal_centered_5ep_60s": {"decision_delay_sec": 60.0, "kappa_4": m_c5["pooled"]["cohen_kappa"], "macro_f1": m_c5["pooled"]["macro_f1"], "f2": m_c5["f2_composite_normalized_error"], "tst_mae_min": m_c5["endpoint_mae"].get("tst_min")},
            "noncausal_whole_night_11ep": {"decision_delay_sec": -1.0, "kappa_4": m_wn["pooled"]["cohen_kappa"], "macro_f1": m_wn["pooled"]["macro_f1"], "f2": m_wn["f2_composite_normalized_error"], "tst_mae_min": m_wn["endpoint_mae"].get("tst_min")},
            "cost_of_causality_k4_vs_c5": round(float(m_c5["pooled"]["cohen_kappa"]) - float(m_ch["pooled"]["cohen_kappa"]), 5),
            "cost_of_causality_k4_vs_wn": round(float(m_wn["pooled"]["cohen_kappa"]) - float(m_ch["pooled"]["cohen_kappa"]), 5),
        }

    # Save heavy routing traces & compact sweep/OOF summary
    trace_path = data_cascade_dir / "routing_traces_a11b.parquet"
    if trace_frames:
        atomic_save_parquet(pd.concat(trace_frames, ignore_index=True), trace_path, scratch_dir, index=False)

    sweep_path = out_cascade_dir / "cascade_quantile_sweep.csv"
    if sweep_rows_all:
        atomic_save_json(sweep_rows_all, out_cascade_dir / "cascade_quantile_sweep.json", scratch_dir, indent=2, sort_keys=False)
        pd.DataFrame(sweep_rows_all).to_csv(sweep_path, index=False)

    # Save compact OOF predictions for A11b + static tiers
    if "A11b_entropy_cal_sqi" in policy_oof:
        da = policy_oof["A11b_entropy_cal_sqi"]
        oof_df = pd.DataFrame({
            "subject_id": np.concatenate(da["sid"]),
            "epoch_idx": np.concatenate(da["ep"]).astype(np.int32),
            "y_true": np.concatenate(da["y"]).astype(np.int8),
            "pred_pe": np.argmax(np.concatenate(da["probs"], axis=0), axis=1).astype(np.int8),
            "pred_hmm": np.concatenate(da["hmm_preds"]).astype(np.int8),
            "tier": np.concatenate(da["tiers"]).astype(np.int8),
            "energy_mj": np.concatenate(da["e_mj"]).astype(np.float32),
        })
        atomic_save_parquet(oof_df, out_cascade_dir / "oof_predictions_a11b.parquet", scratch_dir, index=False)

    total_runtime = time.monotonic() - t_stage0
    summary = {
        "stage": "cascade",
        "smoke_test": smoke_test,
        "n_folds_evaluated": n_folds,
        "mcu_profile": mcu.name,
        "full_set_energy_mj_per_epoch": round(dag.e_full_mj, 4),
        "ppg_warmup_sec": warmup_sec,
        "ppg_warmup_penalty_mj": round(e_warmup_mj, 4),
        "estimate_stamp": ESTIMATE_STAMP,
        "counterfactual_stamp": COUNTERFACTUAL_STAMP,
        "tier_selection_per_fold": fold_tier_logs,
        "policy_summary_oof": policy_summary,
        "full_set_balanced_reference": balanced_summary,
        "a12_noncausal_reference": a12_summary,
        "static_outer_anchors_used": anchors_cfg,
        "checkpoint_paths": checkpoint_paths,
        "routing_trace_path": str(trace_path) if trace_frames else None,
        "runtime_sec": round(total_runtime, 2),
    }
    summary_path = out_cascade_dir / "cascade_summary.json"
    atomic_save_json(summary, summary_path, scratch_dir, indent=2, sort_keys=False)

    _update_live_progress(live_path, scratch_dir, {
        "stage": "cascade", "status": "completed", "n_folds": n_folds,
        "summary_json": str(summary_path), "runtime_sec": round(total_runtime, 2),
    })

    print(f"\n[Cascade] COMPLETE in {_format_duration(total_runtime)} -> {summary_path}", flush=True)
    return summary
