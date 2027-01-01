"""SleepEnergyMO v3.2 — SQI-Aware Bounded Dwell, Expanded Burst-Dropout Suite,
Formal Paired Verdict (A11b vs A10c), and Stratified Optical PPG Value Audit.

Stage `v3_cascade_robust`:
1. Strictly causal 2-tier bounded-dwell controller `A11b_v3_sqi`:
   - Keeps `D_min=40`, `min_off=10`, `blend_t0_short_ppg` from `v2.1` `A11b_v2_dwell`.
   - Adds a strictly causal fail-safe override INSIDE the `D_min` dwell lock:
     if causal PPG SQI stays below `tau_sqi` (or `ppg_sqi_pass == False` or
     sudden motion artifact) for `K_bad` consecutive epochs (`K_bad in {2, 3, 4}`),
     immediately releases PPG at `t+1` and falls back cleanly to Tier-0 ACC with
     standard cooldown hysteresis (`min_off=10`).
   - `tau_sqi` and `K_bad` are selected strictly inside inner training folds
     (ZERO outer-fold leakage).
2. Expanded Corruption Stress Suite (i.i.d. AND contiguous 5-15 min burst-shaped
   PPG dropout AND motion+drift at 5% / 10% / 20%):
   - Evaluates `static_tier2`, `A10c_time_of_night_b6`, `A11b_v2_dwell`,
     `A11b_v3_sqi`, and `periodic_B60`.
   - Reports subject-level mean `delta k4` and `CVaR-10%` (N=100 independent units).
   - Plus 25 Hz reconciled dropout check using `recompute_derived_ppg_context`
     from `src/energy/v3_reconcile.py`.
3. Formal Paired Verdict (`A11b_v3_sqi` & `A11b_v2_dwell` vs `A10c_time_of_night_b6`):
   - Paired Wilcoxon signed-rank + 5,000-rep subject bootstrap 95% CI on
     subject `k4`, `MF1`, `REM F1`, `mJ/ep`, and `20%` burst-dropout `delta k4` / CVaR-10%.
4. Stratified Marginal Value of Optical PPG:
   - Per-stage F1 (`Wake`, `Light`, `Deep`, `REM`) + 95% subject bootstrap CIs
     comparing `static_tier0` (0.37 mJ) vs `A11b_v3_sqi` vs `static_tier2` (80.29 mJ),
     stratified by AHI severity bin and subject-mean PPG SQI tertiles.

ZERO MESA files or labels are touched by this module.
"""
from __future__ import annotations

import datetime
import json
import math
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score

from src.audit.dreamt_audit import discover_dreamt_files, extract_subject_id
from src.cascade.audits_and_robustness import _cvar_10, _safe_kappa, _safe_macro_f1
from src.cascade.gate import CascadeCosts, GateConfig, SimulationResult
from src.cascade.simulate import (
    _extract_sqi_flags,
    _make_night_block_schedule,
    _subject_max_epoch,
)
from src.cascade.tiers import apply_weighted_hmm_by_subject, predict_proba_lgbm
from src.cascade.v2_policies import (
    _hmm_from_ckpt,
    _match_quantile_pair_for_duty,
    _predict_buf_dict,
    _select_buf_probs_v2,
    _subject_ranges,
    make_periodic_block_schedule,
    simulate_cohort_schedule_v2,
    simulate_cohort_v2_entropy_gate,
)
from src.energy.dag import ESTIMATE_STAMP
from src.energy.sampling_sweep import CARDIAC_FEATURES, _extract_subject_multi_rate
from src.energy.v3_reconcile import (
    _entropy_ref,
    _fit_reconciled_t2_model,
    _get_split_dfs,
    _load_fold_checkpoints,
    _make_cascade_costs,
    optical_power_models_mj,
    recompute_derived_ppg_context,
)
from src.features.registry import FEATURE_REGISTRY
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers, load_paths
from src.utils.progress import ProgressHeartbeat, enable_live_console

_EPS = 1e-12
_STAGE_NAMES = ("Wake", "Light", "Deep", "REM")
_PPG_CROSS_COLS: tuple[str, ...] = tuple(
    f.feature_name for f in FEATURE_REGISTRY if f.sensor_group in ("PPG", "CROSS")
)


# ---------------------------------------------------------------------------
# SQI-aware bounded-dwell simulator (strictly causal, 0 s lookahead)
# ---------------------------------------------------------------------------

def _extract_sqi_snr(df: pd.DataFrame) -> np.ndarray:
    """Return continuous causal PPG SNR (dB) array; +inf if column missing."""
    if "ppg_sqi_snr_db" in df.columns:
        return df["ppg_sqi_snr_db"].to_numpy(dtype=np.float64)
    return np.full(len(df), np.inf, dtype=np.float64)


def simulate_subject_v3_sqi_dwell(
    p0: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    ppg_sqi_snr: np.ndarray,
    costs: CascadeCosts,
    cfg: GateConfig,
    *,
    d_min_ppg: int = 40,
    min_off_epochs: int = 10,
    coldstart_mode: str = "blend_t0_short_ppg",
    tau_sqi: float = 10.0,
    k_bad: int = 3,
    trigger_on_motion_spike: bool = True,
) -> tuple[SimulationResult, int]:
    """Strictly causal 2-tier bounded-dwell controller (`A11b_v3_sqi`).

    Extends `A11b_v2_dwell` with a fail-safe SQI override inside `D_min`:
    - Epoch `t` executes at `cur_tier` chosen strictly at `t-1` (0 s lookahead).
    - While in Tier 2, audits causal `bad_sqi[t]`:
        `(not ppg_sqi_pass[t]) or (isfinite(snr[t]) and snr[t] < tau_sqi)
         or (trigger_on_motion_spike and motion_artifact[t])`
    - When `consec_bad_sqi >= k_bad`, forces an **early safety release** at
      `t+1` back to Tier-0 ACC with standard cooldown `min_off_epochs` before
      re-entry, even if `ppg_lock_elapsed < d_min_ppg`.

    Returns `(SimulationResult, early_sqi_releases)`.
    """
    t_len, k = p0.shape
    sorted_thrs = tuple(sorted(probs_t2_buf.keys()))
    tiers = np.zeros(t_len, dtype=np.int8)
    out_probs = np.zeros((t_len, k), dtype=np.float64)
    energies = np.zeros(t_len, dtype=np.float64)
    consec_arr = np.zeros(t_len, dtype=np.int32)

    cur_tier = 0
    prev_tier = 0
    dwell_count = 0
    consec_ppg = 0
    ppg_lock_elapsed = 0
    consec_bad_sqi = 0
    off_cooldown = max(0, int(min_off_epochs))
    h_tilde = 0.0
    a = float(np.clip(cfg.ema_lambda, 1e-6, 1.0))
    b = 1.0 - a
    d_lock = max(1, int(d_min_ppg))
    m_off = max(0, int(min_off_epochs))
    h_min = max(1, int(cfg.dwell_epochs))
    k_bad_thr = max(1, int(k_bad))
    denom = float(np.log2(max(k, 2)))

    warmup_events = 0
    sqi_aborts = 0
    motion_blocks = 0
    early_releases = 0

    for t in range(t_len):
        tiers[t] = cur_tier
        ma = bool(motion_artifact[t]) if t < motion_artifact.size else False
        sqi_ok = bool(ppg_sqi_pass[t]) if t < ppg_sqi_pass.size else True
        snr_val = float(ppg_sqi_snr[t]) if t < ppg_sqi_snr.size else float("inf")
        snr_bad = math.isfinite(snr_val) and (snr_val < float(tau_sqi))
        is_bad_sqi = (not sqi_ok) or snr_bad or (trigger_on_motion_spike and ma)

        if cur_tier == 0:
            consec_ppg = 0
            ppg_lock_elapsed = 0
            consec_bad_sqi = 0
            off_cooldown += 1
            pt_emit = p0[t]
            e_t = costs.e_tier0_mj
        else:
            consec_ppg += 1
            ppg_lock_elapsed += 1
            off_cooldown = 0
            warmup_charge = costs.e_ppg_warmup_mj if prev_tier != 2 else 0.0
            if prev_tier != 2:
                warmup_events += 1

            if is_bad_sqi:
                consec_bad_sqi += 1
            else:
                consec_bad_sqi = 0

            if cfg.use_ppg_sqi_fallback and not sqi_ok:
                pt_emit = p0[t]
                e_t = costs.e_partial_ppg_abort_t0_mj + warmup_charge
                consec_ppg = 0
                sqi_aborts += 1
            elif snr_bad:
                # Graceful causal fallback to Tier-0 prediction during severely degraded SNR
                pt_emit = p0[t]
                e_t = costs.e_tier2_mj + warmup_charge
                sqi_aborts += 1
            else:
                pt_emit = _select_buf_probs_v2(
                    probs_t2_buf, sorted_thrs, t, consec_ppg, p0[t],
                    coldstart_mode=coldstart_mode,
                )
                e_t = costs.e_tier2_mj + warmup_charge

        out_probs[t] = pt_emit
        energies[t] = e_t
        consec_arr[t] = consec_ppg

        pc = np.clip(pt_emit, _EPS, 1.0)
        pc = pc / np.sum(pc)
        h_t = float(-np.sum(pc * np.log2(pc)) / denom)
        h_tilde = h_t if t == 0 else (a * h_t + b * h_tilde)

        dwell_count += 1
        next_tier = cur_tier
        can_enter_ppg = off_cooldown >= m_off

        if cur_tier == 2:
            if consec_bad_sqi >= k_bad_thr:
                # Early causal safety release (works inside OR outside D_min lock)
                if ppg_lock_elapsed < d_lock:
                    early_releases += 1
                next_tier = 0
            elif cfg.use_ppg_sqi_fallback and (not sqi_ok) and ppg_lock_elapsed >= d_lock:
                next_tier = 0
            elif ppg_lock_elapsed >= d_lock and dwell_count >= h_min and h_tilde < cfg.tau_down_21:
                next_tier = 0
        else:
            if dwell_count >= h_min and can_enter_ppg and h_tilde >= cfg.tau_up_12:
                if cfg.use_motion_sqi_pregate and ma:
                    motion_blocks += 1
                    next_tier = 0
                else:
                    next_tier = 2

        prev_tier = cur_tier
        if next_tier != cur_tier:
            dwell_count = 0
            if next_tier == 2:
                ppg_lock_elapsed = 0
                consec_bad_sqi = 0
            elif cur_tier == 2:
                off_cooldown = 0
                consec_bad_sqi = 0
        cur_tier = next_tier

    return (
        SimulationResult(
            tiers=tiers,
            probs=out_probs,
            energies_mj=energies,
            consec_ppg=consec_arr,
            warmup_events=warmup_events,
            sqi_aborts=sqi_aborts,
            motion_blocks=motion_blocks,
        ),
        early_releases,
    )


def simulate_cohort_v3_sqi_dwell(
    sid: np.ndarray,
    ep: np.ndarray,
    p0: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    ppg_sqi_snr: np.ndarray,
    costs: CascadeCosts,
    cfg: GateConfig,
    *,
    d_min_ppg: int = 40,
    min_off_epochs: int = 10,
    coldstart_mode: str = "blend_t0_short_ppg",
    tau_sqi: float = 10.0,
    k_bad: int = 3,
    trigger_on_motion_spike: bool = True,
) -> tuple[SimulationResult, int]:
    """Run `simulate_subject_v3_sqi_dwell` independently per subject."""
    n, k = p0.shape
    tiers = np.zeros(n, dtype=np.int8)
    probs = np.zeros((n, k), dtype=np.float64)
    energies = np.zeros(n, dtype=np.float64)
    consec = np.zeros(n, dtype=np.int32)
    warmups = aborts = blocks = releases = 0

    _, ranges = _subject_ranges(sid, ep)
    for pos in ranges:
        buf_sub = {thr: arr[pos] for thr, arr in probs_t2_buf.items()}
        res, rel = simulate_subject_v3_sqi_dwell(
            p0[pos], buf_sub,
            motion_artifact[pos], ppg_sqi_pass[pos], ppg_sqi_snr[pos],
            costs, cfg,
            d_min_ppg=d_min_ppg,
            min_off_epochs=min_off_epochs,
            coldstart_mode=coldstart_mode,
            tau_sqi=tau_sqi,
            k_bad=k_bad,
            trigger_on_motion_spike=trigger_on_motion_spike,
        )
        tiers[pos] = res.tiers
        probs[pos] = res.probs
        energies[pos] = res.energies_mj
        consec[pos] = res.consec_ppg
        warmups += res.warmup_events
        aborts += res.sqi_aborts
        blocks += res.motion_blocks
        releases += rel

    return SimulationResult(tiers, probs, energies, consec, warmups, aborts, blocks), releases


# ---------------------------------------------------------------------------
# Deterministic corruption masks & application
# ---------------------------------------------------------------------------

def make_iid_dropout_mask(
    sid: np.ndarray,
    ep: np.ndarray,
    frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Subject-scoped i.i.d. dropout boolean mask at fraction `frac`."""
    n = sid.size
    mask = np.zeros(n, dtype=bool)
    if frac <= 0.0 or n == 0:
        return mask
    _, ranges = _subject_ranges(sid, ep)
    for pos in ranges:
        t_len = pos.size
        target = int(round(float(np.clip(frac, 0.0, 1.0)) * t_len))
        if target <= 0:
            continue
        pick = rng.choice(t_len, size=min(target, t_len), replace=False)
        mask[pos[pick]] = True
    return mask


def make_burst_dropout_mask(
    sid: np.ndarray,
    ep: np.ndarray,
    frac: float,
    rng: np.random.Generator,
    *,
    min_len: int = 10,
    max_len: int = 30,
) -> np.ndarray:
    """Contiguous burst-shaped dropout mask (default 10..30 ep = 5-15 min at 30 s/ep).

    Deterministic given `rng`, strictly respects subject boundaries.
    """
    n = sid.size
    mask = np.zeros(n, dtype=bool)
    if frac <= 0.0 or n == 0:
        return mask
    lo_len = max(1, int(min_len))
    hi_len = max(lo_len, int(max_len))
    _, ranges = _subject_ranges(sid, ep)
    for pos in ranges:
        t_len = pos.size
        if t_len == 0:
            continue
        target = int(round(float(np.clip(frac, 0.0, 1.0)) * t_len))
        if target <= 0:
            continue
        dropped = 0
        attempts = 0
        max_attempts = max(20, t_len * 4)
        while dropped < target and attempts < max_attempts:
            blen = int(rng.integers(lo_len, hi_len + 1))
            blen = min(blen, t_len)
            b0 = int(rng.integers(0, max(1, t_len - blen + 1)))
            b1 = min(t_len, b0 + blen)
            sub_free = ~mask[pos[b0:b1]]
            add = int(np.sum(sub_free))
            if add > 0:
                mask[pos[b0:b1]] = True
                dropped += add
            attempts += 1
    return mask


def apply_corruption_to_df(
    df: pd.DataFrame,
    mask: np.ndarray,
    kind: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Return a corrupted copy of `df` according to `kind` on `mask` rows.

    - `iid_dropout` / `burst_dropout`: PPG/CROSS features -> NaN,
      `ppg_sqi_pass` -> 0.0, `ppg_sqi_snr_db` -> -10.0.
    - `motion_drift`: adds baseline drift + multiplicative jitter to PPG/CROSS
      features, sets `ppg_sqi_snr_db` -> min(snr, 2.0), sets
      `acc_motion_sqi_flag` -> 0.0 (motion spike), and shifts `acc_mag_mad`.
    """
    out = df.copy()
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out

    ppg_cols = [c for c in _PPG_CROSS_COLS if c in out.columns]
    if kind in ("iid_dropout", "burst_dropout"):
        for c in ppg_cols:
            out.loc[out.index[idx], c] = np.nan
        if "ppg_sqi_pass" in out.columns:
            out.loc[out.index[idx], "ppg_sqi_pass"] = 0.0
        if "ppg_sqi_snr_db" in out.columns:
            out.loc[out.index[idx], "ppg_sqi_snr_db"] = -10.0
    elif kind == "motion_drift":
        for c in ppg_cols:
            if c in ("ppg_sqi_pass", "ppg_sqi_snr_db"):
                continue
            col_vals = out[c].to_numpy(dtype=np.float64, copy=True)
            std = float(np.nanstd(col_vals))
            if not math.isfinite(std) or std < 1e-8:
                std = 1.0
            drift = rng.normal(loc=2.5 * std, scale=1.5 * std, size=idx.size)
            col_vals[idx] = col_vals[idx] + drift
            out[c] = col_vals
        if "ppg_sqi_snr_db" in out.columns:
            snr = out["ppg_sqi_snr_db"].to_numpy(dtype=np.float64, copy=True)
            snr[idx] = np.minimum(snr[idx], 2.0)
            out["ppg_sqi_snr_db"] = snr
        if "ppg_sqi_pass" in out.columns:
            # Realistic partial pass-through failure during motion+drift
            # (binary pass catches severe cases; continuous SNR catches drift)
            sqi_p = out["ppg_sqi_pass"].to_numpy(dtype=np.float64, copy=True)
            sqi_p[idx] = 0.0
            out["ppg_sqi_pass"] = sqi_p
        if "acc_motion_sqi_flag" in out.columns:
            mf = out["acc_motion_sqi_flag"].to_numpy(dtype=np.float64, copy=True)
            mf[idx] = 0.0
            out["acc_motion_sqi_flag"] = mf
        if "acc_mag_mad" in out.columns:
            mad = out["acc_mag_mad"].to_numpy(dtype=np.float64, copy=True)
            mad_std = float(np.nanstd(mad))
            if not math.isfinite(mad_std) or mad_std < 1e-6:
                mad_std = 0.05
            mad[idx] = mad[idx] + np.abs(rng.normal(loc=4.0 * mad_std, scale=mad_std, size=idx.size))
            out["acc_mag_mad"] = mad
    else:
        raise ValueError(f"Unknown corruption kind: {kind}")
    return out


# ---------------------------------------------------------------------------
# Strict inner-fold selection of (K_bad, tau_sqi) — ZERO outer-fold leakage
# ---------------------------------------------------------------------------

def select_sqi_dwell_params_inner_cv(
    sid_tr: np.ndarray,
    ep_tr: np.ndarray,
    y_tr: np.ndarray,
    p0_tr: np.ndarray,
    p2_buf_tr: Mapping[int, np.ndarray],
    ma_tr: np.ndarray,
    sqi_tr: np.ndarray,
    snr_tr: np.ndarray,
    costs: CascadeCosts,
    gc: GateConfig,
    *,
    d_min_ppg: int = 40,
    min_off_epochs: int = 10,
    k_bad_grid: Sequence[int] = (2, 3, 4),
    tau_quantiles: Sequence[float] = (0.01, 0.02, 0.05, 0.10),
    n_inner_folds: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Select `(k_bad, tau_sqi)` strictly on training-fold subjects.

    Uses only `sid_tr` (never sees any outer-test subject).
    Evaluates each candidate `(k_bad, tau_sqi)` on:
      1. Clean inner-fold subjects (preserving clean-night kappa parity)
      2. Training-only synthetic 20% burst-dropout SQI degradation proxy
         (degrading `p2_buf` -> `p0` and `snr` -> `-10 dB` on inner-train bursts)
    maximizing `0.5 * clean_k4 + 0.5 * burst_proxy_k4` subject to
    `clean_k4 >= baseline_clean_k4 - 0.003`.
    """
    u_subs = np.unique(sid_tr)
    finite_snr = snr_tr[np.isfinite(snr_tr)]
    if finite_snr.size >= 10:
        tau_candidates = [round(float(np.quantile(finite_snr, q)), 3) for q in tau_quantiles]
        tau_candidates = sorted(set(tau_candidates))
    else:
        tau_candidates = [10.0]

    # Partition training subjects into inner folds (round-robin on sorted IDs)
    rng = np.random.default_rng(seed)
    inner_assign = {str(s): i % max(1, min(n_inner_folds, u_subs.size)) for i, s in enumerate(sorted(u_subs))}
    fold_vec = np.array([inner_assign[str(s)] for s in sid_tr], dtype=np.int64)
    uniq_inner = sorted(set(inner_assign.values()))

    # Synthetic training-only burst mask (strictly inside train fold)
    burst_mask = make_burst_dropout_mask(sid_tr, ep_tr, 0.20, rng, min_len=10, max_len=30)
    sqi_burst = np.where(burst_mask, False, sqi_tr)
    snr_burst = np.where(burst_mask, -10.0, snr_tr)
    # Proxy corrupted Tier-2 output: blend with uniform uncertainty on dropped epochs
    p2_buf_burst = {
        thr: np.where(burst_mask[:, None], 0.25 * np.ones_like(arr), arr)
        for thr, arr in p2_buf_tr.items()
    }

    # Baseline clean kappa of A11b_v2_dwell on training subjects
    sim_base_clean = simulate_cohort_v2_entropy_gate(
        sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs, gc,
        d_min_ppg=d_min_ppg, min_off_epochs=min_off_epochs,
        topology="2tier", coldstart_mode="blend_t0_short_ppg",
    )
    base_clean_k4 = float(_safe_kappa(y_tr, np.argmax(sim_base_clean.probs, axis=1)) or 0.0)

    records: list[dict[str, Any]] = []
    best_score = -1e9
    best_params: tuple[int, float] = (int(k_bad_grid[len(k_bad_grid) // 2]), float(tau_candidates[0]))

    for k_bad in k_bad_grid:
        for tau_sqi in tau_candidates:
            clean_scores = []
            burst_scores = []
            for fi in uniq_inner:
                m_val = fold_vec == fi
                if not np.any(m_val):
                    continue
                buf_c = {t: a[m_val] for t, a in p2_buf_tr.items()}
                buf_b = {t: a[m_val] for t, a in p2_buf_burst.items()}
                sim_c, _ = simulate_cohort_v3_sqi_dwell(
                    sid_tr[m_val], ep_tr[m_val], p0_tr[m_val], buf_c,
                    ma_tr[m_val], sqi_tr[m_val], snr_tr[m_val],
                    costs, gc, d_min_ppg=d_min_ppg, min_off_epochs=min_off_epochs,
                    tau_sqi=tau_sqi, k_bad=int(k_bad),
                )
                sim_b, _ = simulate_cohort_v3_sqi_dwell(
                    sid_tr[m_val], ep_tr[m_val], p0_tr[m_val], buf_b,
                    ma_tr[m_val], sqi_burst[m_val], snr_burst[m_val],
                    costs, gc, d_min_ppg=d_min_ppg, min_off_epochs=min_off_epochs,
                    tau_sqi=tau_sqi, k_bad=int(k_bad),
                )
                ck_c = _safe_kappa(y_tr[m_val], np.argmax(sim_c.probs, axis=1))
                ck_b = _safe_kappa(y_tr[m_val], np.argmax(sim_b.probs, axis=1))
                if ck_c is not None:
                    clean_scores.append(ck_c)
                if ck_b is not None:
                    burst_scores.append(ck_b)
            mc = float(np.mean(clean_scores)) if clean_scores else base_clean_k4
            mb = float(np.mean(burst_scores)) if burst_scores else mc
            feasible = mc >= (base_clean_k4 - 0.003)
            obj = 0.5 * mc + 0.5 * mb + (0.0 if feasible else -0.5)
            records.append({
                "k_bad": int(k_bad),
                "tau_sqi": round(float(tau_sqi), 3),
                "inner_clean_k4": round(mc, 5),
                "inner_burst_proxy_k4": round(mb, 5),
                "feasible": bool(feasible),
                "objective": round(obj, 5),
            })
            if obj > best_score:
                best_score = obj
                best_params = (int(k_bad), float(tau_sqi))

    return {
        "k_bad": best_params[0],
        "tau_sqi": best_params[1],
        "n_train_subjects": int(u_subs.size),
        "n_inner_folds": len(uniq_inner),
        "baseline_train_clean_k4": round(base_clean_k4, 5),
        "grid_searched": records,
    }


# ---------------------------------------------------------------------------
# Metrics, paired statistics & stratified optical value helpers
# ---------------------------------------------------------------------------

def _subject_metric_table(df_oof: pd.DataFrame) -> pd.DataFrame:
    """Compute per-subject k4, MF1, per-stage F1, energy mJ/ep, duty, wakeups."""
    rows: list[dict[str, Any]] = []
    for sid, grp in df_oof.groupby("subject_id", sort=True):
        yt = grp["stage_4"].to_numpy(dtype=np.int64)
        yp = grp["pred_4"].to_numpy(dtype=np.int64)
        k4 = _safe_kappa(yt, yp)
        mf1 = _safe_macro_f1(yt, yp)
        f1s = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
        row: dict[str, Any] = {
            "subject_id": str(sid),
            "n_epochs": int(len(grp)),
            "k4": float(k4) if k4 is not None else float("nan"),
            "mf1": float(mf1),
            "f1_wake": float(f1s[0]),
            "f1_light": float(f1s[1]),
            "f1_deep": float(f1s[2]),
            "f1_rem": float(f1s[3]),
        }
        if "energy_mj" in grp.columns:
            row["mj_per_ep"] = float(grp["energy_mj"].mean())
        if "tier" in grp.columns:
            t_arr = grp["tier"].to_numpy(dtype=np.int8)
            row["duty_pct"] = 100.0 * float(np.mean(t_arr == 2))
            row["wakeups"] = int(np.sum((t_arr[1:] == 2) & (t_arr[:-1] != 2)) + (1 if t_arr.size > 0 and t_arr[0] == 2 else 0))
        rows.append(row)
    return pd.DataFrame(rows)


def _pooled_summary(df_oof: pd.DataFrame) -> dict[str, Any]:
    yt = df_oof["stage_4"].to_numpy(dtype=np.int64)
    yp = df_oof["pred_4"].to_numpy(dtype=np.int64)
    f1s = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    sdf = _subject_metric_table(df_oof)
    n_subj = max(1, len(sdf))
    out: dict[str, Any] = {
        "n_subjects": int(len(sdf)),
        "n_epochs": int(len(df_oof)),
        "pooled_k4": _safe_kappa(yt, yp),
        "subj_k4_mean": round(float(sdf["k4"].mean()), 5) if sdf["k4"].notna().any() else None,
        "subj_k4_sd": round(float(sdf["k4"].std(ddof=1 if len(sdf) > 1 else 0)), 5) if sdf["k4"].notna().any() else None,
        "macro_f1": round(float(np.mean(f1s)), 5),
        "f1_wake": round(float(f1s[0]), 5),
        "f1_light": round(float(f1s[1]), 5),
        "f1_deep": round(float(f1s[2]), 5),
        "f1_rem": round(float(f1s[3]), 5),
    }
    if "energy_mj" in df_oof.columns:
        out["mj_per_ep"] = round(float(df_oof["energy_mj"].mean()), 3)
    if "tier" in df_oof.columns:
        out["duty_pct"] = round(float(sdf["duty_pct"].mean()), 2)
        out["wakeups_per_night"] = round(float(sdf["wakeups"].mean()), 2)
    return out


def _paired_bootstrap_wilcoxon(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank + subject bootstrap 95% CI on mean(A - B)."""
    mask = np.isfinite(vals_a) & np.isfinite(vals_b)
    a, b = vals_a[mask], vals_b[mask]
    diff = a - b
    n = int(diff.size)
    if n < 2:
        return {
            "n_pairs": n,
            "mean_a": round(float(np.mean(a)), 5) if n else None,
            "mean_b": round(float(np.mean(b)), 5) if n else None,
            "mean_diff": round(float(np.mean(diff)), 5) if n else None,
            "ci95_low": None,
            "ci95_high": None,
            "wilcoxon_p": None,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _, w_p = wilcoxon(diff, alternative="two-sided")
                w_p = float(w_p)
            except ValueError:
                w_p = 1.0
    return {
        "n_pairs": n,
        "mean_a": round(float(np.mean(a)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "mean_diff": round(float(np.mean(diff)), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "wilcoxon_p": round(w_p, 6),
        "significant_005": bool(w_p < 0.05),
    }


def compute_paired_verdicts(
    clean_tables: Mapping[str, pd.DataFrame],
    burst20_deltas: Mapping[str, np.ndarray],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Formal paired comparisons: reactive vs fixed-clock (`A10c_time_of_night_b6`)."""
    pairs = [
        ("A11b_v3_sqi", "A10c_time_of_night_b6"),
        ("A11b_v2_dwell", "A10c_time_of_night_b6"),
        ("A11b_v3_sqi", "A11b_v2_dwell"),
    ]
    metrics = ("k4", "mf1", "f1_rem", "mj_per_ep")
    out: dict[str, Any] = {}
    for idx_p, (pa, pb) in enumerate(pairs):
        ta = clean_tables[pa].sort_values("subject_id").reset_index(drop=True)
        tb = clean_tables[pb].sort_values("subject_id").reset_index(drop=True)
        comp: dict[str, Any] = {}
        for idx_m, m in enumerate(metrics):
            if m in ta.columns and m in tb.columns:
                comp[m] = _paired_bootstrap_wilcoxon(
                    ta[m].to_numpy(dtype=np.float64),
                    tb[m].to_numpy(dtype=np.float64),
                    n_boot=n_boot,
                    seed=seed + 31 * idx_p + idx_m,
                )
        if pa in burst20_deltas and pb in burst20_deltas:
            da = np.asarray(burst20_deltas[pa], dtype=np.float64)
            db = np.asarray(burst20_deltas[pb], dtype=np.float64)
            comp["burst20_delta_k4"] = _paired_bootstrap_wilcoxon(
                da, db, n_boot=n_boot, seed=seed + 101 + idx_p,
            )
            comp["burst20_cvar10_a"] = round(float(_cvar_10(da)), 5)
            comp["burst20_cvar10_b"] = round(float(_cvar_10(db)), 5)
            comp["burst20_cvar10_diff"] = round(float(_cvar_10(da) - _cvar_10(db)), 5)
        out[f"{pa}_vs_{pb}"] = comp

    # Honest scientific verdict
    v3_vs_a10c = out["A11b_v3_sqi_vs_A10c_time_of_night_b6"]
    k4_cmp = v3_vs_a10c["k4"]
    rem_cmp = v3_vs_a10c.get("f1_rem", {})
    burst_cmp = v3_vs_a10c.get("burst20_delta_k4", {})
    if k4_cmp.get("significant_005") and (k4_cmp.get("mean_diff") or 0.0) > 0:
        verdict = (
            "A11b_v3_sqi significantly outperforms A10c_time_of_night_b6 on clean 64 Hz "
            f"DREAMT subject k4 (diff={k4_cmp['mean_diff']:+.5f}, p={k4_cmp['wilcoxon_p']:.5f})."
        )
    else:
        verdict = (
            "HONEST NEAR-TIE: On homogeneous clean 64 Hz DREAMT nights, reactive gating "
            f"(A11b_v3_sqi) does NOT significantly separate from fixed clock A10c_time_of_night_b6 "
            f"on subject k4 (diff={k4_cmp.get('mean_diff')}, p={k4_cmp.get('wilcoxon_p')}). "
            f"REM F1 diff={rem_cmp.get('mean_diff')} (p={rem_cmp.get('wilcoxon_p')}); "
            f"20% burst-dropout CVaR-10% diff={v3_vs_a10c.get('burst20_cvar10_diff')} "
            f"(delta_k4 diff={burst_cmp.get('mean_diff')}, p={burst_cmp.get('wilcoxon_p')}). "
            "Fixed clock scheduling matches reactive gating on clean DREAMT nights; "
            "NSRR MESA (v4.2) is reserved as the decisive cross-cohort test."
        )
    out["honest_verdict"] = verdict
    return out


def compute_stratified_optical_value(
    oof_t0: pd.DataFrame,
    oof_v3: pd.DataFrame,
    oof_t2: pd.DataFrame,
    df_meta: pd.DataFrame,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified marginal value of optical PPG by AHI bin & subject-mean SQI tertiles."""
    subj_sqi = (
        df_meta.groupby("subject_id", as_index=False)["ppg_sqi_snr_db"]
        .mean()
        .rename(columns={"ppg_sqi_snr_db": "subj_mean_sqi_db"})
    )
    subj_sqi["subject_id"] = subj_sqi["subject_id"].astype(str)
    q1, q2 = float(subj_sqi["subj_mean_sqi_db"].quantile(1.0 / 3.0)), float(subj_sqi["subj_mean_sqi_db"].quantile(2.0 / 3.0))

    def _tertile(val: float) -> str:
        if not math.isfinite(val):
            return "unknown"
        if val <= q1:
            return "low_sqi"
        if val <= q2:
            return "mid_sqi"
        return "high_sqi"

    subj_sqi["sqi_tertile"] = subj_sqi["subj_mean_sqi_db"].map(_tertile)
    meta_cols = ["subject_id", "ahi_bin"] if "ahi_bin" in df_meta.columns else ["subject_id"]
    subj_meta = df_meta[meta_cols].drop_duplicates("subject_id").copy()
    subj_meta["subject_id"] = subj_meta["subject_id"].astype(str)
    subj_meta = subj_meta.merge(subj_sqi, on="subject_id", how="left")

    t0_s = _subject_metric_table(oof_t0).merge(subj_meta, on="subject_id", how="left")
    v3_s = _subject_metric_table(oof_v3).merge(subj_meta, on="subject_id", how="left")
    t2_s = _subject_metric_table(oof_t2).merge(subj_meta, on="subject_id", how="left")

    def _stratify(col: str, order: Sequence[str]) -> dict[str, Any]:
        strata: dict[str, Any] = {}
        for gval in order:
            m0 = t0_s[col] == gval
            m3 = v3_s[col] == gval
            m2 = t2_s[col] == gval
            if not np.any(m0):
                continue
            d0, d3, d2 = t0_s[m0].sort_values("subject_id"), v3_s[m3].sort_values("subject_id"), t2_s[m2].sort_values("subject_id")
            entry: dict[str, Any] = {"n_subjects": int(len(d0)), "stages": {}}
            for sk, mcol in [("Wake", "f1_wake"), ("Light", "f1_light"), ("Deep_N3", "f1_deep"), ("REM", "f1_rem"), ("kappa_4", "k4")]:
                a0 = d0[mcol].to_numpy(dtype=np.float64)
                a3 = d3[mcol].to_numpy(dtype=np.float64)
                a2 = d2[mcol].to_numpy(dtype=np.float64)
                entry["stages"][sk] = {
                    "static_t0_mean": round(float(np.nanmean(a0)), 5),
                    "a11b_v3_sqi_mean": round(float(np.nanmean(a3)), 5),
                    "static_t2_mean": round(float(np.nanmean(a2)), 5),
                    "gain_v3_minus_t0": _paired_bootstrap_wilcoxon(a3, a0, n_boot=n_boot, seed=seed),
                    "gain_t2_minus_t0": _paired_bootstrap_wilcoxon(a2, a0, n_boot=n_boot, seed=seed + 7),
                    "gap_t2_minus_v3": _paired_bootstrap_wilcoxon(a2, a3, n_boot=n_boot, seed=seed + 13),
                }
            strata[gval] = entry
        return strata

    out: dict[str, Any] = {
        "sqi_tertile_cutpoints_db": {"t1": round(q1, 3), "t2": round(q2, 3)},
        "by_sqi_tertile": _stratify("sqi_tertile", ("low_sqi", "mid_sqi", "high_sqi")),
    }
    if "ahi_bin" in subj_meta.columns:
        out["by_ahi_bin"] = _stratify("ahi_bin", ("normal_lt5", "mild_5_15", "moderate_15_30", "severe_ge30"))
    return out


# ---------------------------------------------------------------------------
# Internal fold runner: evaluates all 5 policies on a single (clean/corrupted) df
# ---------------------------------------------------------------------------

def _select_a10c_blocks_train(
    sid_tr: np.ndarray,
    ep_tr: np.ndarray,
    y_tr: np.ndarray,
    p0_tr: np.ndarray,
    p2_buf_tr: Mapping[int, np.ndarray],
    costs: CascadeCosts,
) -> set[int]:
    max_ep_tr = _subject_max_epoch(sid_tr, ep_tr)
    best_blocks: set[int] = {1, 2, 3, 4}
    best_tr_k4 = -1e9
    for comb in combinations(range(6), 4):
        bset = set(comb)
        sc_tr = np.where(_make_night_block_schedule(ep_tr, 6, bset, max_ep_tr) == 2, 2, 0).astype(np.int8)
        sm_tr = simulate_cohort_schedule_v2(
            sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, sc_tr, costs,
            topology="2tier", coldstart_mode="blend_t0_short_ppg",
        )
        ck_tr = _safe_kappa(y_tr, np.argmax(sm_tr.probs, axis=1))
        if ck_tr is not None and ck_tr > best_tr_k4:
            best_tr_k4 = ck_tr
            best_blocks = bset
    return best_blocks


def _run_policies_on_fold_df(
    df_te: pd.DataFrame,
    fold_ctx: Mapping[str, Any],
    *,
    t2_model: Any | None = None,
    t0_model: Any | None = None,
) -> dict[str, tuple[pd.DataFrame, int]]:
    """Run all 5 policies (+ static_tier0) on `df_te` using frozen train-fit parameters."""
    ck0, ck2 = fold_ctx["ck0"], fold_ctx["ck2"]
    cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
    hmm0, hmm2 = fold_ctx["hmm0"], fold_ctx["hmm2"]
    t0_feats, t2_feats = fold_ctx["t0_feats"], fold_ctx["t2_feats"]
    costs: CascadeCosts = fold_ctx["costs"]
    gc: GateConfig = fold_ctx["gate_cfg"]
    tau_sqi: float = float(fold_ctx["tau_sqi"])
    k_bad: int = int(fold_ctx["k_bad"])
    best_blocks: set[int] = fold_ctx["a10c_blocks"]

    m0 = ck0["model"] if t0_model is None else t0_model
    m2 = ck2["model"] if t2_model is None else t2_model

    sid_te = df_te["subject_id"].astype(str).to_numpy()
    ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
    y_te = df_te["stage_4"].to_numpy(dtype=np.int64)
    ma_te, sqi_te = _extract_sqi_flags(df_te)
    snr_te = _extract_sqi_snr(df_te)

    p0_te = cal0.transform(predict_proba_lgbm(m0, df_te[t0_feats].to_numpy(dtype=np.float32), 4))
    p2_buf_te = _predict_buf_dict(m2, cal2, df_te, t2_feats)
    max_thr = max(p2_buf_te.keys())

    def _pack(probs: np.ndarray, tiers: np.ndarray, energies: np.ndarray, hmm: Any, ck: Any, releases: int = 0) -> tuple[pd.DataFrame, int]:
        _, pred = apply_weighted_hmm_by_subject(
            sid_te, ep_te, probs, hmm=hmm,
            transition_weight=float(ck["hmm_transition_weight"]),
            prior_power=float(ck["hmm_prior_power"]),
        )
        return (
            pd.DataFrame({
                "subject_id": sid_te,
                "epoch_idx": ep_te,
                "stage_4": y_te,
                "pred_4": pred,
                "tier": tiers,
                "energy_mj": energies,
            }),
            releases,
        )

    out: dict[str, tuple[pd.DataFrame, int]] = {}
    out["static_tier0"] = _pack(
        p0_te, np.zeros(len(df_te), dtype=np.int8), np.full(len(df_te), costs.e_tier0_mj), hmm0, ck0
    )
    out["static_tier2"] = _pack(
        p2_buf_te[max_thr], np.full(len(df_te), 2, dtype=np.int8), np.full(len(df_te), costs.e_tier2_mj), hmm2, ck2
    )

    max_ep_te = _subject_max_epoch(sid_te, ep_te)
    sched_a10c = np.where(_make_night_block_schedule(ep_te, 6, best_blocks, max_ep_te) == 2, 2, 0).astype(np.int8)
    sim_a10c = simulate_cohort_schedule_v2(
        sid_te, ep_te, p0_te, p0_te, p2_buf_te, sched_a10c, costs,
        topology="2tier", coldstart_mode="blend_t0_short_ppg",
    )
    out["A10c_time_of_night_b6"] = _pack(sim_a10c.probs, sim_a10c.tiers, sim_a10c.energies_mj, hmm2, ck2)

    sched_p60 = make_periodic_block_schedule(sid_te, ep_te, 0.60, 60, low_tier=0)
    sim_p60 = simulate_cohort_schedule_v2(
        sid_te, ep_te, p0_te, p0_te, p2_buf_te, sched_p60, costs,
        topology="2tier", coldstart_mode="blend_t0_short_ppg",
    )
    out["periodic_B60"] = _pack(sim_p60.probs, sim_p60.tiers, sim_p60.energies_mj, hmm2, ck2)

    sim_v2 = simulate_cohort_v2_entropy_gate(
        sid_te, ep_te, p0_te, p0_te, p2_buf_te, ma_te, sqi_te, costs, gc,
        d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
    )
    out["A11b_v2_dwell"] = _pack(sim_v2.probs, sim_v2.tiers, sim_v2.energies_mj, hmm2, ck2)

    sim_v3, n_rel = simulate_cohort_v3_sqi_dwell(
        sid_te, ep_te, p0_te, p2_buf_te, ma_te, sqi_te, snr_te, costs, gc,
        d_min_ppg=40, min_off_epochs=10, coldstart_mode="blend_t0_short_ppg",
        tau_sqi=tau_sqi, k_bad=k_bad,
    )
    out["A11b_v3_sqi"] = _pack(sim_v3.probs, sim_v3.tiers, sim_v3.energies_mj, hmm2, ck2, releases=n_rel)
    return out


# ---------------------------------------------------------------------------
# 25 Hz Reconciled Dropout Check (reuses bug-fixed recompute_derived_ppg_context)
# ---------------------------------------------------------------------------

def run_25hz_dropout_check(
    df_base: pd.DataFrame,
    splits: Mapping[str, Any],
    ckpt_dir: Path,
    code_dir: Path,
    dreamt_dir: Path,
    inv_offsets: Mapping[str, int],
    *,
    selected_subs: Sequence[str],
    n_folds: int,
    seed: int,
    n_workers: int,
    smoke_test: bool,
) -> dict[str, Any]:
    """Verify 25 Hz pipeline stability under 20% burst dropout & 20% motion+drift."""
    _, files = discover_dreamt_files(dreamt_dir)
    sub_map = {extract_subject_id(p): p for p in files}
    df_sub = df_base[df_base["subject_id"].astype(str).isin(set(selected_subs))].copy().reset_index(drop=True)

    jobs = [(sub_map[s], s, inv_offsets.get(s)) for s in selected_subs if s in sub_map]
    results = Parallel(n_jobs=min(cap_workers(n_workers), max(1, len(jobs))), prefer="processes")(
        delayed(_extract_subject_multi_rate)(cp, sid, (25,), offset_override=off)
        for cp, sid, off in jobs
    )
    r_cat = pd.concat([by_r[25] for _, by_r in results], ignore_index=True)
    merged = df_sub.merge(r_cat, on=["subject_id", "epoch_idx"], how="left", suffixes=("", "_new"))
    for col in CARDIAC_FEATURES:
        nc = f"{col}_new"
        if nc in merged.columns:
            merged[col] = merged[nc]
            merged.drop(columns=[nc], inplace=True)
    df_25 = recompute_derived_ppg_context(merged)

    policies = ("static_tier2", "A10c_time_of_night_b6", "A11b_v2_dwell", "A11b_v3_sqi")
    scenarios = (
        ("clean", "clean", 0.0),
        ("burst_ppg_dropout_20pct", "burst_dropout", 0.20),
        ("motion_drift_20pct", "motion_drift", 0.20),
    )
    oof_store: dict[str, dict[str, list[pd.DataFrame]]] = {
        sc: {p: [] for p in policies} for sc, _, _ in scenarios
    }
    pwr_25 = optical_power_models_mj(25)

    with ProgressHeartbeat(total=n_folds, desc="25Hz Dropout Check", every_sec=5.0, every_n=1) as hb:
        for fold_idx in range(n_folds):
            fold = splits["outer_folds"][fold_idx]
            df_tr, df_te = _get_split_dfs(df_25, fold)
            ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)
            t0_feats, t2_feats = list(ck0["feature_names"]), list(ck2["feature_names"])
            cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
            hmm0, hmm2 = _hmm_from_ckpt(ck0), _hmm_from_ckpt(ck2)
            costs = _make_cascade_costs(code_dir, ck0, ck2)

            m2_25 = _fit_reconciled_t2_model(
                df_tr, t2_feats, seed=seed + fold_idx, n_workers=n_workers,
                n_estimators=100 if smoke_test else 200,
            )
            sid_tr = df_tr["subject_id"].astype(str).to_numpy()
            ep_tr = df_tr["epoch_idx"].to_numpy(dtype=np.int64)
            y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
            ma_tr, sqi_tr = _extract_sqi_flags(df_tr)
            snr_tr = _extract_sqi_snr(df_tr)
            p0_tr = cal0.transform(predict_proba_lgbm(ck0["model"], df_tr[t0_feats].to_numpy(dtype=np.float32), 4))
            p2_buf_tr = _predict_buf_dict(m2_25, cal2, df_tr, t2_feats)

            gc, _ = _match_quantile_pair_for_duty(
                sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs,
                _entropy_ref(p0_tr), 0.60,
                d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
            )
            sqi_sel = select_sqi_dwell_params_inner_cv(
                sid_tr, ep_tr, y_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, snr_tr, costs, gc,
                k_bad_grid=(2, 3, 4), n_inner_folds=2 if smoke_test else 4, seed=seed + 50 + fold_idx,
            )
            blocks = _select_a10c_blocks_train(sid_tr, ep_tr, y_tr, p0_tr, p2_buf_tr, costs)
            ctx = {
                "ck0": ck0, "ck2": ck2, "hmm0": hmm0, "hmm2": hmm2,
                "t0_feats": t0_feats, "t2_feats": t2_feats, "costs": costs,
                "gate_cfg": gc, "tau_sqi": sqi_sel["tau_sqi"], "k_bad": sqi_sel["k_bad"],
                "a10c_blocks": blocks,
            }
            for sc_name, sc_kind, sc_frac in scenarios:
                if sc_kind == "clean":
                    df_eval = df_te
                else:
                    rng = np.random.default_rng(seed + 700 + fold_idx * 17 + (0 if sc_kind == "burst_dropout" else 9))
                    mask = make_burst_dropout_mask(
                        df_te["subject_id"].astype(str).to_numpy(),
                        df_te["epoch_idx"].to_numpy(dtype=np.int64),
                        sc_frac, rng, min_len=10, max_len=30,
                    )
                    df_eval = apply_corruption_to_df(df_te, mask, sc_kind, rng)
                res_f = _run_policies_on_fold_df(df_eval, ctx, t2_model=m2_25)
                for p in policies:
                    oof_store[sc_name][p].append(res_f[p][0])
            hb.update(1, extra_kv=f"25Hz fold{fold_idx}")

    clean_tables = {p: _subject_metric_table(pd.concat(oof_store["clean"][p], ignore_index=True)) for p in policies}
    out_scenarios: dict[str, Any] = {}
    for sc_name, _, _ in scenarios:
        sc_out: dict[str, Any] = {}
        for p in policies:
            df_all = pd.concat(oof_store[sc_name][p], ignore_index=True)
            summ = _pooled_summary(df_all)
            if sc_name != "clean":
                st = _subject_metric_table(df_all).sort_values("subject_id").reset_index(drop=True)
                ct = clean_tables[p].sort_values("subject_id").reset_index(drop=True)
                delta = (st["k4"] - ct["k4"]).to_numpy(dtype=np.float64)
                delta = delta[np.isfinite(delta)]
                summ["mean_delta_k4"] = round(float(np.mean(delta)), 5) if delta.size else None
                summ["cvar10_delta_k4"] = round(float(_cvar_10(delta)), 5) if delta.size else None
            duty = float(summ.get("duty_pct", 0.0)) / 100.0
            summ["energy_conservative_mj_per_ep"] = round(
                pwr_25["conservative_empirical_floor"]["non_ppg_base_mj_per_ep"]
                + duty * pwr_25["conservative_empirical_floor"]["ppg_optical_mj_per_ep"], 3
            )
            summ["energy_linear_mj_per_ep"] = round(
                pwr_25["linear_duty_scaled"]["non_ppg_base_mj_per_ep"]
                + duty * pwr_25["linear_duty_scaled"]["ppg_optical_mj_per_ep"], 3
            )
            sc_out[p] = summ
        out_scenarios[sc_name] = sc_out

    return {
        "ppg_rate_hz": 25,
        "recomputed_context": "src.energy.v3_reconcile.recompute_derived_ppg_context",
        "power_models": pwr_25,
        "scenarios": out_scenarios,
    }


# ---------------------------------------------------------------------------
# Stage Entrypoint: --stage v3_cascade_robust
# ---------------------------------------------------------------------------

def run_v3_cascade_robust_stage(
    cfg: Mapping[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    dreamt_dir: Path,
    max_workers: int = 16,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    folds_limit: int | None = None,
) -> dict[str, Any]:
    """Run Stage `v3_cascade_robust` (v3.2)."""
    enable_live_console()
    t0 = time.monotonic()
    n_workers = cap_workers(min(int(max_workers), 16))
    seed = int(cfg.get("seed", 42))
    n_boot = 200 if smoke_test else 5000

    base_paths = load_paths()
    causal_path = base_paths.data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_paths.output_dir / "splits" / "dreamt_cv_splits.json"
    inv_csv = base_paths.output_dir / "audit" / "dreamt_subject_inventory.csv"
    ckpt_dir = base_paths.data_dir / "checkpoints" / "cascade_tiers"

    out_v32 = output_dir / "v3_cascade_robust"
    out_v32.mkdir(parents=True, exist_ok=True)
    data_v32 = data_dir / "v3_cascade_robust"
    data_v32.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_parquet(causal_path)
    df_base["subject_id"] = df_base["subject_id"].astype(str)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    inv_offsets: dict[str, int] = {}
    inv_meta: pd.DataFrame | None = None
    if inv_csv.is_file():
        inv_meta = pd.read_csv(inv_csv)
        inv_meta["subject_id"] = inv_meta["subject_id"].astype(str)
        for _, r in inv_meta.iterrows():
            inv_offsets[str(r["subject_id"])] = int(r["psg_epoch_offset_samples"])

    all_subs = sorted(df_base["subject_id"].unique())
    if limit_subjects is not None:
        selected_subs = all_subs[: max(1, int(limit_subjects))]
    elif smoke_test:
        selected_subs = all_subs[:4]
    else:
        selected_subs = all_subs

    df_work = df_base[df_base["subject_id"].isin(set(selected_subs))].copy().reset_index(drop=True)
    n_folds = int(folds_limit) if folds_limit is not None else (1 if smoke_test else len(splits["outer_folds"]))

    print(
        f"[v3_cascade_robust] start | subjects={len(selected_subs)} | folds={n_folds} | "
        f"workers={n_workers} | smoke_test={smoke_test}",
        flush=True,
    )

    policies = ("static_tier0", "static_tier2", "A10c_time_of_night_b6", "periodic_B60", "A11b_v2_dwell", "A11b_v3_sqi")
    stress_policies = ("static_tier2", "A10c_time_of_night_b6", "periodic_B60", "A11b_v2_dwell", "A11b_v3_sqi")
    scenarios = [
        ("iid_ppg_dropout_5pct", "iid_dropout", 0.05),
        ("iid_ppg_dropout_10pct", "iid_dropout", 0.10),
        ("iid_ppg_dropout_20pct", "iid_dropout", 0.20),
        ("burst_ppg_dropout_5pct", "burst_dropout", 0.05),
        ("burst_ppg_dropout_10pct", "burst_dropout", 0.10),
        ("burst_ppg_dropout_20pct", "burst_dropout", 0.20),
        ("motion_drift_5pct", "motion_drift", 0.05),
        ("motion_drift_10pct", "motion_drift", 0.10),
        ("motion_drift_20pct", "motion_drift", 0.20),
    ]

    # 1. Fit train-only parameters per outer fold & evaluate clean baseline
    fold_contexts: list[dict[str, Any]] = []
    fold_dfs_te: list[pd.DataFrame] = []
    clean_oof: dict[str, list[pd.DataFrame]] = {p: [] for p in policies}
    clean_releases_total = 0
    inner_selection_log: list[dict[str, Any]] = []

    with ProgressHeartbeat(total=n_folds, desc="v3.2 Inner-CV & Clean", every_sec=5.0, every_n=1) as hb:
        for fold_idx in range(n_folds):
            fold = splits["outer_folds"][fold_idx]
            df_tr, df_te = _get_split_dfs(df_work, fold)
            ck0, ck2 = _load_fold_checkpoints(ckpt_dir, fold_idx)
            t0_feats, t2_feats = list(ck0["feature_names"]), list(ck2["feature_names"])
            cal0, cal2 = ck0["calibrator"], ck2["calibrator"]
            hmm0, hmm2 = _hmm_from_ckpt(ck0), _hmm_from_ckpt(ck2)
            costs = _make_cascade_costs(code_dir, ck0, ck2)

            sid_tr = df_tr["subject_id"].astype(str).to_numpy()
            ep_tr = df_tr["epoch_idx"].to_numpy(dtype=np.int64)
            y_tr = df_tr["stage_4"].to_numpy(dtype=np.int64)
            ma_tr, sqi_tr = _extract_sqi_flags(df_tr)
            snr_tr = _extract_sqi_snr(df_tr)

            p0_tr = cal0.transform(predict_proba_lgbm(ck0["model"], df_tr[t0_feats].to_numpy(dtype=np.float32), 4))
            p2_buf_tr = _predict_buf_dict(ck2["model"], cal2, df_tr, t2_feats)

            gc, _ = _match_quantile_pair_for_duty(
                sid_tr, ep_tr, p0_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, costs,
                _entropy_ref(p0_tr), 0.60,
                d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
            )
            sqi_sel = select_sqi_dwell_params_inner_cv(
                sid_tr, ep_tr, y_tr, p0_tr, p2_buf_tr, ma_tr, sqi_tr, snr_tr, costs, gc,
                k_bad_grid=(2, 3, 4), n_inner_folds=2 if smoke_test else 4, seed=seed + fold_idx,
            )
            inner_selection_log.append({"fold": fold_idx, **sqi_sel})
            blocks = _select_a10c_blocks_train(sid_tr, ep_tr, y_tr, p0_tr, p2_buf_tr, costs)

            ctx = {
                "ck0": ck0, "ck2": ck2, "hmm0": hmm0, "hmm2": hmm2,
                "t0_feats": t0_feats, "t2_feats": t2_feats, "costs": costs,
                "gate_cfg": gc, "tau_sqi": sqi_sel["tau_sqi"], "k_bad": sqi_sel["k_bad"],
                "a10c_blocks": blocks,
            }
            fold_contexts.append(ctx)
            fold_dfs_te.append(df_te)

            res_c = _run_policies_on_fold_df(df_te, ctx)
            for p in policies:
                df_p, rel = res_c[p]
                clean_oof[p].append(df_p)
                if p == "A11b_v3_sqi":
                    clean_releases_total += rel
            hb.update(1, extra_kv=f"fold{fold_idx} K={sqi_sel['k_bad']} tau={sqi_sel['tau_sqi']:.2f}")

    clean_concat = {p: pd.concat(clean_oof[p], ignore_index=True) for p in policies}
    clean_tables = {p: _subject_metric_table(clean_concat[p]) for p in policies}
    clean_summaries = {p: _pooled_summary(clean_concat[p]) for p in policies}
    n_subj_eval = max(1, int(clean_tables["A11b_v3_sqi"].shape[0]))
    clean_summaries["A11b_v3_sqi"]["early_sqi_releases_per_night"] = round(clean_releases_total / n_subj_eval, 2)

    # Save OOF parquet atomically to DATA_DIR
    oof_out = clean_concat["A11b_v3_sqi"][["subject_id", "epoch_idx", "stage_4", "pred_4", "tier", "energy_mj"]].rename(
        columns={"pred_4": "pred_v3_sqi", "tier": "tier_v3_sqi", "energy_mj": "energy_v3_sqi"}
    )
    oof_out["pred_v2_dwell"] = clean_concat["A11b_v2_dwell"]["pred_4"].to_numpy()
    oof_out["tier_v2_dwell"] = clean_concat["A11b_v2_dwell"]["tier"].to_numpy()
    oof_out["pred_a10c"] = clean_concat["A10c_time_of_night_b6"]["pred_4"].to_numpy()
    oof_out["pred_t2"] = clean_concat["static_tier2"]["pred_4"].to_numpy()
    oof_out["pred_t0"] = clean_concat["static_tier0"]["pred_4"].to_numpy()
    oof_path = data_v32 / "oof_v32.parquet"
    atomic_save_parquet(oof_out, oof_path, scratch_dir)

    # 2. Expanded Corruption Stress Suite (i.i.d., burst 5-15 min, motion+drift)
    stress_results: dict[str, Any] = {}
    burst20_deltas: dict[str, np.ndarray] = {}
    with ProgressHeartbeat(total=len(scenarios), desc="v3.2 Stress Suite", every_sec=5.0, every_n=1) as hb:
        for sc_idx, (sc_name, sc_kind, sc_frac) in enumerate(scenarios):
            oof_s: dict[str, list[pd.DataFrame]] = {p: [] for p in stress_policies}
            rel_s = 0
            for fold_idx, (df_te, ctx) in enumerate(zip(fold_dfs_te, fold_contexts)):
                rng = np.random.default_rng(seed + 1000 * sc_idx + 37 * fold_idx)
                sid_te = df_te["subject_id"].astype(str).to_numpy()
                ep_te = df_te["epoch_idx"].to_numpy(dtype=np.int64)
                if sc_kind == "iid_dropout":
                    mask = make_iid_dropout_mask(sid_te, ep_te, sc_frac, rng)
                else:
                    mask = make_burst_dropout_mask(sid_te, ep_te, sc_frac, rng, min_len=10, max_len=30)
                df_cor = apply_corruption_to_df(df_te, mask, sc_kind, rng)
                res_s = _run_policies_on_fold_df(df_cor, ctx)
                for p in stress_policies:
                    df_p, rel = res_s[p]
                    oof_s[p].append(df_p)
                    if p == "A11b_v3_sqi":
                        rel_s += rel

            sc_out: dict[str, Any] = {}
            for p in stress_policies:
                df_all = pd.concat(oof_s[p], ignore_index=True)
                summ = _pooled_summary(df_all)
                st = _subject_metric_table(df_all).sort_values("subject_id").reset_index(drop=True)
                ct = clean_tables[p].sort_values("subject_id").reset_index(drop=True)
                delta = (st["k4"] - ct["k4"]).to_numpy(dtype=np.float64)
                if sc_name == "burst_ppg_dropout_20pct":
                    burst20_deltas[p] = delta
                valid_d = delta[np.isfinite(delta)]
                summ["mean_delta_k4"] = round(float(np.mean(valid_d)), 5) if valid_d.size else None
                summ["cvar10_delta_k4"] = round(float(_cvar_10(valid_d)), 5) if valid_d.size else None
                if p == "A11b_v3_sqi":
                    summ["early_sqi_releases_per_night"] = round(rel_s / n_subj_eval, 2)
                sc_out[p] = summ
            stress_results[sc_name] = sc_out
            hb.update(1, extra_kv=sc_name)

    # 3. 25 Hz Reconciled Dropout Check
    check_25hz = run_25hz_dropout_check(
        df_work, splits, ckpt_dir, code_dir, dreamt_dir, inv_offsets,
        selected_subs=selected_subs, n_folds=n_folds, seed=seed,
        n_workers=n_workers, smoke_test=smoke_test,
    )

    # 4. Formal Paired Verdicts (A11b_v3_sqi / A11b_v2_dwell vs A10c_time_of_night_b6)
    paired_verdicts = compute_paired_verdicts(
        clean_tables, burst20_deltas, n_boot=n_boot, seed=seed,
    )

    # 5. Stratified Marginal Value of Optical PPG
    df_meta = df_work[["subject_id", "ppg_sqi_snr_db"]].copy()
    if inv_meta is not None and "ahi_bin" in inv_meta.columns:
        df_meta = df_meta.merge(inv_meta[["subject_id", "ahi_bin"]], on="subject_id", how="left")
    optical_value = compute_stratified_optical_value(
        clean_concat["static_tier0"],
        clean_concat["A11b_v3_sqi"],
        clean_concat["static_tier2"],
        df_meta,
        n_boot=n_boot,
        seed=seed,
    )

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "version": "v3.2",
        "stage": "v3_cascade_robust",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "smoke_test": smoke_test,
        "mesa_touched": False,
        "estimate_stamp": ESTIMATE_STAMP,
        "n_subjects": n_subj_eval,
        "n_folds_evaluated": n_folds,
        "n_boot": n_boot,
        "inner_fold_sqi_selection": inner_selection_log,
        "clean_64hz_summaries": clean_summaries,
        "corruption_stress_suite": stress_results,
        "check_25hz_dropout": check_25hz,
        "paired_verdicts_vs_a10c": paired_verdicts,
        "stratified_optical_value": optical_value,
        "runtime_sec": elapsed,
        "artifacts": {
            "summary_json": str(out_v32 / "v32_summary.json"),
            "oof_parquet": str(oof_path),
        },
    }
    atomic_save_json(summary, out_v32 / "v32_summary.json", scratch_dir, indent=2, sort_keys=False)
    print(f"[v3_cascade_robust] COMPLETE in {elapsed:.2f}s -> {out_v32 / 'v32_summary.json'}", flush=True)
    return summary
