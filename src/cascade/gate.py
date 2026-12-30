"""Strictly causal 3-tier adaptive sensing cascade gates and physical accounting.

STRICT CAUSALITY GUARANTEE:
- Epoch t=0 always executes at Tier 0 (lowest power, no future lookahead).
- The routing decision computed after observing epoch t (features, entropy, SQI)
  takes effect STRICTLY at epoch t+1.
- Perturbing epoch t+1 probabilities/SQI can NEVER alter the chosen tier k_{t+1}.

PHYSICAL CONSTRAINTS:
- Optical PPG warm-up penalty E_switch = P_ppg * T_warm (T_warm = 15 s) charged on
  every cold transition into Tier 2 (0 -> 2 or 1 -> 2).
- Minimum dwell / hysteresis h epochs with Schmitt-trigger thresholds tau_down < tau_up.
- Honest buffer-fill: rolling multi-epoch PPG/CROSS features stay NaN after wakeup
  until consecutive active PPG epochs fill each feature's window_epochs.
- Motion-SQI Pre-Gate: blocks futile escalation to Tier 2 when motion_artifact is True
  (i.e. raw `acc_motion_sqi_flag < 0.5`, where 1.0=CLEAN/low-motion, 0.0=HIGH-MOTION artifact).
- Active PPG-SQI Fallback: when in Tier 2 and ppg_sqi_pass == 0, overrides dwell,
  aborts HRV DSP, drops to Tier 1/0 at t+1, and bills partial PPG AFE+LED+bandpass+SQI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

_EPS = 1e-12
COUNTERFACTUAL_STAMP = "COUNTERFACTUAL ANALYTICAL ESTIMATES (RETROSPECTIVE RECORDING)"


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy H(p) in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    k = p.shape[1]
    denom = float(np.log2(max(k, 2)))
    h = -np.sum(p * np.log2(p), axis=1) / denom
    return np.clip(h, 0.0, 1.0)


def causal_ema(values: np.ndarray, lam: float) -> np.ndarray:
    """Strictly causal EMA: H_tilde_t = lam * H_t + (1 - lam) * H_tilde_{t-1}."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or lam >= 1.0 - 1e-9:
        return arr.copy()
    a = float(np.clip(lam, 1e-6, 1.0))
    b = 1.0 - a
    out = np.empty_like(arr)
    prev = arr[0]
    out[0] = prev
    for t in range(1, arr.size):
        prev = a * arr[t] + b * prev
        out[t] = prev
    return out


def compute_ppg_warmup_penalty_mj(
    ppg_afe_power_mw: float,
    ppg_led_power_mw: float,
    warmup_sec: float = 15.0,
) -> float:
    """Optical PPG cold-start warm-up penalty E_switch = P_ppg * T_warm (in mJ)."""
    return float((ppg_afe_power_mw + ppg_led_power_mw) * max(0.0, warmup_sec))


def project_battery_nights(
    mean_mj_per_epoch: float,
    *,
    battery_energy_j: float = 1998.0,
    epoch_sec: float = 30.0,
    night_hours: float = 8.0,
    overhead_uw: float = 0.0,
) -> float:
    """Project battery life (nights) for 150 mAh / 3.7 V with optional platform overhead floor."""
    overhead_mj_per_epoch = (float(overhead_uw) * 1.0e-3) * float(epoch_sec)  # uW -> mW * s = mJ
    total_mj_ep = max(1e-9, float(mean_mj_per_epoch) + overhead_mj_per_epoch)
    epochs_per_night = (float(night_hours) * 3600.0) / float(epoch_sec)
    j_per_night = (total_mj_ep * epochs_per_night) / 1000.0
    return float(battery_energy_j / max(j_per_night, 1e-9))


@dataclass(frozen=True)
class GateConfig:
    tau_up_01: float
    tau_down_10: float
    tau_up_12: float
    tau_down_21: float
    ema_lambda: float = 0.5
    dwell_epochs: int = 5
    use_motion_sqi_pregate: bool = True
    use_ppg_sqi_fallback: bool = True
    allow_tier0_to_tier2: bool = False


@dataclass(frozen=True)
class CascadeCosts:
    e_tier0_mj: float
    e_tier1_mj: float
    e_tier2_mj: float
    e_ppg_warmup_mj: float
    e_partial_ppg_abort_t1_mj: float
    e_partial_ppg_abort_t0_mj: float


@dataclass
class SimulationResult:
    tiers: np.ndarray            # int8 shape (N,)
    probs: np.ndarray            # float64 shape (N, K)
    energies_mj: np.ndarray      # float64 shape (N,)
    consec_ppg: np.ndarray       # int32 shape (N,)
    warmup_events: int
    sqi_aborts: int
    motion_blocks: int

    @property
    def mean_energy_mj(self) -> float:
        return float(np.mean(self.energies_mj)) if self.energies_mj.size > 0 else 0.0

    @property
    def tier_occupancy(self) -> dict[str, float]:
        n = max(1, int(self.tiers.size))
        return {
            "tier0_pct": round(100.0 * float(np.sum(self.tiers == 0)) / n, 3),
            "tier1_pct": round(100.0 * float(np.sum(self.tiers == 1)) / n, 3),
            "tier2_pct": round(100.0 * float(np.sum(self.tiers == 2)) / n, 3),
        }


def _select_buf_probs(
    probs_t2_buf: Mapping[int, np.ndarray],
    sorted_thresholds: Sequence[int],
    idx: int,
    consec_ppg: int,
) -> np.ndarray:
    chosen_thr = sorted_thresholds[0]
    for thr in sorted_thresholds:
        if consec_ppg >= thr:
            chosen_thr = thr
        else:
            break
    return probs_t2_buf[chosen_thr][idx]


def _decide_next_tier_entropy(
    cur_tier: int,
    h_tilde: float,
    dwell_count: int,
    motion_artifact: bool,
    ppg_sqi_pass: bool,
    cfg: GateConfig,
) -> tuple[int, bool, bool]:
    """Return (next_tier, was_motion_blocked, was_sqi_abort) for epoch t+1.

    `motion_artifact=True` means HIGH-MOTION artifact (`acc_motion_sqi_flag < 0.5`).
    """
    h_min = int(max(1, cfg.dwell_epochs))
    motion_blocked = False
    sqi_abort = False

    # Active PPG-SQI fallback overrides dwell immediately when in Tier 2
    if cur_tier == 2 and cfg.use_ppg_sqi_fallback and not ppg_sqi_pass:
        sqi_abort = True
        if h_tilde < cfg.tau_down_10:
            return 0, False, True
        return 1, False, True

    if cur_tier == 0:
        if dwell_count < h_min:
            return 0, False, False
        if cfg.allow_tier0_to_tier2 and h_tilde >= cfg.tau_up_12:
            if cfg.use_motion_sqi_pregate and motion_artifact:
                return 1, True, False
            return 2, False, False
        if h_tilde >= cfg.tau_up_01:
            return 1, False, False
        return 0, False, False

    if cur_tier == 1:
        if dwell_count < h_min:
            return 1, False, False
        if h_tilde >= cfg.tau_up_12:
            if cfg.use_motion_sqi_pregate and motion_artifact:
                return 1, True, False
            return 2, False, False
        if h_tilde < cfg.tau_down_10:
            return 0, False, False
        return 1, False, False

    # cur_tier == 2
    if dwell_count < h_min:
        return 2, False, False
    if h_tilde < cfg.tau_down_21:
        if h_tilde < cfg.tau_down_10:
            return 0, False, False
        return 1, False, False
    return 2, False, False


def simulate_subject_entropy_gate(
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    costs: CascadeCosts,
    cfg: GateConfig,
) -> SimulationResult:
    """Run strictly causal entropy + hysteresis + SQI cascade on one subject night.

    `motion_artifact` is boolean where True = high-motion artifact (`acc_motion_sqi_flag < 0.5`).
    """
    t_len, k = p0.shape
    sorted_thrs = tuple(sorted(probs_t2_buf.keys()))
    if not sorted_thrs:
        raise ValueError("probs_t2_buf must have at least one buffer-fill entry.")

    tiers = np.zeros(t_len, dtype=np.int8)
    out_probs = np.zeros((t_len, k), dtype=np.float64)
    energies = np.zeros(t_len, dtype=np.float64)
    consec_arr = np.zeros(t_len, dtype=np.int32)

    cur_tier = 0
    prev_tier = 0
    dwell_count = 0
    consec_ppg = 0
    h_tilde = 0.0
    a = float(np.clip(cfg.ema_lambda, 1e-6, 1.0))
    b = 1.0 - a
    warmup_events = 0
    sqi_aborts = 0
    motion_blocks = 0

    denom = float(np.log2(max(k, 2)))

    for t in range(t_len):
        tiers[t] = cur_tier
        ma = bool(motion_artifact[t]) if t < motion_artifact.size else False
        sqi_ok = bool(ppg_sqi_pass[t]) if t < ppg_sqi_pass.size else True

        if cur_tier == 0:
            consec_ppg = 0
            pt = p0[t]
            e_t = costs.e_tier0_mj
        elif cur_tier == 1:
            consec_ppg = 0
            pt = p1[t]
            e_t = costs.e_tier1_mj
        else:
            consec_ppg += 1
            warmup_charge = costs.e_ppg_warmup_mj if prev_tier != 2 else 0.0
            if prev_tier != 2:
                warmup_events += 1
            if cfg.use_ppg_sqi_fallback and not sqi_ok:
                # Active PPG-SQI failure: abort HRV DSP, bill partial PPG + bandpass + SNR,
                # and fall back to Tier 1 probability emission for this epoch.
                pt = p1[t]
                e_t = costs.e_partial_ppg_abort_t1_mj + warmup_charge
                consec_ppg = 0
            else:
                pt = _select_buf_probs(probs_t2_buf, sorted_thrs, t, consec_ppg)
                e_t = costs.e_tier2_mj + warmup_charge

        out_probs[t] = pt
        energies[t] = e_t
        consec_arr[t] = consec_ppg

        # Compute entropy of epoch t observation and update causal EMA
        pc = np.clip(pt, _EPS, 1.0)
        pc = pc / np.sum(pc)
        h_t = float(-np.sum(pc * np.log2(pc)) / denom)
        h_tilde = h_t if t == 0 else (a * h_t + b * h_tilde)

        dwell_count += 1
        next_tier, mb, sa = _decide_next_tier_entropy(
            cur_tier=cur_tier,
            h_tilde=h_tilde,
            dwell_count=dwell_count,
            motion_artifact=ma,
            ppg_sqi_pass=sqi_ok,
            cfg=cfg,
        )
        if mb:
            motion_blocks += 1
        if sa:
            sqi_aborts += 1

        prev_tier = cur_tier
        if next_tier != cur_tier:
            dwell_count = 0
        cur_tier = next_tier

    return SimulationResult(
        tiers=tiers,
        probs=out_probs,
        energies_mj=energies,
        consec_ppg=consec_arr,
        warmup_events=warmup_events,
        sqi_aborts=sqi_aborts,
        motion_blocks=motion_blocks,
    )


def simulate_subject_schedule(
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    schedule_tiers: np.ndarray,
    costs: CascadeCosts,
) -> SimulationResult:
    """Simulate a fixed/external tier schedule with exact same warm-up & buffer-fill physics."""
    t_len, k = p0.shape
    sorted_thrs = tuple(sorted(probs_t2_buf.keys()))
    tiers = np.asarray(schedule_tiers, dtype=np.int8)
    out_probs = np.zeros((t_len, k), dtype=np.float64)
    energies = np.zeros(t_len, dtype=np.float64)
    consec_arr = np.zeros(t_len, dtype=np.int32)

    prev_tier = 0
    consec_ppg = 0
    warmup_events = 0

    for t in range(t_len):
        cur_tier = int(tiers[t])
        if cur_tier == 0:
            consec_ppg = 0
            out_probs[t] = p0[t]
            energies[t] = costs.e_tier0_mj
        elif cur_tier == 1:
            consec_ppg = 0
            out_probs[t] = p1[t]
            energies[t] = costs.e_tier1_mj
        else:
            consec_ppg += 1
            warmup_charge = costs.e_ppg_warmup_mj if (t > 0 and prev_tier != 2) or (t == 0) else 0.0
            if t == 0 or prev_tier != 2:
                warmup_events += 1
            out_probs[t] = _select_buf_probs(probs_t2_buf, sorted_thrs, t, consec_ppg)
            energies[t] = costs.e_tier2_mj + warmup_charge
        consec_arr[t] = consec_ppg
        prev_tier = cur_tier

    return SimulationResult(
        tiers=tiers,
        probs=out_probs,
        energies_mj=energies,
        consec_ppg=consec_arr,
        warmup_events=warmup_events,
        sqi_aborts=0,
        motion_blocks=0,
    )


def simulate_subject_voi_gate(
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    pred_h_next_t2: np.ndarray,
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    costs: CascadeCosts,
    *,
    u_thresh_up: float,
    u_thresh_down: float,
    ema_lambda: float = 0.5,
    dwell_epochs: int = 5,
    use_motion_sqi_pregate: bool = True,
    use_ppg_sqi_fallback: bool = True,
) -> SimulationResult:
    """A11c Value-of-Information utility gate:
        U(t) = (H_tilde_t - E[H_{t+1} | k'=2, o_t]) / (E(k'=2) + E_switch_if_cold)
    Strictly causal: decision after epoch t applies at epoch t+1.
    `motion_artifact` is boolean where True = high-motion artifact (`acc_motion_sqi_flag < 0.5`).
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
    h_tilde = 0.0
    a = float(np.clip(ema_lambda, 1e-6, 1.0))
    b = 1.0 - a
    warmup_events = 0
    sqi_aborts = 0
    motion_blocks = 0
    denom = float(np.log2(max(k, 2)))
    h_min = max(1, int(dwell_epochs))

    for t in range(t_len):
        tiers[t] = cur_tier
        ma = bool(motion_artifact[t]) if t < motion_artifact.size else False
        sqi_ok = bool(ppg_sqi_pass[t]) if t < ppg_sqi_pass.size else True

        if cur_tier == 0:
            consec_ppg = 0
            pt = p0[t]
            e_t = costs.e_tier0_mj
        elif cur_tier == 1:
            consec_ppg = 0
            pt = p1[t]
            e_t = costs.e_tier1_mj
        else:
            consec_ppg += 1
            warmup_charge = costs.e_ppg_warmup_mj if prev_tier != 2 else 0.0
            if prev_tier != 2:
                warmup_events += 1
            if use_ppg_sqi_fallback and not sqi_ok:
                pt = p1[t]
                e_t = costs.e_partial_ppg_abort_t1_mj + warmup_charge
                consec_ppg = 0
            else:
                pt = _select_buf_probs(probs_t2_buf, sorted_thrs, t, consec_ppg)
                e_t = costs.e_tier2_mj + warmup_charge

        out_probs[t] = pt
        energies[t] = e_t
        consec_arr[t] = consec_ppg

        pc = np.clip(pt, _EPS, 1.0)
        pc = pc / np.sum(pc)
        h_t = float(-np.sum(pc * np.log2(pc)) / denom)
        h_tilde = h_t if t == 0 else (a * h_t + b * h_tilde)

        dwell_count += 1
        e_sw = costs.e_ppg_warmup_mj if cur_tier != 2 else 0.0
        util = (h_tilde - float(pred_h_next_t2[t])) / max(costs.e_tier2_mj + e_sw, 1e-6)

        next_tier = cur_tier
        if cur_tier == 2 and use_ppg_sqi_fallback and not sqi_ok:
            sqi_aborts += 1
            next_tier = 1
        elif dwell_count >= h_min:
            if cur_tier == 0:
                if util >= u_thresh_up:
                    if use_motion_sqi_pregate and ma:
                        motion_blocks += 1
                        next_tier = 1
                    else:
                        next_tier = 2
                elif util >= u_thresh_down:
                    next_tier = 1
            elif cur_tier == 1:
                if util >= u_thresh_up:
                    if use_motion_sqi_pregate and ma:
                        motion_blocks += 1
                        next_tier = 1
                    else:
                        next_tier = 2
                elif util < u_thresh_down:
                    next_tier = 0
            else:  # cur_tier == 2
                if util < u_thresh_down:
                    next_tier = 1

        prev_tier = cur_tier
        if next_tier != cur_tier:
            dwell_count = 0
        cur_tier = next_tier

    return SimulationResult(
        tiers=tiers,
        probs=out_probs,
        energies_mj=energies,
        consec_ppg=consec_arr,
        warmup_events=warmup_events,
        sqi_aborts=sqi_aborts,
        motion_blocks=motion_blocks,
    )


def simulate_cohort_entropy_gate(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    costs: CascadeCosts,
    cfg: GateConfig,
) -> SimulationResult:
    """Apply `simulate_subject_entropy_gate` independently per subject ordered by epoch_idx."""
    n, k = p0.shape
    tiers = np.zeros(n, dtype=np.int8)
    probs = np.zeros((n, k), dtype=np.float64)
    energies = np.zeros(n, dtype=np.float64)
    consec = np.zeros(n, dtype=np.int32)
    warmups = 0
    aborts = 0
    blocks = 0

    # Pre-split contiguous indices by subject using numpy sort
    order = np.lexsort((epoch_idx, subject_ids))
    sid_sorted = subject_ids[order]
    boundaries = np.flatnonzero(sid_sorted[1:] != sid_sorted[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for s, e in zip(starts, ends):
        pos = order[s:e]
        buf_sub = {thr: arr[pos] for thr, arr in probs_t2_buf.items()}
        res = simulate_subject_entropy_gate(
            p0[pos], p1[pos], buf_sub, motion_artifact[pos], ppg_sqi_pass[pos], costs, cfg
        )
        tiers[pos] = res.tiers
        probs[pos] = res.probs
        energies[pos] = res.energies_mj
        consec[pos] = res.consec_ppg
        warmups += res.warmup_events
        aborts += res.sqi_aborts
        blocks += res.motion_blocks

    return SimulationResult(
        tiers=tiers,
        probs=probs,
        energies_mj=energies,
        consec_ppg=consec,
        warmup_events=warmups,
        sqi_aborts=aborts,
        motion_blocks=blocks,
    )


def simulate_cohort_voi_gate(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    pred_h_next_t2: np.ndarray,
    motion_artifact: np.ndarray,
    ppg_sqi_pass: np.ndarray,
    costs: CascadeCosts,
    *,
    u_thresh_up: float,
    u_thresh_down: float,
    ema_lambda: float = 0.5,
    dwell_epochs: int = 5,
    use_motion_sqi_pregate: bool = True,
    use_ppg_sqi_fallback: bool = True,
) -> SimulationResult:
    n, k = p0.shape
    tiers = np.zeros(n, dtype=np.int8)
    probs = np.zeros((n, k), dtype=np.float64)
    energies = np.zeros(n, dtype=np.float64)
    consec = np.zeros(n, dtype=np.int32)
    warmups = 0
    aborts = 0
    blocks = 0

    order = np.lexsort((epoch_idx, subject_ids))
    sid_sorted = subject_ids[order]
    boundaries = np.flatnonzero(sid_sorted[1:] != sid_sorted[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for s, e in zip(starts, ends):
        pos = order[s:e]
        buf_sub = {thr: arr[pos] for thr, arr in probs_t2_buf.items()}
        res = simulate_subject_voi_gate(
            p0[pos], p1[pos], buf_sub, pred_h_next_t2[pos],
            motion_artifact[pos], ppg_sqi_pass[pos], costs,
            u_thresh_up=u_thresh_up, u_thresh_down=u_thresh_down,
            ema_lambda=ema_lambda, dwell_epochs=dwell_epochs,
            use_motion_sqi_pregate=use_motion_sqi_pregate,
            use_ppg_sqi_fallback=use_ppg_sqi_fallback,
        )
        tiers[pos] = res.tiers
        probs[pos] = res.probs
        energies[pos] = res.energies_mj
        consec[pos] = res.consec_ppg
        warmups += res.warmup_events
        aborts += res.sqi_aborts
        blocks += res.motion_blocks

    return SimulationResult(
        tiers=tiers,
        probs=probs,
        energies_mj=energies,
        consec_ppg=consec,
        warmup_events=warmups,
        sqi_aborts=aborts,
        motion_blocks=blocks,
    )


def simulate_cohort_schedule(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    probs_t2_buf: Mapping[int, np.ndarray],
    schedule_tiers: np.ndarray,
    costs: CascadeCosts,
) -> SimulationResult:
    n, k = p0.shape
    tiers = np.zeros(n, dtype=np.int8)
    probs = np.zeros((n, k), dtype=np.float64)
    energies = np.zeros(n, dtype=np.float64)
    consec = np.zeros(n, dtype=np.int32)
    warmups = 0

    order = np.lexsort((epoch_idx, subject_ids))
    sid_sorted = subject_ids[order]
    boundaries = np.flatnonzero(sid_sorted[1:] != sid_sorted[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for s, e in zip(starts, ends):
        pos = order[s:e]
        buf_sub = {thr: arr[pos] for thr, arr in probs_t2_buf.items()}
        res = simulate_subject_schedule(
            p0[pos], p1[pos], buf_sub, schedule_tiers[pos], costs
        )
        tiers[pos] = res.tiers
        probs[pos] = res.probs
        energies[pos] = res.energies_mj
        consec[pos] = res.consec_ppg
        warmups += res.warmup_events

    return SimulationResult(
        tiers=tiers,
        probs=probs,
        energies_mj=energies,
        consec_ppg=consec,
        warmup_events=warmups,
        sqi_aborts=0,
        motion_blocks=0,
    )
