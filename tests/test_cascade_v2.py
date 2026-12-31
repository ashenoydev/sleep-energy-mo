"""Unit tests for v2.1 causal cascade upgrades (src/cascade/v2_policies.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cascade.gate import CascadeCosts, GateConfig
from src.cascade.v2_policies import (
    SHORT_WINDOW_60S_FEATURES,
    add_causal_short_window_ppg_features,
    apply_random_coldstart_hrv_mask,
    assert_min_ppg_bout_length,
    compute_drift_resilient_motion_flag,
    make_periodic_block_schedule,
    make_random_bernoulli_schedule,
    simulate_cohort_schedule_v2,
    simulate_subject_v2_entropy_gate,
    simulate_subject_v2_voi_warmup,
    voi_activation_cost,
)


def _dummy_costs() -> CascadeCosts:
    return CascadeCosts(
        e_tier0_mj=0.37,
        e_tier1_mj=2.05,
        e_tier2_mj=80.29,
        e_ppg_warmup_mj=38.70,
        e_partial_ppg_abort_t1_mj=45.0,
        e_partial_ppg_abort_t0_mj=43.0,
    )


def _make_probs(n: int, high_ent_mask: np.ndarray) -> np.ndarray:
    p = np.zeros((n, 4), dtype=np.float64)
    p[~high_ent_mask] = np.array([0.94, 0.02, 0.02, 0.02])
    p[high_ent_mask] = np.array([0.25, 0.25, 0.25, 0.25])
    return p


def test_dmin_lock_and_strict_causality() -> None:
    n = 60
    high = np.zeros(n, dtype=bool)
    high[3:6] = True  # brief burst of high entropy
    p0 = _make_probs(n, high)
    p1 = p0.copy()
    p2 = np.tile(np.array([[0.97, 0.01, 0.01, 0.01]]), (n, 1))
    ma = np.zeros(n, dtype=bool)
    sqi = np.ones(n, dtype=bool)
    cfg = GateConfig(
        tau_up_01=0.30, tau_down_10=0.20,
        tau_up_12=0.50, tau_down_21=0.35,
        ema_lambda=1.0, dwell_epochs=1,
        use_motion_sqi_pregate=True, use_ppg_sqi_fallback=True,
    )
    d_min = 10
    res = simulate_subject_v2_entropy_gate(
        p0, p1, {1: p2, 10: p2}, ma, sqi, _dummy_costs(), cfg,
        d_min_ppg=d_min, topology="2tier", allow_sqi_abort_during_lock=False,
    )
    assert res.tiers[0] == 0
    # Find every Tier-2 contiguous run and verify length >= d_min (unless truncated at night end)
    in_run = False
    start = 0
    found_run = False
    for t in range(n):
        if res.tiers[t] == 2 and not in_run:
            in_run = True
            start = t
            found_run = True
        elif res.tiers[t] != 2 and in_run:
            in_run = False
            assert (t - start) >= d_min, f"Run [{start}, {t}) shorter than D_min={d_min}"
    assert found_run

    # Strict causality: perturbing epoch t_star must NOT change tier[t_star]
    t_star = 4
    p0_pert = p0.copy()
    p0_pert[t_star] = np.array([0.99, 0.003, 0.003, 0.004])
    res_pert = simulate_subject_v2_entropy_gate(
        p0_pert, p0_pert, {1: p2, 10: p2}, ma, sqi, _dummy_costs(), cfg,
        d_min_ppg=d_min, topology="2tier",
    )
    assert res_pert.tiers[t_star] == res.tiers[t_star]
    assert np.array_equal(res_pert.tiers[: t_star + 1], res.tiers[: t_star + 1])


def test_voi_warmup_cost_asymmetry() -> None:
    costs = _dummy_costs()
    c_off = voi_activation_cost(False, costs, e_low_mj=0.37, buffer_fill_penalty_mj=12.5)
    c_on = voi_activation_cost(True, costs, e_low_mj=0.37, buffer_fill_penalty_mj=12.5)
    assert np.isclose(c_on, costs.e_tier2_mj - 0.37)
    assert np.isclose(c_off, c_on + costs.e_ppg_warmup_mj + 12.5)
    assert c_off > c_on

    # Simulate VOI with gain strictly between lam*c_on and lam*c_off:
    # must NOT wake up from OFF, but MUST stay ON once already ON!
    n = 40
    p0 = _make_probs(n, np.zeros(n, dtype=bool))
    p2 = p0.copy()
    ma = np.zeros(n, dtype=bool)
    sqi = np.ones(n, dtype=bool)
    lam = 0.01
    mid_gain = np.full(n, 0.5 * lam * (c_on + c_off))
    res_stay_off = simulate_subject_v2_voi_warmup(
        p0, p0, {1: p2, 10: p2}, mid_gain, ma, sqi, costs,
        lam=lam, d_min_ppg=1, buffer_fill_penalty_mj=12.5, topology="2tier",
    )
    assert np.all(res_stay_off.tiers == 0)

    # Spike at t=2 wakes PPG up; mid_gain keeps it ON afterward
    spike_gain = mid_gain.copy()
    spike_gain[2] = lam * c_off + 1.0
    res_wake_stay = simulate_subject_v2_voi_warmup(
        p0, p0, {1: p2, 10: p2}, spike_gain, ma, sqi, costs,
        lam=lam, d_min_ppg=1, buffer_fill_penalty_mj=12.5, topology="2tier",
    )
    assert res_wake_stay.tiers[3] == 2
    assert np.all(res_wake_stay.tiers[3:] == 2)


def test_coldstart_masking_and_short_window_causality() -> None:
    df = pd.DataFrame({
        "subject_id": ["S1"] * 10 + ["S2"] * 10,
        "epoch_idx": list(range(10)) + list(range(10)),
        "ppg_hr_mean": np.linspace(60.0, 79.0, 20),
        "ppg_rmssd_ms": np.linspace(20.0, 39.0, 20),
        "ppg_pulse_amp_mean": np.linspace(1.0, 2.9, 20),
    })
    df1 = add_causal_short_window_ppg_features(df)
    for col in SHORT_WINDOW_60S_FEATURES:
        assert col in df1.columns
    # First epoch of each subject has NaN 60s features
    assert np.isnan(df1.loc[0, "ppg_hr_delta_1ep"])
    assert np.isnan(df1.loc[10, "ppg_hr_delta_1ep"])

    # Mutate future epoch t=5 of S1 -> epochs 0..4 MUST remain identical
    df_mut = df.copy()
    df_mut.loc[5:, "ppg_hr_mean"] = 999.0
    df2 = add_causal_short_window_ppg_features(df_mut)
    np.testing.assert_allclose(
        df1.loc[:4, "ppg_hr_mean_60s"].to_numpy(),
        df2.loc[:4, "ppg_hr_mean_60s"].to_numpy(),
        equal_nan=True,
    )

    # Random cold-start HRV masking never touches 1-epoch ACC/PPG features
    feats = ["acc_mag_mean", "ppg_hr_mean", "ppg_lf_5m", "ppg_hr_mean_roll15m"]
    X = np.ones((200, len(feats)), dtype=np.float32)
    Xm = apply_random_coldstart_hrv_mask(X, feats, mask_frac=0.50, rng=np.random.default_rng(7))
    assert not np.any(np.isnan(Xm[:, 0]))  # acc_mag_mean untouched
    assert not np.any(np.isnan(Xm[:, 1]))  # 30s ppg_hr_mean untouched
    assert np.any(np.isnan(Xm[:, 2]))      # 5m HRV masked on cold-start subset
    assert np.any(np.isnan(Xm[:, 3]))      # 15m HR masked on cold-start subset


def test_drift_resilient_motion_gate_prevents_indefinite_block() -> None:
    # Sustained high-motion drift across 80 epochs
    sig = np.concatenate([np.full(20, 0.01), np.full(80, 10.0)])
    flags = compute_drift_resilient_motion_flag(sig, window_epochs=60, z_thresh=3.0, max_consec_block=10)
    assert flags.size == 100
    # Must NOT block all 80 drift epochs indefinitely
    assert int(np.sum(flags[20:])) <= 20
    assert not np.all(flags[20:])


def test_matched_energy_curve_monotonicity() -> None:
    n = 400
    sid = np.array(["S1"] * n)
    ep = np.arange(n, dtype=np.int64)
    p0 = _make_probs(n, np.zeros(n, dtype=bool))
    p2 = p0.copy()
    costs = _dummy_costs()

    duties = [0.1, 0.3, 0.5, 0.7, 0.9]
    e_periodic = []
    d_periodic = []
    e_random = []
    for d in duties:
        sp = make_periodic_block_schedule(sid, ep, d, block_len=12, low_tier=0)
        rp = simulate_cohort_schedule_v2(sid, ep, p0, p0, {1: p2, 10: p2}, sp, costs, topology="2tier")
        e_periodic.append(rp.mean_energy_mj)
        d_periodic.append(float(np.mean(rp.tiers == 2)))

        sr = make_random_bernoulli_schedule(sid, ep, d, seed=42, low_tier=0)
        rr = simulate_cohort_schedule_v2(sid, ep, p0, p0, {1: p2, 10: p2}, sr, costs, topology="2tier")
        e_random.append(rr.mean_energy_mj)

    assert all(e_periodic[i] <= e_periodic[i + 1] + 1e-6 for i in range(len(duties) - 1))
    assert all(d_periodic[i] <= d_periodic[i + 1] + 1e-6 for i in range(len(duties) - 1))
    assert all(e_random[i] <= e_random[i + 1] + 1e-6 for i in range(len(duties) - 1))


def test_dmin40_min_off10_prevents_chatter_and_caps_buffer_fill() -> None:
    """Hard guarantee: D_min=40 + min_off=10 enforces every non-truncated PPG ON
    bout >= 40 epochs and keeps cold-start buffer-fill <= 30% on clean signal."""
    n = 300
    # Rapidly oscillating high/low entropy trying to trigger chatter
    high = (np.arange(n) % 6) < 3
    p0 = _make_probs(n, high)
    p2 = np.tile(np.array([[0.95, 0.02, 0.02, 0.01]]), (n, 1))
    ma = np.zeros(n, dtype=bool)
    sqi = np.ones(n, dtype=bool)
    cfg = GateConfig(
        tau_up_01=0.30, tau_down_10=0.20,
        tau_up_12=0.50, tau_down_21=0.40,
        ema_lambda=1.0, dwell_epochs=1,
        use_motion_sqi_pregate=True, use_ppg_sqi_fallback=True,
    )
    res = simulate_subject_v2_entropy_gate(
        p0, p0, {1: p2, 10: p2}, ma, sqi, _dummy_costs(), cfg,
        d_min_ppg=40, min_off_epochs=10, topology="2tier",
        coldstart_mode="blend_t0_short_ppg", allow_sqi_abort_during_lock=False,
    )
    sid = np.array(["S1"] * n)
    ep = np.arange(n, dtype=np.int64)
    bouts = assert_min_ppg_bout_length(sid, ep, res.tiers, min_bout=40)
    assert len(bouts) >= 1

    # Verify every OFF gap between two ON bouts is >= 10 epochs
    in_off = False
    off_start = 0
    seen_on = False
    for t in range(n):
        if res.tiers[t] == 2:
            if in_off and seen_on:
                assert (t - off_start) >= 10, f"OFF gap [{off_start}, {t}) < min_off=10"
            in_off = False
            seen_on = True
        else:
            if seen_on and not in_off:
                in_off = True
                off_start = t

    n_t2 = int(np.sum(res.tiers == 2))
    buf_n = int(np.sum((res.tiers == 2) & (res.consec_ppg >= 1) & (res.consec_ppg <= 10)))
    buf_pct = 100.0 * buf_n / max(1, n_t2)
    assert buf_pct <= 30.0, f"Buffer-fill {buf_pct:.2f}% exceeded 30% cap!"
