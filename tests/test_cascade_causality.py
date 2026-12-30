"""Unit tests for Phase 4A cascade strict causality and physical constraints."""
from __future__ import annotations

import numpy as np
import pytest

from src.cascade.gate import (
    CascadeCosts,
    GateConfig,
    compute_ppg_warmup_penalty_mj,
    project_battery_nights,
    simulate_subject_entropy_gate,
)
from src.cascade.tiers import (
    apply_ppg_buffer_fill_mask,
    filter_sequence_weighted,
    make_logreg_safe,
    ppg_buffer_fill_thresholds,
)
from src.models.temporal_smoother import CausalHMMSmoother


def _make_costs() -> CascadeCosts:
    return CascadeCosts(
        e_tier0_mj=0.39,
        e_tier1_mj=4.37,
        e_tier2_mj=81.90,
        e_ppg_warmup_mj=compute_ppg_warmup_penalty_mj(1.08, 1.5, warmup_sec=15.0),
        e_partial_ppg_abort_t1_mj=4.37 + 77.4 + 0.05,
        e_partial_ppg_abort_t0_mj=0.39 + 77.4 + 0.05,
    )


def test_perturbing_future_epoch_cannot_alter_tier_chosen_at_t():
    """Decision after epoch t takes effect at t+1; perturbing t+1 must not alter k_{t+1}."""
    t_len, k = 30, 4
    rng = np.random.default_rng(7)
    p0 = rng.dirichlet(np.ones(k), size=t_len)
    p1 = rng.dirichlet(np.ones(k), size=t_len)
    p2 = rng.dirichlet(np.ones(k), size=t_len)
    # Make early epochs uncertain so gate escalates
    p0[:10] = 0.25
    p1[:10] = 0.25
    motion = np.zeros(t_len, dtype=bool)
    sqi_ok = np.ones(t_len, dtype=bool)
    costs = _make_costs()
    cfg = GateConfig(
        tau_up_01=0.40,
        tau_down_10=0.20,
        tau_up_12=0.70,
        tau_down_21=0.35,
        ema_lambda=0.5,
        dwell_epochs=2,
        use_motion_sqi_pregate=True,
        use_ppg_sqi_fallback=True,
    )

    base = simulate_subject_entropy_gate(p0, p1, {1: p2}, motion, sqi_ok, costs, cfg)

    # For every boundary t, perturb epoch t+1..end massively and confirm tiers[:t+2] identical!
    for t in (0, 2, 5, 10, 15):
        p0_p, p1_p, p2_p = p0.copy(), p1.copy(), p2.copy()
        motion_p, sqi_p = motion.copy(), sqi_ok.copy()
        p0_p[t + 1 :] = np.array([1.0, 0.0, 0.0, 0.0])
        p1_p[t + 1 :] = np.array([0.0, 1.0, 0.0, 0.0])
        p2_p[t + 1 :] = np.array([0.0, 0.0, 1.0, 0.0])
        motion_p[t + 1 :] = True
        sqi_p[t + 1 :] = False
        pert = simulate_subject_entropy_gate(p0_p, p1_p, {1: p2_p}, motion_p, sqi_p, costs, cfg)
        assert np.array_equal(base.tiers[: t + 2], pert.tiers[: t + 2]), (
            f"Causality violated at boundary t={t}: tiers[:{t+2}] differed!"
        )


def test_post_wakeup_rolling_ppg_features_stay_nan_during_buffer_fill():
    """Rolling multi-epoch PPG/CROSS features must remain NaN until consec_ppg >= window_epochs."""
    feats = ["acc_mag_mean", "ppg_hr_mean", "ppg_lf_5m", "ppg_hr_mean_roll15m", "ppg_hr_delta_med30m"]
    thrs = ppg_buffer_fill_thresholds(feats)
    assert thrs == (1, 10, 30, 60)

    X = np.ones((5, len(feats)), dtype=np.float32)
    X_1 = apply_ppg_buffer_fill_mask(X, feats, consec_ppg_epochs=1)
    assert np.all(np.isfinite(X_1[:, 0]))  # ACC unaffected
    assert np.all(np.isfinite(X_1[:, 1]))  # 1-epoch PPG immediate
    assert np.all(np.isnan(X_1[:, 2]))     # 5m (10 ep) NaN
    assert np.all(np.isnan(X_1[:, 3]))     # 15m (30 ep) NaN
    assert np.all(np.isnan(X_1[:, 4]))     # 30m (60 ep) NaN

    X_10 = apply_ppg_buffer_fill_mask(X, feats, consec_ppg_epochs=10)
    assert np.all(np.isfinite(X_10[:, 2]))  # 5m filled
    assert np.all(np.isnan(X_10[:, 3]))     # 15m still NaN

    X_60 = apply_ppg_buffer_fill_mask(X, feats, consec_ppg_epochs=60)
    assert np.all(np.isfinite(X_60))        # all filled


def test_warmup_energy_charged_on_every_cold_transition_into_tier2():
    """Every cold transition 0->2 or 1->2 must charge E_switch = P_ppg * T_warm."""
    t_len, k = 18, 4
    # Alternate high uncertainty (escalate) and low uncertainty (de-escalate)
    p0 = np.full((t_len, k), 0.25)
    p1 = np.full((t_len, k), 0.25)
    p2 = np.full((t_len, k), 0.25)
    # Drop entropy at epochs 6..8 to force a de-escalation and second cold wakeup
    for arr in (p0, p1, p2):
        arr[6:10] = np.array([0.99, 0.0033, 0.0033, 0.0034])
    motion = np.zeros(t_len, dtype=bool)
    sqi_ok = np.ones(t_len, dtype=bool)
    costs = _make_costs()
    cfg = GateConfig(
        tau_up_01=0.30,
        tau_down_10=0.10,
        tau_up_12=0.50,
        tau_down_21=0.25,
        ema_lambda=1.0,
        dwell_epochs=2,
        use_motion_sqi_pregate=True,
        use_ppg_sqi_fallback=True,
    )
    res = simulate_subject_entropy_gate(p0, p1, {1: p2}, motion, sqi_ok, costs, cfg)
    cold_entries = int(np.sum((res.tiers[1:] == 2) & (res.tiers[:-1] != 2)))
    assert cold_entries >= 2, f"Expected >=2 cold Tier-2 entries, got {cold_entries} (tiers={res.tiers})"
    assert res.warmup_events == cold_entries
    # Confirm exact warm-up surcharge on every cold entry
    for t in range(1, t_len):
        if res.tiers[t] == 2 and res.tiers[t - 1] != 2:
            assert res.energies_mj[t] == pytest.approx(costs.e_tier2_mj + costs.e_ppg_warmup_mj)
        elif res.tiers[t] == 2 and res.tiers[t - 1] == 2:
            assert res.energies_mj[t] == pytest.approx(costs.e_tier2_mj)


def test_dwell_prevents_premature_deescalation_and_sqi_overrides_dwell():
    """Minimum dwell h blocks early de-escalation; active PPG-SQI failure overrides dwell."""
    t_len, k = 15, 4
    p0 = np.full((t_len, k), 0.25)
    p1 = np.full((t_len, k), 0.25)
    p2 = np.full((t_len, k), 0.25)
    # After entering Tier 2 (around epoch 4), make entropy 0 immediately
    p2[4:] = np.array([0.999, 0.0003, 0.0003, 0.0004])
    motion = np.zeros(t_len, dtype=bool)
    sqi_ok = np.ones(t_len, dtype=bool)
    costs = _make_costs()
    cfg = GateConfig(
        tau_up_01=0.30,
        tau_down_10=0.10,
        tau_up_12=0.50,
        tau_down_21=0.25,
        ema_lambda=1.0,
        dwell_epochs=5,
        use_motion_sqi_pregate=True,
        use_ppg_sqi_fallback=True,
    )
    res = simulate_subject_entropy_gate(p0, p1, {1: p2}, motion, sqi_ok, costs, cfg)
    t2_pos = np.flatnonzero(res.tiers == 2)
    assert t2_pos.size >= 5, f"Dwell=5 must keep Tier 2 for >=5 epochs, got tiers={res.tiers}"

    # Now fail PPG-SQI at first Tier-2 epoch: must override dwell and drop immediately at next epoch
    sqi_fail = np.ones(t_len, dtype=bool)
    first_t2 = int(t2_pos[0])
    sqi_fail[first_t2] = False
    res_abort = simulate_subject_entropy_gate(p0, p1, {1: p2}, motion, sqi_fail, costs, cfg)
    assert res_abort.sqi_aborts >= 1
    assert res_abort.tiers[first_t2 + 1] != 2
    assert res_abort.energies_mj[first_t2] == pytest.approx(
        costs.e_partial_ppg_abort_t1_mj + costs.e_ppg_warmup_mj
    )


def test_weighted_hmm_zero_equals_per_epoch_and_battery_overhead_monotone():
    """transition_weight=0.0, prior_power=0.0 must exactly match per-epoch probs."""
    rng = np.random.default_rng(11)
    y = rng.integers(0, 4, size=200)
    sid = np.array(["S1"] * 200)
    ep = np.arange(200)
    hmm = CausalHMMSmoother(n_classes=4).fit(sid, ep, y)
    probs = rng.dirichlet(np.ones(4), size=200)
    sp, yp = filter_sequence_weighted(probs, hmm, transition_weight=0.0, prior_power=0.0)
    assert np.allclose(sp, probs, atol=1e-12)
    assert np.array_equal(yp, np.argmax(probs, axis=1))

    # Platform overhead floor must strictly decrease projected battery nights
    n0 = project_battery_nights(10.0, overhead_uw=0.0)
    n50 = project_battery_nights(10.0, overhead_uw=50.0)
    n100 = project_battery_nights(10.0, overhead_uw=100.0)
    assert n0 > n50 > n100 > 0.0


def test_motion_sqi_flag_polarity():
    """acc_motion_sqi_flag=1.0 (clean) ALLOWS Tier-2; 0.0 (high-motion artifact) BLOCKS Tier-2."""
    import pandas as pd
    from src.cascade.simulate import _extract_sqi_flags

    t_len, k = 12, 4
    p0 = np.full((t_len, k), 0.25)
    p1 = np.full((t_len, k), 0.25)
    p2 = np.full((t_len, k), 0.25)
    sqi_ok = np.ones(t_len, dtype=bool)
    costs = _make_costs()
    cfg = GateConfig(
        tau_up_01=0.30,
        tau_down_10=0.10,
        tau_up_12=0.50,
        tau_down_21=0.25,
        ema_lambda=1.0,
        dwell_epochs=2,
        use_motion_sqi_pregate=True,
        use_ppg_sqi_fallback=True,
    )

    df_clean = pd.DataFrame({"acc_motion_sqi_flag": np.ones(t_len), "ppg_sqi_pass": np.ones(t_len)})
    ma_clean, sqi_c = _extract_sqi_flags(df_clean)
    assert not np.any(ma_clean)
    res_clean = simulate_subject_entropy_gate(p0, p1, {1: p2}, ma_clean, sqi_c, costs, cfg)
    assert np.any(res_clean.tiers == 2), f"Clean acc_motion_sqi_flag=1.0 must allow Tier 2, got {res_clean.tiers}"
    assert res_clean.motion_blocks == 0

    df_art = pd.DataFrame({"acc_motion_sqi_flag": np.zeros(t_len), "ppg_sqi_pass": np.ones(t_len)})
    ma_art, sqi_a = _extract_sqi_flags(df_art)
    assert np.all(ma_art)
    res_art = simulate_subject_entropy_gate(p0, p1, {1: p2}, ma_art, sqi_a, costs, cfg)
    assert not np.any(res_art.tiers == 2), f"Artifact acc_motion_sqi_flag=0.0 must block Tier 2, got {res_art.tiers}"
    assert res_art.motion_blocks >= 1


def test_sklearn_110_logreg_safe_helper():
    """Verify sklearn 1.10 compatible LogisticRegression helper fits cleanly without penalty=."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 5))
    y = rng.integers(0, 3, size=60)
    clf = make_logreg_safe(C=1.0, max_iter=200, random_state=42)
    clf.fit(X, y)
    assert clf.predict_proba(X).shape == (60, 3)
