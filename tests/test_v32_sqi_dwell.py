"""Unit tests for v3.2 SQI-aware bounded dwell (`A11b_v3_sqi`), burst-dropout masks,
and inner-fold threshold isolation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cascade.gate import CascadeCosts, GateConfig
from src.cascade.v2_policies import simulate_subject_v2_entropy_gate
from src.cascade.v3_sqi_dwell import (
    compute_paired_verdicts,
    make_burst_dropout_mask,
    make_iid_dropout_mask,
    select_sqi_dwell_params_inner_cv,
    simulate_subject_v3_sqi_dwell,
)


def _make_costs() -> CascadeCosts:
    return CascadeCosts(
        e_tier0_mj=0.37,
        e_tier1_mj=0.37,
        e_tier2_mj=80.29,
        e_ppg_warmup_mj=38.70,
        e_partial_ppg_abort_t0_mj=5.0,
        e_partial_ppg_abort_t1_mj=5.0,
    )


def _make_gate_cfg() -> GateConfig:
    return GateConfig(
        tau_up_01=0.20,
        tau_down_10=0.10,
        tau_up_12=0.40,
        tau_down_21=0.25,
        ema_lambda=0.5,
        dwell_epochs=1,
        use_motion_sqi_pregate=True,
        use_ppg_sqi_fallback=True,
    )


def _make_high_entropy_probs(n: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    p0 = np.tile(np.array([0.30, 0.30, 0.20, 0.20], dtype=np.float64), (n, 1))
    p2 = np.tile(np.array([0.25, 0.35, 0.20, 0.20], dtype=np.float64), (n, 1))
    return p0, {1: p2, 10: p2}


def test_v3_sqi_dwell_strict_causality():
    n = 80
    p0, p2_buf = _make_high_entropy_probs(n)
    ma = np.zeros(n, dtype=bool)
    sqi_ok = np.ones(n, dtype=bool)
    snr = np.full(n, 25.0, dtype=np.float64)
    costs = _make_costs()
    cfg = _make_gate_cfg()

    res_a, _ = simulate_subject_v3_sqi_dwell(
        p0, p2_buf, ma, sqi_ok, snr, costs, cfg,
        d_min_ppg=40, min_off_epochs=10, tau_sqi=12.0, k_bad=3,
    )

    # Perturb strictly future epochs t >= 25
    t0 = 25
    p0_b = p0.copy()
    p0_b[t0:] = np.array([0.97, 0.01, 0.01, 0.01])
    ma_b = ma.copy()
    ma_b[t0:] = True
    sqi_b = sqi_ok.copy()
    sqi_b[t0:] = False
    snr_b = snr.copy()
    snr_b[t0:] = -15.0

    res_b, _ = simulate_subject_v3_sqi_dwell(
        p0_b, p2_buf, ma_b, sqi_b, snr_b, costs, cfg,
        d_min_ppg=40, min_off_epochs=10, tau_sqi=12.0, k_bad=3,
    )

    # Decisions up to t0 (tier selected at t0-1) MUST be identical
    np.testing.assert_array_equal(res_a.tiers[: t0 + 1], res_b.tiers[: t0 + 1])
    np.testing.assert_allclose(res_a.probs[:t0], res_b.probs[:t0], atol=1e-12)
    np.testing.assert_allclose(res_a.energies_mj[:t0], res_b.energies_mj[:t0], atol=1e-12)


def test_v3_sqi_early_release_inside_dmin_and_cooldown():
    n = 60
    p0, p2_buf = _make_high_entropy_probs(n)
    ma = np.zeros(n, dtype=bool)
    sqi_ok = np.ones(n, dtype=bool)
    snr = np.full(n, 25.0, dtype=np.float64)

    # Inject 3 consecutive low-SNR epochs starting at t=10 (well inside D_min=40)
    snr[10:13] = 5.0
    costs = _make_costs()
    cfg = _make_gate_cfg()

    res, n_releases = simulate_subject_v3_sqi_dwell(
        p0, p2_buf, ma, sqi_ok, snr, costs, cfg,
        d_min_ppg=40, min_off_epochs=10, tau_sqi=12.0, k_bad=3,
    )

    # Should enter Tier 2 early (t=1), stay ON through t=12, and release at t=13
    assert res.tiers[1] == 2
    assert res.tiers[10] == 2
    assert res.tiers[11] == 2
    assert res.tiers[12] == 2
    assert res.tiers[13] == 0
    assert n_releases == 1

    # Standard min_off=10 cooldown must hold Tier 0 for at least 10 epochs (13..22)
    assert np.all(res.tiers[13:23] == 0)


def test_v3_sqi_matches_v2_dwell_on_clean_signal():
    n = 120
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.1, 1.0, size=(n, 4))
    p0 = raw / raw.sum(axis=1, keepdims=True)
    raw2 = rng.uniform(0.1, 1.0, size=(n, 4))
    p2 = raw2 / raw2.sum(axis=1, keepdims=True)
    buf = {1: p2, 10: p2}
    ma = np.zeros(n, dtype=bool)
    sqi_ok = np.ones(n, dtype=bool)
    snr = np.full(n, 30.0, dtype=np.float64)
    costs = _make_costs()
    cfg = _make_gate_cfg()

    res_v2 = simulate_subject_v2_entropy_gate(
        p0, p0, buf, ma, sqi_ok, costs, cfg,
        d_min_ppg=40, min_off_epochs=10, topology="2tier", coldstart_mode="blend_t0_short_ppg",
    )
    res_v3, n_rel = simulate_subject_v3_sqi_dwell(
        p0, buf, ma, sqi_ok, snr, costs, cfg,
        d_min_ppg=40, min_off_epochs=10, coldstart_mode="blend_t0_short_ppg",
        tau_sqi=10.0, k_bad=3,
    )

    assert n_rel == 0
    np.testing.assert_array_equal(res_v2.tiers, res_v3.tiers)
    np.testing.assert_allclose(res_v2.probs, res_v3.probs, atol=1e-12)
    np.testing.assert_allclose(res_v2.energies_mj, res_v3.energies_mj, atol=1e-12)


def test_burst_dropout_mask_determinism_and_lengths():
    sid = np.array(["S01"] * 300 + ["S02"] * 300)
    ep = np.concatenate([np.arange(300), np.arange(300)])

    m1 = make_burst_dropout_mask(sid, ep, 0.20, np.random.default_rng(123), min_len=10, max_len=30)
    m2 = make_burst_dropout_mask(sid, ep, 0.20, np.random.default_rng(123), min_len=10, max_len=30)
    np.testing.assert_array_equal(m1, m2)

    # Verify each subject has ~20% dropped and contiguous runs >= min_len
    for sub in ("S01", "S02"):
        sub_m = m1[sid == sub]
        frac = float(np.mean(sub_m))
        assert 0.15 <= frac <= 0.30
        # Find run lengths
        padded = np.concatenate(([False], sub_m, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        lengths = ends - starts
        assert len(lengths) >= 1
        assert np.all(lengths >= 10)

    # Verify i.i.d. mask is also deterministic and exact fraction
    i1 = make_iid_dropout_mask(sid, ep, 0.10, np.random.default_rng(99))
    i2 = make_iid_dropout_mask(sid, ep, 0.10, np.random.default_rng(99))
    np.testing.assert_array_equal(i1, i2)
    assert int(np.sum(i1[sid == "S01"])) == 30
    assert int(np.sum(i1[sid == "S02"])) == 30


def test_inner_fold_sqi_selection_isolation():
    rng = np.random.default_rng(11)
    n_per = 100
    subs = [f"TR_{i}" for i in range(6)]
    sid = np.repeat(subs, n_per)
    ep = np.tile(np.arange(n_per), len(subs))
    y = rng.integers(0, 4, size=sid.size)
    p0, p2_buf = _make_high_entropy_probs(sid.size)
    ma = np.zeros(sid.size, dtype=bool)
    sqi_ok = np.ones(sid.size, dtype=bool)
    snr = rng.uniform(5.0, 35.0, size=sid.size)
    costs = _make_costs()
    cfg = _make_gate_cfg()

    sel = select_sqi_dwell_params_inner_cv(
        sid, ep, y, p0, p2_buf, ma, sqi_ok, snr, costs, cfg,
        k_bad_grid=(2, 3, 4), n_inner_folds=3, seed=42,
    )
    assert sel["k_bad"] in (2, 3, 4)
    assert sel["n_train_subjects"] == 6
    assert sel["n_inner_folds"] == 3
    assert np.isfinite(sel["tau_sqi"])
    assert len(sel["grid_searched"]) > 0


def test_honest_paired_verdict_on_near_tie():
    subs = [f"S{i:02d}" for i in range(20)]
    base = pd.DataFrame({
        "subject_id": subs,
        "k4": np.linspace(0.20, 0.45, 20),
        "mf1": np.linspace(0.30, 0.55, 20),
        "f1_rem": np.linspace(0.10, 0.40, 20),
        "mj_per_ep": np.full(20, 52.5),
    })
    clean_tables = {
        "A11b_v3_sqi": base.copy(),
        "A11b_v2_dwell": base.copy(),
        "A10c_time_of_night_b6": base.copy(),
    }
    burst_deltas = {
        "A11b_v3_sqi": np.full(20, -0.02),
        "A11b_v2_dwell": np.full(20, -0.09),
        "A10c_time_of_night_b6": np.full(20, -0.04),
    }
    verdict = compute_paired_verdicts(clean_tables, burst_deltas, n_boot=200, seed=7)
    assert "HONEST NEAR-TIE" in verdict["honest_verdict"]
    assert verdict["A11b_v3_sqi_vs_A10c_time_of_night_b6"]["burst20_cvar10_diff"] == pytest.approx(0.02, abs=1e-5)
