"""Unit tests for v3.1 reconciliation, dual power models, latency labels, and causality."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import main as cli_main
from src.energy.c_export import compute_latency_breakdown
from src.energy.dag import MCUProfile
from src.energy.v3_reconcile import (
    BATTERY_LABEL,
    compute_dual_power_battery_projections,
    optical_power_models_mj,
    recompute_derived_ppg_context,
)
from src.utils.paths import load_paths


def test_v3_reconcile_stage_registered() -> None:
    assert "v3_reconcile" in cli_main.STAGES


def test_optical_power_models_25hz_and_64hz() -> None:
    p64 = optical_power_models_mj(64)
    assert p64["conservative_empirical_floor"]["optical_reduction_vs_64hz_pct"] == pytest.approx(0.0, abs=1e-6)
    assert p64["linear_duty_scaled"]["optical_reduction_vs_64hz_pct"] == pytest.approx(0.0, abs=1e-6)
    assert p64["conservative_empirical_floor"]["tier2_total_mj_per_ep"] == pytest.approx(80.29, abs=1e-3)

    p25 = optical_power_models_mj(25)
    assert p25["conservative_empirical_floor"]["optical_reduction_vs_64hz_pct"] == pytest.approx(19.0, abs=1e-2)
    assert p25["linear_duty_scaled"]["optical_reduction_vs_64hz_pct"] == pytest.approx(54.56, abs=0.1)
    assert (
        p25["conservative_empirical_floor"]["tier2_total_mj_per_ep"]
        > p25["linear_duty_scaled"]["tier2_total_mj_per_ep"]
    )


def test_dual_power_battery_projections_schema_and_savings() -> None:
    duties = {
        64: {"static_tier0": 0.0, "static_tier2": 1.0, "A10c_time_of_night_b6": 0.60, "A11b_v2_dwell": 0.6467},
        25: {"static_tier0": 0.0, "static_tier2": 1.0, "A10c_time_of_night_b6": 0.60, "A11b_v2_dwell": 0.6467},
    }
    rows = compute_dual_power_battery_projections(duties)
    # 2 rates * 2 power models * 4 methods * 2 batteries * 3 floors = 96 rows
    assert len(rows) == 96
    assert all(r["endurance_label"] == BATTERY_LABEL for r in rows)
    for r in rows:
        if r["mode"] in ("A10c_time_of_night_b6", "A11b_v2_dwell", "static_tier0"):
            assert r["mj_saved_vs_static_tier2_same_rate"] > 0.0


def test_recompute_derived_ppg_context_is_strictly_causal() -> None:
    rng = np.random.default_rng(7)
    n = 30
    df1 = pd.DataFrame({
        "subject_id": ["S001"] * n,
        "epoch_idx": np.arange(n, dtype=np.int64),
        "ppg_hr_mean": 60.0 + rng.normal(0, 2.0, size=n),
        "ppg_rmssd_ms": 40.0 + rng.normal(0, 5.0, size=n),
        "ppg_pulse_amp_mean": 1.0 + rng.normal(0, 0.1, size=n),
        "ppg_hr_mean_roll5m": np.nan,
        "ppg_hr_std_roll5m": np.nan,
        "ppg_hr_mean_roll15m": np.nan,
        "ppg_hr_std_roll15m": np.nan,
        "ppg_hr_delta_med30m": np.nan,
        "ppg_hr_exp_z": np.nan,
    })
    df2 = df1.copy()
    # Perturb future epochs t >= 20 massively
    df2.loc[20:, "ppg_hr_mean"] = 999.0
    r1 = recompute_derived_ppg_context(df1)
    r2 = recompute_derived_ppg_context(df2)
    for col in (
        "ppg_hr_mean_roll5m",
        "ppg_hr_std_roll5m",
        "ppg_hr_mean_roll15m",
        "ppg_hr_std_roll15m",
        "ppg_hr_delta_med30m",
        "ppg_hr_exp_z",
        "ppg_hr_delta_1ep",
        "ppg_hr_mean_60s",
    ):
        a = r1.loc[:19, col].to_numpy(dtype=np.float64)
        b = r2.loc[:19, col].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)


def test_recompute_derived_ppg_context_matches_extract_dreamt_exactly() -> None:
    from src.features.extract_dreamt import (
        _causal_expanding_robust_z,
        _causal_rolling_mean_std,
    )

    hr = np.array([60.0, 62.0, np.nan, 64.0, 68.0, 66.0, 61.0, 70.0], dtype=np.float64)
    df = pd.DataFrame({
        "subject_id": ["S001"] * hr.size,
        "epoch_idx": np.arange(hr.size, dtype=np.int64),
        "ppg_hr_mean": hr,
        "ppg_hr_mean_roll5m": np.nan,
        "ppg_hr_std_roll5m": np.nan,
        "ppg_hr_mean_roll15m": np.nan,
        "ppg_hr_std_roll15m": np.nan,
        "ppg_hr_delta_med30m": np.nan,
        "ppg_hr_exp_z": np.nan,
    })
    out = recompute_derived_ppg_context(df)
    exp_m5, exp_s5 = _causal_rolling_mean_std(hr, 10)
    exp_z = _causal_expanding_robust_z(hr, non_causal=False)
    np.testing.assert_allclose(out["ppg_hr_mean_roll5m"].to_numpy(), exp_m5, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out["ppg_hr_std_roll5m"].to_numpy(), exp_s5, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out["ppg_hr_exp_z"].to_numpy(), exp_z, atol=1e-12, equal_nan=True)


def test_latency_breakdown_explicit_static_worst_case_labels() -> None:
    import yaml

    paths = load_paths()
    energy_cfg = yaml.safe_load((paths.code_dir / "configs" / "energy.yaml").read_text(encoding="utf-8"))
    nrf = MCUProfile.from_yaml(paths.code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo = MCUProfile.from_yaml(paths.code_dir / "configs" / "mcu_profiles" / "apollo4.yaml")
    depths = {
        "tier0": {"sum_mean_depths": 600.0, "sum_max_depths": 1200.0},
        "tier2": {"sum_mean_depths": 700.0, "sum_max_depths": 1400.0},
    }
    res = compute_latency_breakdown(depths, energy_cfg=energy_cfg, profiles=(nrf, apollo))
    for prof_name, info in res.items():
        assert info["latency_estimate_type"] == "static worst-case cycle estimate", prof_name
        assert "500 ms" in info["deadline_500ms_justification"]
        wc = info["cascade_both_tiers_worst_case"]
        assert wc["worst_case_pct_of_30s_epoch"] == pytest.approx(
            100.0 * wc["worst_case_latency_ms"] / 30000.0, abs=1e-3
        )
