"""Unit tests for Phase 3A shared-cost Energy DAG, MCU constraints, and progress helpers."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.energy.dag import AdditiveEnergyModel, EnergyDAG, MCUProfile, load_yaml_file
from src.energy.mcu_constraints import check_mcu_constraints
from src.features.registry import DSP_NODES, FEATURE_REGISTRY
from src.utils.progress import ProgressHeartbeat, enable_live_console

CODE_DIR = Path(__file__).resolve().parents[1]
ENERGY_YAML = CODE_DIR / "configs" / "energy.yaml"
NRF_YAML = CODE_DIR / "configs" / "mcu_profiles" / "nrf52840.yaml"
APOLLO_YAML = CODE_DIR / "configs" / "mcu_profiles" / "apollo4.yaml"


@pytest.fixture(scope="module")
def dag_and_profiles() -> tuple[EnergyDAG, MCUProfile, MCUProfile]:
    cfg = load_yaml_file(ENERGY_YAML)
    nrf = MCUProfile.from_yaml(NRF_YAML)
    apollo = MCUProfile.from_yaml(APOLLO_YAML)
    dag = EnergyDAG(cfg, nrf)
    return dag, nrf, apollo


def test_exact_77_feature_registry_coverage(dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile]) -> None:
    dag, _, _ = dag_and_profiles
    assert len(FEATURE_REGISTRY) == 77
    assert dag.n_features == 77
    assert dag.feature_names == tuple(f.feature_name for f in FEATURE_REGISTRY)
    assert dag.dsp_nodes == tuple(DSP_NODES)
    assert len(dag.dsp_nodes) == 13
    # Every non-TIME feature must map to at least one sensor front-end.
    for j, spec in enumerate(FEATURE_REGISTRY):
        if spec.sensor_group == "TIME":
            assert not np.any(dag.feat_to_sensor[j])
        else:
            assert np.any(dag.feat_to_sensor[j]), f"{spec.feature_name} missing sensor mapping"
    # CROSS feature must map to BOTH ACC and PPG.
    cross_idx = dag.name_to_idx["cross_acc_bvp_corr"]
    assert dag.feat_to_sensor[cross_idx, dag.sensor_to_idx["ACC"]]
    assert dag.feat_to_sensor[cross_idx, dag.sensor_to_idx["PPG"]]


def test_empty_mask_equals_idle(dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile]) -> None:
    dag, _, _ = dag_and_profiles
    bd = dag.evaluate(np.zeros(dag.n_features, dtype=bool))
    assert math.isclose(bd.total_mj_per_epoch, dag.idle_mj, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(bd.five_component_sum_mj(), 0.0, abs_tol=1e-12)
    assert bd.active_sensors == ()
    assert bd.active_dsp_nodes == ()
    assert bd.n_active_features == 0


def test_five_component_sum_equals_total_and_f3_bounds(
    dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile],
) -> None:
    dag, _, _ = dag_and_profiles
    for name, mask in dag.canonical_masks().items():
        bd = dag.evaluate(mask)
        reconstructed = bd.five_component_sum_mj() + bd.idle_mj
        assert math.isclose(reconstructed, bd.total_mj_per_epoch, rel_tol=1e-12, abs_tol=1e-12), name
        assert math.isclose(bd.f3_relative_energy, bd.total_mj_per_epoch / dag.e_full_mj, rel_tol=1e-12)
        if name == "full_set":
            assert math.isclose(bd.f3_relative_energy, 1.0, rel_tol=1e-12)
        else:
            assert 0.0 < bd.f3_relative_energy <= 1.0
        # 150 mAh * 3.7 V = 555 mWh = 1,998 J
        expected_j_night = bd.total_mj_per_epoch * 960.0 / 1000.0
        assert math.isclose(bd.energy_j_per_night, expected_j_night, rel_tol=1e-12)
        assert math.isclose(bd.projected_battery_nights, 1998.0 / expected_j_night, rel_tol=1e-12)
        assert "ANALYTICAL ESTIMATE" in bd.estimate_stamp


def test_monotonicity_and_strict_submodularity(
    dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile],
) -> None:
    dag, _, _ = dag_and_profiles
    rng = np.random.default_rng(123)

    # Monotonicity across 20 random nested mask pairs A <= B
    for _ in range(20):
        a = rng.random(dag.n_features) < 0.3
        b = a | (rng.random(dag.n_features) < 0.3)
        assert dag.energy_mj(a) <= dag.energy_mj(b) + 1e-12

    # Strict submodularity on shared PPG front-end + ppg_filter_sos + ppg_sqi_peaks + ppg_hrv_buf5m
    empty = np.zeros(dag.n_features, dtype=bool)
    f1 = dag.name_to_idx["ppg_vlf_5m"]
    f2 = dag.name_to_idx["ppg_lf_5m"]
    a_with_f1 = empty.copy()
    a_with_f1[f1] = True
    a_with_f2 = empty.copy()
    a_with_f2[f2] = True
    a_with_both = a_with_f1 | a_with_f2

    marg_first = dag.energy_mj(a_with_f2) - dag.energy_mj(empty)
    marg_second = dag.energy_mj(a_with_both) - dag.energy_mj(a_with_f1)
    assert marg_second < marg_first
    # Zero double-counting: shared optical + DSP paid exactly once
    bd_both = dag.evaluate(a_with_both)
    bd_f1 = dag.evaluate(a_with_f1)
    assert math.isclose(bd_both.optical_ppg_led_afe_mj, bd_f1.optical_ppg_led_afe_mj, rel_tol=1e-12)
    assert math.isclose(bd_both.shared_dsp_mj, bd_f1.shared_dsp_mj, rel_tol=1e-12)


def test_additive_baseline_matches_endpoints(
    dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile],
) -> None:
    dag, _, _ = dag_and_profiles
    add = AdditiveEnergyModel(dag)
    assert math.isclose(add.energy_mj(np.zeros(dag.n_features, dtype=bool)), dag.idle_mj, rel_tol=1e-12)
    assert math.isclose(add.energy_mj(np.ones(dag.n_features, dtype=bool)), dag.e_full_mj, rel_tol=1e-12)


def test_mcu_constraints_and_violations(
    dag_and_profiles: tuple[EnergyDAG, MCUProfile, MCUProfile],
) -> None:
    dag, nrf, apollo = dag_and_profiles
    full = np.ones(dag.n_features, dtype=bool)
    res_nrf = check_mcu_constraints(full, dag, nrf)
    res_apollo = check_mcu_constraints(full, dag, apollo)

    assert res_nrf.is_feasible
    assert res_apollo.is_feasible
    assert res_nrf.violation_vector == (0.0, 0.0, 0.0)
    assert res_apollo.violation_vector == (0.0, 0.0, 0.0)
    assert res_apollo.latency_ms < res_nrf.latency_ms  # 96 MHz vs 64 MHz

    # Force SRAM, Flash, and latency violations
    bad = check_mcu_constraints(
        full,
        dag,
        nrf,
        extra_sram_bytes=300 * 1024,
        extra_flash_bytes=1024 * 1024,
        extra_latency_ms=600.0,
    )
    assert not bad.is_feasible
    assert bad.g_sram > 0.0
    assert bad.g_flash > 0.0
    assert bad.g_latency > 0.0
    assert bad.total_violation == pytest.approx(bad.g_sram + bad.g_flash + bad.g_latency)


def test_progress_heartbeat_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    enable_live_console()
    with ProgressHeartbeat(total=5, desc="TestHB", every_sec=60.0, every_n=2, disable_tqdm=True) as hb:
        for i in range(5):
            hb.update(1, extra_kv=f"i={i}")
    captured = capsys.readouterr().out
    assert "TestHB" in captured
    assert "5/5 (100.0%)" in captured
