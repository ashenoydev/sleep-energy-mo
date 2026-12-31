"""Unit tests for v2.4 embedded memory/latency audit, causal decimation & PPK2 ingestion."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.energy.c_export import (
    compute_latency_breakdown,
    compute_streaming_sram_breakdown,
    compute_tree_depth_stats,
    parse_stack_usage_file,
    parse_stack_usage_summary,
)
from src.energy.dag import MCUProfile
from src.energy.sampling_sweep import causal_decimate_bvp, compute_battery_projections


def _load_import_ppk2():
    p = Path(__file__).resolve().parents[1] / "scripts" / "import_ppk2.py"
    spec = importlib.util.spec_from_file_location("import_ppk2", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules["import_ppk2"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stack_usage_parsing_and_call_chain(tmp_path: Path) -> None:
    su_t0 = tmp_path / "tier0.su"
    su_t0.write_text(
        "\n".join([
            "tier0_soa_int16.c:10:6:tier0_soa_int16_quantize_features\t24\tstatic",
            "tier0_soa_int16.c:25:14:tier0_soa_int16_eval_tree_q\t32\tstatic",
            "tier0_soa_int16.c:45:6:tier0_soa_int16_predict_raw_q\t16\tstatic",
            "tier0_soa_int16.c:60:6:tier0_soa_int16_predict_proba\t96\tstatic",
        ]),
        encoding="utf-8",
    )
    su_t2 = tmp_path / "tier2.su"
    su_t2.write_text(
        "\n".join([
            "tier2_soa_int16.c:10:6:tier2_soa_int16_quantize_features\t32\tstatic",
            "tier2_soa_int16.c:25:14:tier2_soa_int16_eval_tree_q\t40\tstatic",
            "tier2_soa_int16.c:45:6:tier2_soa_int16_predict_raw_q\t24\tstatic",
            "tier2_soa_int16.c:60:6:tier2_soa_int16_predict_proba\t112\tstatic",
        ]),
        encoding="utf-8",
    )
    su_rt = tmp_path / "rt.su"
    su_rt.write_text(
        "\n".join([
            "cascade_2tier_runtime.c:20:6:cascade_2tier_hmm_update\t48\tstatic",
            "cascade_2tier_runtime.c:55:5:cascade_2tier_step\t64\tstatic",
        ]),
        encoding="utf-8",
    )

    entries = parse_stack_usage_file(su_t0)
    assert len(entries) == 4
    assert entries[3]["bytes"] == 96

    agg = parse_stack_usage_summary([su_t0, su_t2, su_rt])
    assert agg["tier0_call_chain_bytes"] == 96 + max(24, 16 + 32)  # 144
    assert agg["tier2_call_chain_bytes"] == 112 + max(32, 24 + 40)  # 176
    assert agg["worst_case_call_chain_bytes"] == 64 + 176  # 240

    sram = compute_streaming_sram_breakdown(
        static_data_bss_bytes=0,
        stack_worst_case_bytes=agg["worst_case_call_chain_bytes"],
    )
    assert sram["total_runtime_sram_bytes"] > sram["stack_worst_case_bytes"]
    assert sram["ring_buffers"]["acc_30s_64hz_int16_bytes"] == 3 * 1920 * 2
    assert sram["ring_buffers"]["bvp_30s_64hz_fp32_bytes"] == 1920 * 4
    assert sram["utilization"]["nrf52840_256kb_pass"] is True
    assert sram["utilization"]["apollo4_1mb_pass"] is True


def test_tree_depth_stats_and_worst_case_latency() -> None:
    dump = {
        "tree_info": [
            {
                "tree_structure": {
                    "split_feature": 0,
                    "left_child": {"leaf_value": 1.0},  # depth 1
                    "right_child": {
                        "split_feature": 1,
                        "left_child": {"leaf_value": 2.0},  # depth 2
                        "right_child": {
                            "split_feature": 2,
                            "left_child": {"leaf_value": 3.0},  # depth 3
                            "right_child": {"leaf_value": 4.0},  # depth 3
                        },
                    },
                }
            },
            {"tree_structure": {"leaf_value": 0.5}},  # depth 0
        ]
    }
    stats = compute_tree_depth_stats(dump)
    assert stats["n_trees"] == 2
    assert stats["max_depth_global"] == 3
    assert stats["sum_max_depths"] == 3
    assert np.isclose(stats["sum_mean_depths"], 2.25)

    root = Path(__file__).resolve().parents[1]
    import yaml
    energy_cfg = yaml.safe_load((root / "configs" / "energy.yaml").read_text(encoding="utf-8"))
    nrf = MCUProfile.from_yaml(root / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo = MCUProfile.from_yaml(root / "configs" / "mcu_profiles" / "apollo4.yaml")

    lat = compute_latency_breakdown(
        {"tier0": stats, "tier2": stats},
        energy_cfg=energy_cfg,
        profiles=(nrf, apollo),
    )
    assert lat["nrf52840"]["tier0_only"]["worst_case_latency_ms"] >= lat["nrf52840"]["tier0_only"]["mean_latency_ms"]
    assert lat["nrf52840"]["tier2_active"]["worst_case_latency_ms"] > lat["apollo4"]["tier2_active"]["worst_case_latency_ms"]


def test_causal_bvp_decimation_zero_future_leakage() -> None:
    rng = np.random.default_rng(7)
    n = 64 * 60  # 60 s @ 64 Hz
    x1 = rng.normal(size=n)
    x2 = x1.copy()
    cut = 64 * 30  # perturb strictly AFTER 30 s
    x2[cut:] += 100.0 * rng.normal(size=n - cut)

    for fs_out in (32.0, 25.0):
        y1, eff_fs = causal_decimate_bvp(x1, fs_in=64.0, fs_out=fs_out)
        y2, eff_fs2 = causal_decimate_bvp(x2, fs_in=64.0, fs_out=fs_out)
        assert eff_fs == eff_fs2 == fs_out
        ratio = 64.0 / fs_out
        # Every output sample whose source timestamp index floor(k * ratio) < cut MUST match identically
        k_safe = int(np.floor((cut - 1) / ratio))
        assert k_safe > 100
        np.testing.assert_allclose(y1[:k_safe], y2[:k_safe], atol=1e-12, rtol=0.0)


def test_battery_projections_cover_watch_and_ring() -> None:
    rows = compute_battery_projections(rates_hz=(64, 32, 25))
    df = pd.DataFrame(rows)
    assert set(df["ppg_rate_hz"].unique()) == {64, 32, 25}
    assert set(df["battery_mah"].unique()) == {150, 50}
    assert set(df["system_floor_uw"].unique()) == {0, 50, 100}
    # Lower PPG rate should strictly reduce per-epoch energy at fixed duty cycle
    e64 = df[(df["ppg_rate_hz"] == 64) & (df["mode"] == "A11b_v2_dwell")]["total_mj_per_ep"].iloc[0]
    e32 = df[(df["ppg_rate_hz"] == 32) & (df["mode"] == "A11b_v2_dwell")]["total_mj_per_ep"].iloc[0]
    e25 = df[(df["ppg_rate_hz"] == 25) & (df["mode"] == "A11b_v2_dwell")]["total_mj_per_ep"].iloc[0]
    assert e64 > e32 > e25


def test_synthetic_ppk2_csv_ingestion(tmp_path: Path) -> None:
    ppk2 = _load_import_ppk2()
    # 1) Empty dir -> PPK2 PENDING
    empty = tmp_path / "empty_traces"
    empty.mkdir()
    pending = ppk2.load_or_pending_ppk2(empty)
    assert "PPK2 PENDING" in pending["status"]
    assert pending["n_traces_found"] == 0

    # 2) Two synthetic runs -> mean ± SD across repeats
    traces = tmp_path / "traces"
    traces.mkdir()
    for run_idx, base_ua in enumerate((1000.0, 1200.0), start=1):
        df = pd.DataFrame({
            "timestamp_ms": [0.0, 1000.0, 2000.0, 3000.0],
            "current_ua": [base_ua, base_ua, base_ua + 500.0, base_ua + 500.0],
            "voltage_v": [3.0, 3.0, 3.0, 3.0],
            "marker": ["tier0", "tier0", "tier2_steady", "tier2_steady"],
            "mode": ["v21_dynamic"] * 4,
        })
        df.to_csv(traces / f"v21_dynamic_run{run_idx}.csv", index=False)

    res = ppk2.load_or_pending_ppk2(traces, output_json=tmp_path / "ppk2_out.json")
    assert res["status"] == "MEASURED_PPK2_TRACES_INGESTED"
    assert res["n_traces_parsed"] == 2
    m = res["modes"]["v21_dynamic"]
    assert m["n_runs"] == 2
    assert m["sd_mj_per_epoch"] > 0.0
    assert "tier0" in m["by_marker"] and "tier2_steady" in m["by_marker"]
    assert (tmp_path / "ppk2_out.json").is_file()
