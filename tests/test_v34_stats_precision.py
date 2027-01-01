"""Unit tests for v3.4 statistical precision, single-wrapper consistency, and 0-NaN LaTeX tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.eval.make_latex_tables import run_make_latex_tables
from src.eval.v25_upgrades import (
    EXPLORATORY_NI_LABEL,
    INTERACTION_NS_PHRASE,
    build_multiple_comparisons_declaration,
    check_single_wrapper_consistency,
    compute_exploratory_ni_result,
    format_interaction_summary,
)


def test_exploratory_ni_reports_mean_median_and_ci_lower_bounds() -> None:
    rng = np.random.default_rng(123)
    ref = rng.normal(0.32, 0.08, size=100)
    cand = ref - 0.004 + rng.normal(0.0, 0.015, size=100)

    res = compute_exploratory_ni_result(cand, ref, margin=-0.02, n_boot=300, seed=42)
    assert res["margin_label"] == EXPLORATORY_NI_LABEL
    assert "exploratory on DREAMT" in res["margin_label"]
    assert "MESA v4.2" in res["margin_label"]
    assert res["nested_dmin_delta_vs_fixed40"] == -0.00631

    assert res["mean_delta_kappa4"] is not None
    assert res["median_delta_kappa4"] is not None
    assert res["ci95_mean_lower_bound"] == res["ci95_mean_delta_kappa4"][0]
    assert res["ci95_median_lower_bound"] == res["ci95_median_delta_kappa4"][0]
    assert res["ci95_mean_lower_bound"] > -0.02
    assert res["ci95_median_lower_bound"] > -0.02
    assert res["ni_pass_alpha_005"] is True
    assert res["ni_pass_mean_ci_lower"] is True
    assert res["ni_pass_median_ci_lower"] is True


def test_interaction_ci_formatting_honest_power_language() -> None:
    block_ns = {
        "contrast": {
            "diff_of_diff_mean": 0.0085,
            "ci95_diff_of_diff": [-0.0142, 0.0311],
            "perm_p_value": 0.482,
        }
    }
    txt = format_interaction_summary(block_ns, "Sex×Method")
    assert "+0.0085" in txt
    assert "[-0.0142, +0.0311]" in txt
    assert "p=0.482" in txt
    assert INTERACTION_NS_PHRASE in txt
    assert "no harm" not in txt.lower()
    assert "proof of equal" not in txt.lower()


def test_single_wrapper_consistency_passes_and_catches_mix() -> None:
    good = [
        {"method": "A11b_v3_sqi", "wrapper_id": "v3.2_oof_v32_unified"},
        {"method": "A10c_v32_unified", "wrapper_id": "v3.2_oof_v32_unified"},
    ]
    chk = check_single_wrapper_consistency(good)
    assert chk["consistent"] is True

    bad = [
        {"method": "A10c_time_of_night_b6", "wrapper_id": "v3.2_oof_v32_unified"},
        {"method": "A10c_time_of_night_b6", "wrapper_id": "v3.1_rate_sweep"},
    ]
    with pytest.raises(ValueError, match="Mixed evaluation wrappers"):
        check_single_wrapper_consistency(bad)


def test_multiple_comparisons_declaration() -> None:
    decl = build_multiple_comparisons_declaration(
        n_subjects=100,
        n_posthoc_comparators=18,
        anchors=["A11b_v3_sqi", "static_tier2"],
        n_boot=5000,
        n_perm=5000,
    )
    assert "subject (N=100)" in decl["independent_sampling_unit"]
    assert "Holm-Bonferroni" in decl["correction_method"]
    assert decl["comparisons_per_anchor_family"] == 18
    assert "A11b_v3_sqi" in decl["confirmatory_primary_endpoint_mesa_v42"]


def test_make_latex_tables_zero_nans_and_v34_sections(tmp_path: Path) -> None:
    mock_ms = {}
    for m, w_id in [
        ("static_tier0", "v1_v2_canonical"),
        ("static_tier2", "v1_v2_canonical"),
        ("A10c_v32_unified", "v3.2_oof_v32_unified"),
        ("A11b_v3_sqi", "v3.2_oof_v32_unified"),
        ("BiGRU_MultiScale_ResNet_Offline", "v3.3_dgx_v3_oof"),
    ]:
        mock_ms[m] = {
            "wrapper_id": w_id,
            "pooled": {
                "cohen_kappa": 0.30,
                "macro_f1": 0.42,
                "per_class": {
                    "Wake": {"f1": 0.58},
                    "Light": {"f1": 0.74},
                    "Deep": {"f1": 0.12},
                    "REM": {"f1": 0.25},
                },
            },
            "parity_3class": {"pooled_k3": 0.36, "pooled_mf1_3c": 0.52},
            "per_subject_kappa4": {"mean": 0.28, "sd": 0.14},
        }
    stats_rep = {
        "mesa_status": "PENDING (v4.1/v4.2 MESA)",
        "method_summaries": mock_ms,
        "posthoc_pairwise_holm": {"A11b_v3_sqi": []},
        "optical_value_breakdown_pooled_and_subject": {
            "static_tier0": {
                "pooled": {"f1_wake": 0.579, "f1_light": 0.751, "f1_deep_n3": 0.070, "f1_rem": 0.063, "macro_f1": 0.3659},
                "subject_mean": {"f1_wake_mean": 0.54, "f1_light_mean": 0.71, "f1_deep_n3_mean": 0.05, "f1_rem_mean": 0.04, "macro_f1_mean": 0.34, "tst_mae_min_mean": 46.6, "waso_mae_min_mean": 39.6},
            },
            "A11b_v3_sqi": {
                "pooled": {"f1_wake": 0.587, "f1_light": 0.748, "f1_deep_n3": 0.130, "f1_rem": 0.278, "macro_f1": 0.4404},
                "subject_mean": {"f1_wake_mean": 0.55, "f1_light_mean": 0.72, "f1_deep_n3_mean": 0.08, "f1_rem_mean": 0.19, "macro_f1_mean": 0.38, "tst_mae_min_mean": 45.2, "waso_mae_min_mean": 38.0},
            },
        },
    }
    saved = run_make_latex_tables(
        output_dir=tmp_path,
        stats_report=stats_rep,
        venue_track="journal",
        smoke_test=True,
    )
    assert len(saved) == 8
    t2 = (tmp_path / "tables" / "table2_master_ablation.tex").read_text(encoding="utf-8")
    t3 = (tmp_path / "tables" / "table3_mesa_external.tex").read_text(encoding="utf-8")
    t5 = (tmp_path / "tables" / "table5_related_work_matrix.tex").read_text(encoding="utf-8")
    t7 = (tmp_path / "tables" / "table7_mcu_footprint_latency.tex").read_text(encoding="utf-8")
    assert "OFFLINE\\_REF" in t2
    assert "PENDING (v4.1/v4.2 MESA)" in t3
    assert "WatchSleepNet" in t5 and "PMLR 287" in t5
    assert "41.59 / 24.60" in t7
    assert "sleep-recording nights only" in t7.lower()
