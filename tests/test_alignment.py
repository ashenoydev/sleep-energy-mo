"""Unit tests for DREAMT alignment, contiguous P-stripping, label maps, and signal health."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.audit.dreamt_audit import (
    audit_single_subject,
    compute_psg_reference_metrics,
    discover_dreamt_files,
    parse_participant_info,
    run_audit,
    strip_leading_preparation_epochs,
)
from src.audit.label_maps import (
    PRIMARY_4CLASS_MAP,
    SECONDARY_3CLASS_MAP,
    SECONDARY_5CLASS_MAP,
    map_stage_token,
    map_stages,
    normalize_stage_token,
)
from tests.fixtures.synthetic_sleep import write_synthetic_dreamt_dataset


def test_label_maps_and_reject_preparation() -> None:
    assert PRIMARY_4CLASS_MAP == {"W": 0, "N1": 1, "N2": 1, "N3": 2, "R": 3}
    assert SECONDARY_3CLASS_MAP == {"W": 0, "N1": 1, "N2": 1, "N3": 1, "R": 2}
    assert SECONDARY_5CLASS_MAP == {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}

    stages = ["W", "N1", "N2", "N3", "R"]
    assert map_stages(stages, "primary_4class").tolist() == [0, 1, 1, 2, 3]
    assert map_stages(stages, "secondary_3class").tolist() == [0, 1, 1, 1, 2]
    assert map_stages(stages, "secondary_5class").tolist() == [0, 1, 2, 3, 4]

    # Never map P, Missing, NaN, or unknown tokens to Wake or any class.
    for bad in ("P", "p", "Missing", float("nan"), None, "", "UNKNOWN"):
        with pytest.raises(ValueError):
            map_stage_token(bad, "primary_4class")

    assert normalize_stage_token("P") == "P"
    assert normalize_stage_token(float("nan")) == "Missing"
    assert normalize_stage_token("W") == "W"


def test_contiguous_leading_p_stripping_preserves_nocturnal_wake() -> None:
    seq = ["P", "Missing", "P", "W", "N1", "N2", "P", "W", "N3", "R"]
    start_idx, counts = strip_leading_preparation_epochs(seq)
    assert start_idx == 3
    assert counts["leading_p_epochs_dropped"] == 2
    assert counts["leading_missing_epochs_dropped"] == 1
    assert seq[start_idx] == "W"

    psg = compute_psg_reference_metrics(["W", "N1", "N2", "W", "N3", "R"], epoch_sec=30)
    assert psg["n_valid_epochs"] == 6
    assert psg["n_sleep_epochs"] == 4
    assert psg["tib_min"] == pytest.approx(3.0)
    assert psg["tst_min"] == pytest.approx(2.0)
    assert psg["sol_min"] == pytest.approx(0.5)
    assert psg["waso_min"] == pytest.approx(0.5)
    assert psg["has_n3"] is True


def test_synthetic_alignment_demographics_and_no_silent_imputation(tmp_path: Path) -> None:
    ds_root = tmp_path / "dreamt"
    write_synthetic_dreamt_dataset(ds_root, subject_ids=("S001", "S002"), duration_sec=180, seed=42)

    # Inject real NaN values into S001 BVP during a valid (non-P) epoch to verify no silent zero-fill.
    s1_path = ds_root / "data_64Hz" / "S001_whole_df.csv"
    s1_df = pd.read_csv(s1_path)
    # 180 s = 6 epochs of 30 s (1920 samples each): P, W, N1, N2, N3, R
    s1_df.loc[1920:2019, "BVP"] = float("nan")
    s1_df.to_csv(s1_path, index=False)

    data_dir, files = discover_dreamt_files(ds_root)
    assert data_dir == ds_root / "data_64Hz"
    assert len(files) == 2

    rec = audit_single_subject(str(s1_path), fs_hz=64, epoch_sec=30)
    assert rec["samples_per_epoch"] == 1920
    assert rec["n_total_epochs"] == 6
    assert rec["remainder_samples"] == 0
    assert rec["leading_p_epochs_dropped"] == 1
    assert rec["n_valid_epochs"] == 5
    assert rec["stage_W"] == 1
    assert rec["stage_N1"] == 1
    assert rec["stage_N2"] == 1
    assert rec["stage_N3"] == 1
    assert rec["stage_R"] == 1
    assert rec["any_missing_signal"] is True
    # 100 NaNs across 5 * 1920 = 9600 valid samples => 1.0417%
    assert rec["BVP_missing_pct"] == pytest.approx(100.0 * 100.0 / 9600.0, abs=1e-3)
    assert rec["BVP_zero_pct"] < 1.0

    # Parse participant_info.csv and verify missing optional clinical columns are logged transparently.
    demo_df, demo_audit = parse_participant_info(ds_root)
    assert set(demo_df["subject_id"]) == {"S001", "S002"}
    assert "oahi" in demo_audit["missing_expected_columns"]
    assert "sleep_disorders" in demo_audit["missing_expected_columns"]
    assert math.isfinite(float(demo_df.loc[0, "ahi"]))

    out_dir = tmp_path / "out"
    scratch_dir = tmp_path / "scratch"
    summary, inv = run_audit(
        dreamt_dir=ds_root,
        output_dir=out_dir,
        scratch_dir=scratch_dir,
        cfg={
            "dataset": "dreamt_v2_2_0",
            "fs_hz": 64,
            "epoch_sec": 30,
            "samples_per_epoch": 1920,
            "max_workers": 2,
            "flagged_subjects_to_audit": ["S027", "S048", "S077"],
        },
        smoke_test=True,
    )
    assert summary["n_subjects"] == 2
    assert summary["total_valid_epochs"] == 10
    assert summary["total_leading_p_epochs_dropped"] == 2
    assert summary["no_silent_imputation"] is True
    assert summary["map_preparation_to_wake"] is False
    assert summary["total_mixed_epochs"] == 0
    assert (out_dir / "audit" / "dreamt_audit_summary.json").is_file()
    assert (out_dir / "audit" / "dreamt_subject_inventory.csv").is_file()
    assert len(inv) == 2


def test_phase_offset_alignment_eliminates_mixed_epochs(tmp_path: Path) -> None:
    ds_root = tmp_path / "dreamt_offset"
    offset = 704  # Matches real DREAMT S004 phase offset.
    write_synthetic_dreamt_dataset(
        ds_root,
        subject_ids=("S004",),
        duration_sec=180,
        seed=42,
        leading_p_offset_samples=offset,
    )
    csv_path = ds_root / "data_64Hz" / "S004_whole_df.csv"
    rec = audit_single_subject(str(csv_path), fs_hz=64, epoch_sec=30)

    # First epoch is 1920 'P' + 704 leading remainder 'P' => first_non_p_sample == 2624.
    assert rec["first_non_p_sample"] == 1920 + offset
    assert rec["psg_epoch_offset_samples"] == offset
    assert rec["leading_remainder_samples"] == offset
    assert rec["trailing_remainder_samples"] == 0
    assert rec["n_unique_transition_mods"] == 1
    assert rec["n_mixed_epochs"] == 0
    assert rec["n_total_epochs"] == 6
    assert rec["leading_p_epochs_dropped"] == 1
    assert rec["n_valid_epochs"] == 5
    assert rec["stage_W"] == 1
    assert rec["stage_N1"] == 1
    assert rec["stage_N2"] == 1
    assert rec["stage_N3"] == 1
    assert rec["stage_R"] == 1
