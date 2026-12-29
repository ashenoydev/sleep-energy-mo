"""Strict causality tests for Phase 2 feature extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.extract_dreamt import extract_features_from_dataframe
from src.features.registry import DROPPED_COLLINEAR_FEATURES, all_feature_names


def _make_synthetic_recording(
    *,
    n_valid_epochs: int = 120,
    n_lead_p_epochs: int = 10,
    offset_samples: int = 704,
    fs_hz: int = 64,
    epoch_sec: int = 30,
    seed: int = 123,
) -> tuple[pd.DataFrame, int]:
    """Generate a synthetic DREAMT-format 64 Hz recording with non-zero PSG phase offset.

    Returns (df, cutoff_sample_after_ep50) where epoch 50 is the 51st valid epoch (0-indexed).
    """
    rng = np.random.default_rng(seed)
    spe = fs_hz * epoch_sec
    n_total_epochs = n_lead_p_epochs + n_valid_epochs
    n_rows = offset_samples + n_total_epochs * spe + 37  # include trailing remainder

    t = np.arange(n_rows, dtype=np.float64) / fs_hz

    # Realistic continuous physiological signals
    # BVP: ~1.1 Hz cardiac wave with slow HR modulation + mild noise
    bvp = (
        1.5 * np.sin(2.0 * np.pi * (1.1 + 0.08 * np.sin(2.0 * np.pi * t / 180.0)) * t)
        + 0.35 * np.sin(4.0 * np.pi * 1.1 * t)
        + 0.03 * rng.standard_normal(n_rows)
    )
    # ACC (1/64 g units): near 1g gravity + gentle movement
    acc_x = 12.0 + 3.0 * np.sin(2.0 * np.pi * 0.25 * t) + 0.5 * rng.standard_normal(n_rows)
    acc_y = 8.0 + 2.0 * np.cos(2.0 * np.pi * 0.15 * t) + 0.5 * rng.standard_normal(n_rows)
    acc_z = 62.0 + 1.5 * np.sin(2.0 * np.pi * 0.4 * t) + 0.5 * rng.standard_normal(n_rows)
    # EDA (uS): slow tonic drift + occasional phasic bumps
    eda = 2.0 + 0.0005 * t + 0.05 * np.maximum(0.0, np.sin(2.0 * np.pi * t / 90.0))
    # TEMP (deg C): slow drift
    temp = 33.5 + 0.0002 * t + 0.01 * rng.standard_normal(n_rows)

    stages = np.full(n_rows, "P", dtype=object)
    stage_cycle = ["W", "N1", "N2", "N3", "R"]
    for ep in range(n_valid_epochs):
        s0 = offset_samples + (n_lead_p_epochs + ep) * spe
        s1 = s0 + spe
        stages[s0:s1] = stage_cycle[(ep // 12) % len(stage_cycle)]
    # Trailing remainder gets last stage
    stages[offset_samples + n_total_epochs * spe :] = "W"

    df = pd.DataFrame(
        {
            "BVP": bvp,
            "ACC_X": acc_x,
            "ACC_Y": acc_y,
            "ACC_Z": acc_z,
            "EDA": eda,
            "TEMP": temp,
            "Sleep_Stage": stages,
        }
    )
    # Exact end sample (exclusive) of valid epoch t=50
    cutoff_sample = offset_samples + (n_lead_p_epochs + 51) * spe
    return df, cutoff_sample


def test_causal_features_invariant_to_future_perturbation() -> None:
    """Perturbing all raw samples strictly after valid epoch t=50 must not alter epochs 0..50."""
    df_orig, cutoff = _make_synthetic_recording(
        n_valid_epochs=120,
        n_lead_p_epochs=10,
        offset_samples=704,
        seed=42,
    )
    df_pert = df_orig.copy()
    rng = np.random.default_rng(999)
    n_tail = len(df_pert) - cutoff
    assert n_tail > 0
    for col in ("BVP", "ACC_X", "ACC_Y", "ACC_Z", "EDA", "TEMP"):
        df_pert.loc[cutoff:, col] = df_pert.loc[cutoff:, col].to_numpy() + 50.0 * rng.standard_normal(
            n_tail
        ) + 25.0

    feat_orig, _ = extract_features_from_dataframe(
        df_orig,
        subject_id="SYN01",
        psg_epoch_offset_samples=704,
        non_causal_ablation=False,
        expected_valid_epochs=120,
    )
    feat_pert, _ = extract_features_from_dataframe(
        df_pert,
        subject_id="SYN01",
        psg_epoch_offset_samples=704,
        non_causal_ablation=False,
        expected_valid_epochs=120,
    )

    feat_cols = all_feature_names(include_time=True)
    for col in feat_cols:
        a = feat_orig[col].to_numpy(dtype=np.float64)[:51]
        b = feat_pert[col].to_numpy(dtype=np.float64)[:51]
        assert np.allclose(a, b, atol=1e-12, rtol=0.0, equal_nan=True), (
            f"Causality violation in feature '{col}': max abs diff = "
            f"{np.nanmax(np.abs(a - b)) if np.any(np.isfinite(a - b)) else 'nan-mismatch'}"
        )


def test_non_causal_ablation_leaks_future() -> None:
    """Sanity check: non-causal ablation (sosfiltfilt + whole-night z) SHOULD change epochs 0..50."""
    df_orig, cutoff = _make_synthetic_recording(
        n_valid_epochs=120,
        n_lead_p_epochs=10,
        offset_samples=704,
        seed=42,
    )
    df_pert = df_orig.copy()
    df_pert.loc[cutoff:, "TEMP"] = df_pert.loc[cutoff:, "TEMP"].to_numpy() + 5.0
    df_pert.loc[cutoff:, "BVP"] = df_pert.loc[cutoff:, "BVP"].to_numpy() + 10.0

    feat_orig, _ = extract_features_from_dataframe(
        df_orig,
        subject_id="SYN01",
        psg_epoch_offset_samples=704,
        non_causal_ablation=True,
        expected_valid_epochs=120,
    )
    feat_pert, _ = extract_features_from_dataframe(
        df_pert,
        subject_id="SYN01",
        psg_epoch_offset_samples=704,
        non_causal_ablation=True,
        expected_valid_epochs=120,
    )

    a = feat_orig["temp_mean_exp_z"].to_numpy(dtype=np.float64)[:51]
    b = feat_pert["temp_mean_exp_z"].to_numpy(dtype=np.float64)[:51]
    assert not np.allclose(a, b, atol=1e-6, equal_nan=True)


def test_collinear_duplicates_dropped_from_registry() -> None:
    """Ensure Stage-1 collinear duplicates are not registered."""
    names = set(all_feature_names(include_time=True))
    for dropped in DROPPED_COLLINEAR_FEATURES:
        assert dropped not in names, f"Collinear feature {dropped} should be excluded."
