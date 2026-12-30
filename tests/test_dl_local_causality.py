"""Causality, zero-leakage preprocessing, and MCU footprint tests for Phase 5A."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.energy.dag import EnergyDAG, MCUProfile, load_yaml_file
from src.models.dl_feature_seq import (
    CNNBiGRU,
    Causal1DTCN,
    FoldFeatureScaler,
    estimate_mcu_footprint_and_energy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_causal_1d_tcn_is_strictly_causal() -> None:
    """Perturbing epochs t+1..T produces zero change at epochs <= t (atol=1e-5)."""
    torch.manual_seed(0)
    model = Causal1DTCN(in_dim=154, num_classes=4, hidden_dim=48, num_layers=4, kernel_size=3, dropout=0.25)
    model.eval()

    x = torch.randn(2, 120, 154)
    with torch.no_grad():
        base_out = model(x)

    for cut_t in (0, 15, 60, 100, 118):
        x_pert = x.clone()
        x_pert[:, cut_t + 1 :, :] += 100.0 * torch.randn_like(x_pert[:, cut_t + 1 :, :])
        with torch.no_grad():
            pert_out = model(x_pert)
        max_diff = float((pert_out[:, : cut_t + 1, :] - base_out[:, : cut_t + 1, :]).abs().max().item())
        assert max_diff <= 1e-5, f"Future leak detected in Causal1DTCN at t={cut_t}: max_diff={max_diff}"

    assert model.decision_delay_sec == 0
    assert model.is_causal is True


def test_cnn_bigru_is_non_causal() -> None:
    """Perturbing future epochs MUST change earlier outputs in bidirectional CNNBiGRU."""
    torch.manual_seed(0)
    model = CNNBiGRU(in_dim=154, num_classes=4, hidden_dim=48, gru_hidden=32, gru_layers=2, kernel_size=5, dropout=0.25)
    model.eval()

    x = torch.randn(2, 80, 154)
    lengths = torch.tensor([80, 60], dtype=torch.long)
    with torch.no_grad():
        base_out = model(x, lengths=lengths)

    x_pert = x.clone()
    x_pert[:, 40:, :] += 50.0 * torch.randn_like(x_pert[:, 40:, :])
    with torch.no_grad():
        pert_out = model(x_pert, lengths=lengths)

    max_diff_early = float((pert_out[:, :30, :] - base_out[:, :30, :]).abs().max().item())
    assert max_diff_early > 1e-3, f"Expected CNNBiGRU to be non-causal, got early diff={max_diff_early}"
    assert model.decision_delay_sec == "whole_night"
    assert model.is_causal is False


def test_fold_feature_scaler_nan_and_mask() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.normal(loc=5.0, scale=2.0, size=(100, 10)).astype(np.float32)
    X_tr[0:5, 2] = np.nan
    X_te = rng.normal(loc=5.0, scale=2.0, size=(10, 10)).astype(np.float32)
    X_te[3, 4] = np.nan
    X_te[7, 4] = np.inf

    scaler = FoldFeatureScaler().fit(X_tr)
    out = scaler.transform(X_te)
    assert out.shape == (10, 20)
    assert np.all(np.isfinite(out))
    # Binary missingness mask in second half
    mask = out[:, 10:]
    assert mask[3, 4] == pytest.approx(1.0)
    assert mask[7, 4] == pytest.approx(1.0)
    assert mask[0, 4] == pytest.approx(0.0)


def test_mcu_footprint_and_energy_anatomy() -> None:
    energy_cfg = load_yaml_file(REPO_ROOT / "configs" / "energy.yaml")
    nrf = MCUProfile.from_yaml(REPO_ROOT / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo = MCUProfile.from_yaml(REPO_ROOT / "configs" / "mcu_profiles" / "apollo4.yaml")
    dag = EnergyDAG(energy_cfg, nrf)
    profiles = {"nrf52840": nrf, "apollo4": apollo}

    tcn = Causal1DTCN(in_dim=154, num_classes=4, hidden_dim=96)
    gru = CNNBiGRU(in_dim=154, num_classes=4, hidden_dim=96)

    fp_tcn = estimate_mcu_footprint_and_energy(tcn, dag, profiles)
    fp_gru = estimate_mcu_footprint_and_energy(gru, dag, profiles)

    assert fp_tcn["param_count"] > 0 and fp_tcn["macs_per_epoch"] > 0
    assert fp_gru["param_count"] > 0 and fp_gru["macs_per_epoch"] > 0
    # Whole-night BiGRU buffering uses vastly more activation SRAM than streaming causal TCN
    assert fp_gru["act_sram_fp32_bytes"] > fp_tcn["act_sram_fp32_bytes"]

    ea = fp_tcn["energy_anatomy_mj_per_epoch"]
    expected_sum = (
        ea["optical_ppg_led_afe_mj"]
        + ea["low_power_sensors_mj"]
        + ea["shared_dsp_mj"]
        + ea["marginal_features_mj"]
        + ea["classifier_inference_mj"]
        + ea["idle_mj"]
    )
    assert ea["total_mj_per_epoch"] == pytest.approx(expected_sum, abs=1e-4)
    assert set(ea["projected_battery_nights"].keys()) == {"plus_0uw", "plus_50uw", "plus_100uw"}
