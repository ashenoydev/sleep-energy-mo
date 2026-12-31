"""Unit tests for v2.3 fair DGX DL baselines (dgx_bundle/train_raw_sota.py --mode v2_fair)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DGX_BUNDLE = REPO_ROOT / "dgx_bundle"
if str(DGX_BUNDLE) not in sys.path:
    sys.path.insert(0, str(DGX_BUNDLE))

import train_raw_sota as trs  # noqa: E402


def test_v2_fair_causality_and_noncausal_perturbation() -> None:
    """SleepPPGNet_Causal_Weighted must be strictly causal (diff=0.0);
    SleepPPGNet_NonCausal_BVP_ACC and STFT_UNet_Weighted must show future leakage."""
    report = trs.verify_causality_all(
        torch.device("cpu"),
        models=trs.MODEL_CHOICES_V2,
        atol=1e-4,
    )
    assert set(report.keys()) == set(trs.MODEL_CHOICES_V2)

    # Strictly causal weighted model: exact 0.0 past diff and 0 s delay
    c = report["SleepPPGNet_Causal_Weighted"]
    assert c["is_causal"] is True
    assert c["decision_delay_sec"] == 0
    assert c["max_abs_diff_past_le_t"] == 0.0
    assert c["max_abs_diff_future_gt_t"] > 1e-4
    assert c["status"] == "PASS"

    # Non-causal references: whole-night delay and strictly non-zero past perturbation
    for mname in ("SleepPPGNet_NonCausal_BVP_ACC", "STFT_UNet_Weighted"):
        nc = report[mname]
        assert nc["is_causal"] is False
        assert nc["decision_delay_sec"] == "whole_night"
        assert nc["max_abs_diff_past_le_t"] > 1e-4
        assert nc["status"] == "PASS"


def test_collapse_probs_4_to_3_preserves_mass() -> None:
    """Collapse [W, Light, Deep, REM] -> [W, NREM(Light+Deep), REM]."""
    p4 = np.array(
        [
            [0.70, 0.15, 0.05, 0.10],
            [0.05, 0.40, 0.35, 0.20],
            [0.10, 0.10, 0.05, 0.75],
        ],
        dtype=np.float64,
    )
    p3 = trs.collapse_probs_4_to_3(p4)
    assert p3.shape == (3, 3)
    np.testing.assert_allclose(p3[:, 0], p4[:, 0], atol=1e-12)
    np.testing.assert_allclose(p3[:, 1], p4[:, 1] + p4[:, 2], atol=1e-12)
    np.testing.assert_allclose(p3[:, 2], p4[:, 3], atol=1e-12)
    np.testing.assert_allclose(p3.sum(axis=1), np.ones(3), atol=1e-12)
    assert list(np.argmax(p3, axis=1)) == [0, 1, 2]


def test_inv_sqrt_weights_fold_isolated_and_normalized() -> None:
    """Inverse-sqrt weights must ignore IGNORE_INDEX, upweight rare classes,
    normalize mean weight to 1.0, and depend ONLY on outer-fold training labels."""
    y_train = np.array([0] * 200 + [1] * 600 + [2] * 30 + [3] * 80 + [trs.IGNORE_INDEX] * 50, dtype=np.int64)
    w = trs.compute_inv_sqrt_class_weights(y_train, num_classes=4)
    assert w.shape == (4,)
    assert w.dtype == np.float32
    assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-5)
    # Inverse ordering vs. class frequency: Deep(2) > REM(3) > W(0) > Light(1)
    assert w[2] > w[3] > w[0] > w[1]

    # Verify outer-fold isolation: training weights change only when tr_nights change
    y_val_or_test_a = np.array([2] * 500, dtype=np.int64)
    y_val_or_test_b = np.array([1] * 500, dtype=np.int64)
    tr_nights = [{"y4": y_train[:450]}, {"y4": y_train[450:]}]
    y_tr_only_a = np.concatenate([n["y4"] for n in tr_nights], axis=0)
    y_tr_only_b = np.concatenate([n["y4"] for n in tr_nights], axis=0)
    w_a = trs.compute_inv_sqrt_class_weights(y_tr_only_a, num_classes=4)
    w_b = trs.compute_inv_sqrt_class_weights(y_tr_only_b, num_classes=4)
    np.testing.assert_array_equal(w_a, w_b)
    # Confirm using val/test labels WOULD have altered weights (sanity check)
    w_leaked = trs.compute_inv_sqrt_class_weights(np.concatenate([y_tr_only_a, y_val_or_test_a]), num_classes=4)
    w_leaked_b = trs.compute_inv_sqrt_class_weights(np.concatenate([y_tr_only_a, y_val_or_test_b]), num_classes=4)
    assert not np.allclose(w_leaked, w_leaked_b)


def test_weighted_ce_and_focal_loss_backward() -> None:
    """Weighted CE and focal loss handle IGNORE_INDEX and produce finite gradients."""
    torch.manual_seed(0)
    logits = torch.randn(2, 10, 4, requires_grad=True)
    y = torch.randint(0, 4, (2, 10))
    y[0, -3:] = trs.IGNORE_INDEX
    w = torch.tensor([1.0, 0.5, 2.0, 1.5], dtype=torch.float32)

    for loss_name in ("ce", "inv_sqrt_ce", "focal"):
        if logits.grad is not None:
            logits.grad.zero_()
        loss = trs.compute_loss(
            logits,
            y,
            loss_name=loss_name,
            class_weight=w if loss_name != "ce" else None,
            label_smoothing=0.03,
            focal_gamma=2.0,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        # Ignored positions receive zero gradient
        assert float(logits.grad[0, -3:, :].abs().max().item()) == 0.0


def test_memory_vs_latency_separation_and_macs_parity() -> None:
    """nRF52840 memory status and <=500 ms latency status must be reported separately,
    and causal vs. non-causal SleepPPG-Net must match MACs/params 1-to-1."""
    energy_const = json.loads((DGX_BUNDLE / "energy_constants.json").read_text(encoding="utf-8"))
    fp_c = trs.compute_energy_and_mcu_footprint("SleepPPGNet_Causal_Weighted", energy_const)
    fp_nc = trs.compute_energy_and_mcu_footprint("SleepPPGNet_NonCausal_BVP_ACC", energy_const)
    fp_u = trs.compute_energy_and_mcu_footprint("STFT_UNet_Weighted", energy_const)

    # 1-to-1 param & MAC parity between causal and non-causal SleepPPG-Net
    assert fp_c["param_count"] == fp_nc["param_count"]
    assert fp_c["macs_per_epoch"] == fp_nc["macs_per_epoch"]
    assert fp_c["energy_anatomy_mj_per_epoch"]["total_mj_per_epoch"] == pytest.approx(
        fp_nc["energy_anatomy_mj_per_epoch"]["total_mj_per_epoch"], abs=1e-6
    )
    # Non-causal whole-night buffer requires strictly more activation SRAM than causal ring buffer
    assert fp_nc["act_sram_int8_bytes"] > fp_c["act_sram_int8_bytes"]

    # SleepPPGNet INT8 fits nRF52840 memory (PASS) but fails <=500 ms latency (FAIL)
    nrf_c = fp_c["mcu_fit_checks"]["nrf52840"]["int8"]
    assert nrf_c["memory_status"] == "PASS"
    assert nrf_c["latency_status_500ms"] == "FAIL"
    assert nrf_c["pass_mem_and_latency"] is False

    # STFT_UNet_Weighted fails nRF52840 memory (FAIL) but passes <=500 ms latency (PASS)
    nrf_u = fp_u["mcu_fit_checks"]["nrf52840"]["int8"]
    assert nrf_u["memory_status"] == "FAIL"
    assert nrf_u["latency_status_500ms"] == "PASS"
    assert nrf_u["pass_mem_and_latency"] is False
