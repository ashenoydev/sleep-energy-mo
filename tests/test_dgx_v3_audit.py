"""Unit tests for v3.3 DL sanity audit, tuned fair models, and offline reference."""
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


def _make_multistage_synthetic_batch(seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a tiny 4-class synthetic waveform batch (1, 16, 4, 1920) with distinct spectral signatures."""
    rng = np.random.default_rng(seed)
    t_len = 16
    sig_len = 1920
    t = np.linspace(0.0, 30.0, sig_len, endpoint=False, dtype=np.float32)
    x = np.zeros((1, t_len, 4, sig_len), dtype=np.float32)
    y = np.zeros((1, t_len), dtype=np.int64)
    # 4 epochs per stage with distinct frequencies & amplitudes
    freqs = {0: 12.0, 1: 4.0, 2: 1.0, 3: 7.5}
    amps = {0: 3.0, 1: 1.0, 2: 2.0, 3: 1.5}
    for i in range(t_len):
        cls = i % 4
        y[0, i] = cls
        f = freqs[cls]
        a = amps[cls]
        for ch in range(4):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            wave = a * np.sin(2.0 * np.pi * (f + 0.3 * ch) * t + phase)
            noise = rng.normal(0.0, 0.15, size=sig_len).astype(np.float32)
            x[0, i, ch, :] = wave + noise
    return torch.from_numpy(x), torch.from_numpy(y)


def test_v3_causality_and_offline_ref_perturbation() -> None:
    """SleepPPGNet_Causal_v3_Tuned must be strictly causal (diff=0.0);
    STFT_UNet_v3_Tuned and BiGRU_MultiScale_ResNet_Offline must be non-causal."""
    report = trs.verify_causality_all(
        torch.device("cpu"),
        models=trs.MODEL_CHOICES_V3,
        atol=1e-4,
    )
    assert set(report.keys()) == set(trs.MODEL_CHOICES_V3)

    c = report["SleepPPGNet_Causal_v3_Tuned"]
    assert c["is_causal"] is True
    assert c["decision_delay_sec"] == 0
    assert c["max_abs_diff_past_le_t"] == 0.0
    assert c["max_abs_diff_future_gt_t"] > 1e-4
    assert c["status"] == "PASS"

    for mname in ("STFT_UNet_v3_Tuned", "BiGRU_MultiScale_ResNet_Offline"):
        nc = report[mname]
        assert nc["is_causal"] is False
        assert nc["decision_delay_sec"] == "whole_night"
        assert nc["max_abs_diff_past_le_t"] > 1e-4
        assert nc["status"] == "PASS"


def test_inv_freq_weights_stronger_than_inv_sqrt_and_normalized() -> None:
    """Clipped inverse-frequency weights must ignore IGNORE_INDEX, mean-normalize to 1.0,
    and assign a strictly stronger Deep/Light ratio than inverse-sqrt weights."""
    y_train = np.array(
        [0] * 20144 + [1] * 48928 + [2] * 2704 + [3] * 8413 + [trs.IGNORE_INDEX] * 100,
        dtype=np.int64,
    )
    w_sqrt = trs.compute_inv_sqrt_class_weights(y_train, num_classes=4)
    w_freq = trs.compute_inv_freq_class_weights(y_train, num_classes=4, power=0.85, max_ratio=12.0)

    assert w_freq.shape == (4,)
    assert float(np.mean(w_freq)) == pytest.approx(1.0, abs=1e-5)
    assert w_freq[2] > w_freq[3] > w_freq[0] > w_freq[1]
    assert (w_freq[2] / w_freq[1]) > (w_sqrt[2] / w_sqrt[1])
    assert (w_freq[3] / w_freq[1]) > (w_sqrt[3] / w_sqrt[1])


def test_single_batch_overfit_stft_unet_and_sleepppgnet() -> None:
    """Both STFT_UNet_v3_Tuned and SleepPPGNet_Causal_v3_Tuned must overfit a single
    4-class batch to >= 0.90 Macro-F1 in <= 200 steps with non-zero gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_batch, y_batch = _make_multistage_synthetic_batch(seed=11)

    for mname in ("STFT_UNet_v3_Tuned", "SleepPPGNet_Causal_v3_Tuned"):
        res = trs.run_single_batch_overfit_test(
            mname,
            x_batch,
            y_batch,
            device=device,
            max_steps=200,
            target_macro_f1=0.90,
            lr=3e-3,
            seed=42,
        )
        assert res["status"] == "PASS", f"Overfit failed for {mname}: {res}"
        assert res["best_macro_f1"] >= 0.90
        assert res["step_reached"] is not None and res["step_reached"] <= 200
        assert res["step1_grad_norm"] > 0.0
        assert res["n_zero_grad_params"] == 0


def test_class_mapping_integrity_if_npz_present() -> None:
    """Verify exact y5->y4 mapping (W->0, N1/N2->1, N3->2, R->3) on local NPZ archive."""
    npz_path = Path("/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO/dgx_export/dreamt_raw_64hz_f16.npz")
    if not npz_path.is_file():
        pytest.skip("Local DREAMT NPZ archive not present on this host")
    with np.load(npz_path, allow_pickle=False) as z:
        y4 = z["y4"]
        y3 = z["y3"]
        y5 = z["y5"]
    expected_y4 = np.array([0, 1, 1, 2, 3], dtype=np.int8)[y5]
    expected_y3 = np.array([0, 1, 1, 1, 2], dtype=np.int8)[y5]
    np.testing.assert_array_equal(y4, expected_y4)
    np.testing.assert_array_equal(y3, expected_y3)


def test_offline_ref_role_and_mcu_fail() -> None:
    """BiGRU_MultiScale_ResNet_Offline must be flagged OFFLINE_REF and fail nRF52840 memory/latency."""
    energy_const = json.loads((DGX_BUNDLE / "energy_constants.json").read_text(encoding="utf-8"))
    fp = trs.compute_energy_and_mcu_footprint("BiGRU_MultiScale_ResNet_Offline", energy_const)
    assert fp["role"] == "OFFLINE_REF"
    assert fp["is_causal"] is False
    assert fp["decision_delay_sec"] == "whole_night"
    nrf = fp["mcu_fit_checks"]["nrf52840"]["int8"]
    assert nrf["memory_status"] == "FAIL"
    assert nrf["pass_mem_and_latency"] is False
    assert fp["macs_breakdown_per_epoch"]["gru"] > 0


def test_bigru_full_night_vram_stress_cuda() -> None:
    """1 full fwd+bwd pass of BiGRU_MultiScale_ResNet_Offline at production dims
    (bsz=16, T=1200, C=4, L=1920, bf16 AMP) must stay well under 9000 MB VRAM."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for full-night VRAM stress test")
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model, _, _ = trs.build_model("BiGRU_MultiScale_ResNet_Offline", dropout=0.20)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    x = torch.randn((16, 1200, 4, 1920), device=device, dtype=torch.float32)
    y = torch.randint(0, 4, (16, 1200), device=device, dtype=torch.long)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), y.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    torch.cuda.synchronize(device)

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    del model, optimizer, x, y, logits, loss
    torch.cuda.empty_cache()
    assert peak_mb < 9000.0, f"BiGRU full-night peak VRAM too high: {peak_mb:.1f} MB >= 9000 MB"


def test_resume_checkpoint_reproduces_identical_oof_probs(tmp_path: Path) -> None:
    """--resume helper must load saved fold .pt state_dict strictly and reproduce
    identical OOF raw & calibrated probabilities without retraining."""
    x_batch, y_batch = _make_multistage_synthetic_batch(seed=19)
    x_np = x_batch[0].numpy()
    y_np = y_batch[0].numpy()
    night = {
        "subject_id": "S_SYN",
        "x": x_np,
        "y4": y_np,
        "y3": np.array([0, 1, 1, 2], dtype=np.int64)[y_np],
        "y5": np.array([0, 2, 3, 4], dtype=np.int64)[y_np],
        "epoch_idx": np.arange(len(y_np), dtype=np.int64),
    }
    res_orig = trs.train_one_model_fold(
        "SleepPPGNet_Causal_v3_Tuned",
        0,
        1,
        [night],
        [night],
        [night],
        device=torch.device("cpu"),
        use_amp=False,
        epochs=1,
        batch_size=1,
        lr=1e-3,
        weight_decay=1e-2,
        dropout=0.0,
        label_smoothing=0.0,
        loss_name="inv_freq_focal",
        focal_gamma=2.0,
        early_stop_metric="macro_f1",
        patience=2,
        num_workers=0,
        seed=42,
    )
    ckpt_path = tmp_path / "SleepPPGNet_Causal_v3_Tuned_fold0.pt"
    trs.atomic_torch_save(res_orig, ckpt_path)

    res_resumed = trs.resume_one_model_fold(
        ckpt_path,
        "SleepPPGNet_Causal_v3_Tuned",
        0,
        [night],
        [night],
        device=torch.device("cpu"),
        use_amp=False,
        dropout=0.0,
        batch_size=1,
        num_workers=0,
    )
    assert res_resumed["resumed_from_checkpoint"] is True
    assert res_resumed["temperature"] == pytest.approx(res_orig["temperature"], abs=1e-5)
    np.testing.assert_allclose(res_resumed["test_probs_raw"], res_orig["test_probs_raw"], atol=1e-5)
    np.testing.assert_allclose(res_resumed["test_probs_cal"], res_orig["test_probs_cal"], atol=1e-5)

