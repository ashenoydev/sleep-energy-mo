"""Phase 5A: Sequence deep learning baselines over the 77 causal features.

Implements two padded/loss-masked full-night sequence models on the exact frozen
5 outer subject folds (80,189 phase-aligned DREAMT v2.2.0 valid epochs):

- ``Causal1DTCN``: strictly causal dilated 1D TCN (left-only padding, per-step
  GroupNorm(1, C), ``decision_delay_sec = 0``). Fair causal DL comparator
  against the Phase 4B 532.7 KB Cortex-M4F LightGBM cascade.
- ``CNNBiGRU``: bidirectional Conv1d + 2-layer BiGRU upper-bound reference
  (``decision_delay_sec = "whole_night"``).

Zero-leakage rules:
- Training-fold median imputation + explicit binary missingness mask channels
  + training-fold robust scaling are fit strictly inside each outer train fold.
- Early stopping and temperature scaling are fit strictly on the inner
  validation split inside each outer train fold (zero test-fold peeking).
- Large checkpoints/parquets are written atomically via SCRATCH_DIR -> fsync ->
  shutil.move().
"""
from __future__ import annotations

import datetime
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.audit.label_maps import get_class_names
from src.energy.dag import EnergyDAG, MCUProfile, load_yaml_file
from src.eval.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_mean_predictor_mae,
    compute_subject_and_pooled_metrics,
)
from src.features.registry import all_feature_names
from src.models.baselines import apply_temperature_scaling, fit_temperature_scaling
from src.utils.io_atomic import atomic_save_json, atomic_save_parquet
from src.utils.paths import cap_workers
from src.utils.progress import _format_duration
from src.utils.seeding import configure_gpu_memory, measure_peak_vram_mb, seed_everything

IGNORE_INDEX = -100
STAGE3_FROM_4_NAMES = ("W", "NREM", "R")


# ---------------------------------------------------------------------------
# Leak-free preprocessing: median imputation + missingness mask + robust scale
# ---------------------------------------------------------------------------


class FoldFeatureScaler:
    """Fit strictly on outer training-fold epochs: median + IQR + mask."""

    def __init__(self, clip_val: float = 10.0) -> None:
        self.clip_val = float(clip_val)
        self.medians_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FoldFeatureScaler":
        arr = np.asarray(X, dtype=np.float64)
        n_feat = arr.shape[1]
        medians = np.zeros(n_feat, dtype=np.float64)
        scales = np.ones(n_feat, dtype=np.float64)
        for j in range(n_feat):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                medians[j] = 0.0
                scales[j] = 1.0
                continue
            med = float(np.median(finite))
            q75, q25 = np.percentile(finite, [75.0, 25.0])
            iqr = float(q75 - q25)
            if iqr > 1e-6:
                sc = iqr
            else:
                std = float(np.std(finite))
                sc = std if std > 1e-6 else 1.0
            medians[j] = med
            scales[j] = sc
        self.medians_ = medians.astype(np.float32)
        self.scales_ = scales.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return float32 array of shape (N, 2*F): [scaled_imputed, missing_mask]."""
        if self.medians_ is None or self.scales_ is None:
            raise RuntimeError("FoldFeatureScaler must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float32)
        missing = (~np.isfinite(arr)).astype(np.float32)
        imputed = np.where(np.isfinite(arr), arr, self.medians_[None, :])
        scaled = (imputed - self.medians_[None, :]) / self.scales_[None, :]
        scaled = np.clip(scaled, -self.clip_val, self.clip_val).astype(np.float32)
        return np.concatenate([scaled, missing], axis=1)


# ---------------------------------------------------------------------------
# Dataset & padding collate for variable-length full-night sequences
# ---------------------------------------------------------------------------


class NightSequenceDataset(Dataset):
    """Variable-length full-night feature sequence dataset."""

    def __init__(self, nights: list[dict[str, Any]]) -> None:
        self.nights = nights

    def __len__(self) -> int:
        return len(self.nights)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.nights[idx]


def collate_nights(batch: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([item["x"].shape[0] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    n_feat = int(batch[0]["x"].shape[1])
    bsz = len(batch)

    x_pad = torch.zeros((bsz, max_len, n_feat), dtype=torch.float32)
    y_pad = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    epoch_idx_list: list[np.ndarray] = []
    subject_ids: list[str] = []

    for i, item in enumerate(batch):
        t = item["x"].shape[0]
        x_pad[i, :t] = torch.from_numpy(item["x"])
        y_pad[i, :t] = torch.from_numpy(item["y"])
        mask[i, :t] = True
        epoch_idx_list.append(item["epoch_idx"])
        subject_ids.append(str(item["subject_id"]))

    return {
        "x": x_pad,
        "y": y_pad,
        "mask": mask,
        "lengths": lengths,
        "subject_ids": subject_ids,
        "epoch_idx": epoch_idx_list,
    }


def build_night_records(
    df: pd.DataFrame,
    feature_cols: list[str],
    subject_ids: list[str],
    scaler: FoldFeatureScaler,
    *,
    label_col: str = "stage_4",
) -> list[dict[str, Any]]:
    sub_set = set(subject_ids)
    sub_df = df[df["subject_id"].isin(sub_set)].sort_values(["subject_id", "epoch_idx"])
    records: list[dict[str, Any]] = []
    for sid, grp in sub_df.groupby("subject_id", sort=True):
        x_raw = grp[feature_cols].to_numpy(dtype=np.float32)
        x_scaled = scaler.transform(x_raw)
        y = grp[label_col].to_numpy(dtype=np.int64)
        ep = grp["epoch_idx"].to_numpy(dtype=np.int64)
        records.append(
            {
                "subject_id": str(sid),
                "x": x_scaled,
                "y": y,
                "epoch_idx": ep,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Sequence Models: Causal1DTCN (strictly causal) & CNNBiGRU (non-causal)
# ---------------------------------------------------------------------------


class CausalConv1d(nn.Module):
    """1D convolution with strictly left-only padding (zero future leakage)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalTCNBlockStrict(nn.Module):
    """Strictly causal residual dilated TCN block using per-timestep LayerNorm."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(channels)
        self.drop2 = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop1(self.act(h))
        h = self.conv2(h)
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop2(self.act(h))
        return x + h


class Causal1DTCN(nn.Module):
    """Strictly causal dilated 1D TCN over full-night feature sequences.

    Input shape:  ``(B, T, in_dim)``
    Output shape: ``(B, T, num_classes)``
    ``decision_delay_sec = 0`` (zero future context at every epoch t).
    """

    decision_delay_sec: int | str = 0
    decision_delay_epochs: int | str = 0
    is_causal: bool = True

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 4,
        hidden_dim: int = 96,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(2**i for i in range(num_layers))

        # 1x1 pointwise stem + per-timestep LayerNorm (strictly causal)
        self.stem = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.stem_norm = nn.LayerNorm(hidden_dim)
        self.stem_act = nn.GELU()
        self.blocks = nn.ModuleList(
            [
                CausalTCNBlockStrict(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
                for d in self.dilations
            ]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    @property
    def receptive_field_epochs(self) -> int:
        return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        h = self.stem(x.transpose(1, 2))
        h = self.stem_norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.stem_act(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))


class CNNBiGRU(nn.Module):
    """Non-causal bidirectional Conv1d + 2-layer BiGRU upper-bound reference.

    Input shape:  ``(B, T, in_dim)``
    Output shape: ``(B, T, num_classes)``
    ``decision_delay_sec = "whole_night"``.
    """

    decision_delay_sec: int | str = "whole_night"
    decision_delay_epochs: int | str = "whole_night"
    is_causal: bool = False

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 4,
        hidden_dim: int = 96,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.gru_hidden = int(gru_hidden)
        self.gru_layers = int(gru_layers)
        self.kernel_size = int(kernel_size)

        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=kernel_size, padding=pad)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(dropout)
        self.act = nn.GELU()

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Linear(gru_hidden * 2, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.conv1(x.transpose(1, 2))
        h = self.drop1(self.act(self.norm1(h.transpose(1, 2))))
        if lengths is not None:
            packed = pack_padded_sequence(
                h, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
            )
            out_packed, _ = self.gru(packed)
            out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
        else:
            out, _ = self.gru(h)
        return self.head(self.drop2(out))


# ---------------------------------------------------------------------------
# Analytical MCU Footprint, MACs/FLOPs & 5-Component Energy Anatomy (Table 7)
# ---------------------------------------------------------------------------


def estimate_model_macs_per_epoch(model: nn.Module) -> int:
    """Analytical MAC count per single 30 s epoch (1 MAC = 2 FLOPs)."""
    macs = 0
    if isinstance(model, Causal1DTCN):
        # Stem 1x1 conv
        macs += model.in_dim * model.hidden_dim
        # Each residual block has 2 causal convs of kernel_size K, C -> C
        for _ in model.blocks:
            macs += 2 * model.kernel_size * model.hidden_dim * model.hidden_dim
        # Linear head
        macs += model.hidden_dim * model.num_classes
    elif isinstance(model, CNNBiGRU):
        # Symmetric Conv1d stem
        macs += model.kernel_size * model.in_dim * model.hidden_dim
        # Bidirectional GRU: 3 gates * (in*H + H*H) * 2 directions per layer
        for layer_idx in range(model.gru_layers):
            in_h = model.hidden_dim if layer_idx == 0 else (2 * model.gru_hidden)
            macs += 2 * 3 * (in_h * model.gru_hidden + model.gru_hidden * model.gru_hidden)
        # Linear head
        macs += (2 * model.gru_hidden) * model.num_classes
    else:
        for mod in model.modules():
            if isinstance(mod, nn.Conv1d):
                macs += mod.in_channels * mod.out_channels * mod.kernel_size[0]
            elif isinstance(mod, nn.Linear):
                macs += mod.in_features * mod.out_features
    return int(macs)


def estimate_mcu_footprint_and_energy(
    model: nn.Module,
    dag: EnergyDAG,
    profiles: dict[str, MCUProfile],
    *,
    typical_night_epochs: int = 960,
) -> dict[str, Any]:
    """Compute param count, Flash/SRAM estimates, MACs, and 5-component energy anatomy.

    Uses the EXACT same sensor + shared DSP + marginal feature + idle + ``eps_op``
    basis as ``src/energy/dag.py`` for direct Table 7 comparison against Phase 4B's
    532,736 B Cortex-M4F LightGBM cascade.
    """
    n_params = int(sum(p.numel() for p in model.parameters()))
    macs = estimate_model_macs_per_epoch(model)
    flops = 2 * macs

    # Model weight Flash (INT8 adds ~4 B per output channel scale overhead estimate)
    flash_fp32_model = n_params * 4
    flash_int8_model = n_params * 1 + 256  # conservative scale/bias metadata

    # Activation SRAM estimate
    if isinstance(model, Causal1DTCN):
        # Streaming ring-buffer state for each dilated conv layer: 2 convs * (K-1)*d * C
        ring_frames = sum(2 * (model.kernel_size - 1) * d for d in model.dilations)
        act_elems = ring_frames * model.hidden_dim + 4 * model.hidden_dim
        sram_fp32_act = act_elems * 4
        sram_int8_act = act_elems * 1
        buffering_note = (
            f"causal ring-buffer ({ring_frames} cached frames, RF={model.receptive_field_epochs} ep)"
        )
    elif isinstance(model, CNNBiGRU):
        # Bidirectional requires storing entire night sequence activations
        t = int(typical_night_epochs)
        act_elems = t * (model.hidden_dim + 2 * model.gru_hidden) + 2 * model.gru_hidden
        sram_fp32_act = act_elems * 4
        sram_int8_act = act_elems * 1
        buffering_note = f"whole-night bidirectional buffer (T={t} ep)"
    else:
        act_elems = 1024
        sram_fp32_act = act_elems * 4
        sram_int8_act = act_elems * 1
        buffering_note = "generic"

    full_mask = dag.full_mask
    base_bd = dag.evaluate(full_mask, n_trees=0, mean_depth=0.0)
    dsp_sram = float(np.sum(dag.dsp_sram_bytes))
    feat_sram = float(np.sum(dag.feat_ram_bytes))

    mcu_checks: dict[str, Any] = {}
    for pname, prof in profiles.items():
        base_flash = prof.firmware_base_flash_kb * 1024.0
        limit_flash = prof.flash_kb * 1024.0
        base_sram = prof.rtos_ble_sram_kb * 1024.0
        work_sram = prof.working_memory_sram_kb * 1024.0
        limit_sram = prof.sram_kb * 1024.0

        tot_flash_int8 = base_flash + flash_int8_model
        tot_flash_fp32 = base_flash + flash_fp32_model
        tot_sram_int8 = base_sram + work_sram + dsp_sram + feat_sram + sram_int8_act
        tot_sram_fp32 = base_sram + work_sram + dsp_sram + feat_sram + sram_fp32_act

        # Check also against conservative 1 MB SRAM limit when reporting Apollo4
        avail_flash = max(limit_flash - base_flash, 1.0)
        mcu_checks[pname] = {
            "flash_limit_bytes": int(limit_flash),
            "sram_limit_bytes": int(limit_sram),
            "firmware_base_flash_bytes": int(base_flash),
            "int8": {
                "model_flash_bytes": int(flash_int8_model),
                "total_flash_bytes": int(tot_flash_int8),
                "flash_util_total_pct": round(100.0 * tot_flash_int8 / limit_flash, 2),
                "flash_util_avail_pct": round(100.0 * flash_int8_model / avail_flash, 2),
                "act_sram_bytes": int(sram_int8_act),
                "total_sram_bytes": int(tot_sram_int8),
                "sram_util_pct": round(100.0 * tot_sram_int8 / limit_sram, 2),
                "pass_flash": bool(tot_flash_int8 <= limit_flash),
                "pass_sram": bool(tot_sram_int8 <= limit_sram),
                "status": "PASS"
                if (tot_flash_int8 <= limit_flash and tot_sram_int8 <= limit_sram)
                else "FAIL",
            },
            "fp32": {
                "model_flash_bytes": int(flash_fp32_model),
                "total_flash_bytes": int(tot_flash_fp32),
                "flash_util_total_pct": round(100.0 * tot_flash_fp32 / limit_flash, 2),
                "flash_util_avail_pct": round(100.0 * flash_fp32_model / avail_flash, 2),
                "act_sram_bytes": int(sram_fp32_act),
                "total_sram_bytes": int(tot_sram_fp32),
                "sram_util_pct": round(100.0 * tot_sram_fp32 / limit_sram, 2),
                "pass_flash": bool(tot_flash_fp32 <= limit_flash),
                "pass_sram": bool(tot_sram_fp32 <= limit_sram),
                "status": "PASS"
                if (tot_flash_fp32 <= limit_flash and tot_sram_fp32 <= limit_sram)
                else "FAIL",
            },
        }

    # 5-component energy anatomy on the primary DAG MCU profile (nRF52840)
    # 1 MAC = 2 ops -> clf_mj = flops * eps_op_mj
    clf_mj = float(flops) * dag.eps_op_mj
    five_sum = (
        base_bd.optical_ppg_led_afe_mj
        + base_bd.low_power_sensors_mj
        + base_bd.shared_dsp_mj
        + base_bd.marginal_features_mj
        + clf_mj
    )
    total_mj = five_sum + base_bd.idle_mj
    e_night_j = (total_mj * dag.epochs_per_night) / 1000.0
    # Subsystem power floor sensitivity: +0, +50, +100 uW (mW = uW / 1000)
    nights_by_floor: dict[str, float] = {}
    for uw in (0, 50, 100):
        extra_mj_ep = (uw / 1000.0) * dag.epoch_sec
        e_j = ((total_mj + extra_mj_ep) * dag.epochs_per_night) / 1000.0
        nights_by_floor[f"plus_{uw}uw"] = round(dag.battery_energy_j / e_j, 3)

    # Latency estimate on primary DAG MCU
    dsp_cycles = float(np.sum(dag.dsp_ops)) * dag.mcu.cycles_per_op
    feat_cycles = float(np.sum(dag.feat_ops)) * dag.mcu.cycles_per_op
    clf_cycles = float(flops) * dag.mcu.cycles_per_op
    latency_ms = (dsp_cycles + feat_cycles + clf_cycles) / max(dag.mcu.clock_mhz * 1000.0, 1.0)

    return {
        "param_count": n_params,
        "macs_per_epoch": macs,
        "flops_per_epoch": flops,
        "model_flash_int8_bytes": int(flash_int8_model),
        "model_flash_fp32_bytes": int(flash_fp32_model),
        "act_sram_int8_bytes": int(sram_int8_act),
        "act_sram_fp32_bytes": int(sram_fp32_act),
        "buffering_note": buffering_note,
        "est_epoch_latency_ms_primary_mcu": round(latency_ms, 3),
        "mcu_fit_checks": mcu_checks,
        "energy_anatomy_mj_per_epoch": {
            "optical_ppg_led_afe_mj": round(base_bd.optical_ppg_led_afe_mj, 6),
            "low_power_sensors_mj": round(base_bd.low_power_sensors_mj, 6),
            "shared_dsp_mj": round(base_bd.shared_dsp_mj, 6),
            "marginal_features_mj": round(base_bd.marginal_features_mj, 6),
            "classifier_inference_mj": round(clf_mj, 6),
            "idle_mj": round(base_bd.idle_mj, 6),
            "total_mj_per_epoch": round(total_mj, 6),
            "energy_j_per_night": round(e_night_j, 4),
            "f3_relative_energy": round(total_mj / dag.e_full_mj, 6),
            "projected_battery_nights": nights_by_floor,
            "eps_op_pj": dag.mcu.eps_op_pj,
            "mcu_basis": dag.mcu.name,
            "estimate_stamp": base_bd.estimate_stamp,
        },
        "comparison_phase4b_lgbm_cascade": {
            "soa_int16_flash_bytes": 532736,
            "soa_int16_sram_static_bytes": 0,
            "soa_fp32_flash_bytes": 814896,
            "nrf52840_soa_int16_status": "PASS",
            "apollo4_soa_int16_status": "PASS",
        },
    }


# ---------------------------------------------------------------------------
# Prediction, 4->3 class collapse & training utilities
# ---------------------------------------------------------------------------


def _collapse_probs_4_to_3(probs_4: np.ndarray) -> np.ndarray:
    """Collapse [W, Light, Deep, REM] -> [W, NREM(L+D), REM]."""
    p = np.asarray(probs_4, dtype=np.float64)
    out = np.zeros((p.shape[0], 3), dtype=np.float64)
    out[:, 0] = p[:, 0]
    out[:, 1] = p[:, 1] + p[:, 2]
    out[:, 2] = p[:, 3]
    return out


@torch.no_grad()
def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_sids: list[str] = []
    all_ep: list[np.ndarray] = []
    total_loss = 0.0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        lengths = batch["lengths"]

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            logits = model(x, lengths=lengths)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        n_tok = int(mask.sum().item())
        total_loss += float(loss.item())
        total_tokens += n_tok

        logits_np = logits.detach().float().cpu().numpy()
        y_np = y.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        for i in range(logits_np.shape[0]):
            valid = mask_np[i]
            l_i = logits_np[i, valid]
            y_i = y_np[i, valid]
            all_logits.append(l_i)
            all_targets.append(y_i)
            all_ep.append(batch["epoch_idx"][i])
            all_sids.extend([batch["subject_ids"][i]] * int(l_i.shape[0]))

    logits_cat = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 4), dtype=np.float32)
    y_cat = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    ep_cat = np.concatenate(all_ep, axis=0) if all_ep else np.zeros((0,), dtype=np.int64)
    sids_arr = np.asarray(all_sids, dtype=object)

    # Numerically stable softmax
    if logits_cat.size > 0:
        z = logits_cat - np.max(logits_cat, axis=1, keepdims=True)
        ex = np.exp(z)
        probs = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
    else:
        probs = np.zeros((0, 4), dtype=np.float64)

    mean_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": float(mean_loss),
        "logits": logits_cat,
        "probs": probs,
        "y_true": y_cat,
        "epoch_idx": ep_cat,
        "subject_id": sids_arr,
    }


def _atomic_torch_save(payload: dict[str, Any], dest: Path, scratch_dir: Path) -> Path:
    import os
    import shutil
    import uuid

    tmp_root = scratch_dir / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_root / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        torch.save(payload, tmp_path)
        with open(tmp_path, "rb") as fh:
            os.fsync(fh.fileno())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_path), str(dest))
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _make_model(
    model_name: str,
    in_dim: int,
    num_classes: int,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if model_name == "Causal1DTCN":
        return Causal1DTCN(
            in_dim=in_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=4,
            kernel_size=3,
            dropout=dropout,
        )
    if model_name == "CNNBiGRU":
        return CNNBiGRU(
            in_dim=in_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            gru_hidden=max(32, (hidden_dim * 2) // 3),
            gru_layers=2,
            kernel_size=5,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model name: {model_name!r}")


# ---------------------------------------------------------------------------
# Main stage entrypoint
# ---------------------------------------------------------------------------


def run_dl_local_stage(
    cfg: dict[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    data_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
    epochs: int = 60,
    folds_limit: int | None = None,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    hidden_dim: int = 96,
    dropout: float = 0.25,
    patience: int = 12,
    models: tuple[str, ...] = ("Causal1DTCN", "CNNBiGRU"),
    num_workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Train Causal1DTCN and CNNBiGRU across frozen 5 outer subject folds."""
    t_stage_start = time.monotonic()
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    gpu_info = configure_gpu_memory(float(cfg.get("gpu_memory_fraction", 0.85)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_grad_scaler = use_amp and (amp_dtype == torch.float16)
    safe_workers = min(cap_workers(num_workers), 8)

    # Always read canonical Phase 1/2 inputs from non-smoke root directories
    base_data_dir = data_dir.parent if smoke_test else data_dir
    base_out_dir = output_dir.parent if smoke_test else output_dir
    features_path = base_data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_out_dir / "splits" / "dreamt_cv_splits.json"
    if not features_path.is_file():
        raise FileNotFoundError(f"Features parquet not found: {features_path}")
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits JSON not found: {splits_path}")

    dl_out_dir = output_dir / "dl_baselines"
    ckpt_dir = data_dir / "checkpoints" / "dl_local"
    dl_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    live_progress_path = dl_out_dir / "live_progress.json"

    df = pd.read_parquet(features_path)
    feature_cols = list(all_feature_names())
    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing {len(missing_feats)} causal features in parquet: {missing_feats[:5]}")
    in_dim = len(feature_cols) * 2  # [scaled_features, binary_missingness_mask]

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    outer_folds = list(splits["outer_folds"])
    if folds_limit is not None:
        outer_folds = outer_folds[: max(1, int(folds_limit))]

    # Load EnergyDAG + MCU profiles for Table 7 comparison
    energy_cfg = load_yaml_file(code_dir / "configs" / "energy.yaml")
    nrf_prof = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "nrf52840.yaml")
    apollo_prof = MCUProfile.from_yaml(code_dir / "configs" / "mcu_profiles" / "apollo4.yaml")
    dag = EnergyDAG(energy_cfg, nrf_prof)
    profiles = {"nrf52840": nrf_prof, "apollo4": apollo_prof}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    all_oof_frames: list[pd.DataFrame] = []
    model_summaries: dict[str, Any] = {}
    n_folds_total = len(outer_folds)

    for model_name in models:
        print(
            f"[Phase 5A] Starting model={model_name} | folds={n_folds_total} | "
            f"epochs={epochs} | device={device} | amp={amp_dtype if use_amp else 'off'} | "
            f"in_dim={in_dim} (77 feat + 77 mask)",
            flush=True,
        )
        fold_oof_parts: list[pd.DataFrame] = []
        fold_meta: list[dict[str, Any]] = []
        t_model_start = time.monotonic()

        for fold_obj in outer_folds:
            f_idx = int(fold_obj["outer_fold"])
            ckpt_path = ckpt_dir / f"{model_name}_fold{f_idx}.pt"
            raw_train_subjs = list(fold_obj["train_subjects"])
            raw_test_subjs = list(fold_obj["test_subjects"])
            inner0 = fold_obj["inner_folds"][0]
            inner_tr_subjs = list(inner0["train_subjects"])
            inner_val_subjs = list(inner0["val_subjects"])

            # Optional subject cap for fast --smoke-test
            if limit_subjects is not None:
                n_lim = max(3, int(limit_subjects))
                n_tr = max(2, n_lim - 1)
                n_val = 1
                sub_tr_pool = raw_train_subjs[:n_tr]
                inner_tr_subjs = sub_tr_pool[: max(1, n_tr - n_val)]
                inner_val_subjs = sub_tr_pool[max(1, n_tr - n_val) :]
                train_subjs = sub_tr_pool
                test_subjs = raw_test_subjs[:1]
            else:
                train_subjs = raw_train_subjs
                test_subjs = raw_test_subjs

            # Fit scaler strictly on outer train fold (zero leakage!)
            tr_mask = df["subject_id"].isin(set(train_subjs))
            scaler = FoldFeatureScaler(clip_val=10.0).fit(
                df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float32)
            )

            val_recs = build_night_records(df, feature_cols, inner_val_subjs, scaler)
            test_recs = build_night_records(df, feature_cols, test_subjs, scaler)
            tr_recs = build_night_records(df, feature_cols, inner_tr_subjs, scaler)

            tr_loader = DataLoader(
                NightSequenceDataset(tr_recs),
                batch_size=min(batch_size, max(1, len(tr_recs))),
                shuffle=True,
                num_workers=safe_workers,
                collate_fn=collate_nights,
                pin_memory=(device.type == "cuda"),
            )
            val_loader = DataLoader(
                NightSequenceDataset(val_recs),
                batch_size=min(batch_size, max(1, len(val_recs))),
                shuffle=False,
                num_workers=safe_workers,
                collate_fn=collate_nights,
                pin_memory=(device.type == "cuda"),
            )
            test_loader = DataLoader(
                NightSequenceDataset(test_recs),
                batch_size=min(batch_size, max(1, len(test_recs))),
                shuffle=False,
                num_workers=safe_workers,
                collate_fn=collate_nights,
                pin_memory=(device.type == "cuda"),
            )

            fold_seed = seed + f_idx * 100 + (0 if model_name == "Causal1DTCN" else 50)
            seed_everything(fold_seed)
            model = _make_model(model_name, in_dim, 4, hidden_dim, dropout).to(device)
            criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
            )
            grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

            best_score = -1e9
            best_val_loss = float("inf")
            best_epoch = 0
            best_state: dict[str, torch.Tensor] | None = None
            resumed = False

            if ckpt_path.is_file() and not force and not smoke_test:
                saved = torch.load(ckpt_path, map_location=device, weights_only=False)
                if saved.get("completed", False) and saved.get("epochs_target") == epochs:
                    model.load_state_dict(saved["best_state_dict"])
                    best_score = float(saved["best_val_k4"])
                    best_val_loss = float(saved.get("best_val_loss", float("nan")))
                    best_epoch = int(saved.get("best_epoch", 0))
                    resumed = True
                    print(
                        f"[{datetime.datetime.now():%H:%M:%S}] [{model_name} F{f_idx+1}/{n_folds_total}] "
                        f"RESUMED completed ckpt (best_ep={best_epoch}, val_k4={best_score:.4f})",
                        flush=True,
                    )

            t_fold_start = time.monotonic()
            epochs_no_improve = 0
            last_ep_sec = 0.0

            if not resumed:
                for ep in range(1, epochs + 1):
                    t_ep_start = time.monotonic()
                    model.train()
                    tr_loss_sum = 0.0
                    tr_tok_sum = 0

                    show_batch_bar = last_ep_sec > 5.0
                    it = tqdm(
                        tr_loader,
                        desc=f"{model_name} F{f_idx+1} ep {ep}/{epochs}",
                        leave=False,
                        disable=not show_batch_bar,
                    )
                    for batch in it:
                        x = batch["x"].to(device, non_blocking=True)
                        y = batch["y"].to(device, non_blocking=True)
                        mask = batch["mask"].to(device, non_blocking=True)
                        lengths = batch["lengths"]

                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            logits = model(x, lengths=lengths)
                            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                        if use_grad_scaler:
                            grad_scaler.scale(loss).backward()
                            grad_scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            grad_scaler.step(optimizer)
                            grad_scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            optimizer.step()

                        n_tok = int(mask.sum().item())
                        tr_loss_sum += float(loss.item()) * n_tok
                        tr_tok_sum += n_tok

                    scheduler.step()
                    tr_loss = tr_loss_sum / max(tr_tok_sum, 1)

                    val_out = _predict_loader(model, val_loader, device, use_amp, amp_dtype)
                    val_pred = np.argmax(val_out["probs"], axis=1)
                    val_cls = compute_classification_metrics(
                        val_out["y_true"], val_pred, scheme="primary_4class"
                    )
                    val_k4 = float(val_cls["cohen_kappa"])
                    score = val_k4 if math.isfinite(val_k4) else -val_out["loss"]

                    improved = score > best_score + 1e-6
                    if improved:
                        best_score = score
                        best_val_loss = val_out["loss"]
                        best_epoch = ep
                        best_state = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                    last_ep_sec = time.monotonic() - t_ep_start
                    elapsed = time.monotonic() - t_fold_start
                    avg_ep = elapsed / ep
                    eta = avg_ep * (epochs - ep)
                    vram_mb = measure_peak_vram_mb(0) or 0.0
                    ts = datetime.datetime.now().strftime("%H:%M:%S")

                    line = (
                        f"[{ts}] [{model_name} F{f_idx+1}/{n_folds_total}] "
                        f"ep {ep:02d}/{epochs:02d} | tr_loss={tr_loss:.3f} | "
                        f"val_k4={val_k4:.3f} | best={best_score:.3f} | "
                        f"vram={vram_mb:.0f}MB | elapsed={_format_duration(elapsed)} | "
                        f"ETA={_format_duration(eta)}"
                    )
                    print(line, flush=True)

                    atomic_save_json(
                        {
                            "timestamp": ts,
                            "model": model_name,
                            "fold": f_idx + 1,
                            "n_folds": n_folds_total,
                            "epoch": ep,
                            "epochs_total": epochs,
                            "tr_loss": round(tr_loss, 5),
                            "val_loss": round(val_out["loss"], 5),
                            "val_k4": round(val_k4, 5) if math.isfinite(val_k4) else None,
                            "best_val_k4": round(best_score, 5) if math.isfinite(best_score) else None,
                            "best_epoch": best_epoch,
                            "peak_vram_mb": round(vram_mb, 2),
                            "elapsed_sec": round(elapsed, 2),
                            "eta_sec": round(eta, 2),
                            "status_line": line,
                        },
                        live_progress_path,
                        scratch_dir,
                    )

                    if not smoke_test and epochs_no_improve >= patience:
                        print(
                            f"[{ts}] [{model_name} F{f_idx+1}/{n_folds_total}] "
                            f"Early stopping at ep {ep} (best_ep={best_epoch}, best={best_score:.4f})",
                            flush=True,
                        )
                        break

                if best_state is not None:
                    model.load_state_dict(best_state)
                _atomic_torch_save(
                    {
                        "model_name": model_name,
                        "fold": f_idx,
                        "completed": True,
                        "epochs_target": epochs,
                        "best_epoch": best_epoch,
                        "best_val_k4": best_score,
                        "best_val_loss": best_val_loss,
                        "best_state_dict": best_state or model.state_dict(),
                        "in_dim": in_dim,
                        "hidden_dim": hidden_dim,
                        "dropout": dropout,
                    },
                    ckpt_path,
                    scratch_dir,
                )

            # Inner-fold temperature scaling (zero test-fold peeking!)
            val_best = _predict_loader(model, val_loader, device, use_amp, amp_dtype)
            temp = fit_temperature_scaling(val_best["probs"], val_best["y_true"])
            cal_val_pre = compute_calibration_metrics(val_best["y_true"], val_best["probs"])
            val_probs_post = apply_temperature_scaling(val_best["probs"], temp)
            cal_val_post = compute_calibration_metrics(val_best["y_true"], val_probs_post)

            # Outer test-fold inference
            test_out = _predict_loader(model, test_loader, device, use_amp, amp_dtype)
            test_probs_raw = test_out["probs"]
            test_probs_cal = apply_temperature_scaling(test_probs_raw, temp)
            test_pred_raw = np.argmax(test_probs_raw, axis=1)
            test_pred_cal = np.argmax(test_probs_cal, axis=1)
            test_cal_pre = compute_calibration_metrics(test_out["y_true"], test_probs_raw)
            test_cal_post = compute_calibration_metrics(test_out["y_true"], test_probs_cal)

            fold_df = pd.DataFrame(
                {
                    "model": model_name,
                    "outer_fold": f_idx,
                    "subject_id": test_out["subject_id"],
                    "epoch_idx": test_out["epoch_idx"],
                    "y_true_4": test_out["y_true"],
                    "y_pred_4_raw": test_pred_raw,
                    "y_pred_4_cal": test_pred_cal,
                    "p_raw_0": test_probs_raw[:, 0],
                    "p_raw_1": test_probs_raw[:, 1],
                    "p_raw_2": test_probs_raw[:, 2],
                    "p_raw_3": test_probs_raw[:, 3],
                    "p_cal_0": test_probs_cal[:, 0],
                    "p_cal_1": test_probs_cal[:, 1],
                    "p_cal_2": test_probs_cal[:, 2],
                    "p_cal_3": test_probs_cal[:, 3],
                    "temperature": float(temp),
                }
            )
            fold_oof_parts.append(fold_df)
            fold_runtime = time.monotonic() - t_fold_start
            fold_meta.append(
                {
                    "outer_fold": f_idx,
                    "resumed": resumed,
                    "best_epoch": int(best_epoch),
                    "best_val_k4": round(float(best_score), 5) if math.isfinite(best_score) else None,
                    "temperature": round(float(temp), 5),
                    "val_cal_pre": cal_val_pre,
                    "val_cal_post": cal_val_post,
                    "test_cal_pre": test_cal_pre,
                    "test_cal_post": test_cal_post,
                    "n_test_subjects": len(test_subjs),
                    "n_test_epochs": int(len(fold_df)),
                    "runtime_sec": round(fold_runtime, 2),
                }
            )

        oof_m = pd.concat(fold_oof_parts, ignore_index=True).sort_values(
            ["subject_id", "epoch_idx"]
        )
        all_oof_frames.append(oof_m)

        # Merge stage_3 ground truth for exact 3-class evaluation
        gt_cols = df[["subject_id", "epoch_idx", "stage_3", "stage_5"]].drop_duplicates(
            subset=["subject_id", "epoch_idx"]
        )
        oof_gt = oof_m.merge(gt_cols, on=["subject_id", "epoch_idx"], how="left")

        probs_raw_all = oof_gt[["p_raw_0", "p_raw_1", "p_raw_2", "p_raw_3"]].to_numpy(dtype=np.float64)
        probs_cal_all = oof_gt[["p_cal_0", "p_cal_1", "p_cal_2", "p_cal_3"]].to_numpy(dtype=np.float64)

        ref_mae_4 = compute_mean_predictor_mae(
            oof_gt["subject_id"].to_numpy(),
            oof_gt["epoch_idx"].to_numpy(),
            oof_gt["y_true_4"].to_numpy(dtype=np.int64),
            scheme="primary_4class",
        )
        metrics_4_raw = compute_subject_and_pooled_metrics(
            oof_gt["subject_id"].to_numpy(),
            oof_gt["epoch_idx"].to_numpy(),
            oof_gt["y_true_4"].to_numpy(dtype=np.int64),
            oof_gt["y_pred_4_raw"].to_numpy(dtype=np.int64),
            scheme="primary_4class",
            probs=probs_raw_all,
            ref_mean_predictor_mae=ref_mae_4,
        )
        metrics_4_cal = compute_subject_and_pooled_metrics(
            oof_gt["subject_id"].to_numpy(),
            oof_gt["epoch_idx"].to_numpy(),
            oof_gt["y_true_4"].to_numpy(dtype=np.int64),
            oof_gt["y_pred_4_cal"].to_numpy(dtype=np.int64),
            scheme="primary_4class",
            probs=probs_cal_all,
            ref_mean_predictor_mae=ref_mae_4,
        )
        probs_3_cal = _collapse_probs_4_to_3(probs_cal_all)
        y_pred_3_cal = np.argmax(probs_3_cal, axis=1)
        metrics_3_cal = compute_subject_and_pooled_metrics(
            oof_gt["subject_id"].to_numpy(),
            oof_gt["epoch_idx"].to_numpy(),
            oof_gt["stage_3"].to_numpy(dtype=np.int64),
            y_pred_3_cal,
            scheme="secondary_3class",
            probs=probs_3_cal,
        )

        # Footprint / MACs / 5-component energy anatomy
        rep_model = _make_model(model_name, in_dim, 4, hidden_dim, dropout)
        footprint = estimate_mcu_footprint_and_energy(rep_model, dag, profiles)

        # Drop bulky per-subject list from JSON summary, write CSV separately
        per_subj_4 = metrics_4_cal.pop("per_subject_table", [])
        metrics_4_raw.pop("per_subject_table", None)
        metrics_3_cal.pop("per_subject_table", None)
        if per_subj_4:
            ps_df = pd.DataFrame(per_subj_4)
            ps_df.insert(0, "model", model_name)
            ps_csv = dl_out_dir / f"per_subject_{model_name}.csv"
            ps_df.to_csv(ps_csv, index=False)

        model_summaries[model_name] = {
            "model_name": model_name,
            "is_causal": bool(getattr(rep_model, "is_causal", False)),
            "decision_delay_sec": getattr(rep_model, "decision_delay_sec", "unknown"),
            "decision_delay_epochs": getattr(rep_model, "decision_delay_epochs", "unknown"),
            "training_time_sec": round(time.monotonic() - t_model_start, 2),
            "peak_vram_mb": measure_peak_vram_mb(0),
            "n_oof_epochs": int(len(oof_gt)),
            "n_oof_subjects": int(oof_gt["subject_id"].nunique()),
            "metrics_4class_raw": metrics_4_raw,
            "metrics_4class_cal": metrics_4_cal,
            "metrics_3class_cal": metrics_3_cal,
            "metrics_5class_note": "4-class head trained (matches Phase 2/4A LightGBM); N1/N2 split not predicted.",
            "folds": fold_meta,
            "mcu_footprint_and_energy": footprint,
        }

    oof_all_df = pd.concat(all_oof_frames, ignore_index=True)
    oof_parquet_path = dl_out_dir / "oof_preds_dl_local.parquet"
    atomic_save_parquet(oof_all_df, oof_parquet_path, scratch_dir)

    summary = {
        "stage": "dl_local",
        "smoke_test": bool(smoke_test),
        "device": str(device),
        "gpu_info": gpu_info,
        "amp_dtype": str(amp_dtype) if use_amp else "off",
        "seed": seed,
        "epochs": int(epochs),
        "folds_evaluated": n_folds_total,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "in_dim": int(in_dim),
        "feature_count": len(feature_cols),
        "runtime_sec": round(time.monotonic() - t_stage_start, 2),
        "peak_vram_mb": measure_peak_vram_mb(0),
        "oof_preds_path": str(oof_parquet_path),
        "live_progress_path": str(live_progress_path),
        "models": model_summaries,
    }
    summary_path = dl_out_dir / "dl_local_summary.json"
    atomic_save_json(summary, summary_path, scratch_dir)
    return summary
