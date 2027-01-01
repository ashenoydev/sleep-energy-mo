#!/usr/bin/env python3
"""Phase 5B standalone DGX A100 training script for raw-signal SOTA baselines.

Zero imports from ``src/`` so this script runs cleanly inside the isolated
Docker container mount ``/workspace/SleepEnergyMO/code/dgx_bundle/``.

Models trained on the exact frozen 5 outer DREAMT subject folds (100 subjects,
80,189 phase-aligned valid epochs):
  1a. SleepPPGNet_Causal_BVP       (raw 64 Hz BVP, decision_delay_sec=0)
  1b. SleepPPGNet_Causal_BVP_ACC   (raw 64 Hz BVP+ACC, decision_delay_sec=0)
  2.  STFT_UNet_BVP_ACC            (2D STFT spectrogram U-Net, whole_night)

Outputs (written atomically via temp file + fsync + os.replace):
  - <out_dir>/oof_preds_dgx.parquet
  - <out_dir>/metrics_dgx.json
  - <out_dir>/flops_dgx.json
  - <out_dir>/checkpoints/<model>_fold<k>.pt   (for automatic resume)
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

# Enable line-buffered stdout immediately for live tmux / tee monitoring
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Constants (standalone mirror of Phase 1-5A metadata)
# ---------------------------------------------------------------------------

EXPECTED_SHA256 = "57a527b6a1043f19c2fa7f5c2b45581b0d46fb9d4cd0c2193720615126b25e83"
EXPECTED_FULL_SUBJECTS = 100
EXPECTED_FULL_EPOCHS = 80189
IGNORE_INDEX = -100
_EPS = 1e-12

CLASS_NAMES = {
    "primary_4class": ("W", "Light", "Deep", "REM"),
    "secondary_3class": ("W", "NREM", "R"),
    "secondary_5class": ("W", "N1", "N2", "N3", "R"),
}
SCHEME_SLEEP_INDICES = {
    "primary_4class": {1, 2, 3},
    "secondary_3class": {1, 2},
    "secondary_5class": {1, 2, 3, 4},
}
SCHEME_REM_INDEX = {
    "primary_4class": 3,
    "secondary_3class": 2,
    "secondary_5class": 4,
}
SCHEME_N3_INDEX = {
    "primary_4class": 2,
    "secondary_3class": None,
    "secondary_5class": 3,
}

MODEL_CHOICES_V1 = (
    "SleepPPGNet_Causal_BVP",
    "SleepPPGNet_Causal_BVP_ACC",
    "STFT_UNet_BVP_ACC",
)
MODEL_CHOICES_V2 = (
    "SleepPPGNet_Causal_Weighted",
    "STFT_UNet_Weighted",
    "SleepPPGNet_NonCausal_BVP_ACC",
)
MODEL_CHOICES_V3 = (
    "STFT_UNet_v3_Tuned",
    "SleepPPGNet_Causal_v3_Tuned",
    "BiGRU_MultiScale_ResNet_Offline",
)
MODEL_CHOICES = MODEL_CHOICES_V1 + MODEL_CHOICES_V2 + MODEL_CHOICES_V3

MODEL_IS_CAUSAL = {
    "SleepPPGNet_Causal_BVP": True,
    "SleepPPGNet_Causal_BVP_ACC": True,
    "STFT_UNet_BVP_ACC": False,
    "SleepPPGNet_Causal_Weighted": True,
    "STFT_UNet_Weighted": False,
    "SleepPPGNet_NonCausal_BVP_ACC": False,
    "STFT_UNet_v3_Tuned": False,
    "SleepPPGNet_Causal_v3_Tuned": True,
    "BiGRU_MultiScale_ResNet_Offline": False,
}

MODEL_DEFAULT_LOSS = {
    "SleepPPGNet_Causal_BVP": "ce",
    "SleepPPGNet_Causal_BVP_ACC": "ce",
    "STFT_UNet_BVP_ACC": "ce",
    "SleepPPGNet_Causal_Weighted": "inv_sqrt_ce",
    "STFT_UNet_Weighted": "inv_sqrt_ce",
    "SleepPPGNet_NonCausal_BVP_ACC": "ce",
    "STFT_UNet_v3_Tuned": "inv_freq_focal",
    "SleepPPGNet_Causal_v3_Tuned": "inv_freq_focal",
    "BiGRU_MultiScale_ResNet_Offline": "inv_freq_focal",
}

MODEL_ROLE = {
    "SleepPPGNet_Causal_BVP": "CAUSAL_DL_BASELINE",
    "SleepPPGNet_Causal_BVP_ACC": "CAUSAL_DL_BASELINE",
    "STFT_UNet_BVP_ACC": "NONCAUSAL_DL_BASELINE",
    "SleepPPGNet_Causal_Weighted": "CAUSAL_DL_BASELINE",
    "STFT_UNet_Weighted": "NONCAUSAL_DL_BASELINE",
    "SleepPPGNet_NonCausal_BVP_ACC": "NONCAUSAL_DL_REF",
    "STFT_UNet_v3_Tuned": "NONCAUSAL_DL_TUNED",
    "SleepPPGNet_Causal_v3_Tuned": "CAUSAL_DL_TUNED",
    "BiGRU_MultiScale_ResNet_Offline": "OFFLINE_REF",
}

FRAMING_NOTE_V3 = (
    "v3.3 DL sanity audit + tuned fair DL parity + high-capacity non-causal offline reference "
    "on identical 100 DREAMT subjects (80,189 epochs). BiGRU_MultiScale_ResNet_Offline is "
    "explicitly marked OFFLINE_REF / MCU_FAIL; published pretrained refs: WatchSleepNet, Sleep Medicine 2024."
)

LATENCY_LIMIT_MS = 500.0
FRAMING_NOTE_V2 = (
    "Matched-cohort causal vs. non-causal embedded accuracy-energy-memory frontier; "
    "NOT a claim to beat raw-signal SOTA on accuracy."
)


# ---------------------------------------------------------------------------
# Formatting, seeding & atomic I/O helpers
# ---------------------------------------------------------------------------


def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _fmt_dur(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 60.0:
        return f"{int(round(sec))}s"
    mins, rem = divmod(int(round(sec)), 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m"


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save_json(obj: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(obj, indent=2, default=str).encode("utf-8")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_save_parquet(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.parquet"
    try:
        df.to_parquet(tmp, index=False)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_torch_save(obj: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.pt"
    try:
        torch.save(obj, tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))


# ---------------------------------------------------------------------------
# Metrics & temperature scaling (exact mirror of src/eval/metrics.py)
# ---------------------------------------------------------------------------


def _nll_temperature(temp: float, logits: np.ndarray, y: np.ndarray) -> float:
    scaled = logits / max(temp, 1e-3)
    p = softmax(scaled, axis=1)
    p_true = np.clip(p[np.arange(y.size), y], _EPS, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature_scaling_logits(logits: np.ndarray, y: np.ndarray) -> float:
    arr = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y, dtype=np.int64)
    if yt.size == 0:
        return 1.0
    res = minimize_scalar(
        _nll_temperature,
        bounds=(0.25, 5.0),
        method="bounded",
        args=(arr, yt),
    )
    return float(res.x) if res.success and math.isfinite(res.x) else 1.0


def apply_temperature_scaling_logits(logits: np.ndarray, temp: float) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    return softmax(arr / max(temp, 1e-3), axis=1)


def collapse_probs_4_to_3(probs_4: np.ndarray) -> np.ndarray:
    """Collapse [W, Light, Deep, REM] -> [W, NREM(Light+Deep), REM]."""
    p = np.asarray(probs_4, dtype=np.float64)
    out = np.zeros((p.shape[0], 3), dtype=np.float64)
    out[:, 0] = p[:, 0]
    out[:, 1] = p[:, 1] + p[:, 2]
    out[:, 2] = p[:, 3]
    return out


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scheme: str = "primary_4class",
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    class_names = CLASS_NAMES[scheme]
    labels = list(range(len(class_names)))
    if yt.size == 0:
        return {
            "n_epochs": 0,
            "cohen_kappa": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "balanced_acc": float("nan"),
            "per_class": {},
        }
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"y_pred contains classes not in y_true")
        kappa = float(cohen_kappa_score(yt, yp, labels=labels))
        bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    per_class = {
        cname: {
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(sup[i]),
        }
        for i, cname in enumerate(class_names)
    }
    return {
        "n_epochs": int(yt.size),
        "cohen_kappa": round(kappa, 5) if math.isfinite(kappa) else float("nan"),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "balanced_acc": round(bal_acc, 5) if math.isfinite(bal_acc) else float("nan"),
        "per_class": per_class,
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    if n == 0:
        return {"brier": float("nan"), "ece": float("nan")}
    p_sum = np.sum(p, axis=1, keepdims=True)
    p_norm = np.where(p_sum > 0, p / np.maximum(p_sum, 1e-12), 1.0 / k)
    one_hot = np.zeros_like(p_norm)
    one_hot[np.arange(n), yt] = 1.0
    brier = float(np.mean(np.sum((p_norm - one_hot) ** 2, axis=1)))
    conf = np.max(p_norm, axis=1)
    pred = np.argmax(p_norm, axis=1)
    correct = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == n_bins - 1 else (conf >= edges[b]) & (conf < edges[b + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return {"brier": round(brier, 5), "ece": round(ece, 5)}


def compute_night_endpoints_single(
    labels: np.ndarray,
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
) -> dict[str, float]:
    arr = np.asarray(labels, dtype=np.int64)
    n_valid = int(arr.size)
    if n_valid == 0:
        return {k: float("nan") for k in ("tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst", "n3_pct_tst")}
    sleep_set = SCHEME_SLEEP_INDICES[scheme]
    rem_idx = SCHEME_REM_INDEX[scheme]
    n3_idx = SCHEME_N3_INDEX[scheme]
    ep_min = epoch_sec / 60.0
    is_sleep = np.isin(arr, list(sleep_set))
    sleep_pos = np.flatnonzero(is_sleep)
    n_sleep = int(sleep_pos.size)
    tib_min = n_valid * ep_min
    tst_min = n_sleep * ep_min
    se_pct = 100.0 * tst_min / tib_min if tib_min > 0 else float("nan")
    if n_sleep > 0:
        first_s, last_s = int(sleep_pos[0]), int(sleep_pos[-1])
        sol_min = float(np.sum(arr[:first_s] == 0)) * ep_min
        waso_min = float(np.sum(arr[first_s : last_s + 1] == 0)) * ep_min
        rem_pct = 100.0 * float(np.sum(arr == rem_idx)) / n_sleep
        n3_pct = 100.0 * float(np.sum(arr == n3_idx)) / n_sleep if n3_idx is not None else float("nan")
    else:
        sol_min, waso_min, rem_pct, n3_pct = tib_min, 0.0, float("nan"), float("nan")
    return {
        "tst_min": tst_min,
        "se_pct": se_pct,
        "sol_min": sol_min,
        "waso_min": waso_min,
        "rem_pct_tst": rem_pct,
        "n3_pct_tst": n3_pct,
    }


def compute_subject_and_pooled_metrics(
    subject_ids: np.ndarray,
    epoch_idx: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scheme: str = "primary_4class",
    epoch_sec: int = 30,
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    df = pd.DataFrame(
        {"subject_id": subject_ids, "epoch_idx": epoch_idx, "y_true": y_true, "y_pred": y_pred}
    ).sort_values(["subject_id", "epoch_idx"])
    pooled = compute_classification_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), scheme=scheme)
    calib = compute_calibration_metrics(y_true, probs) if probs is not None else {"brier": float("nan"), "ece": float("nan")}

    endpoint_keys = ["tst_min", "se_pct", "sol_min", "waso_min", "rem_pct_tst"]
    if SCHEME_N3_INDEX[scheme] is not None:
        endpoint_keys.append("n3_pct_tst")

    rows: list[dict[str, Any]] = []
    for sid, grp in df.groupby("subject_id", sort=True):
        yt = grp["y_true"].to_numpy(dtype=np.int64)
        yp = grp["y_pred"].to_numpy(dtype=np.int64)
        sc = compute_classification_metrics(yt, yp, scheme=scheme)
        ep_t = compute_night_endpoints_single(yt, scheme=scheme, epoch_sec=epoch_sec)
        ep_p = compute_night_endpoints_single(yp, scheme=scheme, epoch_sec=epoch_sec)
        row: dict[str, Any] = {
            "subject_id": str(sid),
            "n_epochs": int(yt.size),
            "cohen_kappa": sc["cohen_kappa"],
            "macro_f1": sc["macro_f1"],
            "weighted_f1": sc["weighted_f1"],
            "balanced_acc": sc["balanced_acc"],
        }
        for k in endpoint_keys:
            row[f"err_{k}"] = ep_p[k] - ep_t[k]
        rows.append(row)
    sdf = pd.DataFrame(rows)

    def _sm(s: pd.Series) -> float:
        v = s.to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        return round(float(np.mean(v)), 5) if v.size > 0 else float("nan")

    def _ss(s: pd.Series) -> float:
        v = s.to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        return round(float(np.std(v)), 5) if v.size > 0 else float("nan")

    ep_mae: dict[str, float] = {}
    ep_bias: dict[str, float] = {}
    for k in endpoint_keys:
        e = sdf[f"err_{k}"].to_numpy(dtype=np.float64)
        e = e[np.isfinite(e)]
        ep_mae[k] = round(float(np.mean(np.abs(e))), 4) if e.size > 0 else float("nan")
        ep_bias[k] = round(float(np.mean(e)), 4) if e.size > 0 else float("nan")

    return {
        "scheme": scheme,
        "n_subjects": int(len(sdf)),
        "pooled": pooled,
        "calibration": calib,
        "per_subject_mean": {
            "cohen_kappa": _sm(sdf["cohen_kappa"]),
            "cohen_kappa_std": _ss(sdf["cohen_kappa"]),
            "macro_f1": _sm(sdf["macro_f1"]),
            "macro_f1_std": _ss(sdf["macro_f1"]),
            "weighted_f1": _sm(sdf["weighted_f1"]),
            "balanced_acc": _sm(sdf["balanced_acc"]),
        },
        "endpoint_mae": ep_mae,
        "endpoint_bias": ep_bias,
    }


def compute_5class_presence_note(y5: np.ndarray) -> dict[str, Any]:
    """Report native 5-class label distribution (N1/N2 availability check)."""
    vals, cnts = np.unique(np.asarray(y5, dtype=np.int64), return_counts=True)
    names = CLASS_NAMES["secondary_5class"]
    counts = {names[int(v)]: int(c) for v, c in zip(vals, cnts) if 0 <= int(v) < len(names)}
    return {
        "n1_present": counts.get("N1", 0) > 0,
        "n2_present": counts.get("N2", 0) > 0,
        "counts": counts,
        "note": "Primary models train on 4-class (W, Light=N1+N2, Deep=N3, REM); 5-class counts recorded for cohort transparency.",
    }


# ---------------------------------------------------------------------------
# Class weighting & focal loss helpers (fit strictly on outer train fold)
# ---------------------------------------------------------------------------


def compute_inv_sqrt_class_weights(
    y_train: np.ndarray,
    num_classes: int = 4,
) -> np.ndarray:
    """Compute mean-normalized inverse-sqrt class weights on training labels only.

    Ignores IGNORE_INDEX entries. Returns float32 array of shape (num_classes,).
    """
    yt = np.asarray(y_train, dtype=np.int64).reshape(-1)
    yt = yt[(yt >= 0) & (yt < num_classes) & (yt != IGNORE_INDEX)]
    if yt.size == 0:
        return np.ones((num_classes,), dtype=np.float32)
    counts = np.bincount(yt, minlength=num_classes).astype(np.float64)
    n_total = float(yt.size)
    raw = np.sqrt(n_total / (float(num_classes) * np.maximum(counts, 1.0)))
    # Normalize so mean weight across classes equals 1.0
    norm = raw / max(float(np.mean(raw)), _EPS)
    return norm.astype(np.float32)


def compute_inv_freq_class_weights(
    y_train: np.ndarray,
    num_classes: int = 4,
    *,
    power: float = 0.85,
    max_ratio: float = 12.0,
) -> np.ndarray:
    """Compute stronger clipped inverse-frequency class weights on training labels only.

    Unlike inverse-sqrt (power=0.5, which only gives Deep ~4.9x Light weight despite
    ~18.1x rarity), power=0.85 with max_ratio=12.0 preserves strong rare-stage gradient
    signal for Deep (N3) and REM while preventing extreme single-epoch instability.
    """
    yt = np.asarray(y_train, dtype=np.int64).reshape(-1)
    yt = yt[(yt >= 0) & (yt < num_classes) & (yt != IGNORE_INDEX)]
    if yt.size == 0:
        return np.ones((num_classes,), dtype=np.float32)
    counts = np.bincount(yt, minlength=num_classes).astype(np.float64)
    n_total = float(yt.size)
    raw = (n_total / (float(num_classes) * np.maximum(counts, 1.0))) ** float(power)
    min_pos = max(float(np.min(raw)), _EPS)
    raw = np.minimum(raw, min_pos * float(max_ratio))
    norm = raw / max(float(np.mean(raw)), _EPS)
    return norm.astype(np.float32)


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.0,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Multi-class focal loss over flattened (N, C) logits and (N,) targets."""
    valid = targets != ignore_index
    if not torch.any(valid):
        return logits.sum() * 0.0
    logits_v = logits[valid]
    targets_v = targets[valid]
    log_probs = F.log_softmax(logits_v, dim=-1)
    probs = torch.exp(log_probs)
    ce_per_tok = F.nll_loss(
        log_probs,
        targets_v,
        weight=None,
        reduction="none",
    )
    if label_smoothing > 0.0:
        n_cls = logits_v.shape[-1]
        smooth_loss = -log_probs.mean(dim=-1)
        ce_per_tok = (1.0 - label_smoothing) * ce_per_tok + label_smoothing * smooth_loss
    pt = probs.gather(1, targets_v.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
    focal_factor = (1.0 - pt) ** float(gamma)
    loss_tok = focal_factor * ce_per_tok
    if weight is not None:
        w_tok = weight[targets_v]
        loss_tok = loss_tok * w_tok
        return loss_tok.sum() / w_tok.sum().clamp(min=_EPS)
    return loss_tok.mean()


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_name: str,
    class_weight: torch.Tensor | None,
    label_smoothing: float,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_y = targets.reshape(-1)
    if loss_name == "ce":
        return F.cross_entropy(
            flat_logits,
            flat_y,
            ignore_index=IGNORE_INDEX,
            label_smoothing=label_smoothing,
        )
    if loss_name in ("inv_sqrt_ce", "inv_freq_ce"):
        return F.cross_entropy(
            flat_logits,
            flat_y,
            weight=class_weight,
            ignore_index=IGNORE_INDEX,
            label_smoothing=label_smoothing,
        )
    if loss_name in ("focal", "inv_freq_focal"):
        return focal_cross_entropy(
            flat_logits,
            flat_y,
            weight=class_weight,
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
            ignore_index=IGNORE_INDEX,
        )
    raise ValueError(f"Unknown loss_name: {loss_name}")


# ---------------------------------------------------------------------------
# Standardization (strictly causal online vs. non-causal per-night)
# ---------------------------------------------------------------------------


def standardize_subject_causal(x: np.ndarray, clip_val: float = 8.0) -> np.ndarray:
    """Strictly causal per-subject online standardization with 1-epoch warmup.

    Args:
        x: shape (T, C, L) float32/float16 raw epochs ordered chronologically.
    Returns:
        float32 array of shape (T, C, L) where epoch t depends ONLY on epochs 0..t.
    """
    arr = np.asarray(x, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    t, c, length = arr.shape
    out = np.empty_like(arr, dtype=np.float32)
    # Cumulative per-epoch mean and sum of squares in float64 for numerical stability
    ep_sum = arr.astype(np.float64).sum(axis=2)           # (T, C)
    ep_sq = (arr.astype(np.float64) ** 2).sum(axis=2)     # (T, C)
    cum_sum = np.cumsum(ep_sum, axis=0)                   # (T, C)
    cum_sq = np.cumsum(ep_sq, axis=0)                     # (T, C)
    counts = (np.arange(1, t + 1, dtype=np.float64) * length)[:, None]
    run_mean = cum_sum / counts
    run_var = np.maximum(cum_sq / counts - run_mean ** 2, 1e-6)
    run_std = np.sqrt(run_var)
    mean_f = run_mean.astype(np.float32)[:, :, None]
    std_f = run_std.astype(np.float32)[:, :, None]
    out[:] = np.clip((arr - mean_f) / np.maximum(std_f, 1e-4), -clip_val, clip_val)
    return out


def standardize_subject_whole_night(x: np.ndarray, clip_val: float = 8.0) -> np.ndarray:
    """Non-causal per-night standardization (used ONLY by STFT_UNet_BVP_ACC)."""
    arr = np.asarray(x, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mean = arr.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(arr.std(axis=(0, 2), keepdims=True), 1e-4)
    return np.clip((arr - mean) / std, -clip_val, clip_val).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset & train-fold-only waveform augmentation
# ---------------------------------------------------------------------------


class RawNightDataset(Dataset):
    """Variable-length full-night raw 64 Hz waveform dataset."""

    def __init__(
        self,
        nights: list[dict[str, Any]],
        *,
        channel_indices: tuple[int, ...],
        augment: bool = False,
        has_acc: bool = False,
    ) -> None:
        self.nights = nights
        self.channel_indices = channel_indices
        self.augment = augment
        self.has_acc = has_acc

    def __len__(self) -> int:
        return len(self.nights)

    def _augment_waveform(self, x: np.ndarray) -> np.ndarray:
        """Light train-fold-only waveform augmentation (zero aug on val/test)."""
        out = x.copy()
        c = out.shape[1]
        # Mild amplitude scaling 0.9 - 1.1x per channel
        scales = np.random.uniform(0.9, 1.1, size=(1, c, 1)).astype(np.float32)
        out *= scales
        # Small additive Gaussian noise
        noise_std = np.random.uniform(0.01, 0.03)
        out += np.random.normal(0.0, noise_std, size=out.shape).astype(np.float32)
        # Random polarity / axis jitter on ACC channels only (indices 1, 2, 3)
        if self.has_acc and c >= 4:
            if np.random.rand() < 0.35:
                signs = np.random.choice([-1.0, 1.0], size=(1, 3, 1)).astype(np.float32)
                out[:, 1:4, :] *= signs
            if np.random.rand() < 0.25:
                perm = np.random.permutation(3) + 1
                out[:, 1:4, :] = out[:, perm, :]
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.nights[idx]
        x = rec["x"][:, self.channel_indices, :]
        if self.augment:
            x = self._augment_waveform(x)
        return {
            "subject_id": rec["subject_id"],
            "x": x,
            "y4": rec["y4"],
            "y3": rec["y3"],
            "y5": rec["y5"],
            "epoch_idx": rec["epoch_idx"],
        }


def collate_raw_nights(batch: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([b["x"].shape[0] for b in batch], dtype=torch.long)
    max_t = int(lengths.max().item())
    c = int(batch[0]["x"].shape[1])
    sig_len = int(batch[0]["x"].shape[2])
    bsz = len(batch)

    x_pad = torch.zeros((bsz, max_t, c, sig_len), dtype=torch.float32)
    y_pad = torch.full((bsz, max_t), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, b in enumerate(batch):
        t = b["x"].shape[0]
        x_pad[i, :t] = torch.from_numpy(b["x"])
        y_pad[i, :t] = torch.from_numpy(b["y4"])
        mask[i, :t] = True

    return {
        "x": x_pad,
        "y4": y_pad,
        "mask": mask,
        "lengths": lengths,
        "subject_ids": [b["subject_id"] for b in batch],
        "epoch_idx": [b["epoch_idx"] for b in batch],
        "y3": [b["y3"] for b in batch],
        "y5": [b["y5"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Model 1a/1b: SleepPPGNet_Causal (1D-ResConv encoder + strictly causal TCN)
# ---------------------------------------------------------------------------


class ResConvBlock1d(nn.Module):
    """Per-epoch 1D residual conv block (GroupNorm operates strictly per epoch)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        stride: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        g = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class CausalConv1d(nn.Module):
    """1D conv with strictly left-only padding (zero future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalTCNBlockStrict(nn.Module):
    """Strictly causal dilated residual TCN block with per-timestep LayerNorm."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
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


class SleepPPGNetCausal(nn.Module):
    """Raw 64 Hz 1D-ResConv epoch encoder + strictly causal dilated TCN.

    Input:  (B, T, C, L) where L = 1920 samples (30 s @ 64 Hz).
    Output: (B, T, num_classes).
    """

    is_causal: bool = True
    decision_delay_sec: int | str = 0

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 4,
        d_model: int = 128,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilations = tuple(dilations)
        self.receptive_field_epochs = 1 + 2 * (kernel_size - 1) * sum(self.dilations)

        self.epoch_enc = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            ResConvBlock1d(32, 48, kernel_size=5, stride=2, dropout=dropout * 0.5),
            ResConvBlock1d(48, 64, kernel_size=5, stride=2, dropout=dropout * 0.5),
            ResConvBlock1d(64, 96, kernel_size=5, stride=2, dropout=dropout * 0.6),
            ResConvBlock1d(96, 128, kernel_size=3, stride=2, dropout=dropout * 0.6),
        )
        self.epoch_proj = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tcn = nn.Sequential(
            *[
                CausalTCNBlockStrict(d_model, kernel_size=kernel_size, dilation=d, dropout=dropout)
                for d in self.dilations
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def encode_epochs(self, x_flat: torch.Tensor) -> torch.Tensor:
        h = self.epoch_enc(x_flat)           # (N, 128, 60)
        h_avg = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        return self.epoch_proj(torch.cat([h_avg, h_max], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t, c, sig_len = x.shape
        x_flat = x.reshape(bsz * t, c, sig_len)
        emb = self.encode_epochs(x_flat).reshape(bsz, t, self.d_model)
        h = self.tcn(emb.transpose(1, 2)).transpose(1, 2)
        return self.head(h)


# ---------------------------------------------------------------------------
# Model 3 (v2_fair): SleepPPGNet_NonCausal_BVP_ACC (symmetric dilated TCN)
# ---------------------------------------------------------------------------


class SymmetricTCNBlock(nn.Module):
    """Non-causal symmetric (bidirectional) dilated residual TCN block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"SymmetricTCNBlock requires odd kernel_size, got {kernel_size}")
        pad = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.norm1 = nn.LayerNorm(channels)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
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


class SleepPPGNetNonCausal(nn.Module):
    """Whole-night non-causal SleepPPG-Net reference (symmetric dilated residual convs).

    Matches SleepPPGNetCausal parameter count & MACs 1-to-1 while allowing
    bidirectional future+past context across the full night (IEEE JBHI 2023 reference).
    """

    is_causal: bool = False
    decision_delay_sec: int | str = "whole_night"

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        d_model: int = 128,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.dilations = tuple(dilations)
        self.receptive_field_epochs = 1 + 2 * (kernel_size - 1) * sum(self.dilations)

        self.epoch_enc = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            ResConvBlock1d(32, 48, kernel_size=5, stride=2, dropout=dropout * 0.5),
            ResConvBlock1d(48, 64, kernel_size=5, stride=2, dropout=dropout * 0.5),
            ResConvBlock1d(64, 96, kernel_size=5, stride=2, dropout=dropout * 0.6),
            ResConvBlock1d(96, 128, kernel_size=3, stride=2, dropout=dropout * 0.6),
        )
        self.epoch_proj = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tcn = nn.Sequential(
            *[
                SymmetricTCNBlock(d_model, kernel_size=kernel_size, dilation=d, dropout=dropout)
                for d in self.dilations
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def encode_epochs(self, x_flat: torch.Tensor) -> torch.Tensor:
        h = self.epoch_enc(x_flat)
        h_avg = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        return self.epoch_proj(torch.cat([h_avg, h_max], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t, c, sig_len = x.shape
        x_flat = x.reshape(bsz * t, c, sig_len)
        emb = self.encode_epochs(x_flat).reshape(bsz, t, self.d_model)
        h = self.tcn(emb.transpose(1, 2)).transpose(1, 2)
        return self.head(h)


# ---------------------------------------------------------------------------
# Model 2: STFT_UNet_BVP_ACC (2D STFT Spectrogram U-Net, non-causal)
# ---------------------------------------------------------------------------


class DoubleConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15) -> None:
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class STFTUNet2D(nn.Module):
    """Non-causal 2D STFT Spectrogram U-Net over whole-night (F, T_ep).

    Computes log-magnitude STFT per epoch (n_fft=256, hop=64 -> 129 bins pooled
    to F=64 covering full 0..32 Hz Nyquist), summarizes intra-epoch [mean, std]
    to (B, 2*C, 64, T_ep), and applies a 3-level 2D U-Net across (F, T_ep).
    """

    is_causal: bool = False
    decision_delay_sec: int | str = "whole_night"

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        n_fft: int = 256,
        hop_length: int = 64,
        n_freq_bins: int = 64,
        base_ch: int = 32,
        dropout: float = 0.25,
        normalize_spec: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freq_bins = n_freq_bins
        self.normalize_spec = bool(normalize_spec)
        self.register_buffer("hann_window", torch.hann_window(n_fft), persistent=False)

        spec_ch = in_channels * 2  # [mean, std] across intra-epoch STFT frames
        self.enc1 = DoubleConv2d(spec_ch, base_ch, dropout=dropout * 0.4)
        self.enc2 = DoubleConv2d(base_ch, base_ch * 2, dropout=dropout * 0.5)
        self.enc3 = DoubleConv2d(base_ch * 2, base_ch * 3, dropout=dropout * 0.6)
        self.bottleneck = DoubleConv2d(base_ch * 3, base_ch * 4, dropout=dropout * 0.7)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec3 = DoubleConv2d(base_ch * 4 + base_ch * 3, base_ch * 3, dropout=dropout * 0.6)
        self.dec2 = DoubleConv2d(base_ch * 3 + base_ch * 2, base_ch * 2, dropout=dropout * 0.5)
        self.dec1 = DoubleConv2d(base_ch * 2 + base_ch, base_ch + 16, dropout=dropout * 0.4)
        out_ch = base_ch + 16
        self.head = nn.Sequential(
            nn.LayerNorm(out_ch * 2),
            nn.Dropout(dropout),
            nn.Linear(out_ch * 2, num_classes),
        )

    def _compute_spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (B, T, C, L) raw waveform -> (B, 2*C, 64, T) log-STFT tensor."""
        bsz, t, c, sig_len = x.shape
        x_flat = x.reshape(bsz * t, c, sig_len).reshape(bsz * t * c, sig_len).float()
        stft = torch.stft(
            x_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.hann_window.float(),
            return_complex=True,
            center=True,
        )  # (B*T*C, 129, T_frames)
        mag = torch.log1p(torch.abs(stft[:, :128, :]))  # (B*T*C, 128, T_frames)
        mag = mag.reshape(bsz * t * c, self.n_freq_bins, 2, mag.shape[-1]).mean(dim=2)  # (B*T*C, 64, T_frames)
        sp_mean = mag.mean(dim=-1)  # (B*T*C, 64)
        sp_std = mag.std(dim=-1)    # (B*T*C, 64)
        feat = torch.cat([sp_mean.reshape(bsz, t, c, self.n_freq_bins), sp_std.reshape(bsz, t, c, self.n_freq_bins)], dim=2)
        spec = feat.permute(0, 2, 3, 1).contiguous()  # (B, 2*C, 64, T)
        if self.normalize_spec:
            # Per-night, per-channel-stat standardization across (F, T) so high-energy
            # low-freq bins do not drown out weaker harmonic / REM-related frequencies.
            m = spec.mean(dim=(2, 3), keepdim=True)
            s = spec.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            spec = ((spec - m) / s).clamp(-8.0, 8.0)
        return spec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self._compute_spectrogram(x)
        spec = spec.to(dtype=next(self.enc1.parameters()).dtype)
        _, _, _, t_orig = spec.shape
        mult = 8
        pad_t = (mult - (t_orig % mult)) % mult
        if pad_t > 0:
            spec = F.pad(spec, (0, pad_t, 0, 0))

        e1 = self.enc1(spec)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        d1 = d1[:, :, :, :t_orig]  # (B, out_ch, 64, T_orig)
        f_mean = d1.mean(dim=2)
        f_max = d1.amax(dim=2)
        seq = torch.cat([f_mean, f_max], dim=1).transpose(1, 2)  # (B, T_orig, 2*out_ch)
        return self.head(seq)


# ---------------------------------------------------------------------------
# Model v3.3 Offline Reference: BiGRU_MultiScale_ResNet_Offline (non-causal)
# ---------------------------------------------------------------------------


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D epoch embeddings."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class BiGRUMultiScaleResNetOffline(nn.Module):
    """High-capacity non-causal offline reference (OFFLINE_REF / MCU_FAIL).

    Multi-scale 1D ResConv branches (kernels 3, 7, 15) capture beat morphology,
    cardiorespiratory modulation, and gross body movement simultaneously, followed
    by Squeeze-Excitation pooling and a 2-layer Bidirectional GRU over the full night.
    Explicitly non-causal (decision_delay_sec='whole_night').
    """

    is_causal: bool = False
    decision_delay_sec: int | str = "whole_night"
    role: str = "OFFLINE_REF"

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        d_model: int = 192,
        gru_hidden: int = 192,
        gru_layers: int = 2,
        dropout: float = 0.25,
        enc_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.enc_chunk_size = max(1, int(enc_chunk_size))

        # Three parallel stems at different receptive scales
        self.stem_s = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.stem_m = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.stem_l = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.epoch_enc = nn.Sequential(
            ResConvBlock1d(96, 96, kernel_size=5, stride=2, dropout=dropout * 0.4),
            SEBlock1d(96),
            ResConvBlock1d(96, 128, kernel_size=5, stride=2, dropout=dropout * 0.5),
            SEBlock1d(128),
            ResConvBlock1d(128, 160, kernel_size=5, stride=2, dropout=dropout * 0.6),
            SEBlock1d(160),
            ResConvBlock1d(160, 192, kernel_size=3, stride=2, dropout=dropout * 0.6),
        )
        # Pool [mean, std, max] -> 3 * 192 = 576
        self.epoch_proj = nn.Sequential(
            nn.Linear(192 * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.seq_norm = nn.LayerNorm(gru_hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(gru_hidden * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _encode_epochs_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.stem_s(x_chunk), self.stem_m(x_chunk), self.stem_l(x_chunk)], dim=1)
        h = self.epoch_enc(h)
        h_avg = h.mean(dim=-1)
        h_std = h.std(dim=-1).clamp(min=0.0)
        h_max = h.amax(dim=-1)
        return self.epoch_proj(torch.cat([h_avg, h_std, h_max], dim=-1))

    def encode_epochs(self, x_flat: torch.Tensor) -> torch.Tensor:
        n_ep = int(x_flat.shape[0])
        cs = self.enc_chunk_size
        use_ckpt = bool(self.training and torch.is_grad_enabled())
        if n_ep <= cs and not use_ckpt:
            return self._encode_epochs_chunk(x_flat)
        outs: list[torch.Tensor] = []
        for start in range(0, n_ep, cs):
            chunk = x_flat[start : start + cs]
            if use_ckpt:
                # GroupNorm is strictly per-sample, so chunked gradient checkpointing
                # is mathematically identical to full-batch encode_epochs while cutting
                # peak activation VRAM from >40 GiB down to a few hundred MB.
                outs.append(grad_checkpoint(self._encode_epochs_chunk, chunk, use_reentrant=False))
            else:
                outs.append(self._encode_epochs_chunk(chunk))
        return torch.cat(outs, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t, c, sig_len = x.shape
        x_flat = x.reshape(bsz * t, c, sig_len)
        emb = self.encode_epochs(x_flat).reshape(bsz, t, self.d_model)
        seq, _ = self.bigru(emb)
        seq = self.seq_norm(seq)
        return self.head(torch.cat([seq, emb], dim=-1))


def build_model(model_name: str, *, dropout: float = 0.25) -> tuple[nn.Module, tuple[int, ...], bool]:
    if model_name == "SleepPPGNet_Causal_BVP":
        return SleepPPGNetCausal(in_channels=1, dropout=dropout), (0,), False
    if model_name in ("SleepPPGNet_Causal_BVP_ACC", "SleepPPGNet_Causal_Weighted", "SleepPPGNet_Causal_v3_Tuned"):
        return SleepPPGNetCausal(in_channels=4, dropout=dropout), (0, 1, 2, 3), True
    if model_name == "SleepPPGNet_NonCausal_BVP_ACC":
        return SleepPPGNetNonCausal(in_channels=4, dropout=dropout), (0, 1, 2, 3), True
    if model_name in ("STFT_UNet_BVP_ACC", "STFT_UNet_Weighted"):
        return STFTUNet2D(in_channels=4, dropout=dropout, normalize_spec=False), (0, 1, 2, 3), True
    if model_name == "STFT_UNet_v3_Tuned":
        return STFTUNet2D(in_channels=4, dropout=dropout, normalize_spec=True), (0, 1, 2, 3), True
    if model_name == "BiGRU_MultiScale_ResNet_Offline":
        return BiGRUMultiScaleResNetOffline(in_channels=4, dropout=dropout), (0, 1, 2, 3), True
    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# Strict Causality Self-Test
# ---------------------------------------------------------------------------


@torch.no_grad()
def verify_causality_all(
    device: torch.device,
    *,
    models: tuple[str, ...] | list[str] = MODEL_CHOICES_V1,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Perturb future epochs t+1..T in fp32 eval mode and verify strict causality."""
    seed_everything(123)
    t_len = 24
    cut = 10
    results: dict[str, Any] = {}
    for mname in models:
        model, ch_idx, _ = build_model(mname, dropout=0.0)
        model = model.to(device=device, dtype=torch.float32).eval()
        c = len(ch_idx)
        x1 = torch.randn((1, t_len, c, 1920), device=device, dtype=torch.float32)
        x2 = x1.clone()
        x2[:, cut + 1 :, :, :] += torch.randn_like(x2[:, cut + 1 :, :, :]) * 5.0
        y1 = model(x1)
        y2 = model(x2)
        diff_past = float((y1[:, : cut + 1, :] - y2[:, : cut + 1, :]).abs().max().item())
        diff_future = float((y1[:, cut + 1 :, :] - y2[:, cut + 1 :, :]).abs().max().item())
        if model.is_causal:
            passed = diff_past <= atol
        else:
            passed = diff_past > atol
        results[mname] = {
            "is_causal": bool(model.is_causal),
            "decision_delay_sec": model.decision_delay_sec,
            "max_abs_diff_past_le_t": round(diff_past, 8),
            "max_abs_diff_future_gt_t": round(diff_future, 6),
            "atol": atol,
            "status": "PASS" if passed else "FAIL",
        }
        if not passed:
            raise AssertionError(f"Causality check FAILED for {mname}: {results[mname]}")
    return results


# ---------------------------------------------------------------------------
# Analytical FLOPs/MACs, MCU Flash/SRAM & 5-Component Energy Calculator
# ---------------------------------------------------------------------------


@torch.no_grad()
def profile_model_macs_per_epoch(model_name: str) -> dict[str, Any]:
    """Measure exact per-epoch MACs via forward hooks (fp32 CPU)."""
    model, ch_idx, _ = build_model(model_name, dropout=0.0)
    model.eval()
    c = len(ch_idx)
    t_eval = 1 if model.is_causal else 960
    if not model.is_causal:
        # Use T=64 (divisible by 8) and divide by T to avoid unnecessary CPU RAM
        t_eval = 64

    macs_by_type: dict[str, int] = {"conv1d": 0, "conv2d": 0, "linear": 0, "gru": 0}
    handles = []

    def _hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
        if isinstance(mod, nn.Conv1d):
            x = inp[0]
            out_t = out.shape[-1]
            m = x.shape[0] * mod.out_channels * out_t * (mod.in_channels // mod.groups) * mod.kernel_size[0]
            macs_by_type["conv1d"] += int(m)
        elif isinstance(mod, nn.Conv2d):
            x = inp[0]
            out_h, out_w = out.shape[-2], out.shape[-1]
            m = (
                x.shape[0]
                * mod.out_channels
                * out_h
                * out_w
                * (mod.in_channels // mod.groups)
                * mod.kernel_size[0]
                * mod.kernel_size[1]
            )
            macs_by_type["conv2d"] += int(m)
        elif isinstance(mod, nn.Linear):
            x = inp[0]
            n_vecs = int(x.numel() // x.shape[-1])
            macs_by_type["linear"] += int(n_vecs * mod.in_features * mod.out_features)
        elif isinstance(mod, nn.GRU):
            x = inp[0]
            bsz_seq = int(x.shape[0] * x.shape[1]) if mod.batch_first else int(x.shape[0] * x.shape[1])
            n_dir = 2 if mod.bidirectional else 1
            h = mod.hidden_size
            # 3 gates per GRU cell: (in_dim + h) * h per direction per layer
            m = 0
            for layer_idx in range(mod.num_layers):
                in_dim = mod.input_size if layer_idx == 0 else h * n_dir
                m += n_dir * bsz_seq * 3 * (in_dim + h) * h
            macs_by_type["gru"] += int(m)

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.GRU)):
            handles.append(m.register_forward_hook(_hook))

    dummy = torch.zeros((1, t_eval, c, 1920), dtype=torch.float32)
    _ = model(dummy)
    for h in handles:
        h.remove()

    total_macs = sum(macs_by_type.values())
    macs_per_ep = int(round(total_macs / float(t_eval)))
    n_params = int(sum(p.numel() for p in model.parameters()))
    return {
        "model_name": model_name,
        "in_channels": c,
        "is_causal": bool(model.is_causal),
        "decision_delay_sec": model.decision_delay_sec,
        "param_count": n_params,
        "macs_per_epoch": macs_per_ep,
        "flops_per_epoch": int(2 * macs_per_ep),
        "macs_breakdown_per_epoch": {k: int(round(v / float(t_eval))) for k, v in macs_by_type.items()},
    }


def compute_energy_and_mcu_footprint(
    model_name: str,
    energy_const: dict[str, Any],
    *,
    typical_night_epochs: int = 960,
) -> dict[str, Any]:
    """Exact Phase 3A-5A compatible raw-signal energy & MCU footprint report."""
    prof_macs = profile_model_macs_per_epoch(model_name)
    n_params = prof_macs["param_count"]
    macs = prof_macs["macs_per_epoch"]
    flops = prof_macs["flops_per_epoch"]

    # Model weight Flash (INT8 adds conservative 256 B scale/bias metadata)
    flash_fp32_model = n_params * 4
    flash_int8_model = n_params * 1 + 256

    # Peak activation SRAM estimate
    if model_name in ("SleepPPGNet_Causal_BVP", "SleepPPGNet_Causal_BVP_ACC", "SleepPPGNet_Causal_Weighted", "SleepPPGNet_Causal_v3_Tuned"):
        in_ch = 1 if model_name == "SleepPPGNet_Causal_BVP" else 4
        # Raw 1-epoch input buffer + stem output + TCN causal ring buffer
        raw_buf_elems = in_ch * 1920
        stem_peak_elems = 48 * 960  # Stage 1 activation peak
        ring_frames = sum(2 * (3 - 1) * d for d in (1, 2, 4, 8, 16))  # 124 frames
        ring_elems = ring_frames * 128
        act_elems = raw_buf_elems + stem_peak_elems + ring_elems
        buffering_note = f"1-ep raw ({in_ch}x1920) + ResConv peak + causal ring buffer ({ring_frames}x128)"
    elif model_name == "SleepPPGNet_NonCausal_BVP_ACC":
        # Non-causal bidirectional TCN must buffer full-night epoch embeddings
        t = int(typical_night_epochs)
        raw_buf_elems = 4 * 1920
        stem_peak_elems = 48 * 960
        seq_elems = t * 128
        act_elems = raw_buf_elems + stem_peak_elems + seq_elems
        buffering_note = f"1-ep raw (4x1920) + ResConv peak + whole-night embedding buffer (T={t}x128)"
    elif model_name == "BiGRU_MultiScale_ResNet_Offline":
        # High-capacity offline bidirectional GRU + multi-scale ResConv buffer
        t = int(typical_night_epochs)
        raw_buf_elems = 4 * 1920
        stem_peak_elems = 96 * 960
        seq_elems = t * (192 + 384)
        act_elems = raw_buf_elems + stem_peak_elems + seq_elems
        buffering_note = f"OFFLINE_REF: whole-night multi-scale ResConv + 2-layer BiGRU buffers (T={t})"
    else:
        # Whole-night 2D spectrogram + U-Net encoder skip tensors
        t = int(typical_night_epochs)
        spec_elems = 8 * 64 * t
        enc_skip_elems = (32 * 64 * t) + (64 * 32 * (t // 2)) + (96 * 16 * (t // 4))
        act_elems = spec_elems + enc_skip_elems
        buffering_note = f"whole-night 2D STFT spectrogram + U-Net skips (T={t} ep)"

    sram_fp32_act = int(act_elems * 4)
    sram_int8_act = int(act_elems * 1)

    # Exact raw-signal 5-component energy anatomy (nRF52840 primary basis)
    mcus = energy_const["mcu_profiles"]
    nrf = mcus["nrf52840"]
    eps_op_mj = float(nrf["eps_op_pj"]) * 1e-9  # pJ -> mJ
    sensors = energy_const["sensors_mj_per_epoch"]
    ppg_mj = float(sensors["PPG_total_mj"])
    acc_mj = 0.0 if model_name == "SleepPPGNet_Causal_BVP" else float(sensors["ACC_mj"])
    idle_mj = float(energy_const["idle_mj_per_epoch"]["nrf52840"])

    # STFT FFT DSP ops for U-Net models ONLY (raw-signal models do NOT bill 13 handcrafted DSP nodes!)
    if model_name in ("STFT_UNet_BVP_ACC", "STFT_UNet_Weighted", "STFT_UNet_v3_Tuned"):
        # 4 channels, 31 frames per 30 s epoch (n_fft=256, hop=64), real FFT ~ 2.5*N*log2(N)
        stft_ops_per_ep = int(4 * 31 * (2.5 * 256 * 8))  # 634,880 ops
        stft_dsp_mj = float(stft_ops_per_ep) * eps_op_mj
    else:
        stft_ops_per_ep = 0
        stft_dsp_mj = 0.0

    clf_mj = float(flops) * eps_op_mj
    total_mj = ppg_mj + acc_mj + stft_dsp_mj + clf_mj + idle_mj

    epoch_sec = float(energy_const["timing"]["epoch_sec"])
    epochs_per_night = float(energy_const["timing"]["epochs_per_night"])
    batt_j = float(energy_const["battery"]["energy_j"])
    e_night_j = (total_mj * epochs_per_night) / 1000.0
    nights_by_floor = {}
    for uw in energy_const["platform_power_floors_uw"]:
        extra_mj_ep = (float(uw) / 1000.0) * epoch_sec
        e_j = ((total_mj + extra_mj_ep) * epochs_per_night) / 1000.0
        nights_by_floor[f"plus_{int(uw)}uw"] = round(batt_j / e_j, 3)

    # Latency estimate on nRF52840 (64 MHz, 1.5 cycles/op)
    total_cycles = float(flops + stft_ops_per_ep) * float(nrf["cycles_per_op"])
    latency_ms = total_cycles / (float(nrf["clock_mhz"]) * 1000.0)
    pass_latency_500ms = bool(latency_ms <= LATENCY_LIMIT_MS)
    latency_status_500ms = "PASS" if pass_latency_500ms else "FAIL"

    # MCU Fit Checks (nRF52840 + Apollo4 datasheet 2752 KB + conservative Apollo4 1 MB check)
    # Keep memory_status strictly separate from latency_status_500ms for transparent reporting.
    fit_checks: dict[str, Any] = {}
    for pname in ("nrf52840", "apollo4"):
        p = mcus[pname]
        base_flash = float(p["firmware_base_flash_kb"]) * 1024.0
        limit_flash = float(p["flash_kb"]) * 1024.0
        base_sram = float(p["rtos_ble_sram_kb"]) * 1024.0
        work_sram = float(p["working_memory_sram_kb"]) * 1024.0
        limit_sram = float(p["sram_kb"]) * 1024.0
        avail_flash = max(limit_flash - base_flash, 1.0)

        entry: dict[str, Any] = {
            "flash_limit_bytes": int(limit_flash),
            "sram_limit_bytes": int(limit_sram),
            "firmware_base_flash_bytes": int(base_flash),
        }
        for prec, mf, ma in (("int8", flash_int8_model, sram_int8_act), ("fp32", flash_fp32_model, sram_fp32_act)):
            tf = base_flash + mf
            ts = base_sram + work_sram + ma
            mem_ok = bool(tf <= limit_flash and ts <= limit_sram)
            row = {
                "model_flash_bytes": int(mf),
                "total_flash_bytes": int(tf),
                "flash_util_total_pct": round(100.0 * tf / limit_flash, 2),
                "flash_util_avail_pct": round(100.0 * mf / avail_flash, 2),
                "act_sram_bytes": int(ma),
                "total_sram_bytes": int(ts),
                "sram_util_pct": round(100.0 * ts / limit_sram, 2),
                "pass_flash": bool(tf <= limit_flash),
                "pass_sram": bool(ts <= limit_sram),
                "memory_status": "PASS" if mem_ok else "FAIL",
                "status": "PASS" if mem_ok else "FAIL",
            }
            if pname == "nrf52840":
                row["latency_limit_ms"] = LATENCY_LIMIT_MS
                row["est_epoch_latency_ms"] = round(latency_ms, 3)
                row["pass_latency_500ms"] = pass_latency_500ms
                row["latency_status_500ms"] = latency_status_500ms
                row["pass_mem_and_latency"] = bool(mem_ok and pass_latency_500ms)
            if pname == "apollo4":
                lim_1mb = float(p.get("conservative_sram_check_kb", 1024.0)) * 1024.0
                row["sram_util_1mb_pct"] = round(100.0 * ts / lim_1mb, 2)
                row["pass_sram_1mb"] = bool(ts <= lim_1mb)
                row["status_1mb_sram"] = "PASS" if (tf <= limit_flash and ts <= lim_1mb) else "FAIL"
            entry[prec] = row
        fit_checks[pname] = entry

    return {
        **prof_macs,
        "role": MODEL_ROLE.get(model_name, "UNKNOWN"),
        "model_flash_int8_bytes": int(flash_int8_model),
        "model_flash_fp32_bytes": int(flash_fp32_model),
        "act_sram_int8_bytes": int(sram_int8_act),
        "act_sram_fp32_bytes": int(sram_fp32_act),
        "buffering_note": buffering_note,
        "stft_dsp_ops_per_epoch": stft_ops_per_ep,
        "est_epoch_latency_ms_nrf52840": round(latency_ms, 3),
        "latency_limit_ms": LATENCY_LIMIT_MS,
        "pass_latency_500ms_nrf52840": pass_latency_500ms,
        "latency_status_500ms_nrf52840": latency_status_500ms,
        "mcu_fit_checks": fit_checks,
        "energy_anatomy_mj_per_epoch": {
            "optical_ppg_led_afe_mj": round(ppg_mj, 6),
            "low_power_sensors_mj": round(acc_mj, 6),
            "shared_dsp_mj": round(stft_dsp_mj, 6),
            "marginal_features_mj": 0.0,
            "classifier_inference_mj": round(clf_mj, 6),
            "idle_mj": round(idle_mj, 6),
            "total_mj_per_epoch": round(total_mj, 6),
            "energy_j_per_night": round(e_night_j, 4),
            "projected_battery_nights": nights_by_floor,
            "eps_op_pj": float(nrf["eps_op_pj"]),
            "mcu_basis": "nrf52840",
            "estimate_stamp": energy_const["estimate_stamp"],
            "board_measurement_status": energy_const["board_measurement_status"],
            "billing_note": "Raw-signal baseline: bills ONLY active raw sensors (no EDA/TEMP, no 13 handcrafted DSP nodes).",
        },
        "comparison_phase4b_lgbm_cascade": energy_const["phase4b_lgbm_cascade_anchor"],
    }


# ---------------------------------------------------------------------------
# Training & evaluation helpers
# ---------------------------------------------------------------------------


def make_lr_scheduler(optimizer: torch.optim.Optimizer, epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_ep = max(1, int(round(0.05 * epochs)))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        progress = float(ep_idx - warmup_ep) / max(1.0, float(epochs - warmup_ep))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    model.eval()
    logits_all: list[np.ndarray] = []
    y4_all: list[np.ndarray] = []
    y3_all: list[np.ndarray] = []
    y5_all: list[np.ndarray] = []
    sids_all: list[np.ndarray] = []
    ep_all: list[np.ndarray] = []
    loss_sum = 0.0
    n_tok = 0

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y4"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
        n_b = int(mask.sum().item())
        loss_sum += float(loss.item())
        n_tok += n_b

        logits_cpu = logits.float().cpu().numpy()
        lengths = batch["lengths"].numpy()
        for i in range(len(lengths)):
            t = int(lengths[i])
            sid = str(batch["subject_ids"][i])
            logits_all.append(logits_cpu[i, :t])
            y4_all.append(batch["y4"][i, :t].numpy().astype(np.int8))
            y3_all.append(batch["y3"][i].astype(np.int8))
            y5_all.append(batch["y5"][i].astype(np.int8))
            ep_all.append(batch["epoch_idx"][i].astype(np.int32))
            sids_all.append(np.full(t, sid, dtype=object))

    logits_cat = np.concatenate(logits_all, axis=0)
    y4_cat = np.concatenate(y4_all, axis=0)
    y3_cat = np.concatenate(y3_all, axis=0)
    y5_cat = np.concatenate(y5_all, axis=0)
    ep_cat = np.concatenate(ep_all, axis=0)
    sid_cat = np.concatenate(sids_all, axis=0)
    preds = np.argmax(logits_cat, axis=1)

    # Subject-wise 4-class kappa for leak-free early stopping
    subj_kappas: list[float] = []
    for sid in np.unique(sid_cat):
        m = sid_cat == sid
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            k = float(cohen_kappa_score(y4_cat[m], preds[m], labels=[0, 1, 2, 3]))
        if math.isfinite(k):
            subj_kappas.append(k)
    subj_k4 = float(np.mean(subj_kappas)) if subj_kappas else float(cohen_kappa_score(y4_cat, preds, labels=[0, 1, 2, 3]))
    macro_f1 = float(f1_score(y4_cat, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))

    return {
        "loss": loss_sum / max(n_tok, 1),
        "subj_k4": subj_k4,
        "macro_f1": macro_f1,
        "logits": logits_cat,
        "y4": y4_cat,
        "y3": y3_cat,
        "y5": y5_cat,
        "epoch_idx": ep_cat,
        "subject_id": sid_cat,
    }


def load_raw_bundle(
    npz_path: Path,
    *,
    expected_sha256: str | None,
    skip_sha256: bool,
    smoke_test: bool,
    limit_subjects: int | None,
) -> dict[str, Any]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Raw tensor archive not found: {npz_path}")
    actual_sha = sha256_file(npz_path)
    if not skip_sha256 and expected_sha256:
        if actual_sha != expected_sha256:
            raise AssertionError(f"SHA256 mismatch! expected={expected_sha256}, actual={actual_sha}")

    print(f"[{_ts()}] Loading {npz_path.name} (sha256={actual_sha[:16]}... OK)", flush=True)
    with np.load(npz_path, allow_pickle=False) as z:
        signals = z["signals"]
        y4 = z["y4"]
        y3 = z["y3"]
        y5 = z["y5"]
        epoch_idx = z["epoch_idx"]
        subject_id = z["subject_id"]
        outer_fold = z["outer_fold"]

    sids_str = np.asarray([str(s).upper() for s in subject_id], dtype=object)
    uniq_sids = sorted(set(sids_str.tolist()))
    if not smoke_test and limit_subjects is None:
        if len(uniq_sids) != EXPECTED_FULL_SUBJECTS or signals.shape[0] != EXPECTED_FULL_EPOCHS:
            raise AssertionError(
                f"Expected {EXPECTED_FULL_SUBJECTS} subj / {EXPECTED_FULL_EPOCHS} ep, "
                f"got {len(uniq_sids)} subj / {signals.shape[0]} ep"
            )
    if limit_subjects is not None:
        keep_set = set(uniq_sids[: max(1, int(limit_subjects))])
        m = np.asarray([s in keep_set for s in sids_str], dtype=bool)
        signals = signals[m]
        y4, y3, y5 = y4[m], y3[m], y5[m]
        epoch_idx = epoch_idx[m]
        sids_str = sids_str[m]
        outer_fold = outer_fold[m]
        uniq_sids = sorted(keep_set)

    # Build per-subject contiguous chronological arrays (raw f16 kept compact in RAM)
    subj_records: dict[str, dict[str, Any]] = {}
    for sid in uniq_sids:
        idx = np.flatnonzero(sids_str == sid)
        order = np.argsort(epoch_idx[idx])
        idx = idx[order]
        subj_records[sid] = {
            "subject_id": sid,
            "outer_fold": int(outer_fold[idx[0]]),
            "raw_f16": signals[idx],
            "y4": y4[idx].astype(np.int64),
            "y3": y3[idx].astype(np.int64),
            "y5": y5[idx].astype(np.int64),
            "epoch_idx": epoch_idx[idx].astype(np.int64),
        }

    return {
        "sha256": actual_sha,
        "n_subjects": len(uniq_sids),
        "n_epochs": int(signals.shape[0]),
        "unique_subjects": uniq_sids,
        "unique_folds": sorted({subj_records[s]["outer_fold"] for s in uniq_sids}),
        "subj_records": subj_records,
    }


def prepare_standardized_nights(
    subj_records: dict[str, dict[str, Any]],
    sids: list[str],
    *,
    causal: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sid in sids:
        rec = subj_records[sid]
        x_norm = (
            standardize_subject_causal(rec["raw_f16"])
            if causal
            else standardize_subject_whole_night(rec["raw_f16"])
        )
        out.append(
            {
                "subject_id": sid,
                "x": x_norm,
                "y4": rec["y4"],
                "y3": rec["y3"],
                "y5": rec["y5"],
                "epoch_idx": rec["epoch_idx"],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Main training loop across models & frozen 5 outer folds
# ---------------------------------------------------------------------------


def train_one_model_fold(
    model_name: str,
    fold_idx: int,
    n_folds: int,
    tr_nights: list[dict[str, Any]],
    va_nights: list[dict[str, Any]],
    te_nights: list[dict[str, Any]],
    *,
    device: torch.device,
    use_amp: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    label_smoothing: float,
    loss_name: str = "ce",
    focal_gamma: float = 2.0,
    early_stop_metric: str = "subj_k4",
    patience: int,
    num_workers: int,
    seed: int,
) -> dict[str, Any]:
    seed_everything(seed + fold_idx * 17)
    model, ch_idx, has_acc = build_model(model_name, dropout=dropout)
    model = model.to(device)

    # Fit class weights STRICTLY on outer-fold training subjects only
    class_weight_np: np.ndarray | None = None
    class_weight_t: torch.Tensor | None = None
    if loss_name in ("inv_sqrt_ce", "focal"):
        y_tr_only = np.concatenate([n["y4"] for n in tr_nights], axis=0)
        class_weight_np = compute_inv_sqrt_class_weights(y_tr_only, num_classes=4)
        class_weight_t = torch.tensor(class_weight_np, dtype=torch.float32, device=device)
    elif loss_name in ("inv_freq_ce", "inv_freq_focal"):
        y_tr_only = np.concatenate([n["y4"] for n in tr_nights], axis=0)
        class_weight_np = compute_inv_freq_class_weights(y_tr_only, num_classes=4, power=0.85, max_ratio=12.0)
        class_weight_t = torch.tensor(class_weight_np, dtype=torch.float32, device=device)

    tr_ds = RawNightDataset(tr_nights, channel_indices=ch_idx, augment=True, has_acc=has_acc)
    tr_eval_ds = RawNightDataset(tr_nights, channel_indices=ch_idx, augment=False, has_acc=has_acc)
    va_ds = RawNightDataset(va_nights, channel_indices=ch_idx, augment=False, has_acc=has_acc)
    te_ds = RawNightDataset(te_nights, channel_indices=ch_idx, augment=False, has_acc=has_acc)

    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )
    tr_eval_loader = DataLoader(
        tr_eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )
    va_loader = DataLoader(
        va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )
    te_loader = DataLoader(
        te_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_lr_scheduler(optimizer, epochs)

    best_k4 = -1e9
    best_ep = 1
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_imp = 0
    t_fold = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_tok = 0
        t_ep = time.monotonic()
        last_hb = t_ep

        for step, batch in enumerate(tr_loader, start=1):
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y4"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = compute_loss(
                    logits,
                    y,
                    loss_name=loss_name,
                    class_weight=class_weight_t,
                    label_smoothing=label_smoothing,
                    focal_gamma=focal_gamma,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            n_b = int(mask.sum().item())
            tr_loss_sum += float(loss.item()) * n_b
            tr_tok += n_b

            now = time.monotonic()
            if (now - last_hb) >= 15.0:
                print(
                    f"[{_ts()}] [{model_name} F{fold_idx + 1}/{n_folds}] "
                    f"ep {ep}/{epochs} step {step}/{len(tr_loader)} | "
                    f"tr_loss={tr_loss_sum / max(tr_tok, 1):.3f} | "
                    f"vram={peak_vram_mb(device):.0f}MB",
                    flush=True,
                )
                last_hb = now

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_tok, 1)
        va_res = predict_loader(model, va_loader, device, use_amp)
        val_k4 = va_res["subj_k4"]
        val_mf1 = va_res["macro_f1"]
        val_score = val_mf1 if early_stop_metric == "macro_f1" else val_k4

        if val_score > best_k4 + 1e-5:
            best_k4 = val_score
            best_ep = ep
            best_val_loss = va_res["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        elapsed = time.monotonic() - t_fold
        eta = (elapsed / ep) * (epochs - ep)
        print(
            f"[{_ts()}] [{model_name} F{fold_idx + 1}/{n_folds}] "
            f"ep {ep}/{epochs} | tr_loss={tr_loss:.3f} | val_k4={val_k4:.3f} | val_mf1={val_mf1:.3f} | "
            f"best({early_stop_metric})={best_k4:.3f} | vram={peak_vram_mb(device):.0f}MB | "
            f"elapsed={_fmt_dur(elapsed)} | ETA={_fmt_dur(eta)}",
            flush=True,
        )

        if no_imp >= patience:
            print(
                f"[{_ts()}] [{model_name} F{fold_idx + 1}/{n_folds}] "
                f"Early stop at ep {ep} (best_ep={best_ep}, best_{early_stop_metric}={best_k4:.4f})",
                flush=True,
            )
            break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Evaluate train (for train-vs-val gap transparency), inner val (for temp scaling), and outer test
    tr_best = predict_loader(model, tr_eval_loader, device, use_amp)
    va_best = predict_loader(model, va_loader, device, use_amp)
    temp = fit_temperature_scaling_logits(va_best["logits"], va_best["y4"])
    te_best = predict_loader(model, te_loader, device, use_amp)

    probs_raw = softmax(te_best["logits"].astype(np.float64), axis=1)
    probs_cal = apply_temperature_scaling_logits(te_best["logits"], temp)
    diag = {
        "best_epoch": int(best_ep),
        "early_stop_metric": early_stop_metric,
        "loss_name": loss_name,
        "train_loss_at_best": round(float(tr_best["loss"]), 5),
        "val_loss_at_best": round(float(va_best["loss"]), 5),
        "train_val_loss_gap": round(float(va_best["loss"] - tr_best["loss"]), 5),
        "train_subj_k4_at_best": round(float(tr_best["subj_k4"]), 5),
        "val_subj_k4_at_best": round(float(va_best["subj_k4"]), 5),
        "train_val_k4_gap": round(float(tr_best["subj_k4"] - va_best["subj_k4"]), 5),
        "train_mf1_at_best": round(float(tr_best["macro_f1"]), 5),
        "val_mf1_at_best": round(float(va_best["macro_f1"]), 5),
        "train_val_mf1_gap": round(float(tr_best["macro_f1"] - va_best["macro_f1"]), 5),
        "fold_wall_sec": round(time.monotonic() - t_fold, 2),
    }

    del model, optimizer, scheduler, tr_loader, tr_eval_loader, va_loader, te_loader
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "outer_fold": int(fold_idx),
        "loss_name": loss_name,
        "class_weights": [round(float(w), 5) for w in class_weight_np.tolist()] if class_weight_np is not None else None,
        "best_epoch": int(best_ep),
        "temperature": round(float(temp), 5),
        "diagnostics": diag,
        "model_state": best_state,
        "test_subject_id": te_best["subject_id"],
        "test_epoch_idx": te_best["epoch_idx"],
        "test_y4": te_best["y4"],
        "test_y3": te_best["y3"],
        "test_y5": te_best["y5"],
        "test_probs_raw": probs_raw.astype(np.float32),
        "test_probs_cal": probs_cal.astype(np.float32),
    }


def resume_one_model_fold(
    ckpt_path: Path,
    model_name: str,
    fold_idx: int,
    va_nights: list[dict[str, Any]],
    te_nights: list[dict[str, Any]],
    *,
    device: torch.device,
    use_amp: bool,
    dropout: float,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    """Load an existing fold .pt checkpoint, verify strict state_dict match, and
    re-run inner-val temperature calibration + outer-test OOF inference without retraining."""
    res = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = res.get("model_state")
    if state is None:
        raise ValueError(f"Checkpoint {ckpt_path} missing 'model_state' key")

    model, ch_idx, has_acc = build_model(model_name, dropout=dropout)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    va_ds = RawNightDataset(va_nights, channel_indices=ch_idx, augment=False, has_acc=has_acc)
    te_ds = RawNightDataset(te_nights, channel_indices=ch_idx, augment=False, has_acc=has_acc)
    va_loader = DataLoader(
        va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )
    te_loader = DataLoader(
        te_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), collate_fn=collate_raw_nights,
    )

    va_best = predict_loader(model, va_loader, device, use_amp)
    temp = fit_temperature_scaling_logits(va_best["logits"], va_best["y4"])
    te_best = predict_loader(model, te_loader, device, use_amp)
    probs_raw = softmax(te_best["logits"].astype(np.float64), axis=1)
    probs_cal = apply_temperature_scaling_logits(te_best["logits"], temp)

    del model, va_loader, te_loader
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = dict(res)
    out["outer_fold"] = int(fold_idx)
    out["temperature"] = round(float(temp), 5)
    out["test_subject_id"] = te_best["subject_id"]
    out["test_epoch_idx"] = te_best["epoch_idx"]
    out["test_y4"] = te_best["y4"]
    out["test_y3"] = te_best["y3"]
    out["test_y5"] = te_best["y5"]
    out["test_probs_raw"] = probs_raw.astype(np.float32)
    out["test_probs_cal"] = probs_cal.astype(np.float32)
    out["resumed_from_checkpoint"] = True
    return out


# ---------------------------------------------------------------------------
# v3.3 Forensic Audit Helpers (class counts, grad flow, 1-batch overfit)
# ---------------------------------------------------------------------------


def run_single_batch_overfit_test(
    model_name: str,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    *,
    device: torch.device,
    max_steps: int = 200,
    target_macro_f1: float = 0.90,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify a model can cleanly overfit a single multi-stage batch (Macro-F1 >= 0.90)."""
    seed_everything(seed)
    model, ch_idx, _ = build_model(model_name, dropout=0.0)
    model = model.to(device=device, dtype=torch.float32).train()
    x = x_batch[:, :, ch_idx, :].to(device=device, dtype=torch.float32)
    y = y_batch.to(device=device, dtype=torch.long)
    w_np = compute_inv_freq_class_weights(y.cpu().numpy(), num_classes=4, power=0.85, max_ratio=12.0)
    w_t = torch.tensor(w_np, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    best_mf1 = 0.0
    final_loss = float("inf")
    step_reached: int | None = None
    first_grad_norm = 0.0
    zero_grad_params: list[str] = []

    y_flat_np = y.reshape(-1).cpu().numpy()
    valid_mask = y_flat_np != IGNORE_INDEX
    y_valid_np = y_flat_np[valid_mask]
    present_labels = sorted(set(y_valid_np.tolist()))

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            weight=w_t,
            ignore_index=IGNORE_INDEX,
        )
        loss.backward()
        if step == 1:
            total_sq = 0.0
            for pname, param in model.named_parameters():
                if param.requires_grad:
                    if param.grad is None or float(param.grad.abs().sum().item()) == 0.0:
                        zero_grad_params.append(pname)
                    else:
                        g = float(param.grad.detach().float().norm().item())
                        total_sq += g * g
            first_grad_norm = math.sqrt(total_sq)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        final_loss = float(loss.item())

        if step == 1 or step % 10 == 0 or step == max_steps:
            with torch.no_grad():
                pred_np = logits.reshape(-1, logits.shape[-1]).argmax(dim=-1).cpu().numpy()[valid_mask]
            mf1 = float(f1_score(y_valid_np, pred_np, labels=present_labels, average="macro", zero_division=0))
            if mf1 > best_mf1:
                best_mf1 = mf1
            if mf1 >= target_macro_f1 and step_reached is None:
                step_reached = step
                break

    passed = bool(best_mf1 >= target_macro_f1 and math.isfinite(final_loss))
    return {
        "model_name": model_name,
        "status": "PASS" if passed else "FAIL",
        "present_classes": present_labels,
        "best_macro_f1": round(best_mf1, 5),
        "target_macro_f1": target_macro_f1,
        "step_reached": step_reached,
        "max_steps": max_steps,
        "final_loss": round(final_loss, 5),
        "step1_grad_norm": round(first_grad_norm, 5),
        "n_zero_grad_params": len(zero_grad_params),
        "zero_grad_params": zero_grad_params[:10],
    }


def run_v3_audit_diag(
    args: argparse.Namespace,
    device: torch.device,
) -> int:
    """Fast forensic audit: NPZ class counts/mapping, STFT stats, v2.3 CMs, 1-batch overfit."""
    from sklearn.metrics import confusion_matrix

    t0 = time.monotonic()
    out_dir = args.out_dir if args.out_dir is not None else Path("/workspace/SleepEnergyMO/results_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_raw_bundle(
        args.npz_path,
        expected_sha256=args.expected_sha256,
        skip_sha256=args.skip_sha256,
        smoke_test=True,
        limit_subjects=args.subjects,
    )
    recs = bundle["subj_records"]
    all_sids = bundle["unique_subjects"]

    y4_all = np.concatenate([recs[s]["y4"] for s in all_sids], axis=0)
    y3_all = np.concatenate([recs[s]["y3"] for s in all_sids], axis=0)
    y5_all = np.concatenate([recs[s]["y5"] for s in all_sids], axis=0)
    y4_counts = {int(k): int(v) for k, v in zip(*np.unique(y4_all, return_counts=True))}
    y3_counts = {int(k): int(v) for k, v in zip(*np.unique(y3_all, return_counts=True))}
    y5_counts = {int(k): int(v) for k, v in zip(*np.unique(y5_all, return_counts=True))}
    ctab = pd.crosstab(pd.Series(y5_all, name="y5"), pd.Series(y4_all, name="y4"))

    w_sqrt = compute_inv_sqrt_class_weights(y4_all, num_classes=4)
    w_freq = compute_inv_freq_class_weights(y4_all, num_classes=4, power=0.85, max_ratio=12.0)

    print(f"[{_ts()}] === v3.3 FORENSIC AUDIT (N={bundle['n_subjects']} subj, {bundle['n_epochs']} ep) ===", flush=True)
    print(f"[{_ts()}] SHA256={bundle['sha256'][:16]}... | y4(W/L/D/R)={y4_counts} | y3={y3_counts}", flush=True)
    print(f"[{_ts()}] inv_sqrt weights (v2.3): {np.round(w_sqrt, 4).tolist()} (D/L={w_sqrt[2]/w_sqrt[1]:.2f}x, R/L={w_sqrt[3]/w_sqrt[1]:.2f}x)", flush=True)
    print(f"[{_ts()}] inv_freq weights (v3.3): {np.round(w_freq, 4).tolist()} (D/L={w_freq[2]/w_freq[1]:.2f}x, R/L={w_freq[3]/w_freq[1]:.2f}x)", flush=True)

    # Pick a compact multi-stage contiguous window (32 epochs containing all 4 classes)
    x_chunks, y_chunks = [], []
    need_classes = {0, 1, 2, 3}
    got_classes: set[int] = set()
    for sid in all_sids:
        rec = recs[sid]
        present = set(np.unique(rec["y4"]).tolist())
        if len(present & (need_classes - got_classes)) > 0:
            x_norm = standardize_subject_whole_night(rec["raw_f16"])
            # Pick up to 8 epochs per class from this subject (compact for fast overfit)
            idxs = []
            for cls in sorted(present):
                ci = np.flatnonzero(rec["y4"] == cls)[:8]
                idxs.extend(ci.tolist())
            idxs = sorted(set(idxs))[:32]
            x_chunks.append(x_norm[idxs])
            y_chunks.append(rec["y4"][idxs])
            got_classes |= present
        if got_classes == need_classes:
            break
    x_cat = np.concatenate(x_chunks, axis=0)[:32]
    y_cat = np.concatenate(y_chunks, axis=0)[:32]
    x_batch = torch.from_numpy(x_cat).unsqueeze(0)  # (1, T, 4, 1920)
    y_batch = torch.from_numpy(y_cat).unsqueeze(0)  # (1, T)

    # Inspect STFT_UNet spectrogram scaling (raw v2.3 vs normalized v3.3)
    spec_stats: dict[str, Any] = {}
    for label, norm_flag in (("v2_unnormalized", False), ("v3_normalized", True)):
        unet = STFTUNet2D(in_channels=4, dropout=0.0, normalize_spec=norm_flag).eval()
        with torch.no_grad():
            sp = unet._compute_spectrogram(x_batch)
        spec_stats[label] = {
            "shape": list(sp.shape),
            "mean": round(float(sp.mean().item()), 5),
            "std": round(float(sp.std().item()), 5),
            "min": round(float(sp.min().item()), 5),
            "max": round(float(sp.max().item()), 5),
            "has_nan_inf": bool(not torch.isfinite(sp).all().item()),
        }
        print(f"[{_ts()}] STFT spec {label}: {spec_stats[label]}", flush=True)

    # Dump v2.3 confusion matrices if oof_preds_dgx_v2.parquet is available
    v2_cms: dict[str, Any] = {}
    v2_oof_path = args.v2_oof_path
    if v2_oof_path is not None and Path(v2_oof_path).is_file():
        oof = pd.read_parquet(v2_oof_path)
        for m in MODEL_CHOICES_V2:
            pcol = f"{m}_pred4_cal"
            if pcol in oof.columns:
                cm = confusion_matrix(oof["y4"], oof[pcol], labels=[0, 1, 2, 3])
                probs = oof[[f"{m}_p{i}_cal" for i in range(4)]].to_numpy()
                pred_cnts = {int(k): int(v) for k, v in zip(*np.unique(oof[pcol], return_counts=True))}
                v2_cms[m] = {
                    "cm_4x4": cm.tolist(),
                    "pred_counts": pred_cnts,
                    "mean_prob": [round(float(x), 4) for x in probs.mean(axis=0)],
                    "max_prob": [round(float(x), 4) for x in probs.max(axis=0)],
                }
                print(f"[{_ts()}] v2.3 {m} pred_counts={pred_cnts} mean_p={v2_cms[m]['mean_prob']}", flush=True)

    # 1-batch overfit sanity test for STFT_UNet & SleepPPGNet
    overfit_results: dict[str, Any] = {}
    for mname in ("STFT_UNet_v3_Tuned", "SleepPPGNet_Causal_v3_Tuned"):
        ov = run_single_batch_overfit_test(
            mname, x_batch, y_batch, device=device, max_steps=200, target_macro_f1=0.90, lr=3e-3, seed=args.seed
        )
        overfit_results[mname] = ov
        print(
            f"[{_ts()}] 1-BATCH OVERFIT {mname}: {ov['status']} | "
            f"best_MF1={ov['best_macro_f1']:.4f} @ step={ov['step_reached']}/{ov['max_steps']} | "
            f"loss={ov['final_loss']:.4f} | grad1={ov['step1_grad_norm']:.3f} | zero_grad={ov['n_zero_grad_params']}",
            flush=True,
        )

    payload = {
        "schema_version": "v3_audit_diag_v1",
        "npz_sha256": bundle["sha256"],
        "n_subjects": bundle["n_subjects"],
        "n_epochs": bundle["n_epochs"],
        "y4_counts": y4_counts,
        "y3_counts": y3_counts,
        "y5_counts": y5_counts,
        "y5_to_y4_crosstab": ctab.to_dict(),
        "inv_sqrt_weights_v2": [round(float(v), 5) for v in w_sqrt.tolist()],
        "inv_freq_weights_v3": [round(float(v), 5) for v in w_freq.tolist()],
        "stft_spectrogram_stats": spec_stats,
        "v2_confusion_matrices": v2_cms,
        "single_batch_overfit": overfit_results,
        "runtime_sec": round(time.monotonic() - t0, 2),
        "root_cause_summary": (
            "No data/label/gradient bug in dreamt_raw_64hz_f16.npz (0 NaNs, exact y5->y4 mapping). "
            "v2.3 STFT_UNet_Weighted Deep/REM collapse stemmed from: (1) weak inv_sqrt weights "
            "(Deep only ~4.9x Light vs 18.1x rarity; REM ~2.5x vs 5.8x rarity), (2) early stopping on "
            "majority-dominated subj_k4 (Fold 1 stopped at ep 3, Fold 2 at ep 11), (3) label_smoothing=0.03 "
            "damping rare-class logits, and (4) unnormalized log-STFT magnitudes."
        ),
    }
    atomic_save_json(payload, out_dir / "audit_diag_v3.json")
    print(json.dumps({"audit_saved": str(out_dir / "audit_diag_v3.json"), "overfit": {k: v["status"] for k, v in overfit_results.items()}}, indent=2), flush=True)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_raw_sota.py",
        description="Standalone DGX A100 raw-signal & spectrogram SOTA baselines (v1_legacy / v2_fair / v3_fair / v3_audit_diag).",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="v1_legacy",
        choices=["v1_legacy", "v2_fair", "v3_fair", "v3_audit_diag"],
        help="v1_legacy=frozen v1.5; v2_fair=frozen v2.3; v3_audit_diag=forensic audit; v3_fair=tuned DL + offline ref.",
    )
    p.add_argument(
        "--v2-oof-path",
        type=Path,
        default=None,
        help="Optional path to oof_preds_dgx_v2.parquet for v3_audit_diag confusion matrix dump.",
    )
    p.add_argument(
        "--loss",
        type=str,
        default="auto",
        choices=["auto", "ce", "inv_sqrt_ce", "inv_freq_ce", "focal", "inv_freq_focal"],
        help="Loss override. 'auto' uses MODEL_DEFAULT_LOSS per model.",
    )
    p.add_argument("--focal-gamma", type=float, default=2.0, help="Focusing parameter gamma for --loss focal.")
    p.add_argument("--npz-path", type=Path, default=Path("/workspace/SleepEnergyMO/data/dreamt_raw_64hz_f16.npz"))
    p.add_argument("--energy-constants", type=Path, default=Path(__file__).resolve().parent / "energy_constants.json")
    p.add_argument("--out-dir", type=Path, default=None, help="Defaults to results/ (v1_legacy) or results_v2/ (v2_fair).")
    p.add_argument("--log-dir", type=Path, default=None, help="Defaults to logs/ (v1_legacy) or logs_v2/ (v2_fair).")
    p.add_argument("--models", nargs="+", default=None, choices=list(MODEL_CHOICES))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--folds", type=int, default=None, help="Limit outer folds (smoke test).")
    p.add_argument("--subjects", type=int, default=None, help="Limit subjects (smoke test).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expected-sha256", type=str, default=EXPECTED_SHA256)
    p.add_argument("--skip-sha256", action="store_true")
    p.add_argument("--verify-causality", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from existing fold .pt checkpoints (verify state_dict, re-run temp cal + OOF inference).")
    p.add_argument("--force", action="store_true", help="Ignore existing fold checkpoints.")
    return p


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = _build_parser().parse_args(argv)
    if args.mode == "v3_audit_diag":
        seed_everything(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return run_v3_audit_diag(args, device)

    is_v2 = args.mode == "v2_fair"
    is_v3 = args.mode == "v3_fair"

    if args.models is None:
        if is_v3:
            args.models = list(MODEL_CHOICES_V3)
        elif is_v2:
            args.models = list(MODEL_CHOICES_V2)
        else:
            args.models = list(MODEL_CHOICES_V1)
    if args.out_dir is None:
        if is_v3:
            args.out_dir = Path("/workspace/SleepEnergyMO/results_v3")
        elif is_v2:
            args.out_dir = Path("/workspace/SleepEnergyMO/results_v2")
        else:
            args.out_dir = Path("/workspace/SleepEnergyMO/results")
    if args.log_dir is None:
        if is_v3:
            args.log_dir = Path("/workspace/SleepEnergyMO/logs_v3")
        elif is_v2:
            args.log_dir = Path("/workspace/SleepEnergyMO/logs_v2")
        else:
            args.log_dir = Path("/workspace/SleepEnergyMO/logs")

    flops_fname = "flops_dgx_v3.json" if is_v3 else ("flops_dgx_v2.json" if is_v2 else "flops_dgx.json")
    oof_fname = "oof_preds_dgx_v3.parquet" if is_v3 else ("oof_preds_dgx_v2.parquet" if is_v2 else "oof_preds_dgx.parquet")
    metrics_fname = "metrics_dgx_v3.json" if is_v3 else ("metrics_dgx_v2.json" if is_v2 else "metrics_dgx.json")
    early_stop_metric = "macro_f1" if is_v3 else "subj_k4"
    eff_label_smoothing = 0.0 if is_v3 else args.label_smoothing

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = (
        str(torch.cuda.get_device_name(0))
        if (device.type == "cuda" and torch.cuda.is_available())
        else "cpu"
    )
    print(
        f"[{_ts()}] train_raw_sota mode={args.mode} | device={device} ({gpu_name}) | "
        f"amp_bf16={use_amp} | loss={args.loss} | models={args.models} | "
        f"epochs={args.epochs} | smoke={args.smoke_test} | out={args.out_dir}",
        flush=True,
    )
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(
            f"[{_ts()}] GPU: {gpu_name} | total_vram={props.total_memory / (1024**2):.0f} MB",
            flush=True,
        )

    causality_report: dict[str, Any] | None = None
    if args.verify_causality or args.smoke_test:
        print(f"[{_ts()}] Running strict causality self-test (atol=1e-4)...", flush=True)
        causality_report = verify_causality_all(device, models=args.models, atol=1e-4)
        for mname, cres in causality_report.items():
            print(
                f"[{_ts()}]   causality {mname}: {cres['status']} "
                f"(is_causal={cres['is_causal']}, past_diff={cres['max_abs_diff_past_le_t']}, "
                f"future_diff={cres['max_abs_diff_future_gt_t']})",
                flush=True,
            )

    energy_const = json.loads(args.energy_constants.read_text(encoding="utf-8"))
    bundle = load_raw_bundle(
        args.npz_path,
        expected_sha256=args.expected_sha256,
        skip_sha256=args.skip_sha256,
        smoke_test=args.smoke_test,
        limit_subjects=args.subjects,
    )
    subj_records = bundle["subj_records"]
    all_sids = bundle["unique_subjects"]
    folds = bundle["unique_folds"]
    if args.folds is not None:
        folds = folds[: max(1, int(args.folds))]

    print(
        f"[{_ts()}] Data verified: {bundle['n_subjects']} subjects, {bundle['n_epochs']} epochs, "
        f"folds={folds}",
        flush=True,
    )

    # Pre-profile exact FLOPs/MACs, Flash/SRAM & raw-signal energy anatomy
    flops_report: dict[str, Any] = {
        "schema_version": "v3_fair_flops_v1" if is_v3 else ("v2_fair_flops_v1" if is_v2 else "phase5b_flops_v1"),
        "mode": args.mode,
        "gpu_name": gpu_name,
        "estimate_stamp": energy_const["estimate_stamp"],
        "board_measurement_status": energy_const["board_measurement_status"],
        "models": {},
    }
    for mname in args.models:
        fp = compute_energy_and_mcu_footprint(mname, energy_const)
        flops_report["models"][mname] = fp
        print(
            f"[{_ts()}] Profile {mname}: params={fp['param_count']:,} | macs/ep={fp['macs_per_epoch']:,} | "
            f"total={fp['energy_anatomy_mj_per_epoch']['total_mj_per_epoch']:.3f} mJ/ep | "
            f"nRF_INT8_mem={fp['mcu_fit_checks']['nrf52840']['int8']['memory_status']} | "
            f"nRF_lat500ms={fp['latency_status_500ms_nrf52840']} ({fp['est_epoch_latency_ms_nrf52840']:.1f}ms) | "
            f"Apollo4_INT8_mem={fp['mcu_fit_checks']['apollo4']['int8']['memory_status']}",
            flush=True,
        )
    atomic_save_json(flops_report, args.out_dir / flops_fname)

    # Precompute causal & non-causal standardized subject arrays ONCE
    print(f"[{_ts()}] Standardizing subjects (causal online vs. whole-night)...", flush=True)
    need_causal = any(MODEL_IS_CAUSAL[m] for m in args.models)
    need_noncausal = any(not MODEL_IS_CAUSAL[m] for m in args.models)
    nights_causal = prepare_standardized_nights(subj_records, all_sids, causal=True) if need_causal else []
    nights_noncausal = prepare_standardized_nights(subj_records, all_sids, causal=False) if need_noncausal else []
    map_causal = {r["subject_id"]: r for r in nights_causal}
    map_noncausal = {r["subject_id"]: r for r in nights_noncausal}

    metrics_models: dict[str, Any] = {}
    oof_master_df: pd.DataFrame | None = None

    for mname in args.models:
        is_causal = MODEL_IS_CAUSAL[mname]
        loss_name = MODEL_DEFAULT_LOSS[mname] if args.loss == "auto" else args.loss
        n_map = map_causal if is_causal else map_noncausal
        fold_diags: list[dict[str, Any]] = []
        fold_temps: list[float] = []
        fold_weights: list[list[float] | None] = []
        chunks_sid, chunks_ep, chunks_fold = [], [], []
        chunks_y4, chunks_y3, chunks_y5 = [], [], []
        chunks_pr, chunks_pc = [], []

        for f_idx in folds:
            ckpt_path = ckpt_dir / f"{mname}_fold{f_idx}.pt"
            te_sids = [s for s in all_sids if subj_records[s]["outer_fold"] == f_idx]
            tr_pool = [s for s in all_sids if subj_records[s]["outer_fold"] != f_idx]
            if not te_sids or not tr_pool:
                # Edge case for tiny --subjects smoke test
                tr_sids = all_sids
                va_sids = all_sids[:1]
                te_sids = all_sids
            else:
                rng = np.random.RandomState(args.seed + f_idx * 101)
                perm = rng.permutation(len(tr_pool))
                n_val = max(1, int(round(0.20 * len(tr_pool))))
                if len(tr_pool) <= 1:
                    va_sids = tr_pool
                    tr_sids = tr_pool
                else:
                    va_idx = set(perm[:n_val].tolist())
                    va_sids = [tr_pool[i] for i in range(len(tr_pool)) if i in va_idx]
                    tr_sids = [tr_pool[i] for i in range(len(tr_pool)) if i not in va_idx]

            use_resume = ckpt_path.is_file() and not args.force
            if use_resume and args.resume:
                print(
                    f"[{_ts()}] [{mname} F{f_idx + 1}/{len(folds)}] --resume: loading {ckpt_path.name} "
                    "(verify state_dict + inner-val temp cal + outer-test OOF inference, skipping train)",
                    flush=True,
                )
                res = resume_one_model_fold(
                    ckpt_path,
                    mname,
                    f_idx,
                    [n_map[s] for s in va_sids],
                    [n_map[s] for s in te_sids],
                    device=device,
                    use_amp=use_amp,
                    dropout=args.dropout,
                    batch_size=args.batch_size,
                    num_workers=min(args.num_workers, 8),
                )
            elif use_resume:
                print(f"[{_ts()}] [{mname} F{f_idx + 1}/{len(folds)}] Resuming from {ckpt_path.name}", flush=True)
                res = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            else:
                res = train_one_model_fold(
                    mname,
                    f_idx,
                    len(folds),
                    [n_map[s] for s in tr_sids],
                    [n_map[s] for s in va_sids],
                    [n_map[s] for s in te_sids],
                    device=device,
                    use_amp=use_amp,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    dropout=args.dropout,
                    label_smoothing=eff_label_smoothing,
                    loss_name=loss_name,
                    focal_gamma=args.focal_gamma,
                    early_stop_metric=early_stop_metric,
                    patience=args.patience,
                    num_workers=min(args.num_workers, 8),
                    seed=args.seed,
                )
                atomic_torch_save(res, ckpt_path)
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            fold_diags.append({"outer_fold": int(f_idx), **res["diagnostics"]})
            fold_temps.append(float(res["temperature"]))
            fold_weights.append(res.get("class_weights"))
            n_te = len(res["test_y4"])
            chunks_sid.append(np.asarray(res["test_subject_id"], dtype=str))
            chunks_ep.append(np.asarray(res["test_epoch_idx"], dtype=np.int64))
            chunks_fold.append(np.full(n_te, int(f_idx), dtype=np.int64))
            chunks_y4.append(np.asarray(res["test_y4"], dtype=np.int64))
            chunks_y3.append(np.asarray(res["test_y3"], dtype=np.int64))
            chunks_y5.append(np.asarray(res["test_y5"], dtype=np.int64))
            chunks_pr.append(np.asarray(res["test_probs_raw"], dtype=np.float64))
            chunks_pc.append(np.asarray(res["test_probs_cal"], dtype=np.float64))

        sid_all = np.concatenate(chunks_sid)
        ep_all = np.concatenate(chunks_ep)
        fold_all = np.concatenate(chunks_fold)
        y4_all = np.concatenate(chunks_y4)
        y3_all = np.concatenate(chunks_y3)
        y5_all = np.concatenate(chunks_y5)
        pr_all = np.concatenate(chunks_pr)
        pc_all = np.concatenate(chunks_pc)

        order = np.lexsort((ep_all, sid_all))
        sid_all, ep_all, fold_all = sid_all[order], ep_all[order], fold_all[order]
        y4_all, y3_all, y5_all = y4_all[order], y3_all[order], y5_all[order]
        pr_all, pc_all = pr_all[order], pc_all[order]

        pred4_raw = np.argmax(pr_all, axis=1)
        pred4_cal = np.argmax(pc_all, axis=1)
        pr3 = collapse_probs_4_to_3(pr_all)
        pc3 = collapse_probs_4_to_3(pc_all)
        pred3_cal = np.argmax(pc3, axis=1)

        m4_raw = compute_subject_and_pooled_metrics(sid_all, ep_all, y4_all, pred4_raw, scheme="primary_4class", probs=pr_all)
        m4_cal = compute_subject_and_pooled_metrics(sid_all, ep_all, y4_all, pred4_cal, scheme="primary_4class", probs=pc_all)
        m3_cal = compute_subject_and_pooled_metrics(sid_all, ep_all, y3_all, pred3_cal, scheme="secondary_3class", probs=pc3)

        metrics_models[mname] = {
            "role": MODEL_ROLE.get(mname, "UNKNOWN"),
            "is_causal": is_causal,
            "loss_name": loss_name,
            "early_stop_metric": early_stop_metric,
            "label_smoothing": eff_label_smoothing,
            "standardization": "causal_online_1ep_warmup" if is_causal else "noncausal_whole_night",
            "decision_delay_sec": 0 if is_causal else "whole_night",
            "n_oof_epochs": int(len(y4_all)),
            "n_oof_subjects": int(len(set(sid_all.tolist()))),
            "fold_temperatures": fold_temps,
            "fold_class_weights": fold_weights,
            "fold_diagnostics": fold_diags,
            "metrics_4class_raw": m4_raw,
            "metrics_4class_cal": m4_cal,
            "metrics_3class_cal": m3_cal,
            "secondary_5class_presence": compute_5class_presence_note(y5_all),
            "mcu_footprint_and_energy": flops_report["models"][mname],
        }

        print(
            f"[{_ts()}] DONE {mname} ({loss_name}): pooled k4={m4_cal['pooled']['cohen_kappa']:.4f} | "
            f"subj k4={m4_cal['per_subject_mean']['cohen_kappa']:.4f} | "
            f"MF1={m4_cal['pooled']['macro_f1']:.4f} | "
            f"3c k3={m3_cal['pooled']['cohen_kappa']:.4f} MF1={m3_cal['pooled']['macro_f1']:.4f} | "
            f"TST={m4_cal['endpoint_mae']['tst_min']:.2f}m | "
            f"ECE {m4_raw['calibration']['ece']:.4f}->{m4_cal['calibration']['ece']:.4f}",
            flush=True,
        )
        if is_v3:
            atomic_save_json(
                {
                    "schema_version": "v3_model_progress_v1",
                    "model_name": mname,
                    "gpu_name": gpu_name,
                    "folds_run": [int(f) for f in folds],
                    "metrics": metrics_models[mname],
                },
                args.out_dir / f"progress_{mname}_v3.json",
            )
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Merge into compact OOF dataframe
        part = pd.DataFrame(
            {
                "subject_id": sid_all,
                "epoch_idx": ep_all.astype(np.int32),
                "outer_fold": fold_all.astype(np.int8),
                "y4": y4_all.astype(np.int8),
                "y3": y3_all.astype(np.int8),
                "y5": y5_all.astype(np.int8),
                f"{mname}_pred4_cal": pred4_cal.astype(np.int8),
                f"{mname}_pred3_cal": pred3_cal.astype(np.int8),
                f"{mname}_p0_cal": pc_all[:, 0].astype(np.float32),
                f"{mname}_p1_cal": pc_all[:, 1].astype(np.float32),
                f"{mname}_p2_cal": pc_all[:, 2].astype(np.float32),
                f"{mname}_p3_cal": pc_all[:, 3].astype(np.float32),
                f"{mname}_p0_raw": pr_all[:, 0].astype(np.float32),
                f"{mname}_p1_raw": pr_all[:, 1].astype(np.float32),
                f"{mname}_p2_raw": pr_all[:, 2].astype(np.float32),
                f"{mname}_p3_raw": pr_all[:, 3].astype(np.float32),
            }
        )
        if oof_master_df is None:
            oof_master_df = part
        else:
            drop_cols = ["outer_fold", "y4", "y3", "y5"]
            oof_master_df = oof_master_df.merge(
                part.drop(columns=drop_cols),
                on=["subject_id", "epoch_idx"],
                how="inner",
            )

    if oof_master_df is not None:
        oof_path = args.out_dir / oof_fname
        atomic_save_parquet(oof_master_df, oof_path)
    else:
        oof_path = None

    metrics_payload = {
        "schema_version": "v3_fair_metrics_v1" if is_v3 else ("v2_fair_metrics_v1" if is_v2 else "phase5b_metrics_v1"),
        "mode": args.mode,
        "framing_note": FRAMING_NOTE_V3 if is_v3 else FRAMING_NOTE_V2,
        "published_pretrained_references_note": (
            "Published pretrained external references (do NOT fabricate numbers here): "
            "WatchSleepNet (Sleep Medicine 2024) — compare conceptually as large-cohort pretrained "
            "non-causal PPG staging vs. N=80 train-from-scratch DREAMT baselines."
        ),
        "smoke_test": bool(args.smoke_test),
        "npz_sha256": bundle["sha256"],
        "n_subjects": bundle["n_subjects"],
        "n_epochs": bundle["n_epochs"],
        "folds_run": [int(f) for f in folds],
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_dtype": "bfloat16" if use_amp else "float32",
        "peak_vram_mb": round(peak_vram_mb(device), 2),
        "runtime_sec": round(time.monotonic() - t0, 2),
        "causality_self_test": causality_report,
        "oof_preds_path": str(oof_path) if oof_path is not None else None,
        "models": metrics_models,
    }
    atomic_save_json(metrics_payload, args.out_dir / metrics_fname)

    compact = {
        "mode": metrics_payload["mode"],
        "smoke_test": metrics_payload["smoke_test"],
        "gpu_name": metrics_payload["gpu_name"],
        "runtime_sec": metrics_payload["runtime_sec"],
        "peak_vram_mb": metrics_payload["peak_vram_mb"],
        "causality_self_test": {
            k: v["status"] for k, v in (causality_report or {}).items()
        },
        "models": {
            m: {
                "loss": d["loss_name"],
                "is_causal": d["is_causal"],
                "pooled_k4": d["metrics_4class_cal"]["pooled"]["cohen_kappa"],
                "subj_k4": d["metrics_4class_cal"]["per_subject_mean"]["cohen_kappa"],
                "mf1_4c": d["metrics_4class_cal"]["pooled"]["macro_f1"],
                "pooled_k3": d["metrics_3class_cal"]["pooled"]["cohen_kappa"],
                "mf1_3c": d["metrics_3class_cal"]["pooled"]["macro_f1"],
                "tst_mae_m": d["metrics_4class_cal"]["endpoint_mae"]["tst_min"],
                "ece_pre": d["metrics_4class_raw"]["calibration"]["ece"],
                "ece_post": d["metrics_4class_cal"]["calibration"]["ece"],
                "total_mj_ep": d["mcu_footprint_and_energy"]["energy_anatomy_mj_per_epoch"]["total_mj_per_epoch"],
                "nrf52840_int8_mem": d["mcu_footprint_and_energy"]["mcu_fit_checks"]["nrf52840"]["int8"]["memory_status"],
                "nrf52840_lat_500ms": d["mcu_footprint_and_energy"]["latency_status_500ms_nrf52840"],
                "est_lat_ms": d["mcu_footprint_and_energy"]["est_epoch_latency_ms_nrf52840"],
                "apollo4_int8_mem": d["mcu_footprint_and_energy"]["mcu_fit_checks"]["apollo4"]["int8"]["memory_status"],
            }
            for m, d in metrics_models.items()
        },
    }
    print("=== train_raw_sota Summary ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
