"""Deterministic seeding and GPU VRAM guardrails for SleepEnergyMO."""
from __future__ import annotations

import os
import random
from typing import Any


def seed_everything(seed: int = 42, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy (if installed), and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def configure_gpu_memory(fraction: float = 0.85, device: int = 0) -> dict[str, Any]:
    """Cap PyTorch CUDA memory fraction (~10.2 GB on 12 GB RTX 4070 SUPER)."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    try:
        import torch
    except ImportError:
        return {"cuda_available": False, "reason": "torch_not_installed"}

    if not torch.cuda.is_available():
        return {"cuda_available": False, "reason": "cuda_unavailable"}

    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    props = torch.cuda.get_device_properties(device)
    total_mb = props.total_memory / (1024 * 1024)
    return {
        "cuda_available": True,
        "device": device,
        "name": props.name,
        "fraction": fraction,
        "total_vram_mb": round(total_mb, 2),
        "cap_vram_mb": round(total_mb * fraction, 2),
    }


def measure_peak_vram_mb(device: int = 0) -> float | None:
    """Return peak allocated PyTorch CUDA VRAM in MB, or None if unavailable."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated(device=device) / (1024 * 1024), 2)
