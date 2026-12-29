"""MCU hard-constraint checker for Deb constraint-domination or repair.

Evaluates peak SRAM (RTOS/BLE base + ring buffers + feature state + working memory),
Flash (firmware base + quantized tree model bytes), and per-epoch latency (ms)
against hardware profiles such as nRF52840 and Apollo4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.energy.dag import EnergyDAG, MCUProfile


@dataclass(frozen=True)
class MCUConstraintResult:
    profile_name: str
    peak_sram_bytes: float
    sram_limit_bytes: float
    flash_bytes: float
    flash_limit_bytes: float
    latency_ms: float
    latency_limit_ms: float
    ring_buffer_sram_bytes: float
    feature_state_sram_bytes: float
    model_flash_bytes: float
    g_sram: float
    g_flash: float
    g_latency: float
    is_feasible: bool
    total_violation: float

    @property
    def violation_vector(self) -> tuple[float, float, float]:
        """Normalized constraint violation vector G(x) = [g_sram, g_flash, g_latency]."""
        return (self.g_sram, self.g_flash, self.g_latency)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "peak_sram_bytes": round(self.peak_sram_bytes, 1),
            "sram_limit_bytes": round(self.sram_limit_bytes, 1),
            "sram_util_pct": round(100.0 * self.peak_sram_bytes / max(self.sram_limit_bytes, 1.0), 2),
            "flash_bytes": round(self.flash_bytes, 1),
            "flash_limit_bytes": round(self.flash_limit_bytes, 1),
            "flash_util_pct": round(100.0 * self.flash_bytes / max(self.flash_limit_bytes, 1.0), 2),
            "latency_ms": round(self.latency_ms, 4),
            "latency_limit_ms": round(self.latency_limit_ms, 2),
            "ring_buffer_sram_bytes": round(self.ring_buffer_sram_bytes, 1),
            "feature_state_sram_bytes": round(self.feature_state_sram_bytes, 1),
            "model_flash_bytes": round(self.model_flash_bytes, 1),
            "G_violation": [round(self.g_sram, 6), round(self.g_flash, 6), round(self.g_latency, 6)],
            "total_violation": round(self.total_violation, 6),
            "is_feasible": self.is_feasible,
            "status": "PASS" if self.is_feasible else "FAIL",
        }


def check_mcu_constraints(
    mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str],
    dag: EnergyDAG,
    profile: MCUProfile,
    *,
    n_trees: float | None = None,
    mean_depth: float | None = None,
    bytes_per_node: float | None = None,
    extra_sram_bytes: float = 0.0,
    extra_flash_bytes: float = 0.0,
    extra_latency_ms: float = 0.0,
) -> MCUConstraintResult:
    """Compute resource footprint and normalized violation vector G(x) >= 0."""
    m = dag.coerce_mask(mask)
    n_active = int(np.sum(m))

    if n_active == 0:
        ring_sram = 0.0
        feat_sram = 0.0
        model_flash = 0.0
        compute_cycles = 0.0
    else:
        z_p = np.any(dag.feat_to_dsp[m], axis=0)
        ring_sram = float(np.sum(dag.dsp_sram_bytes[z_p]))
        feat_sram = float(np.sum(dag.feat_ram_bytes[m]))

        nt = dag.default_n_trees if n_trees is None else float(n_trees)
        md = dag.default_mean_depth if mean_depth is None else float(mean_depth)
        bpn = dag.default_bytes_per_node if bytes_per_node is None else float(bytes_per_node)
        # Approximate nodes per binary tree of mean depth d: 2^(d+1) - 1 (capped sensibly for float depths)
        nodes_per_tree = max(1.0, (2.0 ** min(md + 1.0, 14.0)) - 1.0)
        model_flash = nt * nodes_per_tree * bpn

        dsp_cycles = float(np.sum(dag.dsp_ops[z_p])) * profile.cycles_per_op
        feat_cycles = float(np.sum(dag.feat_ops[m])) * profile.cycles_per_op
        clf_cycles = nt * md * profile.cycles_per_tree_cmp
        compute_cycles = dsp_cycles + feat_cycles + clf_cycles

    base_sram = profile.rtos_ble_sram_kb * 1024.0
    work_sram = profile.working_memory_sram_kb * 1024.0 if n_active > 0 else 0.0
    peak_sram = base_sram + ring_sram + feat_sram + work_sram + float(extra_sram_bytes)
    sram_limit = profile.sram_kb * 1024.0

    base_flash = profile.firmware_base_flash_kb * 1024.0
    flash_bytes = base_flash + model_flash + float(extra_flash_bytes)
    flash_limit = profile.flash_kb * 1024.0

    # cycles / (clock_mhz * 1e3) = ms
    latency_ms = (compute_cycles / max(profile.clock_mhz * 1000.0, 1.0)) + (
        profile.wakeup_latency_ms if n_active > 0 else 0.0
    ) + float(extra_latency_ms)
    latency_limit = profile.max_epoch_latency_ms

    g_sram = max(0.0, (peak_sram - sram_limit) / max(sram_limit, 1.0))
    g_flash = max(0.0, (flash_bytes - flash_limit) / max(flash_limit, 1.0))
    g_latency = max(0.0, (latency_ms - latency_limit) / max(latency_limit, 1.0))
    total_v = g_sram + g_flash + g_latency

    return MCUConstraintResult(
        profile_name=profile.name,
        peak_sram_bytes=peak_sram,
        sram_limit_bytes=sram_limit,
        flash_bytes=flash_bytes,
        flash_limit_bytes=flash_limit,
        latency_ms=latency_ms,
        latency_limit_ms=latency_limit,
        ring_buffer_sram_bytes=ring_sram,
        feature_state_sram_bytes=feat_sram,
        model_flash_bytes=model_flash,
        g_sram=g_sram,
        g_flash=g_flash,
        g_latency=g_latency,
        is_feasible=(total_v == 0.0),
        total_violation=total_v,
    )


def check_all_profiles(
    mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str],
    dag: EnergyDAG,
    profiles: Sequence[MCUProfile],
) -> dict[str, dict[str, Any]]:
    return {p.name: check_mcu_constraints(mask, dag, p).to_dict() for p in profiles}
