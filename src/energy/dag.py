"""Hierarchical shared-cost Energy DAG and 5-component anatomy calculator.

Implements the per-30-second-epoch analytical energy model:
    E(x) = sum_s z_s(x) * (V_s * I_s * T_on_s)
           [+ z_PPG(x) * P_led_mw * T_on_PPG]
         + sum_p z_p(x) * N_p * eps_op
         + sum_j x_j * N_j * eps_op
         + 1[sum(x) > 0] * N_trees * D_mean * eps_cmp
         + E_idle

Note: All datasheet constants not verified against local PDFs remain marked
`ASSUMPTION` and actual measured board power is `PENDING`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.features.registry import DSP_NODES, FEATURE_REGISTRY, FeatureSpec

SENSOR_FRONTS: tuple[str, ...] = ("ACC", "PPG", "EDA", "TEMP")
LOW_POWER_SENSORS: tuple[str, ...] = ("ACC", "EDA", "TEMP")
ESTIMATE_STAMP = "ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER"


def _val(entry: Any) -> float:
    """Extract numeric float from either a raw scalar or {value, source, status} mapping."""
    if isinstance(entry, Mapping):
        return float(entry["value"])
    return float(entry)


def load_yaml_file(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"YAML file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    return data


def feature_sensors(spec: FeatureSpec) -> tuple[str, ...]:
    """Map a FeatureSpec to its required sensor front-end(s) z_s(x)."""
    grp = spec.sensor_group
    if grp in SENSOR_FRONTS:
        return (grp,)
    if grp == "CROSS":
        # cross_acc_bvp_corr depends on both ACC and PPG front-ends.
        sensors: list[str] = []
        if "acc_basic" in spec.shared_dsp_nodes:
            sensors.append("ACC")
        if "ppg_filter_sos" in spec.shared_dsp_nodes or "ppg_sqi_peaks" in spec.shared_dsp_nodes:
            sensors.append("PPG")
        if not sensors:
            raise ValueError(f"CROSS feature {spec.feature_name!r} has no mapped sensor nodes")
        return tuple(sensors)
    if grp == "TIME":
        return ()
    raise ValueError(f"Unknown sensor_group {grp!r} for feature {spec.feature_name!r}")


@dataclass(frozen=True)
class MCUProfile:
    name: str
    core: str
    clock_mhz: float
    flash_kb: float
    sram_kb: float
    rtos_ble_sram_kb: float
    firmware_base_flash_kb: float
    working_memory_sram_kb: float
    max_epoch_latency_ms: float
    vdd_v: float
    active_power_mw: float
    sleep_power_mw: float
    cycles_per_op: float
    cycles_per_tree_cmp: float
    eps_op_pj: float
    eps_cmp_pj: float
    wakeup_latency_ms: float
    board_measurement_status: str = "PENDING"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MCUProfile":
        return cls(
            name=str(data["name"]),
            core=str(data.get("core", "unknown")),
            clock_mhz=_val(data["clock_mhz"]),
            flash_kb=_val(data["flash_kb"]),
            sram_kb=_val(data["sram_kb"]),
            rtos_ble_sram_kb=_val(data.get("rtos_ble_sram_kb", 64.0)),
            firmware_base_flash_kb=_val(data.get("firmware_base_flash_kb", 256.0)),
            working_memory_sram_kb=_val(data.get("working_memory_sram_kb", 16.0)),
            max_epoch_latency_ms=_val(data.get("max_epoch_latency_ms", 500.0)),
            vdd_v=_val(data["vdd_v"]),
            active_power_mw=_val(data["active_power_mw"]),
            sleep_power_mw=_val(data["sleep_power_mw"]),
            cycles_per_op=_val(data.get("cycles_per_op", 1.5)),
            cycles_per_tree_cmp=_val(data.get("cycles_per_tree_cmp", 6.0)),
            eps_op_pj=_val(data["eps_op_pj"]),
            eps_cmp_pj=_val(data["eps_cmp_pj"]),
            wakeup_latency_ms=_val(data.get("wakeup_latency_ms", 0.01)),
            board_measurement_status=str(data.get("board_measurement_status", "PENDING")),
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "MCUProfile":
        return cls.from_dict(load_yaml_file(path))


@dataclass(frozen=True)
class EnergyBreakdown:
    """Explicit 5-component energy anatomy plus idle, normalized f3, and battery life."""

    optical_ppg_led_afe_mj: float
    low_power_sensors_mj: float
    shared_dsp_mj: float
    marginal_features_mj: float
    classifier_inference_mj: float
    idle_mj: float
    total_mj_per_epoch: float
    f3_relative_energy: float
    energy_j_per_night: float
    projected_battery_nights: float
    active_sensors: tuple[str, ...]
    active_dsp_nodes: tuple[str, ...]
    n_active_features: int
    ppg_afe_mj: float
    ppg_led_mj: float
    estimate_stamp: str = ESTIMATE_STAMP

    def five_component_sum_mj(self) -> float:
        return (
            self.optical_ppg_led_afe_mj
            + self.low_power_sensors_mj
            + self.shared_dsp_mj
            + self.marginal_features_mj
            + self.classifier_inference_mj
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "optical_ppg_led_afe_mj": round(self.optical_ppg_led_afe_mj, 6),
            "low_power_sensors_mj": round(self.low_power_sensors_mj, 6),
            "shared_dsp_mj": round(self.shared_dsp_mj, 6),
            "marginal_features_mj": round(self.marginal_features_mj, 6),
            "classifier_inference_mj": round(self.classifier_inference_mj, 6),
            "idle_mj": round(self.idle_mj, 6),
            "total_mj_per_epoch": round(self.total_mj_per_epoch, 6),
            "f3_relative_energy": round(self.f3_relative_energy, 6),
            "energy_j_per_night": round(self.energy_j_per_night, 4),
            "projected_battery_nights": round(self.projected_battery_nights, 3),
            "ppg_afe_mj": round(self.ppg_afe_mj, 6),
            "ppg_led_mj": round(self.ppg_led_mj, 6),
            "active_sensors": list(self.active_sensors),
            "active_dsp_nodes": list(self.active_dsp_nodes),
            "n_active_features": int(self.n_active_features),
            "estimate_stamp": self.estimate_stamp,
        }


class EnergyDAG:
    """Hierarchical shared-cost Energy DAG over all registered causal features."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        mcu_profile: MCUProfile,
        *,
        registry: Sequence[FeatureSpec] = FEATURE_REGISTRY,
        led_power_mw_override: float | None = None,
    ) -> None:
        self.cfg = dict(cfg)
        self.mcu = mcu_profile
        self.registry: tuple[FeatureSpec, ...] = tuple(registry)
        self.feature_names: tuple[str, ...] = tuple(f.feature_name for f in self.registry)
        self.n_features = len(self.registry)
        self.name_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.feature_names)}

        self.epoch_sec = float(cfg.get("epoch_sec", 30.0))
        self.night_hours = float(cfg.get("night_hours", 8.0))
        self.epochs_per_night = (self.night_hours * 3600.0) / self.epoch_sec

        bat = cfg.get("battery", {})
        cap_mah = float(bat.get("capacity_mah", 150.0))
        v_nom = float(bat.get("nominal_voltage_v", 3.7))
        self.battery_energy_mwh = float(bat.get("energy_mwh", cap_mah * v_nom))
        self.battery_energy_j = float(bat.get("energy_j", self.battery_energy_mwh * 3.6))
        self.estimate_stamp = str(cfg.get("estimate_stamp", ESTIMATE_STAMP))

        # Sensor front-end energy per active 30 s epoch (in mJ)
        raw_sensors = cfg["sensors"]
        self.sensor_afe_mj: dict[str, float] = {}
        self.sensor_sleep_mj: dict[str, float] = {}
        self.ppg_led_power_mw: float = (
            float(led_power_mw_override)
            if led_power_mw_override is not None
            else float(raw_sensors["PPG"]["led_drive_power_mw"])
        )
        for s in SENSOR_FRONTS:
            sc = raw_sensors[s]
            v_s = float(sc["voltage_v"])
            i_ma = float(sc["current_ma"])
            t_on_s = float(sc.get("t_on_s", self.epoch_sec))
            # V * mA * s = mW * s = mJ
            self.sensor_afe_mj[s] = v_s * i_ma * t_on_s
            self.sensor_sleep_mj[s] = float(sc.get("sleep_power_mw", 0.0)) * self.epoch_sec

        self.ppg_t_on_s = float(raw_sensors["PPG"].get("t_on_s", self.epoch_sec))
        self.ppg_led_mj = self.ppg_led_power_mw * self.ppg_t_on_s

        # Idle baseline energy per epoch (mJ): MCU sleep + extra rail leakage
        extra_leak_mw = float(cfg.get("idle", {}).get("extra_rail_leakage_mw", 0.0))
        self.idle_mj = (self.mcu.sleep_power_mw + extra_leak_mw) * self.epoch_sec

        # Energy per arithmetic op and tree comparison (pJ -> mJ = 1e-9)
        self.eps_op_mj = self.mcu.eps_op_pj * 1.0e-9
        self.eps_cmp_mj = self.mcu.eps_cmp_pj * 1.0e-9

        # Shared DSP nodes: validate exact coverage against DSP_NODES
        raw_dsp = cfg["shared_dsp_nodes"]
        missing_nodes = [n for n in DSP_NODES if n not in raw_dsp]
        if missing_nodes:
            raise ValueError(f"Missing shared DSP nodes in energy config: {missing_nodes}")
        self.dsp_nodes: tuple[str, ...] = tuple(DSP_NODES)
        self.dsp_node_to_idx: dict[str, int] = {n: i for i, n in enumerate(self.dsp_nodes)}
        self.dsp_ops: np.ndarray = np.array(
            [float(raw_dsp[n]["ops_per_epoch"]) for n in self.dsp_nodes], dtype=np.float64
        )
        self.dsp_sram_bytes: np.ndarray = np.array(
            [float(raw_dsp[n].get("sram_bytes", 0.0)) for n in self.dsp_nodes], dtype=np.float64
        )
        self.dsp_energy_mj: np.ndarray = self.dsp_ops * self.eps_op_mj

        # Classifier inference defaults
        clf_cfg = cfg.get("classifier", {})
        self.default_n_trees = float(clf_cfg.get("n_trees", 100))
        self.default_mean_depth = float(clf_cfg.get("mean_depth", 6.0))
        self.default_n_classes = int(clf_cfg.get("n_classes", 4))
        self.default_bytes_per_node = float(clf_cfg.get("bytes_per_node", 8.0))
        self.clf_energy_mj = self.default_n_trees * self.default_mean_depth * self.eps_cmp_mj

        # Feature marginal ops & dependency incidence matrices
        ops_scale = float(cfg.get("feature_marginal", {}).get("ops_scale", 0.35))
        self.sensor_names: tuple[str, ...] = SENSOR_FRONTS
        self.sensor_to_idx: dict[str, int] = {s: i for i, s in enumerate(SENSOR_FRONTS)}

        self.feat_to_sensor = np.zeros((self.n_features, len(SENSOR_FRONTS)), dtype=bool)
        self.feat_to_dsp = np.zeros((self.n_features, len(self.dsp_nodes)), dtype=bool)
        self.feat_ops = np.zeros(self.n_features, dtype=np.float64)
        self.feat_ram_bytes = np.zeros(self.n_features, dtype=np.float64)

        for j, spec in enumerate(self.registry):
            for s in feature_sensors(spec):
                self.feat_to_sensor[j, self.sensor_to_idx[s]] = True
            for node in spec.shared_dsp_nodes:
                if node not in self.dsp_node_to_idx:
                    raise ValueError(
                        f"Feature {spec.feature_name!r} references unknown DSP node {node!r}"
                    )
                self.feat_to_dsp[j, self.dsp_node_to_idx[node]] = True
            self.feat_ops[j] = ops_scale * (float(spec.mcu_cycles_est) / max(self.mcu.cycles_per_op, 1e-9))
            self.feat_ram_bytes[j] = float(spec.ram_bytes_est)

        self.feat_energy_mj = self.feat_ops * self.eps_op_mj

        # Reference full-set energy E(1) for normalized f3(x) = E(x) / E(1)
        self.full_mask = np.ones(self.n_features, dtype=bool)
        self.e_full_mj = self._raw_total_mj(self.full_mask)

    def _raw_total_mj(
        self,
        mask_bool: np.ndarray,
        *,
        n_trees: float | None = None,
        mean_depth: float | None = None,
    ) -> float:
        if not np.any(mask_bool):
            return self.idle_mj
        z_s = np.any(self.feat_to_sensor[mask_bool], axis=0)
        z_p = np.any(self.feat_to_dsp[mask_bool], axis=0)
        ppg_idx = self.sensor_to_idx["PPG"]
        e_ppg = (self.sensor_afe_mj["PPG"] + self.ppg_led_mj) if z_s[ppg_idx] else 0.0
        e_low = sum(
            self.sensor_afe_mj[s] for s in LOW_POWER_SENSORS if z_s[self.sensor_to_idx[s]]
        )
        e_dsp = float(np.sum(self.dsp_energy_mj[z_p]))
        e_feat = float(np.sum(self.feat_energy_mj[mask_bool]))
        nt = self.default_n_trees if n_trees is None else float(n_trees)
        md = self.default_mean_depth if mean_depth is None else float(mean_depth)
        e_clf = nt * md * self.eps_cmp_mj
        return e_ppg + e_low + e_dsp + e_feat + e_clf + self.idle_mj

    def coerce_mask(self, mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str]) -> np.ndarray:
        """Convert bool/int array or feature-name iterable into length-77 boolean mask."""
        if isinstance(mask, (list, tuple, set)) and mask and isinstance(next(iter(mask)), str):
            out = np.zeros(self.n_features, dtype=bool)
            unknown: list[str] = []
            for name in mask:
                if name not in self.name_to_idx:
                    unknown.append(name)
                else:
                    out[self.name_to_idx[name]] = True
            if unknown:
                raise ValueError(f"Unknown feature name(s) in mask: {unknown[:5]}")
            return out
        arr = np.asarray(mask, dtype=bool)
        if arr.shape != (self.n_features,):
            raise ValueError(f"Expected mask shape ({self.n_features},), got {arr.shape}")
        return arr

    def evaluate(
        self,
        mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str],
        *,
        n_trees: float | None = None,
        mean_depth: float | None = None,
    ) -> EnergyBreakdown:
        """Evaluate full 5-component energy anatomy and battery projection for a feature mask."""
        m = self.coerce_mask(mask)
        n_active = int(np.sum(m))
        if n_active == 0:
            total_mj = self.idle_mj
            e_night_j = (total_mj * self.epochs_per_night) / 1000.0
            nights = self.battery_energy_j / e_night_j if e_night_j > 0 else float("inf")
            return EnergyBreakdown(
                optical_ppg_led_afe_mj=0.0,
                low_power_sensors_mj=0.0,
                shared_dsp_mj=0.0,
                marginal_features_mj=0.0,
                classifier_inference_mj=0.0,
                idle_mj=self.idle_mj,
                total_mj_per_epoch=total_mj,
                f3_relative_energy=total_mj / self.e_full_mj,
                energy_j_per_night=e_night_j,
                projected_battery_nights=nights,
                active_sensors=(),
                active_dsp_nodes=(),
                n_active_features=0,
                ppg_afe_mj=0.0,
                ppg_led_mj=0.0,
                estimate_stamp=self.estimate_stamp,
            )

        z_s = np.any(self.feat_to_sensor[m], axis=0)
        z_p = np.any(self.feat_to_dsp[m], axis=0)

        active_sensors = tuple(s for i, s in enumerate(SENSOR_FRONTS) if z_s[i])
        active_nodes = tuple(n for i, n in enumerate(self.dsp_nodes) if z_p[i])

        ppg_on = bool(z_s[self.sensor_to_idx["PPG"]])
        ppg_afe_mj = self.sensor_afe_mj["PPG"] if ppg_on else 0.0
        ppg_led_mj = self.ppg_led_mj if ppg_on else 0.0
        optical_mj = ppg_afe_mj + ppg_led_mj

        low_power_mj = sum(
            self.sensor_afe_mj[s] for s in LOW_POWER_SENSORS if z_s[self.sensor_to_idx[s]]
        )
        shared_dsp_mj = float(np.sum(self.dsp_energy_mj[z_p]))
        marginal_mj = float(np.sum(self.feat_energy_mj[m]))

        nt = self.default_n_trees if n_trees is None else float(n_trees)
        md = self.default_mean_depth if mean_depth is None else float(mean_depth)
        clf_mj = nt * md * self.eps_cmp_mj

        total_mj = optical_mj + low_power_mj + shared_dsp_mj + marginal_mj + clf_mj + self.idle_mj
        e_night_j = (total_mj * self.epochs_per_night) / 1000.0
        nights = self.battery_energy_j / e_night_j if e_night_j > 0 else float("inf")

        return EnergyBreakdown(
            optical_ppg_led_afe_mj=optical_mj,
            low_power_sensors_mj=low_power_mj,
            shared_dsp_mj=shared_dsp_mj,
            marginal_features_mj=marginal_mj,
            classifier_inference_mj=clf_mj,
            idle_mj=self.idle_mj,
            total_mj_per_epoch=total_mj,
            f3_relative_energy=total_mj / self.e_full_mj,
            energy_j_per_night=e_night_j,
            projected_battery_nights=nights,
            active_sensors=active_sensors,
            active_dsp_nodes=active_nodes,
            n_active_features=n_active,
            ppg_afe_mj=ppg_afe_mj,
            ppg_led_mj=ppg_led_mj,
            estimate_stamp=self.estimate_stamp,
        )

    def energy_mj(self, mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str]) -> float:
        return self.evaluate(mask).total_mj_per_epoch

    def f3(self, mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str]) -> float:
        return self.evaluate(mask).f3_relative_energy

    def canonical_masks(self) -> dict[str, np.ndarray]:
        """Return standard reference feature masks (including ACC, Non-Optical, Full Set)."""
        acc_only = np.array(
            [f.sensor_group == "ACC" for f in self.registry], dtype=bool
        )
        non_optical = np.array(
            [f.sensor_group in ("ACC", "EDA", "TEMP", "TIME") for f in self.registry], dtype=bool
        )
        ppg_only = np.array(
            [f.sensor_group == "PPG" for f in self.registry], dtype=bool
        )
        acc_ppg = np.array(
            [f.sensor_group in ("ACC", "PPG", "CROSS", "TIME") for f in self.registry], dtype=bool
        )
        return {
            "empty": np.zeros(self.n_features, dtype=bool),
            "acc_only": acc_only,
            "non_optical": non_optical,
            "ppg_only": ppg_only,
            "acc_plus_ppg": acc_ppg,
            "full_set": np.ones(self.n_features, dtype=bool),
        }


class AdditiveEnergyModel:
    """Amortized additive per-feature baseline ignoring shared-cost submodularity.

    Assigns each feature j a fixed independent cost c_j obtained by splitting
    every sensor front-end and shared DSP node equally across the features that
    depend on it. Thus E_add(0) == E_idle and E_add(1) == E_dag(1), isolating
    pure structural ranking distortion caused by ignoring shared costs.
    """

    def __init__(self, dag: EnergyDAG) -> None:
        self.dag = dag
        sensor_degree = np.maximum(np.sum(dag.feat_to_sensor, axis=0), 1)
        dsp_degree = np.maximum(np.sum(dag.feat_to_dsp, axis=0), 1)

        sensor_costs = np.array(
            [
                (dag.sensor_afe_mj["PPG"] + dag.ppg_led_mj) if s == "PPG" else dag.sensor_afe_mj[s]
                for s in SENSOR_FRONTS
            ],
            dtype=np.float64,
        )
        self.per_feature_mj = np.zeros(dag.n_features, dtype=np.float64)
        for j in range(dag.n_features):
            s_share = float(np.sum(sensor_costs[dag.feat_to_sensor[j]] / sensor_degree[dag.feat_to_sensor[j]]))
            p_share = float(np.sum(dag.dsp_energy_mj[dag.feat_to_dsp[j]] / dsp_degree[dag.feat_to_dsp[j]]))
            self.per_feature_mj[j] = s_share + p_share + dag.feat_energy_mj[j]

        self.clf_energy_mj = dag.clf_energy_mj
        self.idle_mj = dag.idle_mj
        self.e_full_mj = float(np.sum(self.per_feature_mj) + self.clf_energy_mj + self.idle_mj)

    def energy_mj(self, mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str]) -> float:
        m = self.dag.coerce_mask(mask)
        if not np.any(m):
            return self.idle_mj
        return float(np.sum(self.per_feature_mj[m]) + self.clf_energy_mj + self.idle_mj)

    def f3(self, mask: np.ndarray | Sequence[bool] | Sequence[int] | Sequence[str]) -> float:
        return self.energy_mj(mask) / self.e_full_mj
