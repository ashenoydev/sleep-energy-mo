"""Sensitivity analysis, LED power sweep, and additive-vs-DAG comparison."""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.energy.dag import (
    ESTIMATE_STAMP,
    AdditiveEnergyModel,
    EnergyDAG,
    MCUProfile,
)
from src.energy.mcu_constraints import check_all_profiles
from src.utils.io_atomic import atomic_save_bytes, atomic_save_json
from src.utils.progress import ProgressHeartbeat, enable_live_console


def _pareto_front_mask(utility: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Return boolean mask of points non-dominated for (maximize utility, minimize cost)."""
    n = utility.size
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (utility[j] >= utility[i] and cost[j] <= cost[i]) and (
                utility[j] > utility[i] or cost[j] < cost[i]
            ):
                is_nd[i] = False
                break
    return is_nd


def _analytical_structural_utility(masks: np.ndarray, dag: EnergyDAG) -> np.ndarray:
    """Deterministic structural utility proxy (no target/test leakage; pre-Phase 3B).

    Rewards modality diversity and diminishing returns within each modality so
    the analytical Pareto comparison isolates additive-vs-DAG cost distortion.
    """
    n_masks = masks.shape[0]
    utilities = np.zeros(n_masks, dtype=np.float64)
    # Modality groups aligned to registry sensor_group
    groups = ("ACC", "PPG", "EDA", "TEMP", "CROSS", "TIME")
    grp_weights = {"ACC": 0.30, "PPG": 0.36, "EDA": 0.14, "TEMP": 0.10, "CROSS": 0.06, "TIME": 0.04}
    grp_indices = {
        g: np.array([i for i, f in enumerate(dag.registry) if f.sensor_group == g], dtype=np.int64)
        for g in groups
    }
    for k in range(n_masks):
        m = masks[k]
        u = 0.0
        for g in groups:
            idx = grp_indices[g]
            if idx.size == 0:
                continue
            cnt = float(np.sum(m[idx]))
            if cnt > 0:
                frac = cnt / float(idx.size)
                # Concave diminishing return within each sensor modality
                u += grp_weights[g] * (1.0 - np.exp(-3.0 * frac)) / (1.0 - np.exp(-3.0))
        utilities[k] = u
    return utilities


def _generate_comparison_masks(dag: EnergyDAG, n_masks: int, seed: int) -> tuple[list[str], np.ndarray]:
    """Generate canonical + modality-block + random subsets for DAG vs additive tests."""
    rng = np.random.default_rng(seed)
    canonical = dag.canonical_masks()
    names: list[str] = []
    rows: list[np.ndarray] = []

    for cname in ("acc_only", "non_optical", "ppg_only", "acc_plus_ppg", "full_set"):
        names.append(cname)
        rows.append(canonical[cname])

    # Single-modality small subsets (1, 2, 4 features) highlight shared-cost cliffs
    for grp in ("ACC", "PPG", "EDA", "TEMP"):
        g_idx = [i for i, f in enumerate(dag.registry) if f.sensor_group == grp]
        for k in (1, 2, 4):
            if k <= len(g_idx):
                m = np.zeros(dag.n_features, dtype=bool)
                m[g_idx[:k]] = True
                names.append(f"{grp.lower()}_first_{k}")
                rows.append(m)

    # Random masks across sparsities & sensor subsets
    remaining = max(0, n_masks - len(rows))
    for i in range(remaining):
        mode = i % 3
        m = np.zeros(dag.n_features, dtype=bool)
        if mode == 0:
            # Unrestricted Bernoulli sparsity
            p = float(rng.uniform(0.05, 0.90))
            m = rng.random(dag.n_features) < p
        elif mode == 1:
            # Random modality block subset (1 to 4 sensors)
            active_grps = rng.choice(
                ["ACC", "PPG", "EDA", "TEMP"],
                size=int(rng.integers(1, 5)),
                replace=False,
            )
            allowed = np.array([f.sensor_group in set(active_grps) or f.sensor_group == "TIME" for f in dag.registry])
            p = float(rng.uniform(0.20, 1.00))
            m = allowed & (rng.random(dag.n_features) < p)
        else:
            # Non-optical random subset
            allowed = np.array([f.sensor_group in ("ACC", "EDA", "TEMP", "TIME") for f in dag.registry])
            p = float(rng.uniform(0.15, 0.95))
            m = allowed & (rng.random(dag.n_features) < p)
        if not np.any(m):
            m[int(rng.integers(0, dag.n_features))] = True
        names.append(f"rand_{i:03d}")
        rows.append(m)

    return names, np.vstack(rows)


def compare_additive_vs_dag(
    dag: EnergyDAG,
    *,
    n_masks: int = 192,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare hierarchical shared-cost DAG vs amortized additive baseline."""
    additive = AdditiveEnergyModel(dag)
    names, masks = _generate_comparison_masks(dag, n_masks=n_masks, seed=seed)

    e_dag = np.array([dag.energy_mj(m) for m in masks], dtype=np.float64)
    e_add = np.array([additive.energy_mj(m) for m in masks], dtype=np.float64)
    util = _analytical_structural_utility(masks, dag)

    tau_res = kendalltau(e_dag, e_add)
    rho_res = spearmanr(e_dag, e_add)
    tau = float(tau_res.statistic) if np.isfinite(tau_res.statistic) else float("nan")
    rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else float("nan")

    nd_add = _pareto_front_mask(util, e_add)
    nd_dag = _pareto_front_mask(util, e_dag)
    add_opt_idx = np.flatnonzero(nd_add)
    dominated_under_dag = int(np.sum(~nd_dag[add_opt_idx]))
    frac_dominated = float(dominated_under_dag / add_opt_idx.size) if add_opt_idx.size > 0 else 0.0

    # Relative cost ratio across masks
    ratio = e_add / np.maximum(e_dag, 1e-12)
    return {
        "n_masks_evaluated": int(masks.shape[0]),
        "kendall_tau": round(tau, 5),
        "kendall_tau_pvalue": float(tau_res.pvalue),
        "rank_disagreement_1_minus_tau": round(1.0 - tau, 5) if np.isfinite(tau) else float("nan"),
        "spearman_rho": round(rho, 5),
        "additive_pareto_count": int(add_opt_idx.size),
        "dag_pareto_count": int(np.sum(nd_dag)),
        "additive_optimal_dominated_under_dag": dominated_under_dag,
        "fraction_additive_optimal_dominated_under_dag": round(frac_dominated, 5),
        "median_add_over_dag_ratio": round(float(np.median(ratio)), 4),
        "min_add_over_dag_ratio": round(float(np.min(ratio)), 4),
        "max_add_over_dag_ratio": round(float(np.max(ratio)), 4),
        "note": "Uses analytical concave modality-diversity utility proxy (pre-Phase 3B empirical CV search).",
        "sample_names_first10": names[:10],
    }


def _perturb_config_and_profile(
    base_cfg: dict[str, Any],
    base_mcu: MCUProfile,
    rng: np.random.Generator,
    perturb_frac: float,
) -> tuple[dict[str, Any], MCUProfile]:
    """Multiply all energy constants independently by Uniform(1-p, 1+p)."""
    lo = max(1e-3, 1.0 - float(perturb_frac))
    hi = 1.0 + float(perturb_frac)

    def _jitter(x: float) -> float:
        return float(x) * float(rng.uniform(lo, hi))

    cfg = copy.deepcopy(base_cfg)
    for s_name, sc in cfg["sensors"].items():
        sc["voltage_v"] = _jitter(sc["voltage_v"])
        sc["current_ma"] = _jitter(sc["current_ma"])
        if "led_drive_power_mw" in sc:
            sc["led_drive_power_mw"] = _jitter(sc["led_drive_power_mw"])
    if "idle" in cfg and "extra_rail_leakage_mw" in cfg["idle"]:
        cfg["idle"]["extra_rail_leakage_mw"] = _jitter(cfg["idle"]["extra_rail_leakage_mw"])
    for node_cfg in cfg["shared_dsp_nodes"].values():
        node_cfg["ops_per_epoch"] = _jitter(node_cfg["ops_per_epoch"])
    if "classifier" in cfg:
        cfg["classifier"]["n_trees"] = max(1.0, _jitter(cfg["classifier"]["n_trees"]))
        cfg["classifier"]["mean_depth"] = max(1.0, _jitter(cfg["classifier"]["mean_depth"]))
    if "feature_marginal" in cfg:
        cfg["feature_marginal"]["ops_scale"] = _jitter(cfg["feature_marginal"]["ops_scale"])

    mcu = MCUProfile(
        name=base_mcu.name,
        core=base_mcu.core,
        clock_mhz=base_mcu.clock_mhz,
        flash_kb=base_mcu.flash_kb,
        sram_kb=base_mcu.sram_kb,
        rtos_ble_sram_kb=base_mcu.rtos_ble_sram_kb,
        firmware_base_flash_kb=base_mcu.firmware_base_flash_kb,
        working_memory_sram_kb=base_mcu.working_memory_sram_kb,
        max_epoch_latency_ms=base_mcu.max_epoch_latency_ms,
        vdd_v=_jitter(base_mcu.vdd_v),
        active_power_mw=_jitter(base_mcu.active_power_mw),
        sleep_power_mw=_jitter(base_mcu.sleep_power_mw),
        cycles_per_op=base_mcu.cycles_per_op,
        cycles_per_tree_cmp=base_mcu.cycles_per_tree_cmp,
        eps_op_pj=_jitter(base_mcu.eps_op_pj),
        eps_cmp_pj=_jitter(base_mcu.eps_cmp_pj),
        wakeup_latency_ms=base_mcu.wakeup_latency_ms,
        board_measurement_status=base_mcu.board_measurement_status,
    )
    return cfg, mcu


def run_led_power_sweep(
    base_cfg: dict[str, Any],
    mcu_profile: MCUProfile,
    led_powers_mw: Sequence[float] = (0.1, 0.5, 1.5, 3.0, 5.0),
    *,
    use_progress: bool = True,
) -> pd.DataFrame:
    """Sweep PPG LED drive power over [0.1, 0.5, 1.5, 3.0, 5.0] mW."""
    rows: list[dict[str, Any]] = []
    hb = ProgressHeartbeat(
        total=len(led_powers_mw),
        desc="LED Power Sweep",
        every_sec=10.0,
        every_n=1,
        disable_tqdm=not use_progress,
    )
    try:
        for p_led in led_powers_mw:
            dag = EnergyDAG(base_cfg, mcu_profile, led_power_mw_override=float(p_led))
            cmasks = dag.canonical_masks()
            b_acc = dag.evaluate(cmasks["acc_only"])
            b_nonopt = dag.evaluate(cmasks["non_optical"])
            b_acc_ppg = dag.evaluate(cmasks["acc_plus_ppg"])
            b_full = dag.evaluate(cmasks["full_set"])

            cliff_ratio = b_acc_ppg.total_mj_per_epoch / max(b_acc.total_mj_per_epoch, 1e-12)
            for mname, bd in (
                ("acc_only", b_acc),
                ("non_optical", b_nonopt),
                ("acc_plus_ppg", b_acc_ppg),
                ("full_set", b_full),
            ):
                d = bd.to_dict()
                rows.append(
                    {
                        "mcu_profile": mcu_profile.name,
                        "led_power_mw": float(p_led),
                        "mask_name": mname,
                        "optical_ppg_led_afe_mj": d["optical_ppg_led_afe_mj"],
                        "low_power_sensors_mj": d["low_power_sensors_mj"],
                        "shared_dsp_mj": d["shared_dsp_mj"],
                        "marginal_features_mj": d["marginal_features_mj"],
                        "classifier_inference_mj": d["classifier_inference_mj"],
                        "idle_mj": d["idle_mj"],
                        "total_mj_per_epoch": d["total_mj_per_epoch"],
                        "f3_relative_energy": d["f3_relative_energy"],
                        "energy_j_per_night": d["energy_j_per_night"],
                        "projected_battery_nights": d["projected_battery_nights"],
                        "optical_cliff_acc_ppg_over_acc": round(cliff_ratio, 3),
                        "estimate_stamp": ESTIMATE_STAMP,
                    }
                )
            hb.update(1, extra_kv=f"led={p_led:.1f}mW | cliff={cliff_ratio:.1f}x")
    finally:
        hb.close()
    return pd.DataFrame(rows)


def run_monte_carlo_sensitivity(
    base_cfg: dict[str, Any],
    mcu_profile: MCUProfile,
    *,
    n_draws: int = 500,
    perturb_frac: float = 0.50,
    seed: int = 42,
    heartbeat_every_n: int = 25,
    heartbeat_every_sec: float = 10.0,
    use_progress: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run Monte Carlo +/-perturb_frac sweep across all energy constants."""
    rng = np.random.default_rng(seed)
    nom_dag = EnergyDAG(base_cfg, mcu_profile)
    cmasks = nom_dag.canonical_masks()
    tracked_names = ["acc_only", "non_optical", "ppg_only", "acc_plus_ppg", "full_set"]
    tracked_masks = np.vstack([cmasks[n] for n in tracked_names])

    nom_e = np.array([nom_dag.energy_mj(m) for m in tracked_masks], dtype=np.float64)
    nom_util = _analytical_structural_utility(tracked_masks, nom_dag)
    nom_rank = np.argsort(np.argsort(nom_e))
    nom_nd = _pareto_front_mask(nom_util, nom_e)

    n_tracked = len(tracked_names)
    draw_total_mj = np.zeros((n_draws, n_tracked), dtype=np.float64)
    draw_f3 = np.zeros((n_draws, n_tracked), dtype=np.float64)
    draw_nights = np.zeros((n_draws, n_tracked), dtype=np.float64)
    draw_rank_match = np.zeros((n_draws, n_tracked), dtype=np.float64)
    draw_pareto_survival = np.zeros((n_draws, n_tracked), dtype=np.float64)
    draw_kendall_tau = np.zeros(n_draws, dtype=np.float64)

    hb = ProgressHeartbeat(
        total=n_draws,
        desc=f"MC Sensitivity (±{int(round(perturb_frac * 100))}%)",
        every_sec=heartbeat_every_sec,
        every_n=heartbeat_every_n,
        disable_tqdm=not use_progress,
    )
    try:
        for d_idx in range(n_draws):
            p_cfg, p_mcu = _perturb_config_and_profile(base_cfg, mcu_profile, rng, perturb_frac)
            p_dag = EnergyDAG(p_cfg, p_mcu)
            e_vec = np.zeros(n_tracked, dtype=np.float64)
            for j in range(n_tracked):
                bd = p_dag.evaluate(tracked_masks[j])
                e_vec[j] = bd.total_mj_per_epoch
                draw_total_mj[d_idx, j] = bd.total_mj_per_epoch
                draw_f3[d_idx, j] = bd.f3_relative_energy
                draw_nights[d_idx, j] = bd.projected_battery_nights

            ranks = np.argsort(np.argsort(e_vec))
            draw_rank_match[d_idx] = (ranks == nom_rank).astype(np.float64)
            nd = _pareto_front_mask(nom_util, e_vec)
            draw_pareto_survival[d_idx] = nd.astype(np.float64)
            tau = kendalltau(nom_e, e_vec).statistic
            draw_kendall_tau[d_idx] = float(tau) if np.isfinite(tau) else 0.0

            hb.update(
                1,
                extra_kv=f"mean_tau={np.mean(draw_kendall_tau[: d_idx + 1]):.4f}",
            )
    finally:
        hb.close()

    rows: list[dict[str, Any]] = []
    for j, mname in enumerate(tracked_names):
        rows.append(
            {
                "mask_name": mname,
                "nominal_mj": round(float(nom_e[j]), 4),
                "mc_mj_mean": round(float(np.mean(draw_total_mj[:, j])), 4),
                "mc_mj_p5": round(float(np.percentile(draw_total_mj[:, j], 5)), 4),
                "mc_mj_p50": round(float(np.percentile(draw_total_mj[:, j], 50)), 4),
                "mc_mj_p95": round(float(np.percentile(draw_total_mj[:, j], 95)), 4),
                "mc_f3_mean": round(float(np.mean(draw_f3[:, j])), 5),
                "mc_f3_p5": round(float(np.percentile(draw_f3[:, j], 5)), 5),
                "mc_f3_p95": round(float(np.percentile(draw_f3[:, j], 95)), 5),
                "mc_nights_p5": round(float(np.percentile(draw_nights[:, j], 5)), 2),
                "mc_nights_p50": round(float(np.percentile(draw_nights[:, j], 50)), 2),
                "mc_nights_p95": round(float(np.percentile(draw_nights[:, j], 95)), 2),
                "nominal_on_pareto": bool(nom_nd[j]),
                "exact_energy_rank_survival": round(float(np.mean(draw_rank_match[:, j])), 4),
                "pareto_survival_rate": round(float(np.mean(draw_pareto_survival[:, j])), 4),
            }
        )

    summary = {
        "n_draws": int(n_draws),
        "perturb_frac": float(perturb_frac),
        "seed": int(seed),
        "mean_kendall_tau_vs_nominal": round(float(np.mean(draw_kendall_tau)), 5),
        "p5_kendall_tau_vs_nominal": round(float(np.percentile(draw_kendall_tau, 5)), 5),
        "fraction_exact_order_preserved": round(
            float(np.mean(np.all(draw_rank_match == 1.0, axis=1))), 4
        ),
        "estimate_stamp": ESTIMATE_STAMP,
    }
    return summary, pd.DataFrame(rows)


def run_energy_stage(
    cfg: dict[str, Any],
    *,
    code_dir: Path,
    output_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Orchestrate Phase 3A energy model analysis and write artifacts atomically."""
    enable_live_console()
    t0 = time.monotonic()

    primary_mcu_path = code_dir / str(cfg.get("mcu_profile", "configs/mcu_profiles/nrf52840.yaml"))
    comp_mcu_path = code_dir / str(cfg.get("comparison_mcu_profile", "configs/mcu_profiles/apollo4.yaml"))
    primary_mcu = MCUProfile.from_yaml(primary_mcu_path)
    comp_mcu = MCUProfile.from_yaml(comp_mcu_path)

    dag = EnergyDAG(cfg, primary_mcu)
    cmasks = dag.canonical_masks()

    # 1. Canonical mask 5-component energy anatomy + MCU constraints
    anatomy_rows: list[dict[str, Any]] = []
    for mname in ("empty", "acc_only", "non_optical", "ppg_only", "acc_plus_ppg", "full_set"):
        bd = dag.evaluate(cmasks[mname]).to_dict()
        mcu_checks = check_all_profiles(cmasks[mname], dag, (primary_mcu, comp_mcu))
        row: dict[str, Any] = {"mask_name": mname, **bd}
        for pname, cres in mcu_checks.items():
            row[f"{pname}_sram_kb"] = round(cres["peak_sram_bytes"] / 1024.0, 2)
            row[f"{pname}_flash_kb"] = round(cres["flash_bytes"] / 1024.0, 2)
            row[f"{pname}_latency_ms"] = cres["latency_ms"]
            row[f"{pname}_status"] = cres["status"]
        anatomy_rows.append(row)
    anatomy_df = pd.DataFrame(anatomy_rows)

    # 2. Additive vs DAG comparison
    sens_cfg = cfg.get("sensitivity", {})
    n_comp_masks = 48 if smoke_test else int(sens_cfg.get("n_comparison_masks", 192))
    add_vs_dag = compare_additive_vs_dag(dag, n_masks=n_comp_masks, seed=int(cfg.get("seed", 42)))

    # 3. PPG LED drive power sweep
    led_powers = cfg.get("led_power_sweep_mw", [0.1, 0.5, 1.5, 3.0, 5.0])
    led_df = run_led_power_sweep(cfg, primary_mcu, led_powers_mw=led_powers, use_progress=True)

    # 4. Monte Carlo +/-50% sensitivity sweep
    n_draws = 50 if smoke_test else int(sens_cfg.get("n_draws", 500))
    perturb_frac = float(sens_cfg.get("perturb_frac", 0.50))
    hb_every_n = 25 if not smoke_test else 25
    hb_every_sec = float(sens_cfg.get("heartbeat_every_sec", 10.0))
    mc_summary, mc_df = run_monte_carlo_sensitivity(
        cfg,
        primary_mcu,
        n_draws=n_draws,
        perturb_frac=perturb_frac,
        seed=int(cfg.get("seed", 42)),
        heartbeat_every_n=hb_every_n,
        heartbeat_every_sec=hb_every_sec,
        use_progress=True,
    )

    out_energy_dir = output_dir / "energy"
    out_energy_dir.mkdir(parents=True, exist_ok=True)

    anatomy_csv = out_energy_dir / "energy_anatomy_canonical.csv"
    led_csv = out_energy_dir / "led_power_sweep.csv"
    mc_csv = out_energy_dir / "mc_sensitivity_pareto_survival.csv"
    summary_json = out_energy_dir / "energy_summary.json"

    atomic_save_bytes(anatomy_df.to_csv(index=False).encode("utf-8"), anatomy_csv, scratch_dir)
    atomic_save_bytes(led_df.to_csv(index=False).encode("utf-8"), led_csv, scratch_dir)
    atomic_save_bytes(mc_df.to_csv(index=False).encode("utf-8"), mc_csv, scratch_dir)

    key_3_rows = anatomy_df[anatomy_df["mask_name"].isin(["acc_only", "non_optical", "full_set"])][
        [
            "mask_name",
            "n_active_features",
            "optical_ppg_led_afe_mj",
            "low_power_sensors_mj",
            "shared_dsp_mj",
            "marginal_features_mj",
            "classifier_inference_mj",
            "idle_mj",
            "total_mj_per_epoch",
            "f3_relative_energy",
            "energy_j_per_night",
            "projected_battery_nights",
            "nrf52840_status",
            "apollo4_status",
        ]
    ].to_dict(orient="records")

    elapsed = time.monotonic() - t0
    summary = {
        "stage": "energy",
        "smoke_test": bool(smoke_test),
        "runtime_sec": round(elapsed, 3),
        "estimate_stamp": ESTIMATE_STAMP,
        "board_power_status": str(cfg.get("measurement", {}).get("board_power_status", "PENDING")),
        "n_features_mapped": dag.n_features,
        "n_dsp_nodes_mapped": len(dag.dsp_nodes),
        "primary_mcu": primary_mcu.name,
        "comparison_mcu": comp_mcu.name,
        "battery_energy_mwh": dag.battery_energy_mwh,
        "battery_energy_j": dag.battery_energy_j,
        "canonical_3row_anatomy": key_3_rows,
        "additive_vs_dag": add_vs_dag,
        "mc_sensitivity": mc_summary,
        "led_sweep_cliff_ratios": {
            f"{float(p):.1f}mW": float(
                led_df[(led_df["led_power_mw"] == float(p)) & (led_df["mask_name"] == "acc_plus_ppg")][
                    "optical_cliff_acc_ppg_over_acc"
                ].iloc[0]
            )
            for p in led_powers
        },
        "output_paths": {
            "energy_summary_json": str(summary_json),
            "anatomy_csv": str(anatomy_csv),
            "led_sweep_csv": str(led_csv),
            "mc_survival_csv": str(mc_csv),
        },
    }
    atomic_save_json(summary, summary_json, scratch_dir)
    return summary
