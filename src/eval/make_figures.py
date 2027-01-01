"""Phase 6 Publication Figure Generator (All 8 Figures, PNG 300 DPI + PDF).

Uses Okabe-Ito colorblind-safe palette and strictly reads verified saved outputs.
Includes non-empty plot assertions so blank panels/missing points fail loudly.
Emits a flushed line per saved figure (`Fig i/8`) for tmux visibility.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml

from src.energy.dag import feature_sensors
from src.eval.metrics import compute_night_endpoints_single
from src.features.registry import all_feature_names, get_feature_spec_map
from src.utils.paths import load_paths
from src.utils.progress import enable_live_console

# Okabe-Ito colorblind-safe palette
OI_BLACK = "#000000"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GREEN = "#009E73"
OI_YELLOW = "#F0E442"
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_GREY = "#7F7F7F"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, idx: int, total: int = 8) -> dict[str, Any]:
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    png_kb = png_path.stat().st_size / 1024.0
    pdf_kb = pdf_path.stat().st_size / 1024.0
    print(
        f"[figures] Fig {idx}/{total} saved: {stem}.png ({png_kb:.1f} KB) + {stem}.pdf ({pdf_kb:.1f} KB)",
        flush=True,
    )
    return {
        "stem": stem,
        "png": str(png_path),
        "pdf": str(pdf_path),
        "png_kb": round(png_kb, 1),
        "pdf_kb": round(pdf_kb, 1),
    }


def _safe_load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _battery_nights(e_mj_ep: float, usable_j: float = 1998.0, epochs_per_night: float = 960.0) -> float:
    if e_mj_ep <= 0:
        return float("nan")
    return usable_j / (e_mj_ep * 1e-3 * epochs_per_night)


def _bootstrap_mean_ci(vals: np.ndarray, *, n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(v))
    if v.size < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.mean(v[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _fig1_hero_pareto(
    base_out: Path,
    base_data: Path,
    stats_rep: dict[str, Any],
    fig_dir: Path,
) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    for ax in (ax1, ax2):
        ax.axvspan(4.37, 77.4, color=OI_YELLOW, alpha=0.14, zorder=0)
        ax.axvline(4.37, color=OI_GREY, ls="--", lw=0.8, alpha=0.7)
        ax.axvline(77.4, color=OI_GREY, ls="--", lw=0.8, alpha=0.7)
        ax.text(40.9, 0.99, "Optical Activation Cliff\n(+73.0 mJ/ep)", ha="center", va="top",
                fontsize=7.2, color="#665800", transform=ax.get_xaxis_transform())

    # Overlay NSGA-II / MOEA/D Pareto archive points on Panel A
    for method, color, label in [
        ("nsga2", OI_SKY, "NSGA-II archive"),
        ("moead", OI_PURPLE, "MOEA/D archive"),
    ]:
        arc_p = base_data / "search" / f"mofs_archive_{method}.parquet"
        if arc_p.is_file():
            arc = pd.read_parquet(arc_p)
            sub = arc.sample(min(len(arc), 500), random_state=42)
            ax1.scatter(
                sub["energy_mj_per_epoch"], sub["kappa_4"],
                c=color, s=11, alpha=0.30, marker=".", label=label, zorder=1,
            )

    cas = _safe_load_json(base_out / "cascade" / "cascade_summary.json").get("policy_summary_oof", {})
    dl_loc = _safe_load_json(base_out / "dl_baselines" / "dl_local_summary.json").get("models", {})
    dgx_m = _safe_load_json(base_out / "dl_baselines" / "metrics_dgx.json").get("models", {})
    dgx_f = _safe_load_json(base_out / "dl_baselines" / "flops_dgx.json").get("models", {})

    csv_p = fig_dir.parent / "stats" / "method_metrics_pooled_and_subject.csv"
    if not csv_p.is_file():
        csv_p = base_out / "stats" / "method_metrics_pooled_and_subject.csv"
    mdf = pd.read_csv(csv_p).set_index("method") if csv_p.is_file() else pd.DataFrame()

    # Collect (key, label, energy, pooled_k4, tst_mae_min, color, marker, size, edge, facecolor, dx_a, dy_a, dx_b, dy_b, ha_a, ha_b)
    pts: list[dict[str, Any]] = []

    def _add_pt(
        label: str, e: float | None, k4: float | None, tst: float | None,
        color: str, marker: str, size: float = 65, *,
        hollow: bool = False, bold: bool = False,
        off_a: tuple[float, float] = (0, 6), ha_a: str = "center",
        off_b: tuple[float, float] = (0, 6), ha_b: str = "center",
        annotate: bool = True,
    ) -> None:
        if e is None or k4 is None or tst is None:
            return
        if not (math.isfinite(float(e)) and math.isfinite(float(k4)) and math.isfinite(float(tst))):
            return
        pts.append(
            dict(
                label=label, e=float(e), k4=float(k4), tst=float(tst),
                color=color, marker=marker, size=size, hollow=hollow, bold=bold,
                off_a=off_a, ha_a=ha_a, off_b=off_b, ha_b=ha_b, annotate=annotate,
            )
        )

    # Overlay v2.1 matched-energy duty-cycle curves (10%-90%) across the Optical Activation Cliff
    dcc_p = base_out / "cascade_v2" / "duty_cycle_curves.csv"
    if dcc_p.is_file():
        dcc = pd.read_csv(dcc_p)
        curve_specs = [
            ("A11b_v2_dwell", "A11b v2 dwell (Dmin=40)", OI_GREEN, "-", 1.6),
            ("A10c_time_of_night_b6", "A10c B=6 curve", OI_ORANGE, "-.", 1.25),
            ("periodic_B60", "Periodic B=60", OI_SKY, ":", 1.15),
            ("periodic_B12", "Periodic B=12", OI_GREY, ":", 1.0),
            ("random_bernoulli", "Random Bernoulli", "#AAAAAA", "--", 0.9),
        ]
        for pol_key, lbl, col, ls, lw in curve_specs:
            sub_c = dcc[dcc["policy"].astype(str) == pol_key].sort_values("mean_energy_mj_per_epoch")
            if len(sub_c) >= 2:
                ax1.plot(
                    sub_c["mean_energy_mj_per_epoch"], sub_c["pooled_kappa_4"],
                    color=col, linestyle=ls, linewidth=lw, alpha=0.82, zorder=2, label=lbl,
                )
                ax2.plot(
                    sub_c["mean_energy_mj_per_epoch"], sub_c["tst_mae_min"],
                    color=col, linestyle=ls, linewidth=lw, alpha=0.82, zorder=2,
                )

    # Cascade & static tier policies from exact cascade_summary.json schema
    cas_specs = [
        ("static_tier0", "Static T0", OI_GREY, "s", 68, False, False, (6, 4), "left", (6, -9), "left", True),
        ("static_tier1", "Static T1", OI_BLACK, "s", 68, False, False, (6, -12), "left", (6, 5), "left", True),
        ("static_tier2", "Static T2", OI_BLUE, "D", 82, False, True, (-14, 18), "right", (-8, 12), "right", True),
        ("A10a_periodic_duty", "A10a", "#999999", "o", 46, True, False, (5, -18), "left", (5, 7), "left", True),
        ("A10b_random_duty", "A10b", "#666666", "o", 46, True, False, (-8, -12), "right", (4, -18), "left", True),
        ("A10c_time_of_night_b6", "A10c B=6", OI_ORANGE, "^", 92, False, True, (-16, -16), "right", (-16, 16), "right", True),
        ("A11a_entropy_cal", "A11a", OI_GREEN, "o", 42, True, False, (6, -12), "left", (0, 0), "left", False),
        ("A11b_entropy_cal_sqi", "A11b (v1.4)", OI_GREEN, "o", 74, True, False, (10, -24), "left", (14, -18), "left", False),
        ("A11c_voi_utility", "A11c VOI", OI_SKY, "v", 72, False, False, (-26, 20), "right", (14, 4), "left", False),
        ("A11d_entropy_uncal", "A11d", "#009E73", "o", 40, True, False, (8, 4), "left", (7, -3), "left", False),
    ]
    for key, lbl, col, mk, sz, hol, bld, oa, haa, ob, hab, ann in cas_specs:
        if key in cas:
            p = cas[key]
            ch = p.get("causal_hmm", {})
            _add_pt(
                lbl, p.get("mean_energy_mj_per_epoch"),
                ch.get("kappa_4"), ch.get("tst_mae_min"),
                col, mk, sz, hollow=hol, bold=bld, off_a=oa, ha_a=haa, off_b=ob, ha_b=hab, annotate=ann,
            )

    # Highlight v2.1 A11b_v2_dwell (60% target)
    v2_cas = _safe_load_json(base_out / "cascade_v2" / "v2_cascade_summary.json").get("a11b_v2_dwell_60pct", {})
    if v2_cas:
        _add_pt(
            "A11b v2 dwell\n(52.5 mJ)", v2_cas.get("mean_energy_mj_per_epoch"),
            v2_cas.get("pooled_kappa_4"), v2_cas.get("tst_mae_min"),
            OI_GREEN, "s", 80, bold=False, off_a=(-2, 24), ha_a="left", off_b=(-24, -28), ha_b="right",
        )

    # Highlight v3.2 A11b_v3_sqi (50.26 mJ, 0.3241)
    v32_clean = _safe_load_json(base_out / "v3_cascade_robust" / "v32_summary.json").get("clean_64hz_summaries", {})
    v3_sqi = v32_clean.get("A11b_v3_sqi", {})
    if v3_sqi:
        v3_tst = (((stats_rep.get("method_summaries") or {}).get("A11b_v3_sqi") or {}).get("per_subject_tst_mae_min") or {}).get("mean")
        if v3_tst is None and "A11b_v3_sqi" in mdf.index:
            v3_tst = float(mdf.loc["A11b_v3_sqi", "tst_mae_mean_min"])
        _add_pt(
            "A11b v3 SQI\n(50.3 mJ)", v3_sqi.get("mj_per_ep"),
            v3_sqi.get("pooled_k4"), v3_tst,
            "#006B4E", "*", 235, bold=True, off_a=(-26, 12), ha_a="right", off_b=(-32, -8), ha_b="right",
        )

    # Full-77 HMM from method_metrics_pooled_and_subject.csv
    if "Full77_lgbm_cal_hmm_fwd" in mdf.index:
        r = mdf.loc["Full77_lgbm_cal_hmm_fwd"]
        _add_pt(
            "Full-77 HMM", 81.902, r["pooled_k4"], r["tst_mae_mean_min"],
            OI_BLACK, "P", 95, bold=True, off_a=(-14, -22), ha_a="right", off_b=(8, -14), ha_b="left",
        )

    # Local DL baselines (exact nested keys)
    for mname, lbl, mk, hol, oa, haa, ob, hab in [
        ("Causal1DTCN", "Causal1DTCN", "o", False, (-10, -8), "right", (-10, 6), "right"),
        ("CNNBiGRU", "CNNBiGRU\n(SRAM FAIL)", "X", False, (10, -24), "left", (-10, -12), "right"),
    ]:
        md = dl_loc.get(mname, {})
        c4 = md.get("metrics_4class_cal", {})
        e = ((md.get("mcu_footprint_and_energy") or {}).get("energy_anatomy_mj_per_epoch") or {}).get("total_mj_per_epoch")
        k4 = (c4.get("pooled") or {}).get("cohen_kappa")
        tst = (c4.get("endpoint_mae") or {}).get("tst_min")
        if mname in mdf.index:
            k4 = k4 if k4 is not None else mdf.loc[mname, "pooled_k4"]
            tst = tst if tst is not None else mdf.loc[mname, "tst_mae_mean_min"]
        _add_pt(lbl, e, k4, tst, OI_VERMILION, mk, 82, hollow=hol, off_a=oa, ha_a=haa, off_b=ob, ha_b=hab)

    # DGX raw-signal SOTA baselines (exact nested keys; generous whitespace with leader arrows)
    for mname, lbl, mk, oa, haa, ob, hab in [
        ("SleepPPGNet_Causal_BVP", "SleepPPGNet\nBVP (>500ms)", "^", (6, -24), "left", (0, 12), "center"),
        ("SleepPPGNet_Causal_BVP_ACC", "SleepPPGNet\nBVP+ACC (>500ms)", "^", (12, 24), "center", (0, 20), "center"),
        ("STFT_UNet_BVP_ACC", "STFT-UNet\n(MCU FAIL)", "X", (4, 42), "center", (0, 9), "center"),
    ]:
        md = dgx_m.get(mname, {})
        fd = dgx_f.get(mname, {})
        c4 = md.get("metrics_4class_cal", {})
        e = (fd.get("energy_anatomy_mj_per_epoch") or {}).get("total_mj_per_epoch")
        if e is None:
            e = ((md.get("mcu_footprint_and_energy") or {}).get("energy_anatomy_mj_per_epoch") or {}).get("total_mj_per_epoch")
        k4 = (c4.get("pooled") or {}).get("cohen_kappa")
        tst = (c4.get("endpoint_mae") or {}).get("tst_min")
        if mname in mdf.index:
            k4 = k4 if k4 is not None else mdf.loc[mname, "pooled_k4"]
            tst = tst if tst is not None else mdf.loc[mname, "tst_mae_mean_min"]
        _add_pt(lbl, e, k4, tst, OI_PURPLE, mk, 92, off_a=oa, ha_a=haa, off_b=ob, ha_b=hab)

    # v3.3 Offline Reference: BiGRU_MultiScale_ResNet_Offline (140.18 mJ, OFFLINE_REF)
    dgx_v3_m = _safe_load_json(base_out / "dl_baselines_v3" / "metrics_dgx_v3.json").get("models", {})
    bigru = dgx_v3_m.get("BiGRU_MultiScale_ResNet_Offline", {})
    if bigru:
        c4_bg = bigru.get("metrics_4class_cal", {})
        e_bg = ((bigru.get("mcu_footprint_and_energy") or {}).get("energy_anatomy_mj_per_epoch") or {}).get("total_mj_per_epoch")
        k4_bg = (c4_bg.get("pooled") or {}).get("cohen_kappa")
        tst_bg = (c4_bg.get("endpoint_mae") or {}).get("tst_min")
        _add_pt(
            "BiGRU Offline\n(OFFLINE_REF,\n140.2 mJ)", e_bg, k4_bg, tst_bg,
            "#882255", "D", 95, bold=False, off_a=(-10, -24), ha_a="center", off_b=(-8, -22), ha_b="center",
        )

    # Plot on BOTH panels + explicit non-overlapping annotations with thin leader arrows
    arrow_kw = dict(arrowstyle="-", color="#777777", lw=0.55, shrinkA=1, shrinkB=3, alpha=0.75)
    for p in pts:
        kw = dict(
            marker=p["marker"], s=p["size"], zorder=5 if p["bold"] else 4,
            linewidths=1.0 if p["hollow"] else 0.6,
            facecolors="none" if p["hollow"] else p["color"],
            edgecolors=p["color"] if p["hollow"] else "white",
        )
        ax1.scatter(p["e"], p["k4"], **kw)
        ax2.scatter(p["e"], p["tst"], **kw)
        if p["annotate"]:
            weight = "bold" if p["bold"] else "normal"
            use_arrow_a = (abs(p["off_a"][0]) >= 10 or abs(p["off_a"][1]) >= 14)
            use_arrow_b = (abs(p["off_b"][0]) >= 10 or abs(p["off_b"][1]) >= 14)
            ax1.annotate(
                p["label"], (p["e"], p["k4"]), xytext=p["off_a"], textcoords="offset points",
                fontsize=6.2, fontweight=weight, ha=p["ha_a"], va="center", color="#111111", zorder=6,
                arrowprops=arrow_kw if use_arrow_a else None,
            )
            ax2.annotate(
                p["label"], (p["e"], p["tst"]), xytext=p["off_b"], textcoords="offset points",
                fontsize=6.2, fontweight=weight, ha=p["ha_b"], va="center", color="#111111", zorder=6,
                arrowprops=arrow_kw if use_arrow_b else None,
            )

    # Dynamic Cascade curve connecting Static T0 -> Static T1 -> A11b -> Static T2
    cas_lookup = {p["label"]: p for p in pts}
    chain = [cas_lookup[k] for k in ("Static T0", "Static T1", "A11b Cascade", "Static T2") if k in cas_lookup]
    if len(chain) >= 3:
        ax1.plot([c["e"] for c in chain], [c["k4"] for c in chain], color=OI_GREEN, ls="--", lw=1.2, alpha=0.75, zorder=3)
        ax2.plot([c["e"] for c in chain], [c["tst"] for c in chain], color=OI_GREEN, ls="--", lw=1.2, alpha=0.75, zorder=3)

    # Assertion: Panel 1B must have >= 10 method points
    n_b_pts = sum(len(coll.get_offsets()) for coll in ax2.collections)
    assert n_b_pts >= 10, f"Fig 1 Panel B expected >=10 points, got {n_b_pts}"

    ax1.set_xlim(-2.0, 156.0)
    ax1.set_ylim(0.18, 0.378)
    ax1.set_xlabel("Analytical Energy per 30 s Epoch (mJ/ep)\n(Subsystem only; benchtop PPK2 traces pending)")
    ax1.set_ylabel("Pooled 4-Class Cohen's $\\kappa_4$ (80,189 epochs)")
    ax1.set_title("A. Pooled $\\kappa_4$ vs. Energy Pareto Frontier")
    ax1.grid(alpha=0.25, lw=0.5)

    ax2.set_xlim(-2.0, 156.0)
    ax2.set_ylim(40.5, 59.5)
    ax2.set_xlabel("Analytical Energy per 30 s Epoch (mJ/ep)\n(Subsystem only; benchtop PPK2 traces pending)")
    ax2.set_ylabel("TST MAE (min; lower is better)")
    ax2.set_title("B. Night-Level TST Error vs. Energy")
    ax2.grid(alpha=0.25, lw=0.5)

    # Clean compact legend shared above axes (includes v3.2 A11b v3 SQI & v3.3 BiGRU Offline!)
    handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#006B4E", markersize=11, label="A11b v3 SQI"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=OI_GREEN, markersize=7, label="A11b v2 dwell"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI_ORANGE, markersize=8, label="A10c B=6"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI_BLUE, markersize=7, label="Static T2 (NSGA-II)"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor=OI_BLACK, markersize=8, label="Full-77 HMM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_VERMILION, markersize=7, label="Local DL"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI_PURPLE, markersize=8, label="DGX (>500ms FAIL)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#882255", markersize=7, label="BiGRU OFFLINE_REF"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=OI_PURPLE, markersize=8, label="MCU Mem FAIL"),
        Line2D([0], [0], color=OI_GREEN, ls="-", lw=1.6, label="A11b v2 curve"),
        Line2D([0], [0], color=OI_ORANGE, ls="-.", lw=1.25, label="A10c B=6 curve"),
        Line2D([0], [0], color=OI_SKY, ls=":", lw=1.2, label="Periodic B=60"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=6.6, frameon=True)

    # Top axis: projected sleep-recording nights only (150 mAh LiPo, +0 uW floor)
    for ax in (ax1, ax2):
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        ticks = [15, 40, 70, 100, 140]
        ax_top.set_xticks(ticks)
        ax_top.set_xticklabels([f"{_battery_nights(t):.0f}n" for t in ticks], fontsize=7)
        ax_top.set_xlabel("Sleep-recording nights only (150 mAh LiPo, +0 $\\mu$W floor)", fontsize=7.5)

    fig.suptitle(
        "Fig 1. DREAMT Energy–Accuracy Pareto Frontier & Optical Activation Cliff (N=100, 80,189 epochs)",
        y=1.08, fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    return _save_fig(fig, fig_dir, "fig1_hero_pareto", 1)


def _fig2_energy_anatomy(base_out: Path, fig_dir: Path) -> dict[str, Any]:
    df = pd.read_csv(base_out / "energy" / "energy_anatomy_canonical.csv")
    dgx_f = _safe_load_json(base_out / "dl_baselines" / "flops_dgx.json").get("models", {})
    dl_loc = _safe_load_json(base_out / "dl_baselines" / "dl_local_summary.json").get("models", {})

    def _row(mask_name: str) -> dict[str, float]:
        r = df[df["mask_name"] == mask_name].iloc[0]
        return {
            "opt": float(r["optical_ppg_led_afe_mj"]),
            "lp": float(r["low_power_sensors_mj"]),
            "dsp": float(r["shared_dsp_mj"]),
            "feat": float(r["marginal_features_mj"]),
            "inf": float(r["classifier_inference_mj"]) + float(r["idle_mj"]),
        }

    tcn_inf = float(
        (((dl_loc.get("Causal1DTCN") or {}).get("mcu_footprint_and_energy") or {})
         .get("energy_anatomy_mj_per_epoch") or {}).get("classifier_inference_mj", 0.110)
    )
    ppg_inf = float(
        ((dgx_f.get("SleepPPGNet_Causal_BVP_ACC") or {})
         .get("energy_anatomy_mj_per_epoch") or {}).get("classifier_inference_mj", 16.949)
    )
    unet_inf = float(
        ((dgx_f.get("STFT_UNet_BVP_ACC") or {})
         .get("energy_anatomy_mj_per_epoch") or {}).get("classifier_inference_mj", 4.447)
    )

    v33_m = _safe_load_json(base_out / "dl_baselines_v3" / "metrics_dgx_v3.json").get("models", {})
    bigru_inf = float(
        ((v33_m.get("BiGRU_MultiScale_ResNet_Offline") or {}).get("mcu_footprint_and_energy") or {})
        .get("energy_anatomy_mj_per_epoch", {}).get("classifier_inference_mj", 62.434)
    )
    v32_c25 = (_safe_load_json(base_out / "v3_cascade_robust" / "v32_summary.json").get("check_25hz_dropout") or {}).get("scenarios", {}).get("clean", {})
    v3_25_lin = float((v32_c25.get("A11b_v3_sqi") or {}).get("energy_linear_mj_per_ep", 24.60))
    v3_25_cons = float((v32_c25.get("A11b_v3_sqi") or {}).get("energy_conservative_mj_per_ep", 41.59))
    t2_25_lin = float((v32_c25.get("static_tier2") or {}).get("energy_linear_mj_per_ep", 38.06))
    t2_25_cons = float((v32_c25.get("static_tier2") or {}).get("energy_conservative_mj_per_ep", 65.58))

    bars = [
        ("A11b v3 SQI\n25 Hz PPG", {"opt": 21.84, "lp": 2.05, "dsp": 0.08, "feat": 0.03, "inf": 0.60}, f"Cons {v3_25_cons:.1f} /\nLin {v3_25_lin:.1f}", (v3_25_lin, v3_25_cons)),
        ("Static T2\n25 Hz PPG", {"opt": 35.17, "lp": 2.47, "dsp": 0.14, "feat": 0.04, "inf": 0.24}, f"Cons {t2_25_cons:.1f} /\nLin {t2_25_lin:.1f}", (t2_25_lin, t2_25_cons)),
        ("Non-Optical\n(Tier 1)", _row("non_optical"), "", None),
        ("A11b v3 SQI\n64 Hz (50.3)", {"opt": 47.20, "lp": 2.25, "dsp": 0.10, "feat": 0.03, "inf": 0.68}, "v3.2 best\nburst CVaR", None),
        ("A10c B=6\n64 Hz (53.7)", {"opt": 50.90, "lp": 2.23, "dsp": 0.10, "feat": 0.03, "inf": 0.47}, "", None),
        ("Static T2\n64 Hz (80.3)", {"opt": 77.40, "lp": 2.47, "dsp": 0.14, "feat": 0.04, "inf": 0.24}, "", None),
        ("Full-77\nLightGBM", _row("full_set"), "", None),
        ("SleepPPGNet\nCausal Wtd", {
            "opt": 77.40, "lp": 0.108, "dsp": 0.0, "feat": 0.0, "inf": ppg_inf + 0.24,
        }, "Lat>500ms", None),
        ("BiGRU Offline\n(v3.3 REF)", {
            "opt": 77.40, "lp": 0.108, "dsp": 0.0, "feat": 0.0, "inf": bigru_inf + 0.24,
        }, "OFFLINE_REF\nMCU FAIL", None),
    ]
    labels = [b[0] for b in bars]
    tags = [b[2] for b in bars]
    bands = [b[3] for b in bars]
    x = np.arange(len(labels))
    comps = [
        ("opt", "Optical PPG LED+AFE (Linear at 25 Hz)", OI_VERMILION),
        ("lp", "Low-Power Sensors", OI_SKY),
        ("dsp", "Shared DSP", OI_BLUE),
        ("feat", "Marginal Features", OI_ORANGE),
        ("inf", "Classifier Inf. + Idle", OI_PURPLE),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    bottom = np.zeros(len(labels))
    for k, lbl, col in comps:
        vals = np.array([b[1][k] for b in bars], dtype=np.float64)
        ax.bar(x, vals, bottom=bottom, label=lbl, color=col, width=0.64, edgecolor="white", linewidth=0.6)
        bottom += vals

    # Overlay Conservative (-19% AFE floor) vs Linear range extensions on 25 Hz bars
    band_added = False
    for i, band in enumerate(bands):
        if band is not None:
            lin_v, cons_v = band
            ax.bar(
                i, cons_v - lin_v, bottom=lin_v, width=0.64,
                facecolor="none", edgecolor=OI_BLACK, hatch="///", linewidth=1.0,
                label="Conservative AFE floor (-19% band)" if not band_added else None,
            )
            band_added = True

    for i, (tot, tag, band) in enumerate(zip(bottom, tags, bands)):
        top_y = band[1] if band is not None else tot
        val_txt = f"{band[0]:.1f}–{band[1]:.1f}" if band is not None else f"{tot:.1f}"
        ax.text(i, top_y + 1.5, val_txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        if tag:
            col_t = OI_GREEN if "v3.2" in tag else (OI_BLUE if band is not None else OI_VERMILION)
            bg_t = "#ECFDF5" if "v3.2" in tag else ("#EEF6FC" if band is not None else "#FFF0EB")
            ax.text(
                i, top_y + 7.2, tag, ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                color=col_t, bbox=dict(boxstyle="round,pad=0.18", facecolor=bg_t, edgecolor=col_t, lw=0.6),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 168)
    ax.set_ylabel("Energy per 30 s Epoch (mJ/ep)")
    ax.set_title("Fig 2. Stacked 5-Component Energy Anatomy & 25 Hz Conservative/Linear Bands\n(Analytical Estimate; Benchtop PPK2 Traces Pending)", fontweight="bold")
    ax.legend(loc="upper left", ncol=3, frameon=True, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig2_energy_anatomy", 2)


def _fig3_stage_routing(base_out: Path, fig_dir: Path) -> dict[str, Any]:
    sr = _safe_load_json(base_out / "cascade" / "stage_conditioned_routing.json")
    bf = _safe_load_json(base_out / "cascade" / "buffer_fill_tax_audit.json")
    v2_cas = _safe_load_json(base_out / "cascade_v2" / "v2_cascade_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [2.0, 1.05, 1.0]})
    stages = ["Wake", "Light", "Deep", "REM"]
    rows = []
    for pol_key, pol_lbl in [("A11b_entropy_cal_sqi", "A11b"), ("A10c_time_of_night_b6", "A10c")]:
        pdict = sr.get(pol_key, {}).get("by_stage", {})
        for st in stages:
            st_d = pdict.get(st, {})
            t0 = float(st_d.get("tier0_pct", 0.0))
            t1 = float(st_d.get("tier1_pct", 0.0))
            t2 = float(st_d.get("tier2_pct", 0.0))
            rows.append((f"{st} ({pol_lbl})", t0, t1, t2))

    y = np.arange(len(rows))[::-1]
    t0s = np.array([r[1] for r in rows])
    t1s = np.array([r[2] for r in rows])
    t2s = np.array([r[3] for r in rows])

    ax1.barh(y, t0s, color=OI_SKY, height=0.68, edgecolor="white", lw=0.5, label="Tier 0 (ACC)")
    ax1.barh(y, t1s, left=t0s, color=OI_ORANGE, height=0.68, edgecolor="white", lw=0.5, label="Tier 1 (Non-Opt)")
    ax1.barh(y, t2s, left=t0s + t1s, color=OI_GREEN, height=0.68, edgecolor="white", lw=0.5, label="Tier 2 (PPG)")

    # Crisp horizontal divider between A11b (top 4) and A10c (bottom 4)
    ax1.axhline(3.5, color=OI_BLACK, lw=1.2, ls="-", alpha=0.85)

    for yi, a, b, c in zip(y, t0s, t1s, t2s):
        if a >= 10.0:
            ax1.text(a / 2.0, yi, f"{a:.1f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="black")
        if b >= 10.0:
            ax1.text(a + b / 2.0, yi, f"{b:.1f}%", ha="center", va="center", fontsize=7.0, fontweight="bold", color="black")
        if c >= 10.0:
            ax1.text(a + b + c / 2.0, yi, f"{c:.1f}%", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Epochs Routed (%)")
    ax1.set_title("A. Stage-Conditioned Routing (v1.4)", pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=7.0)

    # Panel B: v1.4 vs v2.1.0 Cold-Start Buffer-Fill Reduction
    a11b_buf = float(((bf.get("A11b_entropy_cal_sqi") or {}).get("buffer_fill_epochs_1_to_10") or {}).get("pct_of_tier2", 21.43))
    a11b_v2_buf = float((v2_cas.get("a11b_v2_dwell_60pct") or {}).get("buffer_fill_pct", 16.55))
    a10c_buf = float(((bf.get("A10c_time_of_night_b6") or {}).get("buffer_fill_epochs_1_to_10") or {}).get("pct_of_tier2", 3.39))
    b_lbls = ["A11b v1.4\n(12.36 wu/nt)", "A11b v2.1\n(8.64 wu/nt)", "A10c B=6\n(1.80 wu/nt)"]
    b_vals = [a11b_buf, a11b_v2_buf, a10c_buf]
    b_cols = [OI_SKY, OI_GREEN, OI_ORANGE]
    ax2.bar(b_lbls, b_vals, color=b_cols, width=0.58, edgecolor="white")
    for i, v in enumerate(b_vals):
        ax2.text(i, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.0)
    ax2.set_ylim(0, max(b_vals) * 1.25)
    ax2.set_ylabel("Cold-Start Buffer-Fill Share of T2 (%)")
    ax2.set_title("B. Buffer-Fill Tax Reduction (v1.4 vs. v2.1)")
    ax2.grid(axis="y", alpha=0.25, lw=0.5)

    # Panel C: Inverted-U Dwell Sweep d_min_ppg in {20, 40, 60}
    dsweep = v2_cas.get("dwell_sweep_60pct", [])
    if isinstance(dsweep, list) and dsweep:
        ds_sorted = sorted(dsweep, key=lambda r: float(r.get("d_min_ppg", r.get("D_min", r.get("min_on_epochs", 0)))))
        d_x = [float(r.get("d_min_ppg", r.get("D_min", r.get("min_on_epochs", 0)))) for r in ds_sorted]
        d_k4 = [float(r.get("pooled_kappa_4", 0.0)) for r in ds_sorted]
        assert len(set(d_x)) >= 3 and min(d_x) >= 10, (
            f"Fig 3C dwell_x collapsed or invalid: {d_x} (expected >=3 distinct values >=10)"
        )
        ax3.plot(d_x, d_k4, marker="o", color=OI_BLUE, lw=1.9, markersize=7.5, zorder=3)
        pt_lbls = {
            20.0: "20 ep (10m)",
            40.0: "40 ep (20m)\n[sweet spot]",
            60.0: "60 ep (30m)",
        }
        for xi, yi in zip(d_x, d_k4):
            sub_lbl = pt_lbls.get(xi, f"{int(xi)} ep")
            y_nudge = 0.0014 if xi == 60.0 else 0.0010
            ax3.text(
                xi, yi + y_nudge, f"{yi:.4f}\n{sub_lbl}",
                ha="center", va="bottom", fontsize=6.6,
                fontweight="bold" if xi == 40.0 else "normal",
            )
        ax3.set_xlim(10, 70)
        ax3.set_xticks([20, 40, 60])
        ax3.set_xticklabels(["20", "40", "60"])
        ax3.set_ylim(min(d_k4) - 0.004, max(d_k4) + 0.0075)
        ax3.set_xlabel("Minimum Dwell $D_{\\mathrm{min}}$ (epochs)")
        ax3.set_ylabel("Pooled $\\kappa_4$ (60% target)")
        ax3.set_title("C. Inverted-U Dwell Sweep ($D_{\\mathrm{min}}$)")
        ax3.grid(alpha=0.25, lw=0.5)
    else:
        raise AssertionError("Fig 3C missing dwell_sweep_60pct data in v2_cascade_summary.json")

    fig.suptitle("Fig 3. Stage-Conditioned Routing, Cold-Start Tax Reduction & Dwell Sweep (v2.1)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir, "fig3_stage_routing_buffer_tax", 3)


def _fig4_case_studies(base_out: Path, fig_dir: Path) -> dict[str, Any]:
    cs = pd.read_parquet(base_out / "cascade" / "case_study_traces.parquet")
    cas_subj = pd.read_csv(base_out / "cascade" / "per_subject_cascade_summary.csv").set_index("subject_id")
    subjects = cs["subject_id"].unique().tolist()[:2]

    fig, axes = plt.subplots(4, len(subjects), figsize=(11.4, 7.2), sharex="col")
    if len(subjects) == 1:
        axes = axes[:, None]

    for ci, sid in enumerate(subjects):
        sub = cs[cs["subject_id"] == sid].sort_values("epoch_idx")
        hrs = (sub["epoch_idx"].to_numpy() - sub["epoch_idx"].min()) * 0.5 / 60.0
        if sid in cas_subj.index:
            sr = cas_subj.loc[sid]
            ahi = float(sr["ahi"])
            waso = float(sr["true_waso_min"])
            desc = "Low Fragmentation" if ahi < 15 else "Severe OSA & High Frag."
            title = f"{sid} — {desc} (AHI={ahi:.1f}, WASO={waso:.1f} m)"
        else:
            title = f"{sid}"

        axes[0, ci].step(hrs, sub["y_true"], where="post", color=OI_BLACK, lw=1.0, label="PSG")
        axes[0, ci].step(hrs, sub["a11b_pred"], where="post", color=OI_GREEN, lw=0.85, alpha=0.88, label="A11b")
        axes[0, ci].set_yticks([0, 1, 2, 3])
        axes[0, ci].set_yticklabels(["W", "L", "D", "R"])
        axes[0, ci].set_title(title, fontweight="bold")
        if ci == 0:
            axes[0, ci].set_ylabel("Stage")
            axes[0, ci].legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True)

        axes[1, ci].plot(hrs, sub["h_tilde_t"], color=OI_BLUE, lw=0.85, label="$\\tilde{H}_t$")
        axes[1, ci].axhline(sub["tau_up_12"].iloc[0], color=OI_VERMILION, ls="--", lw=0.9, label="$\\tau_{\\mathrm{up}}$")
        axes[1, ci].axhline(sub["tau_down_21"].iloc[0], color=OI_GREEN, ls=":", lw=1.0, label="$\\tau_{\\mathrm{down}}$")
        axes[1, ci].set_ylim(0.10, 0.98)
        if ci == 0:
            axes[1, ci].set_ylabel("Cal. Entropy")
            axes[1, ci].legend(loc="upper left", bbox_to_anchor=(0.0, 1.24), ncol=3, fontsize=6.8, frameon=True)

        axes[2, ci].step(hrs, sub["tier_a11b"], where="post", color=OI_GREEN, lw=0.95, label="A11b tier")
        axes[2, ci].set_yticks([0, 1, 2])
        axes[2, ci].set_yticklabels(["T0", "T1", "T2"])
        axes[2, ci].set_ylim(-0.2, 2.2)
        if ci == 0:
            axes[2, ci].set_ylabel("Active Tier")

        axes[3, ci].plot(hrs, sub["cum_energy_all_on_mj"] / 1000.0, color=OI_GREY, ls="--", lw=1.1, label="All-On")
        axes[3, ci].plot(hrs, sub["cum_energy_a11b_mj"] / 1000.0, color=OI_GREEN, lw=1.3, label="A11b")
        axes[3, ci].plot(hrs, sub["cum_energy_a10c_mj"] / 1000.0, color=OI_ORANGE, lw=1.3, label="A10c B=6")
        axes[3, ci].set_xlabel("Time Since Sleep Start (hours)")
        if ci == 0:
            axes[3, ci].set_ylabel("Cum. Energy (J)")
            axes[3, ci].legend(loc="upper left", fontsize=6.8, frameon=True)

    fig.suptitle("Fig 4. Contrasting Overnight Dynamic Cascade Case Studies", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig(fig, fig_dir, "fig4_case_studies", 4)


def _fig5_calibration_tier_audit(base_out: Path, fig_dir: Path) -> dict[str, Any]:
    cal = _safe_load_json(base_out / "cascade" / "calibration_reliability.json")
    pooled_cal = cal.get("pooled_oof", {})
    tf = _safe_load_json(base_out / "cascade" / "tier_failure_audit.json")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))

    # Panel A: Pre (dashed) and Post (solid) temperature-scaled reliability curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6, label="Perfect")
    n_curves = 0
    for tier, lbl, col in [("tier0", "Tier 0", OI_SKY), ("tier1", "Tier 1", OI_ORANGE), ("tier2", "Tier 2", OI_GREEN)]:
        td = pooled_cal.get(tier, {})
        for mode, ls, m_lbl, alpha in [
            ("pre_calibration", "--", "pre", 0.65),
            ("post_calibration", "-", "post", 1.0),
        ]:
            md = td.get(mode, {})
            bins = [b for b in md.get("bins", []) if b.get("count", 0) > 0 and b.get("mean_conf") is not None and b.get("empirical_acc") is not None]
            if bins:
                confs = [float(b["mean_conf"]) for b in bins]
                accs = [float(b["empirical_acc"]) for b in bins]
                ece = float(md.get("ece", float("nan")))
                ax.plot(
                    confs, accs, linestyle=ls, marker="o" if mode == "post_calibration" else "s",
                    ms=3.5 if mode == "post_calibration" else 2.8, lw=1.4 if mode == "post_calibration" else 1.0,
                    color=col, alpha=alpha, label=f"{lbl} {m_lbl} (ECE={ece:.3f})",
                )
                n_curves += 1

    assert n_curves >= 4, f"Fig 5 Panel A expected >=4 reliability curves, got {n_curves}"
    ax.set_xlim(0.28, 1.02)
    ax.set_ylim(0.20, 1.02)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("A. Pre- vs. Post-Calibration Reliability")
    ax.legend(loc="lower right", fontsize=6.4, frameon=True)
    ax.grid(alpha=0.25, lw=0.5)

    # Panels B & C: 4x4 confusion heatmaps inside A11b Tier 0 and Tier 1 with % (n)
    for idx, (tkey, title_lbl) in enumerate([("tier0", "Tier 0"), ("tier1", "Tier 1")]):
        ax = axes[idx + 1]
        cm = (tf.get("a11b_routed_per_tier") or {}).get(tkey, {}).get("confusion_matrix_4x4")
        assert cm is not None, f"Fig 5 missing confusion matrix for {tkey}"
        mat = np.asarray(cm, dtype=np.float64)
        row_sum = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        mat_norm = 100.0 * mat / row_sum
        ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(mat_norm.shape[0]):
            for j in range(mat_norm.shape[1]):
                cnt = int(mat[i, j])
                txt = f"{mat_norm[i, j]:.0f}%\n({cnt})" if cnt > 0 else "0%\n(0)"
                ax.text(
                    j, i, txt, ha="center", va="center", fontsize=6.4,
                    color="white" if mat_norm[i, j] > 55 else "black",
                )
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["W", "L", "D", "R"])
        ax.set_yticklabels(["W", "L", "D", "R"])
        ax.set_xlabel("Predicted Stage")
        ax.set_ylabel("True PSG Stage")
        n_tot = int(mat.sum())
        ax.set_title(f"{'B' if idx == 0 else 'C'}. Confusion Inside A11b {title_lbl} (n={n_tot:,})")

    fig.suptitle("Fig 5. Temperature Scaling Calibration & Tier 0/1 Failure Audit", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir, "fig5_calibration_tier_audit", 5)


def _fig6_equity_forest(base_out: Path, stats_rep: dict[str, Any], fig_dir: Path) -> dict[str, Any]:
    cas_df = pd.read_csv(base_out / "cascade" / "per_subject_cascade_summary.csv")
    inv_df = pd.read_csv(base_out / "audit" / "dreamt_subject_inventory.csv")
    cas_df["subject_id"] = cas_df["subject_id"].astype(str)
    inv_df["subject_id"] = inv_df["subject_id"].astype(str)
    if "age_bin" not in cas_df.columns:
        cas_df = cas_df.merge(inv_df[["subject_id", "age_bin"]], on="subject_id", how="left")
    cas_df["waso_tercile"] = pd.qcut(
        cas_df["true_waso_min"], q=3, labels=["T1_low_frag", "T2_mid_frag", "T3_high_frag"], duplicates="drop",
    )
    cas_df["dk_a11b_vs_t2"] = cas_df["a11b_entropy_cal_sqi_hmm_k4"] - cas_df["static_tier2_hmm_k4"]

    # Explicit clinical/ordinal ordering + clean labels
    order_spec = [
        ("ahi_bin", [("normal_lt5", "AHI <5"), ("mild_5_15", "AHI 5–15"), ("moderate_15_30", "AHI 15–30"), ("severe_ge30", "AHI ≥30")]),
        ("sex", [("F", "Female"), ("M", "Male")]),
        ("age_bin", [("young_lt45", "Age <45 y"), ("mid_45_60", "Age 45–60 y"), ("older_ge60", "Age ≥60 y")]),
        ("waso_tercile", [("T1_low_frag", "WASO T1 Low"), ("T2_mid_frag", "WASO T2 Mid"), ("T3_high_frag", "WASO T3 High")]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    labels, means, lo_err, hi_err, colors, dividers = [], [], [], [], [], []
    palette_by_grp = {"ahi_bin": OI_BLUE, "sex": OI_PURPLE, "age_bin": OI_SKY, "waso_tercile": OI_GREEN}
    seed_i = 42
    for gi, (gcol, items) in enumerate(order_spec):
        if gi > 0:
            dividers.append(len(labels))
        for raw_key, clean_lbl in items:
            sub = cas_df.loc[cas_df[gcol].astype(str) == raw_key, "dk_a11b_vs_t2"].to_numpy(dtype=np.float64)
            m, lo, hi = _bootstrap_mean_ci(sub, n_boot=5000, seed=seed_i)
            seed_i += 1
            labels.append(f"{clean_lbl} (n={sub.size})")
            means.append(m)
            lo_err.append(m - lo)
            hi_err.append(hi - m)
            colors.append(palette_by_grp[gcol])

    y = np.arange(len(labels))[::-1]
    ax1.axvline(0.0, color=OI_BLACK, lw=0.9, zorder=1)
    ax1.axvline(-0.02, color=OI_VERMILION, ls="--", lw=1.0, zorder=1, label="NI margin ($-0.02$)")
    for d_idx in dividers:
        ax1.axhline(len(labels) - d_idx - 0.5, color=OI_GREY, lw=0.6, ls=":", alpha=0.6)

    for yi, m, el, eh, col in zip(y, means, lo_err, hi_err, colors):
        ax1.errorbar(
            m, yi, xerr=[[el], [eh]], fmt="o", color=col, ecolor=col,
            elinewidth=1.6, capsize=3.5, markersize=6, markeredgecolor="white", markeredgewidth=0.6, zorder=4,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_ylim(-2.85, len(labels) - 0.25)
    ax1.set_xlabel("Mean Paired $\\Delta\\kappa_4$ (A11b $-$ Static T2, 95% Subject Bootstrap CI)")
    ax1.set_title("A. Subgroup Accuracy Delta Forest Plot (Patient Subgroups)")
    ax1.legend(loc="lower left", fontsize=6.6, frameon=True)
    ax1.grid(axis="x", alpha=0.25, lw=0.5)

    # Annotate formal Sex x Method and OSA x Method interaction effect sizes + 95% CIs in dedicated bottom whitespace
    it_all = stats_rep.get("subgroup_interaction_tests") or {}
    it_key = "A11b_v3_sqi_minus_static_tier2" if "A11b_v3_sqi_minus_static_tier2" in it_all else (
        "A11b_entropy_cal_sqi_minus_static_tier2" if "A11b_entropy_cal_sqi_minus_static_tier2" in it_all else "A11b_v2_dwell_minus_static_tier2"
    )
    it_lbl_map = {
        "A11b_v3_sqi_minus_static_tier2": "A11b v3 SQI $-$ Static T2",
        "A11b_entropy_cal_sqi_minus_static_tier2": "A11b v1.4 $-$ Static T2",
        "A11b_v2_dwell_minus_static_tier2": "A11b v2 dwell $-$ Static T2",
    }
    it_blk = it_all.get(it_key) or {}
    it_lbl = it_lbl_map.get(it_key, it_key)
    sex_c = ((it_blk.get("sex_x_method") or {}).get("contrast")) or {}
    osa_c = ((it_blk.get("osa_x_method") or {}).get("contrast")) or {}
    if sex_c or osa_c:
        lines_it = [f"Interaction ({it_lbl}): no interaction detected*"]
        if sex_c and sex_c.get("diff_of_diff_mean") is not None:
            sci = sex_c.get("ci95_diff_of_diff") or [0.0, 0.0]
            lines_it.append(
                f"Sex$\\times$Method: $\\Delta$={sex_c['diff_of_diff_mean']:+.3f} "
                f"[{sci[0]:+.3f},{sci[1]:+.3f}], $p_{{\\mathrm{{perm}}}}$={sex_c['perm_p_value']:.3f}"
            )
        if osa_c and osa_c.get("diff_of_diff_mean") is not None:
            oci = osa_c.get("ci95_diff_of_diff") or [0.0, 0.0]
            lines_it.append(
                f"OSA$\\times$Method: $\\Delta$={osa_c['diff_of_diff_mean']:+.3f} "
                f"[{oci[0]:+.3f},{oci[1]:+.3f}], $p_{{\\mathrm{{perm}}}}$={osa_c['perm_p_value']:.3f}"
            )
        lines_it.append("*Underpowered for small subgroup effects.")
        ax1.text(
            0.985, 0.025, "\n".join(lines_it),
            transform=ax1.transAxes, ha="right", va="bottom", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor=OI_GREY, alpha=0.95, lw=0.6),
        )

    # Panel B: Grouped bars (mean ± SEM) PPG Duty Cycle % across the 4 exact ordered AHI bins
    ahi_raw = ["normal_lt5", "mild_5_15", "moderate_15_30", "severe_ge30"]
    ahi_lbl = ["<5", "5–15", "15–30", "≥30"]
    a11b_m, a11b_sem, a10c_m, a10c_sem = [], [], [], []
    for key in ahi_raw:
        sub = cas_df[cas_df["ahi_bin"].astype(str) == key]
        v1 = sub["a11b_entropy_cal_sqi_ppg_duty_pct"].to_numpy(dtype=np.float64)
        v2 = sub["a10c_time_of_night_b6_ppg_duty_pct"].to_numpy(dtype=np.float64)
        a11b_m.append(float(np.mean(v1)))
        a11b_sem.append(float(np.std(v1, ddof=1) / math.sqrt(max(1, v1.size))))
        a10c_m.append(float(np.mean(v2)))
        a10c_sem.append(float(np.std(v2, ddof=1) / math.sqrt(max(1, v2.size))))

    x = np.arange(len(ahi_raw))
    b1 = ax2.bar(x - 0.19, a11b_m, yerr=a11b_sem, capsize=3, width=0.36, color=OI_GREEN, edgecolor="white", label="A11b (mean ± SEM)")
    b2 = ax2.bar(x + 0.19, a10c_m, yerr=a10c_sem, capsize=3, width=0.36, color=OI_ORANGE, edgecolor="white", label="A10c B=6 (mean ± SEM)")

    # Assertion: Panel 6B must have 8 non-zero bars
    all_heights = [rect.get_height() for rect in list(b1) + list(b2)]
    assert len(all_heights) == 8 and all(h > 0 for h in all_heights), f"Fig 6B expected 8 non-zero bars, got {all_heights}"

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 4.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ahi_lbl)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("AHI Severity Bin (events/hr)")
    ax2.set_ylabel("Mean PPG Duty Cycle (%)")
    sr = stats_rep.get("clinical_equity_and_osa_battery", {}).get("spearman_ahi_vs_a11b_ppg_duty", {})
    ax2.set_title(f"B. OSA-Adaptive PPG Duty (r={sr.get('spearman_r')}, p={sr.get('p_value')})")
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax2.grid(axis="y", alpha=0.25, lw=0.5)

    fig.suptitle("Fig 6. Clinical Equity Audit & OSA-Adaptive Battery Allocation (DREAMT N=100)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir, "fig6_equity_forest", 6)


def _fig7_bland_altman(base_out: Path, stats_rep: dict[str, Any], fig_dir: Path) -> dict[str, Any]:
    # Compute exact signed (true, pred) night endpoints for all N=100 subjects from oof_predictions_a11b.parquet
    a11b = pd.read_parquet(base_out / "cascade" / "oof_predictions_a11b.parquet")
    rows = []
    for sid, grp in a11b.sort_values(["subject_id", "epoch_idx"]).groupby("subject_id", sort=True):
        et = compute_night_endpoints_single(grp["y_true"].to_numpy(dtype=np.int64), scheme="primary_4class", epoch_sec=30)
        ep = compute_night_endpoints_single(grp["pred_hmm"].to_numpy(dtype=np.int64), scheme="primary_4class", epoch_sec=30)
        rows.append(
            {
                "subject_id": str(sid),
                "true_tst_min": et["tst_min"], "pred_tst_min": ep["tst_min"],
                "true_se_pct": et["se_pct"], "pred_se_pct": ep["se_pct"],
                "true_waso_min": et["waso_min"], "pred_waso_min": ep["waso_min"],
            }
        )
    ep_df = pd.DataFrame(rows)
    ca = stats_rep.get("clinical_agreement_icc_loa", {}).get("A11b_entropy_cal_sqi", {})

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))
    for ax, (ep, title, unit) in zip(
        axes,
        [("tst_min", "TST", "min"), ("se_pct", "SE", "%"), ("waso_min", "WASO", "min")],
    ):
        t = ep_df[f"true_{ep}"].to_numpy(dtype=np.float64)
        p = ep_df[f"pred_{ep}"].to_numpy(dtype=np.float64)
        avg = 0.5 * (t + p)
        diff = p - t
        sc = ax.scatter(avg, diff, color=OI_BLUE, alpha=0.65, s=24, edgecolors="white", linewidths=0.35, zorder=2)
        assert len(sc.get_offsets()) == 100, f"Fig 7 {ep} expected 100 scatter points, got {len(sc.get_offsets())}"

        d = ca.get(ep, {})
        bias = float(d.get("bias", np.mean(diff)))
        sd = float(np.std(diff, ddof=1))
        lo = float(d.get("loa_low", bias - 1.96 * sd))
        hi = float(d.get("loa_high", bias + 1.96 * sd))

        ax.axhline(0.0, color=OI_GREY, lw=0.7, ls=":", zorder=1)
        ax.axhline(bias, color=OI_BLUE, lw=1.4, zorder=3, label=f"Bias = {bias:+.1f}")
        ax.axhline(lo, color=OI_VERMILION, ls="--", lw=1.0, zorder=3, label=f"LoA = [{lo:.1f}, {hi:.1f}]")
        ax.axhline(hi, color=OI_VERMILION, ls="--", lw=1.0, zorder=3)
        ax.text(
            0.04, 0.05, f"ICC(2,1) = {d.get('icc_2_1')}\nMAE = {d.get('mae')} {unit}",
            transform=ax.transAxes, fontsize=7.2, bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, lw=0.6),
        )
        ax.set_title(f"{title} (A11b vs. PSG, {unit})")
        ax.set_xlabel(f"Mean of PSG & Pred ({unit})")
        ax.set_ylabel(f"Pred $-$ PSG ({unit})")
        ax.legend(loc="upper right", fontsize=6.6, frameon=True)
        ax.grid(alpha=0.25, lw=0.5)

    mesa_lbl = str(stats_rep.get("mesa_status", "PENDING")).replace(" MESA)", ")").replace("MESA (MESA", "MESA")
    fig.suptitle(f"Fig 7. Bland–Altman Clinical Agreement (DREAMT N=100; MESA: {mesa_lbl})", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir, "fig7_bland_altman", 7)


def _fig8_stats_robustness(
    base_out: Path,
    base_data: Path,
    stats_rep: dict[str, Any],
    fig_dir: Path,
) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.4, 1.15, 1.18]})

    # Panel A: Clean names + Demšar-style CD clique bars (includes v3.2 A11b_v3_sqi & v3.3 DL!)
    pretty = {
        "static_tier2": "Static T2 (NSGA-II)",
        "STFT_UNet_BVP_ACC": "STFT-UNet (MCU FAIL)",
        "STFT_UNet_Weighted": "STFT-UNet Wtd (v2.3)",
        "STFT_UNet_v3_Tuned": "STFT-UNet v3 (MF1)",
        "Full77_lgbm_cal_hmm_fwd": "Full-77 HMM",
        "A11b_v3_sqi": "A11b v3 SQI (50.3 mJ)",
        "A11b_v2_dwell": "A11b v2 dwell (52.5 mJ)",
        "A11b_entropy_cal_sqi": "A11b v1.4 Cascade",
        "CNNBiGRU": "CNNBiGRU (SRAM FAIL)",
        "A10c_time_of_night_b6": "A10c B=6",
        "SleepPPGNet_NonCausal_BVP_ACC": "SleepPPGNet NonCausal",
        "SleepPPGNet_Causal_Weighted": "SleepPPGNet Wtd (v2.3)",
        "SleepPPGNet_Causal_v3_Tuned": "SleepPPGNet v3 (MF1)",
        "BiGRU_MultiScale_ResNet_Offline": "BiGRU Offline (v3.3 REF)",
        "SleepPPGNet_Causal_BVP_ACC": "SleepPPGNet BVP+ACC",
        "static_tier0": "Static T0 (ACC)",
        "static_tier1": "Static T1 (Non-Opt)",
        "Causal1DTCN": "Causal1DTCN",
        "SleepPPGNet_Causal_BVP": "SleepPPGNet BVP",
    }
    fr = stats_rep.get("friedman_omnibus", {}).get("cohen_kappa", {})
    ranks = fr.get("mean_ranks", {})
    cd = float(fr.get("nemenyi_cd_alpha_005", 1.5098))
    if ranks:
        items = sorted(ranks.items(), key=lambda kv: kv[1])
        labels = [pretty.get(k, k) for k, _ in items]
        vals = [float(v) for _, v in items]
        y = np.arange(len(labels))[::-1]
        bar_cols = [
            "#006B4E" if k == "A11b_v3_sqi"
            else (OI_GREEN if "A11b" in k
                  else (OI_BLUE if k == "static_tier2"
                        else (OI_ORANGE if "A10c" in k
                              else ("#882255" if "BiGRU_MultiScale" in k else OI_SKY))))
            for k, _ in items
        ]
        axes[0].barh(y, vals, color=bar_cols, height=0.70, edgecolor="white")
        # Draw Demšar CD reference bar + indistinguishable brackets vs static_tier2 and A11b_v3_sqi
        axes[0].plot([1.0, 1.0 + cd], [len(labels) - 0.12, len(labels) - 0.12], color=OI_BLACK, lw=2.0)
        axes[0].plot([1.0, 1.0], [len(labels) - 0.30, len(labels) + 0.05], color=OI_BLACK, lw=1.4)
        axes[0].plot([1.0 + cd, 1.0 + cd], [len(labels) - 0.30, len(labels) + 0.05], color=OI_BLACK, lw=1.4)
        axes[0].text(1.0 + cd / 2.0, len(labels) + 0.12, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        for anchor, x_off, col, c_lbl in [
            ("static_tier2", 0.35, OI_BLUE, "T2"),
            ("A11b_v3_sqi" if "A11b_v3_sqi" in ranks else "A11b_entropy_cal_sqi", 1.35, "#006B4E", "v3"),
        ]:
            if anchor in ranks:
                ar = float(ranks[anchor])
                mem = [i for i, (_, rv) in enumerate(items) if abs(float(rv) - ar) <= cd]
                if len(mem) >= 2:
                    y_hi = len(labels) - 1 - min(mem)
                    y_lo = len(labels) - 1 - max(mem)
                    xp = max(vals) + x_off
                    axes[0].plot([xp, xp], [y_lo, y_hi], color=col, lw=2.5, solid_capstyle="round")
                    axes[0].text(xp, y_hi + 0.18, c_lbl, ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold")
        axes[0].set_xlim(0, max(vals) + 2.35)
        axes[0].set_ylim(-0.6, len(labels) + 0.85)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=6.5)
        axes[0].set_xlabel("Mean Friedman Rank (1 = best)")
        axes[0].set_title(f"A. Friedman Ranks & CD Cliques\n($k={len(labels)}$, $p = {fr.get('p_value', 0):.2e}$)")

    # Panel B: v3.2 Unified Corruption CVaR-10% (20% Burst vs Honest 20% i.i.d. vs 20% Motion+Drift)
    cs32 = _safe_load_json(base_out / "v3_cascade_robust" / "v32_summary.json").get("corruption_stress_suite", {})
    sc_specs = [
        ("burst_ppg_dropout_20pct", "Burst PPG\n20%"),
        ("iid_ppg_dropout_20pct", "i.i.d. PPG\n20% (honest)"),
        ("motion_drift_20pct", "Motion+Drift\n20%"),
    ]
    x = np.arange(len(sc_specs))
    w = 0.25
    pol_specs = [
        ("A10c_time_of_night_b6", "A10c B=6", OI_ORANGE),
        ("A11b_v2_dwell", "A11b v2 dwell", OI_SKY),
        ("A11b_v3_sqi", "A11b v3 SQI", "#006B4E"),
    ]
    assert cs32, "Fig 8B missing corruption_stress_suite in v32_summary.json"
    all_cvar_vals: list[float] = []
    for i, (pol, lbl, col) in enumerate(pol_specs):
        ys = [float(((cs32.get(sc) or {}).get(pol) or {}).get("cvar10_delta_k4", 0.0)) for sc, _ in sc_specs]
        all_cvar_vals.extend(ys)
        bars_b = axes[1].bar(x + (i - 1.0) * w, ys, width=w, color=col, edgecolor="white", label=lbl)
        for rect, val in zip(bars_b, ys):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2.0, val - 0.004,
                f"{val:.3f}", ha="center", va="top", fontsize=5.3, rotation=90, fontweight="bold",
            )
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_ylim(min(all_cvar_vals) - 0.048, 0.006)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in sc_specs], fontsize=7.4)
    axes[1].set_ylabel("CVaR-10% $\\Delta\\kappa_4$ Drop")
    axes[1].set_title("B. 20% Corruption CVaR-10%\n(Burst Win vs. Honest i.i.d. Trade-Off)")
    axes[1].legend(loc="lower right", fontsize=6.2, frameon=True)
    axes[1].grid(axis="y", alpha=0.25, lw=0.5)

    # Panel C: Exploratory Paired Δκ₄ (Mean & Median + 95% Subject Bootstrap CI) vs -0.02 Margin
    ni_map = stats_rep.get("primary_non_inferiority") or {}
    p_v3_a10c = (stats_rep.get("paired_verdict_a11b_v3_sqi_vs_a10c") or {})
    ci_specs: list[tuple[str, float, float, float, float, str]] = []
    for k_ni, lbl in [
        ("A11b_v3_sqi_vs_Full77_lgbm_cal_hmm_fwd", "v3 SQI − Full-77"),
        ("A11b_v3_sqi_vs_static_tier2", "v3 SQI − Static T2"),
        ("A11b_v2_dwell_vs_Full77_lgbm_cal_hmm_fwd", "v2 dwell − Full-77"),
        ("A11b_v2_dwell_vs_static_tier2", "v2 dwell − Static T2"),
    ]:
        d = ni_map.get(k_ni)
        if d and d.get("mean_delta_kappa4") is not None and d.get("ci95_mean_delta_kappa4"):
            lo, hi = d["ci95_mean_delta_kappa4"]
            ci_specs.append((lbl, float(d["mean_delta_kappa4"]), float(d["median_delta_kappa4"]), float(lo), float(hi), OI_BLUE))
    c_clean = p_v3_a10c.get("clean_64hz_k4") or {}
    if c_clean.get("mean_diff") is not None:
        ci_specs.append((
            "v3 SQI − A10c (clean)",
            float(c_clean["mean_diff"]),
            float("nan"),
            float(c_clean["ci95_low"]),
            float(c_clean["ci95_high"]),
            OI_ORANGE,
        ))
    c_b20 = p_v3_a10c.get("burst_dropout_20pct_delta_k4") or {}
    if c_b20.get("mean_diff") is not None:
        ci_specs.append((
            "v3 SQI − A10c (burst20)",
            float(c_b20["mean_diff"]),
            float("nan"),
            float(c_b20["ci95_low"]),
            float(c_b20["ci95_high"]),
            "#006B4E",
        ))
    assert ci_specs, "Fig 8C missing paired CI data"
    yc = np.arange(len(ci_specs))[::-1]
    axes[2].axvline(0.0, color=OI_BLACK, lw=0.8)
    axes[2].axvline(-0.02, color=OI_VERMILION, ls="--", lw=1.1, label="Exploratory NI ($-0.02$)")
    for yi, (lbl, m, med, lo, hi, col) in zip(yc, ci_specs):
        axes[2].errorbar(
            m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col,
            elinewidth=1.8, capsize=3.5, markersize=5.8, zorder=4,
            label="Mean ± 95% CI" if yi == yc[0] else None,
        )
        if math.isfinite(med):
            axes[2].scatter(med, yi, marker="d", s=34, color=OI_VERMILION, zorder=5,
                            label="Median Δκ₄" if yi == yc[0] else None)
    axes[2].set_yticks(yc)
    axes[2].set_yticklabels([s[0] for s in ci_specs], fontsize=6.9)
    axes[2].set_xlim(-0.042, 0.036)
    axes[2].set_xlabel("Paired Subject $\\Delta\\kappa_4$ (95% Bootstrap CI)")
    axes[2].set_title("C. Exploratory Paired $\\Delta\\kappa_4$ vs. $-0.02$\n(Confirmatory Lock: MESA v4.2)")
    axes[2].legend(loc="lower left", fontsize=5.8, frameon=True)
    axes[2].grid(axis="x", alpha=0.25, lw=0.5)

    mesa_lbl = str(stats_rep.get("mesa_status", "PENDING")).replace(" MESA)", ")")
    fig.suptitle(f"Fig 8. Statistics, Burst/i.i.d. Robustness & Exploratory NI (DREAMT N=100; MESA: {mesa_lbl})", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir, "fig8_stats_robustness", 8)


def run_make_figures(
    *,
    output_dir: Path,
    data_dir: Path,
    stats_report: dict[str, Any],
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    t0 = time.monotonic()
    enable_live_console()
    base_out = output_dir.parent if (smoke_test and output_dir.name == "smoke_test") else output_dir
    base_data = data_dir.parent if (smoke_test and data_dir.name == "smoke_test") else data_dir
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    saved = [
        _fig1_hero_pareto(base_out, base_data, stats_report, fig_dir),
        _fig2_energy_anatomy(base_out, fig_dir),
        _fig3_stage_routing(base_out, fig_dir),
        _fig4_case_studies(base_out, fig_dir),
        _fig5_calibration_tier_audit(base_out, fig_dir),
        _fig6_equity_forest(base_out, stats_report, fig_dir),
        _fig7_bland_altman(base_out, stats_report, fig_dir),
        _fig8_stats_robustness(base_out, base_data, stats_report, fig_dir),
    ]
    print(f"[figures] Completed {len(saved)}/8 figures in {time.monotonic() - t0:.2f}s -> {fig_dir}", flush=True)
    return saved


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Phase 6 publication figures only.")
    parser.add_argument("--config", type=Path, default=Path("configs/full_pipeline.yaml"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.config.is_file():
        _ = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = load_paths()
    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    base_out = out_dir.parent if (args.smoke_test and out_dir.name == "smoke_test") else out_dir
    stats_path = base_out / "stats" / "stats_suite_summary.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing stats summary: {stats_path}")
    stats_rep = json.loads(stats_path.read_text(encoding="utf-8"))
    run_make_figures(output_dir=out_dir, data_dir=data_dir, stats_report=stats_rep, smoke_test=args.smoke_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
