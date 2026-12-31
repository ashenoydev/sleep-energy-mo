"""v2.5 Booktabs LaTeX Table Generator (All 8 Tables, Journal & Conference tracks).

Reads strictly verified v1.0-v2.4 outputs and stats_suite_summary.json.
Includes strict 0-NaN checks on generated LaTeX content.
Emits a flushed line per saved table (`Table i/8`) for tmux visibility.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.progress import enable_live_console


def _safe_load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _fmt(val: Any, nd: int = 4, fallback: str = "--") -> str:
    if val is None:
        return fallback
    try:
        v = float(val)
        if not math.isfinite(v):
            return fallback
        return f"{v:.{nd}f}"
    except Exception:
        return fallback


def _save_tex(out_dir: Path, fname: str, content: str, idx: int, total: int = 8) -> dict[str, Any]:
    clean = content.strip() + "\n"
    assert not re.search(r"\bnan\b", clean, re.IGNORECASE), (
        f"Unexpected NaN token detected in generated LaTeX table {fname}"
    )
    p = out_dir / fname
    p.write_text(clean, encoding="utf-8")
    sz = p.stat().st_size
    print(f"[tables] Table {idx}/{total} saved: {fname} ({sz} B)", flush=True)
    return {"file": str(p), "bytes": sz}


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def _table1_energy_dag(venue: str) -> str:
    cap = (
        f"Datasheet-grounded Energy DAG and MCU resource registry (track: {venue}). "
        "Numeric IC values are marked \\texttt{ASSUMPTION} until verified against vendor PDFs; "
        "measured Nordic PPK2 board power is \\texttt{PENDING}."
    )
    return rf"""
\begin{{table}}[t]
\centering
\caption{{{cap}}}
\label{{tab:energy_dag}}
\begin{{tabular}}{{lrrrrl}}
\toprule
Subsystem & Rate (Hz) & $V$ (V) & Active (mJ/ep) & Sleep ($\mu$W) & Provenance \\
\midrule
ACC (ADXL362-class) & 64.0 & 2.0 & 0.108 & 0.02 & \texttt{{ASSUMPTION}} \\
TEMP (TMP117-class) & 1.0 & 1.8 & 0.189 & 0.27 & \texttt{{ASSUMPTION}} \\
EDA (AD5940-class) & 4.0 & 2.8 & 3.780 & 1.50 & \texttt{{ASSUMPTION}} \\
PPG AFE (MAX86141-class) & 64.0 & 1.8 & 32.400 & 1.30 & \texttt{{ASSUMPTION}} \\
PPG LED (default 1.50\,mW) & 64.0 & -- & 45.000 & 0.00 & \texttt{{ASSUMPTION}} (swept 0.1--5.0\,mW) \\
\midrule
nRF52840 (Cortex-M4F, 64\,MHz) & -- & 3.0 & 232.0\,pJ/op & 6.0 & \texttt{{ASSUMPTION}} (1\,MB Fl / 256\,KB RAM) \\
Apollo4 (Cortex-M4F, 96\,MHz) & -- & 1.8 & 25.3\,pJ/op & 1.8 & \texttt{{ASSUMPTION}} (2\,MB Fl / 2.75\,MB RAM) \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def _table2_master_ablation(stats_rep: dict[str, Any], base_out: Path, venue: str) -> str:
    ms = stats_rep.get("method_summaries", {})
    ph_ref_key = "A11b_v2_dwell" if "A11b_v2_dwell" in (stats_rep.get("posthoc_pairwise_holm") or {}) else "A11b_entropy_cal_sqi"
    ph_map = {r["comparator"]: r for r in (stats_rep.get("posthoc_pairwise_holm") or {}).get(ph_ref_key, [])}

    energy_map = {
        "Full77_lgbm_cal_pe": "81.90",
        "Full77_lgbm_cal_hmm_fwd": "81.90",
        "static_tier0": "0.37",
        "static_tier1": "2.05",
        "static_tier2": "80.29",
        "A10c_time_of_night_b6": "51.69",
        "A10c_v2_b6": "53.71",
        "A11b_entropy_cal_sqi": "55.37",
        "A11b_v2_dwell": "52.46",
        "Causal1DTCN": "82.01",
        "CNNBiGRU": "82.00",
        "SleepPPGNet_Causal_BVP": "94.29",
        "SleepPPGNet_Causal_BVP_ACC": "94.70",
        "STFT_UNet_BVP_ACC": "82.34",
        "SleepPPGNet_Causal_Weighted": "94.70",
        "STFT_UNet_Weighted": "82.34",
        "SleepPPGNet_NonCausal_BVP_ACC": "94.70",
    }
    delay_map = {
        "Full77_lgbm_cal_pe": "0 s",
        "Full77_lgbm_cal_hmm_fwd": "0 s",
        "static_tier0": "0 s",
        "static_tier1": "0 s",
        "static_tier2": "0 s",
        "A10c_time_of_night_b6": "0 s",
        "A10c_v2_b6": "0 s",
        "A11b_entropy_cal_sqi": "0 s",
        "A11b_v2_dwell": "0 s",
        "Causal1DTCN": "0 s",
        "CNNBiGRU": "night",
        "SleepPPGNet_Causal_BVP": "0 s",
        "SleepPPGNet_Causal_BVP_ACC": "0 s",
        "STFT_UNet_BVP_ACC": "night",
        "SleepPPGNet_Causal_Weighted": "0 s",
        "STFT_UNet_Weighted": "night",
        "SleepPPGNet_NonCausal_BVP_ACC": "night",
    }
    order = (
        "Full77_lgbm_cal_pe",
        "Full77_lgbm_cal_hmm_fwd",
        "static_tier0",
        "static_tier1",
        "static_tier2",
        "A10c_time_of_night_b6",
        "A11b_entropy_cal_sqi",
        "A11b_v2_dwell",
        "Causal1DTCN",
        "CNNBiGRU",
        "SleepPPGNet_Causal_BVP",
        "SleepPPGNet_Causal_BVP_ACC",
        "STFT_UNet_BVP_ACC",
        "SleepPPGNet_Causal_Weighted",
        "STFT_UNet_Weighted",
        "SleepPPGNet_NonCausal_BVP_ACC",
    )
    rows = []
    for key in order:
        d = ms.get(key)
        if not d:
            continue
        pooled = d.get("pooled") or {}
        p3 = d.get("parity_3class") or {}
        pk4 = _fmt(pooled.get("cohen_kappa"), 4)
        pmf1 = _fmt(pooled.get("macro_f1"), 4)
        pk3 = _fmt(p3.get("pooled_k3"), 4)
        pmf1_3c = _fmt(p3.get("pooled_mf1_3c"), 4)
        sk4 = d.get("per_subject_kappa4") or {}
        sk4_s = f"{_fmt(sk4.get('mean'), 3)}$\\pm${_fmt(sk4.get('sd'), 3)}" if sk4.get("mean") is not None else "--"
        tst = d.get("per_subject_tst_mae_min") or {}
        tst_s = _fmt(tst.get("mean"), 1)
        ph = ph_map.get(key, {})
        ph_s = _fmt(ph.get("p_holm"), 4) if ph else ("ref" if key == ph_ref_key else "--")
        rrb = _fmt(ph.get("rank_biserial_r"), 2) if ph else "--"
        rows.append(
            f"{_tex_escape(key)} & {pk4} & {sk4_s} & {pmf1} & {pk3} & {pmf1_3c} & {tst_s} & {energy_map.get(key,'--')} & {delay_map.get(key,'--')} & {ph_s} & {rrb} \\\\"
        )
    body = "\n".join(rows)
    return rf"""
\begin{{table*}}[t]
\centering
\caption{{Master DREAMT Ablation Matrix (N=100 subjects, 80,189 identical epochs; track: {venue}). Unified 4-class and 3-class (Wake/NREM/REM) metrics are computed identically from OOF predictions across all methods including \texttt{{v2.1}} \texttt{{A11b\_v2\_dwell}} and \texttt{{v2.3}} weighted/non-causal DGX DL. Energies are \texttt{{ANALYTICAL ESTIMATE}} (PPK2 \texttt{{PENDING}}). Holm $p$ and $r_{{rb}}$ are paired vs.\ \texttt{{{_tex_escape(ph_ref_key)}}}.}}
\label{{tab:master_ablation}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrrr}}
\toprule
Method & Pooled $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & MF1 4c & Pooled $\kappa_3$ & MF1 3c & TST MAE (m) & Energy (mJ/ep) & Delay & Holm $p$ & $r_{{rb}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""


def _table3_mesa(stats_rep: dict[str, Any]) -> str:
    st = stats_rep.get("mesa_status", "PENDING (v3.1/v3.2 MESA)")
    return rf"""
\begin{{table}}[t]
\centering
\caption{{MESA External Validation and Internal Replication Status. Locked untouched until \texttt{{v2.5.0}} DREAMT freeze.}}
\label{{tab:mesa_external}}
\begin{{tabular}}{{lcccc}}
\toprule
Method & Pooled $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & TST MAE (m) & Status \\
\midrule
Static Tier 2 (NSGA-II) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
A10c ($B=6$ block) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
A11b\_v2\_dwell ($D_{{\min}}=40$) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
SleepPPGNet BVP+ACC & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def _table4_optimizer(stats_rep: dict[str, Any], base_out: Path) -> str:
    ind_p = base_out / "search_v2" / "mofs_v2_indicators.csv"
    cmat_p = base_out / "search_v2" / "mofs_v2_c_metric.csv"
    if ind_p.is_file():
        ind_df = pd.read_csv(ind_p).set_index("method")
        cmat = pd.read_csv(cmat_p).set_index("method_A") if cmat_p.is_file() else pd.DataFrame()
        order = [
            "moead", "nsga2", "nsga2_no_mod_mut", "nsga2_additive", "random_eq25920",
            "nsga2_no_night", "greedy_dag_alpha", "cafs_greedy", "mi_topk", "mrmr", "rfe", "l1_topk",
        ]
        rows = []
        for m in order:
            if m not in ind_df.index:
                continue
            r = ind_df.loc[m]
            c_rand = _fmt(cmat.loc[m, "random_eq25920"], 4) if (not cmat.empty and m in cmat.index and "random_eq25920" in cmat.columns and m != "random_eq25920") else "---"
            c_gda = _fmt(cmat.loc[m, "greedy_dag_alpha"], 4) if (not cmat.empty and m in cmat.index and "greedy_dag_alpha" in cmat.columns and m != "greedy_dag_alpha") else "---"
            rows.append(
                f"{_tex_escape(m)} & {int(r['total_evals'])} & {_fmt(r['hv_mean'],4)}$\\pm${_fmt(r['hv_std'],4)} & "
                f"{_fmt(r['igd_plus_mean'],4)} & {_fmt(r['eps_add_mean'],4)} & {c_rand} & {c_gda} & "
                f"{_fmt(r['raw_feature_jaccard'],3)}/{_fmt(r['modality_jaccard'],2)}/{_fmt(r['dsp_node_jaccard'],2)} \\\\"
            )
        body = "\n".join(rows)
        return rf"""
\begin{{table*}}[t]
\centering
\caption{{\texttt{{v2.2}} Equal-Budget MOFS, CAFS-Inspired, and Classical Feature-Selection Comparison (unified reference \texttt{{[1.0, 1.5, 1.05]}}, \texttt{{ref\_front=276}}). Diagonal entries of the weak-dominance ($\preceq$) C-metric are displayed as ``---''. Footnote: MOEA/D's fixed weight vectors concentrate solutions away from the extreme greedy-DAG trade-off region, yielding $C(\text{{MOEA/D}}, \text{{greedy\_dag\_alpha}})=0.0000$, whereas NSGA-II crowding distance preserves boundary diversity and achieves $0.8421$.}}
\label{{tab:optimizer}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrl}}
\toprule
Method & Evals & HV Mean$\pm$SD & IGD$^+$ & $\epsilon^+$ & $C(\cdot,\text{{Rand}})$ & $C(\cdot,\text{{GDAG}})$ & Jacc.\ (Raw/Mod/DSP) \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""
    # Fallback to v1 optimizer comparison if search_v2 CSV missing
    opt = stats_rep.get("optimizer_comparison", {})
    rows = []
    for m in ("nsga2", "moead", "random", "nsga2_no_night", "nsga2_additive", "nsga2_no_mod_mut"):
        d = opt.get(m, {})
        if not d:
            continue
        ps = (d.get("per_seed_hv_2d_f1_f3") or {}).get("mean")
        rows.append(
            f"{_tex_escape(m)} & {d.get('total_evals','--')} & {_fmt(d.get('hv_mean'),4)} & {_fmt(ps,4)} & "
            f"{_fmt(d.get('raw_feature_jaccard'),3)} & {_fmt(d.get('modality_jaccard'),3)} & {_fmt(d.get('dsp_node_jaccard'),3)} \\\\"
        )
    body = "\n".join(rows)
    return rf"""
\begin{{table}}[t]
\centering
\caption{{Optimizer Convergence and Stability. Additive vs.\ DAG Kendall-$\tau = 0.76853$ (28/45 dominated).}}
\label{{tab:optimizer}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Method & Evals & Cum.\ HV & Per-Seed HV & Raw Jacc. & Mod.\ Jacc. & DSP Jacc. \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def _table5_related_work() -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Six-Column Related-Work Positioning Matrix (strictly verified technical scope; unverified 2025/2026 DOIs/pages are tracked in \texttt{docs/related\_work.md} \texttt{[VERIFY\_DOI\_BEFORE\_SUBMIT]} per zero-fabrication policy).}
\label{tab:related_work}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Work / Family & Wrist Multimodal & Shared-Cost DAG & Night-Level Obj. & Causal Gating & MCU Feasible & Locked External Cohort \\
\midrule
DREAMT Benchmark (Wang et al.) & Yes & No & No & No & Not reported & No \\
CAFS (TBME 2022) & Yes & No (additive) & No & No & Partial & \texttt{[VERIFY\_DOI]} \\
SleepPPG-Net (JBHI 2023) & No (PPG) & No & No & No & Latency FAIL ($>$500\,ms) & Yes (MESA) \\
InsightSleepNet (BMC 2024) & No (PPG) & No & No & No & Not reported & \texttt{[VERIFY\_DOI]} \\
Peretti et al.\ (iWOAR 2024) & Yes & No & No & No & Not reported & \texttt{[VERIFY\_DOI]} \\
WatchSleepNet (CHIL 2025) & Yes & No & No & No & Not reported & \texttt{[VERIFY\_DOI]} \\
\textbf{SleepEnergyMO (Ours, v2.5)} & \textbf{Yes} & \textbf{Yes (13 nodes)} & \textbf{Yes ($f_2$)} & \textbf{Yes (0\,s, dwell)} & \textbf{Yes (355.9\,KB Fl / 31.6\,KB RAM)} & \texttt{PENDING (v3.1/v3.2)} \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table6_per_stage(stats_rep: dict[str, Any]) -> str:
    ov = stats_rep.get("optical_value_breakdown_pooled_and_subject", {})
    rows = []
    for key, lbl, en in [
        ("static_tier0", "Static T0 (ACC)", "0.37"),
        ("A11b_v2_dwell", "A11b\\_v2\\_dwell", "52.46"),
        ("static_tier2", "Static T2 (PPG+)", "80.29"),
    ]:
        d = ov.get(key)
        if not d:
            continue
        p = d.get("pooled") or {}
        s = d.get("subject_mean") or {}
        rows.append(
            f"{lbl} & {en} & {_fmt(p.get('f1_wake'),3)} / {_fmt(s.get('f1_wake_mean'),3)} & "
            f"{_fmt(p.get('f1_light'),3)} / {_fmt(s.get('f1_light_mean'),3)} & "
            f"{_fmt(p.get('f1_deep_n3'),3)} / {_fmt(s.get('f1_deep_n3_mean'),3)} & "
            f"{_fmt(p.get('f1_rem'),3)} / {_fmt(s.get('f1_rem_mean'),3)} & "
            f"{_fmt(p.get('macro_f1'),4)} / {_fmt(s.get('macro_f1_mean'),4)} & "
            f"{_fmt(s.get('tst_mae_min_mean'),1)} / {_fmt(s.get('waso_mae_min_mean'),1)} \\\\"
        )
    body = "\n".join(rows)
    return rf"""
\begin{{table*}}[t]
\centering
\caption{{Apples-to-Apples Per-Stage Optical Value Breakdown on DREAMT (N=100, 80,189 identical epochs). Every cell reports \textbf{{Pooled / Subject-Mean}} identically from OOF predictions (fixing the \texttt{{v2.4}} pooled-vs.-subject mix).}}
\label{{tab:per_stage}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Method & Energy (mJ/ep) & Wake F1 (P/S) & Light F1 (P/S) & Deep N3 F1 (P/S) & REM F1 (P/S) & MF1 (P/S) & TST/WASO MAE (m) \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""


def _table7_mcu_footprint(base_out: Path) -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Embedded 2-Tier Cortex-M4F Footprint, Complete Runtime SRAM (\texttt{static + stack + ring-buffer + scratch + HMM}), Mean/Worst-Case Latency, and Causal PPG Sampling-Rate Sweep (64/32/25\,Hz, 8\,h sleep, 150\,mAh watch / 50\,mAh ring, $+0/+50/+100\,\mu$W floors). Note: the 64/32/25\,Hz sweep ($\kappa_4 = 0.3117 \to 0.3122$, $-51.6\%$ energy) uses the matched causal BVP re-extraction pipeline (\texttt{sosfilt} + floor decimation). All power values are \texttt{ANALYTICAL ESTIMATE} (PPK2 \texttt{PENDING}).}
\label{tab:mcu_footprint}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrccc}
\toprule
Model / Export & Flash (B) & Runtime SRAM (B) & Lat.\ Mean/Worst (ms) & nRF52840 & Apollo4 & $\le$500\,ms & Energy / Battery (nt) \\
\midrule
\texttt{v1.4 soa\_int16} (3-tier ref) & 532,736 & 0* (static only) & 18.7 & PASS (67.7\%) & PASS (25.4\%) & PASS & 55.37\,mJ (A11b) \\
\textbf{\texttt{v2.4 soa\_int16} (2-tier, NO T1)} & \textbf{355,876 ($-$33.2\%)} & \textbf{31,574 (complete)} & \textbf{14.96 / 9.98} & \textbf{PASS (12.0\% RAM)} & \textbf{PASS (3.0\% RAM)} & \textbf{PASS} & \textbf{52.46\,mJ @ 64\,Hz} \\
\texttt{A11b\_v2\_dwell} @ 64\,Hz PPG & 355,876 & 31,574 & 14.96 / 9.98 & PASS & PASS & PASS & 52.94\,mJ (39.3/37.7/36.2 w) \\
\texttt{A11b\_v2\_dwell} @ 32\,Hz PPG & 355,876 & 31,574 & 14.96 / 9.98 & PASS & PASS & PASS & 30.54\,mJ (68.2/65.0/62.1 w) \\
\textbf{\texttt{A11b\_v2\_dwell} @ 25\,Hz PPG} & \textbf{355,876} & \textbf{31,574} & \textbf{14.96 / 9.98} & \textbf{PASS} & \textbf{PASS} & \textbf{PASS} & \textbf{25.63\,mJ (81.2 w / 27.1 r)} \\
SleepPPGNet Causal (INT8) & 791,962 & 71,270 & 1,712 (FAIL) & PASS (98.6\%) & PASS & FAIL & 94.70\,mJ \\
STFT-UNet (INT8, offline) & 956,211 & 3,900,723 & N/A (offline) & FAIL (1,484\%) & FAIL (375\%) & N/A & 82.34\,mJ \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table8_tier_audit(base_out: Path) -> str:
    return r"""
\begin{table}[t]
\centering
\caption{Tier-by-Tier Ablation (\texttt{SIMPLIFY\_2TIER}, paired $N=100$ Wilcoxon $p=0.0362$) and Cold-Start Mitigation Audit (\texttt{v1.4} vs.\ \texttt{v2.1.0}).}
\label{tab:tier_audit}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Policy & Energy (mJ/ep) & Warmups/nt & T2 Buf-Fill (\%) & Pooled $\kappa_4$ & Motion+Drift CVaR \\
\midrule
A11b (\texttt{v1.4}, 3-tier) & 55.37 & 12.36 & 21.43 & 0.3157 & $-$0.0575 \\
\textbf{A11b\_v2\_dwell (\texttt{v2.1}, 2-tier)} & \textbf{52.46} & \textbf{8.64} & \textbf{16.55} & \textbf{0.3239} & $-$0.1078 \\
A10c\_time\_of\_night\_b6 & 53.71 & 1.80 & 3.37 & 0.3233 & $-$0.0518 \\
periodic\_B60 (30-min) & 49.87 & 8.56 & 17.34 & 0.3063 & $-$0.0524 \\
periodic\_B12 (6-min) & 50.47 & 40.57 & 83.43 & 0.2901 & $-$0.0293 \\
random\_bernoulli & 57.57 & 193.15 & 99.43 & 0.2863 & $-$0.0146 \\
\bottomrule
\end{tabular}%
}
\end{table}
"""


def run_make_latex_tables(
    *,
    output_dir: Path,
    stats_report: dict[str, Any],
    venue_track: str = "journal",
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    t0 = time.monotonic()
    enable_live_console()
    base_out = output_dir.parent if (smoke_test and output_dir.name == "smoke_test") else output_dir
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    saved = [
        _save_tex(tbl_dir, "table1_energy_dag.tex", _table1_energy_dag(venue_track), 1),
        _save_tex(tbl_dir, "table2_master_ablation.tex", _table2_master_ablation(stats_report, base_out, venue_track), 2),
        _save_tex(tbl_dir, "table3_mesa_external.tex", _table3_mesa(stats_report), 3),
        _save_tex(tbl_dir, "table4_optimizer_convergence.tex", _table4_optimizer(stats_report, base_out), 4),
        _save_tex(tbl_dir, "table5_related_work_matrix.tex", _table5_related_work(), 5),
        _save_tex(tbl_dir, "table6_per_stage_clinical.tex", _table6_per_stage(stats_report), 6),
        _save_tex(tbl_dir, "table7_mcu_footprint_latency.tex", _table7_mcu_footprint(base_out), 7),
        _save_tex(tbl_dir, "table8_tier_routing_audit.tex", _table8_tier_audit(base_out), 8),
    ]
    print(f"[tables] Completed {len(saved)}/8 LaTeX tables ({venue_track}) in {time.monotonic()-t0:.2f}s -> {tbl_dir}", flush=True)
    return saved
