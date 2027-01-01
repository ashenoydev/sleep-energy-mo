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
Subsystem & Rate (Hz) & $V$ (V) & Active (mJ/ep or pJ/op) & Sleep ($\mu$W) & Provenance \\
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


def _fmt_holm_p(val: Any) -> str:
    if val is None:
        return "--"
    try:
        v = float(val)
        if not math.isfinite(v):
            return "--"
        if v < 0.0001:
            return "$<0.0001$"
        return f"{v:.4f}"
    except Exception:
        return "--"


def _table2_master_ablation(stats_rep: dict[str, Any], base_out: Path, venue: str) -> str:
    from src.eval.v25_upgrades import check_single_wrapper_consistency

    ms = stats_rep.get("method_summaries", {})
    ph_ref_key = (
        "A11b_v3_sqi"
        if "A11b_v3_sqi" in (stats_rep.get("posthoc_pairwise_holm") or {})
        else ("A11b_v2_dwell" if "A11b_v2_dwell" in (stats_rep.get("posthoc_pairwise_holm") or {}) else "A11b_entropy_cal_sqi")
    )
    ph_map = {r["comparator"]: r for r in (stats_rep.get("posthoc_pairwise_holm") or {}).get(ph_ref_key, [])}

    energy_map = {
        "Full77_lgbm_cal_pe": "81.90",
        "Full77_lgbm_cal_hmm_fwd": "81.90",
        "static_tier0": "0.37",
        "static_tier1": "2.05",
        "static_tier2": "80.29",
        "A10c_v32_unified": "53.73",
        "A11b_v2_dwell": "52.46",
        "A11b_v3_sqi": "50.26",
        "Causal1DTCN": "82.01",
        "CNNBiGRU": "82.00",
        "SleepPPGNet_Causal_BVP": "94.29",
        "SleepPPGNet_Causal_BVP_ACC": "94.70",
        "STFT_UNet_BVP_ACC": "82.34",
        "SleepPPGNet_Causal_Weighted": "94.70",
        "STFT_UNet_Weighted": "82.34",
        "SleepPPGNet_NonCausal_BVP_ACC": "94.70",
        "STFT_UNet_v3_Tuned": "82.34",
        "SleepPPGNet_Causal_v3_Tuned": "94.70",
        "BiGRU_MultiScale_ResNet_Offline": "140.18",
    }
    delay_map = {
        "Full77_lgbm_cal_pe": "0 s",
        "Full77_lgbm_cal_hmm_fwd": "0 s",
        "static_tier0": "0 s",
        "static_tier1": "0 s",
        "static_tier2": "0 s",
        "A10c_v32_unified": "0 s",
        "A11b_v2_dwell": "0 s",
        "A11b_v3_sqi": "0 s",
        "Causal1DTCN": "0 s",
        "CNNBiGRU": "night",
        "SleepPPGNet_Causal_BVP": "0 s",
        "SleepPPGNet_Causal_BVP_ACC": "0 s",
        "STFT_UNet_BVP_ACC": "night",
        "SleepPPGNet_Causal_Weighted": "0 s",
        "STFT_UNet_Weighted": "night",
        "SleepPPGNet_NonCausal_BVP_ACC": "night",
        "STFT_UNet_v3_Tuned": "night",
        "SleepPPGNet_Causal_v3_Tuned": "0 s",
        "BiGRU_MultiScale_ResNet_Offline": "OFFLINE",
    }
    order = (
        "Full77_lgbm_cal_pe",
        "Full77_lgbm_cal_hmm_fwd",
        "static_tier0",
        "static_tier1",
        "static_tier2",
        "A10c_v32_unified",
        "A11b_v2_dwell",
        "A11b_v3_sqi",
        "Causal1DTCN",
        "CNNBiGRU",
        "SleepPPGNet_Causal_BVP",
        "SleepPPGNet_Causal_BVP_ACC",
        "STFT_UNet_BVP_ACC",
        "SleepPPGNet_Causal_Weighted",
        "STFT_UNet_Weighted",
        "SleepPPGNet_NonCausal_BVP_ACC",
        "STFT_UNet_v3_Tuned",
        "SleepPPGNet_Causal_v3_Tuned",
        "BiGRU_MultiScale_ResNet_Offline",
    )
    wrapper_checks = []
    rows = []
    for key in order:
        d = ms.get(key)
        if not d:
            continue
        wrapper_checks.append({"method": key, "wrapper_id": d.get("wrapper_id", "v1_v2_canonical")})
        pooled = d.get("pooled") or {}
        pc = pooled.get("per_class") or {}
        p3 = d.get("parity_3class") or {}
        pk4 = _fmt(pooled.get("cohen_kappa"), 4)
        pmf1 = _fmt(pooled.get("macro_f1"), 4)
        fw = _fmt((pc.get("Wake") or {}).get("f1"), 3)
        fl = _fmt((pc.get("Light") or {}).get("f1"), 3)
        fd = _fmt((pc.get("Deep") or pc.get("N3") or {}).get("f1"), 3)
        fr = _fmt((pc.get("REM") or {}).get("f1"), 3)
        pk3 = _fmt(p3.get("pooled_k3"), 4)
        pmf1_3c = _fmt(p3.get("pooled_mf1_3c"), 4)
        sk4 = d.get("per_subject_kappa4") or {}
        sk4_s = f"{_fmt(sk4.get('mean'), 3)}$\\pm${_fmt(sk4.get('sd'), 3)}" if sk4.get("mean") is not None else "--"
        ph = ph_map.get(key, {})
        used_legacy_a10c_ph = False
        if not ph and key == "A10c_v32_unified" and "A10c_time_of_night_b6" in ph_map:
            ph = ph_map["A10c_time_of_night_b6"]
            used_legacy_a10c_ph = True
        if ph:
            ph_s = _fmt_holm_p(ph.get("p_holm")) + ("$^\\dagger$" if used_legacy_a10c_ph else "")
        else:
            ph_s = "ref" if key == ph_ref_key else "--"
        label = "A10c B=6 (v3.2 unified)" if key == "A10c_v32_unified" else (
            "BiGRU MultiScale (OFFLINE\\_REF)" if key == "BiGRU_MultiScale_ResNet_Offline" else _tex_escape(key)
        )
        rows.append(
            f"{label} & {pk4} & {sk4_s} & {pmf1} & {fw}/{fl}/{fd}/{fr} & {pk3} & {pmf1_3c} & {energy_map.get(key,'--')} & {delay_map.get(key,'--')} & {ph_s} \\\\"
        )
    check_single_wrapper_consistency(wrapper_checks)
    body = "\n".join(rows)
    return rf"""
\begin{{table*}}[t]
\centering
\caption{{Master DREAMT Ablation Matrix (N=100 subjects, 80,189 identical epochs; track: {venue}). Includes \textbf{{both}} \texttt{{v2.3}} high-$\kappa_4$ and \texttt{{v3.3}} \texttt{{inv\_freq\_focal}} high-MF1 DL regimes plus \texttt{{BiGRU\_MultiScale\_ResNet\_Offline}} (\texttt{{OFFLINE\_REF}}, MCU FAIL). Unified 3-class ($\kappa_3$, MF1$_{{3c}}$) and per-stage W/L/D/R F1 are computed identically from OOF predictions. Single-wrapper rule: \texttt{{A10c B=6}} uses the unified \texttt{{v3.2}} wrapper (\texttt{{oof\_v32.parquet}}; see Table~\ref{{tab:mcu_footprint}} for the distinct \texttt{{v3.1}} rate-sweep wrapper). Holm-Bonferroni step-down $p$-values use subject ($N=100$) as independent sampling unit, paired vs.\ \texttt{{{_tex_escape(ph_ref_key)}}}; $^\dagger$entry mapped from \texttt{{stats\_suite\_summary.json}} family key \texttt{{A10c\_time\_of\_night\_b6}} (\texttt{{v1.4}} wrapper, $p_{{\mathrm{{raw}}}}=0.0241$), whereas paired \texttt{{v3.2}} unified \texttt{{A11b\_v3\_sqi}} $-$ \texttt{{A10c}} is $p_{{\mathrm{{raw}}}}=0.5315$ (Holm $=1.0000$). Non-inferiority on DREAMT is \textbf{{exploratory}} (confirmatory lock reserved for MESA \texttt{{v4.2}}). Energies are \texttt{{ANALYTICAL ESTIMATE}} (PPK2 \texttt{{PENDING}}).}}
\label{{tab:master_ablation}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrc}}
\toprule
Method & $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & MF1 4c & W/L/D/R F1 & $\kappa_3$ & MF1 3c & Energy (mJ/ep) & Delay & Holm $p$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""


def _table3_mesa(stats_rep: dict[str, Any]) -> str:
    st = stats_rep.get("mesa_status", "PENDING (v4.1/v4.2 MESA)")
    return rf"""
\begin{{table}}[t]
\centering
\caption{{MESA External Validation and Internal Replication Status (locked untouched until \texttt{{v3.4.0}} DREAMT freeze and committed \texttt{{docs/MESA\_V4\_LOCKED\_PROTOCOL.md}}). Primary confirmatory endpoint: paired subject-level Wilcoxon + 5,000-rep bootstrap 95\% CI of \texttt{{A11b\_v3\_sqi}} vs.\ \texttt{{A10c B=6}} on 4-class $\kappa_4$.}}
\label{{tab:mesa_external}}
\begin{{tabular}}{{lcccc}}
\toprule
Method & Pooled $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & TST MAE (m) & Status \\
\midrule
Static Tier 2 (NSGA-II) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
A10c ($B=6$ block) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
\textbf{{A11b\_v3\_sqi (Primary)}} & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
periodic\_B60 (30-min) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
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
\caption{Related-Work Positioning Matrix with Verified Publisher Citations (DREAMT PhysioNet \texttt{v2.2.0} DOI remains flagged \texttt{[VERIFY\_DOI\_BEFORE\_SUBMIT]} in \texttt{docs/related\_work.md} pending direct PhysioNet page check; zero fabricated DOIs).}
\label{tab:related_work}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Work / Family & Wrist Multimodal & Shared-Cost DAG & Night-Level Obj. & Causal Gating & MCU Feasible & External Cohort \\
\midrule
CAFS (Momeni et al., TBME 2022) & Yes (stress) & No (additive) & No & No & Partial & No \\
MorpheusNet (IEEE SMC 2023) & No (EEG/EOG) & No & No & No & Yes (online MCU) & Yes \\
SleepPPG-Net (Kotzen et al., JBHI 2023) & No (PPG) & No & No & No & Latency FAIL ($>$500\,ms) & Yes (MESA) \\
InsightSleepNet (BMC MIDM 2024) & No (PPG) & No & No & No & Not reported & Yes \\
Silva et al.\ (Sleep Med.\ 2024) & Yes (ACC+PPG) & No & No & No & Lightweight RNN & Yes \\
Peretti et al.\ (iWOAR 2024, HAR) & Yes (HAR FS) & No & No & No & Energy-aware FS & No \\
WatchSleepNet (AHLI CHIL 2025, PMLR 287) & Yes (IBI transfer) & No & No & No & Not reported & Yes \\
VPG Adaptive PPG IC (TBCAS 2026) & No (PPG IC) & No & No & Adaptive rate & Yes (10.42\,$\mu$W/ch IC) & BIDMC \\
\textbf{SleepEnergyMO (Ours, v3.4)} & \textbf{Yes} & \textbf{Yes (13 nodes)} & \textbf{Yes ($f_2$)} & \textbf{Yes (0\,s, SQI dwell)} & \textbf{Yes (355.8\,KB Fl / 31.5\,KB RAM)} & \texttt{PENDING (v4.1/v4.2)} \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table6_per_stage(stats_rep: dict[str, Any], base_out: Path) -> str:
    ov = stats_rep.get("optical_value_breakdown_pooled_and_subject", {})
    rows = []
    for key, lbl, en in [
        ("static_tier0", "Static T0 (ACC)", "0.37"),
        ("A11b_v2_dwell", "A11b\\_v2\\_dwell", "52.46"),
        ("A11b_v3_sqi", "\\textbf{A11b\\_v3\\_sqi}", "50.26"),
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
    # Stratified optical REM F1 gain rows (v3_sqi - T0) with 95% CIs from v32_summary.json
    sov = (_safe_load_json(base_out / "v3_cascade_robust" / "v32_summary.json").get("stratified_optical_value")) or {}
    strat_rows = []
    for grp_lbl, src, key in [
        ("SQI low tertile", sov.get("by_sqi_tertile") or {}, "low_sqi"),
        ("SQI mid tertile", sov.get("by_sqi_tertile") or {}, "mid_sqi"),
        ("SQI high tertile", sov.get("by_sqi_tertile") or {}, "high_sqi"),
        ("AHI $<$5 (normal)", sov.get("by_ahi_bin") or {}, "normal_lt5"),
        ("AHI 5--15 (mild)", sov.get("by_ahi_bin") or {}, "mild_5_15"),
        ("AHI 15--30 (mod.)", sov.get("by_ahi_bin") or {}, "moderate_15_30"),
        ("AHI $\\ge$30 (severe)", sov.get("by_ahi_bin") or {}, "severe_ge30"),
    ]:
        gd = src.get(key) or {}
        rem_g = ((gd.get("stages") or {}).get("REM") or {}).get("gain_v3_minus_t0") or {}
        if rem_g.get("mean_diff") is not None:
            strat_rows.append(
                f"{grp_lbl} & {int(gd.get('n_subjects', rem_g.get('n_pairs', 0)))} & "
                f"{_fmt(((gd.get('stages') or {}).get('REM') or {}).get('static_t0_mean'), 4)} & "
                f"{_fmt(((gd.get('stages') or {}).get('REM') or {}).get('a11b_v3_sqi_mean'), 4)} & "
                f"{float(rem_g['mean_diff']):+.4f} & [{float(rem_g['ci95_low']):+.4f}, {float(rem_g['ci95_high']):+.4f}] & "
                f"{_fmt(rem_g.get('wilcoxon_p'), 5)} \\\\"
            )
    body = "\n".join(rows)
    strat_block = ""
    if strat_rows:
        sb = "\n".join(strat_rows)
        strat_block = rf"""
\vspace{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Stratum (\texttt{{v3\_sqi}} $-$ \texttt{{T0}} Optical REM F1) & $n$ & T0 Mean & v3\_sqi Mean & $\Delta$ REM F1 & 95\% Boot.\ CI & Wilcoxon $p$ \\
\midrule
{sb}
\bottomrule
\end{{tabular}}"""
    return rf"""
\begin{{table*}}[t]
\centering
\caption{{Apples-to-Apples Per-Stage Optical Value Breakdown on DREAMT ($N=100$, 80,189 epochs). Top panel reports \textbf{{Pooled / Subject-Mean}} F1 identically from OOF predictions. Bottom panel reports \textbf{{SQI- and AHI-stratified optical REM F1 gains (\texttt{{A11b\_v3\_sqi}} $-$ \texttt{{Static T0}})}} with 5,000-rep subject bootstrap 95\% CIs.}}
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
{strat_block}
\end{{table*}}
"""


def _table7_mcu_footprint(base_out: Path) -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Reconciled Single-Pipeline 64/32/25\,Hz Rate Sweep (Conservative $-19\%$ AFE floor vs.\ Linear power bands; \textbf{sleep-recording nights only}, 8\,h/night, 150\,mAh watch / 50\,mAh ring, $+0/+50/+100\,\mu$W floors), All-5-Fold \texttt{soa\_int16} Cortex-M4F Verification (80,189 OOF epochs: T0 $99.63\pm0.35\%$, T2 $99.80\pm0.16\%$, Flash $355{,}754\pm91$\,B, complete SRAM $31{,}506\pm67$\,B), and \textbf{static worst-case cycle latency estimates} ($14.96/9.98$\,ms $=0.050\%/0.033\%$ of 30\,s epoch). Provenance: \texttt{v3.1} rate-sweep wrapper (\texttt{all\_method\_rate\_sweep.json}); \texttt{A11b\_v3\_sqi} from \texttt{v3.2} unified wrapper (\texttt{v32\_summary.json}). All energies are \texttt{ANALYTICAL ESTIMATE} (PPK2 \texttt{PENDING}).}
\label{tab:mcu_footprint}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrccl}
\toprule
Model / Rate & $\kappa_4$ & Flash (B) & SRAM (B) & Lat.\ nRF/Ap4 (ms) & MCU Fit & Cons / Lin (mJ/ep) & Watch / Ring (nt, $+0/+50/+100\,\mu$W) \\
\midrule
\texttt{Static T0} (64/32/25\,Hz) & 0.2787 & 355,754$\pm$91 & 31,506$\pm$67 & 3.91 / 2.61 & PASS & 0.37 / 0.37 & 5625/1113/618 w \\
\texttt{Static T2} @ 64\,Hz & 0.3370 & 355,754$\pm$91 & 31,506$\pm$67 & 14.07 / 9.39 & PASS & 80.29 / 80.29 & 25.9/25.4/25.0 w $|$ 8.6/8.5/8.3 r \\
\texttt{A10c B=6} @ 64\,Hz (\texttt{v3.1}) & 0.3217 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 54.49 / 54.49 & 38.2/37.2/36.2 w $|$ 12.7/12.4/12.1 r \\
\texttt{A11b\_v2\_dwell} @ 64\,Hz (\texttt{v3.1}) & 0.3216 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 53.93 / 53.93 & 38.6/37.5/36.6 w $|$ 12.9/12.5/12.2 r \\
\midrule
\texttt{Static T2} @ 32\,Hz & 0.3428 & 355,754$\pm$91 & 31,506$\pm$67 & 14.07 / 9.39 & PASS & 68.22 / 45.64 & 30.5--45.6 w (Cons--Lin) \\
\texttt{A10c B=6} @ 32\,Hz & 0.3155 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 46.44 / 31.39 & 44.8--66.3 w (Cons--Lin) \\
\texttt{A11b\_v2\_dwell} @ 32\,Hz & 0.3226 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 45.55 / 30.81 & 45.7--67.6 w (Cons--Lin) \\
\midrule
\texttt{Static T2} @ 25\,Hz & 0.3383 & 355,754$\pm$91 & 31,506$\pm$67 & 14.07 / 9.39 & PASS & 65.58 / 38.06 & 31.7/31.0/30.4 w (Cons) $|$ 54.7/52.6/50.7 w (Lin) \\
\texttt{A10c B=6} @ 25\,Hz (fold0 flip) & 0.3059 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 44.68 / 26.34 & 46.6/45.1/43.6 w (Cons) $|$ 79.0/74.8/71.0 w (Lin) \\
\texttt{A11b\_v2\_dwell} @ 25\,Hz & 0.3250 & 355,754$\pm$91 & 31,506$\pm$67 & 14.96 / 9.98 & PASS & 43.80 / 25.84 & 47.5/45.9/44.5 w (Cons) $|$ 80.5/76.1/72.2 w (Lin) \\
\textbf{\texttt{A11b\_v3\_sqi} @ 25\,Hz (\texttt{v3.2})} & \textbf{0.3225} & \textbf{355,754$\pm$91} & \textbf{31,506$\pm$67} & \textbf{14.96 / 9.98} & \textbf{PASS} & \textbf{41.59 / 24.60} & \textbf{50.0 w (Cons) $|$ 84.6 w (Lin), $+0\,\mu$W} \\
\midrule
SleepPPGNet Causal v3 (INT8) & 0.2400 & 791,962 & 71,270 & 1,712 (FAIL) & Lat.\ FAIL & 94.70 / 94.70 & 22.0 w ($+0\,\mu$W) \\
STFT-UNet v3 (INT8, offline) & 0.2218 & 956,211 & 3,900,723 & N/A (offline) & Mem.\ FAIL & 82.34 / 82.34 & 25.3 w ($+0\,\mu$W) \\
BiGRU Offline (\texttt{OFFLINE\_REF}) & 0.2698 & 2,371,108 & 734,720 & 6,307 (FAIL) & MCU FAIL & 140.18 / 140.18 & 14.8 w ($+0\,\mu$W) \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table8_tier_audit(base_out: Path) -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Tier-by-Tier Ablation (\texttt{SIMPLIFY\_2TIER}, paired $N=100$ Wilcoxon $p=0.0362$), Cold-Start Mitigation, \texttt{A11b\_v3\_sqi} Burst vs.\ Honest i.i.d.\ Robustness (\texttt{v3.2} unified wrapper), and Honest Nested Inner-Fold $D_{\min}$ Audit (\texttt{v3.1}: selected $\{20{:}1,\,40{:}0,\,60{:}4\}$, nested subj.\ $\kappa_4=0.2954$ vs.\ fixed 40 $0.3017$, $\Delta=-0.0063$). Paired \texttt{v3\_sqi} $-$ \texttt{A10c}: clean $\Delta\kappa_4=+0.0043$ ($p=0.5315$, honest near-tie), energy $-3.651$\,mJ/ep ($p=0.0226$), burst-20\% $\Delta\kappa_4=+0.0175$ ($p=0.0058$).}
\label{tab:tier_audit}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Policy & Energy (mJ/ep) & Warmups/nt & Pooled $\kappa_4$ & Burst-20\% $\Delta\kappa_4$ / CVaR & i.i.d.-20\% $\Delta\kappa_4$ / CVaR & Motion+Drift-20\% CVaR \\
\midrule
A11b (\texttt{v1.4}, 3-tier ref) & 55.37 & 12.36 & 0.3157 & -- & -- & $-$0.0575 \\
A11b\_v2\_dwell (\texttt{v3.2} unified) & 53.37 & 8.73 & 0.3241 & $-$0.0177 / $-$0.1469 & $-$0.0392 / $-$0.2302 & $-$0.1275 \\
\textbf{A11b\_v3\_sqi (\texttt{v3.2} unified)} & \textbf{50.26} & 11.05 (3.15 rel.) & \textbf{0.3241} & \textbf{$-$0.0162 / $-$0.1353} & $-$0.0373 / $-$0.2248 & $-$0.1214 \\
A10c\_time\_of\_night\_b6 (\texttt{v3.2} unified) & 53.73 & \textbf{1.61} & 0.3191 & $-$0.0336 / $-$0.1366 & \textbf{$-$0.0269 / $-$0.0812} & \textbf{$-$0.0679} \\
\midrule
Nested inner-fold $D_{\min}$ (\texttt{v3.1}) & -- & -- & 0.3180 & \multicolumn{3}{l}{subj.\ $\kappa_4=0.2954$ vs.\ fixed 40 $0.3017$ ($\Delta=-0.0063$; sel.\ $\{20{:}1, 40{:}0, 60{:}4\}$)} \\
\bottomrule
\end{tabular}%
}
\end{table*}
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
        _save_tex(tbl_dir, "table6_per_stage_clinical.tex", _table6_per_stage(stats_report, base_out), 6),
        _save_tex(tbl_dir, "table7_mcu_footprint_latency.tex", _table7_mcu_footprint(base_out), 7),
        _save_tex(tbl_dir, "table8_tier_routing_audit.tex", _table8_tier_audit(base_out), 8),
    ]
    print(f"[tables] Completed {len(saved)}/8 LaTeX tables ({venue_track}) in {time.monotonic()-t0:.2f}s -> {tbl_dir}", flush=True)
    return saved
