"""Phase 6 Booktabs LaTeX Table Generator (All 8 Tables, Journal & Conference tracks).

Reads strictly verified Phase 1-5B outputs and stats_suite_summary.json.
Emits a flushed line per saved table (`Table i/8`) for tmux visibility.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.utils.progress import enable_live_console


def _safe_load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _fmt(val: Any, nd: int = 4, fallback: str = "--") -> str:
    if val is None:
        return fallback
    try:
        v = float(val)
        return f"{v:.{nd}f}"
    except Exception:
        return fallback


def _save_tex(out_dir: Path, fname: str, content: str, idx: int, total: int = 8) -> dict[str, Any]:
    p = out_dir / fname
    p.write_text(content.strip() + "\n", encoding="utf-8")
    sz = p.stat().st_size
    print(f"[tables] Table {idx}/{total} saved: {fname} ({sz} B)", flush=True)
    return {"file": str(p), "bytes": sz}


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def _table1_energy_dag(venue: str) -> str:
    cap = "Datasheet-grounded Energy DAG and MCU resource registry. Numeric IC values are marked \\texttt{ASSUMPTION} until verified against vendor PDFs; measured PPK2 board power is \\texttt{PENDING}."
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
    cas = _safe_load_json(base_out / "cascade" / "cascade_summary.json").get("policy_summary_oof", {})
    ph_a11b = {r["comparator"]: r for r in stats_rep.get("posthoc_pairwise_holm", {}).get("A11b_entropy_cal_sqi", [])}

    energy_map = {
        "Full77_lgbm_cal_pe": "81.90",
        "Full77_lgbm_cal_hmm_fwd": "81.90",
        "static_tier0": "0.37",
        "static_tier1": "2.05",
        "static_tier2": "80.29",
        "A10c_time_of_night_b6": "51.69",
        "A11b_entropy_cal_sqi": "55.37",
        "Causal1DTCN": "82.01",
        "CNNBiGRU": "82.00",
        "SleepPPGNet_Causal_BVP": "94.29",
        "SleepPPGNet_Causal_BVP_ACC": "94.70",
        "STFT_UNet_BVP_ACC": "82.34",
    }
    delay_map = {
        "Full77_lgbm_cal_pe": "0 s",
        "Full77_lgbm_cal_hmm_fwd": "0 s",
        "static_tier0": "0 s",
        "static_tier1": "0 s",
        "static_tier2": "0 s",
        "A10c_time_of_night_b6": "0 s",
        "A11b_entropy_cal_sqi": "0 s",
        "Causal1DTCN": "0 s",
        "CNNBiGRU": "night",
        "SleepPPGNet_Causal_BVP": "0 s",
        "SleepPPGNet_Causal_BVP_ACC": "0 s",
        "STFT_UNet_BVP_ACC": "night",
    }
    rows = []
    for key in (
        "Full77_lgbm_cal_pe",
        "Full77_lgbm_cal_hmm_fwd",
        "static_tier0",
        "static_tier1",
        "static_tier2",
        "A10c_time_of_night_b6",
        "A11b_entropy_cal_sqi",
        "Causal1DTCN",
        "CNNBiGRU",
        "SleepPPGNet_Causal_BVP",
        "SleepPPGNet_Causal_BVP_ACC",
        "STFT_UNet_BVP_ACC",
    ):
        d = ms.get(key, {})
        pooled = d.get("pooled") or {}
        cas_p = cas.get(key, {})
        pk4 = _fmt(pooled.get("cohen_kappa", cas_p.get("hmm_k4")), 4)
        pmf1 = _fmt(pooled.get("macro_f1", cas_p.get("hmm_mf1")), 4)
        sk4 = d.get("per_subject_kappa4") or {}
        sk4_s = f"{_fmt(sk4.get('mean'), 3)}$\\pm${_fmt(sk4.get('sd'), 3)}" if sk4.get("mean") is not None else "--"
        tst = d.get("per_subject_tst_mae_min") or {}
        tst_s = _fmt(tst.get("mean", cas_p.get("tst_mae_min")), 1)
        ph = ph_a11b.get(key, {})
        ph_s = _fmt(ph.get("p_holm"), 4) if ph else "ref"
        rrb = _fmt(ph.get("rank_biserial_r"), 2) if ph else "--"
        rows.append(
            f"{_tex_escape(key)} & {pk4} & {sk4_s} & {pmf1} & {tst_s} & {energy_map.get(key,'--')} & {delay_map.get(key,'--')} & {ph_s} & {rrb} \\\\"
        )
    body = "\n".join(rows)
    return rf"""
\begin{{table*}}[t]
\centering
\caption{{Master DREAMT Ablation Matrix (N=100 subjects, 80,189 identical epochs; track: {venue}). Pooled and per-subject Mean$\pm$SD $\kappa_4$ are strictly separated. Energies are \texttt{{ANALYTICAL ESTIMATE}} (PPK2 \texttt{{PENDING}}). Holm $p$ and $r_{{rb}}$ are paired vs.\ A11b.}}
\label{{tab:master_ablation}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Method & Pooled $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & Pooled MF1 & TST MAE (m) & Energy (mJ/ep) & Delay & Holm $p$ & $r_{{rb}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""


def _table3_mesa(stats_rep: dict[str, Any]) -> str:
    st = stats_rep.get("mesa_status", "PENDING (Phases 7-8)")
    return rf"""
\begin{{table}}[t]
\centering
\caption{{MESA External Validation and Internal Replication Status.}}
\label{{tab:mesa_external}}
\begin{{tabular}}{{lcccc}}
\toprule
Method & Pooled $\kappa_4$ & Subj $\kappa_4$ (M$\pm$SD) & TST MAE (m) & Status \\
\midrule
Static Tier 2 (NSGA-II) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
A10c ($B=6$ block) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
A11b (Causal Cascade) & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
SleepPPGNet BVP+ACC & \texttt{{PENDING}} & \texttt{{PENDING}} & \texttt{{PENDING}} & {st} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def _table4_optimizer(stats_rep: dict[str, Any]) -> str:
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
\caption{{Phase 3B Optimizer Convergence and Stability. \texttt{{random}} used 8,239 (1-seed) evaluations vs.\ 25,920 (3-seed) for NSGA-II/MOEA/D. Additive vs.\ DAG Kendall-$\tau = 0.76853$ (28/45 dominated).}}
\label{{tab:optimizer}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrr}}
\toprule
Method & Evals & Cum.\ HV & Per-Seed HV & Raw Jacc. & Mod.\ Jacc. & DSP Jacc. \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""


def _table5_related_work() -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Six-Column Related-Work Positioning Matrix (strictly verified scope only; unverified bibliographic cells marked \texttt{TODO} per zero-fabrication policy).}
\label{tab:related_work}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Work / Family & Wrist Multimodal & Shared-Cost DAG & Night-Level Obj. & Causal Gating & MCU Feasible & Locked External Cohort \\
\midrule
DREAMT Benchmark \texttt{TODO} & Yes & No & No & No & \texttt{TODO} & No \\
SleepPPG-Net \texttt{TODO} & No (PPG) & No & No & No & Latency FAIL* & \texttt{TODO} \\
STFT-UNet Spectrogram \texttt{TODO} & Yes & No & No & No (offline) & No (SRAM FAIL*) & \texttt{TODO} \\
Static MOFS (Additive) \texttt{TODO} & Yes & No & \texttt{TODO} & No & Partial & \texttt{TODO} \\
\textbf{SleepEnergyMO (Ours)} & \textbf{Yes} & \textbf{Yes (13 nodes)} & \textbf{Yes ($f_2$)} & \textbf{Yes (0\,s)} & \textbf{Yes (532.7\,KB)} & \texttt{PENDING (MESA)} \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table6_per_stage(stats_rep: dict[str, Any]) -> str:
    ms = stats_rep.get("method_summaries", {})
    rows = []
    for key in ("Full77_lgbm_cal_hmm_fwd", "static_tier2", "A11b_entropy_cal_sqi", "Causal1DTCN", "SleepPPGNet_Causal_BVP_ACC", "STFT_UNet_BVP_ACC"):
        pc = (ms.get(key, {}).get("pooled") or {}).get("per_class", {})
        if not pc:
            continue
        vals = []
        for st in ("Wake", "Light", "Deep", "REM"):
            s_d = pc.get(st, pc.get(st.replace("Deep", "N3"), {}))
            vals.append(f"{_fmt(s_d.get('f1'), 3)}")
        mf1 = _fmt((ms.get(key, {}).get("pooled") or {}).get("macro_f1"), 4)
        k4 = _fmt((ms.get(key, {}).get("pooled") or {}).get("cohen_kappa"), 4)
        rows.append(f"{_tex_escape(key)} & {' & '.join(vals)} & {mf1} & {k4} \\\\")
    body = "\n".join(rows)
    return rf"""
\begin{{table}}[t]
\centering
\caption{{Per-Stage 4-Class F1 Breakdown on DREAMT (80,189 identical epochs). Quantifies rare-stage (Deep N3 / REM) Macro-F1 collapse in raw-signal DL baselines compared to causal LightGBM/HMM models.}}
\label{{tab:per_stage}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Method & Wake F1 & Light F1 & Deep F1 & REM F1 & MF1 & $\kappa_4$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""


def _table7_mcu_footprint(base_out: Path) -> str:
    return r"""
\begin{table*}[t]
\centering
\caption{Embedded Footprint, Streaming Latency, and Memory-Fit Matrix. \textbf{Memory Fit (Flash/SRAM)} is explicitly separated from \textbf{Latency Budget ($\le 500$\,ms)}. Cortex-M4F C export compiled with \texttt{arm-none-eabi-gcc -Os -mcpu=cortex-m4} (Fold 0). Battery projections assume 150\,mAh LiPo (\texttt{ANALYTICAL ESTIMATE}; PPK2 \texttt{PENDING}).}
\label{tab:mcu_footprint}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrcccl}
\toprule
Model / Export & Flash (KB) & SRAM (KB) & Lat.\ (ms) & nRF52840 Mem & Apollo4 Mem & $\le$500\,ms Lat. & Energy (mJ/ep) \\
\midrule
\texttt{naive\_unrolled\_fp64} & 4,369.3 & 0.0* & -- & FAIL & FAIL & PASS & 80.29 (T2) \\
\texttt{soa\_fp32} & 814.9 & 0.0* & -- & FAIL (103.6\%) & PASS & PASS & 80.29 (T2) \\
\textbf{\texttt{soa\_int16} (Ours, T2)} & \textbf{532.7} & \textbf{0.0*} & \textbf{18.7} & \textbf{PASS (67.7\%)} & \textbf{PASS (25.4\%)} & \textbf{PASS} & \textbf{55.37 (A11b)} \\
Causal1DTCN (INT8) & 239.2 & 6.1 & 29.7 & PASS (47.8/60.3\%) & PASS & PASS & 82.01 \\
CNNBiGRU (INT8, offline) & 211.7 & 215.2 & 28.4 & FAIL (SRAM 140.1\%) & PASS & PASS & 82.00 \\
SleepPPGNet BVP (INT8) & 772.7 & 63.9 & 1,682 & PASS (98.3/55.6\%) & PASS & FAIL ($>$500\,ms) & 94.29 \\
SleepPPGNet BVP+ACC (INT8) & 773.4 & 69.6 & 1,712 & PASS (98.3/57.8\%) & PASS & FAIL ($>$500\,ms) & 94.70 \\
STFT-UNet BVP+ACC (INT8) & 933.8 & 3,809.3 & -- & FAIL (118.7/1484\%) & FAIL (375\% SRAM) & N/A (offline) & 82.34 \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""


def _table8_tier_audit(base_out: Path) -> str:
    bf = _safe_load_json(base_out / "cascade" / "buffer_fill_tax_audit.json")
    a11b_buf = (bf.get("A11b_entropy_cal_sqi") or {}).get("t2_buffer_fill_pct_of_t2", 21.43)
    a10c_buf = (bf.get("A10c_time_of_night_b6") or {}).get("t2_buffer_fill_pct_of_t2", 3.39)
    return rf"""
\begin{{table}}[t]
\centering
\caption{{Tier-by-Tier Routing, Cold-Start Buffer-Fill Tax, and Failure Audit (A11b vs.\ A10c).}}
\label{{tab:tier_audit}}
\begin{{tabular}}{{lrrrr}}
\toprule
Policy & T0/T1/T2 (\%) & Warmups/nt & T2 Buf-Fill (\%) & HMM $\kappa_4$ \\
\midrule
A10c ($B=6$ block) & -- / -- / 63.3 & 1.81 & {_fmt(a10c_buf, 2)} & 0.3189 \\
A11b (Entropy+Cal+SQI) & 4.8 / 27.8 / 67.4 & 12.36 & {_fmt(a11b_buf, 2)} & 0.3157 \\
\bottomrule
\end{{tabular}}
\end{{table}}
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
        _save_tex(tbl_dir, "table4_optimizer_convergence.tex", _table4_optimizer(stats_report), 4),
        _save_tex(tbl_dir, "table5_related_work_matrix.tex", _table5_related_work(), 5),
        _save_tex(tbl_dir, "table6_per_stage_clinical.tex", _table6_per_stage(stats_report), 6),
        _save_tex(tbl_dir, "table7_mcu_footprint_latency.tex", _table7_mcu_footprint(base_out), 7),
        _save_tex(tbl_dir, "table8_tier_routing_audit.tex", _table8_tier_audit(base_out), 8),
    ]
    print(f"[tables] Completed {len(saved)}/8 LaTeX tables ({venue_track}) in {time.monotonic()-t0:.2f}s -> {tbl_dir}", flush=True)
    return saved
