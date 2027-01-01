# SAQC-2027 to Journal Delta (`SleepEnergyMO v2.5 / v3.4 / v4.2`)

> **Target Framing:** *"Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging"* (IEEE JBHI / IEEE TBME / AHLI CHIL (PMLR) / ACM IMWUT).

## Paper-to-Paper Difference Matrix

| Dimension | SAQC-2027 (Prior Workshop/Conference Scope) | `SleepEnergyMO v2.5` (DREAMT Freeze) / `v3.4` (Hardened) / `v4.2` (MESA Target) |
|---|---|---|
| **Dataset & Alignment** | Basic epoch alignment on discovery cohort | DREAMT v2.2.0 (`100` subj, `80,189` epochs, phase-offset alignment reducing `mixed 12,816→233`, `S027/S048/S077` discontinuity flags + `N=97` sensitivity); MESA `1,835`-row overlap STROBE participant-flow audit planned in `v4.1` |
| **Energy DAG** | Additive per-feature / modality energy heuristics | 13-node **shared-cost DSP dependency DAG** (`+73.0 mJ/ep` optical activation cliff; additive vs. DAG Kendall-$\tau = 0.76853$, `28/45` dominated); formal mixed-integer DAG theory & Propositions 1–2 |
| **Optimization (MOFS)** | Single-objective or unaligned feature budgets | Tri-objective (`f1` stage error, `f2` composite night-endpoint MAE, `f3` DAG energy) **equal-budget `25,920`** NSGA-II / MOEA/D / `random_eq25920` + CAFS-inspired & classical (`Greedy-DAG`, `mRMR`, `MI`, `L1`, `RFE`) under unified `[1.0, 1.5, 1.05]` HV, `IGD+`, $\epsilon^+$, and C-metric |
| **Cascade & Cold-Start** | Static or heuristic sensor switching | Strictly causal `0 s` forward-only HMM cascade, **2-tier vs. 3-tier ablation** (`SIMPLIFY_2TIER`, Wilcoxon `p=0.036244`), `blend_t0_short_ppg` + dwell lock (`D_min=40, off=10`) cutting buffer-fill `21.43%→16.55%` and wake-ups `12.36→8.64 wu/nt`, full `10%–90%` matched-energy duty curves |
| **DL Benchmarks** | Limited tabular / small DL baselines | Local RTX 4070S (`Causal1DTCN`, `CNNBiGRU`) + DGX A100 raw-signal SOTA (`SleepPPGNet` causal/weighted/non-causal, `STFT-UNet` CE/weighted) on identical `80,189` epochs with unified `3c/4c` parity, causal gap (`+0.01607`), and weighted ECE (`0.1137`) audits |
| **Embedded C / Hardware** | Analytical FLOPs / parameter counts only | Compiled ARM Cortex-M4F `soa_int16` 2-tier C99 export (`355,876 B` Flash `[-33.2%]`, **complete `31,574 B` runtime SRAM** incl. stack/rings/scratch/HMM, `14.96/9.98 ms` worst-case latency), causal `64/32/25 Hz` PPG rate sweep (`25.63 mJ/ep`, `81.2/76.7/72.7` watch & `27.1/25.6/24.2` ring nights), compile-clean `nrf52840_bench` + `import_ppk2.py` (`PPK2 PENDING`) |
| **Statistics & Clinical** | Pooled accuracy point estimates | Subject-level (`N=100`, `5,000`-rep bootstrap) suite: a priori `-0.02` NI margin, Friedman-Nemenyi CD, Holm-Bonferroni Wilcoxon, unified `3c/4c` parity, apples-to-apples pooled/subject per-stage optical breakdown, probabilistic sleep-architecture trend estimator vs. fold-isolated training-mean baseline, formal `Sex×Method` & `OSA×Method` interaction tests, subgroup ECE |
| **External Validation** | Single-cohort discovery only | Locked zero-shot external validation (`Protocol 1`) and internal replication (`Protocol 2`) on NSRR MESA (`PENDING` `v4.1/v4.2`, held strictly untouched until `v3.4.0` freeze) |

## Summary of Major Additions Beyond SAQC-2027
Over 70% of the methodology, theory, embedded deployment, deep-learning benchmarking, and statistical rigor in `SleepEnergyMO v2.5/v3.4/v4.2` is new relative to SAQC-2027.
