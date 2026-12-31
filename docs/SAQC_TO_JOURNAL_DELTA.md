# SAQC-2027 to Journal Delta (>70% New Technical Scope)

1. **Shared-Cost Energy DAG (Phase 3A)**: Replaced additive per-feature energy scoring with a 13-node shared-DSP dependency DAG (`Kendall-tau = 0.76853`, `28/45` dominated).
2. **Multi-Objective Feature Selection with Night-Level Error (Phase 3B)**: Full `5x3` outer-fold NSGA-II and MOEA/D optimization across classification (`f1`), composite night-endpoint MAE (`f2`), and DAG energy (`f3`), plus stability & ablation pack.
3. **Causal Dynamic Sensor Cascade & Cold-Start Tax Audit (Phases 4A–4B)**: Calibrated entropy+SQI gating (`A11b`) vs. scheduled block gating (`A10c`), Prop-2 subject-clustered audit, buffer-fill tax (`21.43%` vs. `3.39%`), and multi-modal dropout CVaR-10%.
4. **Compiled ARM Cortex-M4F SoA INT16 Deployment (Phase 4B)**: Real `arm-none-eabi-gcc` progression `4.37 MB -> 815 KB -> 532.7 KB` (`0 B` static SRAM, `100%` match, `dK=0.0`).
5. **Local & DGX A100 Deep Learning Baselines (Phases 5A–5B)**: Feature-sequence (`Causal1DTCN`, `CNNBiGRU`) and raw-signal SOTA (`SleepPPGNet_Causal_BVP/BVP_ACC`, `STFT_UNet_BVP_ACC`) benchmarked on identical `80,189` epochs.
6. **Subject-Level Statistical Engine & Publication Suite (`v1.0.0` / legacy Phase 6)**: Pre-registered NI/TOST tests, Holm-Bonferroni Wilcoxon, Friedman-Nemenyi CD, equity/OSA-adaptive battery audit, 8 figures + 8 LaTeX tables.
7. **Planned External Validation (`v2.0.0`)**: Locked MESA cross-cohort evaluation (`PENDING`).
