# SleepEnergyMO — RFC Index

All proposed new methods, baselines, or ablations for `v2.x` or `v3.x` require a lightweight RFC before editing code or running compute jobs. Copy [`TEMPLATE.md`](TEMPLATE.md) to `RFC-00X-<slug>.md` and link the branch (`feat/v2.x-<slug>` or `feat/v3.0-<slug>`).

| RFC | Title | Target Version | Branch | Status |
|---|---|---|---|---|
| [`RFC-001`](RFC-001-cascade-coldstart-and-tier-ablation.md) | Cascade Cold-Start Mitigation, 2-Tier vs. 3-Tier Ablation, and Matched-Energy Duty-Cycle Curves | `v2.1.0` | `feat/v2.1-cascade-upgrade` | `IMPLEMENTED` |
| [`RFC-002`](RFC-002-mofs-equal-budget-and-cafs.md) | Equal-Budget MOFS (`25,920` Random + CAFS/Greedy-DAG/mRMR/MI/L1/RFE + IGD+/ε-indicator + Formal Proofs) | `v2.2.0` | `feat/v2.2-mofs-baselines` | `IMPLEMENTING` |
| `RFC-003` | Fair Non-Strawman DGX A100 DL Baselines (Class-Weighted STFT-UNet, Non-Causal SleepPPG-Net, 3c/4c Parity) | `v2.3` | `feat/v2.3-fair-dl-baselines` | `PLANNED` |
| `RFC-004` | 2-Tier Cortex-M4F Full Runtime SRAM (`-fstack-usage` + Ring Buffers + Latency), PPG Rate Sweep & PPK2 Harness | `v2.4` | `feat/v2.4-mcu-sram-ppg-rate` | `PLANNED` |
| `RFC-005` | Probabilistic Sleep-Architecture Estimator, `Sex×Method` & `OSA×Method` Interactions, Refreshed Figs/Tables & `v2.0.0` Freeze | `v2.5` → `v2.0.0` | `feat/v2.5-stats-and-freeze` | `PLANNED` |
| `RFC-006` | 100% NSRR MESA Overlap (`1,835` Subjects) Harmonized 2-Tier Extraction & Locked Zero-Shot External Validation | `v3.0` | `feat/v3.0-mesa-external-val` | `PLANNED` |
| `RFC-007` | MESA Internal Replication, Refreshed Table 3 / Fig 7 / Fig 8 & Python 3.12 ACM Reproducibility Docker Artifact | `v3.1` → `v3.0.0` | `feat/v3.1-acm-artifact-freeze` | `PLANNED` |
