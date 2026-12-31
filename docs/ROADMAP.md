# SleepEnergyMO — Multi-Version Roadmap

This project uses **Semantic Versioning** instead of open-ended flat phase numbers (`Phase 9, 10, …, 22`). Historical `phase0`–`phase6` git tags are preserved verbatim as legacy milestones inside **`v1.0.0`**.

## Release Lifecycle

| Version | Status | Scope & Acceptance Criteria |
|---|---|---|
| **`v1.0.0`** | **Frozen** | DREAMT v2.2.0 (`N=100`, `80,189` ep) core pipeline, MOFS, 3-tier causal cascade, Cortex-M4F `soa_int16` (`532.7 KB`), local + DGX A100 DL baselines, 5,000-rep subject stats, 8 PNG/PDF figs, 8 `.tex` tables, snapshot in `OUTPUT_DIR/releases/v1.0.0/`. See [`docs/releases/v1.0.0.md`](releases/v1.0.0.md). |
| **`v2.1.0`** | **Completed** ([RFC-001](rfcs/RFC-001-cascade-coldstart-and-tier-ablation.md)) | `SIMPLIFY_2TIER` ablation (`ACC → PPG`, `p=0.036244`), cold-start dwell + `blend_t0_short_ppg` (`D_min=40, min_off=10`), matched-energy duty-cycle curves (`10%–90%`, `63` rows). |
| **`v2.2`** | Planned | Equal-budget MOFS (`25,920` Random + CAFS-inspired/Greedy-DAG/mRMR/MI/L1/RFE + IGD+/ε-indicator + formal DAG & Propositions 1–2 proofs). |
| **`v2.3`** | Planned | Fair non-strawman DGX A100 DL baselines (class-weighted STFT U-Net, non-causal SleepPPG-Net, 3-class & 4-class parity). |
| **`v2.4`** | Planned | 2-tier Cortex-M4F full runtime SRAM (`-fstack-usage` + ring buffers + worst-case latency), causal `64/32/25 Hz` PPG rate sweep, and Nordic PPK2 bench harness. |
| **`v2.5` → `v2.0.0` Freeze** | Planned | Probabilistic sleep-architecture trend estimator vs. training-mean baseline, formal `Sex×Method` & `OSA×Method` interaction stats, verified bibliography, refreshed figures/tables, SHA256 snapshot freeze. |
| **`v3.0`–`v3.1` → `v3.0.0`** | Next (`MESA` downloading) | Locked zero-shot external validation across 100% of official NSRR MESA overlap (`1,835` subjects, harmonized Movement + Cardiac 2-tier schema), internal replication, refreshed Table 3 / Fig 7 / Fig 8, and Python 3.12 ACM reproducibility Docker artifact. See [`docs/releases/v2.0.0.md`](releases/v2.0.0.md). |

## Git Branching & Tagging Convention
- **`main`**: Always clean, reproducible, and passing `pytest tests/`.
- **Feature / RFC Branches**: Use `feat/v2.x-<slug>` or `exp/v2.x-<slug>` (e.g., `feat/v2.2-equal-budget-mofs`) and `feat/v3.0-<slug>`. An RFC in [`docs/rfcs/`](rfcs/README.md) is required before adding new methods, baselines, or ablations.
- **Release Tags**: Annotated semantic tags (`v1.0.0`, `v2.1.0`, `v2.0.0`, `v3.0.0`). Never delete or rewrite legacy `phase0`–`phase6` tags.
- **Snapshots**: Freeze lightweight artifacts for every tagged release via `bash scripts/freeze_release_snapshot.sh <VERSION>`.
