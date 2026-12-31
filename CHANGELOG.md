# Changelog

All notable changes to **SleepEnergyMO** follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Historical linear tags (`phase0`–`phase6`) are preserved verbatim as milestones under `v1.0.0`.

## [Unreleased]

### `v1.x` — Reviewer-Driven DREAMT Refinements (RFC-Gated)
- Ready for scoped `exp/v1.x-<slug>` branches via `docs/rfcs/`.

### `v2.0.0` — Part 2: MESA External Validation & Artifact Freeze
- Planned: MESA cohort audit (`mesa_audit`), harmonized extraction (`mesa_extract`), locked zero-shot `A11b` vs. `A10c` & internal replication (`mesa_eval`), refreshed Fig 7/8 & Table 3, and Python 3.12 Docker artifact.

---

## [1.0.0] - 2026-12-31 — Part 1: DREAMT Core Pipeline & Benchmarks
Freezes the complete end-to-end DREAMT v2.2.0 (`N=100`, `80,189` epochs) pipeline, benchmarks, statistical engine, 8 publication figures, 8 booktabs LaTeX tables, and baseline documentation.

### Historical Tag Mapping
- `phase0` (`6a63f82`): Workspace scaffold, `.env` path boundaries, atomic I/O, seeding, test fixtures.
- `phase1` (`f250474`): Phase-aligned DREAMT v2.2.0 audit (`mixed_epochs 12,816 -> 233`, 3 offset-discontinuity subjects `S027, S048, S077`), 3/4/5-class label maps, frozen `5×3` SGKF splits (`6b0000a3...`).
- `phase2` (`64dd660`): 77 strictly causal features (`65.4 s`, `0.250%` missing, SampEn NaN `37.67% -> 0.60%`), metrics, tuned causal HMM (`0 s`), sanity checks (`Full-77` HMM κ₄=`0.3187`, MF1=`0.4426`, TST=`45.07 m`).
- Phase 3A (`c141be9`): 13-node shared-cost Energy DAG (`acc=0.3909`, `non_opt=4.3747`, `full=81.9017 mJ/ep`), LED sweep (`0.1–5.0 mW`), Additive vs. DAG Kendall-τ=`0.76853` (`28/45` dominated), theory propositions.
- Phase 3B (`f466698`): Resumable tri-objective MOFS (`nsga2` `25,920` evals, `moead` `25,920` evals, `random` `8,239` 1-seed evals, single-obj & A8a–A8c ablations), ±50% MC within-tier flip `0.58%` (`nsga2`) / `2.01%` (`moead`).
- `phase4a` (`1f4d131`): Strictly causal 3-tier cascade (`15/15` temp scaling, `E_warmup=38.70 mJ`), `static_tier2` HMM κ₄=`0.3376` (`80.29 mJ/ep`), `A10c B=6` κ₄=`0.3189` (`51.69 mJ/ep`), `A11b` κ₄=`0.3157` (`55.37 mJ/ep`).
- `phase4b` (`fcb24e7`): Calibration reliability, buffer-fill tax (`21.43%` vs. `3.39%`), stage-conditioned routing, multi-modal dropout CVaR-10%, real compiled Cortex-M4F export (`naive_fp64` `4,369,304 B` → `soa_fp32` `814,896 B` → `soa_int16` `532,736 B` Flash / `0 B` static SRAM, nRF52840 `67.7%` PASS, Apollo4 `25.4%` PASS, `Δκ=0.0`).
- `phase5a` (`56e24df`): Local RTX 4070 SUPER seq DL (`Causal1DTCN` κ₄=`0.2715`, `CNNBiGRU` κ₄=`0.3106`, `177.2 MB` VRAM, `141.4 s`) + verified raw 64 Hz export `(80189, 4, 1920)` `float16`.
- `phase5b` (`3fc2831`): Standalone DGX `NVIDIA A100-SXM4-40GB` raw-signal SOTA (`52m10s`, `29,871 MB` VRAM, `bf16`): `SleepPPGNet_Causal_BVP` (`0.2704`, `1,682 ms`), `SleepPPGNet_Causal_BVP_ACC` (`0.3100`, `1,712 ms`), `STFT_UNet_BVP_ACC` (`0.3241`, MCU FAIL).
- `phase6` (`28a5c81`): Subject-level `stats_suite.py` (5,000-rep bootstrap, NI/TOST, Holm-Bonferroni Wilcoxon, Friedman CD=`1.51`, `N=97` sensitivity, equity/OSA battery audit, modality/DSP-node Jaccard), 8 polished Okabe-Ito PNG/PDF figures with non-empty assertions, 8 booktabs `.tex` tables, updated docs.
- Versioned Governance & Snapshot (`v1.0.0`): Added `docs/PROJECT_STATE.md`, `docs/ROADMAP.md`, `docs/rfcs/`, `scripts/freeze_release_snapshot.sh`, and immutable lightweight snapshot at `OUTPUT_DIR/releases/v1.0.0/`.

### Verified Metrics Baseline
- `Full-77` HMM: pooled κ₄=`0.3187` | `static_tier2`: `0.3376` (`80.29 mJ/ep`) | `A10c B=6`: `0.3189` (`51.69 mJ/ep`) | `A11b`: `0.3157` (`55.37 mJ/ep`)
- `pytest tests/`: `43 passed`
- Output bundle: `OUTPUT_DIR/releases/v1.0.0/` (lightweight snapshot, zero heavy caches)
