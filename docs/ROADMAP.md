# SleepEnergyMO — Multi-Version Roadmap

This project uses **Semantic Versioning** instead of open-ended flat phase numbers (`Phase 9, 10, …, 22`). Historical `phase0`–`phase6` git tags are preserved as legacy milestones inside **`v1.0.0`**.

## Release Lifecycle

| Version | Milestone | Scope & Acceptance Criteria |
|---|---|---|
| **`v1.0.0`** | **Part 1 — DREAMT Core (Frozen)** | Complete DREAMT v2.2.0 (`N=100`, `80,189` ep) pipeline, MOFS, causal cascade, Cortex-M4F `soa_int16` export (`532.7 KB`), local + DGX A100 DL baselines, 5,000-rep subject stats engine, 8 PNG/PDF figures, 8 `.tex` tables, immutable snapshot in `OUTPUT_DIR/releases/v1.0.0/`. |
| **`v1.x`** | **Reviewer-Driven DREAMT Refinements** | Scoped improvements (`v1.1.0`, `v1.2.0`, …), each backed by an approved RFC in `docs/rfcs/`. Examples: Prop-2 paired `A11d` column export, buffer-fill warm-start mitigation, verified Table 5 DOIs/BibTeX, extra baselines. Must report before-vs-after metric diff against frozen `v1.0.0` in `CHANGELOG.md`. |
| **`v2.0.0`** | **Part 2 — MESA External Validation & Artifact Freeze** | MESA PSG cohort audit (`mesa_audit`), harmonized causal feature extraction (`mesa_extract`), locked zero-shot `A11b` vs. `A10c` & internal replication (`mesa_eval`), refreshed Fig 7/8 & Table 3 replacing `PENDING` cells, and reproducible Python 3.12 Docker artifact. |
| **`v2.x`** | **Rebuttal & Camera-Ready** | Benchtop Nordic PPK2 power traces (`scripts/import_ppk2.py`), reviewer rebuttal ablations, final camera-ready LaTeX polishing. |

## Git Branching & Tagging Convention
- **`main`**: Always clean, reproducible, and passing `pytest tests/`.
- **Experimental / RFC Refinements (`v1.x`)**: Branch as `exp/v1.x-<slug>` (e.g., `exp/v1.1-prop2-a11d-export`). Merge to `main` only after passing `pytest tests/`, verifying non-regression vs. `v1.0.0`, and logging the delta in `CHANGELOG.md`.
- **Part 2 Features (`v2.0.0`)**: Branch as `feat/v2.0-<slug>` (e.g., `feat/v2.0-mesa-audit`).
- **Release Tags**: Annotated semantic tags (`v1.0.0`, `v1.1.0`, `v2.0.0`). Never delete or rewrite legacy `phase0`–`phase6` tags.
- **Snapshots**: Freeze lightweight artifacts for every tagged release via:
  ```bash
  bash scripts/freeze_release_snapshot.sh <VERSION>
  ```
