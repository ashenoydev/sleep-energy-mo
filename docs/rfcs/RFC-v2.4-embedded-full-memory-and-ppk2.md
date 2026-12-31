# RFC-v2.4: 2-Tier Cortex-M4F Full Runtime SRAM, Causal PPG Rate Sweep, and Nordic PPK2 Harness

## 1. Header Metadata
- **RFC ID:** `RFC-v2.4`
- **Version:** `v2.4`
- **Parent Major Rollup:** [`docs/releases/v2.md`](../releases/v2.md)
- **Status:** `PROPOSED`
- **Git Tag / Branch:** `branch: feat/v2.4-mcu-sram-ppg-rate` (planned)
- **Date:** `2026-12-31`

## 2. Motivation & Scope
- **Problem Addressed:** `v1.4` measured **static Fold-0 Flash footprint** (`532.7 KB` INT16, `0 B` static SRAM) for `static_tier2` alone. Real deployment on `nRF52840` / `Apollo4` requires full **2-tier runtime SRAM** (`-fstack-usage` + ring buffers + DSP scratch + worst-case latency), a **causal `64/32/25 Hz` PPG sampling-rate sweep**, and readiness for physical **Nordic PPK2** rail current measurements.
- **Explicit Non-Goals:** Do not claim measured board power until actual `DATA_DIR/hw_traces/` captures are ingested via `scripts/import_ppk2.py`. MESA untouched.

## 3. Methods & Technical Specification
- **Full 2-Tier C99 Export & Runtime Memory Audit (`arm-none-eabi-gcc -Os -mcpu=cortex-m4 -fstack-usage`):** Account for Tier-0 ACC + Tier-2 Optical SoA INT16 tables, call-stack worst-case bytes, 5-min IBI & 60 s short-PPG ring buffers, and DSP scratch buffers.
- **Causal PPG Rate Sweep:** Evaluate `64 Hz`, `32 Hz`, and `25 Hz` causal downsampling for energy-vs-κ₄ Pareto impact.
- **Nordic PPK2 Harness (`scripts/import_ppk2.py`):** Capture/ingest `idle`, `T0`, `T2 warmup`, `T2 steady`, and `SQI abort` rails + `+0/+50/+100 µW` platform floor validation.

## 4. What Changed
- *Planned:* Extended `src/energy/c_export.py`, 2-tier stack/SRAM reports, PPG rate-sweep script/tests, updated `docs/hardware_eval.md` and `docs/datasheet_provenance_audit.md`.

## 5. Why (Design Rationale & Alternatives Rejected)
- **Why full runtime SRAM over static model bytes:** Reviewers routinely reject embedded papers that omit ring buffers, DSP scratchpads, and stack frames from SRAM budgets.

## 6. Errors, Bugs & Pitfalls Caught and Corrected
*No functional bugs yet (`PROPOSED`).*

## 7. Verified Quantitative Results & Delta vs. Prior Version
| Metric | `v1.4` Ref (`static_tier2` only) | `v2.4` Full 2-Tier Runtime | Delta | Source Artifact |
|---|---:|---:|---:|---|
| Flash (`soa_int16`) | `532,736 B` (`67.7%` nRF) | `PENDING` | `PENDING` | `docs/hardware_eval.md` |
| Static + Stack + Ring SRAM | `0 B` static only | `PENDING` | `PENDING` | `docs/hardware_eval.md` |
| PPG Rate Sweep (`64/32/25 Hz`) | `64 Hz` only | `PENDING` | `PENDING` | `PENDING` |
| PPK2 Measured Power | `PENDING` (`ASSUMPTION`) | `PENDING` | `PENDING` | `DATA_DIR/hw_traces/` |

## 8. Honest Limitations, Negative Results & Handoff
- **Pending Hardware:** Keep `ASSUMPTION` / `PENDING` stamps until physical benchtop traces exist.
- **Handoff to `v2.5`:** Verified 2-tier MCU footprint, PPG rate trade-offs, and energy provenance feed the Version 2 Freeze.
