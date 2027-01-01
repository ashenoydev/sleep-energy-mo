# Related Work & Positioning Log (`v2.5`)

> **Target Title Framing:** *"Energy-Aware Causal Sensor Scheduling and Shared-Cost Feature Selection for Wearable Sleep Staging"* (IEEE JBHI / IEEE TBME / AHLI CHIL (PMLR) / ACM IMWUT).
>
> **Zero-Fabrication Notice:** No unverified DOIs, volume/page numbers, or citation metrics are inserted here. All unverified 2025/2026 DOI and bibliographic metadata are isolated in the single `[VERIFY_DOI_BEFORE_SUBMIT]` checklist below.

## Literature Search Scope
1. **Wrist-worn multimodal sleep staging:** DREAMT benchmark family (Wang et al.), WatchSleepNet (CHIL 2025), Peretti et al. (iWOAR 2024).
2. **End-to-end raw-signal / spectrogram deep learning:** SleepPPG-Net (JBHI 2023), InsightSleepNet (BMC 2024), STFT-UNet spectrogram baselines.
3. **Energy-aware / multi-objective feature selection:** CAFS (TBME 2022) and additive-cost static MOFS vs. shared-cost DAG energy accounting (`SleepEnergyMO`).
4. **Dynamic sensor gating / calibrated cascades on microcontrollers:** Entropy+SQI dwell-locked gating, time-of-night block scheduling, ARM Cortex-M4F deployment.

## Positioning Matrix (Mirrors Table 5)
| Work / Family | Wrist Multimodal | Shared-Cost DAG | Night-Level Obj. | Causal Gating | MCU Feasible | Locked External Cohort |
|---|---|---|---|---|---|---|
| DREAMT Benchmark (Wang et al.) | Yes | No | No | No | Not reported | No |
| CAFS (TBME 2022) | Yes | No (additive) | No | No | Partial | `[VERIFY_DOI]` |
| SleepPPG-Net (JBHI 2023) | No (PPG) | No | No | No | Latency FAIL (`>500 ms`) | Yes (MESA) |
| InsightSleepNet (BMC 2024) | No (PPG) | No | No | No | Not reported | `[VERIFY_DOI]` |
| Peretti et al. (iWOAR 2024) | Yes | No | No | No | Not reported | `[VERIFY_DOI]` |
| WatchSleepNet (CHIL 2025) | Yes | No | No | No | Not reported | `[VERIFY_DOI]` |
| **SleepEnergyMO (Ours, `v2.5`)** | **Yes** | **Yes (13 nodes)** | **Yes ($f_2$)** | **Yes (`0 s`, dwell)** | **Yes (`355.9 KB` Fl / `31.6 KB` RAM)** | **`PENDING (v4.1/v4.2 MESA)`** |

## `[VERIFY_DOI_BEFORE_SUBMIT]` Checklist
Verify exact authors, venue, volume/issue, page range, and DOI from primary publisher PDFs/CrossRef before camera-ready submission:
- [ ] **DREAMT Benchmark** (Wang et al., 2024/2025) — verify exact PhysioNet / venue DOI and version (`v2.2.0`).
- [ ] **CAFS** (IEEE Transactions on Biomedical Engineering, 2022) — verify exact author list, volume/pages, and DOI.
- [ ] **SleepPPG-Net** (Kotzen et al., IEEE JBHI, 2023) — verify exact volume/pages and DOI.
- [ ] **InsightSleepNet** (BMC, 2024) — verify exact authors, article number, and DOI.
- [ ] **Peretti et al.** (iWOAR, 2024) — verify exact paper title, pages, and DOI.
- [ ] **WatchSleepNet** (AHLI CHIL (PMLR), 2025) — verify exact authors, proceedings pages, and DOI.
- [ ] **Any 2025/2026 wearable PPG / sleep-staging or MCU-cascade references** added during camera-ready drafting.
