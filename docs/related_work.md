# Related Work & Positioning Log

> **Zero-Fabrication Notice:** No unverified BibTeX keys, DOIs, or citation claims are inserted here. Bibliographic details marked `TODO` must be verified against primary PDFs/DOIs before camera-ready submission.

## Literature Search Scope
1. Wrist-worn multimodal sleep staging (PPG + ACC + EDA/TEMP; e.g., DREAMT benchmark family — `TODO` verify exact citation/DOI).
2. End-to-end raw-signal / spectrogram deep learning for sleep staging (e.g., SleepPPG-Net, STFT-UNet families — `TODO` verify exact citations/DOIs).
3. Multi-objective feature selection for wearable sensing (static additive vs. shared-cost DAG energy accounting — `TODO` verify exact citations/DOIs).
4. Dynamic sensor gating / early-exit / calibrated uncertainty cascades on microcontrollers (`TODO` verify exact citations/DOIs).

## Positioning Matrix (Mirrors Table 5)
| Work / Family | Wrist Multimodal | Shared-Cost DAG | Night-Level Obj. | Causal Gating | MCU Feasible | Locked External Cohort |
|---|---|---|---|---|---|---|
| DREAMT Benchmark (`TODO`) | Yes | No | No | No | `TODO` | No |
| SleepPPG-Net (`TODO`) | No (PPG) | No | No | No | Latency FAIL (>500 ms) | `TODO` |
| STFT-UNet Spectrogram (`TODO`) | Yes | No | No | No (offline) | No (SRAM FAIL) | `TODO` |
| Static MOFS / Additive (`TODO`) | Yes | No | `TODO` | No | Partial | `TODO` |
| **SleepEnergyMO (Ours)** | **Yes** | **Yes (13 nodes)** | **Yes ($f_2$)** | **Yes (0 s)** | **Yes (532.7 KB)** | **`PENDING (MESA)`** |
