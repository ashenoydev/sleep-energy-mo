# Related Work & Positioning Log (`v3.4`)

> **Target Venue Framing:** **`IEEE JBHI` / `AHLI CHIL (PMLR)`** (never `ACM CHIL`).
> **Reporting Standards:** **`STROBE` observational participant-flow** + **`TRIPOD+AI`** (never RCT-oriented `CONSORT`).
> **Zero-Fabrication Notice:** Every DOI listed below was verified against CrossRef/publisher/PubMed/DBLP/PMLR search results on `2027-01-01`. Entries not yet confirmed directly from their primary publisher landing page remain explicitly tagged `[VERIFY_DOI_BEFORE_SUBMIT]`.

## Literature Search Scope
1. **Wrist-worn multimodal sleep staging:** DREAMT benchmark family (Wang et al.), Silva et al. (*Sleep Medicine* 2024), WatchSleepNet (*AHLI CHIL 2025, PMLR Vol. 287*).
2. **End-to-end raw-signal / spectrogram deep learning:** SleepPPG-Net (*IEEE JBHI* 2023), InsightSleepNet (*BMC MIDM* 2024), STFT-UNet and BiGRU-MultiScale-ResNet offline references.
3. **Energy-aware / multi-objective feature selection:** CAFS (*IEEE TBME* 2022) and Peretti et al. (*iWOAR* 2024, wrist-worn **HAR** feature-selection energy efficiency — NOT sleep staging) vs. shared-cost 13-node DAG energy accounting (`SleepEnergyMO`).
4. **Adaptive PPG hardware & MCU-class online staging:** VPG-based adaptive windowing PPG sensor IC (*IEEE TBCAS* 2026), MorpheusNet (*IEEE SMC* 2023, online embedded staging), ARM Cortex-M4F 2-tier deployment.

## Positioning Matrix (Mirrors Table 5)
| Work / Family | Wrist Multimodal | Shared-Cost DAG | Night-Level Obj. | Causal Gating | MCU Feasible | External Cohort |
|---|---|---|---|---|---|---|
| **CAFS** (Momeni et al., *IEEE TBME* 2022) | Yes (stress) | No (additive) | No | No | Partial | No |
| **MorpheusNet** (*IEEE SMC* 2023) | No (EEG/EOG) | No | No | No | Yes (online MCU) | Yes |
| **SleepPPG-Net** (Kotzen et al., *IEEE JBHI* 2023) | No (PPG) | No | No | No | Latency FAIL (`>500 ms`) | Yes (MESA) |
| **InsightSleepNet** (*BMC MIDM* 2024) | No (PPG) | No | No | No | Not reported | Yes |
| **Silva et al.** (*Sleep Medicine* 2024) | Yes (ACC+PPG) | No | No | No | Lightweight RNN | Yes |
| **Peretti et al.** (*iWOAR* 2024, HAR FS) | Yes (HAR) | No | No | No | Energy-aware FS | No |
| **WatchSleepNet** (Wang et al., *AHLI CHIL 2025, PMLR 287*) | Yes (IBI transfer) | No | No | No | Not reported | Yes |
| **VPG Adaptive PPG IC** (Choi et al., *IEEE TBCAS* 2026) | No (PPG IC) | No | No | Adaptive windowing | Yes (`10.42 uW/ch` IC) | BIDMC |
| **DREAMT Benchmark** (Wang et al., PhysioNet `v2.2.0`) | Yes | No | No | No | Not reported | No |
| **SleepEnergyMO (Ours, `v3.4`)** | **Yes** | **Yes (13 nodes)** | **Yes ($f_2$)** | **Yes (`0 s`, SQI dwell)** | **Yes (`355.8 KB` Fl / `31.5 KB` RAM)** | **`PENDING (v4.1/v4.2 MESA)`** |

## Verified Citations
1. **CAFS** — Momeni, N., Arza Valdés, A., Rodrigues, J., Sandi, C., & Atienza, D. (2022). *CAFS: Cost-Aware Features Selection Method for Multimodal Stress Monitoring on Wearable Devices.* **IEEE Transactions on Biomedical Engineering**, 69(3), 1072–1084. DOI: `10.1109/TBME.2021.3113593`.
2. **Sleep Medicine 2024** — Silva, F. B., Uribe, L. F. S., Cepeda, F. X., et al. (2024). *Sleep staging algorithm based on smartwatch sensors for healthy and sleep apnea populations.* **Sleep Medicine**, 119, 535–548. DOI: `10.1016/j.sleep.2024.05.033`.
3. **SleepPPG-Net** — Kotzen, K., et al. (2023). *SleepPPG-Net: A Deep Learning Algorithm for Robust Sleep Staging From Continuous Photoplethysmography.* **IEEE Journal of Biomedical and Health Informatics**. DOI: `10.1109/JBHI.2022.3225363`.
4. **InsightSleepNet** — (2024). *InsightSleepNet: the interpretable and uncertainty-aware deep learning network for sleep staging using continuous photoplethysmography.* **BMC Medical Informatics and Decision Making**. DOI: `10.1186/s12911-024-02437-y`.
5. **MorpheusNet** — (2023). *MorpheusNet: Resource Efficient Sleep Stage Classifier for Embedded On-Line Systems.* **IEEE SMC 2023**. DOI: `10.1109/SMC53992.2023.10394274` (arXiv: `10.48550/arXiv.2401.10284`).
6. **Peretti et al. (HAR, NOT sleep staging)** — Peretti, S., Contoli, C., & Lattanzi, E. (2024). *An Experimental Study on the Energy Efficiency of Feature Selection for Human Activity Recognition with Wrist-worn Devices.* **iWOAR 2024**. DOI: `10.1007/978-3-031-80856-2_3`.
7. **WatchSleepNet** — Wang, W. K., Chen, B., Yang, J., Jeong, H., Hershkovich, L., Islam, S. M. M., Liu, M., Roghanizad, A. R., Shandhi, M. M. H., Spector, A. R., & Dunn, J. (2025). *WatchSleepNet: A Novel Model and Pretraining Approach for Advancing Sleep Staging with Smartwatches.* **Conference on Health, Inference, and Learning (AHLI CHIL 2025)**, **PMLR** Vol. 287, pp. 145–165.
8. **VPG Adaptive PPG IC** — Choi, K.-J., Kim, B., & Sim, J.-Y. (2026). *A VPG-Based Adaptive Windowing PPG Sensor IC for Low-Power Wearable Monitoring.* **IEEE Transactions on Biomedical Circuits and Systems**, 20(6), 911–927. DOI: `10.1109/TBCAS.2026.3707974`.

## Remaining `[VERIFY_DOI_BEFORE_SUBMIT]` Checklist
- [ ] **DREAMT Benchmark `v2.2.0`** (Wang, K., Yang, J., Shetty, A., & Dunn, J., PhysioNet) — confirm exact `v2.2.0` dataset DOI directly from `physionet.org` landing page (search returned conflicting version strings `10.13026/3f7y-2d80` vs. `10.13026/dztc-dv77`; `v2.1.0` is `10.13026/7r9r-7r24`).
- [ ] Confirm full author lists & page numbers for **SleepPPG-Net**, **InsightSleepNet**, and **MorpheusNet** from camera-ready publisher PDFs before final BibTeX export.
