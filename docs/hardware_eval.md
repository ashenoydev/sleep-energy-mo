# Hardware Evaluation (`v1.0.0`)

> **Status:** Pure-C Cortex-M4F compilation footprint is **measured** (`arm-none-eabi-gcc -Os -mcpu=cortex-m4`). Bench rail current measurements (Nordic PPK2) and on-device `DWT->CYCCNT` cycle counts are **`PENDING`**.

## 1. ARM Cortex-M4F Export Progression (`c_export`, Fold 0)
- `naive_unrolled_fp64`: **`4,369,304 B`** Flash (nRF52840 FAIL / Apollo4 FAIL)
- `soa_fp32`: **`814,896 B`** Flash (`5.36x` reduction), `0 B` static SRAM (nRF52840 `103.6%` avail FAIL / Apollo4 PASS)
- **`soa_int16`**: **`532,736 B`** Flash (`8.20x` reduction), `0 B` static SRAM, `100.0%` prediction match (`dK=0.0`) — **nRF52840 `67.7%` avail (PASS), Apollo4 `25.4%` avail (PASS)**

## 2. Compute Profiles Used for Training & Inference
- **Local Workstation (Phase 5A)**: Intel i7-12700 + `NVIDIA RTX 4070 SUPER` (12 GB), `177.2 MB` peak VRAM, `141.4s` total (`Causal1DTCN` + `CNNBiGRU`).
- **DGX Compute Node (Phase 5B)**: `NVIDIA A100-SXM4-40GB` (40 GB, `bf16` AMP), `29,870.95 MB` peak VRAM, `3,129.87s` (`52m10s`) total (`SleepPPGNet_Causal_BVP`, `SleepPPGNet_Causal_BVP_ACC`, `STFT_UNet_BVP_ACC`). Note: `metrics_dgx.json` omitted the exact GPU string; recorded here from verified run metadata.

## 3. Target MCU Memory-Fit vs. Latency Budget (`<=500 ms`)
- `soa_int16` (Tier 2): nRF52840 PASS (`67.7%` Fl), Apollo4 PASS (`25.4%` Fl), Latency PASS (`~18.7 ms` analytical).
- `Causal1DTCN` (INT8): nRF52840 PASS (`47.8%/60.3%`), Apollo4 PASS, Latency PASS (`29.7 ms`).
- `CNNBiGRU` (INT8, whole-night): nRF52840 **FAIL** (SRAM `140.1%`), Apollo4 PASS.
- `SleepPPGNet_Causal_BVP` / `BVP_ACC` (INT8): nRF52840 Flash tight PASS (`98.3%`), **Latency FAIL** (`1,682 / 1,712 ms > 500 ms` budget, though `<30 s` epoch).
- `STFT_UNet_BVP_ACC` (INT8, whole-night): nRF52840 **FAIL** (`118.7%` Fl / `1,484.4%` SRAM), Apollo4 **FAIL** (`375.0%` SRAM).

## 4. `PENDING` Bench Measurements
- Nordic PPK2 rail traces (`idle`, `T0`, `T1`, `T2 warmup`, `T2 steady`, `SQI abort`): place in `DATA_DIR/hw_traces/` and run `scripts/import_ppk2.py`.
