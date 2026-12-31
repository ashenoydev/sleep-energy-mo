# Hardware Evaluation (`v2.4.0`)

> **Status:** Pure-C Cortex-M4F compilation footprint, `-fstack-usage` stack depth, full runtime SRAM, and worst-case latency are **measured/verified** (`arm-none-eabi-gcc 14.2.1 -Os -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard -fstack-usage -Werror`). Physical Nordic PPK2 rail traces and on-device `DWT->CYCCNT` cycle counts remain **`PPK2 PENDING`**. All power/battery figures are **`ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`**.

## 1. ARM Cortex-M4F Export Progression (Fold 0)
- `v1.4 naive_unrolled_fp64` (3-tier): **`4,369,304 B`** Flash (nRF52840 FAIL / Apollo4 FAIL)
- `v1.4 soa_fp32` (3-tier): **`814,896 B`** Flash (`5.36x` reduction), `0 B` static SRAM (nRF52840 `103.6%` avail FAIL / Apollo4 PASS)
- `v1.4 soa_int16` (3-tier): **`532,736 B`** Flash (`8.20x` reduction), `0 B` static SRAM (nRF52840 `67.7%` avail PASS / Apollo4 `25.4%` avail PASS)
- **`v2.4 soa_int16` (2-tier `Tier 0 + Tier 2 + D_min=40/off=10 + HMM`, NO Tier 1)**: **`355,876 B`** Flash (`1,772 B` `.text` + `354,104 B` `.rodata`, **`-176,860 B` / `-33.2%`** vs. `v1.4` 3-tier), **`100.0%` match (`dK=0.0`)** — **nRF52840 `45.25%` avail (PASS), Apollo4 `20.11%` avail (PASS)**.
  - Quantized ECE (`n=500` Fold-0 w/ NaNs): `tier0` `0.07676 → 0.07146` (`ΔECE=0.00530`, `mean_diff=0.00110`, `max_diff=0.11929`); `tier2` `0.08409 → 0.08533` (`ΔECE=0.00123`, `mean_diff=0.00117`, `max_diff=0.17821`).

## 2. Complete 2-Tier Runtime SRAM Breakdown (`v2.4.0`)
| Component | Bytes | Notes |
|---|---:|---|
| Static `.data` + `.bss` | `0` | `arm-none-eabi-size` |
| Call Stack (`*.su` worst call chain) | `236` | `cascade_2tier_step (96) + max(T0/T2 chain 140)` |
| Streaming Ring Buffers | `22,784` | `30s 64Hz ACC int16 (11,520) + BVP fp32 (7,680) + 5m IBI (2,560) + Welch 4Hz (1,024)` |
| Feature & DSP Scratchpad | `8,522` | `feature vecs + int16 (266) + 2048-pt rfft fp32 (8,192) + SOS state (64)` |
| Cascade / HMM State | `32` | `cascade_2tier_state_t` |
| **TOTAL Runtime SRAM** | **`31,574` (`30.83 KB`)** | **nRF52840 `256 KB`: `12.04%` PASS** / **Apollo4 `1 MB`: `3.01%` PASS** (`1.12%` of `2,752 KB`) |

## 3. Mean & Worst-Case Per-Epoch Inference Latency (`≤500 ms` Budget)
- **nRF52840 (`64 MHz`):** `tier0_only` `3.58 / 3.91 ms` | `tier2_active` `13.76 / 14.07 ms` | **both-tiers worst-case `14.96 ms` (PASS)**
- **Apollo4 (`96 MHz`):** `tier0_only` `2.40 / 2.61 ms` | `tier2_active` `9.18 / 9.39 ms` | **both-tiers worst-case `9.98 ms` (PASS)**

## 4. Causal PPG Rate Sweep (`64/32/25 Hz`, `N=100`, `80,189` Epochs)
| Rate | SQI Pass | Pooled κ₄ | MF1 | `A11b_v2_dwell` mJ/ep | `150 mAh` Watch (`+0/+50/+100 µW`, 8h) | `50 mAh` Ring (`+0/+50/+100 µW`, 8h) |
|---:|---:|---:|---:|---:|---|---|
| `64 Hz` | `99.23%` | `0.31169` | `0.40020` | `52.944` | `39.31 / 38.23 / 37.20` nights | `13.10 / 12.74 / 12.40` nights |
| `32 Hz` | `99.23%` | `0.31206` | `0.39806` | `30.536` | `68.16 / 64.97 / 62.06` nights | `22.72 / 21.66 / 20.69` nights |
| `25 Hz` | `99.26%` | `0.31224` | `0.39963` | `25.634` | `81.19 / 76.70 / 72.68` nights | `27.06 / 25.57 / 24.23` nights |

## 5. Compute Profiles & DL Memory-Fit (`v1.5`/`v2.3`)
- **Local Workstation (`v1.5`)**: i7-12700 + `RTX 4070 SUPER` (`177.2 MB` VRAM, `141.4 s`).
- **DGX Node (`v1.5`/`v2.3`)**: `NVIDIA A100-SXM4-40GB` (`29,870 MB` VRAM, `3,129.87 s` / `3,270.82 s`).
- **DL MCU Fit:** `SleepPPGNet` (`v2.3` non-causal `98.63%` nRF SRAM PASS / **Lat FAIL `1,712 ms`**); `STFT_UNet` (**Mem FAIL** / Lat PASS `464 ms`).

## 6. `PPK2 PENDING` Bench Harness
- Compile-ready bare-metal harness: `firmware/nrf52840_bench/{main_bench.c,Makefile,README_PPK2_PROTOCOL.md}` (`P0.11–P0.13` GPIO markers + `DWT->CYCCNT` cycle stats).
- Place repeated PPK2 CSV traces in `DATA_DIR/hw_traces/*.csv` and run `python3 -u scripts/import_ppk2.py` to auto-swap analytical numbers with measured mean±SD values.
