# Datasheet Provenance Audit (Table 1 Companion)

> **Important Status Notice:** All energy and battery-life numbers currently reported in Phases 3A–4B carry the mandatory stamp:
> `ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER`.
> Actual measured board power via Nordic PPK2 is **`PENDING`** (`scripts/import_ppk2.py` checks `DATA_DIR/hw_traces/`).
> No local PDF datasheet page numbers have been verified inside this workspace; parameters below are categorized strictly by **Datasheet-Class Device Parameter** vs. **Modeling `ASSUMPTION`** vs. **`PENDING` Hardware Measurement**.

---

## 1. Sensor Front-Ends & MCU Device Parameters (`configs/energy.yaml`, `configs/mcu_profiles/*.yaml`)

All numeric values below are configured in YAML as `status: ASSUMPTION` until cross-checked against downloaded vendor PDFs before camera-ready submission.

| Subsystem | Part Class | Sampling Rate | Supply Voltage (`V`) | Active Current / Power | Sleep Power | Current Repo Status |
|---|---|---:|---:|---:|---:|---|
| **ACC** | ADXL362-class | `64.0 Hz` | `2.0 V` | `1.8 µA` (`0.0036 mW`, `0.108 mJ/ep`) | `0.02 µW` | `ASSUMPTION` (verify vs. ADXL362 PDF) |
| **TEMP** | TMP117-class | `1.0 Hz` | `1.8 V` | `3.5 µA` (`0.0063 mW`, `0.189 mJ/ep`) | `0.27 µW` | `ASSUMPTION` (verify vs. TMP117 PDF) |
| **EDA** | AD5940-class | `4.0 Hz` | `2.8 V` | `45.0 µA` (`0.1260 mW`, `3.780 mJ/ep`) | `1.50 µW` | `ASSUMPTION` (verify vs. AD5940 PDF) |
| **PPG AFE** | MAX86141 / MAX30101-class | `64.0 Hz` | `1.8 V` | `0.60 mA` (`1.080 mW`, `32.40 mJ/ep`) | `1.30 µW` | `ASSUMPTION` (verify vs. MAX86141/30101 PDF) |
| **PPG LED** | Optical emitter drive | `64.0 Hz` | — | `1.50 mW` default (`45.0 mJ/ep`; swept `0.1–5.0 mW`) | `0 µW` | `ASSUMPTION` (skin-tone / SNR dependent) |
| **MCU (Primary)** | Nordic nRF52840 (Cortex-M4F, `64 MHz`, `1 MB` Flash, `256 KB` SRAM) | — | `3.0 V` | `3.3 mA` (`9.90 mW`) | `2.0 µA` (`6.0 µW`) | `ASSUMPTION` (verify vs. nRF52840 PS) |
| **MCU (Comparison)** | Ambiq Apollo4-class (Cortex-M4F SPOT, `96 MHz`, `2 MB` Flash, `2752 KB` SRAM) | — | `1.8 V` | `0.9 mA` (`1.62 mW`) | `1.0 µA` (`1.8 µW`) | `ASSUMPTION` (verify vs. Apollo4 DS) |

---

## 2. True Modeling `ASSUMPTION` Parameters

These parameters are architectural / analytical modeling choices rather than single-line IC datasheet constants:

| Parameter | Value Used | Config Location | Rationale / Sensitivity |
|---|---:|---|---|
| `eps_op_pj` (nRF52840 / Apollo4) | `232.0` / `25.3 pJ/op` | `configs/mcu_profiles/*.yaml` | Derived from `active_power_mw * cycles_per_op / clock_hz` (`cycles_per_op = 1.5`). |
| `eps_cmp_pj` (nRF52840 / Apollo4) | `928.0` / `101.25 pJ/split` | `configs/mcu_profiles/*.yaml` | Derived assuming `cycles_per_tree_cmp = 6.0` cycles per quantized GBDT branch/compare. |
| Usable Battery Capacity | `150 mAh @ 3.7 V` (`555 mWh = 1,998 J`) | `configs/energy.yaml` | Representative wearable LiPo cell; ignores aging, temperature derating, and charge-cutoff reserve. |
| PPG Cold-Start Warm-up (`T_warm`) | `15.0 s` (`E_warmup = 38.70 mJ`) | `configs/cascade.yaml` | Conservative LED+AFE settling window charged on every `0/1 -> 2` cold transition. |
| Platform Overhead Floors | `+0 / +50 / +100 µW` | `configs/cascade.yaml` | Models unmodeled BLE advertising, PMIC loss, RTC, flash logging, and quiescent PCB rails. |
| Extra Rail Leakage | `0.002 mW` (`2 µW`) | `configs/energy.yaml` | Passive LDO quiescent + PCB leakage floor at `3.0 V`. |
| Shared DSP Op Counts (13 nodes) | `2,200 – 260,000 ops/ep` | `configs/energy.yaml` | Analytical estimates per 30 s epoch; Monte Carlo perturbed by `±50%` in Phase 3A. |
| Marginal Feature Ops Scale | `0.35` | `configs/energy.yaml` | Fraction of `FeatureSpec.mcu_cycles_est` attributed to marginal per-feature extraction after shared DSP. |
| RTOS/BLE Static SRAM & Base FW Flash | `64 KB` SRAM / `256 KB` Flash (nRF52840) | `configs/mcu_profiles/nrf52840.yaml` | Hard budget reservations for BLE SoftDevice + RTOS + DSP runtime. |

---

## 3. `PENDING` Hardware Verification Items

| Item | Status | Verification Path |
|---|---|---|
| Nordic PPK2 rail current traces (idle, T0, T1, T2 warmup, T2 steady, SQI abort) | **`PENDING`** | Place CSV captures in `DATA_DIR/hw_traces/` and run `scripts/import_ppk2.py`. |
| Actual Cortex-M4F cycle counts (`DWT->CYCCNT`) for 13 DSP nodes | **`PENDING`** | Benchmark on physical nRF52840 DK firmware build. |
| Compiled pure-C model `.text`/`.rodata`/`.bss`/`.data` bytes | **Measured by `c_export`** | See `OUTPUT_DIR/cascade/mcu_c_export_footprint.json` (compiled via `arm-none-eabi-gcc -O3 -mcpu=cortex-m4 -mthumb -c`). |
