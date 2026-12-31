# Nordic PPK2 Physical Bench Measurement Protocol (`v2.4`)

> **Status:** Harness is compile-ready (`arm-none-eabi-gcc` Cortex-M4F). Physical bench traces are **`PPK2 PENDING`** until CSV captures are placed in `DATA_DIR/hw_traces/*.csv`.

## 1. Hardware Wiring
- **DUT:** Nordic nRF52840-DK (cut solder bridge `SB40` to isolate MCU rail) + optional external PPG AFE breakout (`MAX86141`/`MAX30101`).
- **PPK2 Source Meter Mode:** Supply `VDD = 3.0 V` into `nRF_VDD` external supply pin; connect `GND`.
- **PPK2 Logic Inputs (100 kHz sampling):**
  - `D0` ← `P0.11` (`PIN_MODE_BIT0`)
  - `D1` ← `P0.12` (`PIN_MODE_BIT1`)
  - `D2` ← `P0.13` (`PIN_INFER_ACTIVE`: HIGH during active inference)

## 2. Capture Modes (`(D1, D0)`)
| Mode | `(D1, D0)` | Description |
|---|---|---|
| `MODE_ALL_ON` | `(0, 0)` | Static Tier 0 + Tier 2 every 30 s epoch |
| `MODE_STATIC_SELECTED` | `(0, 1)` | Static Tier 0 (ACC-only) baseline |
| `MODE_V21_DYNAMIC` | `(1, 0)` | `v2.1.0` 2-tier dynamic cascade (`D_min=40, min_off=10`, causal HMM) |

## 3. Capture & Export Procedure
1. Record **3 repeated runs** per mode (minimum 100 epochs per run) at `100 kHz` in nRF Connect Power Profiler.
2. Export CSV files with columns:
   `timestamp_ms,current_ua,voltage_v,marker`
   where `marker` is one of: `idle`, `tier0`, `tier2_warmup`, `tier2_steady`, `tier2_sqi_abort`, `ble_tx` (plus optional `mode` column).
3. Save CSVs to `DATA_DIR/hw_traces/<mode>_run<1..3>.csv`.
4. Read Cortex-M4F `DWT->CYCCNT` structs (`g_stats_all_on`, `g_stats_static`, `g_stats_dynamic`) over SWD/GDB for measured mean & worst-case cycles.
5. Run ingestion:
   ```bash
   python3 -u scripts/import_ppk2.py
   ```
   When CSVs exist, `import_ppk2.py` computes per-component + full-night measured `mJ` (mean ± SD across repeats) and emits `OUTPUT_DIR/hw_sweep/ppk2_measured_summary.json`, automatically flagging analytical estimates as superseded by measured traces. If absent, it transparently reports `PPK2 PENDING`.
