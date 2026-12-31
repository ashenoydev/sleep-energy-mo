#!/usr/bin/env python3
"""Nordic PPK2 hardware power trace importer & report auto-swap (`v2.4`).

Expected CSV schema under `DATA_DIR/hw_traces/<run_id>.csv`:
- `timestamp_ms` (float64): monotonic millisecond timestamp from PPK2 capture
- `current_ua`   (float64): measured supply rail current in microamps (uA)
- `voltage_v`    (float64): regulated supply voltage in volts (V)
- `marker`       (str, optional): state tag in {"idle", "tier0", "tier1", "tier2_warmup",
                                  "tier2_steady", "tier2_sqi_abort", "ble_tx"}
- `mode`         (str, optional): mode tag (e.g., "all_on", "static_selected", "v21_dynamic")

When traces exist, computes per-component and full-night (8 h = 960 epochs) measured energy
(mJ/epoch and J/night) with mean ± SD across repeated runs, and emits
`OUTPUT_DIR/hw_sweep/ppk2_measured_summary.json`. Until real bench captures are placed in
`DATA_DIR/hw_traces/`, transparently reports `PPK2 PENDING` and never fabricates values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.paths import load_paths

REQUIRED_COLUMNS = ("timestamp_ms", "current_ua", "voltage_v")
OPTIONAL_COLUMNS = ("marker", "mode")
VALID_MARKERS = (
    "idle",
    "tier0",
    "tier1",
    "tier2_warmup",
    "tier2_steady",
    "tier2_sqi_abort",
    "ble_tx",
)
EPOCHS_PER_NIGHT = 960.0  # 8 h @ 30 s/epoch


def parse_ppk2_csv(csv_path: Path) -> dict[str, Any]:
    """Integrate a single PPK2 CSV trace into power (mW) and energy (mJ) by marker."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path.name}: missing required columns {missing}")

    ts_ms = pd.to_numeric(df["timestamp_ms"], errors="coerce").to_numpy(dtype=np.float64)
    i_ua = pd.to_numeric(df["current_ua"], errors="coerce").to_numpy(dtype=np.float64)
    v_v = pd.to_numeric(df["voltage_v"], errors="coerce").to_numpy(dtype=np.float64)

    valid = np.isfinite(ts_ms) & np.isfinite(i_ua) & np.isfinite(v_v)
    df = df.loc[valid].copy().reset_index(drop=True)
    if len(df) < 2:
        raise ValueError(f"{csv_path.name}: need >= 2 valid rows")

    ts_ms = df["timestamp_ms"].to_numpy(dtype=np.float64)
    order = np.argsort(ts_ms)
    df = df.iloc[order].reset_index(drop=True)
    ts_ms = df["timestamp_ms"].to_numpy(dtype=np.float64)
    dt_s = np.diff(ts_ms) / 1000.0
    dt_s = np.maximum(dt_s, 0.0)

    # Instantaneous power in mW = V * (uA / 1000)
    p_mw = df["voltage_v"].to_numpy(dtype=np.float64) * (df["current_ua"].to_numpy(dtype=np.float64) / 1000.0)
    # Trapezoidal segment energy in mJ = 0.5 * (p_i + p_{i+1}) * dt_s
    seg_mj = 0.5 * (p_mw[:-1] + p_mw[1:]) * dt_s
    total_dur_s = float(np.sum(dt_s))
    total_mj = float(np.sum(seg_mj))
    mean_mw = (total_mj / total_dur_s) if total_dur_s > 0 else 0.0
    mj_per_epoch = mean_mw * 30.0
    j_per_night = (mj_per_epoch * EPOCHS_PER_NIGHT) / 1000.0

    by_marker: dict[str, dict[str, float]] = {}
    if "marker" in df.columns:
        markers = df["marker"].astype(str).to_numpy()[:-1]
        for mk in sorted(set(markers)):
            m = markers == mk
            dur_m = float(np.sum(dt_s[m]))
            e_m = float(np.sum(seg_mj[m]))
            by_marker[mk] = {
                "duration_s": round(dur_m, 6),
                "energy_mj": round(e_m, 6),
                "mean_power_mw": round((e_m / dur_m) if dur_m > 0 else 0.0, 6),
                "energy_mj_per_30s_epoch": round(((e_m / dur_m) * 30.0) if dur_m > 0 else 0.0, 6),
            }

    mode_val = str(df["mode"].iloc[0]) if "mode" in df.columns and len(df) > 0 else csv_path.stem
    return {
        "file": csv_path.name,
        "mode": mode_val,
        "n_samples": int(len(df)),
        "duration_s": round(total_dur_s, 6),
        "total_energy_mj": round(total_mj, 6),
        "mean_power_mw": round(mean_mw, 6),
        "energy_mj_per_30s_epoch": round(mj_per_epoch, 6),
        "full_night_j": round(j_per_night, 4),
        "by_marker": by_marker,
    }


def aggregate_ppk2_traces(csv_files: Sequence[Path]) -> dict[str, Any]:
    """Parse multiple PPK2 CSVs and aggregate repeated-run mean ± SD per mode & marker."""
    runs = [parse_ppk2_csv(Path(p)) for p in csv_files]
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_mode.setdefault(r["mode"], []).append(r)

    mode_summary: dict[str, Any] = {}
    for mode, m_runs in by_mode.items():
        eps = np.array([r["energy_mj_per_30s_epoch"] for r in m_runs], dtype=np.float64)
        nights = np.array([r["full_night_j"] for r in m_runs], dtype=np.float64)
        powers = np.array([r["mean_power_mw"] for r in m_runs], dtype=np.float64)
        ddof = 1 if len(m_runs) > 1 else 0

        marker_keys = sorted({mk for r in m_runs for mk in r["by_marker"].keys()})
        marker_agg: dict[str, Any] = {}
        for mk in marker_keys:
            vals = np.array(
                [r["by_marker"][mk]["energy_mj_per_30s_epoch"] for r in m_runs if mk in r["by_marker"]],
                dtype=np.float64,
            )
            mk_ddof = 1 if vals.size > 1 else 0
            marker_agg[mk] = {
                "n_runs": int(vals.size),
                "mean_mj_per_epoch": round(float(np.mean(vals)), 6),
                "sd_mj_per_epoch": round(float(np.std(vals, ddof=mk_ddof)), 6),
            }

        mode_summary[mode] = {
            "n_runs": int(len(m_runs)),
            "mean_power_mw": round(float(np.mean(powers)), 6),
            "sd_power_mw": round(float(np.std(powers, ddof=ddof)), 6),
            "mean_mj_per_epoch": round(float(np.mean(eps)), 6),
            "sd_mj_per_epoch": round(float(np.std(eps, ddof=ddof)), 6),
            "mean_full_night_j": round(float(np.mean(nights)), 4),
            "sd_full_night_j": round(float(np.std(nights, ddof=ddof)), 4),
            "by_marker": marker_agg,
        }

    return {
        "status": "MEASURED_PPK2_TRACES_INGESTED",
        "power_source": "MEASURED_NORDIC_PPK2",
        "n_traces_parsed": len(runs),
        "modes": mode_summary,
        "runs": runs,
    }


def load_or_pending_ppk2(hw_dir: Path, output_json: Path | None = None) -> dict[str, Any]:
    """Auto-swap helper: return measured PPK2 summary if CSVs exist, else `PPK2 PENDING`."""
    csv_files = sorted(hw_dir.glob("*.csv")) if hw_dir.is_dir() else []
    if not csv_files:
        return {
            "status": "PPK2 PENDING: no Nordic PPK2 hardware traces in DATA_DIR/hw_traces/",
            "power_source": "ANALYTICAL_ESTIMATE_NOT_MEASURED",
            "expected_dir": str(hw_dir),
            "required_columns": list(REQUIRED_COLUMNS),
            "optional_columns": list(OPTIONAL_COLUMNS),
            "n_traces_found": 0,
        }
    payload = aggregate_ppk2_traces(csv_files)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["summary_json"] = str(output_json)
    return payload


def main() -> int:
    paths = load_paths()
    hw_dir = paths.data_dir / "hw_traces"
    out_json = paths.output_dir / "hw_sweep" / "ppk2_measured_summary.json"
    payload = load_or_pending_ppk2(hw_dir, output_json=out_json)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
