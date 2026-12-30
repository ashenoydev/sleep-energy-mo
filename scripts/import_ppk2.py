#!/usr/bin/env python3
"""Stub importer for real Nordic PPK2 hardware power traces.

Expected future CSV schema under `DATA_DIR/hw_traces/<run_id>.csv`:
- `timestamp_ms` (float64): monotonic millisecond timestamp from PPK2 capture
- `current_ua`   (float64): measured supply rail current in microamps (uA)
- `voltage_v`    (float64): regulated supply voltage in volts (V)
- `marker`       (str, optional): state tag in {"idle", "tier0", "tier1", "tier2_warmup",
                                  "tier2_steady", "tier2_sqi_abort", "ble_tx"}

Until real bench captures are placed in `DATA_DIR/hw_traces/`, this script reports
`PENDING` and never fabricates measured power values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.paths import load_paths

REQUIRED_COLUMNS = ("timestamp_ms", "current_ua", "voltage_v")
OPTIONAL_COLUMNS = ("marker",)


def main() -> int:
    paths = load_paths()
    hw_dir = paths.data_dir / "hw_traces"
    csv_files = sorted(hw_dir.glob("*.csv")) if hw_dir.is_dir() else []

    if not csv_files:
        payload = {
            "status": "PENDING: no Nordic PPK2 hardware traces in DATA_DIR/hw_traces/",
            "expected_dir": str(hw_dir),
            "required_columns": list(REQUIRED_COLUMNS),
            "optional_columns": list(OPTIONAL_COLUMNS),
            "n_traces_found": 0,
        }
        print(json.dumps(payload, indent=2))
        return 0

    payload = {
        "status": "TRACES_FOUND_NOT_YET_PARSED",
        "expected_dir": str(hw_dir),
        "n_traces_found": len(csv_files),
        "files": [str(p.name) for p in csv_files],
        "required_columns": list(REQUIRED_COLUMNS),
        "optional_columns": list(OPTIONAL_COLUMNS),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
