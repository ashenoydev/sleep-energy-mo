#!/usr/bin/env python3
"""Create required SleepEnergyMO workspace subfolders and .stignore files."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STIGNORE_CONTENT = """.git/
.venv/
__pycache__/
*.pyc
.env
*.tmp
"""


def _read_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.is_file():
        raise FileNotFoundError(
            f"Missing .env file at {env_path}. Copy .env.example to .env first."
        )
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _get_var(env_map: dict[str, str], name: str) -> Path:
    val = os.environ.get(name) or env_map.get(name)
    if not val:
        raise RuntimeError(f"Required environment variable '{name}' is missing in .env")
    return Path(val).expanduser().resolve()


def main() -> int:
    code_dir = Path(__file__).resolve().parent.parent
    env_map = _read_env_file(code_dir / ".env")

    output_dir = _get_var(env_map, "OUTPUT_DIR")
    data_dir = _get_var(env_map, "DATA_DIR")
    scratch_dir = _get_var(env_map, "SCRATCH_DIR")
    dgx_results_dir = _get_var(env_map, "DGX_RESULTS_DIR")
    dreamt_dir = _get_var(env_map, "DREAMT_DIR")
    mesa_dir = _get_var(env_map, "MESA_DIR")

    dirs_to_create = [
        output_dir,
        output_dir / "figures",
        output_dir / "tables",
        output_dir / "reports",
        output_dir / "smoke_test",
        data_dir,
        data_dir / "features",
        data_dir / "splits",
        data_dir / "models",
        data_dir / "smoke_test",
        scratch_dir,
        scratch_dir / "tmp",
        scratch_dir / "smoke_test",
        dgx_results_dir,
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
        print(f"[OK] dir: {d}")

    for raw_label, raw_path in [("DREAMT_DIR", dreamt_dir), ("MESA_DIR", mesa_dir)]:
        if raw_path.exists():
            print(f"[OK] {raw_label} exists: {raw_path}")
        else:
            print(f"[WARN] {raw_label} does NOT exist: {raw_path}", file=sys.stderr)

    for sync_root in (code_dir, output_dir, data_dir):
        stignore_path = sync_root / ".stignore"
        stignore_path.write_text(STIGNORE_CONTENT, encoding="utf-8")
        print(f"[OK] wrote .stignore: {stignore_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
