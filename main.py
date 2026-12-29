#!/usr/bin/env python3
"""SleepEnergyMO CLI entrypoint."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

STAGES = (
    "verify_data",
    "features",
    "energy",
    "optimize",
    "cascade",
    "c_export",
    "dl_local",
    "report",
    "mesa_audit",
    "mesa_extract",
    "mesa_eval",
    "all",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git_short_hash(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML must be a mapping: {path}")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="SleepEnergyMO research pipeline CLI.",
    )
    parser.add_argument("--stage", required=True, choices=STAGES, help="Pipeline stage to run.")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke-test mode (<30 s) writing to smoke_test subfolders.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config_path = args.config.resolve()
    cfg = _load_yaml(config_path)
    seed = int(cfg.get("seed", 42))
    config_hash = _sha256_file(config_path)
    repo_dir = Path(__file__).resolve().parent
    git_hash = _git_short_hash(repo_dir)

    from src.utils.paths import load_paths
    from src.utils.seeding import configure_gpu_memory, seed_everything

    paths = load_paths()
    seed_everything(seed)
    gpu_info = configure_gpu_memory(fraction=float(cfg.get("gpu_memory_fraction", 0.85)))

    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    scratch_dir = paths.smoke_scratch_dir() if args.smoke_test else paths.scratch_dir

    print("=== SleepEnergyMO Run Metadata ===")
    print(f"stage:        {args.stage}")
    print(f"smoke_test:   {args.smoke_test}")
    print(f"config:       {config_path}")
    print(f"config_hash:  {config_hash}")
    print(f"seed:         {seed}")
    print(f"git_hash:     {git_hash}")
    print(f"python:       {sys.version.split()[0]}")
    print(f"max_workers:  {paths.max_workers}")
    print(f"gpu:          {gpu_info}")
    print(f"output_dir:   {out_dir}")
    print(f"data_dir:     {data_dir}")
    print(f"scratch_dir:  {scratch_dir}")
    print(f"dreamt_dir:   {paths.dreamt_dir}")
    print(f"mesa_dir:     {paths.mesa_dir}")
    print("==================================")

    print(
        f"[Phase 0] Stage '{args.stage}' is scaffolded and not yet implemented. "
        "Proceed to the corresponding phase module."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
