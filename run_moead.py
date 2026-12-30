#!/usr/bin/env python3
"""Thin CLI wrapper for MOEA/D tri-objective MOFS comparator (Phase 3B)."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.search.mofs import run_mofs_stage
from src.utils.paths import load_paths
from src.utils.progress import enable_live_console


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run MOEA/D MOFS comparator (Phase 3B).")
    p.add_argument("--config", type=Path, default=Path("configs/search.yaml"))
    p.add_argument("--smoke-test", action="store_true", help="Fast smoke test writing to smoke_test subfolders.")
    p.add_argument("--pop", type=int, default=None, help="Override population size.")
    p.add_argument("--gen", type=int, default=None, help="Override number of generations.")
    p.add_argument("--seeds", type=int, default=None, help="Override seeds per outer fold.")
    p.add_argument("--folds", type=int, default=None, help="Override number of outer folds.")
    return p


def main(argv: list[str] | None = None) -> int:
    enable_live_console()
    args = _build_parser().parse_args(argv)
    paths = load_paths()
    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    scratch_dir = paths.smoke_scratch_dir() if args.smoke_test else paths.scratch_dir

    run_mofs_stage(
        config_path=args.config.resolve(),
        output_dir=out_dir,
        data_dir=data_dir,
        scratch_dir=scratch_dir,
        methods=["moead"],
        smoke_test=args.smoke_test,
        pop_override=args.pop,
        gen_override=args.gen,
        seeds_override=args.seeds,
        folds_override=args.folds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
