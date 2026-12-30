#!/usr/bin/env python3
"""Standalone runner for Phase 4A strictly causal 3-tier adaptive sensing cascade."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.cascade.simulate import run_cascade_stage
from src.energy.dag import load_yaml_file
from src.utils.paths import load_paths
from src.utils.progress import enable_live_console
from src.utils.seeding import configure_gpu_memory, seed_everything


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_cascade.py",
        description="SleepEnergyMO Phase 4A: strictly causal 3-tier adaptive sensing cascade.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cascade.yaml"),
        help="Path to cascade YAML config.",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke-test (<30 s) writing to smoke_test subfolders.",
    )
    p.add_argument(
        "--folds",
        type=int,
        default=None,
        help="Optional cap on number of outer folds to evaluate.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    enable_live_console()
    args = _build_parser().parse_args(argv)
    cfg = load_yaml_file(args.config)
    paths = load_paths()
    seed_everything(int(cfg.get("seed", 42)))
    configure_gpu_memory(fraction=0.85)

    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    scratch_dir = paths.smoke_scratch_dir() if args.smoke_test else paths.scratch_dir

    summary = run_cascade_stage(
        cfg,
        code_dir=paths.code_dir,
        output_dir=out_dir,
        data_dir=data_dir,
        scratch_dir=scratch_dir,
        smoke_test=args.smoke_test,
        folds_limit=args.folds,
    )

    compact = {
        "n_folds": summary["n_folds_evaluated"],
        "runtime_sec": summary["runtime_sec"],
        "ppg_warmup_penalty_mj": summary["ppg_warmup_penalty_mj"],
        "tier_selection_fold0": summary["tier_selection_per_fold"][0]["tiers"]
        if summary["tier_selection_per_fold"] else {},
        "policies": {
            k: {
                "energy_mj": v["mean_energy_mj_per_epoch"],
                "tier_occ": v["tier_occupancy"],
                "pe_k4": v["per_epoch"]["kappa_4"],
                "hmm_k4": v["causal_hmm"]["kappa_4"],
                "matched_static_k4": v["matched_energy_static_kappa_4_interp"],
                "nights_0uW": v["battery_nights_150mah_3p7v"].get("overhead_0uW"),
                "nights_100uW": v["battery_nights_150mah_3p7v"].get("overhead_100uW"),
            }
            for k, v in summary["policy_summary_oof"].items()
        },
        "a12": summary["a12_noncausal_reference"],
        "output_dir": str(out_dir / "cascade"),
    }
    print("\n=== Cascade Compact Summary ===")
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
