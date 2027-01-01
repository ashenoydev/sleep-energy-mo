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
    "optimize_v2",
    "cascade",
    "cascade_v2",
    "c_export",
    "hw_sweep",
    "v3_reconcile",
    "v3_cascade_robust",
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
    parser.add_argument(
        "--subjects",
        type=int,
        default=None,
        help="Optional cap on number of subjects (intended for --smoke-test).",
    )
    parser.add_argument(
        "--non-causal-ablation",
        action="store_true",
        help="For --stage features: extract non-causal sosfiltfilt + whole-night z cache for Ablation A12.",
    )
    parser.add_argument(
        "--venue-track",
        choices=("journal", "conference"),
        default="journal",
        help="For --stage report: LaTeX table formatting track.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=None,
        help="Optional cap on outer folds (e.g. --folds 1 for smoke-test).",
    )
    parser.add_argument(
        "--curves-only",
        action="store_true",
        help="For --stage cascade_v2: refresh duty_cycle_curves.csv using 2-tier + blend_t0_short_ppg without re-running ablations.",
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

    if args.stage == "verify_data":
        import json
        import logging

        from src.audit.dreamt_audit import run_audit
        from src.audit.make_splits import run_make_splits

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        summary, inventory_df = run_audit(
            dreamt_dir=paths.dreamt_dir,
            output_dir=out_dir,
            scratch_dir=scratch_dir,
            cfg=cfg,
            max_workers=paths.max_workers,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
        )
        split_meta = run_make_splits(
            inventory_df,
            output_dir=out_dir,
            code_dir=paths.code_dir,
            scratch_dir=scratch_dir,
            cfg=cfg,
            smoke_test=args.smoke_test,
        )
        print("=== verify_data Summary ===")
        print(
            json.dumps(
                {
                    "n_subjects": summary["n_subjects"],
                    "total_valid_epochs": summary["total_valid_epochs"],
                    "total_leading_p_epochs_dropped": summary["total_leading_p_epochs_dropped"],
                    "total_mixed_epochs": summary["total_mixed_epochs"],
                    "subjects_with_mixed_epochs": summary["subjects_with_mixed_epochs"],
                    "native_stage_totals": summary["native_stage_totals"],
                    "subjects_with_n3": summary["subjects_with_n3"],
                    "subjects_with_any_missing_signal": summary["subjects_with_any_missing_signal"],
                    "runtime_sec": summary["runtime_sec"],
                    "output_paths": summary["output_paths"],
                    "splits": {
                        "skipped": split_meta.get("skipped_insufficient_subjects", False),
                        "outer_stratify_used": split_meta.get("outer_stratify_used"),
                        "manifest_sha256": split_meta.get("manifest_sha256"),
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "features":
        import json
        import logging

        from src.features.extract_dreamt import run_extract_dreamt

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        inv_csv = paths.output_dir / "audit" / "dreamt_subject_inventory.csv"
        summary = run_extract_dreamt(
            dreamt_dir=paths.dreamt_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            cfg=cfg,
            inventory_csv=inv_csv if inv_csv.is_file() else None,
            max_workers=paths.max_workers,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
            non_causal_ablation=args.non_causal_ablation,
        )
        print("=== features Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "energy":
        import json

        from src.energy.sensitivity import run_energy_stage

        summary = run_energy_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            scratch_dir=scratch_dir,
            smoke_test=args.smoke_test,
        )
        print("=== energy Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "optimize":
        import json

        from src.search.mofs import run_mofs_stage

        summary = run_mofs_stage(
            config_path=config_path,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            methods=tuple(cfg.get("methods", ["nsga2"])),
            smoke_test=args.smoke_test,
        )
        print("=== optimize Summary ===")
        print(
            json.dumps(
                {
                    "methods": summary["methods"],
                    "budget": summary["budget"],
                    "method_summaries": summary["method_summaries"],
                    "mc_sensitivity_empirical_archive": summary["mc_sensitivity_empirical_archive"],
                    "summary_json": summary.get("summary_json"),
                    "runtime_sec": summary["runtime_sec"],
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "optimize_v2":
        import json

        from src.search.mofs_v2 import run_mofs_v2_stage

        summary = run_mofs_v2_stage(
            config_path=config_path,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            smoke_test=args.smoke_test,
            folds_limit=args.folds if args.folds is not None else (1 if args.smoke_test else None),
        )
        print("=== optimize_v2 Summary ===")
        print(
            json.dumps(
                {
                    "version": summary["version"],
                    "smoke_test": summary["smoke_test"],
                    "folds_evaluated": summary["folds_evaluated"],
                    "n_seeds": summary["n_seeds"],
                    "target_evals_per_run": summary["target_evals_per_run"],
                    "unified_reference": summary["unified_reference"],
                    "methods": summary["methods"],
                    "outputs": summary["outputs"],
                    "runtime_sec": summary["runtime_sec"],
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "cascade":
        import json

        from src.cascade.simulate import run_cascade_stage

        summary = run_cascade_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            smoke_test=args.smoke_test,
            folds_limit=1 if args.smoke_test else None,
        )
        print("=== cascade Summary ===")
        print(
            json.dumps(
                {
                    "n_folds_evaluated": summary["n_folds_evaluated"],
                    "runtime_sec": summary["runtime_sec"],
                    "policy_summary_oof": summary["policy_summary_oof"],
                    "a12_noncausal_reference": summary["a12_noncausal_reference"],
                    "summary_json": str(out_dir / "cascade" / "cascade_summary.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "cascade_v2":
        import json

        from src.cascade.v2_policies import run_cascade_v2_stage

        summary = run_cascade_v2_stage(
            cfg_path=config_path,
            smoke_test=args.smoke_test,
            folds_limit=args.folds if args.folds is not None else (1 if args.smoke_test else None),
            curves_only=args.curves_only,
        )
        print("=== cascade_v2 Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "c_export":
        import json

        from src.energy.c_export import run_c_export_stage

        summary = run_c_export_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            smoke_test=args.smoke_test,
        )
        print("=== c_export Summary ===")
        print(
            json.dumps(
                {
                    "arm_none_eabi_gcc_detected": summary["arm_none_eabi_gcc_detected"],
                    "all_gcc_verified": summary["all_gcc_verified"],
                    "all_arm_compiled": summary["all_arm_compiled"],
                    "total_flash_bytes": summary["total_flash_bytes"],
                    "total_sram_static_bytes": summary["total_sram_static_bytes"],
                    "mcu_fit_checks": summary["mcu_fit_checks"],
                    "runtime_sec": summary["runtime_sec"],
                    "summary_json": str(out_dir / "cascade" / "mcu_c_export_footprint.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "hw_sweep":
        import json

        from src.energy.sampling_sweep import run_hw_sweep_stage

        summary = run_hw_sweep_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            dreamt_dir=paths.dreamt_dir,
            max_workers=paths.max_workers,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
            folds_limit=args.folds if args.folds is not None else (1 if args.smoke_test else None),
        )
        print("=== hw_sweep Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "v3_reconcile":
        import json

        from src.energy.v3_reconcile import run_v3_reconcile_stage

        summary = run_v3_reconcile_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            dreamt_dir=paths.dreamt_dir,
            max_workers=paths.max_workers,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
            folds_limit=args.folds if args.folds is not None else (1 if args.smoke_test else None),
        )
        print("=== v3_reconcile Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "v3_cascade_robust":
        import json

        from src.cascade.v3_sqi_dwell import run_v3_cascade_robust_stage

        summary = run_v3_cascade_robust_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            dreamt_dir=paths.dreamt_dir,
            max_workers=paths.max_workers,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
            folds_limit=args.folds if args.folds is not None else (1 if args.smoke_test else None),
        )
        print("=== v3_cascade_robust Summary ===")
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "dl_local":
        import json

        from src.models.dl_feature_seq import run_dl_local_stage
        from src.utils.progress import enable_live_console

        enable_live_console()
        summary = run_dl_local_stage(
            cfg,
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            smoke_test=args.smoke_test,
            limit_subjects=args.subjects,
            epochs=int(cfg.get("epochs", 1 if args.smoke_test else 60)),
            folds_limit=1 if args.smoke_test else None,
        )
        print("=== dl_local Summary ===")
        print(
            json.dumps(
                {
                    "device": summary["device"],
                    "amp_dtype": summary["amp_dtype"],
                    "folds_evaluated": summary["folds_evaluated"],
                    "peak_vram_mb": summary["peak_vram_mb"],
                    "runtime_sec": summary["runtime_sec"],
                    "oof_preds_path": summary["oof_preds_path"],
                    "summary_json": str(out_dir / "dl_baselines" / "dl_local_summary.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "report":
        import json

        from src.eval.make_figures import run_make_figures
        from src.eval.make_latex_tables import run_make_latex_tables
        from src.eval.stats_suite import run_stats_suite
        from src.utils.progress import enable_live_console

        enable_live_console()
        stats_rep = run_stats_suite(
            code_dir=paths.code_dir,
            output_dir=out_dir,
            data_dir=data_dir,
            smoke_test=args.smoke_test,
            seed=seed,
        )
        figs = run_make_figures(
            output_dir=out_dir,
            data_dir=data_dir,
            stats_report=stats_rep,
            smoke_test=args.smoke_test,
        )
        tbls = run_make_latex_tables(
            output_dir=out_dir,
            stats_report=stats_rep,
            venue_track=args.venue_track,
            smoke_test=args.smoke_test,
        )
        print("=== report Summary ===")
        print(
            json.dumps(
                {
                    "smoke_test": args.smoke_test,
                    "venue_track": args.venue_track,
                    "n_boot": stats_rep["n_boot"],
                    "n_methods": len(stats_rep["method_summaries"]),
                    "n_figures": len(figs),
                    "n_tables": len(tbls),
                    "mesa_status": stats_rep["mesa_status"],
                    "stats_json": str(out_dir / "stats" / "stats_suite_summary.json"),
                    "figures_dir": str(out_dir / "figures"),
                    "tables_dir": str(out_dir / "tables"),
                },
                indent=2,
            )
        )
        return 0

    print(
        f"[Phase 0] Stage '{args.stage}' is scaffolded and not yet implemented. "
        "Proceed to the corresponding phase module."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
