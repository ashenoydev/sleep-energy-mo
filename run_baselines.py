#!/usr/bin/env python3
"""CLI wrapper for Phase 2 leak-free baselines and sanity checks."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.models.baselines import run_baselines
from src.models.sanity_checks import run_sanity_checks
from src.utils.paths import load_paths
from src.utils.seeding import configure_gpu_memory, seed_everything


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run SleepEnergyMO Phase 2 tabular baselines.")
    p.add_argument("--config", required=True, type=Path, help="Path to YAML config (e.g., configs/data.yaml).")
    p.add_argument("--smoke-test", action="store_true", help="Fast smoke test writing to smoke_test/baselines/.")
    p.add_argument("--subjects", type=int, default=None, help="Limit number of subjects (for smoke tests).")
    p.add_argument(
        "--features-parquet",
        type=Path,
        default=None,
        help="Optional override path to feature Parquet cache.",
    )
    p.add_argument(
        "--schemes",
        nargs="+",
        default=["primary_4class"],
        choices=["primary_4class", "secondary_3class", "secondary_5class"],
        help="Label schemes to evaluate.",
    )
    p.add_argument("--sanity-checks", action="store_true", help="Run shuffled & +10-epoch time-shifted checks.")
    p.add_argument("--skip-baselines", action="store_true", help="Skip main baselines (use with --sanity-checks).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    cfg = _load_yaml(args.config.resolve())
    seed = int(cfg.get("seed", 42))
    paths = load_paths()
    seed_everything(seed)
    configure_gpu_memory(fraction=float(cfg.get("gpu_memory_fraction", 0.85)))

    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    scratch_dir = paths.smoke_scratch_dir() if args.smoke_test else paths.scratch_dir

    # Feature Parquet resolution: allow smoke test to reuse causal cache if present,
    # else auto-extract a tiny smoke feature cache into smoke_data_dir.
    if args.features_parquet is not None:
        feat_path = args.features_parquet
    else:
        cand_smoke = data_dir / "features" / "dreamt_causal_features.parquet"
        cand_full = paths.data_dir / "features" / "dreamt_causal_features.parquet"
        if cand_smoke.is_file():
            feat_path = cand_smoke
        elif args.smoke_test and cand_full.is_file():
            feat_path = cand_full
        elif args.smoke_test:
            # Extract exactly the requested smoke subjects into smoke_data_dir
            from src.features.extract_dreamt import run_extract_dreamt

            n_sub = args.subjects or 4
            inv_csv = paths.output_dir / "audit" / "dreamt_subject_inventory.csv"
            run_extract_dreamt(
                dreamt_dir=paths.dreamt_dir,
                output_dir=out_dir,
                data_dir=data_dir,
                scratch_dir=scratch_dir,
                cfg=cfg,
                inventory_csv=inv_csv if inv_csv.is_file() else None,
                max_workers=paths.max_workers,
                smoke_test=True,
                limit_subjects=n_sub,
            )
            feat_path = cand_smoke
        else:
            raise FileNotFoundError(
                f"Causal feature Parquet not found at {cand_full}. "
                "Run `python3 main.py --stage features --config configs/data.yaml` first."
            )

    splits_json = paths.output_dir / "splits" / "dreamt_cv_splits.json"
    out_summary: dict[str, Any] = {"features_parquet": str(feat_path), "schemes": {}}

    for scheme in args.schemes:
        scheme_info: dict[str, Any] = {}
        if not args.skip_baselines:
            b_res = run_baselines(
                features_parquet=feat_path,
                output_dir=out_dir,
                scratch_dir=scratch_dir,
                splits_json=splits_json,
                cfg=cfg,
                max_workers=paths.max_workers,
                smoke_test=args.smoke_test,
                limit_subjects=args.subjects,
                scheme=scheme,
                seed=seed,
            )
            scheme_info["baselines_summary_json"] = b_res["summary_json"]
            scheme_info["A4_lgbm_natural_kappa"] = b_res["baselines"]["A4_lgbm_natural"]["pooled"]["cohen_kappa"]
            scheme_info["A4_lgbm_balanced_kappa"] = b_res["baselines"]["A4_lgbm_balanced"]["pooled"]["cohen_kappa"]
            scheme_info["A4_lgbm_cal_kappa"] = b_res["baselines"]["A4_lgbm_natural_calibrated"]["pooled"]["cohen_kappa"]
            scheme_info["A4_lgbm_cal_hmm_fwd_kappa"] = b_res["temporal_smoothing"]["A4_lgbm_natural_calibrated"]["causal_hmm_forward"]["cohen_kappa"]
            scheme_info["runtime_sec"] = b_res["runtime_sec"]
        if args.sanity_checks:
            s_res = run_sanity_checks(
                features_parquet=feat_path,
                output_dir=out_dir,
                scratch_dir=scratch_dir,
                splits_json=splits_json,
                max_workers=paths.max_workers,
                smoke_test=args.smoke_test,
                limit_subjects=args.subjects,
                scheme=scheme,
                seed=seed,
            )
            scheme_info["sanity_checks"] = {
                "real_kappa": s_res["real"]["cohen_kappa"],
                "shuffled_kappa": s_res["shuffled_labels"]["cohen_kappa"],
                "shifted_plus10_kappa": s_res["time_shifted_plus10"]["cohen_kappa"],
                "shifted_plus120_kappa": s_res["time_shifted_plus120"]["cohen_kappa"],
                "summary_json": s_res["summary_json"],
            }
        out_summary["schemes"][scheme] = scheme_info

    print("=== Phase 2 Baselines Summary ===")
    print(json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
