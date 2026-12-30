#!/usr/bin/env python3
"""Phase 5A wrapper: train Causal1DTCN & CNNBiGRU on local RTX 4070 SUPER."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.models.dl_feature_seq import run_dl_local_stage
from src.utils.paths import load_paths
from src.utils.progress import enable_live_console
from src.utils.seeding import configure_gpu_memory, seed_everything


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_dl_local.py",
        description="Train 77-feature sequence DL baselines (Causal1DTCN, CNNBiGRU) on frozen 5 outer folds.",
    )
    p.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="YAML config path.")
    p.add_argument("--smoke-test", action="store_true", help="Run fast smoke test in smoke_test/ subdirs.")
    p.add_argument("--subjects", type=int, default=None, help="Optional subject cap for smoke test.")
    p.add_argument("--epochs", type=int, default=60, help="Max epochs per fold.")
    p.add_argument("--folds", type=int, default=None, help="Optional cap on outer folds (default: all 5).")
    p.add_argument("--batch-size", type=int, default=16, help="Nights per batch.")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay.")
    p.add_argument("--hidden-dim", type=int, default=96, help="Hidden channel dimension.")
    p.add_argument("--dropout", type=float, default=0.25, help="Dropout rate.")
    p.add_argument("--patience", type=int, default=12, help="Early-stopping patience (epochs).")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (capped <= 8).")
    p.add_argument(
        "--models",
        nargs="+",
        default=["Causal1DTCN", "CNNBiGRU"],
        choices=["Causal1DTCN", "CNNBiGRU"],
        help="Sequence DL models to train.",
    )
    p.add_argument("--force", action="store_true", help="Ignore existing completed fold checkpoints.")
    return p


def main(argv: list[str] | None = None) -> int:
    enable_live_console()
    args = _build_parser().parse_args(argv)
    cfg_path = args.config.resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths = load_paths()
    seed_everything(int(cfg.get("seed", 42)))
    configure_gpu_memory(fraction=float(cfg.get("gpu_memory_fraction", 0.85)))

    out_dir = paths.smoke_output_dir() if args.smoke_test else paths.output_dir
    data_dir = paths.smoke_data_dir() if args.smoke_test else paths.data_dir
    scratch_dir = paths.smoke_scratch_dir() if args.smoke_test else paths.scratch_dir

    summary = run_dl_local_stage(
        cfg,
        code_dir=paths.code_dir,
        output_dir=out_dir,
        data_dir=data_dir,
        scratch_dir=scratch_dir,
        smoke_test=args.smoke_test,
        limit_subjects=args.subjects,
        epochs=args.epochs,
        folds_limit=args.folds,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        patience=args.patience,
        models=tuple(args.models),
        num_workers=args.num_workers,
        force=args.force,
    )

    compact: dict[str, object] = {
        "stage": summary["stage"],
        "smoke_test": summary["smoke_test"],
        "device": summary["device"],
        "amp_dtype": summary["amp_dtype"],
        "runtime_sec": summary["runtime_sec"],
        "peak_vram_mb": summary["peak_vram_mb"],
        "oof_preds_path": summary["oof_preds_path"],
        "models": {},
    }
    for mname, ms in summary["models"].items():
        fp = ms["mcu_footprint_and_energy"]
        compact["models"][mname] = {
            "decision_delay_sec": ms["decision_delay_sec"],
            "n_oof_epochs": ms["n_oof_epochs"],
            "k4_cal": ms["metrics_4class_cal"]["pooled"]["cohen_kappa"],
            "mf1_cal": ms["metrics_4class_cal"]["pooled"]["macro_f1"],
            "ece_pre": ms["metrics_4class_raw"]["calibration"]["ece"],
            "ece_post": ms["metrics_4class_cal"]["calibration"]["ece"],
            "tst_mae_min": ms["metrics_4class_cal"]["endpoint_mae"]["tst_min"],
            "params": fp["param_count"],
            "macs_per_ep": fp["macs_per_epoch"],
            "flash_int8_B": fp["model_flash_int8_bytes"],
            "flash_fp32_B": fp["model_flash_fp32_bytes"],
            "act_sram_int8_B": fp["act_sram_int8_bytes"],
            "act_sram_fp32_B": fp["act_sram_fp32_bytes"],
            "nrf52840_int8": fp["mcu_fit_checks"]["nrf52840"]["int8"]["status"],
            "apollo4_int8": fp["mcu_fit_checks"]["apollo4"]["int8"]["status"],
            "total_mj_ep": fp["energy_anatomy_mj_per_epoch"]["total_mj_per_epoch"],
            "clf_mj_ep": fp["energy_anatomy_mj_per_epoch"]["classifier_inference_mj"],
            "nights_0uw": fp["energy_anatomy_mj_per_epoch"]["projected_battery_nights"]["plus_0uw"],
        }
    print("=== dl_local Summary ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
