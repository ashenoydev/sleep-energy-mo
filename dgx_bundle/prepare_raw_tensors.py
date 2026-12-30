#!/usr/bin/env python3
"""Export phase-aligned raw 64 Hz DREAMT tensors for DGX A100 Phase 5B.

Strictly replicates Phase 1's phase-aligned epoch grid from
``OUTPUT_DIR/audit/dreamt_subject_inventory.csv`` (``psg_epoch_offset_samples`` /
``first_non_p_sample``), dropping leading P/Missing and interior P/Missing
epochs identically to Phase 1 & Phase 2.

Asserts:
- Exact 1-to-1 ``(subject_id, epoch_idx)`` and ``(subject_id, abs_epoch_idx)``
  and label match against ``DATA_DIR/features/dreamt_causal_features.parquet``.
- On full 100-subject export: exact total valid epochs == 80,189.

Writes atomically via SCRATCH_DIR -> DATA_DIR/dgx_export/dreamt_raw_64hz_f16.npz
(+ ``.sha256`` sidecar checksum).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audit.dreamt_audit import (
    _epoch_majority_stage,
    discover_dreamt_files,
    extract_subject_id,
    strip_leading_preparation_epochs,
)
from src.audit.label_maps import (
    NATIVE_VALID_STAGES,
    map_stage_token,
    normalize_stage_token,
)
from src.utils.io_atomic import atomic_save_bytes, atomic_save_json
from src.utils.paths import load_paths
from src.utils.progress import ProgressHeartbeat, enable_live_console

RAW_CHANNELS: tuple[str, ...] = ("BVP", "ACC_X", "ACC_Y", "ACC_Z")
EXPECTED_FULL_SUBJECTS = 100
EXPECTED_FULL_EPOCHS = 80189


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_subject_raw_aligned(
    csv_path: Path,
    inv_row: pd.Series,
    *,
    fs_hz: int = 64,
    epoch_sec: int = 30,
) -> dict[str, Any]:
    """Slice one subject's raw 64 Hz BVP+ACC using Phase-1's exact phase-aligned grid."""
    samples_per_epoch = fs_hz * epoch_sec
    subject_id = str(inv_row["subject_id"])
    psg_offset = int(inv_row["psg_epoch_offset_samples"])
    expected_n_total = int(inv_row["n_total_epochs"])
    expected_n_valid = int(inv_row["n_valid_epochs"])

    usecols = [*RAW_CHANNELS, "Sleep_Stage"]
    df = pd.read_csv(csv_path, usecols=usecols)
    n_rows = int(len(df))
    n_total_epochs = (n_rows - psg_offset) // samples_per_epoch
    if n_total_epochs != expected_n_total:
        raise ValueError(
            f"{subject_id}: n_total_epochs mismatch (csv={n_total_epochs}, inv={expected_n_total})"
        )

    aligned_start = psg_offset
    aligned_end = aligned_start + n_total_epochs * samples_per_epoch

    norm_tokens = np.fromiter(
        (normalize_stage_token(tok) for tok in df["Sleep_Stage"].to_numpy(dtype=object)),
        dtype=object,
        count=n_rows,
    )
    ep_tokens = norm_tokens[aligned_start:aligned_end].reshape(n_total_epochs, samples_per_epoch)
    epoch_stages = [_epoch_majority_stage(ep_tokens[ep])[0] for ep in range(n_total_epochs)]
    start_idx, _ = strip_leading_preparation_epochs(epoch_stages)

    abs_ep_indices: list[int] = []
    valid_stages: list[str] = []
    for rel_idx, st in enumerate(epoch_stages[start_idx:]):
        if st in NATIVE_VALID_STAGES:
            abs_ep_indices.append(start_idx + rel_idx)
            valid_stages.append(st)

    if len(abs_ep_indices) != expected_n_valid:
        raise ValueError(
            f"{subject_id}: n_valid_epochs mismatch (sliced={len(abs_ep_indices)}, inv={expected_n_valid})"
        )

    abs_arr = np.asarray(abs_ep_indices, dtype=np.int32)
    ep_arr = np.arange(len(abs_ep_indices), dtype=np.int32)
    n_valid = len(abs_ep_indices)

    sig = np.empty((n_valid, len(RAW_CHANNELS), samples_per_epoch), dtype=np.float16)
    for c_idx, col in enumerate(RAW_CHANNELS):
        raw_vals = pd.to_numeric(
            df[col].iloc[aligned_start:aligned_end], errors="coerce"
        ).to_numpy(dtype=np.float32)
        ep_mat = raw_vals.reshape(n_total_epochs, samples_per_epoch)
        valid_mat = ep_mat[abs_arr]
        sig[:, c_idx, :] = np.clip(valid_mat, -65504.0, 65504.0).astype(np.float16)

    y4 = np.asarray([map_stage_token(s, "primary_4class") for s in valid_stages], dtype=np.int8)
    y3 = np.asarray([map_stage_token(s, "secondary_3class") for s in valid_stages], dtype=np.int8)
    y5 = np.asarray([map_stage_token(s, "secondary_5class") for s in valid_stages], dtype=np.int8)

    return {
        "subject_id": subject_id,
        "signals": sig,
        "y4": y4,
        "y3": y3,
        "y5": y5,
        "epoch_idx": ep_arr,
        "abs_epoch_idx": abs_arr,
    }


def run_prepare_raw_tensors(
    cfg: dict[str, Any],
    *,
    dreamt_dir: Path,
    base_output_dir: Path,
    base_data_dir: Path,
    export_dir: Path,
    scratch_dir: Path,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    fs_hz = int(cfg.get("fs_hz", 64))
    epoch_sec = int(cfg.get("epoch_sec", 30))

    inv_path = base_output_dir / "audit" / "dreamt_subject_inventory.csv"
    feat_path = base_data_dir / "features" / "dreamt_causal_features.parquet"
    splits_path = base_output_dir / "splits" / "dreamt_cv_splits.json"
    for p in (inv_path, feat_path, splits_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input not found: {p}")

    inv_df = pd.read_csv(inv_path)
    inv_df["subject_id"] = inv_df["subject_id"].astype(str).str.upper()
    inv_map = {row["subject_id"]: row for _, row in inv_df.iterrows()}

    # Build subject -> frozen outer_fold map
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    subj_to_fold: dict[str, int] = {}
    for fobj in splits["outer_folds"]:
        f_idx = int(fobj["outer_fold"])
        for sid in fobj["test_subjects"]:
            subj_to_fold[str(sid).upper()] = f_idx

    # Reference Phase-2 parquet keys & labels for exact 1-to-1 verification
    feat_ref = pd.read_parquet(
        feat_path,
        columns=["subject_id", "epoch_idx", "abs_epoch_idx", "stage_4", "stage_3", "stage_5"],
    )
    feat_ref["subject_id"] = feat_ref["subject_id"].astype(str).str.upper()

    _, csv_files = discover_dreamt_files(dreamt_dir)
    selected: list[tuple[str, Path]] = []
    for cp in csv_files:
        sid = extract_subject_id(cp)
        if sid in inv_map:
            selected.append((sid, cp))
    selected.sort(key=lambda pair: pair[0])
    if limit_subjects is not None:
        selected = selected[: max(1, int(limit_subjects))]

    n_subj = len(selected)
    print(
        f"[prepare_raw_tensors] Starting export | subjects={n_subj} | "
        f"channels={list(RAW_CHANNELS)} | fs={fs_hz}Hz | epoch={epoch_sec}s | smoke={smoke_test}",
        flush=True,
    )

    sig_chunks: list[np.ndarray] = []
    y4_chunks: list[np.ndarray] = []
    y3_chunks: list[np.ndarray] = []
    y5_chunks: list[np.ndarray] = []
    ep_chunks: list[np.ndarray] = []
    abs_chunks: list[np.ndarray] = []
    sid_chunks: list[np.ndarray] = []
    fold_chunks: list[np.ndarray] = []
    cum_epochs = 0

    with ProgressHeartbeat(n_subj, desc="Raw64Hz", every_sec=10.0, every_n=10) as hb:
        for sid, cp in selected:
            rec = _extract_subject_raw_aligned(cp, inv_map[sid], fs_hz=fs_hz, epoch_sec=epoch_sec)
            n_v = rec["signals"].shape[0]
            sig_chunks.append(rec["signals"])
            y4_chunks.append(rec["y4"])
            y3_chunks.append(rec["y3"])
            y5_chunks.append(rec["y5"])
            ep_chunks.append(rec["epoch_idx"])
            abs_chunks.append(rec["abs_epoch_idx"])
            sid_chunks.append(np.full(n_v, sid, dtype="<U8"))
            fold_chunks.append(np.full(n_v, subj_to_fold[sid], dtype=np.int8))
            cum_epochs += n_v
            hb.update(1, extra_kv=f"subj={sid} cum_epochs={cum_epochs}")

    X_all = np.concatenate(sig_chunks, axis=0)
    y4_all = np.concatenate(y4_chunks, axis=0)
    y3_all = np.concatenate(y3_chunks, axis=0)
    y5_all = np.concatenate(y5_chunks, axis=0)
    ep_all = np.concatenate(ep_chunks, axis=0)
    abs_all = np.concatenate(abs_chunks, axis=0)
    sid_all = np.concatenate(sid_chunks, axis=0)
    fold_all = np.concatenate(fold_chunks, axis=0)

    # Strict 1-to-1 verification against Phase-2 dreamt_causal_features.parquet
    selected_sids = {s for s, _ in selected}
    ref_sub = (
        feat_ref[feat_ref["subject_id"].isin(selected_sids)]
        .sort_values(["subject_id", "epoch_idx"])
        .reset_index(drop=True)
    )
    export_keys = pd.DataFrame(
        {
            "subject_id": sid_all.astype(str),
            "epoch_idx": ep_all.astype(np.int64),
            "abs_epoch_idx": abs_all.astype(np.int64),
            "stage_4": y4_all.astype(np.int64),
            "stage_3": y3_all.astype(np.int64),
            "stage_5": y5_all.astype(np.int64),
        }
    ).sort_values(["subject_id", "epoch_idx"]).reset_index(drop=True)

    if len(export_keys) != len(ref_sub):
        raise AssertionError(
            f"Epoch count mismatch vs features parquet: export={len(export_keys)}, ref={len(ref_sub)}"
        )
    for col in ("subject_id", "epoch_idx", "abs_epoch_idx", "stage_4", "stage_3", "stage_5"):
        if not np.array_equal(export_keys[col].to_numpy(), ref_sub[col].to_numpy()):
            raise AssertionError(f"1-to-1 alignment mismatch on column '{col}' vs features parquet!")

    if not smoke_test and n_subj == EXPECTED_FULL_SUBJECTS:
        if X_all.shape[0] != EXPECTED_FULL_EPOCHS:
            raise AssertionError(
                f"Expected exact {EXPECTED_FULL_EPOCHS} valid epochs, got {X_all.shape[0]}"
            )

    print(
        f"[prepare_raw_tensors] Alignment OK (1-to-1 match vs features parquet: "
        f"{X_all.shape[0]} epochs, {n_subj} subjects). Starting np.savez_compressed...",
        flush=True,
    )

    export_dir.mkdir(parents=True, exist_ok=True)
    dest_npz = export_dir / "dreamt_raw_64hz_f16.npz"
    tmp_root = scratch_dir / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_npz = tmp_root / f".{dest_npz.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz"

    t_save = time.monotonic()
    try:
        np.savez_compressed(
            tmp_npz,
            signals=X_all,
            y4=y4_all,
            y3=y3_all,
            y5=y5_all,
            epoch_idx=ep_all,
            abs_epoch_idx=abs_all,
            subject_id=sid_all,
            outer_fold=fold_all,
            channel_names=np.asarray(RAW_CHANNELS),
            fs_hz=np.int32(fs_hz),
            epoch_sec=np.int32(epoch_sec),
        )
        with open(tmp_npz, "rb") as fh:
            os.fsync(fh.fileno())
        shutil.move(str(tmp_npz), str(dest_npz))
    except Exception:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
        raise

    save_sec = time.monotonic() - t_save
    size_mb = dest_npz.stat().st_size / (1024 * 1024)
    sha256 = _sha256_file(dest_npz)
    sha_path = dest_npz.with_suffix(dest_npz.suffix + ".sha256")
    atomic_save_bytes(f"{sha256}  {dest_npz.name}\n".encode("utf-8"), sha_path, scratch_dir)

    print(
        f"[prepare_raw_tensors] np.savez_compressed DONE in {save_sec:.1f}s | "
        f"path={dest_npz} | size={size_mb:.2f} MB | sha256={sha256[:16]}...",
        flush=True,
    )

    summary = {
        "smoke_test": bool(smoke_test),
        "n_subjects": int(n_subj),
        "total_valid_epochs": int(X_all.shape[0]),
        "signals_shape": list(X_all.shape),
        "signals_dtype": str(X_all.dtype),
        "channels": list(RAW_CHANNELS),
        "exact_1to1_features_match": True,
        "exact_80189_check": (X_all.shape[0] == EXPECTED_FULL_EPOCHS) if not smoke_test else "skipped_smoke",
        "nan_pct_signals": round(float(100.0 * np.mean(~np.isfinite(X_all))), 4),
        "archive_path": str(dest_npz),
        "archive_size_mb": round(size_mb, 3),
        "sha256": sha256,
        "sha256_path": str(sha_path),
        "save_compressed_sec": round(save_sec, 2),
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    atomic_save_json(summary, export_dir / "dreamt_raw_64hz_f16_meta.json", scratch_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    enable_live_console()
    parser = argparse.ArgumentParser(
        prog="prepare_raw_tensors.py",
        description="Export phase-aligned raw 64 Hz DREAMT BVP+ACC tensors for DGX Phase 5B.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--subjects", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8")) or {}
    paths = load_paths()
    if args.smoke_test:
        export_dir = paths.smoke_data_dir() / "dgx_export"
        scratch_dir = paths.smoke_scratch_dir()
    else:
        export_dir = paths.data_dir / "dgx_export"
        scratch_dir = paths.scratch_dir

    summary = run_prepare_raw_tensors(
        cfg,
        dreamt_dir=paths.dreamt_dir,
        base_output_dir=paths.output_dir,
        base_data_dir=paths.data_dir,
        export_dir=export_dir,
        scratch_dir=scratch_dir,
        smoke_test=args.smoke_test,
        limit_subjects=args.subjects,
    )
    print("=== prepare_raw_tensors Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
