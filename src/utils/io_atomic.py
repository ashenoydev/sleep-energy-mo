"""Atomic write helpers: write to SCRATCH_DIR, fsync, then shutil.move()."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any


def _fsync_file(path: Path) -> None:
    """Flush OS buffers to disk for a single file."""
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def _stage_path(dest: Path, scratch_dir: Path) -> Path:
    tmp_root = scratch_dir / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    return tmp_root / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def _finalize_move(tmp_path: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _fsync_file(tmp_path)
    shutil.move(str(tmp_path), str(dest))
    return dest


def atomic_save_bytes(data: bytes, dest: Path | str, scratch_dir: Path | str) -> Path:
    """Atomically write raw bytes via SCRATCH_DIR -> fsync -> shutil.move."""
    dest_path = Path(dest)
    tmp_path = _stage_path(dest_path, Path(scratch_dir))
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return _finalize_move(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_json(
    obj: Any,
    dest: Path | str,
    scratch_dir: Path | str,
    *,
    indent: int = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically write JSON via SCRATCH_DIR -> fsync -> shutil.move."""
    payload = json.dumps(obj, indent=indent, sort_keys=sort_keys).encode("utf-8")
    return atomic_save_bytes(payload, dest, scratch_dir)


def atomic_save_parquet(
    df: Any,
    dest: Path | str,
    scratch_dir: Path | str,
    **to_parquet_kwargs: Any,
) -> Path:
    """Atomically write a pandas DataFrame to Parquet via SCRATCH_DIR."""
    dest_path = Path(dest)
    tmp_path = _stage_path(dest_path, Path(scratch_dir))
    try:
        df.to_parquet(tmp_path, **to_parquet_kwargs)
        return _finalize_move(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_torch(
    obj: Any,
    dest: Path | str,
    scratch_dir: Path | str,
    **save_kwargs: Any,
) -> Path:
    """Atomically write a PyTorch artifact via SCRATCH_DIR."""
    import torch  # Local import keeps non-DL tools lightweight.

    dest_path = Path(dest)
    tmp_path = _stage_path(dest_path, Path(scratch_dir))
    try:
        torch.save(obj, tmp_path, **save_kwargs)
        return _finalize_move(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
