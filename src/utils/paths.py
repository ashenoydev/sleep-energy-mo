"""Single source of truth for SleepEnergyMO workspace paths loaded from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

MAX_WORKERS_HARD_CAP = 16

REQUIRED_ENV_VARS = (
    "DREAMT_DIR",
    "MESA_DIR",
    "DATA_DIR",
    "SCRATCH_DIR",
    "OUTPUT_DIR",
    "DGX_RESULTS_DIR",
)


@dataclass(frozen=True)
class WorkspacePaths:
    """Resolved workspace directories and hardware worker cap."""

    code_dir: Path
    dreamt_dir: Path
    mesa_dir: Path
    data_dir: Path
    scratch_dir: Path
    output_dir: Path
    dgx_results_dir: Path
    max_workers: int

    def smoke_output_dir(self) -> Path:
        path = self.output_dir / "smoke_test"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def smoke_data_dir(self) -> Path:
        path = self.data_dir / "smoke_test"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def smoke_scratch_dir(self) -> Path:
        path = self.scratch_dir / "smoke_test"
        path.mkdir(parents=True, exist_ok=True)
        return path


def get_code_dir() -> Path:
    """Return the repository root directory containing src/ and .env."""
    return Path(__file__).resolve().parents[2]


def cap_workers(requested: int | None) -> int:
    """Clamp worker count into [1, MAX_WORKERS_HARD_CAP]; disallow <= 0 (e.g. -1)."""
    if requested is None:
        return MAX_WORKERS_HARD_CAP
    if requested <= 0:
        raise ValueError(
            f"Worker count must be >= 1 (received {requested}). "
            f"n_jobs=-1 is forbidden; cap at <= {MAX_WORKERS_HARD_CAP}."
        )
    return min(int(requested), MAX_WORKERS_HARD_CAP)


def load_paths(
    env_file: Path | str | None = None,
    *,
    create_dirs: bool = True,
    override: bool = False,
) -> WorkspacePaths:
    """Load and validate workspace paths from .env using python-dotenv."""
    code_dir = get_code_dir()
    resolved_env = Path(env_file) if env_file is not None else code_dir / ".env"
    if not resolved_env.is_file():
        raise FileNotFoundError(
            f"Missing .env file at {resolved_env}. Copy .env.example to .env and configure paths."
        )

    load_dotenv(dotenv_path=resolved_env, override=override)

    missing = [key for key in REQUIRED_ENV_VARS if not os.environ.get(key)]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s) in {resolved_env}: {', '.join(missing)}"
        )

    raw_workers = os.environ.get("MAX_WORKERS", str(MAX_WORKERS_HARD_CAP))
    try:
        parsed_workers = int(raw_workers)
    except ValueError as exc:
        raise ValueError(f"MAX_WORKERS must be an integer, got {raw_workers!r}") from exc

    workers = cap_workers(parsed_workers)

    paths = WorkspacePaths(
        code_dir=code_dir,
        dreamt_dir=Path(os.environ["DREAMT_DIR"]).expanduser().resolve(),
        mesa_dir=Path(os.environ["MESA_DIR"]).expanduser().resolve(),
        data_dir=Path(os.environ["DATA_DIR"]).expanduser().resolve(),
        scratch_dir=Path(os.environ["SCRATCH_DIR"]).expanduser().resolve(),
        output_dir=Path(os.environ["OUTPUT_DIR"]).expanduser().resolve(),
        dgx_results_dir=Path(os.environ["DGX_RESULTS_DIR"]).expanduser().resolve(),
        max_workers=workers,
    )

    if create_dirs:
        for d in (
            paths.data_dir,
            paths.data_dir / "features",
            paths.data_dir / "splits",
            paths.data_dir / "models",
            paths.data_dir / "smoke_test",
            paths.scratch_dir,
            paths.scratch_dir / "tmp",
            paths.scratch_dir / "smoke_test",
            paths.output_dir,
            paths.output_dir / "figures",
            paths.output_dir / "tables",
            paths.output_dir / "reports",
            paths.output_dir / "smoke_test",
            paths.dgx_results_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    return paths
