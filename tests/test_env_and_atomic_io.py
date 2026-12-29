"""Phase 0 verification tests: .env loading, worker cap, .stignore, fixtures, atomic IO."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.io_atomic import atomic_save_bytes, atomic_save_json  # noqa: E402
from src.utils.seeding import configure_gpu_memory, seed_everything  # noqa: E402
from tests.fixtures.synthetic_sleep import (  # noqa: E402
    DREAMT_COLUMNS,
    make_synthetic_dreamt_records,
    make_synthetic_mesa_fixture,
    write_synthetic_dreamt_dataset,
)


def test_stignore_files_present_and_valid() -> None:
    required_entries = {".git/", ".venv/", "__pycache__/", "*.pyc", ".env", "*.tmp"}
    roots = [
        REPO_ROOT,
        Path("/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO"),
        Path("/data/shenoy_workspace/Syncthing/Heavy_Data/SleepEnergyMO"),
    ]
    for root in roots:
        stignore = root / ".stignore"
        assert stignore.is_file(), f"Missing .stignore at {stignore}"
        lines = {line.strip() for line in stignore.read_text(encoding="utf-8").splitlines() if line.strip()}
        assert required_entries.issubset(lines), f"Missing entries in {stignore}: {required_entries - lines}"


def test_env_loading_and_worker_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    paths_mod = pytest.importorskip("src.utils.paths", reason="Requires python-dotenv installed in venv")
    monkeypatch.setenv("MAX_WORKERS", "64")
    paths = paths_mod.load_paths(override=False)
    assert paths.max_workers <= 16
    assert paths.max_workers == 16
    assert paths.code_dir == REPO_ROOT
    assert paths.dreamt_dir.exists()
    assert paths.mesa_dir.exists()

    with pytest.raises(ValueError):
        paths_mod.cap_workers(-1)
    with pytest.raises(ValueError):
        paths_mod.cap_workers(0)


def test_atomic_save_bytes_and_json_roundtrip(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    dest_bin = tmp_path / "out" / "sample.bin"
    dest_json = tmp_path / "out" / "sample.json"

    payload = b"sleep-energy-mo-atomic-check"
    atomic_save_bytes(payload, dest_bin, scratch)
    assert dest_bin.is_file()
    assert dest_bin.read_bytes() == payload
    assert list((scratch / "tmp").glob("*.tmp")) == []

    data = {"project": "SleepEnergyMO", "phase": 0, "max_workers": 16}
    atomic_save_json(data, dest_json, scratch)
    assert dest_json.is_file()
    assert json.loads(dest_json.read_text(encoding="utf-8")) == data
    assert list((scratch / "tmp").glob("*.tmp")) == []

    # Explicit cleanup of temp files created by this test.
    dest_bin.unlink(missing_ok=True)
    dest_json.unlink(missing_ok=True)


def test_synthetic_dreamt_and_mesa_fixtures(tmp_path: Path) -> None:
    dreamt = make_synthetic_dreamt_records("S001", duration_sec=12, seed=42)
    assert dreamt["fs_hz"] == 64
    assert tuple(dreamt["columns"]) == DREAMT_COLUMNS
    assert len(dreamt["rows"]) == 12 * 64
    stages = {r["Sleep_Stage"] for r in dreamt["rows"]}
    assert stages == {"P", "W", "N1", "N2", "N3", "R"}
    assert dreamt["rows"][0]["Sleep_Stage"] == "P"
    assert {"SID", "AGE", "GENDER", "BMI", "AHI"}.issubset(dreamt["participant_info"].keys())

    ds = write_synthetic_dreamt_dataset(tmp_path / "dreamt_synth", subject_ids=("S001", "S002"), duration_sec=6)
    assert ds["participant_info_csv"].is_file()
    assert len(ds["signal_files"]) == 2

    mesa = make_synthetic_mesa_fixture("mesa-0001", n_epochs=20, seed=42)
    assert mesa["n_epochs"] == 20
    assert len(mesa["rows"]) == 20
    assert {"activity_count", "ppg_hr_bpm", "ppg_snr_db", "sleep_stage"}.issubset(mesa["rows"][0].keys())


def test_seeding_and_gpu_guardrail() -> None:
    seed_everything(42)
    info = configure_gpu_memory(0.85)
    assert isinstance(info, dict)
    assert "cuda_available" in info
