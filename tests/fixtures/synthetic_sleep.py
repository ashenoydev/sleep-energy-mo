"""Deterministic synthetic DREAMT (64 Hz) and MESA actigraphy+PPG fixtures."""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

DREAMT_FS_HZ = 64
DREAMT_STAGES = ("P", "W", "N1", "N2", "N3", "R")
DREAMT_COLUMNS = (
    "TIMESTAMP",
    "BVP",
    "ACC_X",
    "ACC_Y",
    "ACC_Z",
    "EDA",
    "TEMP",
    "Sleep_Stage",
)


def make_synthetic_dreamt_records(
    subject_id: str = "S001",
    *,
    duration_sec: int = 180,
    fs_hz: int = DREAMT_FS_HZ,
    seed: int = 42,
    leading_p_offset_samples: int = 0,
) -> dict[str, Any]:
    """Generate deterministic DREAMT-like 64 Hz records (ACC in 1/64 g, leading 'P' stage)."""
    rng = random.Random(f"{seed}:{subject_id}")
    n_samples = duration_sec * fs_hz
    stage_block = max(1, n_samples // len(DREAMT_STAGES))

    rows: list[dict[str, Any]] = []
    # Optional partial leading 'P' remainder simulating real DREAMT PSG epoch phase offset.
    for i in range(leading_p_offset_samples):
        t = i / fs_hz
        rows.append(
            {
                "TIMESTAMP": round(t, 6),
                "BVP": round(math.sin(2.0 * math.pi * 1.05 * t), 5),
                "ACC_X": 0,
                "ACC_Y": 0,
                "ACC_Z": 64,
                "EDA": 1.2,
                "TEMP": 33.2,
                "Sleep_Stage": "P",
            }
        )

    for i in range(n_samples):
        t = (i + leading_p_offset_samples) / fs_hz
        stage_idx = min(i // stage_block, len(DREAMT_STAGES) - 1)
        stage = DREAMT_STAGES[stage_idx]
        hr_hz = 1.05 if stage in ("P", "W") else (0.92 if stage == "R" else 0.85)
        bvp = round(math.sin(2.0 * math.pi * hr_hz * t) + 0.05 * rng.gauss(0.0, 1.0), 5)

        motion_amp = 10.0 if stage == "W" else (2.5 if stage == "R" else 0.8)
        # Accelerometer units: 1/64 g (gravity ~64 on Z axis when supine).
        acc_x = int(round(motion_amp * math.sin(2.0 * math.pi * 0.25 * t) + rng.gauss(0, 0.5)))
        acc_y = int(round(motion_amp * math.cos(2.0 * math.pi * 0.20 * t) + rng.gauss(0, 0.5)))
        acc_z = int(round(64.0 + 0.5 * motion_amp * math.sin(2.0 * math.pi * 0.1 * t)))

        eda = round(max(0.05, 1.2 + 0.15 * math.sin(2.0 * math.pi * 0.01 * t) + 0.01 * rng.gauss(0, 1)), 5)
        temp = round(33.2 + 0.08 * math.sin(2.0 * math.pi * 0.002 * t) + 0.01 * rng.gauss(0, 1), 4)

        rows.append(
            {
                "TIMESTAMP": round(t, 6),
                "BVP": bvp,
                "ACC_X": acc_x,
                "ACC_Y": acc_y,
                "ACC_Z": acc_z,
                "EDA": eda,
                "TEMP": temp,
                "Sleep_Stage": stage,
            }
        )

    participant_info = {
        "SID": subject_id,
        "AGE": 35 + (rng.randint(0, 30)),
        "GENDER": rng.choice(["M", "F"]),
        "BMI": round(21.0 + rng.random() * 10.0, 1),
        "AHI": round(rng.random() * 25.0, 1),
    }

    return {
        "subject_id": subject_id,
        "fs_hz": fs_hz,
        "columns": list(DREAMT_COLUMNS),
        "rows": rows,
        "participant_info": participant_info,
    }


def write_synthetic_dreamt_dataset(
    root_dir: Path | str,
    *,
    subject_ids: tuple[str, ...] = ("S001", "S002"),
    duration_sec: int = 180,
    seed: int = 42,
    leading_p_offset_samples: int = 0,
) -> dict[str, Any]:
    """Write synthetic DREAMT CSVs and mock participant_info.csv under root_dir."""
    root = Path(root_dir)
    data_64hz = root / "data_64Hz"
    data_64hz.mkdir(parents=True, exist_ok=True)

    participants: list[dict[str, Any]] = []
    signal_files: list[Path] = []
    for sid in subject_ids:
        payload = make_synthetic_dreamt_records(
            sid,
            duration_sec=duration_sec,
            seed=seed,
            leading_p_offset_samples=leading_p_offset_samples,
        )
        csv_path = data_64hz / f"{sid}_whole_df.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=DREAMT_COLUMNS)
            writer.writeheader()
            writer.writerows(payload["rows"])
        signal_files.append(csv_path)
        participants.append(payload["participant_info"])

    info_path = root / "participant_info.csv"
    info_cols = ["SID", "AGE", "GENDER", "BMI", "AHI"]
    with open(info_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=info_cols)
        writer.writeheader()
        writer.writerows(participants)

    return {
        "root_dir": root,
        "participant_info_csv": info_path,
        "signal_files": signal_files,
        "subjects": list(subject_ids),
    }


def make_synthetic_mesa_fixture(
    subject_id: str = "mesa-0001",
    *,
    n_epochs: int = 60,
    epoch_sec: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic synthetic MESA actigraphy + PPG epoch fixture."""
    rng = random.Random(f"mesa:{seed}:{subject_id}")
    stages = ("W", "N1", "N2", "N3", "R")
    rows: list[dict[str, Any]] = []
    for idx in range(n_epochs):
        stage = stages[(idx // max(1, n_epochs // len(stages))) % len(stages)]
        activity = int(round(max(0.0, (120.0 if stage == "W" else 12.0) + rng.gauss(0.0, 5.0))))
        hr_bpm = round((72.0 if stage == "W" else 58.0) + rng.gauss(0.0, 2.5), 2)
        ppg_snr_db = round(14.0 + rng.gauss(0.0, 1.8), 2)
        rows.append(
            {
                "subject_id": subject_id,
                "epoch_idx": idx,
                "timestamp_sec": idx * epoch_sec,
                "activity_count": activity,
                "ppg_hr_bpm": hr_bpm,
                "ppg_snr_db": ppg_snr_db,
                "sleep_stage": stage,
            }
        )
    return {
        "subject_id": subject_id,
        "epoch_sec": epoch_sec,
        "n_epochs": n_epochs,
        "rows": rows,
    }
