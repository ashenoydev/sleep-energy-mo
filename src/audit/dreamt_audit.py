"""Leak-free DREAMT v2.2.0 dataset, demographic, alignment, and signal-health audit."""
from __future__ import annotations

import logging
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.label_maps import (
    NATIVE_SLEEP_STAGES,
    NATIVE_VALID_STAGES,
    is_strippable_leading_stage,
    normalize_stage_token,
)
from src.utils.io_atomic import atomic_save_bytes, atomic_save_json
from src.utils.paths import cap_workers

LOGGER = logging.getLogger(__name__)

REQUIRED_SIGNAL_COLS: tuple[str, ...] = ("BVP", "ACC_X", "ACC_Y", "ACC_Z", "EDA", "TEMP")
REQUIRED_NATIVE_STAGES: tuple[str, ...] = ("W", "N1", "N2", "N3", "R")


def discover_dreamt_files(dreamt_dir: Path | str) -> tuple[Path, list[Path]]:
    """Auto-detect 64 Hz DREAMT CSV files in data_64Hz/ or root."""
    root = Path(dreamt_dir)
    if not root.exists():
        raise FileNotFoundError(f"DREAMT directory does not exist: {root}")

    candidate_dir = root / "data_64Hz" if (root / "data_64Hz").is_dir() else root
    whole_files = sorted(candidate_dir.glob("*_whole_df.csv"))
    if whole_files:
        return candidate_dir, whole_files

    fallback_csvs = sorted(
        p for p in candidate_dir.glob("*.csv") if p.name.lower() != "participant_info.csv"
    )
    if not fallback_csvs:
        raise FileNotFoundError(f"No DREAMT 64 Hz CSV files found under {candidate_dir}")
    return candidate_dir, fallback_csvs


def extract_subject_id(csv_path: Path) -> str:
    """Standardize subject ID from CSV filename (e.g., S002_whole_df.csv -> S002)."""
    stem = csv_path.stem
    stem = re.sub(r"_whole_df$", "", stem, flags=re.IGNORECASE)
    return stem.strip().upper()


def _parse_numeric(val: object) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return fval if math.isfinite(fval) else float("nan")
    text = str(val).strip().rstrip("%").strip()
    if text == "" or text.lower() in {"na", "n/a", "nan", "none", "null", "unknown"}:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _bin_value(value: float, edges: list[float], labels: list[str] | None = None) -> str:
    if not math.isfinite(value):
        return "missing"
    for idx in range(len(edges) - 1):
        low, high = float(edges[idx]), float(edges[idx + 1])
        is_last = idx == len(edges) - 2
        if (low <= value < high) or (is_last and low <= value <= high):
            if labels and idx < len(labels):
                return str(labels[idx])
            return f"[{low},{high})"
    return "out_of_range"


def _has_text_flag(text: str, patterns: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(p in low for p in patterns)


def parse_participant_info(
    dreamt_dir: Path | str,
    equity_bins: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse participant_info.csv and standardize clinical/OSA/demographic columns."""
    root = Path(dreamt_dir)
    info_path = root / "participant_info.csv"
    audit: dict[str, Any] = {
        "path": str(info_path),
        "exists": info_path.is_file(),
        "raw_columns": [],
        "missing_expected_columns": [],
        "row_count": 0,
    }
    if not info_path.is_file():
        audit["missing_expected_columns"] = [
            "subject_id",
            "age",
            "sex",
            "bmi",
            "ahi",
            "oahi",
            "mean_sao2_pct",
            "arousal_index",
            "medical_history",
            "sleep_disorders",
        ]
        LOGGER.warning("participant_info.csv not found at %s", info_path)
        return pd.DataFrame(columns=["subject_id"]), audit

    raw_df = pd.read_csv(info_path)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    audit["raw_columns"] = list(raw_df.columns)
    audit["row_count"] = int(len(raw_df))

    col_lookup = {c.lower(): c for c in raw_df.columns}

    def _pick(*candidates: str) -> str | None:
        for cand in candidates:
            if cand.lower() in col_lookup:
                return col_lookup[cand.lower()]
        return None

    col_map = {
        "subject_id": _pick("SID", "subject_id", "SUBJECT_ID", "ID"),
        "age": _pick("AGE", "age"),
        "sex": _pick("GENDER", "SEX", "gender", "sex"),
        "bmi": _pick("BMI", "bmi"),
        "ahi": _pick("AHI", "ahi"),
        "oahi": _pick("OAHI", "oahi"),
        "mean_sao2_pct": _pick("Mean_SaO2", "MEAN_SAO2", "mean_sao2", "SaO2"),
        "arousal_index": _pick("Arousal Index", "AROUSAL_INDEX", "arousal_index"),
        "medical_history": _pick("MEDICAL_HISTORY", "medical_history"),
        "sleep_disorders": _pick("Sleep_Disorders", "SLEEP_DISORDERS", "sleep_disorders"),
    }

    missing_cols = [k for k, v in col_map.items() if v is None]
    audit["missing_expected_columns"] = missing_cols
    if missing_cols:
        LOGGER.warning("Missing expected participant_info columns: %s", missing_cols)

    out = pd.DataFrame(index=raw_df.index)
    if col_map["subject_id"] is None:
        raise ValueError(f"participant_info.csv missing subject ID column (SID): {raw_df.columns}")

    out["subject_id"] = raw_df[col_map["subject_id"]].astype(str).str.strip().str.upper()

    for num_col in ("age", "bmi", "ahi", "oahi", "mean_sao2_pct", "arousal_index"):
        src = col_map[num_col]
        if src is not None:
            out[num_col] = raw_df[src].map(_parse_numeric).astype(float)
        else:
            out[num_col] = np.nan

    if col_map["sex"] is not None:
        out["sex"] = (
            raw_df[col_map["sex"]]
            .fillna("missing")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": "missing", "NAN": "missing"})
        )
    else:
        out["sex"] = "missing"

    for txt_col in ("medical_history", "sleep_disorders"):
        src = col_map[txt_col]
        if src is not None:
            out[txt_col] = raw_df[src].fillna("").astype(str).str.strip()
        else:
            out[txt_col] = ""

    combined_txt = (out["medical_history"] + " " + out["sleep_disorders"]).astype(str)
    out["flag_osa_text"] = combined_txt.map(
        lambda s: _has_text_flag(s, ("osa", "sleep apnea", "obstructive apnea"))
    )
    out["flag_ahi_ge5"] = out["ahi"].map(lambda v: bool(v >= 5.0) if math.isfinite(v) else False)
    out["flag_ahi_ge15"] = out["ahi"].map(lambda v: bool(v >= 15.0) if math.isfinite(v) else False)
    out["flag_ahi_ge30"] = out["ahi"].map(lambda v: bool(v >= 30.0) if math.isfinite(v) else False)

    bins_cfg = equity_bins or {}
    ahi_edges = [float(x) for x in bins_cfg.get("ahi_edges", [0, 5, 15, 30, float("inf")])]
    ahi_labels = bins_cfg.get(
        "ahi_labels", ["normal_lt5", "mild_5_15", "moderate_15_30", "severe_ge30"]
    )
    age_edges = [float(x) for x in bins_cfg.get("age_edges", [0, 45, 60, float("inf")])]
    age_labels = bins_cfg.get("age_labels", ["young_lt45", "mid_45_60", "older_ge60"])

    out["ahi_bin"] = out["ahi"].map(lambda v: _bin_value(v, ahi_edges, ahi_labels))
    out["age_bin"] = out["age"].map(lambda v: _bin_value(v, age_edges, age_labels))

    return out, audit


def strip_leading_preparation_epochs(epoch_stages: list[str]) -> tuple[int, dict[str, int]]:
    """Find first epoch index after contiguous leading 'P' or 'Missing'/'NaN' epochs."""
    lead_p = 0
    lead_missing = 0
    start_idx = 0
    for idx, raw_stage in enumerate(epoch_stages):
        norm = normalize_stage_token(raw_stage)
        if is_strippable_leading_stage(norm):
            if norm == "P":
                lead_p += 1
            else:
                lead_missing += 1
            start_idx = idx + 1
        else:
            break
    return start_idx, {
        "leading_p_epochs_dropped": lead_p,
        "leading_missing_epochs_dropped": lead_missing,
    }


def compute_psg_reference_metrics(valid_stages: list[str], epoch_sec: int = 30) -> dict[str, Any]:
    """Compute PSG summary metrics (TST, SE, WASO, SOL, REM%, N3%) on ordered valid epochs."""
    n_valid = len(valid_stages)
    counts = {s: 0 for s in NATIVE_VALID_STAGES}
    for s in valid_stages:
        if s in counts:
            counts[s] += 1

    sleep_indices = [i for i, s in enumerate(valid_stages) if s in NATIVE_SLEEP_STAGES]
    n_sleep = len(sleep_indices)
    tib_min = n_valid * epoch_sec / 60.0
    tst_min = n_sleep * epoch_sec / 60.0
    se_pct = (100.0 * tst_min / tib_min) if tib_min > 0 else float("nan")

    if sleep_indices:
        first_sleep = sleep_indices[0]
        last_sleep = sleep_indices[-1]
        sol_epochs = sum(1 for s in valid_stages[:first_sleep] if s == "W")
        waso_epochs = sum(1 for s in valid_stages[first_sleep : last_sleep + 1] if s == "W")
        sol_min = sol_epochs * epoch_sec / 60.0
        waso_min = waso_epochs * epoch_sec / 60.0
    else:
        sol_min = float("nan")
        waso_min = float("nan")

    def _pct_of_tst(n: int) -> float:
        return (100.0 * n / n_sleep) if n_sleep > 0 else float("nan")

    return {
        "n_valid_epochs": n_valid,
        "n_sleep_epochs": n_sleep,
        "tib_min": round(tib_min, 3),
        "tst_min": round(tst_min, 3),
        "se_pct": round(se_pct, 3) if math.isfinite(se_pct) else float("nan"),
        "sol_min": round(sol_min, 3) if math.isfinite(sol_min) else float("nan"),
        "waso_min": round(waso_min, 3) if math.isfinite(waso_min) else float("nan"),
        "wake_pct_tib": round((100.0 * counts["W"] / n_valid) if n_valid > 0 else float("nan"), 3),
        "n1_pct_tst": round(_pct_of_tst(counts["N1"]), 3),
        "n2_pct_tst": round(_pct_of_tst(counts["N2"]), 3),
        "light_pct_tst": round(_pct_of_tst(counts["N1"] + counts["N2"]), 3),
        "n3_pct_tst": round(_pct_of_tst(counts["N3"]), 3),
        "rem_pct_tst": round(_pct_of_tst(counts["R"]), 3),
        "has_n3": counts["N3"] > 0,
        "stage_counts": counts,
    }


def _epoch_majority_stage(window_tokens: np.ndarray) -> tuple[str, bool]:
    """Return normalized mode stage token and whether the epoch contains mixed stages."""
    vals, counts = np.unique(window_tokens, return_counts=True)
    mixed = len(vals) > 1
    best_idx = int(np.argmax(counts))
    return str(vals[best_idx]), mixed


def audit_single_subject(
    csv_path: str,
    *,
    fs_hz: int = 64,
    epoch_sec: int = 30,
    signal_columns: tuple[str, ...] = REQUIRED_SIGNAL_COLS,
    flatline_std_eps: float = 1e-6,
    saturation_bounds: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Audit a single DREAMT 64 Hz CSV without silent imputation."""
    path = Path(csv_path)
    subject_id = extract_subject_id(path)
    samples_per_epoch = fs_hz * epoch_sec

    header_cols = list(pd.read_csv(path, nrows=0).columns)
    missing_cols = [c for c in (*signal_columns, "Sleep_Stage") if c not in header_cols]
    if missing_cols:
        raise ValueError(f"Subject {subject_id} ({path.name}) missing required columns: {missing_cols}")

    usecols = list(dict.fromkeys([*signal_columns, "Sleep_Stage"]))
    df = pd.read_csv(path, usecols=usecols)

    n_rows = int(len(df))
    if n_rows < samples_per_epoch:
        raise ValueError(
            f"Subject {subject_id} has {n_rows} samples (< {samples_per_epoch} samples/epoch)."
        )

    raw_stage_series = df["Sleep_Stage"].to_numpy(dtype=object)
    norm_tokens = np.fromiter(
        (normalize_stage_token(tok) for tok in raw_stage_series),
        dtype=object,
        count=n_rows,
    )

    # Detect PSG 30 s epoch phase offset relative to sample 0.
    change_indices = np.flatnonzero(norm_tokens[1:] != norm_tokens[:-1]) + 1
    if change_indices.size > 0:
        trans_mods, trans_mod_counts = np.unique(
            change_indices % samples_per_epoch, return_counts=True
        )
        n_unique_transition_mods = int(trans_mods.size)
        mode_transition_mod = int(trans_mods[int(np.argmax(trans_mod_counts))])
    else:
        n_unique_transition_mods = 0
        mode_transition_mod = 0

    non_p_indices = np.flatnonzero(norm_tokens != "P")
    if non_p_indices.size > 0:
        first_non_p_sample = int(non_p_indices[0])
    else:
        first_non_p_sample = n_rows

    if first_non_p_sample > 0:
        psg_epoch_offset_samples = first_non_p_sample % samples_per_epoch
    elif change_indices.size > 0:
        psg_epoch_offset_samples = mode_transition_mod
    else:
        psg_epoch_offset_samples = 0

    leading_remainder_samples = psg_epoch_offset_samples
    n_total_epochs = (n_rows - psg_epoch_offset_samples) // samples_per_epoch
    trailing_remainder_samples = (n_rows - psg_epoch_offset_samples) % samples_per_epoch
    remainder_samples = leading_remainder_samples + trailing_remainder_samples

    if n_total_epochs == 0:
        raise ValueError(
            f"Subject {subject_id} has {n_rows} samples with offset {psg_epoch_offset_samples} "
            f"(< {samples_per_epoch} samples/epoch)."
        )

    aligned_start = psg_epoch_offset_samples
    aligned_end = aligned_start + n_total_epochs * samples_per_epoch
    epoch_token_matrix = norm_tokens[aligned_start:aligned_end].reshape(
        n_total_epochs, samples_per_epoch
    )

    epoch_stages: list[str] = []
    n_mixed_epochs = 0
    for ep_idx in range(n_total_epochs):
        st, is_mixed = _epoch_majority_stage(epoch_token_matrix[ep_idx])
        epoch_stages.append(st)
        if is_mixed:
            n_mixed_epochs += 1

    start_idx, strip_counts = strip_leading_preparation_epochs(epoch_stages)
    post_strip = epoch_stages[start_idx:]

    interior_p = 0
    interior_missing = 0
    unknown_tokens: set[str] = set()
    valid_epoch_indices: list[int] = []
    valid_stages: list[str] = []

    for rel_idx, st in enumerate(post_strip):
        abs_ep = start_idx + rel_idx
        if st in NATIVE_VALID_STAGES:
            valid_epoch_indices.append(abs_ep)
            valid_stages.append(st)
        elif st == "P":
            interior_p += 1
        elif st == "Missing":
            interior_missing += 1
        else:
            unknown_tokens.add(st)

    psg_metrics = compute_psg_reference_metrics(valid_stages, epoch_sec=epoch_sec)

    # Signal health strictly on raw (un-imputed) samples inside phase-aligned valid epochs.
    bounds = saturation_bounds or {}
    signal_health: dict[str, dict[str, float]] = {}
    valid_ep_arr = np.asarray(valid_epoch_indices, dtype=np.int64)

    for col in signal_columns:
        raw_vals = pd.to_numeric(
            df[col].iloc[aligned_start:aligned_end], errors="coerce"
        ).to_numpy(dtype=np.float64)
        ep_mat = raw_vals.reshape(n_total_epochs, samples_per_epoch)
        valid_mat = ep_mat[valid_ep_arr] if len(valid_ep_arr) > 0 else ep_mat[:0]
        total_valid_samples = int(valid_mat.size)

        if total_valid_samples == 0:
            signal_health[col] = {
                "missing_pct": float("nan"),
                "flatline_pct": float("nan"),
                "saturation_pct": float("nan"),
                "zero_pct": float("nan"),
            }
            continue

        finite_mask = np.isfinite(valid_mat)
        missing_pct = 100.0 * float(np.sum(~finite_mask)) / total_valid_samples
        finite_vals = valid_mat[finite_mask]
        zero_pct = (
            100.0 * float(np.sum(finite_vals == 0.0)) / finite_vals.size
            if finite_vals.size > 0
            else float("nan")
        )

        # Per-epoch flatline detection over finite samples (no silent imputation).
        flat_epochs = 0
        for row in valid_mat:
            rf = row[np.isfinite(row)]
            if rf.size >= 2 and float(np.std(rf)) <= flatline_std_eps:
                flat_epochs += 1
        flatline_pct = 100.0 * flat_epochs / valid_mat.shape[0]

        sat_pct = float("nan")
        if col in bounds and len(bounds[col]) == 2 and finite_vals.size > 0:
            low, high = float(bounds[col][0]), float(bounds[col][1])
            sat_count = int(np.sum((finite_vals <= low) | (finite_vals >= high)))
            sat_pct = 100.0 * sat_count / finite_vals.size

        signal_health[col] = {
            "missing_pct": round(missing_pct, 4),
            "flatline_pct": round(flatline_pct, 4),
            "saturation_pct": round(sat_pct, 4) if math.isfinite(sat_pct) else float("nan"),
            "zero_pct": round(zero_pct, 4) if math.isfinite(zero_pct) else float("nan"),
        }

    # Check if any sample in valid epochs has NaN (verifies we never silently filled).
    any_missing_signal = any(
        math.isfinite(v["missing_pct"]) and v["missing_pct"] > 0.0 for v in signal_health.values()
    )

    flat_record: dict[str, Any] = {
        "subject_id": subject_id,
        "csv_file": path.name,
        "n_rows": n_rows,
        "samples_per_epoch": samples_per_epoch,
        "first_non_p_sample": first_non_p_sample,
        "psg_epoch_offset_samples": psg_epoch_offset_samples,
        "leading_remainder_samples": leading_remainder_samples,
        "trailing_remainder_samples": trailing_remainder_samples,
        "remainder_samples": remainder_samples,
        "n_unique_transition_mods": n_unique_transition_mods,
        "n_total_epochs": n_total_epochs,
        "n_mixed_epochs": n_mixed_epochs,
        "leading_p_epochs_dropped": strip_counts["leading_p_epochs_dropped"],
        "leading_missing_epochs_dropped": strip_counts["leading_missing_epochs_dropped"],
        "interior_p_epochs_excluded": interior_p,
        "interior_missing_epochs_excluded": interior_missing,
        "unknown_stage_tokens": sorted(unknown_tokens),
        "n_valid_epochs": psg_metrics["n_valid_epochs"],
        "n_sleep_epochs": psg_metrics["n_sleep_epochs"],
        "tib_min": psg_metrics["tib_min"],
        "tst_min": psg_metrics["tst_min"],
        "se_pct": psg_metrics["se_pct"],
        "sol_min": psg_metrics["sol_min"],
        "waso_min": psg_metrics["waso_min"],
        "wake_pct_tib": psg_metrics["wake_pct_tib"],
        "n1_pct_tst": psg_metrics["n1_pct_tst"],
        "n2_pct_tst": psg_metrics["n2_pct_tst"],
        "light_pct_tst": psg_metrics["light_pct_tst"],
        "n3_pct_tst": psg_metrics["n3_pct_tst"],
        "rem_pct_tst": psg_metrics["rem_pct_tst"],
        "has_n3": psg_metrics["has_n3"],
        "stage_W": psg_metrics["stage_counts"]["W"],
        "stage_N1": psg_metrics["stage_counts"]["N1"],
        "stage_N2": psg_metrics["stage_counts"]["N2"],
        "stage_N3": psg_metrics["stage_counts"]["N3"],
        "stage_R": psg_metrics["stage_counts"]["R"],
        "any_missing_signal": any_missing_signal,
    }
    for col, stats in signal_health.items():
        flat_record[f"{col}_missing_pct"] = stats["missing_pct"]
        flat_record[f"{col}_flatline_pct"] = stats["flatline_pct"]
        flat_record[f"{col}_saturation_pct"] = stats["saturation_pct"]
        flat_record[f"{col}_zero_pct"] = stats["zero_pct"]

    return flat_record


def _audit_worker(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    csv_path, kwargs = args
    return audit_single_subject(csv_path, **kwargs)


def run_audit(
    *,
    dreamt_dir: Path | str,
    output_dir: Path | str,
    scratch_dir: Path | str,
    cfg: dict[str, Any],
    max_workers: int | None = None,
    smoke_test: bool = False,
    limit_subjects: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run DREAMT v2.2.0 audit and save summary JSON + subject inventory CSV."""
    t0 = time.perf_counter()
    fs_hz = int(cfg.get("fs_hz", 64))
    epoch_sec = int(cfg.get("epoch_sec", 30))
    samples_per_epoch = int(cfg.get("samples_per_epoch", fs_hz * epoch_sec))
    if samples_per_epoch != fs_hz * epoch_sec:
        raise ValueError(
            f"Config mismatch: samples_per_epoch={samples_per_epoch} != fs_hz*epoch_sec={fs_hz*epoch_sec}"
        )

    signal_columns = tuple(cfg.get("signal_columns", REQUIRED_SIGNAL_COLS))
    health_cfg = cfg.get("signal_health", {}) or {}
    flatline_std_eps = float(health_cfg.get("flatline_std_eps", 1e-6))
    saturation_bounds = health_cfg.get("saturation_bounds", {}) or {}
    flagged_subjects = [str(s).strip().upper() for s in cfg.get("flagged_subjects_to_audit", [])]
    expected_subjects = int(cfg.get("expected_subjects", 100))
    expected_valid_approx = int(cfg.get("expected_valid_epochs_approx", 80096))
    required_stages = tuple(
        cfg.get("stage_handling", {}).get("required_native_stages", REQUIRED_NATIVE_STAGES)
    )

    workers = cap_workers(max_workers if max_workers is not None else cfg.get("max_workers", 16))
    data_dir, csv_files = discover_dreamt_files(dreamt_dir)
    if limit_subjects is not None:
        if limit_subjects <= 0:
            raise ValueError(f"limit_subjects must be > 0, got {limit_subjects}")
        csv_files = csv_files[:limit_subjects]

    LOGGER.info(
        "Auditing %d DREAMT 64 Hz files from %s (smoke_test=%s, max_workers=%d)",
        len(csv_files),
        data_dir,
        smoke_test,
        workers,
    )

    worker_kwargs = {
        "fs_hz": fs_hz,
        "epoch_sec": epoch_sec,
        "signal_columns": signal_columns,
        "flatline_std_eps": flatline_std_eps,
        "saturation_bounds": saturation_bounds,
    }

    if len(csv_files) <= 2 or workers == 1:
        records = [audit_single_subject(str(p), **worker_kwargs) for p in csv_files]
    else:
        tasks = [(str(p), worker_kwargs) for p in csv_files]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            records = list(pool.map(_audit_worker, tasks))

    subj_df = pd.DataFrame(records).sort_values("subject_id").reset_index(drop=True)

    # Merge participant_info.csv demographics & OSA flags.
    demo_df, demo_audit = parse_participant_info(
        dreamt_dir,
        equity_bins=cfg.get("clinical_equity_bins"),
    )
    if not demo_df.empty:
        inventory_df = subj_df.merge(demo_df, on="subject_id", how="left")
    else:
        inventory_df = subj_df.copy()

    # Validate native stage presence across the cohort.
    stage_totals = {st: int(inventory_df[f"stage_{st}"].sum()) for st in NATIVE_VALID_STAGES}
    missing_native_stages = [st for st in ("N1", "N2", "N3") if stage_totals.get(st, 0) == 0]
    if missing_native_stages and not smoke_test:
        raise ValueError(
            f"Required native sleep stage(s) completely absent from DREAMT cohort: {missing_native_stages}. "
            f"Stage totals: {stage_totals}"
        )

    missing_required_all = [st for st in required_stages if stage_totals.get(st, 0) == 0]

    # Audit flagged subjects (S027, S048, S077) explicitly.
    flagged_audit: dict[str, Any] = {}
    for sid in flagged_subjects:
        sub = inventory_df[inventory_df["subject_id"] == sid]
        if sub.empty:
            flagged_audit[sid] = {"present_in_audit": False}
            continue
        row = sub.iloc[0]
        flagged_audit[sid] = {
            "present_in_audit": True,
            "n_valid_epochs": int(row["n_valid_epochs"]),
            "leading_p_epochs_dropped": int(row["leading_p_epochs_dropped"]),
            "has_n3": bool(row["has_n3"]),
            "ahi": None if pd.isna(row.get("ahi")) else float(row.get("ahi")),
            "signal_health": {
                col: {
                    "missing_pct": float(row[f"{col}_missing_pct"]),
                    "flatline_pct": float(row[f"{col}_flatline_pct"]),
                    "saturation_pct": float(row[f"{col}_saturation_pct"]),
                }
                for col in signal_columns
            },
        }
        LOGGER.info("Flagged subject audit %s: %s", sid, flagged_audit[sid])

    total_valid_epochs = int(inventory_df["n_valid_epochs"].sum())
    n_subjects = int(len(inventory_df))
    elapsed_sec = round(time.perf_counter() - t0, 3)

    summary: dict[str, Any] = {
        "dataset": cfg.get("dataset", "dreamt_v2_2_0"),
        "cohort_description": "clinical_apnea_lab_patients",
        "smoke_test": smoke_test,
        "data_dir": str(data_dir),
        "fs_hz": fs_hz,
        "epoch_sec": epoch_sec,
        "samples_per_epoch": samples_per_epoch,
        "acc_unit_scale": cfg.get("acc_unit_scale", "1/64 g"),
        "no_silent_imputation": True,
        "map_preparation_to_wake": False,
        "n_subjects": n_subjects,
        "expected_subjects": expected_subjects,
        "subject_count_matches_expected": n_subjects == expected_subjects,
        "total_valid_epochs": total_valid_epochs,
        "expected_valid_epochs_approx": expected_valid_approx,
        "total_leading_p_epochs_dropped": int(inventory_df["leading_p_epochs_dropped"].sum()),
        "total_leading_missing_epochs_dropped": int(
            inventory_df["leading_missing_epochs_dropped"].sum()
        ),
        "total_interior_p_epochs_excluded": int(inventory_df["interior_p_epochs_excluded"].sum()),
        "total_interior_missing_epochs_excluded": int(
            inventory_df["interior_missing_epochs_excluded"].sum()
        ),
        "total_mixed_epochs": int(inventory_df["n_mixed_epochs"].sum()),
        "subjects_with_mixed_epochs": inventory_df.loc[
            inventory_df["n_mixed_epochs"] > 0, "subject_id"
        ].tolist(),
        "subjects_with_nonzero_phase_offset": int(
            (inventory_df["psg_epoch_offset_samples"] > 0).sum()
        ),
        "native_stage_totals": stage_totals,
        "missing_required_native_stages": missing_required_all,
        "subjects_with_n3": int(inventory_df["has_n3"].sum()),
        "subjects_with_any_missing_signal": int(inventory_df["any_missing_signal"].sum()),
        "participant_info_audit": demo_audit,
        "flagged_subject_audits": flagged_audit,
        "runtime_sec": elapsed_sec,
    }

    audit_dir = Path(output_dir) / "audit"
    summary_path = audit_dir / "dreamt_audit_summary.json"
    inventory_path = audit_dir / "dreamt_subject_inventory.csv"

    atomic_save_json(summary, summary_path, scratch_dir)
    csv_bytes = inventory_df.to_csv(index=False).encode("utf-8")
    atomic_save_bytes(csv_bytes, inventory_path, scratch_dir)

    summary["output_paths"] = {
        "summary_json": str(summary_path),
        "inventory_csv": str(inventory_path),
    }
    return summary, inventory_df
