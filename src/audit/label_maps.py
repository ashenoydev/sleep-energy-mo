"""Explicit multi-granularity sleep stage label maps for DREAMT v2.2.0.

Policy:
- Never map Preparation ("P") to Wake ("W").
- Reject "P", "Missing", "NaN", and unknown tokens during label encoding.
- Preserve nocturnal Wake ("W") in all maps.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np

MapName = Literal["primary_4class", "secondary_3class", "secondary_5class"]

NATIVE_VALID_STAGES: tuple[str, ...] = ("W", "N1", "N2", "N3", "R")
NATIVE_SLEEP_STAGES: tuple[str, ...] = ("N1", "N2", "N3", "R")
PREPARATION_TOKENS: frozenset[str] = frozenset({"P", "PREP", "PREPARATION"})
MISSING_TOKENS: frozenset[str] = frozenset({"MISSING", "NAN", "NONE", "NULL", ""})

PRIMARY_4CLASS_MAP: dict[str, int] = {
    "W": 0,
    "N1": 1,
    "N2": 1,
    "N3": 2,
    "R": 3,
}
PRIMARY_4CLASS_NAMES: tuple[str, ...] = ("Wake", "Light", "Deep", "REM")

SECONDARY_3CLASS_MAP: dict[str, int] = {
    "W": 0,
    "N1": 1,
    "N2": 1,
    "N3": 1,
    "R": 2,
}
SECONDARY_3CLASS_NAMES: tuple[str, ...] = ("Wake", "NREM", "REM")

SECONDARY_5CLASS_MAP: dict[str, int] = {
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "R": 4,
}
SECONDARY_5CLASS_NAMES: tuple[str, ...] = ("Wake", "N1", "N2", "N3", "REM")

LABEL_MAPS: dict[str, dict[str, int]] = {
    "primary_4class": PRIMARY_4CLASS_MAP,
    "secondary_3class": SECONDARY_3CLASS_MAP,
    "secondary_5class": SECONDARY_5CLASS_MAP,
}

CLASS_NAMES: dict[str, tuple[str, ...]] = {
    "primary_4class": PRIMARY_4CLASS_NAMES,
    "secondary_3class": SECONDARY_3CLASS_NAMES,
    "secondary_5class": SECONDARY_5CLASS_NAMES,
}


def normalize_stage_token(raw: object) -> str:
    """Normalize a raw sleep stage token into canonical string form.

    Returns one of: 'W', 'N1', 'N2', 'N3', 'R', 'P', 'Missing', or the stripped
    uppercase token if unrecognized (so callers can explicitly reject it).
    """
    if raw is None:
        return "Missing"
    if isinstance(raw, (float, np.floating)) and np.isnan(raw):
        return "Missing"
    text = str(raw).strip()
    upper = text.upper()
    if upper in MISSING_TOKENS:
        return "Missing"
    if upper in PREPARATION_TOKENS:
        return "P"
    if upper in ("W", "WAKE"):
        return "W"
    if upper in ("R", "REM"):
        return "R"
    if upper in ("N1", "N2", "N3"):
        return upper
    return upper


def is_strippable_leading_stage(token: str) -> bool:
    """True if normalized token is Preparation ('P') or Missing/NaN."""
    norm = normalize_stage_token(token)
    return norm in ("P", "Missing")


def is_valid_stage(token: str) -> bool:
    """True if normalized token is one of the native PSG stages W/N1/N2/N3/R."""
    return normalize_stage_token(token) in NATIVE_VALID_STAGES


def get_label_map(map_name: MapName | str = "primary_4class") -> dict[str, int]:
    """Return a copy of the requested label mapping dictionary."""
    if map_name not in LABEL_MAPS:
        raise ValueError(
            f"Unknown label map {map_name!r}. Valid options: {sorted(LABEL_MAPS.keys())}"
        )
    return dict(LABEL_MAPS[map_name])


def get_class_names(map_name: MapName | str = "primary_4class") -> tuple[str, ...]:
    """Return ordered human-readable class names for the requested label map."""
    if map_name not in CLASS_NAMES:
        raise ValueError(
            f"Unknown label map {map_name!r}. Valid options: {sorted(CLASS_NAMES.keys())}"
        )
    return CLASS_NAMES[map_name]


def map_stage_token(token: object, map_name: MapName | str = "primary_4class") -> int:
    """Map a single native stage token to an integer label; reject P/Missing/unknown."""
    mapping = get_label_map(map_name)
    norm = normalize_stage_token(token)
    if norm == "P":
        raise ValueError(
            "Refusing to map Preparation stage 'P' to Wake or any class label. "
            "Strip contiguous leading 'P' epochs before label encoding."
        )
    if norm == "Missing":
        raise ValueError(
            "Refusing to map 'Missing'/NaN stage token to any class label."
        )
    if norm not in mapping:
        raise ValueError(
            f"Unsupported sleep stage token {token!r} (normalized={norm!r}) for {map_name}."
        )
    return mapping[norm]


def map_stages(
    tokens: Iterable[object],
    map_name: MapName | str = "primary_4class",
) -> np.ndarray:
    """Encode an iterable of native stage tokens into an int64 numpy array."""
    return np.asarray([map_stage_token(tok, map_name=map_name) for tok in tokens], dtype=np.int64)
