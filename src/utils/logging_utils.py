"""Lightweight logging helpers for SleepEnergyMO."""
from __future__ import annotations

import logging
import sys


def get_logger(name: str = "sleep_energy_mo", level: int = logging.INFO) -> logging.Logger:
    """Return a stdout logger without duplicating handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
