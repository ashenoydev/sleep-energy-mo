"""Shared live console and progress heartbeat helpers for tmux-friendly runs.

Reused across Phases 3A-8 so long CPU/GPU sweeps visibly flush progress lines
to stdout/stderr without silent buffering inside tmux sessions.
"""
from __future__ import annotations

import datetime
import sys
import time
from typing import Any

from tqdm import tqdm


def enable_live_console() -> None:
    """Configure stdout/stderr for line-buffered real-time output in tmux."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(line_buffering=True)
            except Exception:
                pass


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    mins, rem = divmod(sec, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m{rem:04.1f}s"
    hrs, mins = divmod(mins, 60.0)
    return f"{int(hrs)}h{int(mins):02d}m{rem:04.1f}s"


class ProgressHeartbeat:
    """Wraps tqdm and emits flushed timestamped heartbeat lines periodically.

    Line format:
        [HH:MM:SS] <desc> i/N (pct%) | elapsed Xs | ETA Ys | <extra_kv>
    """

    def __init__(
        self,
        total: int,
        desc: str,
        *,
        every_sec: float = 15.0,
        every_n: int | None = None,
        disable_tqdm: bool = False,
    ) -> None:
        self.total = max(0, int(total))
        self.desc = str(desc)
        self.every_sec = max(0.1, float(every_sec))
        self.every_n = int(every_n) if every_n is not None and every_n > 0 else None
        self.current = 0
        self.start_time = time.monotonic()
        self.last_heartbeat_time = self.start_time
        self.last_heartbeat_step = 0
        self._closed = False
        self._pbar = tqdm(
            total=self.total,
            desc=self.desc,
            mininterval=2.0,
            dynamic_ncols=True,
            file=sys.stdout,
            disable=disable_tqdm,
            leave=False,
        )

    def _emit_heartbeat(self, extra_kv: str = "", *, force: bool = False) -> None:
        now = time.monotonic()
        elapsed = now - self.start_time
        time_due = (now - self.last_heartbeat_time) >= self.every_sec
        step_due = (
            self.every_n is not None
            and (self.current - self.last_heartbeat_step) >= self.every_n
        )
        done = self.total > 0 and self.current >= self.total
        if not (force or time_due or step_due or done):
            return

        if self.total > 0:
            pct = 100.0 * min(self.current, self.total) / self.total
            rate = self.current / elapsed if elapsed > 1e-9 and self.current > 0 else 0.0
            remaining = max(0, self.total - self.current)
            eta = _format_duration(remaining / rate) if rate > 1e-9 else "calculating"
            counts = f"{self.current}/{self.total} ({pct:5.1f}%)"
        else:
            eta = "n/a"
            counts = f"{self.current}/?"

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        parts = [
            f"[{ts}] {self.desc} {counts}",
            f"elapsed {_format_duration(elapsed)}",
            f"ETA {eta}",
        ]
        if extra_kv:
            parts.append(extra_kv)
        print(" | ".join(parts), file=sys.stdout, flush=True)
        self.last_heartbeat_time = now
        self.last_heartbeat_step = self.current

    def update(self, n: int = 1, extra_kv: str = "") -> None:
        self.current += int(n)
        self._pbar.update(int(n))
        self._emit_heartbeat(extra_kv=extra_kv)

    def milestone(self, extra_kv: str = "") -> None:
        """Force an immediate timestamped heartbeat line."""
        self._emit_heartbeat(extra_kv=extra_kv, force=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pbar.close()

    def __enter__(self) -> "ProgressHeartbeat":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
