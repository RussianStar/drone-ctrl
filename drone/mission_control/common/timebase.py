"""Timekeeping helpers to provide deterministic scheduling anchors."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class MonotonicTimebase:
    """Simple wrapper around ``time.monotonic``.

    The class is intentionally tiny so it can be swapped with a simulated clock
    during unit testing.
    """

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, timestamp: float) -> None:
        delay = timestamp - time.monotonic()
        if delay > 0:
            time.sleep(delay)

