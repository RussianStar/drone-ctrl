"""Skeleton for VL53L1X time-of-flight rangefinder access."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RangeMeasurement:
    distance_m: float
    quality: float


class ToFSensor:
    """Placeholder that exposes an interface compatible with future drivers."""

    def __init__(self) -> None:
        self._last = RangeMeasurement(distance_m=0.0, quality=0.0)

    def read(self) -> RangeMeasurement:
        return self._last

