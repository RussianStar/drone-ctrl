"""Sensor adapters for the hover test."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Optional

from .controllers import LPF1


@dataclass
class RangefinderFilter:
    window: int = 5
    _samples: deque[float] = field(default_factory=lambda: deque(maxlen=5))

    def update(self, reading_m: Optional[float]) -> Optional[float]:
        if self._samples.maxlen != self.window:
            self._samples = deque(self._samples, maxlen=self.window)
        if reading_m is not None:
            if len(self._samples) == self._samples.maxlen:
                self._samples.popleft()
            self._samples.append(float(reading_m))
        if not self._samples:
            return None
        return float(median(self._samples))

    def clear(self) -> None:
        self._samples.clear()


@dataclass
class FlowMeasurement:
    vx_body: float
    vy_body: float
    quality: float
    valid: bool
    timestamp: float
    points: int


class FlowProcessor:
    def __init__(
        self,
        params,
        *,
        lpf_cutoff_hz: float = 3.0,
    ) -> None:
        from drone.mission_control.perception.optical_flow import OpticalFlowEstimator

        self._estimator = OpticalFlowEstimator(params)
        self._lpf_x = LPF1(lpf_cutoff_hz)
        self._lpf_y = LPF1(lpf_cutoff_hz)
        self._last_time: Optional[float] = None

    def reset(self) -> None:
        self._estimator.reset()
        self._lpf_x.reset(0.0)
        self._lpf_y.reset(0.0)
        self._last_time = None

    def step(self, frame: Any, altitude_m: float, timestamp: float) -> FlowMeasurement:
        if altitude_m <= 0:
            self.reset()
            return FlowMeasurement(0.0, 0.0, 0.0, False, timestamp, 0)

        if self._last_time is None:
            self._last_time = timestamp
            self._estimator.reset()
            return FlowMeasurement(0.0, 0.0, 0.0, False, timestamp, 0)

        dt = timestamp - self._last_time
        if dt <= 0:
            dt = 1e-3
        self._last_time = timestamp

        result = self._estimator.estimate(frame, altitude_m=altitude_m, dt=dt)
        vx = self._lpf_x.step(result.vx_body, dt)
        vy = self._lpf_y.step(result.vy_body, dt)
        valid = bool(result.points_used > 10 and result.quality > 0)
        return FlowMeasurement(vx, vy, result.quality, valid, timestamp, result.points_used)
