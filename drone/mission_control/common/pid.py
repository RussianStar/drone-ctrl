"""Basic PID scaffolding used by both RC override and sensor loops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PidGains:
    kp: float
    ki: float
    kd: float


@dataclass
class PidController:
    gains: PidGains
    integral_limit: float = 1.0

    _integral: float = 0.0
    _previous_error: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._previous_error = 0.0

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            return 0.0
        p = self.gains.kp * error

        self._integral += error * dt
        self._integral = max(-self.integral_limit, min(self._integral, self.integral_limit))
        i = self.gains.ki * self._integral

        derivative = (error - self._previous_error) / dt
        d = self.gains.kd * derivative

        self._previous_error = error
        return p + i + d

    def debug_terms(self, error: float, dt: float) -> Tuple[float, float, float]:
        output = self.update(error, dt)
        return output, self._integral, self._previous_error

