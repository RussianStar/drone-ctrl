"""Control primitives for hover automation."""

from __future__ import annotations

from dataclasses import dataclass


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass
class PIController:
    kp: float
    ki: float
    integral_limit: float
    _integral: float = 0.0
    _frozen: bool = False

    def reset(self) -> None:
        self._integral = 0.0

    def freeze(self, frozen: bool = True) -> None:
        self._frozen = frozen

    def step(self, error: float, dt: float) -> float:
        if dt <= 0:
            return 0.0
        if not self._frozen:
            self._integral += error * dt
            self._integral = clamp(self._integral, -self.integral_limit, self.integral_limit)
        return self.kp * error + self.ki * self._integral


@dataclass
class RateLimiter:
    max_delta_per_sec: float
    _previous: float = 0.0
    _initialised: bool = False

    def reset(self, value: float = 0.0) -> None:
        self._previous = value
        self._initialised = True

    def step(self, value: float, dt: float) -> float:
        if not self._initialised:
            self.reset(value)
            return value
        if dt <= 0:
            return self._previous
        max_delta = self.max_delta_per_sec * dt
        delta = clamp(value - self._previous, -max_delta, max_delta)
        self._previous = self._previous + delta
        return self._previous


@dataclass
class LPF1:
    cutoff_hz: float
    initialised: bool = False
    state: float = 0.0

    def reset(self, value: float = 0.0) -> None:
        self.state = value
        self.initialised = True

    def step(self, value: float, dt: float) -> float:
        if dt <= 0:
            return self.state
        if not self.initialised:
            self.reset(value)
            return value
        # Simple exponential smoothing with alpha derived from cutoff frequency.
        rc = 1.0 / (2.0 * 3.141592653589793 * max(self.cutoff_hz, 1e-6))
        alpha = dt / (rc + dt)
        self.state += alpha * (value - self.state)
        return self.state

