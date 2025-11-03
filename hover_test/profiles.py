"""Setpoint profile utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RampProfile:
    rate: float  # units per second
    value: float = 0.0

    def reset(self, value: float = 0.0) -> None:
        self.value = value

    def step_up_to(self, target: float, dt: float) -> float:
        if dt <= 0:
            return self.value
        delta = max(-self.rate * dt, min(self.rate * dt, target - self.value))
        self.value += delta
        return self.value

    def step_down_to(self, target: float, dt: float) -> float:
        if dt <= 0:
            return self.value
        delta = max(-self.rate * dt, min(self.rate * dt, target - self.value))
        self.value += delta
        return self.value

