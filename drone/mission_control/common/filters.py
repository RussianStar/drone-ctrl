"""Filter utilities to smooth noisy sensor inputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FirstOrderLowPass:
    alpha: float
    value: float = 0.0

    def update(self, sample: float) -> float:
        self.value = self.value + self.alpha * (sample - self.value)
        return self.value

