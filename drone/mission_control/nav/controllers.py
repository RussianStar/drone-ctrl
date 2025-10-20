"""Controllers used by the mission state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ..common.pid import PidController


@dataclass
class VelocityController:
    x: PidController
    y: PidController

    def step(self, error: Tuple[float, float], dt: float) -> Tuple[float, float]:
        ex, ey = error
        return self.x.update(ex, dt), self.y.update(ey, dt)


@dataclass
class AltitudeController:
    z: PidController

    def step(self, error: float, dt: float) -> float:
        return self.z.update(error, dt)

