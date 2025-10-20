"""Trajectory generators for hover and geometric patterns."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin, tau
from typing import Iterable, List, Tuple


@dataclass
class PositionSetpoint:
    x: float
    y: float
    z: float
    yaw: float = 0.0


def hover(z: float) -> PositionSetpoint:
    return PositionSetpoint(0.0, 0.0, z)


def rectangle(width: float, length: float, z: float) -> Iterable[PositionSetpoint]:
    half_w = width / 2
    half_l = length / 2
    return [
        PositionSetpoint(-half_w, -half_l, z),
        PositionSetpoint(half_w, -half_l, z),
        PositionSetpoint(half_w, half_l, z),
        PositionSetpoint(-half_w, half_l, z),
    ]


def circle(radius: float, z: float, resolution: int = 8) -> Iterable[PositionSetpoint]:
    points: List[PositionSetpoint] = []
    for i in range(resolution):
        angle = tau * (i / max(1, resolution))
        points.append(PositionSetpoint(radius * cos(angle), radius * sin(angle), z, yaw=angle))
    return points

