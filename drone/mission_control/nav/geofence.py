"""Polygon based geofence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple


Point = Tuple[float, float]


@dataclass
class Geofence:
    vertices: Iterable[Point]

    def contains(self, point: Point) -> bool:
        x, y = point
        verts = list(self.vertices)
        if len(verts) < 3:
            return False
        inside = False
        j = len(verts) - 1
        for i in range(len(verts)):
            xi, yi = verts[i]
            xj, yj = verts[j]
            intersects = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside

