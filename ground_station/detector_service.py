"""Skeleton detector service that would host GPU vision models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class Detection:
    cx: float
    cy: float
    size: float
    cls: str
    quality: float


class DetectorService:
    def detect(self, frame) -> List[Detection]:
        return []

