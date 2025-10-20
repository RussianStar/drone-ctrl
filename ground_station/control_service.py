"""High-level autonomy service stub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Target:
    lat: float
    lon: float
    alt: float


class ControlService:
    def __init__(self) -> None:
        self._active_target: Optional[Target] = None

    def advise(self) -> Optional[Target]:
        return self._active_target

    def update_target(self, target: Target) -> None:
        self._active_target = target

