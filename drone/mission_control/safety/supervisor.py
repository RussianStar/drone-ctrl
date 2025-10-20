"""Safety supervisor placeholder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class SafetyEvent:
    name: str
    details: Dict[str, float]


class SafetySupervisor:
    def evaluate(self, health: Dict[str, float]) -> SafetyEvent | None:
        if health.get("battery", 100.0) < 20.0:
            return SafetyEvent(name="battery_low", details=health)
        return None

