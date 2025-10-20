"""ArUco marker detection stubs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MarkerPose:
    dx: float
    dy: float
    yaw: float
    quality: float


class ArucoDetector:
    def detect(self, frame) -> MarkerPose:
        return MarkerPose(0.0, 0.0, 0.0, 0.0)

