"""Marker landing chute example."""

from __future__ import annotations

from ..logs.logger import StructuredLogger
from ..perception.aruco import ArucoDetector


def main() -> None:
    detector = ArucoDetector()
    logger = StructuredLogger()
    pose = detector.detect(None)
    logger.info("landing.marker", dx=pose.dx, dy=pose.dy, yaw=pose.yaw)


if __name__ == "__main__":
    main()

