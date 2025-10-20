"""Camera capture surface for CSI/UVC modules."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


@dataclass
class CameraConfig:
    source: int | str = 0
    resolution: tuple[int, int] = (640, 480)
    fov_deg: float = 160.0
    mount_tilt_deg: float = 45.0


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float


class CameraStream:
    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._capture = None
        self._is_running = False

    def start(self) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for camera streaming")
        self._capture = cv2.VideoCapture(self.config.source)
        width, height = self.config.resolution
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._is_running = True

    def stop(self) -> None:
        self._is_running = False
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def read(self) -> Optional[Frame]:
        if not self._is_running or self._capture is None:
            return None
        ok, frame = self._capture.read()
        if not ok:
            return None
        return Frame(image=frame, timestamp=time.monotonic())

