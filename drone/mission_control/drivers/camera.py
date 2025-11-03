"""Camera capture surface for CSI/UVC modules."""

from __future__ import annotations

import sys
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
    backend: Optional[int] = None
    gstreamer_pipeline: Optional[str] = None
    auto_exposure: Optional[bool] = None
    exposure: Optional[float] = None
    gain: Optional[float] = None
    auto_white_balance: Optional[bool] = None
    white_balance_temp: Optional[float] = None
    saturation: Optional[float] = None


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
        backend = self.config.backend
        if self.config.gstreamer_pipeline:
            # Default to GStreamer backend if available.
            if backend is None and hasattr(cv2, "CAP_GSTREAMER"):
                backend = getattr(cv2, "CAP_GSTREAMER")
            if backend is None:
                raise RuntimeError("GStreamer backend unavailable in current OpenCV build")
            self._capture = cv2.VideoCapture(self.config.gstreamer_pipeline, backend)
        elif backend is not None:
            self._capture = cv2.VideoCapture(self.config.source, backend)
        else:
            self._capture = cv2.VideoCapture(self.config.source)

        if not self._capture or not self._capture.isOpened():
            raise RuntimeError(f"Failed to open camera source {self.config.source}")

        width, height = self.config.resolution
        if not self.config.gstreamer_pipeline:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if getattr(self.config, "fps", None):
                if not self._capture.set(cv2.CAP_PROP_FPS, float(self.config.fps)):
                    print(f"[camera] failed to set fps to {self.config.fps}", file=sys.stderr)
        self._apply_property_bool(cv2.CAP_PROP_AUTO_EXPOSURE, self.config.auto_exposure, "auto_exposure")
        self._apply_property_float(cv2.CAP_PROP_EXPOSURE, self.config.exposure, "exposure")
        self._apply_property_float(cv2.CAP_PROP_GAIN, self.config.gain, "gain")
        self._apply_property_bool(cv2.CAP_PROP_AUTO_WB, self.config.auto_white_balance, "auto_white_balance")
        self._apply_property_float(cv2.CAP_PROP_WB_TEMPERATURE, self.config.white_balance_temp, "white_balance_temp")
        self._apply_property_float(cv2.CAP_PROP_SATURATION, self.config.saturation, "saturation")
        self._is_running = True

    def _apply_property_bool(self, prop_id: int, value: Optional[bool], name: str) -> None:
        if self._capture is None or value is None:
            return
        numeric = 1.0 if value else 0.0
        if not self._capture.set(prop_id, numeric):
            print(f"[camera] failed to set {name} to {value}", file=sys.stderr)

    def _apply_property_float(self, prop_id: int, value: Optional[float], name: str) -> None:
        if self._capture is None or value is None:
            return
        if not self._capture.set(prop_id, float(value)):
            print(f"[camera] failed to set {name} to {value}", file=sys.stderr)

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

    def get_property(self, prop_id: int) -> Optional[float]:
        if not self._is_running or self._capture is None:
            return None
        value = self._capture.get(prop_id)
        if value == -1:
            return None
        return value
