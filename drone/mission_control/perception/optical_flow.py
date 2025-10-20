"""Optical flow estimator tuned for the Raspberry Pi camera module.

The estimator favours OpenCV's Farneback flow and exposes key parameters such as
the lens field-of-view and the mounting tilt angle (defaulting to a 160° lens
mounted 45° down from the horizontal). These parameters are explicit so field
measurements can be applied without code changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


@dataclass(frozen=True)
class OpticalFlowParameters:
    fov_deg: float = 160.0
    mount_tilt_deg: float = 45.0
    quality_threshold: float = 0.35
    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 21
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.2

    def with_updates(self, **overrides) -> "OpticalFlowParameters":
        return replace(self, **overrides)


@dataclass
class OpticalFlowResult:
    vx_body: float
    vy_body: float
    quality: float
    mean_flow_px: Tuple[float, float]
    points_used: int


class OpticalFlowEstimator:
    """Lucas–Kanade / Farneback style optical flow with geometry handling."""

    def __init__(self, params: OpticalFlowParameters | None = None) -> None:
        self.params = params or OpticalFlowParameters()
        self._prev_gray: Optional[np.ndarray] = None
        self._focal_px_x: Optional[float] = None
        self._focal_px_y: Optional[float] = None
        self._tilt_rad = math.radians(self.params.mount_tilt_deg)

    def reset(self) -> None:
        self._prev_gray = None

    def update_params(self, params: OpticalFlowParameters) -> None:
        self.params = params
        self._tilt_rad = math.radians(self.params.mount_tilt_deg)
        self._focal_px_x = None
        self._focal_px_y = None

    def estimate(self, frame: np.ndarray, altitude_m: float, dt: float) -> OpticalFlowResult:
        if dt <= 0:
            raise ValueError("dt must be positive")
        gray = self._ensure_gray(frame)
        if self._prev_gray is None:
            self._prev_gray = gray
            return OpticalFlowResult(0.0, 0.0, 0.0, (0.0, 0.0), 0)

        flow = self._calc_flow(self._prev_gray, gray)
        mean_flow, quality, points = self._summarise_flow(flow)
        self._prev_gray = gray

        if points == 0 or quality < 1e-9:
            return OpticalFlowResult(0.0, 0.0, quality, mean_flow, points)

        vx_cam, vy_cam = self._flow_to_velocity(mean_flow, altitude_m, dt, gray.shape)
        vx_body, vy_body = self._camera_to_body(vx_cam, vy_cam)

        return OpticalFlowResult(vx_body, vy_body, quality, mean_flow, points)

    # -- Internal helpers -----------------------------------------------------

    def _ensure_gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.uint8)
        if frame.ndim == 3 and frame.shape[2] == 3:
            if cv2 is None:
                raise RuntimeError("opencv-python is required for colour frame conversion")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raise ValueError("Frame must be grayscale or BGR format")

    def _calc_flow(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for optical flow estimation")
        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=self.params.pyr_scale,
            levels=self.params.levels,
            winsize=self.params.winsize,
            iterations=self.params.iterations,
            poly_n=self.params.poly_n,
            poly_sigma=self.params.poly_sigma,
            flags=0,
        )
        return flow

    def _summarise_flow(self, flow: np.ndarray) -> Tuple[Tuple[float, float], float, int]:
        h, w, _ = flow.shape
        x0, x1 = int(w * 0.25), int(w * 0.75)
        y0, y1 = int(h * 0.25), int(h * 0.75)
        roi = flow[y0:y1, x0:x1]
        if roi.size == 0:
            return (0.0, 0.0), 0.0, 0

        vectors = roi.reshape(-1, 2)
        magnitudes = np.linalg.norm(vectors, axis=1)
        valid = magnitudes > 0.01
        valid_vectors = vectors[valid]
        count = valid_vectors.shape[0]
        if count == 0:
            return (0.0, 0.0), 0.0, 0

        mean_flow = tuple(np.median(valid_vectors, axis=0).astype(float))  # type: ignore[return-value]
        quality = float(np.mean(magnitudes[valid] > self.params.quality_threshold))
        return (float(mean_flow[0]), float(mean_flow[1])), quality, int(count)

    def _ensure_focal_lengths(self, shape: Tuple[int, int]) -> None:
        height, width = shape
        if width <= 0 or height <= 0:
            raise ValueError("Invalid frame dimensions")
        if self._focal_px_x is None:
            fov_rad = math.radians(self.params.fov_deg)
            # Avoid zero division for ultra-wide FOV
            self._focal_px_x = (width / 2.0) / math.tan(max(1e-6, fov_rad / 2.0))
            self._focal_px_y = (height / 2.0) / math.tan(max(1e-6, fov_rad / 2.0))

    def _flow_to_velocity(
        self,
        mean_flow: Tuple[float, float],
        altitude_m: float,
        dt: float,
        shape: Tuple[int, int],
    ) -> Tuple[float, float]:
        self._ensure_focal_lengths(shape)
        assert self._focal_px_x is not None and self._focal_px_y is not None

        flow_x, flow_y = mean_flow
        ang_x = flow_x / self._focal_px_x
        ang_y = flow_y / self._focal_px_y

        vx = altitude_m * ang_x / dt
        vy = altitude_m * ang_y / dt
        return vx, vy

    def _camera_to_body(self, vx_cam: float, vy_cam: float) -> Tuple[float, float]:
        # Camera axes: x -> right, y -> down. Body axes: x -> forward, y -> right, z -> down.
        # Assume the camera is pitched downwards around the body Y axis by mount_tilt_deg.
        # To project onto body XY plane, treat vy_cam as forward component influenced by tilt.
        cos_tilt = math.cos(self._tilt_rad)
        sin_tilt = math.sin(self._tilt_rad)

        vx_body_forward = vy_cam * cos_tilt
        vz_body_down = vy_cam * sin_tilt

        # Lateral component aligns closely with camera x-axis -> body right.
        vy_body_right = vx_cam

        _ = vz_body_down  # placeholder for future vertical use
        return vx_body_forward, vy_body_right

