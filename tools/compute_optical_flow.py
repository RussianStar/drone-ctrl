#!/usr/bin/env python3
"""
Generate an optical-flow diagnostic video using Farneback flow and onboard telemetry.

The script expects a capture folder produced by the transmitter/receiver duo:
    captures/<session>/
        video.ts (or video.mp4)
        telemetry.jsonl
        metadata.json

Usage:
    python tools/compute_optical_flow.py /path/to/session_folder

Output:
    <session_folder>/opticalflow_<timestamp>/flow_visualisation.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_TARGET_OUTPUT_FPS = 10.0
CellLabel = Tuple[int, int, float]


@dataclass
class PreprocessSettings:
    camera_matrix: Optional[np.ndarray] = None
    dist_coeffs: Optional[np.ndarray] = None
    homography: Optional[np.ndarray] = None
    homography_size: Optional[Tuple[int, int]] = None

    def is_active(self) -> bool:
        return any(
            value is not None
            for value in (self.camera_matrix, self.dist_coeffs if self.camera_matrix is not None else None, self.homography)
        )


class FramePreprocessor:
    def __init__(self, settings: PreprocessSettings) -> None:
        self._settings = settings
        self._undistort_map1: Optional[np.ndarray] = None
        self._undistort_map2: Optional[np.ndarray] = None
        self._undistort_shape: Optional[Tuple[int, int]] = None

    @property
    def uses_undistort(self) -> bool:
        return self._settings.camera_matrix is not None

    @property
    def uses_projection(self) -> bool:
        return self._settings.homography is not None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        processed = frame
        if self.uses_undistort:
            processed = self._apply_undistort(processed)
        if self.uses_projection:
            processed = self._apply_projection(processed)
        return processed

    def describe(self) -> Dict[str, Any]:
        return {
            "uses_undistort": self.uses_undistort,
            "uses_projection": self.uses_projection,
            "camera_matrix": self._settings.camera_matrix.tolist() if self._settings.camera_matrix is not None else None,
            "dist_coeffs": self._settings.dist_coeffs.tolist() if self._settings.dist_coeffs is not None else None,
            "homography": self._settings.homography.tolist() if self._settings.homography is not None else None,
            "homography_size": list(self._settings.homography_size) if self._settings.homography_size is not None else None,
        }

    def _apply_undistort(self, frame: np.ndarray) -> np.ndarray:
        assert self._settings.camera_matrix is not None
        h, w = frame.shape[:2]
        shape = (h, w)
        if self._undistort_shape != shape:
            dist_coeffs = self._settings.dist_coeffs
            map1, map2 = cv2.initUndistortRectifyMap(
                self._settings.camera_matrix,
                dist_coeffs if dist_coeffs is not None else None,
                None,
                self._settings.camera_matrix,
                (w, h),
                cv2.CV_32FC1,
            )
            self._undistort_map1 = map1
            self._undistort_map2 = map2
            self._undistort_shape = shape
        if self._undistort_map1 is None or self._undistort_map2 is None:
            return frame
        return cv2.remap(frame, self._undistort_map1, self._undistort_map2, interpolation=cv2.INTER_LINEAR)

    def _apply_projection(self, frame: np.ndarray) -> np.ndarray:
        assert self._settings.homography is not None
        width = frame.shape[1]
        height = frame.shape[0]
        dst_size = self._settings.homography_size or (width, height)
        return cv2.warpPerspective(frame, self._settings.homography, dst_size, flags=cv2.INTER_LINEAR)


def _to_matrix(payload: Any, size: int = 3) -> Optional[np.ndarray]:
    if payload is None:
        return None
    try:
        arr = np.asarray(payload, dtype=np.float64)
    except Exception:
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        if arr.size == size * size:
            arr = arr.reshape(size, size)
        else:
            return None
    elif arr.shape != (size, size):
        try:
            arr = arr.reshape(size, size)
        except ValueError:
            return None
    return arr


def _to_vector(payload: Any) -> Optional[np.ndarray]:
    if payload is None:
        return None
    try:
        arr = np.asarray(payload, dtype=np.float64).ravel()
    except Exception:
        return None
    if arr.size == 0:
        return None
    return arr


def _parse_size(payload: Any) -> Optional[Tuple[int, int]]:
    if payload is None:
        return None
    if isinstance(payload, (list, tuple)) and len(payload) == 2:
        try:
            return int(payload[0]), int(payload[1])
        except (TypeError, ValueError):
            return None
    if isinstance(payload, dict) and {"width", "height"} <= payload.keys():
        try:
            return int(payload["width"]), int(payload["height"])
        except (TypeError, ValueError):
            return None
    return None


def _find_matrix_with_parent(payload: Any, keys: Tuple[str, ...]) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    if isinstance(payload, dict):
        for key in keys:
            if key in payload:
                matrix = _to_matrix(payload[key])
                if matrix is not None:
                    return matrix, payload
        for value in payload.values():
            result = _find_matrix_with_parent(value, keys)
            if result is not None:
                return result
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            result = _find_matrix_with_parent(item, keys)
            if result is not None:
                return result
    return None


def _find_vector(payload: Any, keys: Tuple[str, ...]) -> Optional[np.ndarray]:
    if isinstance(payload, dict):
        for key in keys:
            if key in payload:
                vector = _to_vector(payload[key])
                if vector is not None:
                    return vector
        for value in payload.values():
            vector = _find_vector(value, keys)
            if vector is not None:
                return vector
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            vector = _find_vector(item, keys)
            if vector is not None:
                return vector
    return None


def load_metadata(folder: Path) -> Dict[str, Any]:
    metadata_path = folder / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def extract_preprocess_settings(metadata: Dict[str, Any]) -> PreprocessSettings:
    settings = PreprocessSettings()
    intrinsics = _find_matrix_with_parent(metadata, ("camera_matrix", "intrinsic_matrix", "matrix"))
    if intrinsics is not None:
        camera_matrix, container = intrinsics
        settings.camera_matrix = camera_matrix
        dist = _find_vector(container, ("dist_coeffs", "distortion_coeffs", "distortion", "coeffs"))
        if dist is None:
            dist = _find_vector(metadata, ("dist_coeffs", "distortion_coeffs", "distortion", "coeffs"))
        settings.dist_coeffs = dist
    homography = _find_matrix_with_parent(metadata, ("homography", "projection_matrix", "ipm_matrix", "ipm_homography"))
    if homography is not None:
        matrix, container = homography
        settings.homography = matrix
        size = None
        for key in ("output_size", "dst_size", "target_size", "size"):
            if key in container:
                size = _parse_size(container[key])
                if size is not None:
                    break
        settings.homography_size = size
    return settings


def compute_vertical_fov_deg(fov_h_deg: float, width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 60.0
    fov_h_rad = math.radians(max(1e-6, fov_h_deg))
    aspect = height / max(width, 1e-6)
    fov_v_rad = 2.0 * math.atan(math.tan(fov_h_rad / 2.0) * aspect)
    return math.degrees(fov_v_rad)


DEFAULT_FARNEBACK_PARAMS: Dict[str, Any] = {
    "numLevels": 5,
    "pyrScale": 0.5,
    "fastPyramids": False,
    "winSize": 15,
    "numIters": 3,
    "polyN": 5,
    "polySigma": 1.1,
    "flags": 0,
}

DEFAULT_LK_PARAMS: Dict[str, Any] = {
    "maxCorners": 600,
    "qualityLevel": 0.01,
    "minDistance": 7,
    "blockSize": 7,
    "useHarrisDetector": False,
    "k": 0.04,
    "winSize": 21,
    "maxLevel": 3,
    "criteria_count": 30,
    "criteria_eps": 0.01,
    "detect_interval": 5,
    "min_points": 60,
}


def normalize_flow_method(method: str) -> str:
    token = (method or "farneback").strip().lower()
    if token in {"farneback"}:
        return "farneback"
    if token in {"lucas-kanade", "lucaskanade", "lk"}:
        return "lucas-kanade"
    raise ValueError(f"Unsupported flow method '{method}'.")


def _attitude_to_rotation_matrix(attitude: Dict[str, float]) -> Optional[np.ndarray]:
    try:
        roll_deg = float(attitude.get("roll")) if "roll" in attitude else None
        pitch_deg = float(attitude.get("pitch")) if "pitch" in attitude else None
        yaw_deg = float(attitude.get("yaw")) if "yaw" in attitude else None
    except (TypeError, ValueError):
        return None
    if roll_deg is None or pitch_deg is None or yaw_deg is None:
        return None
    if not all(math.isfinite(angle) for angle in (roll_deg, pitch_deg, yaw_deg)):
        return None
    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)

    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)

    # Rotation matrix from camera/body frame to world (ZYX intrinsic yaw-pitch-roll).
    r_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return r_z @ r_y @ r_x


class RotationFlowPredictor:
    def __init__(self, width: int, height: int, fov_h_deg: float, fov_v_deg: float) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fx, self.fy, self.cx, self.cy = self._compute_intrinsics(fov_h_deg, fov_v_deg)
        self._dirs: Optional[np.ndarray] = None
        self._x_px: Optional[np.ndarray] = None
        self._y_px: Optional[np.ndarray] = None

    def _compute_intrinsics(self, fov_h_deg: float, fov_v_deg: float) -> Tuple[float, float, float, float]:
        fov_h_rad = math.radians(max(1e-6, float(fov_h_deg)))
        fov_v_rad = math.radians(max(1e-6, float(fov_v_deg)))
        fx = (self.width / 2.0) / math.tan(fov_h_rad / 2.0)
        fy = (self.height / 2.0) / math.tan(fov_v_rad / 2.0)
        cx = (self.width - 1) / 2.0
        cy = (self.height - 1) / 2.0
        return float(fx), float(fy), float(cx), float(cy)

    def _ensure_geometry(self) -> None:
        if self._dirs is not None:
            return
        xs = np.linspace(0.0, float(self.width - 1), self.width, dtype=np.float32)
        ys = np.linspace(0.0, float(self.height - 1), self.height, dtype=np.float32)
        x_px, y_px = np.meshgrid(xs, ys)
        x_norm = (x_px - self.cx) / max(self.fx, 1e-6)
        y_norm = (y_px - self.cy) / max(self.fy, 1e-6)
        ones = np.ones_like(x_norm, dtype=np.float32)
        self._dirs = np.stack((x_norm, y_norm, ones), axis=-1).astype(np.float32)
        self._x_px = x_px
        self._y_px = y_px

    def predict_dense(self, rotation_delta: np.ndarray) -> np.ndarray:
        self._ensure_geometry()
        assert self._dirs is not None and self._x_px is not None and self._y_px is not None
        delta = rotation_delta.astype(np.float32, copy=False)
        dirs = self._dirs.reshape(-1, 3)
        rotated = dirs @ delta.T
        rotated = rotated.reshape(self.height, self.width, 3)
        z = rotated[..., 2]
        z = np.where(np.abs(z) < 1e-6, np.sign(z) * 1e-6 + (z == 0.0) * 1e-6, z)
        x_curr = (rotated[..., 0] / z) * self.fx + self.cx
        y_curr = (rotated[..., 1] / z) * self.fy + self.cy
        flow = np.empty((self.height, self.width, 2), dtype=np.float32)
        flow[..., 0] = x_curr.astype(np.float32) - self._x_px
        flow[..., 1] = y_curr.astype(np.float32) - self._y_px
        return flow

    def predict_sparse(self, points: np.ndarray, rotation_delta: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        pts = points.astype(np.float32, copy=False)
        x = pts[:, 0]
        y = pts[:, 1]
        x_norm = (x - self.cx) / max(self.fx, 1e-6)
        y_norm = (y - self.cy) / max(self.fy, 1e-6)
        delta = rotation_delta.astype(np.float32, copy=False)
        dirs = np.stack((x_norm, y_norm, np.ones_like(x_norm)), axis=-1)
        rotated = dirs @ delta.T
        z = rotated[:, 2]
        z = np.where(np.abs(z) < 1e-6, np.sign(z) * 1e-6 + (z == 0.0) * 1e-6, z)
        x_curr = (rotated[:, 0] / z) * self.fx + self.cx
        y_curr = (rotated[:, 1] / z) * self.fy + self.cy
        flow = np.empty((len(points), 2), dtype=np.float32)
        flow[:, 0] = x_curr.astype(np.float32) - x.astype(np.float32)
        flow[:, 1] = y_curr.astype(np.float32) - y.astype(np.float32)
        return flow


@dataclass
class FlowComputation:
    dense: Optional[np.ndarray]
    sparse_prev: Optional[np.ndarray]
    sparse_next: Optional[np.ndarray]

    @property
    def has_flow(self) -> bool:
        if self.dense is not None:
            return True
        if self.sparse_next is not None and len(self.sparse_next) > 0:
            return True
        return False


@dataclass
class TelemetrySample:
    frame_index: Optional[int]
    timestamp: float
    captured_at: float
    status: str
    altitude_m: Optional[float]
    height_over_ground_m: Optional[float]
    attitude: Dict[str, float]
    sample_age: Optional[float]

    @classmethod
    def from_json(cls, payload: dict) -> "TelemetrySample":
        telemetry = payload.get("telemetry", {})
        return cls(
            frame_index=payload.get("frame_index"),
            timestamp=telemetry.get("timestamp"),
            captured_at=telemetry.get("captured_at", telemetry.get("timestamp")),
            status=telemetry.get("status", "unknown"),
            altitude_m=telemetry.get("altitude_m"),
            height_over_ground_m=telemetry.get("height_over_ground_m"),
            attitude=telemetry.get("attitude_deg") or {},
            sample_age=telemetry.get("sample_age"),
        )


class TelemetryTimeline:
    def __init__(self, samples: list[TelemetrySample]) -> None:
        self.samples = [s for s in samples if s.timestamp is not None]
        if not self.samples:
            raise RuntimeError("No telemetry samples found in session")
        self.samples.sort(key=lambda s: s.timestamp)
        self.timestamps = [s.timestamp for s in self.samples]

    @property
    def start_time(self) -> float:
        return self.timestamps[0]

    def sample_at(self, timestamp: float) -> TelemetrySample:
        import bisect

        idx = bisect.bisect_left(self.timestamps, timestamp)
        if idx <= 0:
            return self.samples[0]
        if idx >= len(self.samples):
            return self.samples[-1]

        s0 = self.samples[idx - 1]
        s1 = self.samples[idx]
        t0, t1 = s0.timestamp, s1.timestamp
        if t1 == t0:
            weight = 0.0
        else:
            weight = (timestamp - t0) / (t1 - t0)
            weight = max(0.0, min(1.0, weight))

        def lerp(a: Optional[float], b: Optional[float]) -> Optional[float]:
            if a is None and b is None:
                return None
            if a is None:
                return float(b)
            if b is None:
                return float(a)
            return (1.0 - weight) * float(a) + weight * float(b)

        frame_idx_val = lerp(
            float(s0.frame_index) if s0.frame_index is not None else None,
            float(s1.frame_index) if s1.frame_index is not None else None,
        )
        frame_index = int(round(frame_idx_val)) if frame_idx_val is not None else None

        attitude = {
            axis: lerp(s0.attitude.get(axis), s1.attitude.get(axis)) or 0.0
            for axis in {"roll", "pitch", "yaw"}
        }

        interpolated = TelemetrySample(
            frame_index=frame_index,
            timestamp=timestamp,
            captured_at=timestamp,
            status="ok" if s0.status == "ok" or s1.status == "ok" else s1.status,
            altitude_m=lerp(s0.altitude_m, s1.altitude_m),
            height_over_ground_m=lerp(s0.height_over_ground_m, s1.height_over_ground_m),
            attitude=attitude,
            sample_age=abs(timestamp - (s0.timestamp if weight < 0.5 else s1.timestamp)),
        )
        return interpolated


def load_telemetry(path: Path) -> list[TelemetrySample]:
    samples: list[TelemetrySample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            samples.append(TelemetrySample.from_json(payload))
    samples.sort(key=lambda s: (s.timestamp if s.timestamp is not None else 0.0))
    return samples


def compute_ground_mask(
    height: int,
    width: int,
    fov_v_deg: float,
    tilt_deg: float,
    pitch_deg: float,
    margin_deg: float = 1.0,
) -> Tuple[np.ndarray, int]:
    if height <= 0 or width <= 0:
        return np.ones((height, width), dtype=bool), 0
    cy = (height - 1) / 2.0
    fy = (height / 2.0) / math.tan(math.radians(max(1e-6, fov_v_deg)) / 2.0)
    rows = np.arange(height, dtype=np.float64)
    offsets = np.arctan2(rows - cy, fy)  # radians, positive when pixel is below centre
    effective_down_rad = math.radians(tilt_deg - pitch_deg)
    margin_rad = math.radians(margin_deg)
    valid_rows = effective_down_rad + offsets >= margin_rad
    mask = np.repeat(valid_rows[:, None], width, axis=1)
    first_row = int(np.argmax(valid_rows)) if np.any(valid_rows) else height
    return mask, first_row


def draw_flow_grid(
    frame: np.ndarray,
    flow: np.ndarray,
    grid: int,
    height_m: float,
    fov_h_deg: float,
    fov_v_deg: float,
    tilt_deg: float,
    frame_rate: float,
    valid_mask: Optional[np.ndarray] = None,
    border_row: Optional[int] = None,
) -> Tuple[float, List[CellLabel]]:
    h, w = frame.shape[:2]
    height_m = max(height_m, 0.1)
    meters_per_px_x = 2 * height_m * math.tan(math.radians(fov_h_deg / 2)) / w
    meters_per_px_y = 2 * height_m * math.tan(math.radians(fov_v_deg / 2)) / h
    frame_rate = max(frame_rate, 1e-6)
    tilt_factor = math.cos(math.radians(tilt_deg))
    total_speed = 0.0
    count = 0
    grid_cells = max(1, int(grid))
    step_y = h / grid_cells
    step_x = w / grid_cells

    overlay = frame.copy()
    max_speed_cm_s = 500.0  # 5 m/s reference expressed in cm/s
    labels: List[CellLabel] = []

    for row in range(grid_cells):
        y0 = int(round(row * step_y))
        y1 = h if row == grid_cells - 1 else int(round((row + 1) * step_y))
        if y1 <= y0:
            continue
        for col in range(grid_cells):
            x0 = int(round(col * step_x))
            x1 = w if col == grid_cells - 1 else int(round((col + 1) * step_x))
            if x1 <= x0:
                continue

            block = flow[y0:y1, x0:x1]
            if block.size == 0:
                continue
            if valid_mask is not None:
                block_mask = valid_mask[y0:y1, x0:x1]
                if block_mask.size == 0 or not np.any(block_mask):
                    continue
                vx = float(np.mean(block[..., 0][block_mask]))
                vy = float(np.mean(block[..., 1][block_mask]))
            else:
                block_mask = None
                vx = float(np.mean(block[..., 0]))
                vy = float(np.mean(block[..., 1]))

            ground_vx_m_s = vx * meters_per_px_x * frame_rate
            ground_vy_m_s = vy * meters_per_px_y * tilt_factor * frame_rate
            ground_speed_cm_s = math.hypot(ground_vx_m_s, ground_vy_m_s) * 100.0
            total_speed += ground_speed_cm_s
            count += 1

            norm = min(1.0, ground_speed_cm_s / max_speed_cm_s)
            # Map low speeds to green and high speeds to red.
            color = (0, int(round((1.0 - norm) * 255)), int(round(norm * 255)))
            if block_mask is None:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), color, thickness=cv2.FILLED)
            else:
                overlay_block = overlay[y0:y1, x0:x1]
                overlay_block[block_mask] = color
            xc = int(round((x0 + x1) * 0.5))
            yc = int(round((y0 + y1) * 0.5))
            labels.append((xc, yc, ground_speed_cm_s))

    blend_alpha = 0.4
    cv2.addWeighted(overlay, blend_alpha, frame, 1.0 - blend_alpha, 0, frame)

    grid_line_color = (50, 50, 50)
    y_lines = sorted(set(int(round(i * step_y)) for i in range(1, grid_cells)))
    x_lines = sorted(set(int(round(i * step_x)) for i in range(1, grid_cells)))
    for y in y_lines:
        if 0 < y < h:
            cv2.line(frame, (0, y), (w, y), grid_line_color, 1)
    for x in x_lines:
        if 0 < x < w:
            cv2.line(frame, (x, 0), (x, h), grid_line_color, 1)
    if border_row is not None and 0 <= border_row < h:
        cv2.rectangle(frame, (0, border_row), (w - 1, h - 1), (255, 255, 255), 1)
    return total_speed / max(count, 1), labels


def draw_sparse_flow(
    frame: np.ndarray,
    prev_pts: np.ndarray,
    next_pts: np.ndarray,
    height_m: float,
    fov_h_deg: float,
    fov_v_deg: float,
    tilt_deg: float,
    frame_rate: float,
) -> float:
    h, w = frame.shape[:2]
    height_m = max(height_m, 0.1)
    meters_per_px_x = 2 * height_m * math.tan(math.radians(fov_h_deg / 2)) / w
    meters_per_px_y = 2 * height_m * math.tan(math.radians(fov_v_deg / 2)) / h
    frame_rate = max(frame_rate, 1e-6)
    tilt_factor = math.cos(math.radians(tilt_deg))

    total_speed = 0.0
    count = 0
    for p0, p1 in zip(prev_pts, next_pts):
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        vx = x1 - x0
        vy = y1 - y0

        ground_vx_m_s = vx * meters_per_px_x * frame_rate
        ground_vy_m_s = vy * meters_per_px_y * tilt_factor * frame_rate
        ground_speed_cm_s = math.hypot(ground_vx_m_s, ground_vy_m_s) * 100.0
        total_speed += ground_speed_cm_s
        count += 1

        end_x = int(round(x1))
        end_y = int(round(y1))
        start_x = int(round(x0))
        start_y = int(round(y0))

        max_speed_cm_s = 500.0  # 5 m/s
        norm = min(1.0, ground_speed_cm_s / max_speed_cm_s)
        b = int(70)
        g = int(150 - norm * 80)
        r = int(80 + norm * 100)
        color = (b, g, r)
        cv2.arrowedLine(frame, (start_x, start_y), (end_x, end_y), color, 1, tipLength=0.3)
        cv2.circle(frame, (end_x, end_y), 2, color, cv2.FILLED)

    return total_speed / max(count, 1)


def draw_cell_labels_rotated_cw(
    frame: np.ndarray,
    labels: List[CellLabel],
    orig_width: int,
) -> None:
    if not labels:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.28
    thickness = 1
    frame_height, frame_width = frame.shape[:2]

    for x, y, speed in labels:
        text = f"{speed:5.0f}"
        size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
        text_w, text_h = size
        patch_height = text_w + baseline + 4
        patch_width = text_h + 4
        patch = np.zeros((patch_height, patch_width, 3), dtype=frame.dtype)
        org = (2, patch_height - baseline - 2)
        cv2.putText(patch, text, org, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
        ph, pw = patch.shape[:2]

        x_final = int(round(y))
        y_final = int(round(orig_width - 1 - x))

        x0 = x_final - pw // 2
        y0 = y_final - ph // 2
        x1 = x0 + pw
        y1 = y0 + ph

        if x1 <= 0 or y1 <= 0 or x0 >= frame_width or y0 >= frame_height:
            continue

        clip_x0 = max(0, x0)
        clip_y0 = max(0, y0)
        clip_x1 = min(frame_width, x1)
        clip_y1 = min(frame_height, y1)

        patch_x0 = clip_x0 - x0
        patch_y0 = clip_y0 - y0
        patch_x1 = patch_x0 + (clip_x1 - clip_x0)
        patch_y1 = patch_y0 + (clip_y1 - clip_y0)

        roi = frame[clip_y0:clip_y1, clip_x0:clip_x1]
        patch_roi = patch[patch_y0:patch_y1, patch_x0:patch_x1]
        mask = patch_roi[:, :, 0] > 0
        if not np.any(mask):
            continue
        roi[mask] = patch_roi[mask]

def annotate(frame: np.ndarray, sample: Optional[TelemetrySample], frame_index: int, avg_ground_speed: float) -> None:
    overlay = frame.copy()
    height, width = frame.shape[:2]
    panel_height = 60
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), thickness=cv2.FILLED)
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text: str, y: int, color=(255, 255, 255)):
        cv2.putText(frame, text, (10, y), font, 0.7, color, 2, cv2.LINE_AA)

    speed_m_s = avg_ground_speed / 100.0
    if sample is None:
        put("HAGL: n/a", 28, (0, 200, 255))
    else:
        hagl = sample.height_over_ground_m if sample.height_over_ground_m is not None else float("nan")
        put(f"HAGL: {hagl:.2f} m", 28)
    put(f"Ground speed: {speed_m_s:.2f} m/s ({avg_ground_speed:.1f} cm/s)", 52)


def has_cuda_available() -> bool:
    if not hasattr(cv2, "cuda"):
        return False
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False


def ensure_cuda_available() -> None:
    if not has_cuda_available():
        if not hasattr(cv2, "cuda"):
            raise RuntimeError("OpenCV CUDA modules are not available in this build.")
        raise RuntimeError("No CUDA-capable device detected. At least one GPU is required.")


class CudaFarneback:
    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        ensure_cuda_available()
        self._prev_gpu: Optional[cv2.cuda_GpuMat] = None
        self._config: Dict[str, Any] = DEFAULT_FARNEBACK_PARAMS.copy()
        if params:
            self._config.update(params)
        self._farneback = self._create_cuda_flow()

    def _flow_kwargs(self) -> Dict[str, Any]:
        cfg = self._config
        return {
            "numLevels": int(cfg.get("numLevels", 5)),
            "pyrScale": float(cfg.get("pyrScale", 0.5)),
            "fastPyramids": bool(cfg.get("fastPyramids", False)),
            "winSize": int(cfg.get("winSize", 15)),
            "numIters": int(cfg.get("numIters", 3)),
            "polyN": int(cfg.get("polyN", 5)),
            "polySigma": float(cfg.get("polySigma", 1.1)),
            "flags": int(cfg.get("flags", 0)),
        }

    def _create_cuda_flow(self):
        kwargs = self._flow_kwargs()
        factories = []
        # Prefer module-style attributes first (OpenCV >= 4.5.5)
        if hasattr(cv2.cuda, "FarnebackOpticalFlow") and hasattr(cv2.cuda.FarnebackOpticalFlow, "create"):
            factories.append(cv2.cuda.FarnebackOpticalFlow.create)
        if hasattr(cv2, "cuda_FarnebackOpticalFlow") and hasattr(cv2.cuda_FarnebackOpticalFlow, "create"):
            factories.append(cv2.cuda_FarnebackOpticalFlow.create)
        if hasattr(cv2.cuda, "FarnebackOpticalFlow_create"):
            factories.append(cv2.cuda.FarnebackOpticalFlow_create)
        if hasattr(cv2, "cuda_FarnebackOpticalFlow_create"):
            factories.append(cv2.cuda_FarnebackOpticalFlow_create)

        last_exc: Optional[Exception] = None
        for factory in factories:
            try:
                try:
                    return factory(**kwargs)
                except TypeError:
                    return factory(
                        kwargs["numLevels"],
                        kwargs["pyrScale"],
                        kwargs["fastPyramids"],
                        kwargs["winSize"],
                        kwargs["numIters"],
                        kwargs["polyN"],
                        kwargs["polySigma"],
                        kwargs["flags"],
                    )
            except Exception as exc:
                last_exc = exc
        message = "OpenCV CUDA Farneback factory is unavailable or incompatible with provided parameters."
        if last_exc is not None:
            raise RuntimeError(message) from last_exc
        raise RuntimeError(message)

    def compute(self, gray_cpu: np.ndarray) -> FlowComputation:
        current_gpu = cv2.cuda_GpuMat()
        current_gpu.upload(gray_cpu)
        if self._prev_gpu is None:
            self._prev_gpu = current_gpu
            return FlowComputation(dense=None, sparse_prev=None, sparse_next=None)
        flow_gpu = self._farneback.calc(self._prev_gpu, current_gpu, None)
        self._prev_gpu = current_gpu
        return FlowComputation(dense=flow_gpu.download(), sparse_prev=None, sparse_next=None)

    @property
    def config(self) -> Dict[str, Any]:
        return dict(self._config)

    @property
    def backend(self) -> str:
        return "cuda"


class CpuFarneback:
    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._config: Dict[str, Any] = DEFAULT_FARNEBACK_PARAMS.copy()
        if params:
            self._config.update(params)

    def compute(self, gray_cpu: np.ndarray) -> FlowComputation:
        if self._prev_gray is None:
            self._prev_gray = gray_cpu
            return FlowComputation(dense=None, sparse_prev=None, sparse_next=None)
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray_cpu,
            None,
            pyr_scale=float(self._config.get("pyrScale", 0.5)),
            levels=int(self._config.get("numLevels", 5)),
            winsize=int(self._config.get("winSize", 15)),
            iterations=int(self._config.get("numIters", 3)),
            poly_n=int(self._config.get("polyN", 5)),
            poly_sigma=float(self._config.get("polySigma", 1.1)),
            flags=int(self._config.get("flags", 0)),
        )
        self._prev_gray = gray_cpu
        return FlowComputation(dense=flow, sparse_prev=None, sparse_next=None)

    @property
    def config(self) -> Dict[str, Any]:
        return dict(self._config)

    @property
    def backend(self) -> str:
        return "cpu"


class LucasKanadeFlow:
    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self._config: Dict[str, Any] = DEFAULT_LK_PARAMS.copy()
        if params:
            self._config.update(params)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._frames_since_detect = 0

    def _criteria(self) -> Tuple[int, int, float]:
        return (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            int(self._config.get("criteria_count", 30)),
            float(self._config.get("criteria_eps", 0.01)),
        )

    def _win_size(self) -> Tuple[int, int]:
        win = self._config.get("winSize", 21)
        if isinstance(win, (tuple, list)) and len(win) == 2:
            return int(win[0]), int(win[1])
        return int(win), int(win)

    def _detect_features(self, gray: np.ndarray) -> None:
        max_corners = int(self._config.get("maxCorners", 600))
        quality_level = float(self._config.get("qualityLevel", 0.01))
        min_distance = float(self._config.get("minDistance", 7.0))
        block_size = int(self._config.get("blockSize", 7))
        use_harris = bool(self._config.get("useHarrisDetector", False))
        k = float(self._config.get("k", 0.04))
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=block_size,
            useHarrisDetector=use_harris,
            k=k,
        )
        self._prev_pts = corners
        self._frames_since_detect = 0

    def compute(self, gray_cpu: np.ndarray) -> FlowComputation:
        detect_interval = int(self._config.get("detect_interval", 5))
        min_points = int(self._config.get("min_points", 60))

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) == 0:
            self._detect_features(gray_cpu)
            self._prev_gray = gray_cpu
            return FlowComputation(dense=None, sparse_prev=None, sparse_next=None)

        if self._frames_since_detect >= detect_interval or len(self._prev_pts) < min_points:
            self._detect_features(self._prev_gray)

        next_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray_cpu,
            self._prev_pts,
            None,
            winSize=self._win_size(),
            maxLevel=int(self._config.get("maxLevel", 3)),
            criteria=self._criteria(),
        )

        if next_pts is None or status is None:
            self._detect_features(gray_cpu)
            self._prev_gray = gray_cpu
            return FlowComputation(dense=None, sparse_prev=None, sparse_next=None)

        status_mask = status.reshape(-1) == 1
        good_prev = self._prev_pts.reshape(-1, 2)[status_mask]
        good_next = next_pts.reshape(-1, 2)[status_mask]

        if len(good_prev) == 0:
            self._detect_features(gray_cpu)
            self._prev_gray = gray_cpu
            return FlowComputation(dense=None, sparse_prev=None, sparse_next=None)

        self._prev_pts = good_next.reshape(-1, 1, 2)
        self._prev_gray = gray_cpu
        self._frames_since_detect += 1

        return FlowComputation(
            dense=None,
            sparse_prev=good_prev.astype(np.float32),
            sparse_next=good_next.astype(np.float32),
        )

    @property
    def config(self) -> Dict[str, Any]:
        return dict(self._config)

    @property
    def backend(self) -> str:
        return "cpu"

    @property
    def method(self) -> str:
        return "lucas-kanade"


def create_flow_engine(method: str, params: Dict[str, Any]) -> Tuple[object, str]:
    method = method.lower()
    if method == "farneback":
        if has_cuda_available():
            try:
                engine = CudaFarneback(params)
                print("Using CUDA Farneback optical flow backend.")
                return engine, "cuda"
            except Exception as exc:
                print(
                    f"Warning: CUDA optical flow initialisation failed ({exc}); using CPU Farneback optical flow backend."
                )
        else:
            print("CUDA backend unavailable; using CPU Farneback optical flow backend.")
        engine = CpuFarneback(params)
        return engine, "cpu"

    if method in {"lucas-kanade", "lk", "lucaskanade"}:
        print("Using Lucas-Kanade sparse optical flow backend.")
        engine = LucasKanadeFlow(params)
        return engine, "cpu"

    raise ValueError(f"Unsupported optical flow method '{method}'.")


def process_session(
    folder: Path,
    grid: int,
    output_fps: float,
    flow_method: str,
    flow_params: Dict[str, Any],
    preprocessor: Optional[FramePreprocessor],
    fov_h_deg: float,
    fov_v_deg: float,
    tilt_deg: float,
) -> Tuple[Path, Dict[str, Any]]:
    video_ts = folder / "video.ts"
    video_mp4 = folder / "video.mp4"
    video_path = video_ts if video_ts.exists() else video_mp4
    telemetry_path = folder / "telemetry.jsonl"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video.ts or video.mp4 in {folder}")
    if not telemetry_path.exists():
        raise FileNotFoundError(f"Missing telemetry at {telemetry_path}")

    timeline = TelemetryTimeline(load_telemetry(telemetry_path))
    print(f"Using video file {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = max(output_fps, 1.0)

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        raise RuntimeError("Video appears to be empty; no frames available.")
    input_frames = 1

    first_processed = preprocessor.apply(first_frame) if preprocessor is not None else first_frame
    processed_height, processed_width = first_processed.shape[:2]
    if processed_height <= 0 or processed_width <= 0:
        raise RuntimeError("Preprocessed frame has invalid dimensions")
    rotated_width, rotated_height = processed_height, processed_width
    rotation_predictor = RotationFlowPredictor(processed_width, processed_height, fov_h_deg, fov_v_deg)
    prev_rotation_matrix: Optional[np.ndarray] = None

    effective_output_fps = output_fps if output_fps > 0 else DEFAULT_TARGET_OUTPUT_FPS
    if fps > 0 and effective_output_fps > fps:
        effective_output_fps = fps
    if effective_output_fps <= 0:
        effective_output_fps = DEFAULT_TARGET_OUTPUT_FPS

    timestamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    output_video = folder / f"opticalflow_{timestamp}.mp4"
    fourcc_choices = [
        (cv2.VideoWriter_fourcc(*"avc1"), "H264/avc1"),
        (cv2.VideoWriter_fourcc(*"mp4v"), "MPEG4/mp4v"),
    ]

    writer = None
    for fourcc, name in fourcc_choices:
        writer = cv2.VideoWriter(str(output_video), fourcc, effective_output_fps, (rotated_width, rotated_height))
        if writer.isOpened():
            print(f"Using VideoWriter codec {name}")
            break
        writer.release()
        writer = None
    if writer is None or not writer.isOpened():
        raise RuntimeError("Failed to initialise VideoWriter with available codecs (need avc1 or mp4v support)")

    flow_engine, flow_backend = create_flow_engine(flow_method, flow_params)
    start_time = timeline.start_time

    processed_frames = 0
    flow_frames = 0
    flow_time_total = 0.0
    next_output_time = 0.0
    last_progress_time = time.perf_counter()
    progress_interval = 5.0  # seconds

    def describe_preprocessor() -> Dict[str, Any]:
        if preprocessor is None:
            return {
                "uses_undistort": False,
                "uses_projection": False,
                "camera_matrix": None,
                "dist_coeffs": None,
                "homography": None,
                "homography_size": None,
            }
        return preprocessor.describe()

    preprocessor_info = describe_preprocessor()

    def process_frame(frame_index: int, frame_bgr: np.ndarray, preprocessed_override: Optional[np.ndarray] = None) -> bool:
        nonlocal processed_frames, flow_frames, flow_time_total, next_output_time, last_progress_time
        nonlocal prev_rotation_matrix

        frame_time_sec = frame_index / fps if fps > 0 else (processed_frames / max(effective_output_fps, 1.0))
        if effective_output_fps > 0 and frame_time_sec + 1e-9 < next_output_time:
            return False

        processed_bgr = (
            preprocessed_override if preprocessed_override is not None else (preprocessor.apply(frame_bgr) if preprocessor else frame_bgr)
        )

        gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)
        flow_start = time.perf_counter()
        flow_result: FlowComputation = flow_engine.compute(gray)
        flow_time_total += time.perf_counter() - flow_start
        if flow_result.has_flow:
            flow_frames += 1

        frame_time = start_time + frame_time_sec
        telemetry_sample = timeline.sample_at(frame_time)
        height_m = telemetry_sample.height_over_ground_m
        if height_m is None or height_m <= 0:
            height_m = 1.0
        pitch_deg = telemetry_sample.attitude.get("pitch", 0.0) if telemetry_sample.attitude else 0.0
        ground_mask, border_row = compute_ground_mask(gray.shape[0], gray.shape[1], fov_v_deg, tilt_deg, pitch_deg)
        rotation_matrix = _attitude_to_rotation_matrix(telemetry_sample.attitude)
        rotation_delta: Optional[np.ndarray] = None
        if rotation_matrix is not None and prev_rotation_matrix is not None:
            rotation_delta = prev_rotation_matrix.T @ rotation_matrix
            if np.allclose(rotation_delta, np.eye(3), atol=1e-6):
                rotation_delta = None

        frame_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        avg_speed = 0.0
        cell_labels: List[CellLabel] = []
        if flow_result.dense is not None:
            if rotation_delta is not None:
                rotation_flow = rotation_predictor.predict_dense(rotation_delta)
                flow_result.dense -= rotation_flow
            avg_speed, cell_labels = draw_flow_grid(
                frame_vis,
                flow_result.dense,
                grid=grid,
                height_m=height_m,
                fov_h_deg=fov_h_deg,
                fov_v_deg=fov_v_deg,
                tilt_deg=tilt_deg,
                frame_rate=fps,
                valid_mask=ground_mask,
                border_row=border_row,
            )
        elif flow_result.sparse_prev is not None and flow_result.sparse_next is not None:
            if rotation_delta is not None and len(flow_result.sparse_prev) > 0:
                rotation_sparse = rotation_predictor.predict_sparse(flow_result.sparse_prev, rotation_delta)
                displacement = flow_result.sparse_next - flow_result.sparse_prev
                adjusted = displacement - rotation_sparse
                flow_result.sparse_next = flow_result.sparse_prev + adjusted
            avg_speed = draw_sparse_flow(
                frame_vis,
                flow_result.sparse_prev,
                flow_result.sparse_next,
                height_m=height_m,
                fov_h_deg=fov_h_deg,
                fov_v_deg=fov_v_deg,
                tilt_deg=tilt_deg,
                frame_rate=fps,
            )
        frame_vis = cv2.convertScaleAbs(frame_vis, alpha=1.25, beta=15)
        frame_vis = cv2.rotate(frame_vis, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if cell_labels:
            draw_cell_labels_rotated_cw(frame_vis, cell_labels, gray.shape[1])
        annotate(frame_vis, telemetry_sample, processed_frames, avg_speed)
        writer.write(frame_vis)
        processed_frames += 1
        if rotation_matrix is not None:
            prev_rotation_matrix = rotation_matrix
        if effective_output_fps > 0:
            next_output_time = processed_frames / effective_output_fps
        else:
            next_output_time = frame_time_sec

        now = time.perf_counter()
        if now - last_progress_time >= progress_interval:
            elapsed = now - total_start
            avg_flow = (flow_time_total / max(flow_frames, 1)) * 1000.0
            output_rate = processed_frames / max(elapsed, 1e-6)
            print(
                f"[{processed_frames:05d}] elapsed {elapsed:6.2f}s | avg flow {avg_flow:5.1f} ms | effective {output_rate:4.1f} fps"
            )
            last_progress_time = now
        return True

    total_start = time.perf_counter()
    interrupted = False
    try:
        process_frame(0, first_frame, preprocessed_override=first_processed)

        frame_index = 1
        while True:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break
            input_frames += 1
            process_frame(frame_index, frame_bgr)
            frame_index += 1
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nProcessing interrupted by user at frame {processed_frames}.")
    finally:
        cap.release()
        writer.release()

    total_time = time.perf_counter() - total_start
    avg_flow_ms = (flow_time_total / max(flow_frames, 1)) * 1000.0
    avg_flow_ms_all = (flow_time_total / max(processed_frames, 1)) * 1000.0

    stats = {
        "video_path": str(video_path),
        "input_fps": float(fps),
        "output_fps": float(effective_output_fps),
        "input_frames": int(input_frames),
        "processed_frames": int(processed_frames),
        "flow_frames": int(flow_frames),
        "total_time_s": float(total_time),
        "flow_time_s": float(flow_time_total),
        "flow_avg_ms": float(avg_flow_ms),
        "flow_avg_ms_all": float(avg_flow_ms_all),
        "flow_method": flow_method,
        "flow_params": flow_engine.config,
        "flow_backend": flow_backend,
        "preprocessing": preprocessor_info,
        "fov_h_deg": float(fov_h_deg),
        "fov_v_deg": float(fov_v_deg),
        "tilt_deg": float(tilt_deg),
        "interrupted": bool(interrupted),
    }
    return output_video, stats


def load_params_record(path: Path, key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path.exists():
        print(f"Parameters file {path} not found; skipping parameter reuse.")
        return None
    selected: Optional[Dict[str, Any]] = None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if key is not None:
                    if record.get("key") == key:
                        selected = record
                else:
                    selected = record
    except OSError as exc:
        print(f"Failed to read parameter history {path}: {exc}")
        return None
    if selected is None and key is not None:
        print(f"No matching parameter entry for key '{key}' in {path}")
    return selected


def store_params_record(path: Path, record: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError as exc:
        print(f"Warning: failed to store parameters in {path}: {exc}")


def merge_preprocess_settings(base: PreprocessSettings, override: Optional[Dict[str, Any]]) -> PreprocessSettings:
    settings = PreprocessSettings(
        camera_matrix=base.camera_matrix.copy() if base.camera_matrix is not None else None,
        dist_coeffs=base.dist_coeffs.copy() if base.dist_coeffs is not None else None,
        homography=base.homography.copy() if base.homography is not None else None,
        homography_size=base.homography_size,
    )
    if not override:
        return settings

    matrix = _to_matrix(override.get("camera_matrix"))
    if matrix is not None:
        settings.camera_matrix = matrix
    dist = _to_vector(override.get("dist_coeffs"))
    if dist is not None:
        settings.dist_coeffs = dist
    homography = _to_matrix(override.get("homography"))
    if homography is not None:
        settings.homography = homography
    size = _parse_size(override.get("homography_size"))
    if size is not None:
        settings.homography_size = size
    return settings


def resolve_params_path(base: Path, token: Optional[str]) -> Optional[Path]:
    if token is None:
        return None
    path = Path(token)
    if not path.is_absolute():
        path = base / path
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute CUDA-accelerated Farneback optical flow overlay for a session.")
    parser.add_argument(
        "session_folder",
        type=Path,
        help="Path to capture folder containing video.ts (or video.mp4) and telemetry.jsonl.",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=64,
        help="Number of grid cells per axis for flow visualisation (default: 64).",
    )
    parser.add_argument(
        "--load-params",
        nargs="?",
        const="optical_flow_params.jsonl",
        default=None,
        help="Load previous configuration from a JSONL file (defaults to optical_flow_params.jsonl in the session folder).",
    )
    parser.add_argument(
        "--store-params",
        nargs="?",
        const="optical_flow_params.jsonl",
        default=None,
        help="Append the current configuration and runtime stats to a JSONL file.",
    )
    parser.add_argument(
        "--params-key",
        type=str,
        default=None,
        help="Optional key for selecting and storing parameter records (defaults to resolved session path).",
    )
    parser.add_argument(
        "--flow-method",
        type=str,
        choices=["farneback", "lucas-kanade", "lk"],
        default=None,
        help="Optical flow method to use (default: farneback).",
    )
    args = parser.parse_args(argv)

    session_folder = args.session_folder
    if not session_folder.exists():
        print(f"Session folder {session_folder} does not exist", file=sys.stderr)
        return 1
    session_folder = session_folder.resolve()

    params_key = args.params_key or str(session_folder)
    load_path = resolve_params_path(session_folder, args.load_params)
    store_path = resolve_params_path(session_folder, args.store_params)

    metadata = load_metadata(session_folder)
    resolution = metadata.get("resolution") or {}
    width = int(resolution.get("width", 0) or 0)
    height = int(resolution.get("height", 0) or 0)

    fov_h_deg = float(metadata.get("fov_deg", 90.0))
    if width > 0 and height > 0:
        fov_v_guess = compute_vertical_fov_deg(fov_h_deg, width, height)
    else:
        fov_v_guess = 60.0
    fov_v_deg = float(metadata.get("fov_v_deg", fov_v_guess))
    tilt_deg = float(metadata.get("tilt_deg", 45.0))

    preprocess_settings = extract_preprocess_settings(metadata)

    params_record = load_params_record(load_path, params_key) if load_path is not None else None
    if params_record is not None and load_path is not None:
        print(f"Loaded parameter set from {load_path} (key={params_key})")

    cli_flow_method = args.flow_method
    try:
        flow_method = normalize_flow_method(cli_flow_method or "farneback")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    def default_flow_params(method: str) -> Dict[str, Any]:
        return (DEFAULT_FARNEBACK_PARAMS if method == "farneback" else DEFAULT_LK_PARAMS).copy()

    flow_params = default_flow_params(flow_method)
    output_fps = DEFAULT_TARGET_OUTPUT_FPS
    grid = max(1, int(args.grid))

    if params_record:
        flow_config = params_record.get("flow_config", {})
        if isinstance(flow_config, dict):
            stored_method = flow_config.get("method") or flow_config.get("flow_method")
            if stored_method and cli_flow_method is None:
                try:
                    flow_method = normalize_flow_method(stored_method)
                    flow_params = default_flow_params(flow_method)
                except ValueError:
                    pass
            overrides = flow_config.get("flow_params") or flow_config.get("farneback_params")
            if isinstance(overrides, dict):
                flow_params.update(overrides)
            if "output_fps" in flow_config:
                try:
                    output_fps = float(flow_config["output_fps"])
                except (TypeError, ValueError):
                    pass
            if "grid" in flow_config:
                try:
                    grid = int(flow_config["grid"])
                except (TypeError, ValueError):
                    pass
            if "fov_h_deg" in flow_config:
                try:
                    fov_h_deg = float(flow_config["fov_h_deg"])
                except (TypeError, ValueError):
                    pass
            if "fov_v_deg" in flow_config:
                try:
                    fov_v_deg = float(flow_config["fov_v_deg"])
                except (TypeError, ValueError):
                    pass
            if "tilt_deg" in flow_config:
                try:
                    tilt_deg = float(flow_config["tilt_deg"])
                except (TypeError, ValueError):
                    pass
        preprocess_settings = merge_preprocess_settings(preprocess_settings, params_record.get("preprocessing"))

    grid = max(1, int(grid))

    preprocessor = FramePreprocessor(preprocess_settings) if preprocess_settings.is_active() else None

    try:
        output_video, stats = process_session(
            session_folder,
            grid=grid,
            output_fps=output_fps,
            flow_method=flow_method,
            flow_params=flow_params,
            preprocessor=preprocessor,
            fov_h_deg=fov_h_deg,
            fov_v_deg=fov_v_deg,
            tilt_deg=tilt_deg,
        )
    except Exception as exc:
        print(f"Failed to process session: {exc}", file=sys.stderr)
        return 1

    print(f"Optical flow visualisation written to {output_video}")
    print(
        f"Processed {stats['processed_frames']} frames (input {stats['input_frames']} @ {stats['input_fps']:.2f} fps) "
        f"into {stats['output_fps']:.2f} fps output."
    )
    print(f"Optical flow method: {stats['flow_method']} (backend: {stats['flow_backend']})")
    print(f"Total processing time: {stats['total_time_s']:.2f}s")
    print(
        f"Average optical flow time: {stats['flow_avg_ms']:.2f} ms per frame "
        f"({stats['flow_frames']} frames with flow)."
    )
    if stats.get("interrupted"):
        print("Warning: processing interrupted by user; output video may be truncated.")

    if store_path is not None:
        record = {
            "run_id": time.strftime("%Y%m%dT%H%M%S", time.localtime()),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "key": params_key,
            "session_folder": str(session_folder),
            "video_path": stats["video_path"],
            "grid": grid,
            "flow_method": stats["flow_method"],
            "flow_backend": stats["flow_backend"],
            "flow_config": {
                "method": stats["flow_method"],
                "backend": stats["flow_backend"],
                "output_fps": stats["output_fps"],
                "flow_params": stats["flow_params"],
                "grid": grid,
                "fov_h_deg": stats["fov_h_deg"],
                "fov_v_deg": stats["fov_v_deg"],
                "tilt_deg": stats["tilt_deg"],
            },
            "preprocessing": stats["preprocessing"],
            "timing": {
                "total_seconds": stats["total_time_s"],
                "flow_total_seconds": stats["flow_time_s"],
                "flow_avg_ms": stats["flow_avg_ms"],
                "flow_avg_ms_all": stats["flow_avg_ms_all"],
                "processed_frames": stats["processed_frames"],
                "flow_frames": stats["flow_frames"],
                "input_frames": stats["input_frames"],
            },
        }
        store_params_record(store_path, record)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
