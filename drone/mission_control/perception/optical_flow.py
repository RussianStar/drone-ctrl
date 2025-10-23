"""Farneback-based optical flow pipeline with modular preprocessing steps.

The estimator keeps backwards compatibility with the earlier interface while
adding knobs for undistortion, rotation compensation, ROI masking, and robust
metric conversion so individual improvements can be benchmarked against each
other.  Each option is exposed through ``OpticalFlowParameters`` to make it
easy to instantiate different pipeline variants from scripts or tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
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
    downscale: float = 1.0
    gradient_threshold: float = 10.0
    trimmed_mean_quantile: float = 0.2
    huber_delta: float = 1.5
    ema_alpha: float = 0.0
    enable_undistort: bool = False
    enable_roi: bool = True
    enable_rotation_rectify: bool = False
    enable_ipm_scaling: bool = False
    enable_divergence_metrics: bool = True
    roi_bottom_fraction: float = 0.66
    roi_margin_px: int = 8
    roi_static_mask: Optional[np.ndarray] = field(default=None, compare=False, repr=False)

    def with_updates(self, **overrides) -> "OpticalFlowParameters":
        return replace(self, **overrides)


@dataclass
class OpticalFlowResult:
    vx_body: float
    vy_body: float
    quality: float
    mean_flow_px: Tuple[float, float]
    points_used: int
    inlier_ratio: float = 0.0
    divergence: float = 0.0
    shear: float = 0.0
    rotation_compensated: bool = False
    roi_mask: Optional[np.ndarray] = field(default=None, repr=False)


class OpticalFlowEstimator:
    """Lucas–Kanade / Farneback style optical flow with geometry handling."""

    def __init__(self, params: OpticalFlowParameters | None = None) -> None:
        self.params = params or OpticalFlowParameters()
        self._tilt_rad = math.radians(self.params.mount_tilt_deg)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_rotation: Optional[np.ndarray] = None
        self._focal_px_x: Optional[float] = None
        self._focal_px_y: Optional[float] = None
        self._intrinsics_shape: Optional[Tuple[int, int]] = None
        self._camera_matrix: Optional[np.ndarray] = None
        self._camera_matrix_inv: Optional[np.ndarray] = None
        self._dist_coeffs: Optional[np.ndarray] = None
        self._undistort_map1: Optional[np.ndarray] = None
        self._undistort_map2: Optional[np.ndarray] = None
        self._undistort_shape: Optional[Tuple[int, int]] = None
        self._roi_mask: Optional[np.ndarray] = None
        self._ema_velocity = np.zeros(2, dtype=np.float64)
        self._ema_initialised = False

    # ------------------------------------------------------------------ public

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_rotation = None
        self._ema_velocity[:] = 0.0
        self._ema_initialised = False

    def update_params(self, params: OpticalFlowParameters) -> None:
        self.params = params
        self._tilt_rad = math.radians(self.params.mount_tilt_deg)
        self._focal_px_x = None
        self._focal_px_y = None
        self._roi_mask = None
        self._intrinsics_shape = None

    def set_camera_intrinsics(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
    ) -> None:
        self._camera_matrix = camera_matrix.astype(np.float64)
        self._camera_matrix_inv = np.linalg.inv(self._camera_matrix)
        self._intrinsics_shape = (
            int(round(self._camera_matrix[1, 2] * 2)),
            int(round(self._camera_matrix[0, 2] * 2)),
        )
        self._dist_coeffs = dist_coeffs.astype(np.float64) if dist_coeffs is not None else None
        self._undistort_map1 = None
        self._undistort_map2 = None
        self._undistort_shape = None

    def set_undistort_maps(self, map1: np.ndarray, map2: np.ndarray) -> None:
        self._undistort_map1 = map1
        self._undistort_map2 = map2
        if map1 is not None:
            self._undistort_shape = tuple(int(v) for v in map1.shape[:2])

    def set_roi_mask(self, mask: np.ndarray) -> None:
        if mask.ndim != 2:
            raise ValueError("ROI mask must be 2D")
        self._roi_mask = mask.astype(bool)

    def estimate(
        self,
        frame: np.ndarray,
        altitude_m: float,
        dt: float,
        gyro_rad_s: Optional[Tuple[float, float, float]] = None,
        rotation_matrix: Optional[np.ndarray] = None,
        camera_matrix: Optional[np.ndarray] = None,
    ) -> OpticalFlowResult:
        if dt <= 0:
            raise ValueError("dt must be positive")

        gray = self._ensure_gray(frame)

        gray = self._apply_undistort(gray)

        if camera_matrix is not None:
            self.set_camera_intrinsics(camera_matrix)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_rotation = rotation_matrix
            return OpticalFlowResult(0.0, 0.0, 0.0, (0.0, 0.0), 0, roi_mask=self._get_roi_mask(gray.shape))

        prev_gray = self._prev_gray
        curr_gray = gray
        rotation_applied = False

        if self.params.enable_rotation_rectify:
            curr_gray, rotation_applied = self._rectify_rotation(
                prev_gray,
                curr_gray,
                gyro_rad_s=gyro_rad_s,
                rotation_matrix=rotation_matrix,
                dt=dt,
            )

        downscale = max(1e-3, min(1.0, float(self.params.downscale)))
        if not math.isclose(downscale, 1.0):
            prev_small = cv2.resize(prev_gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr_gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev_gray
            curr_small = curr_gray

        flow = self._calc_flow(prev_small, curr_small)

        if not math.isclose(downscale, 1.0):
            flow = cv2.resize(flow, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_LINEAR)
            flow /= downscale

        roi_mask = self._get_roi_mask(prev_gray.shape)
        mask = roi_mask
        if self.params.gradient_threshold > 0 and cv2 is not None:
            gradient_mask = self._compute_gradient_mask(prev_gray)
            mask = gradient_mask if mask is None else (gradient_mask & mask)

        (
            mean_flow,
            quality,
            points_used,
            inlier_ratio,
            selected_flow,
        ) = self._summarise_flow(flow, mask)

        self._prev_gray = gray
        self._prev_rotation = rotation_matrix

        if points_used == 0:
            return OpticalFlowResult(
                0.0,
                0.0,
                quality,
                mean_flow,
                points_used,
                inlier_ratio=inlier_ratio,
                rotation_compensated=rotation_applied,
                roi_mask=roi_mask,
            )

        vx_cam, vy_cam = self._flow_to_velocity(mean_flow, altitude_m, dt, prev_gray.shape)
        vx_body, vy_body = self._camera_to_body(vx_cam, vy_cam)

        if self.params.ema_alpha > 0:
            vx_body, vy_body = self._apply_ema(vx_body, vy_body)

        divergence = 0.0
        shear = 0.0
        if self.params.enable_divergence_metrics and cv2 is not None:
            divergence, shear = self._flow_field_metrics(flow, mask)

        return OpticalFlowResult(
            vx_body,
            vy_body,
            quality,
            mean_flow,
            points_used,
            inlier_ratio=inlier_ratio,
            divergence=divergence,
            shear=shear,
            rotation_compensated=rotation_applied,
            roi_mask=roi_mask,
        )

    # -------------------------------------------------------------- internals

    def _ensure_gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.uint8)
        if frame.ndim == 3 and frame.shape[2] == 3:
            if cv2 is None:
                raise RuntimeError("opencv-python is required for colour frame conversion")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raise ValueError("Frame must be grayscale or BGR format")

    def _apply_undistort(self, image: np.ndarray) -> np.ndarray:
        if not self.params.enable_undistort:
            return image
        if cv2 is None:
            raise RuntimeError("opencv-python is required for undistortion")

        shape = image.shape[:2]
        if (
            self._undistort_map1 is None
            or self._undistort_map2 is None
            or self._undistort_shape != shape
        ):
            self._init_undistort_maps(shape)
        if self._undistort_map1 is None or self._undistort_map2 is None:
            return image
        return cv2.remap(image, self._undistort_map1, self._undistort_map2, cv2.INTER_LINEAR)

    def _init_undistort_maps(self, shape: Tuple[int, int]) -> None:
        if cv2 is None:
            return
        if self._undistort_map1 is not None and self._undistort_shape == shape:
            return
        if self._camera_matrix is None:
            self._ensure_intrinsics(shape)
        if self._camera_matrix is None:
            return
        dist_coeffs = self._dist_coeffs if self._dist_coeffs is not None else np.zeros(5)
        width = int(shape[1])
        height = int(shape[0])
        map1, map2 = cv2.initUndistortRectifyMap(
            self._camera_matrix,
            dist_coeffs,
            None,
            self._camera_matrix,
            (width, height),
            cv2.CV_32FC1,
        )
        self._undistort_map1 = map1
        self._undistort_map2 = map2
        self._undistort_shape = shape

    def _rectify_rotation(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        *,
        gyro_rad_s: Optional[Tuple[float, float, float]],
        rotation_matrix: Optional[np.ndarray],
        dt: float,
    ) -> Tuple[np.ndarray, bool]:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for rotation rectification")
        if self._camera_matrix is None or self._intrinsics_shape != prev_gray.shape:
            self._ensure_intrinsics(prev_gray.shape)
        if self._camera_matrix is None or self._camera_matrix_inv is None:
            return curr_gray, False

        if rotation_matrix is not None and self._prev_rotation is not None:
            r_rectify = self._prev_rotation.T @ rotation_matrix
        elif gyro_rad_s is not None:
            delta = np.asarray(gyro_rad_s, dtype=np.float64) * float(dt)
            angle = np.linalg.norm(delta)
            if angle <= 1e-9:
                return curr_gray, False
            axis = delta / angle
            r_delta, _ = cv2.Rodrigues(axis * angle)
            r_rectify = r_delta.T
        else:
            return curr_gray, False

        h_rectify = self._camera_matrix @ r_rectify @ self._camera_matrix_inv
        warped = cv2.warpPerspective(
            curr_gray,
            h_rectify,
            (curr_gray.shape[1], curr_gray.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return warped, True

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

    def _compute_gradient_mask(self, frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return np.ones_like(frame, dtype=bool)
        grad_x = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        return magnitude > float(self.params.gradient_threshold)

    def _summarise_flow(
        self,
        flow: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[Tuple[float, float], float, int, float, np.ndarray]:
        h, w, _ = flow.shape
        if mask is None:
            total_points = h * w
            vectors = flow.reshape(-1, 2)
        else:
            mask_flat = mask.reshape(-1)
            total_points = int(mask_flat.sum())
            vectors = flow.reshape(-1, 2)[mask_flat]

        if vectors.size == 0:
            return (0.0, 0.0), 0.0, 0, 0.0, np.empty((0, 2), dtype=np.float32)

        magnitudes = np.linalg.norm(vectors, axis=1)
        selected = np.ones(magnitudes.shape, dtype=bool)

        q = float(self.params.trimmed_mean_quantile)
        if 0.0 < q < 0.5 and magnitudes.size > 10:
            lower = np.quantile(magnitudes, q)
            upper = np.quantile(magnitudes, 1.0 - q)
            selected &= (magnitudes >= lower) & (magnitudes <= upper)

        vectors = vectors[selected]
        magnitudes = magnitudes[selected]

        if vectors.size == 0:
            return (0.0, 0.0), 0.0, 0, 0.0, np.empty((0, 2), dtype=np.float32)

        mean_vector = self._huber_mean(vectors, self.params.huber_delta)
        quality = float(np.mean(magnitudes > float(self.params.quality_threshold)))
        points_used = int(vectors.shape[0])
        inlier_ratio = points_used / max(1, total_points)

        return (
            (float(mean_vector[0]), float(mean_vector[1])),
            quality,
            points_used,
            float(inlier_ratio),
            vectors,
        )

    def _huber_mean(self, vectors: np.ndarray, delta: float) -> np.ndarray:
        if vectors.size == 0:
            return np.zeros(2, dtype=float)
        mean = np.mean(vectors, axis=0)
        if delta <= 0:
            return mean
        for _ in range(3):
            residuals = vectors - mean
            norms = np.linalg.norm(residuals, axis=1)
            weights = np.ones_like(norms)
            mask = norms > delta
            weights[mask] = delta / np.maximum(norms[mask], 1e-9)
            weighted = np.sum(vectors * weights[:, None], axis=0)
            total_weight = float(np.sum(weights))
            if total_weight <= 1e-9:
                break
            mean = weighted / total_weight
        return mean

    def _flow_to_velocity(
        self,
        mean_flow: Tuple[float, float],
        altitude_m: float,
        dt: float,
        shape: Tuple[int, int],
    ) -> Tuple[float, float]:
        self._ensure_intrinsics(shape)
        assert self._focal_px_x is not None and self._focal_px_y is not None

        flow_x, flow_y = mean_flow
        ang_x = flow_x / self._focal_px_x
        ang_y = flow_y / self._focal_px_y

        if self.params.enable_ipm_scaling:
            scale = max(1e-3, math.tan(self._tilt_rad))
            vx = altitude_m * ang_x / dt
            vy = altitude_m * (ang_y / max(scale, 1e-6)) / dt
            return vx, vy

        vx = altitude_m * ang_x / dt
        vy = altitude_m * ang_y / dt
        return vx, vy

    def _camera_to_body(self, vx_cam: float, vy_cam: float) -> Tuple[float, float]:
        cos_tilt = math.cos(self._tilt_rad)
        sin_tilt = math.sin(self._tilt_rad)
        vx_body_forward = vy_cam * cos_tilt
        vz_body_down = vy_cam * sin_tilt
        vy_body_right = vx_cam
        _ = vz_body_down
        return vx_body_forward, vy_body_right

    def _apply_ema(self, vx_body: float, vy_body: float) -> Tuple[float, float]:
        alpha = float(self.params.ema_alpha)
        if alpha <= 0:
            return vx_body, vy_body
        measured = np.array([vx_body, vy_body], dtype=np.float64)
        if not self._ema_initialised:
            self._ema_velocity[:] = measured
            self._ema_initialised = True
        else:
            self._ema_velocity = alpha * measured + (1.0 - alpha) * self._ema_velocity
        return float(self._ema_velocity[0]), float(self._ema_velocity[1])

    def _flow_field_metrics(
        self,
        flow: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        if cv2 is None:
            return 0.0, 0.0
        fx = cv2.Sobel(flow[..., 0], cv2.CV_32F, 1, 0, ksize=3)
        fy = cv2.Sobel(flow[..., 1], cv2.CV_32F, 0, 1, ksize=3)
        divergence = fx + fy
        shear_xy = cv2.Sobel(flow[..., 0], cv2.CV_32F, 0, 1, ksize=3)
        shear_yx = cv2.Sobel(flow[..., 1], cv2.CV_32F, 1, 0, ksize=3)
        shear = shear_xy - shear_yx
        if mask is not None:
            valid = mask.astype(bool)
            div_values = divergence[valid]
            shear_values = shear[valid]
        else:
            div_values = divergence.reshape(-1)
            shear_values = shear.reshape(-1)
        if div_values.size == 0:
            return 0.0, 0.0
        return float(np.mean(div_values)), float(np.mean(np.abs(shear_values)))

    def _get_roi_mask(self, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if not self.params.enable_roi:
            return None
        if self.params.roi_static_mask is not None:
            mask = self.params.roi_static_mask
            if mask.shape != shape:
                raise ValueError("Provided ROI mask does not match frame shape")
            return mask.astype(bool)

        if self._roi_mask is not None and self._roi_mask.shape == shape:
            return self._roi_mask

        height, width = shape
        mask = np.zeros((height, width), dtype=bool)
        self._ensure_intrinsics(shape)
        cy = height / 2.0
        fy = self._focal_px_y if self._focal_px_y is not None else height / 2.0
        horizon = int(round(cy - fy * math.tan(self._tilt_rad)))
        horizon = max(0, min(height - 1, horizon))
        bottom_start = int(height * (1.0 - float(self.params.roi_bottom_fraction)))
        y_start = max(horizon + int(self.params.roi_margin_px), bottom_start)
        y_start = max(0, min(height - 1, y_start))
        mask[y_start:, :] = True
        if self.params.roi_margin_px > 0:
            margin = int(self.params.roi_margin_px)
            mask[:, :margin] = False
            mask[:, width - margin :] = False
        self._roi_mask = mask
        return mask

    def _ensure_intrinsics(self, shape: Tuple[int, int]) -> None:
        height, width = shape
        if width <= 0 or height <= 0:
            raise ValueError("Invalid frame dimensions")
        if self._camera_matrix is not None and self._intrinsics_shape == shape:
            fx = self._camera_matrix[0, 0]
            fy = self._camera_matrix[1, 1]
            self._focal_px_x = fx
            self._focal_px_y = fy
            return
        if self._focal_px_x is None or self._intrinsics_shape != shape:
            fov_rad = math.radians(self.params.fov_deg)
            fx = (width / 2.0) / math.tan(max(1e-6, fov_rad / 2.0))
            fy = (height / 2.0) / math.tan(max(1e-6, fov_rad / 2.0))
            self._focal_px_x = fx
            self._focal_px_y = fy
            cx = width / 2.0
            cy = height / 2.0
            self._camera_matrix = np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self._camera_matrix_inv = np.linalg.inv(self._camera_matrix)
            self._intrinsics_shape = shape
