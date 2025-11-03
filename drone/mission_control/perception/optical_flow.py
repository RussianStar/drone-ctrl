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
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


@dataclass(frozen=True)
class OpticalFlowParameters:
    method: str = "farneback"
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
    lk_max_corners: int = 800
    lk_quality_level: float = 0.01
    lk_min_distance: float = 7.0
    lk_block_size: int = 7
    lk_use_harris_detector: bool = False
    lk_harris_k: float = 0.04
    lk_win_size: int = 21
    lk_max_level: int = 3
    lk_criteria_count: int = 30
    lk_criteria_eps: float = 0.01
    lk_max_error: float = 12.0
    dis_preset: str = "medium"
    dis_use_spatial_propagation: bool = True
    dis_patch_size: int = 8
    dis_patch_stride: int = 4
    dis_gradient_descent_iterations: int = 25
    dis_finest_scale: int = 2
    dis_var_iterations: int = 5
    dis_var_alpha: float = 18.0
    dis_var_delta: float = 0.08
    dis_var_gamma: float = 15.0
    dis_use_mean_normalization: bool = True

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
    """Lucas–Kanade / Farneback / DIS optical flow with geometry handling."""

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
        self._dis_estimator: Optional[Any] = None
        self._dis_config_signature: Optional[Tuple[Any, ...]] = None

    # ------------------------------------------------------------------ public

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_rotation = None
        self._ema_velocity[:] = 0.0
        self._ema_initialised = False
        self._dis_estimator = None
        self._dis_config_signature = None

    def update_params(self, params: OpticalFlowParameters) -> None:
        self.params = params
        self._tilt_rad = math.radians(self.params.mount_tilt_deg)
        self._focal_px_x = None
        self._focal_px_y = None
        self._roi_mask = None
        self._intrinsics_shape = None
        self._dis_estimator = None
        self._dis_config_signature = None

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

        method_raw = (self.params.method or "farneback").strip().lower()
        method = self._normalise_method_name(method_raw)
        if method not in {"farneback", "lucas_kanade", "dis"}:
            raise ValueError(f"Unsupported optical flow method '{self.params.method}'.")

        downscale = max(1e-3, min(1.0, float(self.params.downscale)))
        if method == "lucas_kanade":
            downscale = 1.0

        if not math.isclose(downscale, 1.0):
            prev_small = cv2.resize(prev_gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(curr_gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        else:
            prev_small = prev_gray
            curr_small = curr_gray

        roi_mask = self._get_roi_mask(prev_gray.shape)
        mask = roi_mask
        if self.params.gradient_threshold > 0 and cv2 is not None:
            gradient_mask = self._compute_gradient_mask(prev_gray)
            mask = gradient_mask if mask is None else (gradient_mask & mask)

        flow_dense: Optional[np.ndarray] = None
        vectors: np.ndarray
        total_points: int

        if method == "farneback":
            flow_dense = self._calc_farneback_flow(prev_small, curr_small)
            if not math.isclose(downscale, 1.0):
                flow_dense = cv2.resize(
                    flow_dense, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_LINEAR
                )
                flow_dense /= downscale
            vectors, total_points = self._extract_dense_vectors(flow_dense, mask)
        elif method == "dis":
            flow_dense = self._calc_dis_flow(prev_small, curr_small)
            if not math.isclose(downscale, 1.0):
                flow_dense = cv2.resize(
                    flow_dense, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_LINEAR
                )
                flow_dense /= downscale
            vectors, total_points = self._extract_dense_vectors(flow_dense, mask)
        else:
            points, sparse_vectors, total_candidates = self._calc_lucas_kanade_flow(prev_gray, curr_gray, mask)
            vectors, total_points = self._filter_sparse_vectors(
                points,
                sparse_vectors,
                mask,
                prev_gray.shape,
                total_candidates,
            )

        (
            mean_flow,
            quality,
            points_used,
            inlier_ratio,
            _selected_vectors,
        ) = self._summarise_vectors(vectors, total_points)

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
        if flow_dense is not None and self.params.enable_divergence_metrics and cv2 is not None:
            divergence, shear = self._flow_field_metrics(flow_dense, mask)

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
    def _normalise_method_name(self, method: str) -> str:
        normalised = method.replace("-", "_").replace(" ", "_")
        aliases: Dict[str, str] = {
            "lk": "lucas_kanade",
            "lucas_kanade": "lucas_kanade",
            "lucas_kanarde": "lucas_kanade",
            "lucaskanade": "lucas_kanade",
            "kanade": "lucas_kanade",
            "kanarde": "lucas_kanade",
            "disflow": "dis",
            "dis_optical_flow": "dis",
            "dis-optical-flow": "dis",
        }
        return aliases.get(normalised, normalised)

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

    def _calc_farneback_flow(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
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

    def _calc_lucas_kanade_flow(
        self,
        prev: np.ndarray,
        curr: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for optical flow estimation")

        mask_bytes = None
        if mask is not None:
            mask_bytes = mask.astype(np.uint8) * 255

        max_corners = int(max(1, self.params.lk_max_corners))
        quality_level = float(self.params.lk_quality_level)
        min_distance = float(self.params.lk_min_distance)
        block_size = int(max(1, self.params.lk_block_size))

        corners = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=block_size,
            useHarrisDetector=bool(self.params.lk_use_harris_detector),
            k=float(self.params.lk_harris_k),
            mask=mask_bytes,
        )
        if corners is None or len(corners) == 0:
            empty = np.empty((0, 2), dtype=np.float32)
            return empty, empty, 0

        p0 = np.asarray(corners, dtype=np.float32)
        p0 = p0.reshape(-1, 1, 2)

        win = int(max(1, self.params.lk_win_size))
        if win % 2 == 0:
            win += 1  # Lucas-Kanade window must be odd
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            int(max(1, self.params.lk_criteria_count)),
            float(max(1e-6, self.params.lk_criteria_eps)),
        )

        p1, status, errors = cv2.calcOpticalFlowPyrLK(
            prev,
            curr,
            p0,
            None,
            winSize=(win, win),
            maxLevel=int(max(0, self.params.lk_max_level)),
            criteria=criteria,
        )

        if p1 is None or status is None:
            empty = np.empty((0, 2), dtype=np.float32)
            return empty, empty, int(p0.shape[0])

        status = status.reshape(-1).astype(bool)
        p0_flat = p0.reshape(-1, 2)
        p1_flat = p1.reshape(-1, 2)

        if errors is not None:
            errs = errors.reshape(-1)
            finite = np.isfinite(errs)
            status &= finite
            max_err = float(self.params.lk_max_error)
            if max_err > 0:
                status &= errs <= max_err

        points_prev = p0_flat[status]
        points_next = p1_flat[status]
        vectors = points_next - points_prev

        return points_prev.astype(np.float32, copy=False), vectors.astype(np.float32, copy=False), int(p0.shape[0])

    def _calc_dis_flow(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("opencv-contrib-python is required for DIS optical flow estimation")
        estimator = self._ensure_dis_estimator()
        prev_u8 = np.ascontiguousarray(prev, dtype=np.uint8)
        curr_u8 = np.ascontiguousarray(curr, dtype=np.uint8)
        flow = estimator.calc(prev_u8, curr_u8, None)
        return flow

    def _ensure_dis_estimator(self) -> Any:
        if cv2 is None:
            raise RuntimeError("opencv-contrib-python is required for DIS optical flow estimation")
        preset_code = self._resolve_dis_preset(self.params.dis_preset)
        config_signature = (
            preset_code,
            bool(self.params.dis_use_spatial_propagation),
            int(max(1, self.params.dis_patch_size)),
            int(max(1, self.params.dis_patch_stride)),
            int(max(1, self.params.dis_gradient_descent_iterations)),
            int(max(-1, self.params.dis_finest_scale)),
            int(max(0, self.params.dis_var_iterations)),
            float(self.params.dis_var_alpha),
            float(self.params.dis_var_delta),
            float(self.params.dis_var_gamma),
            bool(self.params.dis_use_mean_normalization),
        )

        if self._dis_estimator is None or self._dis_config_signature != config_signature:
            self._dis_estimator = self._create_dis_estimator(preset_code)
            self._dis_config_signature = None

        estimator = self._dis_estimator
        if estimator is None:  # pragma: no cover - defensive
            raise RuntimeError("Failed to initialise DIS optical flow estimator")

        self._configure_dis_estimator(estimator, config_signature)
        self._dis_config_signature = config_signature
        return estimator

    def _create_dis_estimator(self, preset_code: int) -> Any:
        if cv2 is None:
            raise RuntimeError("opencv-contrib-python is required for DIS optical flow estimation")
        factory = getattr(cv2, "DISOpticalFlow_create", None)
        if factory is None and hasattr(cv2, "optflow"):
            factory = getattr(cv2.optflow, "createOptFlow_DIS", None)
        if factory is None:
            raise RuntimeError("DIS optical flow factory is unavailable in the installed OpenCV build")
        return factory(int(preset_code))

    def _configure_dis_estimator(self, estimator: Any, config: Tuple[Any, ...]) -> None:
        (
            _preset_code,
            use_spatial_propagation,
            patch_size,
            patch_stride,
            gradient_iterations,
            finest_scale,
            var_iterations,
            var_alpha,
            var_delta,
            var_gamma,
            use_mean_normalization,
        ) = config

        if hasattr(estimator, "setUseSpatialPropagation"):
            estimator.setUseSpatialPropagation(bool(use_spatial_propagation))
        if hasattr(estimator, "setPatchSize"):
            estimator.setPatchSize(int(patch_size))
        if hasattr(estimator, "setPatchStride"):
            estimator.setPatchStride(int(patch_stride))
        if hasattr(estimator, "setGradientDescentIterations"):
            estimator.setGradientDescentIterations(int(gradient_iterations))
        if hasattr(estimator, "setFinestScale"):
            estimator.setFinestScale(int(finest_scale))
        if hasattr(estimator, "setVariationalRefinementIterations"):
            estimator.setVariationalRefinementIterations(int(var_iterations))
        if hasattr(estimator, "setVariationalRefinementAlpha"):
            estimator.setVariationalRefinementAlpha(float(var_alpha))
        if hasattr(estimator, "setVariationalRefinementDelta"):
            estimator.setVariationalRefinementDelta(float(var_delta))
        if hasattr(estimator, "setVariationalRefinementGamma"):
            estimator.setVariationalRefinementGamma(float(var_gamma))
        if hasattr(estimator, "setUseMeanNormalization"):
            estimator.setUseMeanNormalization(bool(use_mean_normalization))

    def _resolve_dis_preset(self, preset: Any) -> int:
        if cv2 is None:
            raise RuntimeError("opencv-contrib-python is required for DIS optical flow estimation")
        if isinstance(preset, str):
            key = preset.strip().lower()
            mapping = {
                "ultrafast": getattr(cv2, "DISOPTICAL_FLOW_PRESET_ULTRAFAST", 0),
                "fast": getattr(cv2, "DISOPTICAL_FLOW_PRESET_FAST", 1),
                "medium": getattr(cv2, "DISOPTICAL_FLOW_PRESET_MEDIUM", 2),
            }
            try:
                return int(mapping[key])
            except KeyError as exc:
                raise ValueError(f"Unknown DIS optical flow preset '{preset}'") from exc
        try:
            return int(preset)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid DIS optical flow preset '{preset}'") from exc

    def _compute_gradient_mask(self, frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for gradient masking")
        if frame.ndim != 2:
            raise ValueError("Gradient masking expects a single-channel frame")

        frame_f32 = np.ascontiguousarray(frame, dtype=np.float32)
        grad_x = cv2.Sobel(frame_f32, cv2.CV_32F, 1, 0, ksize=3, scale=1.0, delta=0.0)
        grad_y = cv2.Sobel(frame_f32, cv2.CV_32F, 0, 1, ksize=3, scale=1.0, delta=0.0)
        magnitude = cv2.magnitude(grad_x, grad_y)
        magnitude = cv2.GaussianBlur(magnitude, ksize=(0, 0), sigmaX=1.0, sigmaY=0.0)

        threshold = float(max(0.0, self.params.gradient_threshold))
        if threshold <= 0.0:
            return np.ones_like(frame, dtype=bool)
        return magnitude >= threshold
