"""Named Farneback pipeline variants for quick benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator

from .optical_flow import OpticalFlowEstimator, OpticalFlowParameters


@dataclass(frozen=True)
class FlowVariant:
    name: str
    description: str
    parameters: OpticalFlowParameters

    def create(self) -> OpticalFlowEstimator:
        return OpticalFlowEstimator(self.parameters)


def _build_variants() -> Dict[str, FlowVariant]:
    base = OpticalFlowParameters(
        enable_roi=False,
        enable_rotation_rectify=False,
        downscale=1.0,
        gradient_threshold=0.0,
        trimmed_mean_quantile=0.0,
        huber_delta=0.0,
    )

    variants = {
        "baseline": FlowVariant(
            "baseline",
            "Raw Farneback output with no preprocessing.",
            base,
        ),
        "roi": FlowVariant(
            "roi",
            "Bottom-of-frame ROI, gradient filtering, and robust statistics.",
            base.with_updates(
                enable_roi=True,
                gradient_threshold=10.0,
                trimmed_mean_quantile=0.2,
                huber_delta=1.5,
            ),
        ),
        "rot_rectified": FlowVariant(
            "rot_rectified",
            "ROI + gyro-assisted rotation rectification.",
            base.with_updates(
                enable_roi=True,
                gradient_threshold=10.0,
                trimmed_mean_quantile=0.2,
                huber_delta=1.5,
                enable_rotation_rectify=True,
            ),
        ),
        "ipm_scaled": FlowVariant(
            "ipm_scaled",
            "Rotation rectification plus approximate IPM scaling.",
            base.with_updates(
                enable_roi=True,
                gradient_threshold=10.0,
                trimmed_mean_quantile=0.2,
                huber_delta=1.5,
                enable_rotation_rectify=True,
                enable_ipm_scaling=True,
            ),
        ),
        "smoothed": FlowVariant(
            "smoothed",
            "IPM scaling with EMA smoothing for calmer velocity output.",
            base.with_updates(
                enable_roi=True,
                gradient_threshold=10.0,
                trimmed_mean_quantile=0.2,
                huber_delta=1.5,
                enable_rotation_rectify=True,
                enable_ipm_scaling=True,
                ema_alpha=0.3,
            ),
        ),
    }

    return variants


FLOW_VARIANTS: Dict[str, FlowVariant] = _build_variants()


def names() -> Iterable[str]:
    return FLOW_VARIANTS.keys()


def variants() -> Iterator[FlowVariant]:
    return iter(FLOW_VARIANTS.values())


def get(name: str) -> FlowVariant:
    try:
        return FLOW_VARIANTS[name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(f"Unknown flow variant '{name}'") from exc
