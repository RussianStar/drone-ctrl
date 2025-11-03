"""Registry of optical-flow provider presets."""

from __future__ import annotations

from typing import Dict


FLOW_PRESETS: Dict[str, Dict[str, object]] = {
    "farneback_default": {
        "method": "farneback",
        "downscale": 0.5,
        "winsize": 19,
        "poly_n": 5,
        "poly_sigma": 1.1,
        "gradient_threshold": 8.0,
        "trimmed_mean_quantile": 0.25,
    },
    "farneback_slow": {
        "method": "farneback",
        "downscale": 0.75,
        "winsize": 25,
        "iterations": 4,
        "poly_n": 7,
        "poly_sigma": 1.5,
        "gradient_threshold": 5.0,
    },
    "lucas_kanade_sparse": {
        "method": "lucas_kanade",
        "lk_max_corners": 1000,
        "lk_quality_level": 0.01,
        "lk_min_distance": 6.0,
        "lk_win_size": 21,
        "lk_max_level": 3,
        "enable_roi": False,
        "trimmed_mean_quantile": 0.1,
    },
    "dis_high_accuracy": {
        "method": "dis",
        "dis_preset": "fine",
        "dis_patch_size": 8,
        "dis_patch_stride": 4,
        "dis_gradient_descent_iterations": 30,
        "dis_finest_scale": 1,
        "enable_roi": False,
        "downscale": 1.0,
    },
}


def build_parameters(name: str, overrides: Dict[str, object] | None = None):
    from drone.mission_control.perception.optical_flow import OpticalFlowParameters

    overrides = overrides or {}
    base = FLOW_PRESETS.get(name)
    if base is None:
        valid = ", ".join(sorted(FLOW_PRESETS))
        raise ValueError(f"Unknown flow provider '{name}'. Valid options: {valid}")
    params = OpticalFlowParameters(**base)
    return params.with_updates(**overrides)
