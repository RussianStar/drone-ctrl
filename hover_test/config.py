"""Configuration helpers for the hover test harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - PyYAML optional
    yaml = None


def _load_yaml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return dict(yaml.safe_load(text) or {})
    # Minimal YAML subset parser with indentation support (mirrors MissionConfig fallback)
    result: Dict[str, Any] = {}
    stack: list[Dict[str, Any]] = [result]
    indent_stack: list[int] = [0]

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line:
            continue

        stripped = line.lstrip()
        indent = len(line) - len(stripped)

        while indent < indent_stack[-1] and len(stack) > 1:
            stack.pop()
            indent_stack.pop()

        current = stack[-1]

        if stripped.endswith(":"):
            key = stripped[:-1]
            current[key] = {}
            stack.append(current[key])
            indent_stack.append(indent + 2)
            continue

        if ":" not in stripped:
            continue

        key, value = [part.strip() for part in stripped.split(":", 1)]
        if value.startswith("{") or value.startswith("["):
            current[key] = json.loads(value.replace("'", '"'))
        elif value.lower() in {"true", "false"}:
            current[key] = value.lower() == "true"
        else:
            try:
                current[key] = float(value) if "." in value else int(value)
            except ValueError:
                current[key] = value

    return result


@dataclass
class RcConfig:
    map: Dict[str, int]
    neutral_us: int
    span_us: int
    throttle_min_us: int
    throttle_max_us: int
    aux_high_us: int
    aux_low_us: int


@dataclass
class HoverConfig:
    target_height_m: float
    hover_time_s: float
    climb_rate_mps: float
    descent_rate_mps: float
    hover_throttle_guess: float
    liftoff_altitude_m: float
    landing_altitude_m: float
    touchdown_altitude_m: float
    loop_hz: float
    angle_limit_deg: float
    roll_max_deg: float
    pitch_max_deg: float
    yaw_norm: float
    kp_v: float
    ki_v: float
    kp_z: float
    ki_z: float
    velocity_integral_limit: float
    altitude_integral_limit: float
    throttle_rate_limit: float
    attitude_rate_limit: float
    flow_quality_min: float
    min_valid_height_m: float


@dataclass
class CameraConfig:
    source: int | str
    resolution: tuple[int, int]
    fps: float
    backend: Optional[int] = None
    gstreamer_pipeline: Optional[str] = None


@dataclass
class FlowConfig:
    provider: str
    overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    root: Path
    telemetry_db: str
    events_file: str
    frames_dir: str
    copy_config: bool
    flush_every: int
    video_quality: int


@dataclass
class MspConfig:
    port: str
    baud: int
    control_channels: int
    control_rate_hz: float
    poll_rates: Dict[str, float]


@dataclass
class FailSafeConfig:
    rangefinder_timeout_s: float
    flow_timeout_s: float
    telemetry_timeout_s: float


@dataclass
class HoverTestConfig:
    hover: HoverConfig
    rc: RcConfig
    camera: CameraConfig
    flow: FlowConfig
    logging: LoggingConfig
    msp: MspConfig
    fail_safe: FailSafeConfig


def load_config(path: Path) -> HoverTestConfig:
    raw = _load_yaml(path)

    hover_section = raw.get("hover") or raw
    hover = HoverConfig(
        target_height_m=float(hover_section.get("target_height_m", 0.8)),
        hover_time_s=float(hover_section.get("hover_time_s", 10.0)),
        climb_rate_mps=float(hover_section.get("climb_rate_mps", 0.4)),
        descent_rate_mps=float(hover_section.get("descent_rate_mps", 0.25)),
        hover_throttle_guess=float(hover_section.get("hover_throttle_guess", 0.45)),
        liftoff_altitude_m=float(hover_section.get("liftoff_altitude_m", 0.15)),
        landing_altitude_m=float(hover_section.get("landing_altitude_m", 0.12)),
        touchdown_altitude_m=float(hover_section.get("touchdown_altitude_m", 0.04)),
        loop_hz=float(hover_section.get("loop_hz", 100.0)),
        angle_limit_deg=float(hover_section.get("angle_limit_deg", 25.0)),
        roll_max_deg=float(hover_section.get("roll_max_deg", 8.0)),
        pitch_max_deg=float(hover_section.get("pitch_max_deg", 8.0)),
        yaw_norm=float(hover_section.get("yaw_norm", 0.0)),
        kp_v=float(hover_section.get("kp_v", 4.0)),
        ki_v=float(hover_section.get("ki_v", 0.8)),
        kp_z=float(hover_section.get("kp_z", 0.8)),
        ki_z=float(hover_section.get("ki_z", 0.25)),
        velocity_integral_limit=float(hover_section.get("velocity_integral_limit", 10.0)),
        altitude_integral_limit=float(hover_section.get("altitude_integral_limit", 0.4)),
        throttle_rate_limit=float(hover_section.get("throttle_rate_limit", 0.015)),
        attitude_rate_limit=float(hover_section.get("attitude_rate_limit", 0.02)),
        flow_quality_min=float(hover_section.get("flow_quality_min", 0.3)),
        min_valid_height_m=float(hover_section.get("min_valid_height_m", 0.15)),
    )

    rc_section = raw.get("rc") or {}
    rc_map = rc_section.get("map", {})
    rc = RcConfig(
        map={str(k): int(v) for k, v in rc_map.items()},
        neutral_us=int(rc_section.get("neutral_us", 1500)),
        span_us=int(rc_section.get("span_us", 500)),
        throttle_min_us=int(rc_section.get("throttle_min_us", 1000)),
        throttle_max_us=int(rc_section.get("throttle_max_us", 2000)),
        aux_high_us=int(rc_section.get("aux_high_us", 2000)),
        aux_low_us=int(rc_section.get("aux_low_us", 1000)),
    )

    camera_section = raw.get("camera") or {}
    resolution = camera_section.get("resolution", [640, 480])
    camera = CameraConfig(
        source=camera_section.get("source", 0),
        resolution=(int(resolution[0]), int(resolution[1])),
        fps=float(camera_section.get("fps", 60.0)),
        backend=camera_section.get("backend"),
        gstreamer_pipeline=camera_section.get("gstreamer_pipeline"),
    )

    flow_section = raw.get("flow") or {}
    flow = FlowConfig(
        provider=str(flow_section.get("provider", "farneback_default")),
        overrides=dict(flow_section.get("overrides", {})),
    )

    logging_section = raw.get("logging") or {}
    logging_config = LoggingConfig(
        root=Path(logging_section.get("root", "./hover_logs")).expanduser(),
        telemetry_db=str(logging_section.get("telemetry_db", "telemetry.sqlite")),
        events_file=str(logging_section.get("events_file", "events.jsonl")),
        frames_dir=str(logging_section.get("frames_dir", "frames")),
        copy_config=bool(logging_section.get("copy_config", True)),
        flush_every=int(logging_section.get("flush_every", 25)),
        video_quality=int(logging_section.get("video_quality", 90)),
    )

    msp_section = raw.get("msp") or {}
    poll = msp_section.get("poll", {})
    poll_rates = {
        "attitude": float(poll.get("attitude_hz", 50.0)),
        "altitude": float(poll.get("altitude_hz", 25.0)),
        "rangefinder": float(poll.get("rangefinder_hz", 50.0)),
        "raw_imu": float(poll.get("raw_imu_hz", 100.0)),
    }
    msp = MspConfig(
        port=str(msp_section.get("port", "/dev/serial0")),
        baud=int(msp_section.get("baud", 115200)),
        control_channels=int(msp_section.get("control_channels", 8)),
        control_rate_hz=float(msp_section.get("control_rate_hz", hover.loop_hz)),
        poll_rates=poll_rates,
    )

    fail_section = raw.get("fail_safe") or {}
    fail = FailSafeConfig(
        rangefinder_timeout_s=float(fail_section.get("rangefinder_timeout_s", 0.4)),
        flow_timeout_s=float(fail_section.get("flow_timeout_s", 0.5)),
        telemetry_timeout_s=float(fail_section.get("telemetry_timeout_s", 0.5)),
    )

    return HoverTestConfig(
        hover=hover,
        rc=rc,
        camera=camera,
        flow=flow,
        logging=logging_config,
        msp=msp,
        fail_safe=fail,
    )
