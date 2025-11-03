#!/usr/bin/env python3
"""Run configurable optical-flow experiments on recorded capture sessions.

This helper consumes the timestamped folders produced by the video/telemetry
recorder (e.g. ``/home/serveradmin/captures/20250221_143512_test``), evaluates
one or more optical-flow configurations, and records the per-frame body-frame
velocities together with runtime statistics for each experiment.

Example:
    python tools/run_flow_experiments.py \
        --datasets /home/serveradmin/captures/20250221_143512_test \
        --experiments baseline roi rot_rectified \
        --max-frames 600

Use ``--dump-default-config`` to export the built-in experiment definitions and
customise them in a JSON file that can be reloaded via ``--config``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None

from drone.mission_control.perception.flow_variants import FLOW_VARIANTS
from drone.mission_control.perception.optical_flow import (
    OpticalFlowEstimator,
    OpticalFlowParameters,
    OpticalFlowResult,
)


# --------------------------------------------------------------------------- #
# Experiment configuration handling


@dataclass
class ExperimentSpec:
    """Simple serialisable wrapper around an optical-flow configuration."""

    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "ExperimentSpec":
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Experiment definition requires a non-empty 'name'.")
        description = payload.get("description", "")
        params = payload.get("parameters") or {}
        if isinstance(params, OpticalFlowParameters):
            params_dict = asdict(params)
        elif isinstance(params, dict):
            params_dict = dict(params)
        else:
            raise TypeError("Experiment 'parameters' must be a dict or OpticalFlowParameters.")
        enabled = bool(payload.get("enabled", True))
        return ExperimentSpec(name=name, description=description, parameters=params_dict, enabled=enabled)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "parameters": self.parameters,
        }


def default_experiments() -> List[ExperimentSpec]:
    experiments: List[ExperimentSpec] = []
    for variant in FLOW_VARIANTS.values():
        experiments.append(
            ExperimentSpec(
                name=variant.name,
                description=variant.description,
                parameters=asdict(variant.parameters),
                enabled=True,
            )
        )
    return experiments


def load_experiments(config_path: Optional[Path], selected: Optional[Sequence[str]]) -> List[ExperimentSpec]:
    experiments = default_experiments()
    if config_path is not None:
        if not config_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {config_path}")
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "experiments" in payload:
            entries = payload["experiments"]
        else:
            entries = payload
        if not isinstance(entries, list):
            raise ValueError("Experiment config must be a list or contain an 'experiments' list.")
        experiments = [ExperimentSpec.from_dict(item) for item in entries]

    experiments = [exp for exp in experiments if exp.enabled]
    if selected:
        wanted = {name.strip() for name in selected}
        experiments = [exp for exp in experiments if exp.name in wanted]
        missing = wanted - {exp.name for exp in experiments}
        if missing:
            raise KeyError(f"Unknown experiments requested: {', '.join(sorted(missing))}")
    if not experiments:
        raise RuntimeError("No experiments selected. Enable at least one configuration.")
    return experiments


def dump_experiments(experiments: Iterable[ExperimentSpec], destination: Path) -> None:
    serialisable = [exp.to_dict() for exp in experiments]
    destination.write_text(json.dumps({"experiments": serialisable}, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Dataset loading helpers


def ensure_cv2() -> None:
    if cv2 is None:
        message = "opencv-python is required for optical flow experiments."
        if CV2_IMPORT_ERROR is not None:
            message += f"\nOriginal import error: {CV2_IMPORT_ERROR}"
        raise SystemExit(message)


def parse_timestamp(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def _attitude_to_rotation(attitude: Dict[str, Any]) -> Optional[np.ndarray]:
    try:
        roll_deg = float(attitude.get("roll"))
        pitch_deg = float(attitude.get("pitch"))
        yaw_deg = float(attitude.get("yaw"))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (roll_deg, pitch_deg, yaw_deg)):
        return None
    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)

    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)

    r_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return r_z @ r_y @ r_x


@dataclass
class FrameSample:
    frame_index: int
    timestamp: float
    dt: float
    altitude_m: float
    height_m: float
    gyro_rad_s: Tuple[float, float, float]
    rotation_matrix: Optional[np.ndarray]
    attitude_deg: Dict[str, float]


def locate_video(dataset: Path) -> Path:
    candidates = [
        "video.mp4",
        "video_highres.mp4",
        "video_highres.h264",
        "video.h264",
        "video.ts",
        "video_highres.ts",
    ]
    for name in candidates:
        candidate = dataset / name
        if candidate.exists():
            return candidate
    # Fallback: first video-like file
    for ext in ("*.mp4", "*.h264", "*.ts", "*.mkv"):
        matches = list(dataset.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError("No video file found in dataset folder.")


def load_metadata(dataset: Path) -> Dict[str, Any]:
    path = dataset / "metadata.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def load_telemetry(dataset: Path) -> List[Dict[str, Any]]:
    path = dataset / "telemetry.jsonl"
    if not path.exists():
        raise FileNotFoundError("telemetry.jsonl missing in dataset.")
    entries: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = payload.get("event")
            if event in {"session_start", "session_end"}:
                continue
            entries.append(payload)
    if not entries:
        raise RuntimeError("telemetry.jsonl does not contain usable entries.")
    return entries


def build_frame_samples(
    telemetry: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    fps_hint: float,
) -> List[FrameSample]:
    # Derive base timestamp and dt from telemetry
    samples: List[FrameSample] = []
    timestamps: List[float] = []
    for idx, entry in enumerate(telemetry):
        timestamp = parse_timestamp(entry.get("timestamp"))
        if timestamp is None:
            elapsed = entry.get("elapsed_s")
            timestamp = float(elapsed) if isinstance(elapsed, (int, float)) else None
        if timestamp is None:
            timestamp = idx / max(fps_hint, 1e-6)
        timestamps.append(float(timestamp))

    if not timestamps:
        raise RuntimeError("Unable to derive timestamps from telemetry.")

    base_ts = timestamps[0]
    fps = fps_hint if fps_hint > 1e-6 else metadata.get("camera", {}).get("fps", 30.0)
    fps = float(fps) if isinstance(fps, (int, float)) else 30.0
    default_dt = 1.0 / max(fps, 1e-6)

    prev_time = None
    for idx, (entry, timestamp) in enumerate(zip(telemetry, timestamps)):
        frame_index = entry.get("frame_index")
        if not isinstance(frame_index, int):
            frame_index = idx

        altitude = entry.get("altitude_m")
        if altitude is None:
            altitude = entry.get("height_over_ground_m")
        if altitude is None:
            altitude = entry.get("rangefinder_m")
        if altitude is None:
            altitude = metadata.get("telemetry", {}).get("height_over_ground_m")
        if altitude is None:
            altitude = metadata.get("telemetry", {}).get("altitude_m")
        altitude = float(altitude) if altitude is not None else 1.0

        gyro = entry.get("gyro_rad_s")
        if isinstance(gyro, (list, tuple)) and len(gyro) == 3:
            gyro_tuple = (float(gyro[0]), float(gyro[1]), float(gyro[2]))
        else:
            gyro_tuple = (0.0, 0.0, 0.0)

        rotation = entry.get("rotation_matrix")
        if rotation is not None:
            try:
                rotation_matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
            except Exception:
                rotation_matrix = None
        else:
            attitude = entry.get("attitude_deg") or entry.get("attitude") or {}
            rotation_matrix = _attitude_to_rotation(attitude)

        attitude_deg = entry.get("attitude_deg") or entry.get("attitude") or {}
        attitude_clean = {
            axis: float(attitude_deg[axis])
            for axis in ("roll", "pitch", "yaw")
            if axis in attitude_deg and isinstance(attitude_deg[axis], (int, float))
        }

        current_time = float(timestamp - base_ts)
        dt = float(entry.get("dt", 0.0))
        if not math.isfinite(dt) or dt <= 0.0:
            if prev_time is not None:
                dt = max(1e-6, current_time - prev_time)
            else:
                dt = default_dt
        prev_time = current_time

        samples.append(
            FrameSample(
                frame_index=frame_index,
                timestamp=current_time,
                dt=dt,
                altitude_m=float(altitude),
                height_m=float(altitude),
                gyro_rad_s=gyro_tuple,
                rotation_matrix=rotation_matrix,
                attitude_deg=attitude_clean,
            )
        )
    return samples


# --------------------------------------------------------------------------- #
# Experiment execution


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run optical-flow experiments on recorded capture folders.")
    parser.add_argument(
        "--datasets",
        type=Path,
        nargs="+",
        required=True,
        help="One or more capture folders containing video/telemetry/metadata.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="*",
        default=None,
        help="Names of experiments to run (default: all enabled in config/default list).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON file describing experiments (see --dump-default-config).",
    )
    parser.add_argument(
        "--dump-default-config",
        type=Path,
        default=None,
        help="Write the built-in experiment definitions to JSON and exit.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Base directory for experiment outputs (default: dataset/flow_experiments_<timestamp>).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap on the number of frames processed.",
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
        help="Optional CSV path capturing a combined summary across datasets.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip reading the video file (synthetic black frames with metadata sizing).",
    )
    return parser


def open_video_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    return cap


def ensure_output_dir(dataset: Path, override: Optional[Path], multi_mode: bool = False) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if override is not None:
        base = override.expanduser()
        base.mkdir(parents=True, exist_ok=True)
        if multi_mode:
            target = base / dataset.name / f"flow_experiments_{timestamp}"
            target.mkdir(parents=True, exist_ok=True)
            return target
        return base

    target = dataset / f"flow_experiments_{timestamp}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def optical_flow_result_to_dict(result: OpticalFlowResult) -> Dict[str, Any]:
    payload = {
        "vx_body": float(result.vx_body),
        "vy_body": float(result.vy_body),
        "quality": float(result.quality),
        "mean_flow_px": [float(result.mean_flow_px[0]), float(result.mean_flow_px[1])],
        "points_used": int(result.points_used),
        "inlier_ratio": float(result.inlier_ratio),
        "divergence": float(result.divergence),
        "shear": float(result.shear),
        "rotation_compensated": bool(result.rotation_compensated),
    }
    return payload


def run_experiment(
    experiment: ExperimentSpec,
    dataset: Path,
    metadata: Dict[str, Any],
    samples: Sequence[FrameSample],
    args: argparse.Namespace,
    output_dir: Path,
    frame_source: Optional[cv2.VideoCapture],
) -> Dict[str, Any]:
    params = OpticalFlowParameters(**experiment.parameters)
    estimator = OpticalFlowEstimator(params)
    estimator.reset()

    per_frame_path = output_dir / f"{experiment.name}_per_frame.jsonl"
    per_frame_records: List[Dict[str, Any]] = []

    vx_values: List[float] = []
    vy_values: List[float] = []
    quality_values: List[float] = []
    points_values: List[int] = []
    runtimes: List[float] = []

    width = metadata.get("resolution", {}).get("width")
    height = metadata.get("resolution", {}).get("height")
    if not isinstance(width, int) or not isinstance(height, int):
        width = metadata.get("camera", {}).get("width", 640)
        height = metadata.get("camera", {}).get("height", 480)

    frame_limit = args.max_frames if args.max_frames > 0 else len(samples)
    cap = frame_source

    if cap is None and not args.no_video:
        raise RuntimeError("Video capture handle not initialised.")

    if cap is not None and not args.no_video:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    processed = 0
    for sample in samples[:frame_limit]:
        if args.no_video:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            assert cap is not None
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        start = time.perf_counter()
        result = estimator.estimate(
            frame,
            altitude_m=sample.altitude_m,
            dt=sample.dt,
            gyro_rad_s=sample.gyro_rad_s,
            rotation_matrix=sample.rotation_matrix,
        )
        elapsed = time.perf_counter() - start
        runtimes.append(elapsed)
        payload = {
            "frame_index": sample.frame_index,
            "timestamp": sample.timestamp,
            "dt": sample.dt,
            "altitude_m": sample.altitude_m,
            "attitude_deg": sample.attitude_deg,
            "gyro_rad_s": sample.gyro_rad_s,
            **optical_flow_result_to_dict(result),
        }
        per_frame_records.append(payload)
        vx_values.append(payload["vx_body"])
        vy_values.append(payload["vy_body"])
        quality_values.append(payload["quality"])
        points_values.append(payload["points_used"])
        processed += 1

    with per_frame_path.open("w", encoding="utf-8") as handle:
        for record in per_frame_records:
            handle.write(json.dumps(record) + "\n")

    summary = {
        "name": experiment.name,
        "description": experiment.description,
        "frames_processed": processed,
        "runtime_seconds": float(sum(runtimes)),
        "mean_runtime_per_frame": float(sum(runtimes) / processed) if processed else None,
        "mean_vx_body": float(np.mean(vx_values)) if vx_values else None,
        "mean_vy_body": float(np.mean(vy_values)) if vy_values else None,
        "std_vx_body": float(np.std(vx_values)) if vx_values else None,
        "std_vy_body": float(np.std(vy_values)) if vy_values else None,
        "mean_quality": float(np.mean(quality_values)) if quality_values else None,
        "mean_points": float(np.mean(points_values)) if points_values else None,
        "per_frame_path": str(per_frame_path),
        "parameters": experiment.parameters,
    }
    return summary


def write_summary(
    summaries: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f"summary_{timestamp}.json"
    summary_path.write_text(json.dumps({"experiments": summaries}, indent=2), encoding="utf-8")
    return summary_path


def write_aggregate_csv(
    rows: Sequence[Dict[str, Any]],
    destination: Path,
) -> None:
    if not rows:
        return

    import csv

    dest = destination.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dataset",
                "dataset_name",
                "experiment",
                "description",
                "frames",
                "runtime_seconds",
                "mean_runtime_per_frame",
                "mean_vx_body",
                "mean_vy_body",
                "std_vx_body",
                "std_vy_body",
                "mean_quality",
                "mean_points",
                "per_frame_path",
            ]
        )
        for item in rows:
            writer.writerow(
                [
                    item.get("dataset"),
                    item.get("dataset_name"),
                    item.get("name"),
                    item.get("description"),
                    item.get("frames_processed"),
                    item.get("runtime_seconds"),
                    item.get("mean_runtime_per_frame"),
                    item.get("mean_vx_body"),
                    item.get("mean_vy_body"),
                    item.get("std_vx_body"),
                    item.get("std_vy_body"),
                    item.get("mean_quality"),
                    item.get("mean_points"),
                    item.get("per_frame_path"),
                ]
            )


def process_dataset(
    dataset: Path,
    experiments: Sequence[ExperimentSpec],
    args: argparse.Namespace,
    multi_mode: bool,
) -> Dict[str, Any]:
    dataset_path = dataset.expanduser()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    metadata = load_metadata(dataset_path)
    telemetry_entries = load_telemetry(dataset_path)

    cap: Optional[cv2.VideoCapture] = None
    fps_hint = 30.0

    if not args.no_video:
        video_path = locate_video(dataset_path)
        cap = open_video_capture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if isinstance(fps, (int, float)) and fps > 1e-3:
            fps_hint = float(fps)
        else:
            meta_fps = metadata.get("camera", {}).get("fps") if isinstance(metadata.get("camera"), dict) else None
            if isinstance(meta_fps, (int, float)) and meta_fps > 0:
                fps_hint = float(meta_fps)
    else:
        meta_fps = metadata.get("camera", {}).get("fps") if isinstance(metadata.get("camera"), dict) else None
        if isinstance(meta_fps, (int, float)) and meta_fps > 0:
            fps_hint = float(meta_fps)

    samples = build_frame_samples(telemetry_entries, metadata, fps_hint)
    if args.max_frames > 0:
        samples = samples[: args.max_frames]

    output_dir = ensure_output_dir(dataset_path, args.output, multi_mode)
    summaries: List[Dict[str, Any]] = []

    try:
        for experiment in experiments:
            print(
                f"[{dataset_path.name}] {experiment.name}: {experiment.description}",
                file=sys.stderr,
            )
            summary = run_experiment(
                experiment,
                dataset_path,
                metadata,
                samples,
                args,
                output_dir,
                cap,
            )
            summary["dataset"] = str(dataset_path)
            summary["dataset_name"] = dataset_path.name
            summaries.append(summary)
            frames = summary.get("frames_processed", 0)
            runtime = summary.get("runtime_seconds", 0.0)
            mean_rt = summary.get("mean_runtime_per_frame")
            if frames:
                print(
                    f"[{dataset_path.name}] {experiment.name}: {frames} frames in {runtime:.3f}s "
                    f"({mean_rt:.6f}s/frame)",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[{dataset_path.name}] {experiment.name}: no frames processed",
                    file=sys.stderr,
                )
    finally:
        if cap is not None:
            cap.release()

    write_summary(summaries, output_dir)
    print(f"[{dataset_path.name}] Results stored in {output_dir}", file=sys.stderr)
    return {"dataset": dataset_path, "output_dir": output_dir, "summaries": summaries}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_cv2()

    parser = build_parser()
    args = parser.parse_args(argv)

    experiments = load_experiments(args.config, args.experiments)
    if args.dump_default_config:
        dump_experiments(default_experiments(), args.dump_default_config)
        print(f"Default experiment config written to {args.dump_default_config}")
        return 0

    multi_mode = len(args.datasets) > 1
    aggregate_rows: List[Dict[str, Any]] = []

    for dataset in args.datasets:
        result = process_dataset(dataset, experiments, args, multi_mode)
        aggregate_rows.extend(result["summaries"])

    if args.results_csv is not None:
        write_aggregate_csv(aggregate_rows, args.results_csv)
        print(f"Aggregate summary written to {args.results_csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
