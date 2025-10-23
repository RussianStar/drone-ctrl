"""Benchmark multiple optical flow pipeline variants on recorded datasets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from drone.mission_control.perception.flow_variants import FLOW_VARIANTS, FlowVariant

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None


@dataclass
class FrameTelemetry:
    frame_index: int
    timestamp: float
    dt: float
    altitude_m: float
    gyro_rad_s: Tuple[float, float, float]
    rotation_matrix: Optional[np.ndarray]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Farneback variants on recorded datasets.")
    parser.add_argument("--dataset", type=Path, required=True, help="Directory containing metadata.json/video.mp4/telemetry.jsonl")
    parser.add_argument("--variants", type=str, nargs="*", default=None, help="Variant names to run (default: all).")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for quicker benchmarking.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to write per-frame CSV results.")
    parser.add_argument("--no-video", action="store_true", help="Skip video playback; only evaluate telemetry for timing.")
    return parser


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for benchmarking")


def load_metadata(dataset: Path) -> dict:
    path = dataset / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"metadata.json missing in {dataset}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_telemetry(dataset: Path) -> List[FrameTelemetry]:
    path = dataset / "telemetry.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"telemetry.jsonl missing in {dataset}")
    entries: List[FrameTelemetry] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rotation_matrix = raw.get("rotation_matrix")
            matrix = (
                np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
                if rotation_matrix is not None
                else None
            )
            gyro = tuple(raw.get("gyro_rad_s", (0.0, 0.0, 0.0)))  # type: ignore[assignment]
            entries.append(
                FrameTelemetry(
                    frame_index=int(raw["frame_index"]),
                    timestamp=float(raw["timestamp"]),
                    dt=max(1e-6, float(raw.get("dt", 0.0))),
                    altitude_m=max(1e-3, float(raw.get("altitude_m", 0.1))),
                    gyro_rad_s=gyro,  # type: ignore[arg-type]
                    rotation_matrix=matrix,
                )
            )
    if not entries:
        raise RuntimeError("Telemetry file is empty")
    # Ensure dt is valid for the first frame
    if entries[0].dt <= 1e-6 and len(entries) > 1:
        entries[0].dt = entries[1].dt
    return entries


def select_variants(names: Optional[Sequence[str]]) -> List[FlowVariant]:
    if not names:
        return list(FLOW_VARIANTS.values())
    selected = []
    for name in names:
        if name not in FLOW_VARIANTS:
            raise KeyError(f"Unknown variant '{name}'. Known variants: {', '.join(FLOW_VARIANTS.keys())}")
        selected.append(FLOW_VARIANTS[name])
    return selected


def open_video(dataset: Path) -> cv2.VideoCapture:
    path = dataset / "video.mp4"
    if not path.exists():
        raise FileNotFoundError(f"video.mp4 missing in {dataset}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Failed to open dataset video")
    return cap


def main(argv: Optional[List[str]] = None) -> int:
    ensure_cv2()

    parser = build_parser()
    args = parser.parse_args(argv)

    metadata = load_metadata(args.dataset)
    telemetry = load_telemetry(args.dataset)
    if args.max_frames > 0:
        telemetry = telemetry[: args.max_frames]

    variants = select_variants(args.variants)
    estimators = {variant.name: variant.create() for variant in variants}

    cap = None if args.no_video else open_video(args.dataset)

    per_variant_records: Dict[str, List[dict]] = defaultdict(list)
    runtime: Dict[str, float] = {variant.name: 0.0 for variant in variants}

    frame_iter = iter(telemetry)
    for sample in frame_iter:
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        if frame is None:
            # Synthesise frame from metadata resolution for dry runs
            width = metadata["resolution"]["width"]
            height = metadata["resolution"]["height"]
            frame = np.zeros((height, width), dtype=np.uint8)

        for variant in variants:
            estimator = estimators[variant.name]
            start = time.perf_counter()
            result = estimator.estimate(
                frame,
                altitude_m=sample.altitude_m,
                dt=sample.dt,
                gyro_rad_s=sample.gyro_rad_s,
                rotation_matrix=sample.rotation_matrix,
            )
            runtime[variant.name] += time.perf_counter() - start
            per_variant_records[variant.name].append(
                {
                    "frame_index": sample.frame_index,
                    "timestamp": sample.timestamp,
                    "dt": sample.dt,
                    "vx_body": result.vx_body,
                    "vy_body": result.vy_body,
                    "quality": result.quality,
                    "points_used": result.points_used,
                    "inlier_ratio": result.inlier_ratio,
                    "divergence": result.divergence,
                    "shear": result.shear,
                    "rotation_compensated": result.rotation_compensated,
                }
            )

    if cap is not None:
        cap.release()

    summary_rows = []
    for variant in variants:
        records = per_variant_records[variant.name]
        if not records:
            continue
        vx = np.array([r["vx_body"] for r in records], dtype=float)
        vy = np.array([r["vy_body"] for r in records], dtype=float)
        quality = np.array([r["quality"] for r in records], dtype=float)
        points = np.array([r["points_used"] for r in records], dtype=float)
        divergence = np.array([r["divergence"] for r in records], dtype=float)
        shear = np.array([r["shear"] for r in records], dtype=float)
        samples = vx.size

        summary_rows.append(
            {
                "variant": variant.name,
                "samples": samples,
                "mean_vx": float(np.mean(vx)),
                "mean_vy": float(np.mean(vy)),
                "std_vx": float(np.std(vx)),
                "std_vy": float(np.std(vy)),
                "mean_quality": float(np.mean(quality)),
                "mean_points": float(np.mean(points)),
                "mean_divergence": float(np.mean(divergence)),
                "mean_shear": float(np.mean(np.abs(shear))),
                "runtime_sec": runtime[variant.name],
                "runtime_ms_per_frame": (runtime[variant.name] / samples) * 1000.0,
            }
        )

    if not summary_rows:
        raise RuntimeError("No results collected; check dataset and variant selection")

    print("Variant      Samples  mean_vx  mean_vy  mean_q  pts    runtime_ms")
    for row in summary_rows:
        print(
            f"{row['variant']:<12} {row['samples']:>7d} "
            f"{row['mean_vx']:>7.3f} {row['mean_vy']:>7.3f} "
            f"{row['mean_quality']:>7.3f} {row['mean_points']:>6.1f} "
            f"{row['runtime_ms_per_frame']:>11.3f}"
        )

    if args.csv is not None:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = [
                "variant",
                "frame_index",
                "timestamp",
                "dt",
                "vx_body",
                "vy_body",
                "quality",
                "points_used",
                "inlier_ratio",
                "divergence",
                "shear",
                "rotation_compensated",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for variant in variants:
                for record in per_variant_records[variant.name]:
                    row = record.copy()
                    row["variant"] = variant.name
                    writer.writerow(row)
        print(f"Per-frame results written to {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
