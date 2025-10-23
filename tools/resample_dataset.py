"""Downsample recorded datasets to a user-selected update rate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resample an optical flow dataset to a lower rate.")
    parser.add_argument("--input", type=Path, required=True, help="Input dataset directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset directory.")
    parser.add_argument("--hz", type=float, default=30.0, help="Target rate for downsampled telemetry/video.")
    parser.add_argument("--codec", type=str, default="mp4v", help="FourCC for the output video.")
    parser.add_argument("--start", type=float, default=0.0, help="Optional start offset in seconds.")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional duration limit in seconds (0 = full).")
    return parser


def load_telemetry(path: Path) -> List[dict]:
    entries: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def compute_keep_indices(entries: List[dict], target_hz: float, start: float, duration: float) -> Iterable[int]:
    if not entries:
        return []
    period = 1.0 / max(target_hz, 1e-6)
    keep: List[int] = []
    first_time = entries[0]["timestamp"]
    window_start = first_time + start
    window_end = window_start + duration if duration > 0 else float("inf")
    last_kept_time = None
    for entry in entries:
        timestamp = entry["timestamp"]
        if timestamp < window_start or timestamp > window_end:
            continue
        if last_kept_time is None or (timestamp - last_kept_time) >= period - 1e-6:
            keep.append(entry["frame_index"])
            last_kept_time = timestamp
    return keep


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for dataset resampling")


def main(argv: List[str] | None = None) -> int:
    ensure_cv2()

    parser = build_parser()
    args = parser.parse_args(argv)

    input_dir = args.input
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = input_dir / "metadata.json"
    telemetry_path = input_dir / "telemetry.jsonl"
    video_path = input_dir / "video.mp4"

    if not metadata_path.exists() or not telemetry_path.exists() or not video_path.exists():
        raise FileNotFoundError("Dataset directory must contain metadata.json, telemetry.jsonl, and video.mp4")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    telemetry = load_telemetry(telemetry_path)
    if not telemetry:
        raise RuntimeError("No telemetry samples found")

    keep_indices = set(compute_keep_indices(telemetry, args.hz, args.start, args.duration))
    if not keep_indices:
        raise RuntimeError("Downsampling removed all samples; adjust hz/start/duration")

    codec = cv2.VideoWriter_fourcc(*args.codec)
    width = metadata["resolution"]["width"]
    height = metadata["resolution"]["height"]
    writer = cv2.VideoWriter(str(output_dir / "video.mp4"), codec, args.hz, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open output video writer")

    cap = cv2.VideoCapture(str(video_path))
    output_entries: List[dict] = []
    frame_index = 0
    kept_count = 0

    for entry in telemetry:
        target_idx = entry["frame_index"]
        while frame_index <= target_idx:
            ok, frame = cap.read()
            if not ok:
                cap.release()
                writer.release()
                raise RuntimeError("Video stream ended before processing all telemetry samples")
            if frame_index in keep_indices:
                writer.write(frame)
            frame_index += 1
        if target_idx in keep_indices:
            output_entries.append(entry)
            kept_count += 1

    cap.release()
    writer.release()

    if kept_count == 0:
        raise RuntimeError("No frames written to output")

    # Recompute dt for the retained samples
    previous_time = None
    for entry in output_entries:
        timestamp = entry["timestamp"]
        if previous_time is None:
            entry["dt"] = 0.0
        else:
            entry["dt"] = max(1e-6, timestamp - previous_time)
        previous_time = timestamp

    (output_dir / "telemetry.jsonl").write_text(
        "\n".join(json.dumps(entry) for entry in output_entries) + "\n",
        encoding="utf-8",
    )

    metadata["frames"] = kept_count
    metadata["target_hz"] = args.hz
    metadata["duration"] = output_entries[-1]["timestamp"] - output_entries[0]["timestamp"]
    metadata["source"] = str(input_dir)
    metadata["video_path"] = "video.mp4"
    metadata["telemetry_path"] = "telemetry.jsonl"
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Downsampled dataset written to {output_dir} ({kept_count} frames kept).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
