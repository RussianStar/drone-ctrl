#!/usr/bin/env python3
"""
Generate a muted black/white Voronoi-style rendering of a video driven by image edges.

The script reads a video (or a folder containing a single video.ts/mp4) and writes the
processed result next to the source as edge_voronoi_<timestamp>.mp4. Each frame is:
    1. Smoothed and analysed for edges and corner-like key features.
    2. The feature set seeds a Voronoi tessellation (via cv2.Subdiv2D).
    3. Each cell receives an off-white to dark-grey tone derived from its distance to the
       nearest edge, yielding a soft, coverage-complete pattern.

The output uses muted tones and light smoothing so it remains gentle on the eyes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

GRAY_MAX = 230  # close to off-white
GRAY_MIN = 45   # deep grey without being pure black


def resolve_video_path(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is neither a video file nor a directory")
    candidates = []
    for ext in (".mp4", ".ts", ".mkv", ".mov", ".avi"):
        candidates.extend(sorted(path.glob(f"*{ext}")))
    if not candidates:
        raise FileNotFoundError(f"No supported video files found in {path}")
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple video files in {path}; please provide one explicitly.")
    return candidates[0]


def automatic_canny_thresholds(gray: np.ndarray) -> Tuple[int, int]:
    median_value = float(np.median(gray))
    lower = int(max(0, 0.66 * median_value))
    upper = int(min(255, 1.33 * median_value + 40))
    lower = max(lower, 30)
    upper = max(upper, lower + 30)
    return lower, upper


def gather_feature_points(
    gray: np.ndarray,
    edge_mask: np.ndarray,
    max_features: int,
    min_distance: float,
) -> Iterable[Tuple[int, int]]:
    points: list[Tuple[int, int]] = []

    edges_positions = np.column_stack(np.where(edge_mask > 0))
    if len(edges_positions) > 0:
        sample_count = min(len(edges_positions), max_features // 2)
        if sample_count > 0:
            step = max(len(edges_positions) // sample_count, 1)
            sampled_edges = edges_positions[::step]
            points.extend((int(xy[1]), int(xy[0])) for xy in sampled_edges)

    feature_mask = cv2.dilate(edge_mask, np.ones((3, 3), np.uint8), iterations=1)
    features = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_features,
        qualityLevel=0.02,
        minDistance=min_distance,
        mask=feature_mask,
        blockSize=7,
        useHarrisDetector=False,
    )
    if features is not None:
        for corner in np.squeeze(features, axis=1):
            x, y = int(round(corner[0])), int(round(corner[1]))
            points.append((x, y))

    h, w = gray.shape
    padding = 2
    boundary_points = [
        (padding, padding),
        (w - padding, padding),
        (padding, h - padding),
        (w - padding, h - padding),
        (w // 2, padding),
        (w // 2, h - padding),
        (padding, h // 2),
        (w - padding, h // 2),
    ]
    points.extend(boundary_points)

    dedup: set[Tuple[int, int]] = set()
    for x, y in points:
        if 0 <= x < w and 0 <= y < h:
            dedup.add((x, y))
    return dedup


def build_voronoi_frame(
    frame: np.ndarray,
    canny_low: int,
    canny_high: int,
    max_features: int,
) -> np.ndarray:
    h, w = frame.shape[:2]
    blurred = cv2.GaussianBlur(frame, (5, 5), 1.2)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, canny_low, canny_high, L2gradient=True)
    sobel_mag = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
    _, extra_edges = cv2.threshold(sobel_mag, 0, 255, cv2.THRESH_OTSU)
    combined_edges = cv2.bitwise_or(edges, extra_edges)
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    points = gather_feature_points(gray, combined_edges, max_features=max_features, min_distance=6.0)

    subdiv = cv2.Subdiv2D((0, 0, w, h))
    for (x, y) in points:
        # Subdiv2D expects float coordinates
        subdiv.insert((float(x), float(y)))

    distance_map = cv2.distanceTransform(
        cv2.bitwise_not(combined_edges),
        distanceType=cv2.DIST_L2,
        maskSize=3,
    )
    distance_map = cv2.GaussianBlur(distance_map, (3, 3), 0.0)
    dist_max = float(distance_map.max()) + 1e-6

    facets, centers = subdiv.getVoronoiFacetList([])
    voronoi = np.full((h, w), GRAY_MAX, dtype=np.uint8)

    for facet, center in zip(facets, centers):
        if len(facet) == 0:
            continue
        polygon = np.array(facet, dtype=np.int32)
        clipped = polygon.reshape(-1, 2)
        clipped[:, 0] = np.clip(clipped[:, 0], 0, w - 1)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, h - 1)
        cx = int(np.clip(round(center[0]), 0, w - 1))
        cy = int(np.clip(round(center[1]), 0, h - 1))
        edge_distance = float(distance_map[cy, cx])
        weight = edge_distance / dist_max
        color_value = int(round(GRAY_MIN + weight * (GRAY_MAX - GRAY_MIN)))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [clipped], 255)
        voronoi[mask > 0] = color_value

    outline = cv2.dilate(combined_edges, np.ones((2, 2), np.uint8), iterations=1)
    voronoi[outline > 0] = np.maximum(voronoi[outline > 0] - 25, GRAY_MIN).astype(np.uint8)

    smooth = cv2.GaussianBlur(voronoi, (5, 5), 0.0)
    frame_out = cv2.cvtColor(smooth, cv2.COLOR_GRAY2BGR)
    return frame_out


def process_video(
    input_path: Path,
    max_features: int,
    canny_low: Optional[int],
    canny_high: Optional[int],
) -> Path:
    video_path = resolve_video_path(input_path)
    output_dir = video_path.parent
    timestamp = time.strftime("%Y%m%dT%H%M%S", time.localtime())
    output_path = output_dir / f"edge_voronoi_{timestamp}.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc_candidates = [
        (cv2.VideoWriter_fourcc(*"avc1"), "H264/avc1"),
        (cv2.VideoWriter_fourcc(*"mp4v"), "MPEG4/mp4v"),
    ]
    writer: Optional[cv2.VideoWriter] = None
    for fourcc, name in fourcc_candidates:
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            print(f"Using VideoWriter codec {name}")
            break
        writer.release()
        writer = None
    if writer is None or not writer.isOpened():
        raise RuntimeError("Failed to initialise VideoWriter; need avc1 or mp4v support.")

    auto_low: Optional[int] = None
    auto_high: Optional[int] = None
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if auto_low is None or auto_high is None:
            auto_low, auto_high = automatic_canny_thresholds(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        low = canny_low if canny_low is not None else auto_low
        high = canny_high if canny_high is not None else auto_high

        voronoi_frame = build_voronoi_frame(frame, low, high, max_features=max_features)
        writer.write(voronoi_frame)
        frame_index += 1

    cap.release()
    writer.release()
    return output_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a Voronoi-style, muted black/white edge coverage video."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Video file or folder containing a single video.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=800,
        help="Maximum number of corner/edge points to seed the Voronoi tessellation (default: 800).",
    )
    parser.add_argument(
        "--canny-low",
        type=int,
        default=None,
        help="Optional override for Canny lower threshold.",
    )
    parser.add_argument(
        "--canny-high",
        type=int,
        default=None,
        help="Optional override for Canny upper threshold.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        output_path = process_video(
            input_path=args.input,
            max_features=max(100, args.max_features),
            canny_low=args.canny_low,
            canny_high=args.canny_high,
        )
    except Exception as exc:
        print(f"Failed to generate Voronoi video: {exc}", file=sys.stderr)
        return 1

    print(f"Voronoi edge visualisation written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

