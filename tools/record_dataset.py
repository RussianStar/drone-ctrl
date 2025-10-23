"""Record synchronized video, gyro, and VL53L1X height measurements."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from drone.mission_control.drivers.camera import CameraConfig, CameraStream
from drone.mission_control.drivers.fc_inav_msp import (
    Altitude,
    Attitude,
    MspClient,
    RawImu,
    create_serial_client,
)
from drone.mission_control.drivers.vl53l1x import RangeMeasurement, ToFSensor
from drone.mission_control.perception.optical_flow import OpticalFlowParameters

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record video + gyro + VL53L1X telemetry to disk.")
    parser.add_argument("--output", type=Path, required=True, help="Directory to store the dataset.")
    parser.add_argument("--duration", type=float, default=60.0, help="Recording length in seconds (0 = unlimited).")
    parser.add_argument("--hz", type=float, default=60.0, help="Target capture frequency.")
    parser.add_argument("--camera", type=str, default="0", help="Camera source index or path.")
    parser.add_argument("--resolution", type=str, default="640x480", help="Camera resolution, e.g. 640x480.")
    parser.add_argument("--fov", type=float, default=160.0, help="Lens horizontal field of view in degrees.")
    parser.add_argument("--tilt", type=float, default=45.0, help="Camera tilt below the horizon in degrees.")
    parser.add_argument(
        "--msp-port",
        type=str,
        default="/dev/serial0",
        help="Serial port connected to the flight controller (set to '' to disable).",
    )
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate for MSP telemetry.")
    parser.add_argument("--timeout", type=float, default=0.05, help="Serial read timeout in seconds.")
    parser.add_argument("--gyro-scale", type=float, default=16.4, help="Gyro LSB per deg/s for MSP_RAW_IMU.")
    parser.add_argument("--imu-scale", type=float, default=512.0, help="Accel LSB per g for MSP_RAW_IMU.")
    parser.add_argument("--min-altitude", type=float, default=0.05, help="Minimum altitude used for scaling (m).")
    parser.add_argument("--video-codec", type=str, default="mp4v", help="FourCC code for cv2.VideoWriter (default mp4v).")
    parser.add_argument("--tof", action="store_true", help="Enable VL53L1X capture via ToFSensor interface.")
    parser.add_argument("--tof-quality-threshold", type=float, default=0.0, help="Minimum quality to accept ToF readings.")
    parser.add_argument("--metadata-only", action="store_true", help="Do not record video/telemetry, just emit metadata template.")
    return parser


def parse_resolution(text: str) -> Tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution string: {text}")
    return int(parts[0]), int(parts[1])


def derive_camera_source(token: str):
    try:
        return int(token)
    except ValueError:
        return token


def safe_get_attitude(client: Optional[MspClient]) -> Optional[Attitude]:
    if client is None:
        return None
    try:
        return client.get_attitude()
    except Exception:
        return None


def safe_get_altitude(client: Optional[MspClient]) -> Optional[Altitude]:
    if client is None:
        return None
    try:
        return client.get_altitude()
    except Exception:
        return None


def safe_get_raw_imu(client: Optional[MspClient]) -> Optional[RawImu]:
    if client is None:
        return None
    try:
        return client.get_raw_imu()
    except Exception:
        return None


def attitude_to_matrix(att: Attitude) -> np.ndarray:
    roll = math.radians(att.roll_deg)
    pitch = math.radians(att.pitch_deg)
    yaw = math.radians(att.yaw_deg)

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # ZYX (yaw -> pitch -> roll)
    matrix = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    return matrix


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for dataset recording")


def main(argv: Optional[list[str]] = None) -> int:
    ensure_cv2()

    parser = build_parser()
    args = parser.parse_args(argv)

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    resolution = parse_resolution(args.resolution)
    width, height = resolution

    metadata = {
        "created": datetime.now(timezone.utc).isoformat(),
        "resolution": {"width": width, "height": height},
        "target_hz": args.hz,
        "fov_deg": args.fov,
        "tilt_deg": args.tilt,
        "duration": args.duration,
        "video_codec": args.video_codec,
    }

    metadata_path = output_dir / "metadata.json"
    if args.metadata_only:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Metadata stub written to {metadata_path}")
        return 0

    ensure_cv2()

    video_path = output_dir / "video.mp4"
    telemetry_path = output_dir / "telemetry.jsonl"

    fourcc = cv2.VideoWriter_fourcc(*args.video_codec)
    video_writer = cv2.VideoWriter(str(video_path), fourcc, args.hz, resolution)
    if not video_writer.isOpened():
        raise RuntimeError("Failed to open video writer")

    params = OpticalFlowParameters(fov_deg=args.fov, mount_tilt_deg=args.tilt)
    camera = CameraStream(
        CameraConfig(
            source=derive_camera_source(args.camera),
            resolution=(width, height),
            fov_deg=params.fov_deg,
            mount_tilt_deg=params.mount_tilt_deg,
        )
    )
    camera.start()

    client: Optional[MspClient] = None
    metadata["msp_port"] = args.msp_port
    metadata["baud"] = args.baud
    if args.msp_port:
        try:
            client = create_serial_client(args.msp_port, args.baud, timeout=args.timeout)
        except Exception as exc:
            print(f"Warning: MSP connection failed on {args.msp_port}: {exc}")
            metadata["msp_error"] = str(exc)

    tof_sensor: Optional[ToFSensor] = ToFSensor() if args.tof else None
    metadata["tof_enabled"] = bool(tof_sensor)

    loop_period = 1.0 / max(args.hz, 1e-3)
    start_monotonic = time.monotonic()
    frame_index = 0
    previous_timestamp: Optional[float] = None
    telemetry_file = telemetry_path.open("w", encoding="utf-8")

    try:
        while True:
            frame = camera.read()
            if frame is None:
                time.sleep(loop_period * 0.5)
                continue

            timestamp = frame.timestamp
            if previous_timestamp is None:
                previous_timestamp = timestamp
            dt = max(1e-6, timestamp - previous_timestamp)
            previous_timestamp = timestamp

            imu = safe_get_raw_imu(client)
            gyro_rad = (0.0, 0.0, 0.0)
            accel_ms2 = (0.0, 0.0, 0.0)
            if imu:
                gyro_dps = imu.gyro_dps(args.gyro_scale)
                gyro_rad = tuple(math.radians(g) for g in gyro_dps)
                accel_ms2 = imu.accel_ms2(args.imu_scale)

            altitude = safe_get_altitude(client)
            altitude_m = altitude.altitude_m if altitude else args.min_altitude

            attitude = safe_get_attitude(client)
            rotation_matrix = attitude_to_matrix(attitude).reshape(-1).tolist() if attitude else None

            tof_measurement: Optional[RangeMeasurement] = None
            if tof_sensor is not None:
                measurement = tof_sensor.read()
                if measurement.quality >= args.tof_quality_threshold and measurement.distance_m > 0:
                    altitude_m = measurement.distance_m
                    tof_measurement = measurement

            altitude_m = max(args.min_altitude, altitude_m)

            video_writer.write(frame.image)

            entry = {
                "frame_index": frame_index,
                "timestamp": timestamp,
                "dt": dt,
                "gyro_rad_s": gyro_rad,
                "accel_ms2": accel_ms2,
                "altitude_m": altitude_m,
                "altitude_source": "vl53l1x" if tof_measurement else ("msp" if altitude else "fallback"),
                "tof_quality": tof_measurement.quality if tof_measurement else 0.0,
                "attitude_deg": asdict(attitude) if attitude else None,
                "rotation_matrix": rotation_matrix,
            }
            telemetry_file.write(json.dumps(entry) + "\n")
            frame_index += 1

            if args.duration > 0 and (timestamp - start_monotonic) >= args.duration:
                break

            elapsed = time.monotonic() - timestamp
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nRecording interrupted by user.")
    finally:
        telemetry_file.close()
        video_writer.release()
        camera.stop()
        if client:
            client.close()

    metadata.update(
        {
            "frames": frame_index,
            "telemetry_path": telemetry_path.name,
            "video_path": video_path.name,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Recorded {frame_index} frames to {output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
