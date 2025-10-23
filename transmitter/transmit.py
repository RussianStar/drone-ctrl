"""Transmit video frames and telemetry to a ground-station receiver service."""

from __future__ import annotations

import argparse
import base64
import json
import math
import socket
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

if __package__ is None or __package__ == "":
    # Allow running as a script without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drone.mission_control.drivers.camera import CameraConfig, CameraStream
from drone.mission_control.drivers.fc_inav_msp import (
    Altitude,
    Attitude,
    MspClient,
    RawImu,
    create_serial_client,
)
from drone.mission_control.perception.optical_flow import OpticalFlowParameters

try:  # pragma: no cover - optional dependency in some environments
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video transmission") from CV2_IMPORT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transmit video and telemetry to a ground station.")
    parser.add_argument(
        "--target-host",
        type=str,
        default="192.168.178.188",
        help="Ground-station host to connect to.",
    )
    parser.add_argument("--target-port", type=int, default=8765, help="Ground-station TCP port to connect to.")
    parser.add_argument("--session-id", type=str, default=None, help="Optional session identifier for the stream.")
    parser.add_argument("--hz", type=float, default=30.0, help="Target frame send rate.")
    parser.add_argument("--camera", type=str, default="0", help="Camera source index or path.")
    parser.add_argument("--resolution", type=str, default="640x480", help="Camera resolution as WIDTHxHEIGHT.")
    parser.add_argument("--fov", type=float, default=160.0, help="Camera horizontal field of view in degrees.")
    parser.add_argument("--tilt", type=float, default=45.0, help="Camera downward tilt in degrees.")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for encoded frames (0-100).")
    parser.add_argument("--msp-port", type=str, default="/dev/serial0", help="Serial port for MSP telemetry (empty to disable).")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate for MSP telemetry.")
    parser.add_argument("--timeout", type=float, default=0.05, help="Serial read timeout in seconds.")
    parser.add_argument("--gyro-scale", type=float, default=16.4, help="Gyro LSB per deg/s for MSP_RAW_IMU.")
    parser.add_argument("--imu-scale", type=float, default=512.0, help="Accel LSB per g for MSP_RAW_IMU.")
    parser.add_argument("--min-altitude", type=float, default=0.05, help="Minimum altitude in metres when telemetry is missing.")
    parser.add_argument("--max-duration", type=float, default=0.0, help="Optional maximum duration (seconds). 0 = infinite.")
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional file to persist session metadata (useful for debugging).",
    )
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


def safe_attitude(client: Optional[MspClient]) -> Optional[Attitude]:
    if client is None:
        return None
    try:
        return client.get_attitude()
    except Exception:
        return None


def safe_altitude(client: Optional[MspClient]) -> Optional[Altitude]:
    if client is None:
        return None
    try:
        return client.get_altitude()
    except Exception:
        return None


def safe_raw_imu(client: Optional[MspClient]) -> Optional[RawImu]:
    if client is None:
        return None
    try:
        return client.get_raw_imu()
    except Exception:
        return None


class TelemetrySampler:
    def __init__(
        self,
        *,
        port: str,
        baud: int,
        timeout: float,
        gyro_scale: float,
        imu_scale: float,
        min_altitude: float,
    ) -> None:
        self._gyro_scale = gyro_scale
        self._imu_scale = imu_scale
        self._min_altitude = min_altitude
        self._client: Optional[MspClient] = None
        self._telemetry_disabled = not port

        if not self._telemetry_disabled:
            try:
                self._client = create_serial_client(port, baud, timeout=timeout)
            except Exception as exc:
                print(f"[telemetry] MSP connection failed ({port} @ {baud}): {exc}", file=sys.stderr)
                self._telemetry_disabled = True

    def capture(self) -> Dict[str, object]:
        timestamp = time.time()
        if self._telemetry_disabled:
            return {
                "timestamp": timestamp,
                "altitude_m": self._min_altitude,
                "altitude_source": "fallback",
                "attitude_deg": None,
                "rotation_matrix": None,
                "gyro_rad_s": (0.0, 0.0, 0.0),
                "accel_ms2": (0.0, 0.0, 0.0),
            }

        client = self._client
        imu = safe_raw_imu(client)
        gyro_rad = (0.0, 0.0, 0.0)
        accel_ms2 = (0.0, 0.0, 0.0)
        if imu:
            gyro_dps = imu.gyro_dps(self._gyro_scale)
            gyro_rad = tuple(math.radians(value) for value in gyro_dps)
            accel_ms2 = imu.accel_ms2(self._imu_scale)

        altitude = safe_altitude(client)
        altitude_m = max(self._min_altitude, altitude.altitude_m if altitude else self._min_altitude)

        attitude = safe_attitude(client)
        rotation_matrix = None
        if attitude:
            roll = math.radians(attitude.roll_deg)
            pitch = math.radians(attitude.pitch_deg)
            yaw = math.radians(attitude.yaw_deg)
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rotation_matrix = [
                cy * cp,
                cy * sp * sr - sy * cr,
                cy * sp * cr + sy * sr,
                sy * cp,
                sy * sp * sr + cy * cr,
                sy * sp * cr - cy * sr,
                -sp,
                cp * sr,
                cp * cr,
            ]

        return {
            "timestamp": timestamp,
            "altitude_m": altitude_m,
            "altitude_source": "msp" if altitude else "fallback",
            "attitude_deg": asdict(attitude) if attitude else None,
            "rotation_matrix": rotation_matrix,
            "gyro_rad_s": gyro_rad,
            "accel_ms2": accel_ms2,
        }

    def close(self) -> None:
        if self._client:
            try:
                self._client.close()
            finally:
                self._client = None


def encode_frame(image, quality: int) -> bytes:
    ensure_cv2()
    params = [int(cv2.IMWRITE_JPEG_QUALITY), max(0, min(100, quality))]
    ok, encoded = cv2.imencode(".jpg", image, params)
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return encoded.tobytes()


def send_json_line(writer, message: dict) -> None:
    payload = json.dumps(message, separators=(",", ":"))
    writer.write(payload.encode("utf-8") + b"\n")
    writer.flush()


def transmit(args: argparse.Namespace) -> None:
    ensure_cv2()

    width, height = parse_resolution(args.resolution)
    session_id = args.session_id or uuid.uuid4().hex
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

    telemetry = TelemetrySampler(
        port=args.msp_port,
        baud=args.baud,
        timeout=args.timeout,
        gyro_scale=args.gyro_scale,
        imu_scale=args.imu_scale,
        min_altitude=args.min_altitude,
    )

    metadata = {
        "session_id": session_id,
        "resolution": {"width": width, "height": height},
        "hz": args.hz,
        "camera_source": args.camera,
        "fov_deg": args.fov,
        "tilt_deg": args.tilt,
        "msp_port": args.msp_port,
        "baud": args.baud,
        "started_at": time.time(),
    }

    if args.metadata_path:
        args.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    loop_period = 1.0 / max(args.hz, 1e-6)
    frame_index = 0
    start_monotonic = time.monotonic()

    sock: Optional[socket.socket] = None
    writer = None

    try:
        sock = socket.create_connection((args.target_host, args.target_port))
        writer = sock.makefile("wb")

        send_json_line(
            writer,
            {
                "type": "hello",
                "session_id": session_id,
                "timestamp": time.time(),
                "metadata": metadata,
            },
        )

        while True:
            if args.max_duration > 0 and (time.monotonic() - start_monotonic) >= args.max_duration:
                break

            frame = camera.read()
            if frame is None:
                time.sleep(loop_period * 0.5)
                continue

            telemetry_sample = telemetry.capture()
            jpeg_bytes = encode_frame(frame.image, args.jpeg_quality)
            payload = {
                "type": "frame",
                "session_id": session_id,
                "frame_index": frame_index,
                "frame_timestamp": frame.timestamp,
                "sent_timestamp": time.time(),
                "telemetry": telemetry_sample,
                "encoding": "jpeg",
                "image_base64": base64.b64encode(jpeg_bytes).decode("ascii"),
            }
            send_json_line(writer, payload)
            frame_index += 1

            elapsed = time.monotonic() - frame.timestamp
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nTransmission interrupted by user.", file=sys.stderr)
    except Exception as exc:
        print(f"[transmit] error: {exc}", file=sys.stderr)
        raise
    finally:
        if writer:
            writer.close()
        if sock:
            sock.close()
        telemetry.close()
        camera.stop()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    transmit(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
