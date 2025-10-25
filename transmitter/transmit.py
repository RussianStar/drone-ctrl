"""Simplified transmitter that streams camera frames and MSP telemetry.

The original version of this script supported many optional camera controls,
optical-flow metadata, and advanced uplink behaviours.  The drone only needs a
reliable way to (a) persist telemetry/video locally and (b) stream those same
samples to the ground-station receiver.  This module keeps the plumbing small
enough to reason about and focuses on resilience and observability instead of
configuration surface area.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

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

try:  # pragma: no cover - optional dependency in some environments
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None


LOGGER = logging.getLogger("transmitter")


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video transmission") from CV2_IMPORT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream Raspberry Pi camera frames and MSP telemetry.")
    parser.add_argument("--target-host", default="192.168.178.141", help="Ground station host.")
    parser.add_argument("--target-port", type=int, default=8765, help="Ground station port.")
    parser.add_argument(
        "--protocol",
        choices=("udp", "tcp"),
        default="udp",
        help="Transport protocol used for telemetry/video frames.",
    )
    parser.add_argument("--session-id", type=str, default=None, help="Override session identifier (auto-generated otherwise).")
    parser.add_argument(
        "--camera",
        type=str,
        default="auto",
        help="Camera source (index/path). Use 'auto' to prefer the Pi libcamera pipeline.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Target frame rate for capture and uplink.")
    parser.add_argument("--encoding", choices=("jpeg", "png"), default="jpeg", help="Image encoding for the uplink payload.")
    parser.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality (0-100) when encoding frames.")
    parser.add_argument("--msp-port", type=str, default="/dev/serial0", help="Serial port exposing MSP telemetry.")
    parser.add_argument("--msp-baud", type=int, default=115200, help="Baud rate for the MSP serial connection.")
    parser.add_argument("--msp-timeout", type=float, default=0.05, help="Serial read timeout in seconds.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/serveradmin/captures"),
        help="Directory for local video + telemetry captures.",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=5.0,
        help="Seconds between progress log messages.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="Optional limit (seconds) after which the transmitter exits. 0 = run forever.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable uplink streaming (still records locally).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser


def encode_frame(image, encoding: str, jpeg_quality: int) -> bytes:
    ensure_cv2()
    if encoding == "jpeg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), max(0, min(jpeg_quality, 100))]
        ext = ".jpg"
    else:
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        ext = ".png"
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Failed to encode frame as {encoding}")
    return encoded.tobytes()


def build_libcamera_pipeline(width: int, height: int, fps: float) -> str:
    fps_value = max(1, int(round(fps))) if fps > 0 else 30
    return (
        f"libcamerasrc ! video/x-raw,width={width},height={height},"
        f"framerate={fps_value}/1,format=RGB ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink"
    )


class TelemetrySampler:
    """Collects MSP telemetry and keeps conversion logic in one place."""

    _GYRO_SCALE = 16.4  # LSB per deg/s
    _IMU_SCALE = 512.0  # LSB per g

    def __init__(self, port: str, baud: int, timeout: float) -> None:
        self._client: Optional[MspClient] = None
        if not port:
            LOGGER.info("Telemetry disabled (empty MSP port).")
            return
        try:
            LOGGER.info("Opening MSP connection on %s @ %d baud", port, baud)
            self._client = create_serial_client(port, baud, timeout=timeout)
            LOGGER.info("MSP connection established.")
        except Exception as exc:
            LOGGER.warning("MSP connection failed (%s): %s", port, exc)

    def capture(self) -> Dict[str, Any]:
        timestamp = time.time()
        if self._client is None:
            return {"timestamp": timestamp, "status": "unavailable"}

        def _try(callable_obj):
            try:
                return callable_obj()
            except Exception as exc:
                LOGGER.debug("MSP read failed: %s", exc)
                return None

        altitude: Optional[Altitude] = _try(self._client.get_altitude)  # type: ignore[arg-type]
        attitude: Optional[Attitude] = _try(self._client.get_attitude)  # type: ignore[arg-type]
        raw_imu: Optional[RawImu] = _try(self._client.get_raw_imu)  # type: ignore[arg-type]

        telemetry: Dict[str, Any] = {
            "timestamp": timestamp,
            "status": "ok" if (altitude or attitude or raw_imu) else "no-data",
        }

        if altitude:
            telemetry["altitude_m"] = altitude.altitude_m
            telemetry["vertical_speed_ms"] = altitude.vertical_speed_ms
        if attitude:
            telemetry["attitude_deg"] = {
                "roll": attitude.roll_deg,
                "pitch": attitude.pitch_deg,
                "yaw": attitude.yaw_deg,
            }
        if raw_imu:
            telemetry["gyro_dps"] = raw_imu.gyro_dps(self._GYRO_SCALE)
            telemetry["accel_ms2"] = raw_imu.accel_ms2(self._IMU_SCALE)

        return telemetry

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                LOGGER.debug("Error while closing MSP client: %s", exc)
            finally:
                self._client = None


class NetworkClient:
    """Minimal JSON uplink to the ground station."""

    _UDP_MAX_BYTES = 65507  # RFC 791 practical limit

    def __init__(self, host: str, port: int, protocol: str) -> None:
        self._protocol = protocol
        self._host = host
        self._port = port
        self._sock: Optional[socket.socket] = None
        self._writer = None

        if protocol == "tcp":
            LOGGER.info("Connecting to receiver via TCP %s:%d", host, port)
            sock = socket.create_connection((host, port))
            self._sock = sock
            self._writer = sock.makefile("wb")
        elif protocol == "udp":
            LOGGER.info("Sending to receiver via UDP %s:%d", host, port)
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")

    def send(self, message: Dict[str, Any]) -> None:
        payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if self._protocol == "tcp":
            assert self._writer is not None
            try:
                self._writer.write(payload + b"\n")
                self._writer.flush()
            except Exception as exc:
                raise RuntimeError(f"TCP send failed: {exc}") from exc
            return

        assert self._sock is not None
        if len(payload) > self._UDP_MAX_BYTES:
            raise RuntimeError(f"UDP payload too large ({len(payload)} bytes)")
        try:
            self._sock.sendto(payload, (self._host, self._port))
        except Exception as exc:
            raise RuntimeError(f"UDP send failed: {exc}") from exc

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class LocalRecorder:
    """Persist telemetry and video locally for post-flight analysis."""

    def __init__(self, root: Path, session_slug: str, resolution: tuple[int, int], fps: float, encoding: str) -> None:
        ensure_cv2()

        root = root.expanduser()
        root.mkdir(parents=True, exist_ok=True)

        session_dir = root / session_slug
        suffix = 0
        while session_dir.exists():
            suffix += 1
            session_dir = root / f"{session_slug}_{suffix}"
        session_dir.mkdir(parents=True, exist_ok=True)

        self._telemetry_file = (session_dir / "telemetry.jsonl").open("w", encoding="utf-8")
        self._telemetry_file.write("# Telemetry captured by transmitter\n")
        self._telemetry_file.flush()

        video_path = session_dir / "video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(str(video_path), fourcc, fps, resolution)
        if not self._video_writer.isOpened():
            raise RuntimeError("Failed to open local video writer")

        self.session_dir = session_dir
        self.video_path = video_path
        self.telemetry_path = session_dir / "telemetry.jsonl"
        self.encoding = encoding
        self._frames = 0

    def record(self, frame_image, telemetry_entry: Dict[str, Any]) -> None:
        self._telemetry_file.write(json.dumps(telemetry_entry) + "\n")
        self._telemetry_file.flush()
        self._video_writer.write(frame_image)
        self._frames += 1

    def finalize(self) -> Dict[str, Any]:
        metadata = {
            "frames": self._frames,
            "encoding": self.encoding,
            "video_path": self.video_path.name,
            "telemetry_path": self.telemetry_path.name,
            "session_dir": str(self.session_dir),
        }
        self._telemetry_file.flush()
        self._telemetry_file.close()
        self._video_writer.release()
        (self.session_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata


def start_camera_stream(camera_arg: str, width: int, height: int, fps: float) -> tuple[CameraStream, Dict[str, Any]]:
    ensure_cv2()

    camera_arg = (camera_arg or "auto").strip()
    token_lower = camera_arg.lower()

    pipeline_meta: Optional[Dict[str, Any]] = None
    pipeline_config: Optional[CameraConfig] = None
    gstreamer_backend = getattr(cv2, "CAP_GSTREAMER", None)
    if gstreamer_backend is not None:
        pipeline_string = build_libcamera_pipeline(width, height, fps)
        pipeline_config = CameraConfig(
            gstreamer_pipeline=pipeline_string,
            backend=gstreamer_backend,
            resolution=(width, height),
        )
        pipeline_meta = {
            "mode": "libcamera_pipeline",
            "pipeline": pipeline_string,
            "backend": "gstreamer",
        }
    else:
        LOGGER.debug("OpenCV built without GStreamer backend; libcamera pipeline unavailable.")

    attempts: list[tuple[str, CameraConfig, Dict[str, Any]]] = []

    if token_lower in {"auto", "libcamera"}:
        if pipeline_config is not None:
            attempts.append(("libcamera pipeline", pipeline_config, dict(pipeline_meta or {})))
        if token_lower == "auto":
            attempts.append(
                ("v4l2 index 0", CameraConfig(source=0, resolution=(width, height)), {"mode": "device", "source": 0}),
            )
    else:
        try:
            source: int | str = int(camera_arg)
        except ValueError:
            source = camera_arg
        attempts.append(
            (
                f"camera source {source}",
                CameraConfig(source=source, resolution=(width, height)),
                {"mode": "device", "source": source},
            )
        )
        if pipeline_config is not None:
            attempts.append(("libcamera pipeline", pipeline_config, dict(pipeline_meta or {})))

    if not attempts:
        raise RuntimeError("No camera configurations available for the requested camera setting.")

    errors: list[str] = []
    for label, config, meta in attempts:
        camera = CameraStream(config)
        try:
            camera.start()
            LOGGER.info("Camera started using %s", label)
            meta["label"] = label
            if config.gstreamer_pipeline:
                meta.setdefault("pipeline", config.gstreamer_pipeline)
                LOGGER.debug("libcamera pipeline: %s", config.gstreamer_pipeline)
            if config.backend is not None:
                meta.setdefault("backend", "gstreamer")
            return camera, meta
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            LOGGER.warning("Camera start failed using %s: %s", label, exc)
            try:
                camera.stop()
            except Exception:
                pass

    raise RuntimeError("Failed to open camera. Attempts: " + " | ".join(errors))


def run(args: argparse.Namespace) -> None:
    ensure_cv2()

    session_id = args.session_id or uuid.uuid4().hex
    session_slug = session_id[:8] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    width, height = args.width, args.height
    fps = args.fps if args.fps > 0 else 30.0
    frame_period = 1.0 / fps if fps > 0 else 0.0

    telemetry = TelemetrySampler(args.msp_port, args.msp_baud, args.msp_timeout)
    try:
        camera, camera_meta = start_camera_stream(args.camera, width, height, fps)
    except Exception:
        telemetry.close()
        raise

    start_monotonic = time.monotonic()
    start_wall = time.time()
    clock_offset = start_wall - start_monotonic

    try:
        recorder = LocalRecorder(args.output_dir, session_slug, (width, height), fps, args.encoding)
    except Exception:
        camera.stop()
        telemetry.close()
        raise

    metadata = {
        "session_id": session_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "resolution": {"width": width, "height": height},
        "fps": fps,
        "encoding": args.encoding,
        "msp_port": args.msp_port,
        "protocol": None if args.no_stream else args.protocol,
        "target_host": None if args.no_stream else args.target_host,
        "target_port": None if args.no_stream else args.target_port,
        "session_dir": str(recorder.session_dir),
    }
    metadata["camera"] = camera_meta

    network_client: Optional[NetworkClient] = None
    if not args.no_stream:
        try:
            network_client = NetworkClient(args.target_host, args.target_port, args.protocol)
            network_client.send(
                {
                    "type": "hello",
                    "session_id": session_id,
                    "timestamp": time.time(),
                    "metadata": metadata,
                }
            )
        except Exception as exc:
            LOGGER.error("Failed to initialise uplink: %s", exc)
            network_client = None

    LOGGER.info("Transmitter running. Session %s stored at %s", session_id, recorder.session_dir)

    last_status_log = time.monotonic()
    frame_index = 0
    previous_timestamp: Optional[float] = None

    try:
        while True:
            if args.max_duration > 0 and (time.monotonic() - start_monotonic) >= args.max_duration:
                LOGGER.info("Max duration reached, stopping transmission.")
                break

            frame = camera.read()
            if frame is None:
                LOGGER.warning("Camera returned no frame; retrying.")
                time.sleep(0.1)
                continue

            telemetry_sample = telemetry.capture()
            frame_timestamp = frame.timestamp
            frame_unix = frame_timestamp + clock_offset
            frame_dt = frame_timestamp - previous_timestamp if previous_timestamp is not None else None

            telemetry_entry = {
                "frame_index": frame_index,
                "frame_monotonic": frame_timestamp,
                "frame_unix": frame_unix,
                "frame_dt": frame_dt,
                "telemetry": telemetry_sample,
            }

            recorder.record(frame.image, telemetry_entry)

            if network_client is not None:
                try:
                    encoded_frame = encode_frame(frame.image, args.encoding, args.jpeg_quality)
                    network_client.send(
                        {
                            "type": "frame",
                            "session_id": session_id,
                            "frame_index": frame_index,
                            "frame_timestamp": frame_timestamp,
                            "frame_timestamp_unix": frame_unix,
                            "frame_dt": frame_dt,
                            "sent_timestamp": time.time(),
                            "telemetry": telemetry_sample,
                            "encoding": args.encoding,
                            "image_base64": base64.b64encode(encoded_frame).decode("ascii"),
                        }
                    )
                except Exception as exc:
                    LOGGER.error("Failed to send frame %d: %s", frame_index, exc)

            frame_index += 1
            previous_timestamp = frame_timestamp

            now = time.monotonic()
            if args.status_interval > 0 and (now - last_status_log) >= args.status_interval:
                status = telemetry_sample.get("status")
                altitude = telemetry_sample.get("altitude_m")
                altitude_value = float(altitude) if altitude is not None else float("nan")
                LOGGER.info("frames=%d telemetry=%s altitude=%.2f", frame_index, status, altitude_value)
                last_status_log = now

            if frame_period > 0:
                elapsed = time.monotonic() - frame_timestamp
                sleep_for = frame_period - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)

    except KeyboardInterrupt:
        LOGGER.info("Transmission interrupted by user.")
    finally:
        try:
            telemetry.close()
        except Exception:
            pass
        camera.stop()
        if network_client is not None:
            network_client.close()
        metadata.update(recorder.finalize())
        LOGGER.info("Session complete. Stored %d frames at %s", metadata["frames"], metadata["session_dir"])


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        run(args)
    except Exception:
        LOGGER.exception("Fatal error during transmission")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
