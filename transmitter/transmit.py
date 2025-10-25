"""Transmit video frames and telemetry to a ground-station receiver service."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import socket
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


logger = logging.getLogger("transmitter")


def resolve_backend(name: Optional[str]) -> Optional[int]:
    if cv2 is None or name is None:
        return None
    normalized = name.lower()
    mapping = {
        "gstreamer": getattr(cv2, "CAP_GSTREAMER", None),
        "v4l2": getattr(cv2, "CAP_V4L2", None),
        "any": getattr(cv2, "CAP_ANY", None),
        "ffmpeg": getattr(cv2, "CAP_FFMPEG", None),
    }
    value = mapping.get(normalized)
    if value is None:
        raise ValueError(f"Unsupported camera backend '{name}'. Available: {', '.join(k for k, v in mapping.items() if v is not None)}")
    return value


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video transmission") from CV2_IMPORT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transmit video and telemetry to a ground station.")
    parser.add_argument(
        "--target-host",
        type=str,
        default="192.168.178.141",
        help="Ground-station host to connect to.",
    )
    parser.add_argument("--target-port", type=int, default=8765, help="Ground-station TCP port to connect to.")
    parser.add_argument("--session-id", type=str, default=None, help="Optional session identifier for the run.")
    parser.add_argument("--hz", type=float, default=30.0, help="Target frame send rate.")
    parser.add_argument("--camera", type=str, default="0", help="Camera source index or path.")
    parser.add_argument("--resolution", type=str, default="640x480", help="Camera resolution as WIDTHxHEIGHT.")
    parser.add_argument(
        "--camera-pipeline",
        type=str,
        default=None,
        help="Custom GStreamer pipeline string for cv2.VideoCapture (forces CAP_GSTREAMER).",
    )
    parser.add_argument(
        "--camera-backend",
        type=str,
        default=None,
        help="Optional OpenCV backend override (e.g. gstreamer, v4l2, any).",
    )
    parser.add_argument("--fov", type=float, default=160.0, help="Camera horizontal field of view in degrees.")
    parser.add_argument("--tilt", type=float, default=45.0, help="Camera downward tilt in degrees.")
    parser.add_argument(
        "--encoding",
        type=str,
        choices=("jpeg", "png"),
        default="jpeg",
        help="Image encoding transported to the ground station.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality for encoded frames (0-100).")
    parser.add_argument("--msp-port", type=str, default="/dev/serial0", help="Serial port for MSP telemetry (empty to disable).")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate for MSP telemetry.")
    parser.add_argument("--timeout", type=float, default=0.05, help="Serial read timeout in seconds.")
    parser.add_argument("--gyro-scale", type=float, default=16.4, help="Gyro LSB per deg/s for MSP_RAW_IMU.")
    parser.add_argument("--imu-scale", type=float, default=512.0, help="Accel LSB per g for MSP_RAW_IMU.")
    parser.add_argument("--min-altitude", type=float, default=0.05, help="Minimum altitude in metres when telemetry is missing.")
    parser.add_argument("--max-duration", type=float, default=0.0, help="Optional maximum duration (seconds). 0 = infinite.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/serveradmin/captures"),
        help="Directory to store local video/telemetry captures.",
    )
    parser.add_argument(
        "--uplink",
        action="store_true",
        help="Enable real-time uplink to the ground station.",
    )
    parser.add_argument(
        "--uplink-protocol",
        choices=("udp", "tcp"),
        default="udp",
        help="Ground-station transport protocol when uplink is enabled.",
    )
    parser.add_argument(
        "--camera-calibration",
        type=Path,
        default=None,
        help="Optional JSON file with camera intrinsics/distortion to embed in metadata.",
    )
    parser.add_argument(
        "--auto-exposure",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force camera auto exposure on/off (if supported).",
    )
    parser.add_argument("--exposure", type=float, default=None, help="Manual exposure value to request (if supported).")
    parser.add_argument("--gain", type=float, default=None, help="Manual gain value to request (if supported).")
    parser.add_argument(
        "--auto-white-balance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force camera auto white balance on/off (if supported).",
    )
    parser.add_argument(
        "--white-balance-temp",
        type=float,
        default=None,
        help="Manual white balance temperature in Kelvin (if supported).",
    )
    parser.add_argument("--saturation", type=float, default=None, help="Manual saturation setting (if supported).")
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional file to persist session metadata (useful for debugging).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging (camera + telemetry diagnostics).",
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


def load_calibration(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None:
        return None
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError("Camera calibration JSON must describe an object")
    return content


def resolve_backend(name: Optional[str]) -> Optional[int]:
    if cv2 is None or name is None:
        return None
    key = name.lower()
    mapping = {
        "gstreamer": getattr(cv2, "CAP_GSTREAMER", None),
        "v4l2": getattr(cv2, "CAP_V4L2", None),
        "ffmpeg": getattr(cv2, "CAP_FFMPEG", None),
        "any": getattr(cv2, "CAP_ANY", None),
    }
    value = mapping.get(key)
    if value is None:
        available = ", ".join(k for k, v in mapping.items() if v is not None)
        raise ValueError(f"Unsupported camera backend '{name}'. Available: {available or 'none in this build'}")
    return value


def build_camera_controls(args: argparse.Namespace) -> Dict[str, Any]:
    controls: Dict[str, Any] = {}
    for field in (
        "auto_exposure",
        "exposure",
        "gain",
        "auto_white_balance",
        "white_balance_temp",
        "saturation",
    ):
        value = getattr(args, field, None)
        if value is not None:
            controls[field] = value
    return controls


def collect_camera_properties(camera: CameraStream) -> Dict[str, float]:
    if cv2 is None:
        return {}
    properties: Dict[str, float] = {}
    property_map = {
        "auto_exposure": getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", None),
        "exposure": getattr(cv2, "CAP_PROP_EXPOSURE", None),
        "gain": getattr(cv2, "CAP_PROP_GAIN", None),
        "auto_white_balance": getattr(cv2, "CAP_PROP_AUTO_WB", None),
        "white_balance_temp": getattr(cv2, "CAP_PROP_WB_TEMPERATURE", None),
        "saturation": getattr(cv2, "CAP_PROP_SATURATION", None),
        "fps": getattr(cv2, "CAP_PROP_FPS", None),
        "backend": getattr(cv2, "CAP_PROP_BACKEND", None),
    }
    for name, prop_id in property_map.items():
        if prop_id is None:
            continue
        value = camera.get_property(prop_id)
        if value is None or math.isnan(value):
            continue
        properties[name] = value
    return properties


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
        self._logged_first_sample = False

        if not self._telemetry_disabled:
            try:
                logger.info("Attempting MSP connection on %s @ %s baud", port, baud)
                self._client = create_serial_client(port, baud, timeout=timeout)
                logger.info("MSP connection established on %s", port)
            except Exception as exc:
                logger.error("MSP connection failed (%s @ %s): %s", port, baud, exc)
                self._telemetry_disabled = True

    def capture(self) -> Dict[str, object]:
        timestamp = time.time()
        if self._telemetry_disabled:
            sample = {
                "timestamp": timestamp,
                "altitude_m": self._min_altitude,
                "altitude_source": "fallback",
                "attitude_deg": None,
                "rotation_matrix": None,
                "gyro_rad_s": (0.0, 0.0, 0.0),
                "accel_ms2": (0.0, 0.0, 0.0),
            }
            if not self._logged_first_sample:
                logger.info("Telemetry fallback sample: %s", sample)
                self._logged_first_sample = True
            return sample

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

        sample = {
            "timestamp": timestamp,
            "altitude_m": altitude_m,
            "altitude_source": "msp" if altitude else "fallback",
            "attitude_deg": asdict(attitude) if attitude else None,
            "rotation_matrix": rotation_matrix,
            "gyro_rad_s": gyro_rad,
            "accel_ms2": accel_ms2,
        }
        if not self._logged_first_sample:
            logger.info("Telemetry sample: %s", sample)
            self._logged_first_sample = True
        return sample

    def close(self) -> None:
        if self._client:
            try:
                self._client.close()
            finally:
                self._client = None


class NetworkSender:
    """Optional uplink to the ground station via UDP or TCP."""

    UDP_MAX_DATAGRAM = 65507  # RFC 791 practical limit

    def __init__(self, *, enabled: bool, host: str, port: int, protocol: str) -> None:
        self._enabled = enabled
        self._protocol = protocol
        self._host = host
        self._port = port
        self._sock: Optional[socket.socket] = None
        self._writer = None
        self._warned_oversize = False

        if not enabled:
            return

        if protocol == "tcp":
            sock = socket.create_connection((host, port))
            self._sock = sock
            self._writer = sock.makefile("wb")
        elif protocol == "udp":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        else:
            raise ValueError(f"Unsupported uplink protocol: {protocol}")

    def send(self, message: dict[str, Any]) -> None:
        if not self._enabled:
            return
        payload = json.dumps(message, separators=(",", ":")).encode("utf-8")
        if self._protocol == "tcp":
            assert self._writer is not None
            self._writer.write(payload + b"\n")
            self._writer.flush()
            return

        assert self._sock is not None
        if len(payload) > self.UDP_MAX_DATAGRAM:
            if not self._warned_oversize:
                print(
                    f"[uplink] payload ({len(payload)} bytes) exceeds UDP datagram limit, skipping (reduce resolution or switch to TCP).",
                    file=sys.stderr,
                )
                self._warned_oversize = True
            return
        try:
            self._sock.sendto(payload, (self._host, self._port))
        except OSError as exc:
            print(f"[uplink] failed to send datagram: {exc}", file=sys.stderr)

    def close(self) -> None:
        if self._writer:
            try:
                self._writer.close()
            finally:
                self._writer = None
        if self._sock:
            try:
                self._sock.close()
            finally:
                self._sock = None


class LocalRecorder:
    """Persist video + telemetry locally for later optical-flow processing."""

    def __init__(
        self,
        *,
        root: Path,
        session_id: str,
        metadata: dict[str, Any],
        resolution: Tuple[int, int],
        target_hz: float,
        video_codec: str = "mp4v",
    ) -> None:
        ensure_cv2()

        root = Path(root).expanduser()

        self._metadata = dict(metadata)
        self._metadata.setdefault("created", datetime.now(timezone.utc).isoformat())
        self._metadata["target_hz"] = target_hz

        root.mkdir(parents=True, exist_ok=True)
        session_dir = root / session_id
        suffix = 0
        while session_dir.exists():
            suffix += 1
            session_dir = root / f"{session_id}_{suffix}"
        session_dir.mkdir(parents=True, exist_ok=True)

        self._session_dir = session_dir
        self._telemetry_path = session_dir / "telemetry.jsonl"
        self._video_path = session_dir / "video.mp4"
        self._metadata_path = session_dir / "metadata.json"
        self._frames = 0
        self._telemetry_file = self._telemetry_path.open("w", encoding="utf-8")

        fourcc = cv2.VideoWriter_fourcc(*video_codec)
        self._video_writer = cv2.VideoWriter(str(self._video_path), fourcc, target_hz, resolution)
        if not self._video_writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter with codec {video_codec}")

        self._metadata["session_dir"] = str(session_dir)
        self._metadata["telemetry_path"] = self._telemetry_path.name
        self._metadata["video_path"] = self._video_path.name
        self._metadata["video_codec"] = video_codec
        self._metadata["video_resolution"] = {"width": resolution[0], "height": resolution[1]}

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    def record(self, *, frame_image, telemetry_entry: dict[str, Any]) -> None:
        self._telemetry_file.write(json.dumps(telemetry_entry) + "\n")
        self._video_writer.write(frame_image)
        self._frames += 1

    def finalize(self) -> None:
        self._metadata["frames"] = self._frames
        self._telemetry_file.close()
        self._video_writer.release()
        self._metadata_path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")


def encode_frame(image, *, encoding: str, quality: int) -> bytes:
    ensure_cv2()
    if encoding == "jpeg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), max(0, min(100, quality))]
        ext = ".jpg"
    elif encoding == "png":
        # Lower compression keeps optical-flow features sharper.
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        ext = ".png"
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Failed to encode frame as {encoding.upper()}")
    return encoded.tobytes()


def transmit(args: argparse.Namespace) -> None:
    ensure_cv2()

    width, height = parse_resolution(args.resolution)
    session_id = args.session_id or uuid.uuid4().hex
    params = OpticalFlowParameters(fov_deg=args.fov, mount_tilt_deg=args.tilt)

    backend = resolve_backend(args.camera_backend)
    gstreamer_pipeline = args.camera_pipeline
    camera_source = derive_camera_source(args.camera) if not gstreamer_pipeline else args.camera

    camera_config = CameraConfig(
        source=camera_source,
        resolution=(width, height),
        fov_deg=params.fov_deg,
        mount_tilt_deg=params.mount_tilt_deg,
        backend=backend,
        gstreamer_pipeline=gstreamer_pipeline,
        auto_exposure=args.auto_exposure,
        exposure=args.exposure,
        gain=args.gain,
        auto_white_balance=args.auto_white_balance,
        white_balance_temp=args.white_balance_temp,
        saturation=args.saturation,
    )
    camera = CameraStream(camera_config)
    try:
        camera.start()
    except RuntimeError as exc:
        logger.error("Camera failed to start: %s", exc)
        if args.camera_pipeline is None:
            hint_pipeline = (
                "libcamerasrc ! "
                f"video/x-raw,width={width},height={height},framerate={int(args.hz)}/1,format=RGB ! "
                "videoconvert ! video/x-raw,format=BGR ! appsink"
            )
            logger.error(
                "Hint: on Raspberry Pi, try --camera-pipeline \"%s\" --camera-backend gstreamer.",
                hint_pipeline,
            )
        return

    calibration = load_calibration(args.camera_calibration)
    camera_controls = build_camera_controls(args)
    camera_properties = collect_camera_properties(camera)
    if camera_controls:
        logger.info("Applied camera controls: %s", camera_controls)
    logger.info(
        "Camera ready (source=%s, backend=%s, pipeline=%s)",
        camera_source,
        args.camera_backend or "auto",
        args.camera_pipeline or "n/a",
    )
    logger.debug("Camera properties: %s", camera_properties)
    clock_offset = time.time() - time.monotonic()

    telemetry = TelemetrySampler(
        port=args.msp_port,
        baud=args.baud,
        timeout=args.timeout,
        gyro_scale=args.gyro_scale,
        imu_scale=args.imu_scale,
        min_altitude=args.min_altitude,
    )

    loop_period = 1.0 / max(args.hz, 1e-6)
    start_unix = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    session_slug = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{session_id[:8]}"

    metadata = {
        "session_id": session_id,
        "session_slug": session_slug,
        "resolution": {"width": width, "height": height},
        "hz": args.hz,
        "target_dt": loop_period,
        "camera_source": args.camera,
        "camera_pipeline": gstreamer_pipeline,
        "camera_backend": args.camera_backend,
        "encoding": args.encoding,
        "jpeg_quality": args.jpeg_quality if args.encoding == "jpeg" else None,
        "fov_deg": args.fov,
        "tilt_deg": args.tilt,
        "msp_port": args.msp_port,
        "baud": args.baud,
        "telemetry_enabled": bool(args.msp_port),
        "started_at": start_unix,
        "started_at_iso": start_iso,
        "monotonic_to_unix_offset": clock_offset,
        "camera_controls": camera_controls,
        "camera_properties": camera_properties,
        "uplink_enabled": bool(args.uplink),
        "uplink_protocol": args.uplink_protocol if args.uplink else None,
        "uplink_host": args.target_host if args.uplink else None,
        "uplink_port": args.target_port if args.uplink else None,
    }
    if calibration is not None:
        metadata["camera_calibration"] = calibration
    if args.camera_calibration is not None:
        metadata["camera_calibration_file"] = str(args.camera_calibration)

    if args.metadata_path:
        args.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    local_recorder = LocalRecorder(
        root=args.output_dir,
        session_id=session_slug,
        metadata=metadata,
        resolution=(width, height),
        target_hz=args.hz,
    )
    metadata["local_session_dir"] = str(local_recorder.session_dir)

    network: Optional[NetworkSender] = None
    if args.uplink:
        try:
            network = NetworkSender(
                enabled=True,
                host=args.target_host,
                port=args.target_port,
                protocol=args.uplink_protocol,
            )
            network.send(
                {
                    "type": "hello",
                    "session_id": session_id,
                    "timestamp": time.time(),
                    "metadata": metadata,
                }
            )
        except Exception as exc:
            print(f"[uplink] failed to initialise ({args.uplink_protocol}): {exc}", file=sys.stderr)
            network = None

    frame_index = 0
    start_monotonic = time.monotonic()
    previous_frame_timestamp: Optional[float] = None

    try:
        while True:
            if args.max_duration > 0 and (time.monotonic() - start_monotonic) >= args.max_duration:
                break

            frame = camera.read()
            if frame is None:
                time.sleep(loop_period * 0.5)
                continue

            telemetry_sample = telemetry.capture()
            frame_timestamp_unix = frame.timestamp + clock_offset
            frame_dt = (frame.timestamp - previous_frame_timestamp) if previous_frame_timestamp is not None else None

            telemetry_entry = {
                "frame_index": frame_index,
                "frame_timestamp": frame.timestamp,
                "frame_timestamp_unix": frame_timestamp_unix,
                "frame_dt": frame_dt,
                "telemetry": telemetry_sample,
            }
            if args.verbose and frame_index % max(1, int(args.hz or 1)) == 0:
                logger.debug("Telemetry sample frame %d: %s", frame_index, telemetry_entry)
            local_recorder.record(frame_image=frame.image, telemetry_entry=telemetry_entry)

            if network is not None:
                image_bytes = encode_frame(frame.image, encoding=args.encoding, quality=args.jpeg_quality)
                payload = {
                    "type": "frame",
                    "session_id": session_id,
                    "frame_index": frame_index,
                    "frame_timestamp": frame.timestamp,
                    "frame_timestamp_unix": frame_timestamp_unix,
                    "frame_dt": frame_dt,
                    "sent_timestamp": time.time(),
                    "telemetry": telemetry_sample,
                    "encoding": args.encoding,
                    "image_base64": base64.b64encode(image_bytes).decode("ascii"),
                }
                network.send(payload)

            previous_frame_timestamp = frame.timestamp
            frame_index += 1

            now_monotonic = time.monotonic()
            elapsed = now_monotonic - frame.timestamp
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nTransmission interrupted by user.", file=sys.stderr)
    finally:
        telemetry.close()
        camera.stop()
        if network is not None:
            network.close()
        local_recorder.finalize()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Transmitter starting with args: %s", args)
    transmit(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
