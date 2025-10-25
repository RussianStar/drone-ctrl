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
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

if __package__ is None or __package__ == "":
    # Allow running as a script without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drone.mission_control.drivers.camera import CameraConfig, CameraStream, Frame
from drone.mission_control.drivers.fc_inav_msp import (
    Altitude,
    Attitude,
    MspClient,
    RawImu,
    MspError,
    create_serial_client,
)

try:  # pragma: no cover - optional dependency in some environments
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None

try:  # pragma: no cover - optional dependency
    import numpy as np  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    np = None
    NUMPY_IMPORT_ERROR = exc
else:
    NUMPY_IMPORT_ERROR = None


LOGGER = logging.getLogger("transmitter")


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video transmission") from CV2_IMPORT_ERROR


def ensure_numpy() -> None:
    if np is None:
        raise RuntimeError("numpy is required for rpicam capture support") from NUMPY_IMPORT_ERROR


def cleanup_rpicam_processes() -> None:
    """Terminate lingering rpicam/ffmpeg helpers from previous runs."""

    pkill_path = shutil.which("pkill")
    if pkill_path is None:
        return

    patterns = [
        "rpicam-vid -n -t 0",
        "-f rawvideo -pix_fmt bgr24 pipe:1",
        "-c copy -f mpegts",
    ]

    cleaned = False
    for pattern in patterns:
        try:
            result = subprocess.run(
                [pkill_path, "-f", pattern],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if result.returncode == 0:
                cleaned = True
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.debug("pkill failed for pattern %s: %s", pattern, exc)

    if cleaned:
        LOGGER.info("Cleared existing rpicam/ffmpeg processes before starting capture.")
        time.sleep(0.2)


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
        default="rpicam",
        help="Camera source (rpicam, auto, libcamera, v4l2, index, or path).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Target frame rate for capture and uplink.")
    parser.add_argument(
        "--encoding",
        choices=("jpeg", "png", "h264"),
        default="jpeg",
        help="Image encoding for the uplink payload (h264 streams video over UDP).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality (0-100) when encoding frames.")
    parser.add_argument(
        "--min-jpeg-quality",
        type=int,
        default=40,
        help="Lower bound for adaptive JPEG quality when shrinking UDP payloads.",
    )
    parser.add_argument(
        "--video-host",
        type=str,
        default=None,
        help="Destination host for H264 video stream (defaults to --target-host).",
    )
    parser.add_argument(
        "--video-port",
        type=int,
        default=5000,
        help="Destination UDP port for H264 video stream.",
    )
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
        "--network-downscale-width",
        type=int,
        default=640,
        help="Downscale network stream to this width when UDP payloads exceed the datagram limit (0 to disable).",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=1.0,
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
    """Collect MSP telemetry in a background poller."""

    _GYRO_SCALE = 16.4  # LSB per deg/s
    _IMU_SCALE = 512.0  # LSB per g

    def __init__(self, port: str, baud: int, timeout: float) -> None:
        self._client: Optional[MspClient] = None
        self._timeout = timeout
        self._rangefinder_supported = True
        self._rangefinder_warned = False
        self._poll_interval = 0.01  # 10 ms
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._last_sample: Optional[Dict[str, Any]] = None
        self._last_sample_time: float = 0.0
        self._poll_thread: Optional[threading.Thread] = None

        if not port:
            LOGGER.info("Telemetry disabled (empty MSP port).")
            return
        try:
            LOGGER.info("Opening MSP connection on %s @ %d baud", port, baud)
            self._client = create_serial_client(port, baud, timeout=timeout)
            LOGGER.info("MSP connection established.")
        except Exception as exc:
            LOGGER.warning("MSP connection failed (%s): %s", port, exc)
            self._client = None
            return

        self._poll_thread = threading.Thread(target=self._poll_loop, name="msp-poll", daemon=True)
        self._poll_thread.start()

    def capture(self) -> Dict[str, Any]:
        now = time.time()
        if self._client is None:
            return {"timestamp": now, "status": "unavailable"}

        with self._lock:
            sample = dict(self._last_sample) if self._last_sample is not None else None
            sample_time = self._last_sample_time

        if sample is None:
            return {"timestamp": now, "status": "initialising"}

        sample["captured_at"] = now
        sample["sample_age"] = now - sample_time
        return sample

    def _poll_loop(self) -> None:
        assert self._client is not None
        LOGGER.info("Starting MSP poller at %.0f Hz", 1.0 / self._poll_interval)
        while not self._stop_event.is_set():
            start = time.monotonic()
            try:
                sample = self._read_once()
            except Exception as exc:  # pragma: no cover
                LOGGER.debug("MSP poll loop error: %s", exc)
                sample = {
                    "timestamp": time.time(),
                    "monotonic_timestamp": time.monotonic(),
                    "status": "error",
                    "error": str(exc),
                }

            with self._lock:
                self._last_sample = sample
                self._last_sample_time = sample.get("timestamp", time.time())

            elapsed = time.monotonic() - start
            remaining = self._poll_interval - elapsed
            if remaining > 0:
                self._stop_event.wait(remaining)

    def _read_once(self) -> Dict[str, Any]:
        assert self._client is not None

        timestamp = time.time()
        monotonic_ts = time.monotonic()

        def _try(callable_obj):
            try:
                return callable_obj()
            except Exception as exc:
                LOGGER.debug("MSP read failed: %s", exc)
                return None

        altitude: Optional[Altitude] = _try(self._client.get_altitude)  # type: ignore[arg-type]
        attitude: Optional[Attitude] = _try(self._client.get_attitude)  # type: ignore[arg-type]
        raw_imu: Optional[RawImu] = _try(self._client.get_raw_imu)  # type: ignore[arg-type]
        rangefinder_m = self._rangefinder_distance()

        telemetry: Dict[str, Any] = {
            "timestamp": timestamp,
            "monotonic_timestamp": monotonic_ts,
            "status": "ok" if (altitude or attitude or raw_imu or rangefinder_m is not None) else "no-data",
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

        if rangefinder_m is not None:
            telemetry["height_over_ground_m"] = rangefinder_m
            telemetry["height_source"] = "rangefinder"
        elif altitude:
            telemetry["height_over_ground_m"] = altitude.altitude_m
            telemetry["height_source"] = "altitude"
        else:
            telemetry["height_over_ground_m"] = None
            telemetry["height_source"] = "unknown"

        return telemetry

    def _rangefinder_distance(self) -> Optional[float]:
        if self._client is None or not self._rangefinder_supported:
            return None
        try:
            distance = self._client.get_rangefinder()
        except MspError as exc:
            if not self._rangefinder_warned:
                LOGGER.debug("Rangefinder MSP unsupported: %s", exc)
                self._rangefinder_warned = True
            self._rangefinder_supported = False
            return None
        except Exception as exc:
            if not self._rangefinder_warned:
                LOGGER.debug("Rangefinder read failed: %s", exc)
                self._rangefinder_warned = True
            return None
        return distance

    def close(self) -> None:
        if self._poll_thread is not None:
            self._stop_event.set()
            self._poll_thread.join(timeout=1.0)
            self._poll_thread = None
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


class RpiCameraStream:
    """Capture frames using rpicam-vid piped through ffmpeg when OpenCV cannot access V4L2."""

    def __init__(self, width: int, height: int, fps: float, network_sink: Optional[Tuple[str, int]] = None) -> None:
        ensure_cv2()
        ensure_numpy()
        self._width = width
        self._height = height
        self._fps = fps if fps > 0 else 30.0
        self._frame_bytes = width * height * 3
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stdout = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._network_sink = network_sink

    def start(self) -> None:
        cleanup_rpicam_processes()

        rpicam_path = shutil.which("rpicam-vid") or "/usr/bin/rpicam-vid"
        ffmpeg_path = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        if not Path(str(rpicam_path)).exists():
            raise FileNotFoundError("rpicam-vid not found; install libcamera-apps")
        if not Path(str(ffmpeg_path)).exists():
            raise FileNotFoundError("ffmpeg not found; install ffmpeg package")

        fps_rounded = max(1, int(round(self._fps)))
        base_cmd = (
            f"{rpicam_path} -n -t 0 "
            f"--width {self._width} --height {self._height} --framerate {fps_rounded} "
            "--codec h264 --inline --intra 5 --profile baseline --denoise cdn_off -o - "
        )

        if self._network_sink:
            host, port = self._network_sink
            pipeline = (
                f"{base_cmd}"
                f"| tee >(ffmpeg -loglevel warning -fflags nobuffer -flags low_delay "
                f"-thread_queue_size 2048 -probesize 5000000 -analyzeduration 0 "
                f"-f h264 -i - -c copy -f mpegts "
                f"\"udp://{host}:{port}?pkt_size=1316&reuse=1\") "
                f"| {ffmpeg_path} -loglevel warning -fflags nobuffer -flags low_delay "
                "-thread_queue_size 2048 -probesize 5000000 -analyzeduration 0 -f h264 -i - "
                "-f rawvideo -pix_fmt bgr24 pipe:1"
            )
        else:
            pipeline = (
                f"{base_cmd}"
                f"| {ffmpeg_path} -loglevel warning -fflags nobuffer -flags low_delay "
                "-thread_queue_size 2048 -probesize 5000000 -analyzeduration 0 -f h264 -i - "
                "-f rawvideo -pix_fmt bgr24 pipe:1"
            )
        LOGGER.info("Starting rpicam-vid pipeline")
        LOGGER.debug("rpicam pipeline command: %s", pipeline)
        self._proc = subprocess.Popen(
            ["/bin/bash", "-lc", pipeline],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self._proc.stdout is not None
        self._stdout = self._proc.stdout

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                daemon=True,
            )
            self._stderr_thread.start()

        time.sleep(0.1)
        if self._proc.poll() is not None:
            raise RuntimeError("rpicam-vid pipeline exited immediately; check camera availability")

    def _drain_stderr(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        stream = self._proc.stderr
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                log_func = LOGGER.error if "error" in line.lower() else LOGGER.info
                log_func("[rpicam] %s", line)
        finally:
            stream.close()

    def read(self) -> Optional[Frame]:
        if self._stdout is None:
            return None
        raw = self._read_exact(self._frame_bytes)
        if raw is None:
            return None
        image = np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 3))
        return Frame(image=image.copy(), timestamp=time.monotonic())

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        finally:
            self._proc = None
            self._stdout = None

    def _read_exact(self, size: int) -> Optional[bytes]:
        if self._stdout is None:
            return None
        buffer = bytearray(size)
        view = memoryview(buffer)
        offset = 0
        while offset < size:
            chunk = self._stdout.read(size - offset)
            if not chunk:
                if self._proc is not None and self._proc.poll() is not None:
                    stderr_excerpt = " | ".join(self._stderr_tail) if self._stderr_tail else "no stderr output"
                    raise RuntimeError(
                        f"rpicam pipeline exited with code {self._proc.returncode}; {stderr_excerpt}"
                    )
                return None
            view[offset : offset + len(chunk)] = chunk
            offset += len(chunk)
        return bytes(buffer)


def start_camera_stream(
    camera_arg: str,
    width: int,
    height: int,
    fps: float,
    *,
    h264_sink: Optional[Tuple[str, int]] = None,
) -> tuple[object, Dict[str, Any]]:
    """Determine the best available capture backend for the current host."""

    ensure_cv2()

    camera_arg = (camera_arg or "rpicam").strip()
    token_lower = camera_arg.lower()
    errors: list[str] = []
    tried_rpicam = False

    def try_rpicam(label: str) -> tuple[object, Dict[str, Any]]:
        nonlocal tried_rpicam
        tried_rpicam = True
        rpi_camera = RpiCameraStream(width, height, fps, network_sink=h264_sink)
        rpi_camera.start()
        meta = {
            "mode": "rpicam_ffmpeg",
            "label": label,
            "width": width,
            "height": height,
            "fps": fps,
        }
        if h264_sink:
            meta["network_sink"] = {
                "host": h264_sink[0],
                "port": h264_sink[1],
                "protocol": "udp",
            }
        LOGGER.info("Camera started using %s", label)
        return rpi_camera, meta

    def try_opencv(label: str, config: CameraConfig, base_meta: Dict[str, Any]) -> tuple[CameraStream, Dict[str, Any]]:
        camera = CameraStream(config)
        camera.start()
        meta = dict(base_meta)
        meta["label"] = label
        meta.setdefault("mode", "opencv")
        if config.gstreamer_pipeline:
            meta.setdefault("pipeline", config.gstreamer_pipeline)
        if config.backend is not None:
            meta.setdefault("backend", "gstreamer")
        LOGGER.info("Camera started using %s", label)
        return camera, meta

    gstreamer_backend = getattr(cv2, "CAP_GSTREAMER", None)
    pipeline_config: Optional[CameraConfig] = None
    pipeline_meta: Dict[str, Any] = {}
    if gstreamer_backend is not None:
        pipeline_string = build_libcamera_pipeline(width, height, fps)
        pipeline_config = CameraConfig(
            gstreamer_pipeline=pipeline_string,
            backend=gstreamer_backend,
            resolution=(width, height),
        )
        pipeline_meta = {"mode": "libcamera_pipeline", "pipeline": pipeline_string, "backend": "gstreamer"}
    else:
        LOGGER.debug("OpenCV built without GStreamer backend; libcamera pipeline unavailable.")

    def handle_error(label: str, exc: Exception) -> None:
        message = f"{label}: {exc}"
        errors.append(message)
        LOGGER.warning("Camera start failed using %s: %s", label, exc)

    # Preferred order for AUTO/rpicam hosts: rpicam pipeline → libcamera (OpenCV) → V4L2.
    if token_lower in {"rpicam", "auto"}:
        try:
            return try_rpicam("rpicam pipeline")
        except Exception as exc:
            handle_error("rpicam pipeline", exc)
            if token_lower == "rpicam":
                raise RuntimeError("Failed to open camera. Attempts: " + " | ".join(errors)) from exc

    if token_lower in {"auto", "libcamera"} and pipeline_config is not None:
        try:
            return try_opencv("libcamera pipeline", pipeline_config, pipeline_meta)
        except Exception as exc:
            handle_error("libcamera pipeline", exc)

    if token_lower in {"auto", "v4l2"}:
        try:
            config = CameraConfig(source=0, resolution=(width, height))
            return try_opencv("v4l2 index 0", config, {"mode": "device", "source": 0})
        except Exception as exc:
            handle_error("v4l2 index 0", exc)

    # Explicit index/path (e.g. "--camera 0" or "/dev/video2").
    if token_lower not in {"auto", "rpicam", "libcamera", "v4l2"}:
        try:
            source: int | str = int(camera_arg)
        except ValueError:
            source = camera_arg
        try:
            config = CameraConfig(source=source, resolution=(width, height))
            return try_opencv(f"camera source {source}", config, {"mode": "device", "source": source})
        except Exception as exc:
            handle_error(f"camera source {source}", exc)

    if not tried_rpicam:
        try:
            return try_rpicam("rpicam fallback pipeline")
        except Exception as exc:
            handle_error("rpicam fallback pipeline", exc)

    if errors:
        raise RuntimeError("Failed to open camera. Attempts: " + " | ".join(errors))
    raise RuntimeError("Failed to open camera; no attempts were possible.")


def run(args: argparse.Namespace) -> None:
    ensure_cv2()

    session_id = args.session_id or uuid.uuid4().hex
    session_slug = session_id[:8] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    width, height = args.width, args.height
    fps = args.fps if args.fps > 0 else 30.0
    frame_period = 1.0 / fps if fps > 0 else 0.0
    video_host = args.video_host or args.target_host
    h264_sink: Optional[Tuple[str, int]] = None
    if args.encoding == "h264":
        if args.no_stream:
            LOGGER.info("H264 video streaming disabled (--no-stream supplied).")
        elif args.protocol != "udp":
            LOGGER.warning(
                "H264 video streaming currently supports UDP only; disabling network video (protocol=%s).",
                args.protocol,
            )
        else:
            h264_sink = (video_host, args.video_port)
    min_jpeg_quality = max(5, min(args.min_jpeg_quality, args.jpeg_quality))
    network_downscale_width = max(0, args.network_downscale_width) if args.encoding != "h264" else 0

    telemetry = TelemetrySampler(args.msp_port, args.msp_baud, args.msp_timeout)
    try:
        camera, camera_meta = start_camera_stream(args.camera, width, height, fps, h264_sink=h264_sink)
    except Exception:
        telemetry.close()
        raise

    if h264_sink and camera_meta.get("mode") != "rpicam_ffmpeg":
        LOGGER.warning(
            "H264 network streaming requested but camera backend '%s' does not support the rpicam pipeline. "
            "Disabling H264 network stream.",
            camera_meta.get("mode"),
        )
        h264_sink = None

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
    metadata["video_stream"] = {
        "enabled": bool(h264_sink),
        "host": video_host if h264_sink else None,
        "port": args.video_port if h264_sink else None,
        "protocol": "udp" if h264_sink else None,
        "encoding": "h264" if h264_sink else None,
    }
    metadata["telemetry_stream"] = {
        "enabled": not args.no_stream,
        "host": None if args.no_stream else args.target_host,
        "port": None if args.no_stream else args.target_port,
        "protocol": None if args.no_stream else args.protocol,
        "payload_encoding": "json_h264" if args.encoding == "h264" else args.encoding,
    }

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
    current_network_quality = args.jpeg_quality
    current_network_resize: Optional[Tuple[int, int]] = None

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
                if args.encoding == "h264":
                    payload = {
                        "type": "frame",
                        "session_id": session_id,
                        "frame_index": frame_index,
                        "frame_timestamp": frame_timestamp,
                        "frame_timestamp_unix": frame_unix,
                        "frame_dt": frame_dt,
                        "sent_timestamp": time.time(),
                        "telemetry": telemetry_sample,
                        "encoding": args.encoding,
                        "video_stream": {
                            "host": video_host if h264_sink else None,
                            "port": args.video_port if h264_sink else None,
                            "protocol": "udp" if h264_sink else None,
                        },
                    }
                    try:
                        network_client.send(payload)
                    except Exception as exc:
                        LOGGER.error("Failed to send telemetry frame %d: %s", frame_index, exc)
                else:
                    network_image = frame.image
                    if current_network_resize is not None:
                        network_image = cv2.resize(
                            frame.image,
                            current_network_resize,
                            interpolation=cv2.INTER_AREA,
                        )

                    attempt_quality = current_network_quality
                    while True:
                        encoded_frame = encode_frame(network_image, args.encoding, attempt_quality)
                        image_base64 = base64.b64encode(encoded_frame).decode("ascii")
                        payload = {
                            "type": "frame",
                            "session_id": session_id,
                            "frame_index": frame_index,
                            "frame_timestamp": frame_timestamp,
                            "frame_timestamp_unix": frame_unix,
                            "frame_dt": frame_dt,
                            "sent_timestamp": time.time(),
                            "telemetry": telemetry_sample,
                            "encoding": args.encoding,
                            "image_base64": image_base64,
                            "network": {
                                "quality": attempt_quality if args.encoding == "jpeg" else None,
                                "resolution": {
                                    "width": network_image.shape[1],
                                    "height": network_image.shape[0],
                                },
                            },
                        }

                        try:
                            network_client.send(payload)
                            if attempt_quality != current_network_quality:
                                LOGGER.info(
                                    "Adjusted network JPEG quality to %d (previous %d)",
                                    attempt_quality,
                                    current_network_quality,
                                )
                                current_network_quality = attempt_quality
                            break
                        except RuntimeError as exc:
                            message = str(exc).lower()
                            if args.protocol == "udp" and "payload too large" in message:
                                if args.encoding == "jpeg" and attempt_quality > min_jpeg_quality:
                                    next_quality = max(min_jpeg_quality, attempt_quality - 10)
                                    if next_quality != attempt_quality:
                                        LOGGER.warning(
                                            "Frame %d UDP payload too large (%d bytes); reducing JPEG quality %d -> %d",
                                            frame_index,
                                            len(encoded_frame),
                                            attempt_quality,
                                            next_quality,
                                        )
                                        attempt_quality = next_quality
                                        continue
                                if (
                                    network_downscale_width > 0
                                    and current_network_resize is None
                                    and frame.image.shape[1] > network_downscale_width
                                ):
                                    new_w = network_downscale_width
                                    new_h = max(1, int(frame.image.shape[0] * new_w / frame.image.shape[1]))
                                    current_network_resize = (new_w, new_h)
                                    network_image = cv2.resize(
                                        frame.image,
                                        current_network_resize,
                                        interpolation=cv2.INTER_AREA,
                                    )
                                    attempt_quality = args.jpeg_quality
                                    LOGGER.warning(
                                        "Downscaling network stream to %dx%d to stay within UDP payload limits",
                                        new_w,
                                        new_h,
                                    )
                                    continue
                            LOGGER.error("Failed to send frame %d: %s", frame_index, exc)
                            break
                        except Exception as exc:
                            LOGGER.error("Failed to send frame %d: %s", frame_index, exc)
                            break

            frame_index += 1
            previous_timestamp = frame_timestamp

            now = time.monotonic()
            if args.status_interval > 0 and (now - last_status_log) >= args.status_interval:
                status = telemetry_sample.get("status")
                altitude_value = telemetry_sample.get("altitude_m")
                height_agl = telemetry_sample.get("height_over_ground_m")
                climb_rate = telemetry_sample.get("vertical_speed_ms")
                attitude = telemetry_sample.get("attitude_deg") or {}
                sample_age = telemetry_sample.get("sample_age")

                def _float_or_nan(value) -> float:
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        return float("nan")

                LOGGER.info(
                    "frames=%d status=%s age=%.3fs alt=%.2fm hagl=%.2fm climb=%.2fm/s roll=%.1f° pitch=%.1f° yaw=%.1f°",
                    frame_index,
                    status,
                    _float_or_nan(sample_age),
                    _float_or_nan(altitude_value),
                    _float_or_nan(height_agl),
                    _float_or_nan(climb_rate),
                    _float_or_nan(attitude.get("roll")),
                    _float_or_nan(attitude.get("pitch")),
                    _float_or_nan(attitude.get("yaw")),
                )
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
