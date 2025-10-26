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
import json
import logging
import os
import shlex
import shutil
import signal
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
    parser.add_argument("--target-host", default="192.168.178.31", help="Ground station host.")
    parser.add_argument("--target-port", type=int, default=5005, help="Ground station port.")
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
    parser.add_argument("--width", type=int, default=640, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=480, help="Camera frame height.")
    parser.add_argument("--fps", type=float, default=60.0, help="Target frame rate for capture and uplink.")
    parser.add_argument(
        "--rotation",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Rotate camera output clockwise by the specified angle (degrees). "
        "Note: 90/270 require a transpose transform that current libcamera builds may not support.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Persist the H264 video locally (default: disabled, rely on ground station recording).",
    )
    parser.add_argument("--encoding", choices=("h264",), default="h264", help="Video encoding (fixed to h264).")
    parser.add_argument(
        "--video-host",
        type=str,
        default=None,
        help="Destination host for H264 video stream (defaults to --target-host).",
    )
    parser.add_argument(
        "--video-port",
        type=int,
        default=5005,
        help="Destination UDP port for H264 video stream.",
    )
    parser.add_argument("--msp-port", type=str, default="/dev/serial0", help="Serial port exposing MSP telemetry.")
    parser.add_argument("--msp-baud", type=int, default=115200, help="Baud rate for the MSP serial connection.")
    parser.add_argument("--msp-timeout", type=float, default=0.1, help="Serial read timeout in seconds.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/serveradmin/captures"),
        help="Directory for local video + telemetry captures.",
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


def build_libcamera_pipeline(width: int, height: int, fps: float) -> str:
    fps_value = max(1, int(round(fps))) if fps > 0 else 30
    return (
        f"libcamerasrc ! video/x-raw,width={width},height={height},"
        f"framerate={fps_value}/1,format=RGB ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink"
    )


class TelemetrySampler:
    """Collect MSP telemetry synchronously using the working MSP probe."""

    _GYRO_SCALE = 16.4  # LSB per deg/s
    _IMU_SCALE = 512.0  # LSB per g

    def __init__(self, port: str, baud: int, timeout: float) -> None:
        self._client: Optional[MspClient] = None
        self._rangefinder_supported = True
        self._rangefinder_warned = False
        self._last_sample: Optional[Dict[str, Any]] = None
        self._last_sample_time: float = 0.0
        self._min_interval = 0.1  # seconds between fresh MSP polls
        self._next_error_log: float = 0.0

        if not port:
            LOGGER.info("Telemetry disabled (empty MSP port).")
            return
        try:
            timeout = max(timeout, 0.1)  # Match behaviour of transmitter/transmit_test.py
            LOGGER.info("Opening MSP connection on %s @ %d baud", port, baud)
            self._client = create_serial_client(port, baud, timeout=timeout)
            LOGGER.info("MSP connection established.")
        except Exception as exc:
            LOGGER.warning("MSP connection failed (%s): %s", port, exc)
            self._client = None

    def capture(self) -> Dict[str, Any]:
        now = time.time()
        monotonic_now = time.monotonic()

        if self._client is None:
            return {
                "timestamp": now,
                "monotonic_timestamp": monotonic_now,
                "status": "unavailable",
                "captured_at": now,
                "sample_age": 0.0,
            }

        fresh_sample: Optional[Dict[str, Any]] = None
        if self._last_sample is None or (monotonic_now - self._last_sample["monotonic_timestamp"]) >= self._min_interval:
            fresh_sample = self._fetch_once()
            self._last_sample = fresh_sample
            self._last_sample_time = fresh_sample["timestamp"]

        base = dict(self._last_sample if fresh_sample is None else fresh_sample)
        base["captured_at"] = now
        base["sample_age"] = max(0.0, now - self._last_sample_time)
        return base

    def _rangefinder_distance(self) -> Optional[float]:
        if self._client is None or not self._rangefinder_supported:
            return None
        try:
            return self._client.get_rangefinder()
        except MspError as exc:
            if not self._rangefinder_warned:
                LOGGER.debug("Rangefinder MSP unsupported: %s", exc)
                self._rangefinder_warned = True
            self._rangefinder_supported = False
        except Exception as exc:
            if not self._rangefinder_warned:
                LOGGER.debug("Rangefinder read failed: %s", exc)
                self._rangefinder_warned = True
        return None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                LOGGER.debug("Error while closing MSP client: %s", exc)
            finally:
                self._client = None

    def _fetch_once(self) -> Dict[str, Any]:
        assert self._client is not None

        timestamp = time.time()
        monotonic_timestamp = time.monotonic()
        sample: Dict[str, Any] = {
            "timestamp": timestamp,
            "monotonic_timestamp": monotonic_timestamp,
            "status": "ok",
        }
        errors: list[str] = []

        try:
            altitude = self._client.get_altitude()
        except MspError as exc:
            altitude = None
            errors.append(f"altitude: {exc}")
        except Exception as exc:  # pragma: no cover - defensive
            altitude = None
            errors.append(f"altitude: {exc}")
        if altitude is not None:
            sample["altitude_m"] = altitude.altitude_m
            sample["vertical_speed_ms"] = altitude.vertical_speed_ms

        try:
            attitude = self._client.get_attitude()
        except MspError as exc:
            attitude = None
            errors.append(f"attitude: {exc}")
        except Exception as exc:  # pragma: no cover - defensive
            attitude = None
            errors.append(f"attitude: {exc}")
        if attitude is not None:
            sample["attitude_deg"] = {
                "roll": attitude.roll_deg,
                "pitch": attitude.pitch_deg,
                "yaw": attitude.yaw_deg,
            }

        rangefinder_m = self._rangefinder_distance()
        if rangefinder_m is not None:
            sample["height_over_ground_m"] = rangefinder_m
            sample["height_source"] = "rangefinder"
        elif altitude is not None:
            sample["height_over_ground_m"] = altitude.altitude_m
            sample["height_source"] = "altitude"
        else:
            sample["height_over_ground_m"] = None
            sample["height_source"] = "unknown"

        if errors:
            sample["errors"] = errors
            sample["status"] = "partial"
            now = time.time()
            if now >= self._next_error_log:
                LOGGER.warning("MSP sample errors: %s", ", ".join(errors))
                self._next_error_log = now + 2.0
        elif not (
            "altitude_m" in sample or "attitude_deg" in sample or rangefinder_m is not None
        ):
            sample["status"] = "no-data"

        return sample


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
    """Persist telemetry locally and keep track of the recorded video artifact."""

    def __init__(self, root: Path, session_slug: str, video_filename: Optional[str] = "video.ts") -> None:
        root = root.expanduser()
        root.mkdir(parents=True, exist_ok=True)

        session_dir = root / session_slug
        suffix = 0
        while session_dir.exists():
            suffix += 1
            session_dir = root / f"{session_slug}_{suffix}"
        session_dir.mkdir(parents=True, exist_ok=True)

        self.session_dir = session_dir
        self.video_path = session_dir / video_filename if video_filename else None
        self.telemetry_path = session_dir / "telemetry.jsonl"
        self._telemetry_file = self.telemetry_path.open("w", encoding="utf-8")
        self._samples = 0
        self._closed = False

    def record(self, telemetry_entry: Dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("Recorder already closed")
        self._telemetry_file.write(json.dumps(telemetry_entry) + "\n")
        self._telemetry_file.flush()
        self._samples += 1

    def close(self) -> None:
        if not self._closed:
            self._telemetry_file.flush()
            self._telemetry_file.close()
            self._closed = True

    def finalize(self) -> Dict[str, Any]:
        metadata = {
            "samples": self._samples,
            "video_path": self.video_path.name if self.video_path else None,
            "telemetry_path": self.telemetry_path.name,
            "session_dir": str(self.session_dir),
        }
        self.close()
        (self.session_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata


class VideoStreamer:
    """Mirror scripts/run_rpicam_stream.sh while also archiving H264 locally."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        local_path: Optional[Path],
        *,
        network_sink: Optional[Tuple[str, int]] = None,
        rotation: int = 0,
    ) -> None:
        self._width = width
        self._height = height
        self._fps = fps if fps > 0 else 30.0
        self._local_path = local_path
        self._network_sink = network_sink
        self._rotation = rotation
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._pgid: Optional[int] = None

    def start(self) -> None:
        cleanup_rpicam_processes()

        if self._local_path is None and self._network_sink is None:
            raise RuntimeError("VideoStreamer requires at least one output (local recording or network stream).")

        rpicam_path = shutil.which("rpicam-vid") or "/usr/bin/rpicam-vid"
        ffmpeg_path = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        if not Path(str(rpicam_path)).exists():
            raise FileNotFoundError("rpicam-vid not found; install libcamera-apps")
        if not Path(str(ffmpeg_path)).exists():
            raise FileNotFoundError("ffmpeg not found; install ffmpeg package")

        if self._local_path is not None:
            self._local_path.parent.mkdir(parents=True, exist_ok=True)

        fps_rounded = max(1, int(round(self._fps)))
        base_cmd = (
            f"stdbuf -oL -eL {rpicam_path} -n -t 0 "
            f"--width {self._width} --height {self._height} --framerate {fps_rounded} "
            f"--codec h264 --inline --intra 5 --profile baseline --rotation {self._rotation} "
            "--denoise cdn_off -o - "
        )

        ffmpeg_prefix = (
            f"stdbuf -oL -eL {ffmpeg_path} -re -fflags nobuffer -flags low_delay "
            "-thread_queue_size 512 -f h264 -i - -c copy -f mpegts "
        )

        local_cmd: Optional[str] = None
        if self._local_path is not None:
            local_cmd = f"{ffmpeg_prefix}{shlex.quote(str(self._local_path))}"
        network_cmd: Optional[str] = None
        if self._network_sink:
            host, port = self._network_sink
            network_cmd = f'{ffmpeg_prefix}"udp://{host}:{port}?pkt_size=1316&reuse=1"'

        if local_cmd and network_cmd:
            pipeline = f"{base_cmd}| tee >({local_cmd}) >({network_cmd}) > /dev/null"
        elif local_cmd:
            pipeline = f"{base_cmd}| {local_cmd}"
        elif network_cmd:
            pipeline = f"{base_cmd}| {network_cmd}"
        else:
            raise RuntimeError("No video outputs configured for pipeline.")

        LOGGER.info("Starting H264 pipeline: %s", pipeline)
        self._proc = subprocess.Popen(
            ["/bin/bash", "-lc", pipeline],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            preexec_fn=os.setsid,
        )
        try:
            self._pgid = os.getpgid(self._proc.pid)
        except Exception:
            self._pgid = None

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
            self._stderr_thread.start()

        time.sleep(0.2)
        if self._proc.poll() is not None:
            raise RuntimeError(self._format_exit_message("video pipeline exited immediately"))

    def ensure_running(self) -> None:
        if self._proc is None:
            raise RuntimeError("Video pipeline not started")
        if self._proc.poll() is not None:
            raise RuntimeError(self._format_exit_message("video pipeline stopped unexpectedly"))

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                if self._pgid is not None:
                    try:
                        os.killpg(self._pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    self._proc.terminate()
                try:
                    self._proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if self._pgid is not None:
                        try:
                            os.killpg(self._pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    self._proc.kill()
                    try:
                        self._proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
                self._stderr_thread = None
            self._proc = None
            self._pgid = None
            cleanup_rpicam_processes()

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        stream = self._proc.stderr
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                LOGGER.info("[video] %s", line)
        finally:
            stream.close()

    def _format_exit_message(self, prefix: str) -> str:
        tail = " | ".join(self._stderr_tail) if self._stderr_tail else "no stderr output"
        return f"{prefix}: {tail}"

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
            f"stdbuf -oL -eL {rpicam_path} -n -t 0 "
            f"--width {self._width} --height {self._height} --framerate {fps_rounded} "
            "--codec h264 --inline --intra 5 --profile baseline --denoise cdn_off -o - "
        )

        if self._network_sink:
            host, port = self._network_sink
            pipeline = (
                f"{base_cmd}"
                f"| tee >(stdbuf -oL -eL {ffmpeg_path} -loglevel warning -re -fflags nobuffer -flags low_delay "
                f"-thread_queue_size 2048 -f h264 -i - -c copy -f mpegts "
                f"\"udp://{host}:{port}?pkt_size=1316&reuse=1\") "
                f"| stdbuf -oL -eL {ffmpeg_path} -loglevel warning -fflags nobuffer -flags low_delay "
                "-thread_queue_size 2048 -probesize 5000000 -analyzeduration 0 -f h264 -i - "
                "-f rawvideo -pix_fmt bgr24 pipe:1"
            )
        else:
            pipeline = (
                f"{base_cmd}"
                f"| stdbuf -oL -eL {ffmpeg_path} -loglevel warning -fflags nobuffer -flags low_delay "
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
    if args.encoding != "h264":
        raise RuntimeError("Only --encoding h264 is supported; this matches scripts/run_rpicam_stream.sh behaviour.")

    session_id = args.session_id or uuid.uuid4().hex
    session_slug = session_id[:8] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    width, height = args.width, args.height
    fps = args.fps if args.fps > 0 else 30.0
    sample_interval = max(0.05, min(0.1, 1.0 / max(fps, 1.0)))
    video_host = args.video_host or args.target_host

    if args.rotation in (90, 270):
        raise RuntimeError(
            "rpicam-vid/libcamera on this platform does not support 90°/270° rotation (transpose). "
            "Rotate on the ground station instead (e.g. ffmpeg -vf transpose=1) or use 0/180."
        )

    telemetry = TelemetrySampler(args.msp_port, args.msp_baud, args.msp_timeout)
    recorder = LocalRecorder(
        args.output_dir,
        session_slug,
        video_filename="video.ts" if args.save_video else None,
    )
    local_video_path = recorder.video_path if args.save_video else None

    udp_sink: Optional[Tuple[str, int]] = None
    if not args.no_stream:
        if args.protocol != "udp":
            raise RuntimeError("H264 streaming currently supports UDP only.")
        udp_sink = (video_host, args.video_port)

    if local_video_path is None and udp_sink is None:
        telemetry.close()
        recorder.close()
        raise RuntimeError(
            "Video pipeline requires at least one output. Enable --save-video or disable --no-stream."
        )

    streamer = VideoStreamer(
        width,
        height,
        fps,
        local_video_path,
        network_sink=udp_sink,
        rotation=args.rotation,
    )
    try:
        streamer.start()
    except Exception:
        streamer.stop()
        telemetry.close()
        recorder.close()
        raise

    metadata = {
        "session_id": session_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "resolution": {"width": width, "height": height},
        "fps": fps,
        "encoding": "h264",
        "msp_port": args.msp_port,
        "protocol": None if args.no_stream else args.protocol,
        "target_host": None if args.no_stream else args.target_host,
        "target_port": None if args.no_stream else args.target_port,
        "session_dir": str(recorder.session_dir),
        "artifacts": {
            "video": recorder.video_path.name if recorder.video_path else None,
            "telemetry": recorder.telemetry_path.name,
        },
        "local_video": {
            "enabled": bool(recorder.video_path),
            "path": recorder.video_path.name if recorder.video_path else None,
        },
        "video_stream": {
            "enabled": udp_sink is not None,
            "host": video_host if udp_sink else None,
            "port": args.video_port if udp_sink else None,
            "protocol": "udp" if udp_sink else None,
            "encoding": "h264",
        },
        "telemetry_stream": {
            "enabled": not args.no_stream,
            "host": None if args.no_stream else args.target_host,
            "port": None if args.no_stream else args.target_port,
            "protocol": None if args.no_stream else args.protocol,
            "payload_encoding": "json",
        },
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
            LOGGER.error("Failed to initialise telemetry uplink: %s", exc)
            network_client = None

    LOGGER.info("Transmitter running. Session %s stored at %s", session_id, recorder.session_dir)

    start_monotonic = time.monotonic()
    last_status_log = start_monotonic
    next_sample = start_monotonic

    try:
        while True:
            now = time.monotonic()
            if args.max_duration > 0 and (now - start_monotonic) >= args.max_duration:
                LOGGER.info("Max duration reached, stopping transmission.")
                break

            streamer.ensure_running()

            if now < next_sample:
                time.sleep(min(0.05, next_sample - now))
                continue
            next_sample += sample_interval

            telemetry_sample = telemetry.capture()
            payload = {
                "type": "telemetry",
                "session_id": session_id,
                "timestamp": telemetry_sample.get("timestamp", time.time()),
                "monotonic_timestamp": telemetry_sample.get("monotonic_timestamp", time.monotonic()),
                "sent_timestamp": time.time(),
                "telemetry": telemetry_sample,
            }
            recorder.record(payload)

            if network_client is not None:
                try:
                    network_client.send(payload)
                except Exception as exc:
                    LOGGER.error("Failed to send telemetry sample: %s", exc)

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
                    "status=%s age=%.3fs alt=%.2fm hagl=%.2fm climb=%.2fm/s roll=%.1f° pitch=%.1f° yaw=%.1f°",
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

    except KeyboardInterrupt:
        LOGGER.info("Transmission interrupted by user.")
    finally:
        try:
            telemetry.close()
        except Exception:
            pass
        streamer.stop()
        if network_client is not None:
            network_client.close()
        metadata.update(recorder.finalize())
        LOGGER.info(
            "Session complete. Stored %d telemetry samples at %s",
            metadata["samples"],
            metadata["session_dir"],
        )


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
