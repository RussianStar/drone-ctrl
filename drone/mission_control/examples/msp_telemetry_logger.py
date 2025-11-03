"""Simple console logger for MSP telemetry using :class:`MspCommunicator`.

The script connects to an iNav flight controller over MSPv2, polls attitude,
raw IMU, and rangefinder telemetry, and prints a snapshot to stdout every
``--log-interval`` seconds (default 0.1s).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty
from typing import Any, Dict, Optional, Tuple

try:  # pragma: no cover - optional dependency on Raspberry Pi
    from picamera2 import Picamera2  # type: ignore
    from picamera2.encoders import H264Encoder  # type: ignore
    from picamera2.outputs import FileOutput  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    Picamera2 = None  # type: ignore[assignment]
    H264Encoder = None  # type: ignore[assignment]
    FileOutput = None  # type: ignore[assignment]
    PICAMERA_IMPORT_ERROR = exc
else:
    PICAMERA_IMPORT_ERROR = None


def parse_size(value: str) -> Tuple[int, int]:
    """Parse resolution strings such as '1920x1080'."""

    text = value.lower().replace(" ", "")
    try:
        width_text, height_text = text.split("x", 1)
        width = int(width_text)
        height = int(height_text)
    except ValueError as exc:  # pragma: no cover - guard against invalid input
        raise argparse.ArgumentTypeError(f"Invalid resolution '{value}'. Use WIDTHxHEIGHT.") from exc

    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Resolution must be positive.")
    if width % 2 or height % 2:
        raise argparse.ArgumentTypeError("Resolution must use even dimensions for YUV/H.264.")
    return width, height


def ensure_picamera2() -> None:
    if Picamera2 is None or H264Encoder is None or FileOutput is None:
        message = (
            "Picamera2 is required for hardware-encoded capture.\n"
            "Install it with: sudo apt install -y python3-picamera2 rpicam-apps ffmpeg"
        )
        if PICAMERA_IMPORT_ERROR is not None:
            message += f"\nOriginal import error: {PICAMERA_IMPORT_ERROR}"
        raise SystemExit(message)


def create_session_dir(root: Path, tag: Optional[str]) -> Path:
    """Create a unique session directory using timestamp + optional tag."""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_tag = None
    if tag:
        cleaned = tag.strip().replace(" ", "_")
        safe = "".join(ch for ch in cleaned if ch.isalnum() or ch in ("-", "_"))
        if safe:
            safe_tag = safe

    root = root.expanduser()
    root.mkdir(parents=True, exist_ok=True)

    base_name = f"{timestamp}_{safe_tag}" if safe_tag else timestamp
    session_dir = root / base_name

    counter = 1
    while True:
        try:
            session_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            session_dir = root / f"{base_name}_{counter:02d}"
            counter += 1
            continue
        break

    return session_dir


class CameraSession:
    """Tracks the lifecycle of the Picamera2 recording session."""

    def __init__(
        self,
        picam2: "Picamera2",
        main_output: "FileOutput",
        lores_output: Optional["FileOutput"],
        main_path: Path,
        lores_path: Optional[Path],
        lores_active: bool,
        lores_error: Optional[str],
    ) -> None:
        self._picam2 = picam2
        self._main_output = main_output
        self._lores_output = lores_output
        self.main_path = main_path
        self.lores_path = lores_path
        self.lores_active = lores_active
        self.lores_error = lores_error
        self._running = True

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        try:
            self._picam2.stop_recording()
        except Exception:  # pragma: no cover - defensive cleanup
            pass
        try:
            self._picam2.stop()
        except Exception:  # pragma: no cover - defensive cleanup
            pass
        try:
            self._picam2.close()
        except Exception:  # pragma: no cover - defensive cleanup
            pass

        for output in (self._main_output, self._lores_output):
            if output is None:
                continue
            closer = getattr(output, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # pragma: no cover - defensive cleanup
                    pass


def start_camera_capture(args, session_dir: Path) -> CameraSession:
    """Initialise hardware-encoded capture and return the running session."""

    ensure_picamera2()

    picam2 = Picamera2()
    main_width, main_height = args.main_size
    config_kwargs = {
        "main": {"size": (main_width, main_height), "format": "YUV420"},
        "controls": {"FrameRate": args.fps},
    }

    lores_enabled = not args.disable_lores
    if lores_enabled:
        lores_width, lores_height = args.lores_size
        config_kwargs["lores"] = {"size": (lores_width, lores_height), "format": "YUV420"}

    video_config = picam2.create_video_configuration(**config_kwargs)
    picam2.configure(video_config)

    main_path = session_dir / "video_highres.h264"
    main_output = FileOutput(str(main_path))
    main_encoder = H264Encoder(bitrate=args.main_bitrate)

    lores_path: Optional[Path] = session_dir / "video_lores.h264" if lores_enabled else None
    lores_output: Optional[FileOutput] = None
    lores_active = False
    lores_error: Optional[str] = None

    try:
        picam2.start_recording(main_encoder, main_output, name="main")

        if lores_enabled:
            try:
                lores_encoder = H264Encoder(bitrate=args.lores_bitrate)
                lores_output = FileOutput(str(lores_path))
                start_encoder = getattr(picam2, "start_encoder", None)
                if not callable(start_encoder):
                    raise RuntimeError("Picamera2 build lacks start_encoder() support for lores streams.")
                start_encoder(lores_encoder, lores_output, name="lores")
                lores_active = True
            except Exception as exc:  # pragma: no cover - hardware/driver dependent
                print(
                    f"Warning: Unable to start lores encoder ({exc}); continuing with high-res only.",
                    file=sys.stderr,
                )
                lores_path = None
                lores_output = None
                lores_error = str(exc)

        picam2.start()
    except Exception:
        try:
            picam2.stop_recording()
        except Exception:
            pass
        try:
            picam2.close()
        except Exception:
            pass
        raise

    return CameraSession(
        picam2=picam2,
        main_output=main_output,
        lores_output=lores_output,
        main_path=main_path,
        lores_path=lores_path,
        lores_active=lores_active,
        lores_error=lores_error,
    )

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from drone.mission_control.drivers.fc_inav_msp import (  # type: ignore[import-not-found]
        Attitude,
        MSP_API_VERSION,
        MspCommunicator,
        RawImu,
        STANDARD_POLLED_PROPERTIES,
        TelemetrySample,
        property_with_rate,
    )
else:
    from ..drivers.fc_inav_msp import (
        Attitude,
        MSP_API_VERSION,
        MspCommunicator,
        RawImu,
        STANDARD_POLLED_PROPERTIES,
        TelemetrySample,
        property_with_rate,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Log MSP telemetry while recording hardware-encoded H.264 streams."
    )
    parser.add_argument("--port", default="/dev/serial0", help="Serial port connected to the FC")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate for MSP serial port")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/serveradmin/captures"),
        help="Directory where session folders will be created.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Optional suffix appended to the timestamped session directory.",
    )
    parser.add_argument(
        "--main-size",
        type=parse_size,
        default=parse_size("1920x1080"),
        help="High-resolution stream size (even WIDTHxHEIGHT).",
    )
    parser.add_argument(
        "--lores-size",
        type=parse_size,
        default=parse_size("640x480"),
        help="Low-resolution stream size (even WIDTHxHEIGHT).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target frame rate for both streams.",
    )
    parser.add_argument(
        "--main-bitrate",
        type=int,
        default=8_000_000,
        help="Bitrate (bps) for the high-resolution H.264 stream.",
    )
    parser.add_argument(
        "--lores-bitrate",
        type=int,
        default=2_000_000,
        help="Bitrate (bps) for the low-resolution H.264 stream.",
    )
    parser.add_argument(
        "--disable-lores",
        action="store_true",
        help="Skip the lores encoder and only record the high-resolution stream.",
    )
    parser.add_argument(
        "--camera-warmup",
        type=float,
        default=2.0,
        help="Seconds to wait after starting the camera before logging.",
    )
    parser.add_argument(
        "--poll-rate",
        type=float,
        default=100.0,
        help="Default polling rate in Hz (minimum cadence for all properties)",
    )
    parser.add_argument(
        "--log-interval",
        type=float,
        default=0.1,
        help="How often to print telemetry snapshots (seconds)",
    )
    parser.add_argument(
        "--accel-scale",
        type=float,
        default=512.0,
        help="Accelerometer LSB per g used to convert MSP_RAW_IMU to m/s^2",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional runtime limit in seconds (0 means run until Ctrl+C)",
    )
    return parser


def format_float(value: Optional[float], precision: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def extract_attitude(sample: Optional[TelemetrySample]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not sample:
        return (None, None, None)
    data = sample.data
    if not isinstance(data, Attitude):
        return (None, None, None)
    return (data.roll_deg, data.pitch_deg, data.yaw_deg)


def extract_accel(sample: Optional[TelemetrySample], accel_scale: float) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not sample:
        return (None, None, None)
    data = sample.data
    if not isinstance(data, RawImu):
        return (None, None, None)
    ax, ay, az = data.accel_ms2(accel_scale)
    return (ax, ay, az)


def extract_range(sample: Optional[TelemetrySample]) -> Optional[float]:
    if not sample:
        return None
    data = sample.data
    if isinstance(data, (int, float)):
        return float(data)
    return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    session_dir = create_session_dir(args.output_root, args.tag)
    print(f"Session directory: {session_dir}", file=sys.stderr)

    camera_session: Optional[CameraSession] = None
    telemetry_file = None
    metadata: Dict[str, Any] = {}
    metadata_path: Path = session_dir / "metadata.json"

    try:
        camera_session = start_camera_capture(args, session_dir)
        if camera_session.lores_active:
            print(
                f"Recording high-res to {camera_session.main_path} and lores to {camera_session.lores_path}",
                file=sys.stderr,
            )
        elif args.disable_lores:
            print(f"Recording high-res to {camera_session.main_path}; lores disabled via flag.", file=sys.stderr)
        else:
            print(
                f"Recording high-res to {camera_session.main_path}; lores stream unavailable.",
                file=sys.stderr,
            )

        if args.camera_warmup > 0:
            print(f"Waiting {args.camera_warmup:.1f}s for camera warmup...", file=sys.stderr)
            time.sleep(args.camera_warmup)

        metadata = {
            "created": datetime.now(timezone.utc).isoformat(),
            "session_dir": str(session_dir.resolve()),
            "tag": args.tag,
            "camera": {
                "fps": args.fps,
                "warmup_s": args.camera_warmup,
                "main": {
                    "width": args.main_size[0],
                    "height": args.main_size[1],
                    "bitrate_bps": args.main_bitrate,
                    "path": str(camera_session.main_path),
                },
                "lores": {
                    "requested_width": args.lores_size[0],
                    "requested_height": args.lores_size[1],
                    "bitrate_bps": args.lores_bitrate,
                    "active": camera_session.lores_active,
                    "path": str(camera_session.lores_path) if camera_session.lores_path else None,
                    "error": camera_session.lores_error,
                }
                if not args.disable_lores
                else {
                    "requested_width": args.lores_size[0],
                    "requested_height": args.lores_size[1],
                    "bitrate_bps": args.lores_bitrate,
                    "active": False,
                    "disabled": True,
                },
            },
            "telemetry": {
                "port": args.port,
                "baud": args.baud,
                "poll_rate_hz": args.poll_rate,
                "log_interval_s": args.log_interval,
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        telemetry_path = session_dir / "telemetry.jsonl"
        telemetry_file = telemetry_path.open("a", encoding="utf-8")
        telemetry_file.write(
            json.dumps(
                {
                    "event": "session_start",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "session_dir": str(session_dir.resolve()),
                }
            )
            + "\n"
        )
        telemetry_file.flush()
    except Exception:
        if telemetry_file:
            telemetry_file.close()
        if camera_session:
            camera_session.stop()
        raise

    properties = [
        property_with_rate(STANDARD_POLLED_PROPERTIES["attitude"], args.poll_rate),
        property_with_rate(STANDARD_POLLED_PROPERTIES["raw_imu"], args.poll_rate),
        property_with_rate(STANDARD_POLLED_PROPERTIES["rangefinder"], args.poll_rate),
    ]

    communicator = MspCommunicator(
        port=args.port,
        baudrate=args.baud,
        default_rate_hz=args.poll_rate,
        properties=properties,
    )
    subscriber = communicator.subscribe()

    start_time = time.monotonic()
    deadline = start_time + args.duration if args.duration > 0 else None

    print(f"Starting MSP telemetry logger on {args.port} @ {args.baud} baud", file=sys.stderr)

    handshake_info: Dict[str, Any] = {}
    try:
        api_frame = communicator.client.request(MSP_API_VERSION)
        if api_frame:
            payload = api_frame.payload
            text = payload.hex()
            if len(payload) >= 3:
                major, minor, protocol = payload[0], payload[1], payload[2]
                text = f"{major}.{minor} (protocol {protocol}) raw={payload.hex()}"
                handshake_info["reported_version"] = {"major": major, "minor": minor, "protocol": protocol}
            handshake_info.update(
                {
                    "command": api_frame.command,
                    "version": api_frame.version,
                    "flags": api_frame.flags,
                    "payload_hex": payload.hex(),
                }
            )
            print(
                f"MSP handshake response: cmd={api_frame.command} ver={api_frame.version} "
                f"flags=0x{api_frame.flags:02x} {text}",
                flush=True,
            )
        else:
            handshake_info["error"] = "no_frame"
            print("MSP handshake response: no frame returned", flush=True)
    except Exception as exc:
        handshake_info["error"] = repr(exc)
        print(f"MSP handshake failed: {exc!r}", flush=True)

    metadata["msp_handshake"] = handshake_info
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with communicator:
        try:
            cache: Dict[str, TelemetrySample] = {}
            counts: Dict[str, int] = {}
            next_log = time.monotonic()

            def process_sample(sample: TelemetrySample) -> None:
                cache[sample.name] = sample
                counts[sample.name] = counts.get(sample.name, 0) + 1
                elapsed = sample.timestamp - start_time
                print(
                    f"[MSP RX +{elapsed:6.3f}s] name={sample.name} cmd={sample.command} "
                    f"ver={sample.version} flags=0x{sample.flags:02x} len={len(sample.raw_payload)} "
                    f"payload={sample.raw_payload.hex()}",
                    flush=True,
                )

            def drain_queue() -> None:
                while True:
                    try:
                        sample = subscriber.get_nowait()
                    except Empty:
                        break
                    process_sample(sample)

            warmup_deadline = time.monotonic() + max(2.0, args.log_interval * 5)
            while {"attitude", "raw_imu", "rangefinder"} - cache.keys():
                timeout = max(0.1, min(1.0, args.log_interval))
                try:
                    sample = subscriber.get(timeout=timeout)
                except Empty:
                    if time.monotonic() >= warmup_deadline:
                        print(
                            "Warning: MSP telemetry samples not yet available; continuing anyway.",
                            flush=True,
                        )
                        break
                    continue
                process_sample(sample)
                drain_queue()

            while True:
                remaining = max(0.0, next_log - time.monotonic())
                try:
                    sample = subscriber.get(timeout=remaining)
                except Empty:
                    pass
                else:
                    process_sample(sample)
                    drain_queue()
                    continue

                now = time.monotonic()
                if now < next_log:
                    continue

                drain_queue()
                snapshot = communicator.latest_snapshot()
                cache.update(snapshot)

                now = time.monotonic()
                if deadline and now >= deadline:
                    break

                att_sample = cache.get("attitude")
                imu_sample = cache.get("raw_imu")
                rf_sample = cache.get("rangefinder")

                roll, pitch, yaw = extract_attitude(att_sample)
                ax, ay, az = extract_accel(imu_sample, args.accel_scale)
                height = extract_range(rf_sample)

                print(
                    f"{now - start_time:6.2f}s | "
                    f"attitude roll/pitch/yaw: {format_float(roll, 2)} / {format_float(pitch, 2)} / {format_float(yaw, 2)} deg | "
                    f"accel xyz: {format_float(ax)} / {format_float(ay)} / {format_float(az)} m/s^2 | "
                    f"rangefinder: {format_float(height, 2)} m | "
                    f"samples att/raw_imu/range: {counts.get('attitude', 0)}/"
                    f"{counts.get('raw_imu', 0)}/{counts.get('rangefinder', 0)}"
                )

                if telemetry_file:
                    telemetry_record = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "elapsed_s": now - start_time,
                        "attitude_deg": {"roll": roll, "pitch": pitch, "yaw": yaw},
                        "accel_ms2": {"x": ax, "y": ay, "z": az},
                        "rangefinder_m": height,
                        "sample_counts": {
                            "attitude": counts.get("attitude", 0),
                            "raw_imu": counts.get("raw_imu", 0),
                            "rangefinder": counts.get("rangefinder", 0),
                        },
                    }
                    telemetry_file.write(json.dumps(telemetry_record) + "\n")
                    telemetry_file.flush()

                next_log = now + args.log_interval
        except KeyboardInterrupt:
            print("\nTelemetry logging interrupted by user.", file=sys.stderr)
        finally:
            communicator.unsubscribe(subscriber)

    end_time = datetime.now(timezone.utc)
    if telemetry_file:
        telemetry_file.write(
            json.dumps({"event": "session_end", "timestamp": end_time.isoformat()}) + "\n"
        )
        telemetry_file.close()

    if camera_session:
        camera_session.stop()

    metadata["completed"] = end_time.isoformat()
    metadata["duration_s"] = round(time.monotonic() - start_time, 3)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
