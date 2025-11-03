#!/usr/bin/env python3
"""Capture a hardware-encoded high-res stream plus a lores still on Raspberry Pi.

This helper configures Picamera2 to push H.264 via the Raspberry Pi VideoCore
encoder while simultaneously capturing a lower-resolution preview image from the
secondary stream. It is intended to run on a Pi Zero 2 W to validate that the
hardware video pipeline is operating as expected.
"""

from __future__ import annotations

import argparse
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Tuple

try:  # pragma: no cover - optional dependency on Raspberry Pi
    from picamera2 import Picamera2  # type: ignore
    from picamera2.encoders import H264Encoder  # type: ignore
    from picamera2.outputs import FileOutput  # type: ignore
    try:
        from picamera2.outputs import FfmpegOutput  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        FfmpegOutput = None  # type: ignore[assignment]
except Exception as exc:  # pragma: no cover - optional dependency
    Picamera2 = None  # type: ignore[assignment]
    H264Encoder = None  # type: ignore[assignment]
    FileOutput = None  # type: ignore[assignment]
    FfmpegOutput = None  # type: ignore[assignment]
    PICAMERA_IMPORT_ERROR = exc
else:
    PICAMERA_IMPORT_ERROR = None

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None


def parse_size(value: str) -> Tuple[int, int]:
    try:
        width_str, height_str = value.lower().split("x", 1)
        width = int(width_str)
        height = int(height_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid resolution '{value}'. Use WIDTHxHEIGHT.") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Resolution must be positive.")
    if width % 2 or height % 2:
        raise argparse.ArgumentTypeError("Resolution must use even values for YUV420/H.264.")
    return width, height


def ensure_picamera2() -> None:
    if Picamera2 is None or H264Encoder is None or FileOutput is None:
        message = (
            "Picamera2 is required. Install it with 'sudo apt install -y python3-picamera2 rpicam-apps'."
        )
        if PICAMERA_IMPORT_ERROR is not None:
            message += f"\nOriginal import error: {PICAMERA_IMPORT_ERROR}"
        raise SystemExit(message)


def ensure_cv2() -> None:
    if cv2 is None:
        message = (
            "OpenCV is required to write the lores preview. Install it with 'sudo apt install -y python3-opencv'."
        )
        if CV2_IMPORT_ERROR is not None:
            message += f"\nOriginal import error: {CV2_IMPORT_ERROR}"
        raise SystemExit(message)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use the Raspberry Pi hardware encoder to stream high-res H.264 video while saving a lores still."
    )
    parser.add_argument(
        "--main-size",
        type=parse_size,
        default=parse_size("1920x1080"),
        help="High-resolution stream size (even WIDTHxHEIGHT). Default: 1920x1080.",
    )
    parser.add_argument(
        "--lores-size",
        type=parse_size,
        default=parse_size("640x480"),
        help="Low-resolution preview size. Default: 640x480.",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Target frame rate for the encoder. Default: 30.0.")
    parser.add_argument("--bitrate", type=int, default=6_000_000, help="Target H.264 bitrate in bits per second.")
    parser.add_argument(
        "--warmup",
        type=float,
        default=2.0,
        help="Seconds to let the camera settle before grabbing the lores still. Default: 2.0.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Recording duration in seconds (0 keeps running until interrupted). Default: 60.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="highres_stream.h264",
        help="Destination for the high-res H.264 elementary stream (use '-' for stdout).",
    )
    parser.add_argument(
        "--lores-path",
        type=Path,
        default=Path("lores_preview.jpg"),
        help="Path for the lores JPEG snapshot. Default: lores_preview.jpg.",
    )
    parser.add_argument(
        "--udp-host",
        type=str,
        default=None,
        help="Optional host to forward the stream to via ffmpeg/UDP (requires ffmpeg).",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=5000,
        help="UDP port for streaming when --udp-host is set. Default: 5000.",
    )
    return parser


def create_output(args: argparse.Namespace):
    if args.udp_host:
        if FfmpegOutput is None:
            raise SystemExit("Picamera2's FfmpegOutput helper is unavailable; update Picamera2 to stream over UDP.")
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg is required for UDP streaming. Install it with 'sudo apt install -y ffmpeg'.")
        destination = f"udp://{args.udp_host}:{args.udp_port}?pkt_size=1316"
        command = [
            "ffmpeg",
            "-re",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-c",
            "copy",
            "-f",
            "mpegts",
            destination,
        ]
        return FfmpegOutput(command)  # type: ignore[call-arg]

    output_path = args.output
    if output_path == "-":
        return FileOutput(sys.stdout.buffer)
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    return FileOutput(str(target))


def capture_lores_preview(picam2: "Picamera2", destination: Path) -> Path:
    ensure_cv2()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = picam2.capture_array("lores")
    if frame.ndim == 2:
        preview_bgr = cv2.cvtColor(frame, cv2.COLOR_YUV420p2BGR)
    elif frame.shape[-1] == 4:
        preview_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    elif frame.shape[-1] == 3:
        preview_bgr = frame
    else:
        raise RuntimeError(f"Unsupported lores frame shape: {frame.shape!r}")
    if not cv2.imwrite(str(destination), preview_bgr):
        raise RuntimeError(f"Failed to write lores preview to {destination}")
    return destination


def run_capture(args: argparse.Namespace) -> int:
    ensure_picamera2()

    if args.fps <= 0:
        raise SystemExit("--fps must be positive.")
    if args.bitrate <= 0:
        raise SystemExit("--bitrate must be positive.")
    if args.warmup < 0:
        raise SystemExit("--warmup cannot be negative.")
    if args.duration < 0:
        raise SystemExit("--duration cannot be negative.")

    main_width, main_height = args.main_size
    lores_width, lores_height = args.lores_size

    picam2 = Picamera2()
    video_config = picam2.create_video_configuration(
        main={"size": (main_width, main_height), "format": "YUV420"},
        lores={"size": (lores_width, lores_height), "format": "YUV420"},
        controls={"FrameRate": args.fps},
    )
    picam2.configure(video_config)

    encoder = H264Encoder(bitrate=args.bitrate)
    output = create_output(args)

    stop_requested = False

    def _stop_handler(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    print(
        f"Starting hardware H.264 stream {main_width}x{main_height} @ {args.fps:.1f} fps "
        f"(bitrate {args.bitrate:,} bps)."
    )
    if args.udp_host:
        print(f"Forwarding stream to udp://{args.udp_host}:{args.udp_port}")
    else:
        print(f"Saving stream to {args.output!r} (H.264 elementary stream).")
    print(f"Caching lores preview at {args.lores_path} ({lores_width}x{lores_height}).")

    camera_started = False
    try:
        picam2.start_recording(encoder, output, name="main")
        picam2.start()
        camera_started = True
        if args.warmup:
            time.sleep(args.warmup)
        saved_path = capture_lores_preview(picam2, args.lores_path)
        print(f"Lores preview captured: {saved_path.resolve()}")

        start_time = time.monotonic()
        while True:
            if stop_requested:
                break
            if args.duration > 0 and (time.monotonic() - start_time) >= args.duration:
                break
            time.sleep(0.2)
    finally:
        try:
            if camera_started:
                picam2.stop_recording()
        finally:
            picam2.close()
        close_method = getattr(output, "close", None)
        if callable(close_method):
            try:
                close_method()
            except Exception:
                pass

    if args.udp_host:
        print("Streaming session complete. Verify hardware usage with `vcgencmd pm` or `top` while running.")
    else:
        resolved = Path(args.output).expanduser()
        print(f"High-res stream written to {resolved.resolve() if resolved.exists() else resolved}.")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())

