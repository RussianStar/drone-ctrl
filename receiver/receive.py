"""Receive streamed video frames and telemetry from the drone transmitter."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

if __package__ is None or __package__ == "":
    # Allow running as a script without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    cv2 = None
    CV2_IMPORT_ERROR = exc
else:
    CV2_IMPORT_ERROR = None


def ensure_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video assembly") from CV2_IMPORT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Receive telemetry and video frames from the drone.")
    parser.add_argument("--listen-host", type=str, default="0.0.0.0", help="Host/IP to bind the receiver service.")
    parser.add_argument("--listen-port", type=int, default=8765, help="TCP port to bind.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ground_station_data"),
        help="Directory where received sessions will be stored.",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=0,
        help="Optional limit of sessions to record before exiting (0 = run forever).",
    )
    parser.add_argument(
        "--protocol",
        choices=("tcp", "udp"),
        default="tcp",
        help="Transport protocol to accept from the transmitter.",
    )
    parser.add_argument(
        "--video-codec",
        type=str,
        default="mp4v",
        help="FourCC used when muxing the ground-station video recording.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing video.mp4; keep only individual frame images.",
    )
    return parser


class SessionRecorder:
    def __init__(
        self,
        root: Path,
        *,
        slug: Optional[str] = None,
        video_codec: str = "mp4v",
        write_video: bool = True,
    ) -> None:
        self._root = root
        self._slug = slug or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._session_dir: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._telemetry_path: Optional[Path] = None
        self._telemetry_file = None
        self._metadata: dict[str, Any] = {
            "frames": 0,
            "created": datetime.now(timezone.utc).isoformat(),
            "dropped_frames": 0,
        }
        self._hello_metadata: Optional[dict[str, Any]] = None
        self._expected_index: Optional[int] = None
        self._video_codec = video_codec
        self._write_video = write_video
        self._video_writer = None
        self._video_path: Optional[Path] = None
        self._warned_no_cv2 = False
        self._frame_extension = ".jpg"
        self._closed = False

    def ensure(self) -> None:
        if self._session_dir is not None:
            return

        base_dir = self._root / self._slug
        counter = 0
        session_dir = base_dir
        while session_dir.exists():
            counter += 1
            session_dir = base_dir.parent / f"{base_dir.name}_{counter}"

        session_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = session_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        telemetry_path = session_dir / "telemetry.jsonl"

        self._session_dir = session_dir
        self._frames_dir = frames_dir
        self._telemetry_path = telemetry_path
        self._telemetry_file = telemetry_path.open("w", encoding="utf-8")
        self._metadata["storage_slug"] = session_dir.name
        self._metadata["session_dir"] = str(session_dir)
        self._metadata["telemetry_path"] = telemetry_path.name

    def record_hello(self, session_id: Optional[str], timestamp: Optional[float], metadata: dict) -> None:
        self.ensure()
        self._hello_metadata = metadata or {}
        self._metadata.update(metadata)
        encoding = str(self._metadata.get("encoding", "jpeg")).lower()
        self._frame_extension = ".png" if encoding == "png" else ".jpg"
        self._metadata["encoding"] = encoding
        if timestamp is not None:
            self._metadata["hello_timestamp"] = timestamp
        if session_id is not None:
            self._metadata["session_id"] = session_id

    def record_frame(self, message: dict) -> None:
        self.ensure()
        if self._telemetry_file is None or self._frames_dir is None:
            raise RuntimeError("SessionRecorder not initialised")

        frame_index = message.get("frame_index", self._metadata["frames"])
        expected = self._expected_index
        if expected is not None:
            if frame_index > expected:
                self._metadata["dropped_frames"] += frame_index - expected
            elif frame_index < expected:
                print(f"[receiver] out-of-order frame {frame_index} (expected {expected}).", file=sys.stderr)
        self._expected_index = frame_index + 1

        telemetry_entry = {
            "frame_index": frame_index,
            "received_timestamp": time.time(),
            "frame_timestamp": message.get("frame_timestamp"),
            "frame_timestamp_unix": message.get("frame_timestamp_unix"),
            "frame_dt": message.get("frame_dt"),
            "sent_timestamp": message.get("sent_timestamp"),
            "telemetry": message.get("telemetry"),
        }
        self._telemetry_file.write(json.dumps(telemetry_entry) + "\n")

        image_base64 = message.get("image_base64")
        if image_base64:
            encoding = str(message.get("encoding", self._metadata.get("encoding", "jpeg"))).lower()
            ext = ".png" if encoding == "png" else ".jpg"
            self._frame_extension = ext
            self._metadata["encoding"] = encoding
            image_bytes = base64.b64decode(image_base64)
            frame_path = self._frames_dir / f"{frame_index:06d}{ext}"
            frame_path.write_bytes(image_bytes)
            self._write_video_frame(image_bytes)

        self._metadata["frames"] += 1
        self._metadata["last_frame_index"] = frame_index
        self._metadata["last_frame_received_at"] = time.time()

    def finalize(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._telemetry_file:
            self._telemetry_file.close()
            self._telemetry_file = None
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        if self._session_dir:
            metadata_path = self._session_dir / "metadata.json"
            metadata = self._compose_final_metadata()
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _write_video_frame(self, image_bytes: bytes) -> None:
        if not self._write_video:
            return
        if cv2 is None:
            if not self._warned_no_cv2:
                print("[receiver] OpenCV missing; skipping video assembly.", file=sys.stderr)
                self._warned_no_cv2 = True
            self._write_video = False
            return
        array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if frame is None:
            print("[receiver] Failed to decode frame for video assembly.", file=sys.stderr)
            return
        if self._video_writer is None:
            self._init_video_writer(frame)
        if self._video_writer is not None:
            self._video_writer.write(frame)
            self._metadata["video_frames"] = self._metadata.get("video_frames", 0) + 1

    def _init_video_writer(self, frame) -> None:
        if self._session_dir is None:
            raise RuntimeError("Session directory not initialised before video writer creation")
        ensure_cv2()
        resolution = (frame.shape[1], frame.shape[0])
        fps = 30.0
        if self._hello_metadata:
            fps = (
                self._hello_metadata.get("hz")
                or self._hello_metadata.get("target_hz")
                or self._hello_metadata.get("frame_rate")
                or fps
            )
        try:
            fps = float(fps)
        except Exception:
            fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*self._video_codec)
        video_path = self._session_dir / "video.mp4"
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, resolution)
        if not writer.isOpened():
            print(f"[receiver] Failed to open VideoWriter with codec {self._video_codec}.", file=sys.stderr)
            self._write_video = False
            return
        self._video_writer = writer
        self._video_path = video_path
        self._metadata["video_codec"] = self._video_codec
        self._metadata["video_resolution"] = {"width": resolution[0], "height": resolution[1]}
        self._metadata["target_hz"] = fps

    def _compose_final_metadata(self) -> dict[str, Any]:
        base = dict(self._hello_metadata or {})
        base.setdefault("created", self._metadata["created"])
        base["frames"] = self._metadata["frames"]
        base["dropped_frames"] = self._metadata["dropped_frames"]
        base["frames_dir"] = "frames"
        base["frame_extension"] = self._frame_extension
        if self._telemetry_path is not None:
            base["telemetry_path"] = self._telemetry_path.name
        if self._write_video and self._video_path is not None:
            base["video_path"] = self._video_path.name
        elif "video_path" not in base:
            base["video_path"] = None
        resolution = base.get("resolution")
        if isinstance(resolution, dict):
            width = resolution.get("width")
            height = resolution.get("height")
            if width and height:
                base.setdefault("aspect_ratio", width / height if height else None)
        if "hz" in base and "target_hz" not in base:
            base["target_hz"] = base["hz"]
        if "target_dt" not in base and base.get("target_hz"):
            try:
                base["target_dt"] = 1.0 / float(base["target_hz"])
            except Exception:
                pass
        base.setdefault("storage_slug", self._metadata.get("storage_slug"))
        base.setdefault("session_dir", self._metadata.get("session_dir"))
        base["video_frames"] = self._metadata.get("video_frames", 0)
        base["encoding"] = self._metadata.get("encoding", base.get("encoding", "jpeg"))
        return base

    def close(self) -> None:
        self.finalize()


class UdpReceiver(asyncio.DatagramProtocol):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self._args = args
        self._recorders: dict[tuple[tuple[str, int], str], SessionRecorder] = {}
        self._warned_sessions = False

    def datagram_received(self, data: bytes, addr) -> None:  # type: ignore[override]
        try:
            message = json.loads(data.decode("utf-8"))
        except Exception as exc:
            print(f"[receiver] malformed UDP message: {exc}", file=sys.stderr)
            return

        msg_type = message.get("type")
        session_id = message.get("session_id")
        if session_id is None:
            print("[receiver] UDP message missing session_id", file=sys.stderr)
            return

        key = (addr, session_id)
        recorder = self._recorders.get(key)

        if msg_type == "hello":
            if recorder is None:
                recorder = self._maybe_create_recorder(key, message.get("metadata"), session_id)
            if recorder:
                recorder.record_hello(
                    session_id=session_id,
                    timestamp=message.get("timestamp"),
                    metadata=message.get("metadata", {}),
                )
            return

        if recorder is None:
            print(f"[receiver] UDP frame before hello from {addr} session {session_id}", file=sys.stderr)
            return

        if msg_type == "frame":
            recorder.record_frame(message)
            return

        if msg_type == "bye":
            recorder.finalize()
            self._recorders.pop(key, None)
            return

        print(f"[receiver] unknown UDP message type: {msg_type}", file=sys.stderr)

    def error_received(self, exc: Exception) -> None:  # type: ignore[override]
        print(f"[receiver] UDP error: {exc}", file=sys.stderr)

    def close_all(self) -> None:
        for recorder in list(self._recorders.values()):
            recorder.close()
        self._recorders.clear()

    def _maybe_create_recorder(
        self,
        key: tuple[tuple[str, int], str],
        metadata: Optional[dict[str, Any]],
        session_id: str,
    ) -> Optional[SessionRecorder]:
        if key in self._recorders:
            return self._recorders[key]

        if self._args.max_sessions and len(self._recorders) >= self._args.max_sessions:
            if not self._warned_sessions:
                print("[receiver] max UDP sessions reached; dropping new session", file=sys.stderr)
                self._warned_sessions = True
            return None

        slug = None
        if metadata and isinstance(metadata, dict):
            slug = metadata.get("session_slug")
        if not slug:
            slug = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{session_id[:8]}"

        recorder = SessionRecorder(
            self._args.output_dir,
            slug=slug,
            video_codec=self._args.video_codec,
            write_video=not self._args.no_video,
        )
        self._recorders[key] = recorder
        print(f"[receiver] UDP session started for {session_id} from {key[0]}")
        return recorder


async def handle_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, args) -> None:
    slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    recorder = SessionRecorder(
        args.output_dir,
        slug=slug,
        video_codec=args.video_codec,
        write_video=not args.no_video,
    )
    peer = writer.get_extra_info("peername")
    print(f"[receiver] connection from {peer}")
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            try:
                message = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[receiver] malformed message: {exc}", file=sys.stderr)
                continue

            msg_type = message.get("type")

            if msg_type == "hello":
                recorder.record_hello(
                    session_id=message.get("session_id"),
                    timestamp=message.get("timestamp"),
                    metadata=message.get("metadata", {}),
                )
                continue

            if msg_type == "frame":
                recorder.record_frame(message)
                continue

            print(f"[receiver] unknown message type: {msg_type}", file=sys.stderr)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(f"[receiver] error: {exc}", file=sys.stderr)
        raise
    finally:
        recorder.finalize()
        writer.close()
        await writer.wait_closed()
        print(f"[receiver] connection closed: {peer}")


async def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.protocol == "tcp":
        sessions_accepted = 0

        async def client_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal sessions_accepted
            if args.max_sessions and sessions_accepted >= args.max_sessions:
                writer.close()
                await writer.wait_closed()
                return
            sessions_accepted += 1
            await handle_connection(reader, writer, args)

        server = await asyncio.start_server(client_handler, args.listen_host, args.listen_port)
        addr = ", ".join(str(sock.getsockname()) for sock in server.sockets or [])
        print(f"[receiver] listening on {addr} (TCP)")

        async with server:
            await server.serve_forever()
        return

    loop = asyncio.get_running_loop()
    transport, protocol = await loop.create_datagram_endpoint(
        lambda: UdpReceiver(args),
        local_addr=(args.listen_host, args.listen_port),
    )
    print(f"[receiver] listening on {(args.listen_host, args.listen_port)} (UDP)")
    try:
        await asyncio.Future()
    finally:
        protocol.close_all()
        transport.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\n[receiver] shutting down.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
