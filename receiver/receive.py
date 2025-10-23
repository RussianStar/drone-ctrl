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
from typing import Optional

if __package__ is None or __package__ == "":
    # Allow running as a script without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Receive telemetry and video frames from the drone.")
    parser.add_argument("--listen-host", type=str, default="0.0.0.0", help="Host/IP to bind the receiver service.")
    parser.add_argument(
        "--listen-port",
        type=int,
        default=8765,
        help="TCP port to bind.",
    )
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
    return parser


class SessionRecorder:
    def __init__(self, root: Path, slug: Optional[str] = None) -> None:
        self._root = root
        self._slug = slug or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._session_dir: Optional[Path] = None
        self._frames_dir: Optional[Path] = None
        self._telemetry_path: Optional[Path] = None
        self._telemetry_file = None
        self._metadata: dict = {"frames": 0, "created": datetime.now(timezone.utc).isoformat()}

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

    def update_metadata(self, metadata: dict) -> None:
        self._metadata.update(metadata)

    def record_hello(self, session_id: Optional[str], timestamp: Optional[float], metadata: dict) -> None:
        self.ensure()
        self.update_metadata(metadata)
        if timestamp is not None:
            self._metadata["hello_timestamp"] = timestamp
        if session_id is not None:
            self._metadata["session_id"] = session_id

    def record_frame(self, message: dict) -> None:
        self.ensure()
        if self._telemetry_file is None or self._frames_dir is None:
            raise RuntimeError("SessionRecorder not initialised")

        frame_index = message.get("frame_index", self._metadata["frames"])
        telemetry = {
            "frame_index": frame_index,
            "received_timestamp": time.time(),
            "frame_timestamp": message.get("frame_timestamp"),
            "sent_timestamp": message.get("sent_timestamp"),
            "telemetry": message.get("telemetry"),
        }
        self._telemetry_file.write(json.dumps(telemetry) + "\n")

        image_base64 = message.get("image_base64")
        if image_base64:
            image_bytes = base64.b64decode(image_base64)
            frame_path = self._frames_dir / f"{frame_index:06d}.jpg"
            frame_path.write_bytes(image_bytes)

        self._metadata["frames"] += 1

    def finalize(self) -> None:
        if self._telemetry_file:
            self._telemetry_file.close()
            self._telemetry_file = None

        if self._session_dir:
            metadata_path = self._session_dir / "metadata.json"
            metadata_path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")


async def handle_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, args) -> None:
    slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    recorder = SessionRecorder(args.output_dir, slug=slug)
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
    print(f"[receiver] listening on {addr}")

    async with server:
        await server.serve_forever()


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
