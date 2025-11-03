"""Fail-tolerant telemetry and video recording utilities."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

try:  # pragma: no cover - optional dependency
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None

from drone.mission_control.drivers.fc_inav_msp import TelemetrySample


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


class TelemetryRecorder:
    """Append-only SQLite recorder with WAL journaling."""

    def __init__(self, path: Path, *, commit_interval: int = 25) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._lock = threading.Lock()
        self._pending = 0
        self._commit_interval = max(1, commit_interval)
        self._initialise_schema()

    def _initialise_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry (
                ts REAL,
                name TEXT,
                command INTEGER,
                version INTEGER,
                flags INTEGER,
                monotonic_ts REAL,
                data_json TEXT,
                raw_payload BLOB
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS control (
                ts REAL,
                monotonic_ts REAL,
                state TEXT,
                altitude_m REAL,
                altitude_sp_m REAL,
                vx_mps REAL,
                vy_mps REAL,
                flow_quality REAL,
                roll_deg REAL,
                pitch_deg REAL,
                throttle_norm REAL,
                rc_values TEXT,
                flags TEXT
            )
            """
        )
        self._conn.commit()

    def record_sample(self, sample: TelemetrySample, wall_time: float) -> None:
        payload = _jsonable(sample.data)
        encoded = json.dumps(payload)
        with self._lock:
            self._conn.execute(
                "INSERT INTO telemetry VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    wall_time,
                    sample.name,
                    sample.command,
                    sample.version,
                    sample.flags,
                    sample.timestamp,
                    encoded,
                    sample.raw_payload,
                ),
            )
            self._maybe_commit()

    def record_control(
        self,
        *,
        timestamp: float,
        monotonic_ts: float,
        state: str,
        altitude_m: Optional[float],
        altitude_sp_m: Optional[float],
        vx_mps: Optional[float],
        vy_mps: Optional[float],
        flow_quality: Optional[float],
        roll_deg: float,
        pitch_deg: float,
        throttle_norm: float,
        rc_values: Iterable[int],
        flags: Iterable[str],
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO control VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    timestamp,
                    monotonic_ts,
                    state,
                    altitude_m,
                    altitude_sp_m,
                    vx_mps,
                    vy_mps,
                    flow_quality,
                    roll_deg,
                    pitch_deg,
                    throttle_norm,
                    json.dumps(list(rc_values)),
                    json.dumps(list(flags)),
                ),
            )
            self._maybe_commit()

    def _maybe_commit(self) -> None:
        self._pending += 1
        if self._pending >= self._commit_interval:
            self._conn.commit()
            self._pending = 0

    def flush(self) -> None:
        with self._lock:
            self._conn.commit()
            self._pending = 0

    def close(self) -> None:
        self.flush()
        self._conn.close()


class EventLogger:
    """Append-only JSONL event logger."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def info(self, event: str, **fields: Any) -> None:
        record = {"event": event, **fields}
        text = json.dumps(record, default=_jsonable)
        with self._lock:
            self._file.write(text + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()


class VideoFrameRecorder:
    """Stores individual frames as JPEG plus an index CSV for fail tolerance."""

    def __init__(self, root: Path, *, quality: int = 90) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for video frame capture")
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.quality = max(10, min(100, int(quality)))
        self._counter = 0
        self._index_path = self.root / "index.csv"
        self._index_file = self._index_path.open("a", newline="", encoding="utf-8")
        self._csv = csv.writer(self._index_file)
        if self._index_file.tell() == 0:
            self._csv.writerow(["frame", "monotonic_ts", "filename"])
        self._lock = threading.Lock()

    def write(self, frame, monotonic_ts: float) -> None:
        filename = f"frame_{self._counter:06d}.jpg"
        path = self.root / filename
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            raise RuntimeError("Failed to encode frame to JPEG")
        path.write_bytes(buffer.tobytes())
        with self._lock:
            self._csv.writerow([self._counter, f"{monotonic_ts:.6f}", filename])
            self._index_file.flush()
            self._counter += 1

    def close(self) -> None:
        with self._lock:
            if not self._index_file.closed:
                self._index_file.close()
