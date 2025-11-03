"""Session directory helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class SessionPaths:
    base_dir: Path
    telemetry_db: Path
    events_file: Path
    frames_dir: Path


def create_session(root: Path, *, telemetry_name: str, events_name: str, frames_dir: str, tag: Optional[str] = None) -> SessionPaths:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_tag = None
    if tag:
        cleaned = "".join(ch for ch in tag if ch.isalnum() or ch in ("-", "_"))
        safe_tag = cleaned or None
    base_name = timestamp if safe_tag is None else f"{timestamp}_{safe_tag}"
    root.mkdir(parents=True, exist_ok=True)

    attempt = 0
    while True:
        directory = root / (base_name if attempt == 0 else f"{base_name}_{attempt:02d}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            attempt += 1
            continue

    return SessionPaths(
        base_dir=directory,
        telemetry_db=directory / telemetry_name,
        events_file=directory / events_name,
        frames_dir=directory / frames_dir,
    )

