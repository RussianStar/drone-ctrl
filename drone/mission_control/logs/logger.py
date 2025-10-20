"""Structured JSON logging with optional disk persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Protocol


class BaseLogger(Protocol):
    def info(self, event: str, **fields: Any) -> None:  # pragma: no cover - protocol
        ...


@dataclass
class StructuredLogger:
    sink: Optional[Path] = None
    _stream: Optional[Any] = None

    @classmethod
    def create(cls, directory: Path) -> "StructuredLogger":
        directory.mkdir(parents=True, exist_ok=True)
        sink = directory / "mission.log"
        stream = sink.open("a", encoding="utf-8")
        return cls(sink=sink, _stream=stream)

    def info(self, event: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        if self._stream:
            self._stream.write(json.dumps(record) + "\n")
            self._stream.flush()
        else:
            logging.info("%s", record)

    def close(self) -> None:
        if self._stream and not self._stream.closed:
            self._stream.close()

