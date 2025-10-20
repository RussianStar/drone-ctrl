"""Ground-station communications scaffolding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class GroundLinkMessage:
    payload: dict


class GroundLinkClient:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def publish(self, message: GroundLinkMessage) -> None:
        # Actual implementation will send over ZeroMQ/gRPC; this is a stub.
        _ = message

    def poll(self) -> Optional[GroundLinkMessage]:
        return None

