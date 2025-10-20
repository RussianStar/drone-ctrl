"""Dynamic WP255 follow-me example."""

from __future__ import annotations

from ..drivers.fc_inav_msp import MspClient
from ..logs.logger import StructuredLogger


def main() -> None:
    logger = StructuredLogger()

    class FakeTransport:
        def __init__(self) -> None:
            self.counter = 0

        def write(self, payload: bytes) -> int:
            logger.info("msp.write", bytes=len(payload))
            self.counter += 1
            return len(payload)

        def read(self, size: int) -> bytes:
            return b"$M>" + b"\x00" * (size - 3)

    client = MspClient(transport=FakeTransport())
    for offset in range(3):
        lat = 37.0 + offset * 0.00001
        lon = -122.0 - offset * 0.00001
        client.set_waypoint(255, 1, lat, lon, 20.0)


if __name__ == "__main__":
    main()

