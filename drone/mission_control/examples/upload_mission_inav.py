"""Static mission upload helper."""

from __future__ import annotations

from ..common.config import MissionConfig
from ..drivers.fc_inav_msp import MspClient
from ..logs.logger import StructuredLogger


def main() -> None:
    logger = StructuredLogger()
    waypoints = [
        (1, 1, 37.0001, -122.0001, 15.0),
        (2, 1, 37.0002, -122.0002, 18.0),
    ]

    class FakeTransport:
        def write(self, payload: bytes) -> int:
            logger.info("msp.write", bytes=len(payload))
            return len(payload)

        def read(self, size: int) -> bytes:
            return b"$M>" + b"\x00" * (size - 3)

    client = MspClient(transport=FakeTransport())

    for index, action, lat, lon, alt in waypoints:
        client.set_waypoint(index, action, lat, lon, alt)


if __name__ == "__main__":
    main()

