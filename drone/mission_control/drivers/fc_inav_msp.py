
"""Robust MSP helper with primary support for MSPv2 frames.

The helper keeps framing, parsing, retries, and fallbacks in one place so
callers only need to reason about message IDs and payloads. MSPv2 is preferred
for all traffic, while MSPv1 responses are still recognised for backwards
compatibility.
"""

from __future__ import annotations

import enum
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Protocol, Sequence, Tuple


LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol constants

MSP_API_VERSION = 1
MSP_RANGEFINDER = 58
MSP_STATUS = 101
MSP_RAW_IMU = 102
MSP_ATTITUDE = 108
MSP_ALTITUDE = 109
MSP_WP = 118
MSP_NAV_STATUS = 121
MSP_SET_RAW_RC = 200

MSP_V2_HEADER = b"$X"
MSP_V1_HEADER = b"$M"

MSP_FLAG_NO_REPLY = 0x01


class Direction(enum.Enum):
    REQUEST = "<"
    RESPONSE = ">"
    ERROR = "!"


class BinaryTransport(Protocol):
    def write(self, payload: bytes) -> int:  # pragma: no cover - protocol hook
        ...

    def read(self, size: int) -> bytes:  # pragma: no cover - protocol hook
        ...

    def close(self) -> None:  # pragma: no cover - optional
        ...


class MspError(Exception):
    """Base class for MSP-related failures."""


class MspTimeoutError(MspError):
    """Raised when a frame does not arrive within the expected timeout."""


class MspCrcError(MspError):
    """Raised when a frame fails checksum validation."""


class MspResponseError(MspError):
    """Raised when the FC returns an explicit MSP error frame."""


@dataclass
class MspFrame:
    version: int
    direction: str
    command: int
    payload: bytes
    flags: int = 0

    def is_response(self) -> bool:
        return self.direction == Direction.RESPONSE.value

    def is_error(self) -> bool:
        return self.direction == Direction.ERROR.value


class MspCodec:
    """Codec capable of framing and parsing MSPv1/v2 packets."""

    CRC8_POLY = 0xD5  # DVB-S2 polynomial used by MSPv2

    def __init__(self) -> None:
        self._workspace = bytearray()

    # -- Framing -----------------------------------------------------------------

    def build_frame(
        self,
        *,
        version: int,
        direction: str,
        command: int,
        payload: bytes = b"",
        flags: int = 0,
    ) -> bytes:
        if version == 2:
            return self._build_v2(direction, flags, command, payload)
        if version == 1:
            return self._build_v1(direction, command, payload)
        raise ValueError(f"Unsupported MSP version: {version}")

    def _build_v2(self, direction: str, flags: int, command: int, payload: bytes) -> bytes:
        size = len(payload)
        header = bytearray(MSP_V2_HEADER + direction.encode("ascii"))
        header.extend(bytes([flags]))
        header.extend(struct.pack("<H", command))
        header.extend(struct.pack("<H", size))
        body = bytes(payload)
        checksum = self._crc8(bytes(header[3:]) + body)
        return bytes(header) + body + bytes([checksum])

    def _build_v1(self, direction: str, command: int, payload: bytes) -> bytes:
        size = len(payload)
        header = bytearray(MSP_V1_HEADER + direction.encode("ascii"))
        header.extend(bytes([size, command]))
        body = bytes(payload)
        checksum = self._xor_checksum(bytes([size, command]) + body)
        return bytes(header) + body + bytes([checksum])

    # -- Parsing -----------------------------------------------------------------

    def extract(self, buffer: bytearray) -> Optional[MspFrame]:
        """Attempt to parse the next frame from ``buffer``.

        If no complete frame is present, ``None`` is returned. Corrupted leading
        bytes are discarded silently to resynchronise.
        """

        while True:
            start = buffer.find(b"$")
            if start == -1:
                buffer.clear()
                return None
            if start > 0:
                del buffer[:start]
            if len(buffer) < 3:
                return None

            marker = buffer[1]
            try:
                if marker == MSP_V2_HEADER[1]:
                    parsed = self._parse_v2(buffer)
                elif marker == MSP_V1_HEADER[1]:
                    parsed = self._parse_v1(buffer)
                else:
                    del buffer[0]
                    continue
            except MspCrcError:
                del buffer[0]
                continue

            if parsed is None:
                return None

            frame, length = parsed
            del buffer[:length]
            return frame

    def _parse_v2(self, data: Sequence[int]) -> Optional[Tuple[MspFrame, int]]:
        if len(data) < 9:
            return None

        direction = chr(data[2])
        flags = data[3]
        command = data[4] | (data[5] << 8)
        size = data[6] | (data[7] << 8)
        frame_len = 9 + size

        if len(data) < frame_len:
            return None

        payload = bytes(data[8 : 8 + size])
        checksum = data[8 + size]
        calculated = self._crc8(bytes(data[3 : 8 + size]))
        if checksum != calculated:
            raise MspCrcError("MSPv2 checksum mismatch")

        frame = MspFrame(version=2, direction=direction, command=command, payload=payload, flags=flags)
        return frame, frame_len

    def _parse_v1(self, data: Sequence[int]) -> Optional[Tuple[MspFrame, int]]:
        if len(data) < 6:
            return None

        direction = chr(data[2])
        size = data[3]
        command = data[4]
        frame_len = 6 + size
        if len(data) < frame_len:
            return None

        payload = bytes(data[5 : 5 + size])
        checksum = data[5 + size]
        calculated = self._xor_checksum(bytes([size, command]) + payload)
        if checksum != calculated:
            raise MspCrcError("MSPv1 checksum mismatch")

        frame = MspFrame(version=1, direction=direction, command=command, payload=payload, flags=0)
        return frame, frame_len

    # -- Helpers -----------------------------------------------------------------

    def _crc8(self, payload: bytes) -> int:
        crc = 0
        for byte in payload:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = ((crc << 1) ^ self.CRC8_POLY) & 0xFF
                else:
                    crc = (crc << 1) & 0xFF
        return crc

    @staticmethod
    def _xor_checksum(payload: bytes) -> int:
        checksum = 0
        for byte in payload:
            checksum ^= byte
        return checksum


@dataclass
class MspClient:
    """High-level MSP client that favours MSPv2 while handling fallbacks."""

    transport: BinaryTransport
    default_version: int = 2
    read_size: int = 256
    read_timeout: float = 0.5
    allow_v1_fallback: bool = True
    sleep_interval: float = 0.002
    _codec: MspCodec = field(default_factory=MspCodec, init=False)
    _buffer: bytearray = field(default_factory=bytearray, init=False)
    _async_frames: List[MspFrame] = field(default_factory=list, init=False)

    # -- Core operations ---------------------------------------------------------

    def request(
        self,
        command: int,
        payload: bytes = b"",
        *,
        flags: int = 0,
        version: Optional[int] = None,
        expect_response: bool = True,
        expected_command: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> Optional[MspFrame]:
        """Send a request and optionally wait for the matching response."""

        version_to_use = version or self.default_version
        try:
            return self._request_once(
                command,
                payload,
                flags=flags,
                version=version_to_use,
                expect_response=expect_response,
                expected_command=expected_command,
                timeout=timeout,
            )
        except MspTimeoutError:
            if version_to_use == 2 and self.allow_v1_fallback:
                LOGGER.debug("MSPv2 timeout for command %s; retrying with MSPv1", command)
                return self._request_once(
                    command,
                    payload,
                    flags=flags,
                    version=1,
                    expect_response=expect_response,
                    expected_command=expected_command,
                    timeout=timeout,
                )
            raise

    def _request_once(
        self,
        command: int,
        payload: bytes,
        *,
        flags: int,
        version: int,
        expect_response: bool,
        expected_command: Optional[int],
        timeout: Optional[float],
    ) -> Optional[MspFrame]:
        frame_bytes = self._codec.build_frame(
            version=version,
            direction=Direction.REQUEST.value,
            command=command,
            payload=payload,
            flags=flags,
        )
        LOGGER.debug("Sending MSPv%s command=%s len=%d", version, command, len(payload))
        self.transport.write(frame_bytes)

        if not expect_response:
            return None

        target_command = expected_command if expected_command is not None else command
        deadline = time.monotonic() + (timeout if timeout is not None else self.read_timeout)

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MspTimeoutError(f"Timeout waiting for command {target_command}")

            frame = self._read_frame(timeout=remaining)
            if frame.is_error():
                raise MspResponseError(f"Flight controller reported MSP error for {command}")

            if frame.is_response() and frame.command == target_command:
                return frame

            LOGGER.debug("Queueing async MSP frame cmd=%s dir=%s", frame.command, frame.direction)
            self._async_frames.append(frame)

    # -- Convenience wrappers ----------------------------------------------------

    def send_raw_rc(self, channels: Iterable[int]) -> None:
        values = list(channels)
        payload = struct.pack("<" + "H" * len(values), *values)
        self.request(
            MSP_SET_RAW_RC,
            payload,
            flags=MSP_FLAG_NO_REPLY,
            expect_response=False,
        )

    def set_waypoint(
        self,
        index: int,
        action: int,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        p1: int = 0,
        p2: int = 0,
        p3: int = 0,
        flags: int = 0,
    ) -> MspFrame:
        lat = int(lat_deg * 10_000_000)
        lon = int(lon_deg * 10_000_000)
        alt_cm = int(alt_m * 100)
        payload = struct.pack("<BBiiiHHHB", index, action, lat, lon, alt_cm, p1, p2, p3, flags)
        response = self.request(MSP_WP, payload, flags=flags)
        if response is None:
            raise MspError("Expected MSP_WP response but received none")
        return response

    def get_nav_status(self) -> Optional[MspFrame]:
        return self.request(MSP_NAV_STATUS)

    def get_status(self) -> Optional[MspFrame]:
        return self.request(MSP_STATUS)

    def get_attitude(self) -> Attitude:
        frame = self.request(MSP_ATTITUDE)
        if frame is None:
            raise MspError("No response for MSP_ATTITUDE")
        return Attitude.from_payload(frame.payload)

    def get_altitude(self) -> Altitude:
        frame = self.request(MSP_ALTITUDE)
        if frame is None:
            raise MspError("No response for MSP_ALTITUDE")
        return Altitude.from_payload(frame.payload)

    def get_raw_imu(self) -> RawImu:
        frame = self.request(MSP_RAW_IMU)
        if frame is None:
            raise MspError("No response for MSP_RAW_IMU")
        return RawImu.from_payload(frame.payload)

    def get_rangefinder(self) -> Optional[float]:
        frame = self.request(MSP_RANGEFINDER)
        if frame is None:
            raise MspError("No response for MSP_RANGEFINDER")
        payload = frame.payload
        if len(payload) >= 3:
            distance_cm, status = struct.unpack_from("<hB", payload)
        elif len(payload) >= 2:
            distance_cm = struct.unpack_from("<h", payload)[0]
            status = 0
        else:
            raise MspError("MSP_RANGEFINDER payload too short")

        if status != 0 and status != 1:
            # statuses >1 often mean sensor not ready; treat as missing
            return None

        if distance_cm <= 0:
            return None
        return distance_cm / 100.0

    def poll_async(self) -> Optional[MspFrame]:
        if self._async_frames:
            return self._async_frames.pop(0)

        frame = self._codec.extract(self._buffer)
        if frame:
            return frame

        chunk = self.transport.read(self.read_size)
        if chunk:
            self._buffer.extend(chunk)
            return self._codec.extract(self._buffer)
        return None

    def close(self) -> None:
        try:
            self.transport.close()
        except Exception:  # pragma: no cover - optional cleanup
            pass

    # -- Internal helpers -------------------------------------------------------

    def _read_frame(self, timeout: float) -> MspFrame:
        frame = self._codec.extract(self._buffer)
        if frame:
            return frame

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MspTimeoutError("Timed out waiting for MSP frame")

            chunk = self.transport.read(self.read_size)
            if chunk:
                self._buffer.extend(chunk)
                frame = self._codec.extract(self._buffer)
                if frame:
                    return frame
            else:
                time.sleep(self.sleep_interval)


def create_serial_client(port: str, baud: int, timeout: float = 0.05) -> MspClient:
    """Factory with optional pyserial dependency."""

    try:
        import serial  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised when pyserial missing
        raise RuntimeError("pyserial is required for MSP serial access") from exc

    transport = serial.Serial(port, baudrate=baud, timeout=timeout)

    class _SerialWrapper:
        def write(self, payload: bytes) -> int:
            return transport.write(payload)

        def read(self, size: int) -> bytes:
            return transport.read(size)

        def close(self) -> None:
            transport.close()

    return MspClient(transport=_SerialWrapper())
@dataclass(frozen=True)
class Attitude:
    roll_deg: float
    pitch_deg: float
    yaw_deg: float

    @staticmethod
    def from_payload(payload: bytes) -> "Attitude":
        if len(payload) < 6:
            raise MspError("MSP_ATTITUDE payload too short")
        roll, pitch, yaw = struct.unpack_from("<hhh", payload)
        return Attitude(roll_deg=roll / 10.0, pitch_deg=pitch / 10.0, yaw_deg=yaw / 10.0)


@dataclass(frozen=True)
class Altitude:
    altitude_m: float
    vertical_speed_ms: float

    @staticmethod
    def from_payload(payload: bytes) -> "Altitude":
        if len(payload) < 6:
            raise MspError("MSP_ALTITUDE payload too short")
        altitude_cm, vario_cms = struct.unpack_from("<ih", payload)
        return Altitude(altitude_m=altitude_cm / 100.0, vertical_speed_ms=vario_cms / 100.0)


@dataclass(frozen=True)
class RawImu:
    accel: Tuple[int, int, int]
    gyro: Tuple[int, int, int]
    mag: Tuple[int, int, int]

    @staticmethod
    def from_payload(payload: bytes) -> "RawImu":
        if len(payload) < 18:
            raise MspError("MSP_RAW_IMU payload too short")
        values = struct.unpack_from("<hhhhhhhhh", payload)
        accel = tuple(values[0:3])  # type: ignore[assignment]
        gyro = tuple(values[3:6])  # type: ignore[assignment]
        mag = tuple(values[6:9])  # type: ignore[assignment]
        return RawImu(accel=accel, gyro=gyro, mag=mag)

    def accel_ms2(self, lsb_per_g: float = 512.0) -> Tuple[float, float, float]:
        scale = 9.80665 / lsb_per_g if lsb_per_g != 0 else 0.0
        return tuple(a * scale for a in self.accel)

    def gyro_dps(self, lsb_per_dps: float = 16.4) -> Tuple[float, float, float]:
        scale = 1.0 / lsb_per_dps if lsb_per_dps != 0 else 0.0
        return tuple(g * scale for g in self.gyro)
