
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
import threading
import time
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple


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
        return parse_rangefinder(frame.payload)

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
        def __init__(self, serial_obj):
            self._serial = serial_obj

        def write(self, payload: bytes) -> int:
            return self._serial.write(payload)

        def read(self, size: int) -> bytes:
            return self._serial.read(size)

        def close(self) -> None:
            self._serial.close()

        def reset_input_buffer(self) -> None:
            try:
                self._serial.reset_input_buffer()
            except AttributeError:
                pass

        def reset_output_buffer(self) -> None:
            try:
                self._serial.reset_output_buffer()
            except AttributeError:
                pass

    return MspClient(transport=_SerialWrapper(transport))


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


def parse_rangefinder(payload: bytes) -> Optional[float]:
    if len(payload) >= 3:
        distance_cm, status = struct.unpack_from("<hB", payload)
    elif len(payload) >= 2:
        distance_cm = struct.unpack_from("<h", payload)[0]
        status = 0
    else:
        raise MspError("MSP_RANGEFINDER payload too short")

    if status not in (0, 1):
        # statuses >1 often mean sensor not ready; treat as missing
        return None

    if distance_cm <= 0:
        return None
    return distance_cm / 100.0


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


@dataclass(frozen=True)
class TelemetrySample:
    """Normalized telemetry update produced by :class:`MspCommunicator`."""

    name: str
    command: int
    timestamp: float
    data: Any
    raw_payload: bytes
    version: int
    flags: int


@dataclass(frozen=True)
class PolledProperty:
    """Configuration for a telemetry property polled from the flight controller."""

    name: str
    command: int
    parser: Callable[[MspFrame], Any]
    rate_hz: Optional[float] = None


STANDARD_POLLED_PROPERTIES: Dict[str, PolledProperty] = {
    "attitude": PolledProperty(
        "attitude",
        MSP_ATTITUDE,
        lambda frame: Attitude.from_payload(frame.payload),
    ),
    "altitude": PolledProperty(
        "altitude",
        MSP_ALTITUDE,
        lambda frame: Altitude.from_payload(frame.payload),
    ),
    "raw_imu": PolledProperty(
        "raw_imu",
        MSP_RAW_IMU,
        lambda frame: RawImu.from_payload(frame.payload),
    ),
    "rangefinder": PolledProperty(
        "rangefinder",
        MSP_RANGEFINDER,
        lambda frame: parse_rangefinder(frame.payload),
    ),
}


def property_with_rate(base: PolledProperty, rate_hz: Optional[float]) -> PolledProperty:
    """Return a copy of ``base`` with an overridden polling rate."""

    return PolledProperty(
        name=base.name,
        command=base.command,
        parser=base.parser,
        rate_hz=rate_hz,
    )


@dataclass
class _ScheduledProperty:
    config: PolledProperty
    interval: float
    next_due: float


class MspCommunicator:
    """Threaded helper that polls MSP properties and distributes telemetry."""

    def __init__(
        self,
        *,
        client: Optional[MspClient] = None,
        port: str = "/dev/serial0",
        baudrate: int = 115200,
        default_rate_hz: float = 100.0,
        properties: Optional[Sequence[PolledProperty]] = None,
        control_channel_count: int = 4,
        control_defaults: Optional[Sequence[int]] = None,
        control_rate_hz: Optional[float] = None,
        default_queue_size: int = 64,
    ) -> None:
        if default_rate_hz <= 0:
            raise ValueError("default_rate_hz must be positive")

        self._client = client or create_serial_client(port, baudrate)
        self._owns_client = client is None
        self._default_rate_hz = default_rate_hz
        self._properties: Dict[str, PolledProperty] = {}
        if properties:
            for prop in properties:
                self._properties[prop.name] = prop

        self._default_queue_size = max(0, default_queue_size)
        self._subscribers: List[Queue[TelemetrySample]] = []
        self._subs_lock = threading.Lock()
        self._latest: Dict[str, TelemetrySample] = {}
        self._latest_lock = threading.Lock()

        self._schedule: List[_ScheduledProperty] = []
        self._schedule_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if control_channel_count < 0:
            raise ValueError("control_channel_count cannot be negative")
        self._control_channel_count = control_channel_count
        self._control_lock = threading.Lock()
        if control_channel_count == 0:
            self._control_channels: List[int] = []
            self._control_enabled = False
        else:
            self._control_enabled = True
            if control_defaults is not None:
                defaults = list(control_defaults)
                if len(defaults) != control_channel_count:
                    raise ValueError("control_defaults length must match control_channel_count")
            else:
                defaults = [1500] * control_channel_count
            self._control_channels = defaults

        rate = control_rate_hz if control_rate_hz and control_rate_hz > 0 else default_rate_hz
        self._control_interval = 1.0 / rate if rate > 0 else 0.0
        self._next_control_time = 0.0

    # ------------------------------------------------------------------ lifecycle

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def client(self) -> MspClient:
        return self._client

    def start(self) -> None:
        if self.is_running:
            return

        self._stop_event.clear()
        now = time.monotonic()
        with self._schedule_lock:
            self._schedule = [self._make_schedule_entry(prop, now) for prop in self._properties.values()]

        try:
            self._prime_connection()
        except Exception:
            LOGGER.exception("Failed to prime MSP communicator")

        self._next_control_time = now

        thread = threading.Thread(target=self._run_loop, name="MspCommunicator", daemon=True)
        thread.start()
        self._thread = thread

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread:
            thread.join()
        self._thread = None

    def close(self) -> None:
        self.stop()
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                LOGGER.debug("Failed to close MSP client cleanly", exc_info=True)

    def __enter__(self) -> "MspCommunicator":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ telemetry

    def add_property(self, prop: PolledProperty) -> None:
        self._properties[prop.name] = prop
        if not self.is_running:
            return

        with self._schedule_lock:
            for idx, entry in enumerate(self._schedule):
                if entry.config.name == prop.name:
                    self._schedule[idx] = self._make_schedule_entry(prop, time.monotonic())
                    break
            else:
                self._schedule.append(self._make_schedule_entry(prop, time.monotonic()))

    def remove_property(self, name: str) -> None:
        self._properties.pop(name, None)
        if not self.is_running:
            return

        with self._schedule_lock:
            self._schedule = [entry for entry in self._schedule if entry.config.name != name]

    def subscribe(self, *, maxsize: Optional[int] = None) -> Queue[TelemetrySample]:
        queue_size = self._default_queue_size if maxsize is None else max(0, maxsize)
        subscriber: Queue[TelemetrySample] = Queue(maxsize=queue_size)
        with self._subs_lock:
            self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: Queue[TelemetrySample]) -> None:
        with self._subs_lock:
            try:
                self._subscribers.remove(subscriber)
            except ValueError:
                pass

    def latest_snapshot(self) -> Dict[str, TelemetrySample]:
        with self._latest_lock:
            return dict(self._latest)

    def latest(self, name: str) -> Optional[TelemetrySample]:
        with self._latest_lock:
            return self._latest.get(name)

    # ------------------------------------------------------------------- control

    def update_control_channels(self, channels: Sequence[int]) -> None:
        if not self._control_enabled:
            raise RuntimeError("Control channel updates requested but control is disabled")
        if len(channels) != self._control_channel_count:
            raise ValueError(
                f"Expected {self._control_channel_count} control channels, received {len(channels)}",
            )
        with self._control_lock:
            self._control_channels = list(channels)

    def set_control_value(self, index: int, value: int) -> None:
        if not self._control_enabled:
            raise RuntimeError("Control channel updates requested but control is disabled")
        if not (0 <= index < self._control_channel_count):
            raise IndexError(f"Control channel index {index} out of range")
        with self._control_lock:
            updated = list(self._control_channels)
            updated[index] = value
            self._control_channels = updated

    # ----------------------------------------------------------------- internals

    def _run_loop(self) -> None:
        LOGGER.debug("MSP communicator loop started with %d properties", len(self._schedule))
        try:
            idle_sleep = 0.01
            while not self._stop_event.is_set():
                now = time.monotonic()
                due: List[_ScheduledProperty] = []
                with self._schedule_lock:
                    for entry in self._schedule:
                        if now >= entry.next_due:
                            due.append(entry)

                for entry in due:
                    self._poll_property(entry.config)
                    entry.next_due = time.monotonic() + entry.interval

                self._send_control_if_due(now)

                next_deadline = self._next_deadline()
                if next_deadline is None:
                    wait_time = idle_sleep
                else:
                    wait_time = max(0.0, next_deadline - time.monotonic())
                    if wait_time < idle_sleep:
                        wait_time = max(wait_time, 0.001)

                self._stop_event.wait(wait_time)
        except Exception:  # pragma: no cover - defensive against unexpected failures
            LOGGER.exception("MSP communicator loop crashed")
        finally:
            self._stop_event.set()

    def _prime_connection(self) -> None:
        # Perform one blocking poll for each property to seed latest values before the loop runs.
        seeded: List[str] = []
        for prop in self._properties.values():
            try:
                self._poll_property(prop, publish=False)
                seeded.append(prop.name)
            except Exception:
                LOGGER.debug("Initial MSP poll failed for %s", prop.name, exc_info=True)

        if not seeded:
            return

        with self._schedule_lock:
            current_time = time.monotonic()
            for entry in self._schedule:
                if entry.config.name in seeded:
                    entry.next_due = current_time + entry.interval

    def _poll_property(self, prop: PolledProperty, *, publish: bool = True) -> None:
        try:
            frame = self._client.request(prop.command)
        except Exception as exc:
            LOGGER.debug("MSP poll failed for %s: %s", prop.name, exc)
            return

        if frame is None:
            return

        try:
            parsed = prop.parser(frame)
        except Exception:
            LOGGER.exception("Failed to parse MSP payload for property '%s'", prop.name)
            return

        sample = TelemetrySample(
            name=prop.name,
            command=frame.command,
            timestamp=time.monotonic(),
            data=parsed,
            raw_payload=frame.payload,
            version=frame.version,
            flags=frame.flags,
        )

        with self._latest_lock:
            self._latest[prop.name] = sample

        if publish:
            self._publish(sample)

    def _publish(self, sample: TelemetrySample) -> None:
        with self._subs_lock:
            subscribers = list(self._subscribers)

        for subscriber in subscribers:
            try:
                subscriber.put_nowait(sample)
            except Full:
                try:
                    subscriber.get_nowait()
                except Empty:
                    pass
                try:
                    subscriber.put_nowait(sample)
                except Full:
                    LOGGER.debug(
                        "Dropping telemetry sample '%s' for slow subscriber", sample.name
                    )

    def _send_control_if_due(self, now: float) -> None:
        if not self._control_enabled or self._control_interval <= 0:
            return
        if now < self._next_control_time:
            return
        with self._control_lock:
            channels = list(self._control_channels)
        if not channels:
            self._next_control_time = now + self._control_interval
            return

        try:
            self._client.send_raw_rc(channels)
        except Exception:
            LOGGER.exception("Failed to send MSP control channels")

        self._next_control_time = now + self._control_interval

    def _make_schedule_entry(self, prop: PolledProperty, now: float) -> _ScheduledProperty:
        interval = self._interval_for(prop)
        return _ScheduledProperty(config=prop, interval=interval, next_due=now)

    def _interval_for(self, prop: PolledProperty) -> float:
        rate_candidates = [self._default_rate_hz]
        if prop.rate_hz is not None and prop.rate_hz > 0:
            rate_candidates.append(prop.rate_hz)
        target_rate = max(rate_candidates)
        if target_rate <= 0:
            raise ValueError("Calculated polling rate must be positive")
        return 1.0 / target_rate

    def _next_deadline(self) -> Optional[float]:
        deadlines: List[float] = []
        with self._schedule_lock:
            deadlines.extend(entry.next_due for entry in self._schedule)
        if self._control_enabled and self._control_interval > 0:
            deadlines.append(self._next_control_time)
        if not deadlines:
            return None
        return min(deadlines)
