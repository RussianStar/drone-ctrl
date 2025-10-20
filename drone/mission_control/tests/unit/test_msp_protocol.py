import struct

import pytest

from drone.mission_control.drivers.fc_inav_msp import (
    Altitude,
    Attitude,
    Direction,
    MSP_ALTITUDE,
    MSP_ATTITUDE,
    MSP_FLAG_NO_REPLY,
    MSP_NAV_STATUS,
    MSP_RAW_IMU,
    MSP_STATUS,
    MSP_WP,
    RawImu,
    MspClient,
    MspCodec,
    MspResponseError,
)


class FakeTransport:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.last_write = b""

    def queue(self, payload: bytes) -> None:
        self.buffer.extend(payload)

    def write(self, payload: bytes) -> int:
        self.last_write = payload
        return len(payload)

    def read(self, size: int) -> bytes:
        if not self.buffer:
            return b""
        chunk = self.buffer[:size]
        del self.buffer[:size]
        return bytes(chunk)


def make_client(transport: FakeTransport) -> MspClient:
    return MspClient(transport=transport, read_timeout=0.05, sleep_interval=0.0)


def test_msp_v2_request_and_response():
    codec = MspCodec()
    transport = FakeTransport()
    payload = b"\x02\x07\x01"
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_STATUS,
            payload=payload,
        )
    )

    client = make_client(transport)
    frame = client.request(MSP_STATUS)

    assert transport.last_write.startswith(b"$X<")
    assert frame.version == 2
    assert frame.payload == payload


def test_send_raw_rc_sets_no_reply_flag():
    transport = FakeTransport()
    client = make_client(transport)
    client.send_raw_rc([1500, 1500, 1500, 1500])

    sent = transport.last_write
    assert sent.startswith(b"$X<")
    assert sent[3] & MSP_FLAG_NO_REPLY


def test_async_frame_is_buffered():
    codec = MspCodec()
    transport = FakeTransport()
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_NAV_STATUS,
            payload=b"\x01",
        )
    )
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_STATUS,
            payload=b"\x02",
        )
    )

    client = make_client(transport)
    frame = client.request(MSP_STATUS)
    buffered = client.poll_async()

    assert frame.command == MSP_STATUS
    assert buffered is not None and buffered.command == MSP_NAV_STATUS


def test_error_frame_raises():
    codec = MspCodec()
    transport = FakeTransport()
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.ERROR.value,
            command=MSP_STATUS,
            payload=b"\x01",
        )
    )

    client = make_client(transport)

    with pytest.raises(MspResponseError):
        client.request(MSP_STATUS)


def test_msp_v1_response_is_accepted():
    codec = MspCodec()
    transport = FakeTransport()
    payload = b"\x10\x20"
    transport.queue(
        codec.build_frame(
            version=1,
            direction=Direction.RESPONSE.value,
            command=MSP_STATUS,
            payload=payload,
        )
    )

    client = make_client(transport)
    frame = client.request(MSP_STATUS)

    assert frame.version == 1
    assert frame.payload == payload


def test_waypoint_payload_scaling():
    codec = MspCodec()
    transport = FakeTransport()
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_WP,
            payload=b"",
        )
    )

    client = make_client(transport)
    client.set_waypoint(255, 1, 37.0, -122.0, 10.5)

    sent = transport.last_write
    size = sent[6] | (sent[7] << 8)
    expected = 1 + 1 + 4 + 4 + 4 + 2 + 2 + 2 + 1
    assert size == expected


def test_attitude_parsing():
    codec = MspCodec()
    transport = FakeTransport()
    payload = struct.pack("<hhh", int(150.0), int(-50.0), int(1230.0))
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_ATTITUDE,
            payload=payload,
        )
    )

    client = make_client(transport)
    attitude = client.get_attitude()

    assert isinstance(attitude, Attitude)
    assert pytest.approx(attitude.roll_deg, rel=1e-6) == 15.0
    assert pytest.approx(attitude.pitch_deg, rel=1e-6) == -5.0
    assert pytest.approx(attitude.yaw_deg, rel=1e-6) == 123.0


def test_altitude_parsing():
    codec = MspCodec()
    transport = FakeTransport()
    payload = struct.pack("<ih", 2534, 120)
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_ALTITUDE,
            payload=payload,
        )
    )

    client = make_client(transport)
    altitude = client.get_altitude()

    assert isinstance(altitude, Altitude)
    assert pytest.approx(altitude.altitude_m, rel=1e-6) == 25.34
    assert pytest.approx(altitude.vertical_speed_ms, rel=1e-6) == 1.2


def test_raw_imu_scaling():
    codec = MspCodec()
    transport = FakeTransport()
    payload = struct.pack(
        "<hhhhhhhhh",
        512,
        0,
        -512,
        164,
        -164,
        0,
        10,
        20,
        30,
    )
    transport.queue(
        codec.build_frame(
            version=2,
            direction=Direction.RESPONSE.value,
            command=MSP_RAW_IMU,
            payload=payload,
        )
    )

    client = make_client(transport)
    imu = client.get_raw_imu()

    assert isinstance(imu, RawImu)
    ax, ay, az = imu.accel_ms2()
    gx, gy, gz = imu.gyro_dps()
    assert pytest.approx(ax, rel=1e-6) == 9.80665
    assert pytest.approx(ay, abs=1e-6) == 0.0
    assert pytest.approx(az, rel=1e-6) == -9.80665
    assert pytest.approx(gx, rel=1e-6) == 10.0
    assert pytest.approx(gy, rel=1e-6) == -10.0
    assert pytest.approx(gz, abs=1e-6) == 0.0
