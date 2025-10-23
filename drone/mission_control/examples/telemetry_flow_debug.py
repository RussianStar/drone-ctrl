"""Interactive console to inspect MSP telemetry alongside optical flow.

The script connects to an iNav flight controller over MSP, samples key
telemetry (attitude, altitude, raw IMU), and fuses it with optical flow derived
from a Raspberry Pi camera (default 160° FOV at 45° tilt). Output is printed in
real time so you can manually move the craft while observing the internal state
estimates.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ..common.config import MissionConfig
from ..drivers.camera import CameraConfig, CameraStream
from ..drivers.fc_inav_msp import (
    Altitude,
    Attitude,
    MspClient,
    RawImu,
    create_serial_client,
)
from ..perception.flow_variants import FLOW_VARIANTS
from ..perception.optical_flow import OpticalFlowEstimator, OpticalFlowParameters


@dataclass
class StateEstimate:
    timestamp: float
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    acceleration: Tuple[float, float, float]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MSP + optical flow debug console")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument(
        "--port",
        type=str,
        default="/dev/serial0",
        help="Serial port connected to the flight controller (default: /dev/serial0)",
    )
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--camera", type=str, default="0", help="Camera source index or path")
    parser.add_argument("--resolution", type=str, default="640x480", help="Camera resolution, e.g. 640x480")
    parser.add_argument("--hz", type=float, default=20.0, help="Console update rate (Hz)")
    parser.add_argument("--imu-scale", type=float, default=512.0, help="Accelerometer LSB per g for MSP_RAW_IMU")
    parser.add_argument("--gyro-scale", type=float, default=16.4, help="Gyro LSB per deg/s for MSP_RAW_IMU")
    parser.add_argument("--timeout", type=float, default=0.05, help="Serial read timeout in seconds")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Optional limit for the run duration")
    parser.add_argument("--no-msp", action="store_true", help="Skip MSP telemetry (optical flow only).")
    parser.add_argument(
        "--flow-variant",
        type=str,
        default="roi",
        help=f"Flow variant to run ({', '.join(FLOW_VARIANTS.keys())})",
    )
    return parser


def parse_resolution(text: str) -> Tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution string: {text}")
    return int(parts[0]), int(parts[1])


def derive_camera_source(token: str):
    try:
        return int(token)
    except ValueError:
        return token


def print_header() -> None:
    header = (
        "time  | pos[x,y,z] m | vel[x,y,z] m/s | acc[x,y,z] m/s^2 | flow[vx,vy] m/s q pts | attitude r/p/y deg"
    )
    print(header)
    print("-" * len(header))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = MissionConfig.from_file(args.config)
    flow_params = OpticalFlowParameters(**config.optical_flow)
    variant_name = args.flow_variant
    if variant_name:
        if variant_name not in FLOW_VARIANTS:
            valid = ", ".join(FLOW_VARIANTS.keys())
            raise SystemExit(f"Unknown flow variant '{variant_name}'. Valid options: {valid}")
        variant = FLOW_VARIANTS[variant_name]
        flow_params = variant.parameters.with_updates(
            fov_deg=flow_params.fov_deg,
            mount_tilt_deg=flow_params.mount_tilt_deg,
        )

    resolution = parse_resolution(args.resolution)
    camera = CameraStream(
        CameraConfig(
            source=derive_camera_source(args.camera),
            resolution=resolution,
            fov_deg=flow_params.fov_deg,
            mount_tilt_deg=flow_params.mount_tilt_deg,
        )
    )

    estimator = OpticalFlowEstimator(flow_params)

    client = create_serial_client(args.port, args.baud, timeout=args.timeout)

    camera.start()

    loop_period = 1.0 / max(args.hz, 1.0)
    start_time = time.monotonic()
    previous_time: Optional[float] = None
    previous_velocity = np.zeros(3, dtype=float)
    previous_vario: Optional[float] = None
    position = np.zeros(3, dtype=float)

    print_header()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                time.sleep(loop_period)
                continue

            now = frame.timestamp
            if previous_time is None:
                previous_time = now
                continue

            dt = now - previous_time
            if dt <= 0:
                continue

            attitude = _safe_get_attitude(client)
            altitude = _safe_get_altitude(client)
            imu = _safe_get_raw_imu(client)

            alt_m = altitude.altitude_m if altitude else position[2]
            alt_m = max(0.05, alt_m)

            flow = estimator.estimate(frame.image, altitude_m=alt_m, dt=dt)

            vx_body = flow.vx_body
            vy_body = flow.vy_body
            vz_body = altitude.vertical_speed_ms if altitude else 0.0

            velocity = np.array([vx_body, vy_body, vz_body])
            position[:2] += velocity[:2] * dt
            if altitude:
                position[2] = altitude.altitude_m

            acceleration_flow = (velocity - previous_velocity) / dt

            accel_ms2 = np.zeros(3, dtype=float)
            gyro_dps = np.zeros(3, dtype=float)
            if imu:
                accel_ms2 = np.array(imu.accel_ms2(args.imu_scale))
                gyro_dps = np.array(imu.gyro_dps(args.gyro_scale))

            correction = acceleration_flow[:2] - accel_ms2[:2]

            vertical_accel = 0.0
            if altitude:
                if previous_vario is not None:
                    vertical_accel = (altitude.vertical_speed_ms - previous_vario) / dt
                previous_vario = altitude.vertical_speed_ms

            to_print = (
                f"{now - start_time:6.2f} | "
                f"{position[0]: .3f},{position[1]: .3f},{position[2]: .2f} | "
                f"{velocity[0]: .3f},{velocity[1]: .3f},{velocity[2]: .3f} | "
                f"{acceleration_flow[0]: .3f},{acceleration_flow[1]: .3f},{vertical_accel: .3f} | "
                f"{flow.vx_body: .3f},{flow.vy_body: .3f} q={flow.quality: .2f} pts={flow.points_used:4d} | "
                f"{attitude.roll_deg if attitude else 0.0: .1f}/"
                f"{attitude.pitch_deg if attitude else 0.0: .1f}/"
                f"{attitude.yaw_deg if attitude else 0.0: .1f}"
            )

            print(to_print)
            print(
                f"    IMU accel xyz m/s^2: {accel_ms2[0]: .3f}, {accel_ms2[1]: .3f}, {accel_ms2[2]: .3f} | "
                f"gyro dps: {gyro_dps[0]: .2f}, {gyro_dps[1]: .2f}, {gyro_dps[2]: .2f} | "
                f"flow-IMU accel correction xy: {correction[0]: .3f}, {correction[1]: .3f}"
            )

            previous_velocity = velocity
            previous_time = now

            if args.max_seconds > 0 and (now - start_time) >= args.max_seconds:
                break

            elapsed = time.monotonic() - now
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        camera.stop()
        client.close()

    return 0


def _safe_get_attitude(client: MspClient) -> Optional[Attitude]:
    try:
        return client.get_attitude()
    except Exception:
        return None


def _safe_get_altitude(client: MspClient) -> Optional[Altitude]:
    try:
        return client.get_altitude()
    except Exception:
        return None


def _safe_get_raw_imu(client: MspClient) -> Optional[RawImu]:
    try:
        return client.get_raw_imu()
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
