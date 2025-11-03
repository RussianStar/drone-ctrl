"""MSP telemetry poller modelled after the working transmitter probe.

The script performs blocking MSP requests for altitude, attitude, raw IMU, and
rangefinder data at a fixed interval. Output is emitted as JSON Lines so logs
can be ingested easily.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from drone.mission_control.drivers.fc_inav_msp import (  # type: ignore[import-not-found]
        MspClient,
        MspError,
        create_serial_client,
    )
else:
    from ..drivers.fc_inav_msp import MspClient, MspError, create_serial_client


@dataclass
class PollResult:
    timestamp: float
    status: str
    altitude_m: Optional[float]
    vertical_speed_ms: Optional[float]
    attitude: Optional[dict[str, float]]
    accel_raw: Optional[tuple[int, int, int]]
    accel_ms2: Optional[tuple[float, float, float]]
    height_over_ground_m: Optional[float]
    errors: list[str]


def log_event(event: str, **fields) -> None:
    record: dict[str, object] = {"event": event}
    record.update(fields)
    if "timestamp" not in record:
        record["timestamp"] = time.time()
    print(json.dumps(record, separators=(",", ":")), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reliable MSP telemetry poller.")
    parser.add_argument("--port", default="/dev/serial0", help="Serial port connected to the FC")
    parser.add_argument("--baud", type=int, default=115200, help="MSP baud rate")
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.1,
        help="Serial read timeout passed to pyserial (default: 0.1s).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="Polling interval in seconds (default: 0.1s).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional runtime limit in seconds (0 = run indefinitely).",
    )
    parser.add_argument(
        "--accel-scale",
        type=float,
        default=512.0,
        help="Accelerometer LSB per g used in MSP_RAW_IMU conversion (default: 512).",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=5,
        help="Reopen the serial port after this many consecutive empty samples (default: 5).",
    )
    parser.add_argument(
        "--reopen-delay",
        type=float,
        default=0.5,
        help="Pause for this many seconds before reopening the port (default: 0.5).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include a 'verbose' flag on sample records for easier filtering.",
    )
    return parser


def open_client(port: str, baud: int, timeout: float) -> Optional[MspClient]:
    try:
        timeout = max(timeout, 0.05)
        client = create_serial_client(port, baud, timeout=timeout)
        return client
    except Exception as exc:
        log_event("open_failed", port=port, baud=baud, error=str(exc))
        return None


def acquire_client(
    port: str,
    baud: int,
    timeout: float,
    reopen_delay: float,
    *,
    initial: bool = False,
) -> MspClient:
    attempt = 0
    delay = max(reopen_delay, 0.5)
    while True:
        client = open_client(port, baud, timeout)
        if client is not None:
            event = "connected" if initial and attempt == 0 else "reconnected"
            log_event(event, port=port, baud=baud, attempt=attempt + 1)
            return client
        attempt += 1
        wait = delay
        log_event("open_retry", port=port, baud=baud, next_attempt=attempt + 1, wait_s=wait)
        try:
            time.sleep(wait)
        except KeyboardInterrupt:  # propagate so CTRL+C still works
            raise


def fetch_sample(client: MspClient, accel_scale: float) -> PollResult:
    timestamp = time.time()
    altitude_m: Optional[float] = None
    vertical_speed_ms: Optional[float] = None
    attitude: Optional[dict[str, float]] = None
    accel_raw: Optional[tuple[int, int, int]] = None
    accel_ms2: Optional[tuple[float, float, float]] = None
    height_over_ground_m: Optional[float] = None
    errors: list[str] = []

    try:
        altitude = client.get_altitude()
        altitude_m = altitude.altitude_m
        vertical_speed_ms = altitude.vertical_speed_ms
    except MspError as exc:
        errors.append(f"altitude: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"altitude: {exc}")

    try:
        attitude_sample = client.get_attitude()
        attitude = {
            "roll": attitude_sample.roll_deg,
            "pitch": attitude_sample.pitch_deg,
            "yaw": attitude_sample.yaw_deg,
        }
    except MspError as exc:
        errors.append(f"attitude: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"attitude: {exc}")

    try:
        imu = client.get_raw_imu()
        accel_raw = imu.accel
        accel_ms2 = tuple(imu.accel_ms2(accel_scale))
    except MspError as exc:
        errors.append(f"raw_imu: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"raw_imu: {exc}")

    try:
        height_over_ground_m = client.get_rangefinder()
    except MspError:
        # Treat unsupported rangefinder as informational.
        pass
    except Exception as exc:
        errors.append(f"rangefinder: {exc}")

    status = "ok"
    if errors:
        status = "partial"
    if altitude_m is None and attitude is None and accel_raw is None and height_over_ground_m is None:
        status = "no-data"

    return PollResult(
        timestamp=timestamp,
        status=status,
        altitude_m=altitude_m,
        vertical_speed_ms=vertical_speed_ms,
        attitude=attitude,
        accel_raw=accel_raw,
        accel_ms2=accel_ms2,
        height_over_ground_m=height_over_ground_m,
        errors=errors,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    client: Optional[MspClient] = acquire_client(
        args.port, args.baud, args.timeout, args.reopen_delay, initial=True
    )

    start_time = time.monotonic()
    deadline = start_time + args.duration if args.duration > 0 else None
    consecutive_failures = 0

    try:
        while True:
            loop_start = time.monotonic()
            if deadline is not None and loop_start >= deadline:
                break

            if client is None:
                client = acquire_client(args.port, args.baud, args.timeout, args.reopen_delay)
                consecutive_failures = 0
                continue

            try:
                sample = fetch_sample(client, args.accel_scale)
            except Exception as exc:
                log_event(
                    "unexpected_error",
                    error=str(exc),
                    error_type=exc.__class__.__name__,
                )
                sample = PollResult(
                    timestamp=time.time(),
                    status="no-data",
                    altitude_m=None,
                    vertical_speed_ms=None,
                    attitude=None,
                    accel_raw=None,
                    accel_ms2=None,
                    height_over_ground_m=None,
                    errors=[f"fatal: {exc}"],
                )
                try:
                    client.close()
                except Exception:
                    pass
                client = None
                consecutive_failures = max(1, args.max_failures)

            sample_fields = asdict(sample)
            if args.verbose:
                sample_fields["verbose"] = True
            log_event("sample", **sample_fields)

            has_data = sample.status != "no-data"
            if has_data:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                log_event("empty_sample", count=consecutive_failures)

            if consecutive_failures >= max(1, args.max_failures):
                log_event("reopen", reason="consecutive_failures", failures=consecutive_failures)
                if client is not None:
                    try:
                        client.close()
                    except Exception as exc:
                        log_event("close_error", error=str(exc))
                client = None
                consecutive_failures = 0
                continue

            elapsed = time.monotonic() - loop_start
            sleep_time = args.interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        log_event("interrupt")
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                log_event("close_error", error=str(exc))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
