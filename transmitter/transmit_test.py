#!/usr/bin/env python3
"""Quick MSP probe that prints telemetry at a fixed interval."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drone.mission_control.drivers.fc_inav_msp import (  # noqa: E402
    MspError,
    create_serial_client,
)


def fetch_sample(client) -> dict[str, object]:
    timestamp = time.time()
    sample: dict[str, object] = {"timestamp": timestamp, "status": "ok"}

    try:
        altitude = client.get_altitude()
        sample["altitude_m"] = altitude.altitude_m
        sample["vertical_speed_ms"] = altitude.vertical_speed_ms
    except MspError as exc:
        sample.setdefault("errors", []).append(f"altitude: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        sample.setdefault("errors", []).append(f"altitude: {exc}")

    try:
        attitude = client.get_attitude()
        sample["attitude_deg"] = {
            "roll": attitude.roll_deg,
            "pitch": attitude.pitch_deg,
            "yaw": attitude.yaw_deg,
        }
    except MspError as exc:
        sample.setdefault("errors", []).append(f"attitude: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        sample.setdefault("errors", []).append(f"attitude: {exc}")

    try:
        rangefinder = client.get_rangefinder()
        sample["height_over_ground_m"] = rangefinder
    except MspError:
        sample.setdefault("errors", []).append("rangefinder: unsupported")
    except Exception as exc:
        sample.setdefault("errors", []).append(f"rangefinder: {exc}")

    if "errors" in sample:
        sample["status"] = "partial"

    return sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe MSP telemetry.")
    parser.add_argument("--msp-port", default="/dev/serial0", help="Serial port for MSP (default: /dev/serial0).")
    parser.add_argument("--msp-baud", type=int, default=115200, help="MSP baud rate (default: 115200).")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="Polling interval in seconds (default: 0.1).",
    )
    args = parser.parse_args(argv)

    try:
        client = create_serial_client(args.msp_port, args.msp_baud, timeout=0.1)
    except Exception as exc:
        print(f"Failed to open MSP port {args.msp_port}: {exc}", file=sys.stderr)
        return 1

    try:
        while True:
            sample = fetch_sample(client)
            timestamp = sample.get("timestamp", time.time())
            status = sample.get("status")
            altitude = sample.get("altitude_m")
            hagl = sample.get("height_over_ground_m")
            attitude = sample.get("attitude_deg") or {}
            errors = sample.get("errors")

            print(
                f"{time.strftime('%H:%M:%S', time.localtime(timestamp))} "
                f"status={status} alt={altitude}m hagl={hagl}m "
                f"roll={attitude.get('roll')} pitch={attitude.get('pitch')} yaw={attitude.get('yaw')}"
            )
            if errors:
                print("  errors: ", ", ".join(errors))
            sys.stdout.flush()
            time.sleep(max(0.0, args.interval))
    except KeyboardInterrupt:
        print("\nStopping MSP probe.")
    finally:
        try:
            client.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
