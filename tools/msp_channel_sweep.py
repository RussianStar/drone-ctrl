#!/usr/bin/env python3
"""Simple MSP RC channel sweep to verify command pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, List

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from hover_test.config import HoverTestConfig, load_config  # type: ignore
    from hover_test.msp_iface import MspInterface  # type: ignore
else:
    from ..hover_test.config import HoverTestConfig, load_config
    from ..hover_test.msp_iface import MspInterface


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ramp each AETR MSP channel from min to max to validate command streaming."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "hover_test" / "config.yaml",
        help="Path to hover test configuration file.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Ramp duration per channel in seconds (default: 5s).",
    )
    parser.add_argument(
        "--order",
        type=str,
        default="roll,pitch,throttle,yaw",
        help="Comma-separated channel order to sweep (default: roll,pitch,throttle,yaw).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without transmitting MSP frames (prints values instead).",
    )
    parser.add_argument(
        "--loop-hz",
        type=float,
        default=100.0,
        help="RC update frequency in Hz (default: 100).",
    )
    return parser


def channel_values(config: HoverTestConfig, channel: str, progress: float) -> float:
    rc = config.rc
    progress = max(0.0, min(1.0, progress))
    if channel == "throttle":
        delta = rc.throttle_max_us - rc.throttle_min_us
        return rc.throttle_min_us + delta * progress
    neutral = rc.neutral_us
    span = rc.span_us
    return (neutral - span) + (2 * span * progress)


def apply_channel(msp: MspInterface, channel: str, value_us: float) -> None:
    rc = msp.rc_config
    neutral = rc.neutral_us
    span = rc.span_us
    if channel == "throttle":
        throttle_min = rc.throttle_min_us
        throttle_max = rc.throttle_max_us
        norm = (value_us - throttle_min) / max(throttle_max - throttle_min, 1.0)
        msp.apply_throttle(norm)
    elif channel == "roll":
        norm = (value_us - neutral) / max(span, 1.0)
        msp.apply_roll(norm)
    elif channel == "pitch":
        norm = (value_us - neutral) / max(span, 1.0)
        msp.apply_pitch(norm)
    elif channel == "yaw":
        norm = (value_us - neutral) / max(span, 1.0)
        msp.apply_yaw(norm)
    else:
        # fall back to direct set for auxiliary or unknown channels
        msp.set_raw_channel(channel, int(value_us))


def run_sweep(config: HoverTestConfig, order: Iterable[str], duration: float, loop_hz: float, dry_run: bool) -> None:
    msp = MspInterface(
        msp_config=config.msp,
        rc_config=config.rc,
        loop_hz=loop_hz,
        dry_run=dry_run,
    )
    msp.start()
    msp.neutralise()
    msp.set_angle_mode(True)
    msp.send(force=True)

    try:
        for channel in order:
            channel = channel.strip().lower()
            if not channel:
                continue
            print(f"[sweep] Channel '{channel}' ramping for {duration:.2f}s")
            steps = max(1, int(duration * loop_hz))
            start_time = time.monotonic()
            for step in range(steps + 1):
                progress = step / steps
                value_us = channel_values(config, channel, progress)
            if dry_run:
                elapsed = time.monotonic() - start_time
                print(f"  t={elapsed:5.2f}s value={value_us:.1f}us", end="\r", flush=True)
                apply_channel(msp, channel, value_us)
                msp.send()
                time.sleep(1.0 / loop_hz)
            if dry_run:
                print()
            # brief pause at max
            time.sleep(0.5)
            # return to neutral/min
            neutral_value = channel_values(config, channel, 0.0 if channel == "throttle" else 0.5)
            apply_channel(msp, channel, neutral_value)
            msp.send(force=True)
            time.sleep(0.5)
        print("[sweep] Complete. Restoring neutral outputs.")
    finally:
        msp.neutralise()
        msp.set_angle_mode(True)
        msp.apply_throttle(0.0)
        msp.send(force=True)
        msp.close()


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    order = [token.strip() for token in args.order.split(",")]
    run_sweep(config, order, args.duration, args.loop_hz, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
