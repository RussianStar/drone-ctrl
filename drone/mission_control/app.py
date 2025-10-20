"""CLI entry point for the mission control runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

from .common.config import MissionConfig
from .logs.logger import StructuredLogger
from .nav.state_machine import MissionStateMachine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Mission control orchestrator that bridges Raspberry Pi companions "
            "with an iNav flight controller via MSP.""
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.yaml",
        help="Path to the mission-control configuration file.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help="Startup control mode (overrides config default if provided).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs/out"),
        help="Directory for runtime structured logs.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Optional finite run duration for smoke tests (seconds).",
    )
    return parser


def run(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = MissionConfig.from_file(args.config)
    logger = StructuredLogger.create(args.log_dir)

    machine = MissionStateMachine(logger=logger)
    machine.configure(config=config, startup_mode=args.mode)
    machine.run(duration=args.duration)

    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()

