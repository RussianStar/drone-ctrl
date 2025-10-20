"""Rectangle then circle pattern example."""

from __future__ import annotations

from ..common.config import MissionConfig
from ..logs.logger import StructuredLogger
from ..nav import setpoints
from ..nav.state_machine import MissionStateMachine


def main() -> None:
    logger = StructuredLogger()
    machine = MissionStateMachine(logger=logger)
    machine.configure(MissionConfig(mission={"default_mode": "pattern"}))
    _ = list(setpoints.rectangle(2.0, 3.0, 1.5))
    _ = list(setpoints.circle(1.0, 1.5))
    machine.run(duration=1.0)


if __name__ == "__main__":
    main()

