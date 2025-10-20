"""Indoor hover example using optical flow + ToF placeholders."""

from __future__ import annotations

from ..common.config import MissionConfig
from ..logs.logger import StructuredLogger
from ..nav.state_machine import MissionStateMachine
from ..perception.optical_flow import OpticalFlowEstimator, OpticalFlowParameters


def main() -> None:
    logger = StructuredLogger()
    machine = MissionStateMachine(logger=logger)
    cfg = MissionConfig(mission={"default_mode": "hover"})
    machine.configure(cfg)

    params = OpticalFlowParameters(**cfg.optical_flow)
    flow = OpticalFlowEstimator(params)
    _ = flow  # placeholder until integrated with control loop
    machine.run(duration=1.0)


if __name__ == "__main__":
    main()
