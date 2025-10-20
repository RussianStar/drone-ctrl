"""Mission state machine scaffolding."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from ..common.config import MissionConfig
from ..logs.logger import BaseLogger


class MissionState(enum.Enum):
    IDLE = "idle"
    PREFLIGHT = "preflight"
    TAKEOFF = "takeoff"
    HOVER = "hover"
    PATTERN = "pattern"
    LAND = "land"
    FAILSAFE = "failsafe"


@dataclass
class MissionStateMachine:
    logger: BaseLogger
    current_state: MissionState = MissionState.IDLE
    _config: Optional[MissionConfig] = None
    _startup_mode: str = "hover"

    def configure(self, config: MissionConfig, startup_mode: Optional[str] = None) -> None:
        self._config = config
        if startup_mode:
            self._startup_mode = startup_mode
        else:
            self._startup_mode = config.default_mode
        self.logger.info("mission.configure", state=self.current_state.value, mode=self._startup_mode)

    def _transition(self, next_state: MissionState) -> None:
        self.logger.info("mission.transition", old=self.current_state.value, new=next_state.value)
        self.current_state = next_state

    def run(self, duration: Optional[float] = None) -> None:
        if not self._config:
            raise RuntimeError("Mission state machine not configured")

        states: Iterable[MissionState] = (
            MissionState.PREFLIGHT,
            MissionState.TAKEOFF,
            MissionState.HOVER,
            MissionState.PATTERN,
            MissionState.LAND,
            MissionState.IDLE,
        )

        start_time = time.monotonic()
        for state in states:
            if duration is not None and time.monotonic() - start_time > duration:
                self.logger.info("mission.duration_exceeded", duration=duration)
                break
            self._transition(state)
            time.sleep(0.1)

