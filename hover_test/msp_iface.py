"""MSP integration facade for the hover test script."""

from __future__ import annotations

import time
from dataclasses import dataclass
from queue import Queue
from typing import Dict, List, Optional

from drone.mission_control.drivers.fc_inav_msp import (
    STANDARD_POLLED_PROPERTIES,
    MspCommunicator,
    TelemetrySample,
    property_with_rate,
)

from .config import MspConfig, RcConfig


@dataclass
class RcState:
    values: List[int]
    indices: Dict[str, int]


class MspInterface:
    def __init__(
        self,
        *,
        msp_config: MspConfig,
        rc_config: RcConfig,
        loop_hz: float,
        dry_run: bool = False,
    ) -> None:
        self._msp_config = msp_config
        self._rc_config = rc_config
        self._loop_interval = 1.0 / max(loop_hz, 1e-3)
        self._dry_run = dry_run
        self._communicator: Optional[MspCommunicator] = None
        self._telemetry_queue: Optional[Queue[TelemetrySample]] = None
        self._rc_state = self._initial_rc_state()
        self._last_send = 0.0
        self._last_console_print = 0.0

    def _initial_rc_state(self) -> RcState:
        channel_count = max(self._msp_config.control_channels, 4)
        indices = {name: int(index) - 1 for name, index in self._rc_config.map.items()}
        values = [self._rc_config.neutral_us] * channel_count
        throttle_idx = indices.get("throttle")
        if throttle_idx is not None and 0 <= throttle_idx < channel_count:
            values[throttle_idx] = self._rc_config.throttle_min_us
        yaw_idx = indices.get("yaw")
        if yaw_idx is not None and 0 <= yaw_idx < channel_count:
            values[yaw_idx] = self._rc_config.neutral_us
        return RcState(values=values, indices=indices)

    # --------------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._dry_run:
            self._telemetry_queue = Queue()
            return

        properties = []
        for name, base in STANDARD_POLLED_PROPERTIES.items():
            rate = self._msp_config.poll_rates.get(name)
            if rate is None:
                continue
            properties.append(property_with_rate(base, rate))

        control_defaults = list(self._rc_state.values)
        self._communicator = MspCommunicator(
            port=self._msp_config.port,
            baudrate=self._msp_config.baud,
            properties=properties,
            control_channel_count=len(self._rc_state.values),
            control_defaults=control_defaults,
            control_rate_hz=self._msp_config.control_rate_hz,
            default_queue_size=256,
        )
        self._communicator.start()
        self._telemetry_queue = self._communicator.subscribe(maxsize=512)

    def close(self) -> None:
        if self._communicator:
            self._communicator.close()
        self._communicator = None
        if self._telemetry_queue:
            with self._telemetry_queue.mutex:  # type: ignore[attr-defined]
                self._telemetry_queue.queue.clear()  # type: ignore[attr-defined]
        self._telemetry_queue = None

    # --------------------------------------------------------------------- telemetry

    def telemetry_queue(self) -> Optional[Queue[TelemetrySample]]:
        return self._telemetry_queue

    def latest(self, name: str) -> Optional[TelemetrySample]:
        if self._communicator is None:
            return None
        return self._communicator.latest(name)

    # ------------------------------------------------------------------------- RC IO

    @property
    def rc_config(self) -> RcConfig:
        return self._rc_config

    def _set_channel(self, name: str, value: int) -> None:
        index = self._rc_state.indices.get(name)
        if index is None:
            return
        if 0 <= index < len(self._rc_state.values):
            self._rc_state.values[index] = int(value)

    def apply_roll(self, norm: float) -> None:
        value = self._rc_config.neutral_us + int(self._rc_config.span_us * norm)
        self._set_channel("roll", value)

    def apply_pitch(self, norm: float) -> None:
        value = self._rc_config.neutral_us + int(self._rc_config.span_us * norm)
        self._set_channel("pitch", value)

    def apply_yaw(self, norm: float) -> None:
        value = self._rc_config.neutral_us + int(self._rc_config.span_us * norm)
        self._set_channel("yaw", value)

    def apply_throttle(self, norm: float) -> None:
        norm_clamped = max(0.0, min(1.0, norm))
        value = int(
            self._rc_config.throttle_min_us
            + (self._rc_config.throttle_max_us - self._rc_config.throttle_min_us) * norm_clamped
        )
        self._set_channel("throttle", value)

    def set_aux(self, name: str, active: bool) -> None:
        value = self._rc_config.aux_high_us if active else self._rc_config.aux_low_us
        self._set_channel(name, value)

    def neutralise(self) -> None:
        for name, index in self._rc_state.indices.items():
            if "aux" in name:
                self._rc_state.values[index] = self._rc_config.aux_low_us
            elif name == "throttle":
                self._rc_state.values[index] = self._rc_config.throttle_min_us
            else:
                self._rc_state.values[index] = self._rc_config.neutral_us

    def send(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_send) < self._loop_interval * 0.5:
            return
        self._last_send = now
        if self._dry_run:
            if force or (now - self._last_console_print) >= 0.1:
                self._last_console_print = now
                roll = self.get_channel_value("roll")
                pitch = self.get_channel_value("pitch")
                yaw = self.get_channel_value("yaw")
                throttle = self.get_channel_value("throttle")
                aux_arm = self.get_channel_value("aux_arm")
                aux_angle = self.get_channel_value("aux_angle")
                snapshot = ", ".join(
                    f"{name}={value}us" for name, value in sorted(self.named_snapshot().items())
                )
                print(
                    "[dry-run][MSP] roll={0}us pitch={1}us yaw={2}us throttle={3}us aux_arm={4}us aux_angle={5}us | {6}".format(
                        roll,
                        pitch,
                        yaw,
                        throttle,
                        aux_arm,
                        aux_angle,
                        snapshot,
                    ),
                    flush=True,
                )
            return
        if self._communicator is None:
            return
        self._communicator.update_control_channels(self._rc_state.values)

    def rc_snapshot(self) -> List[int]:
        return list(self._rc_state.values)

    def named_snapshot(self) -> Dict[str, int]:
        return {
            name: self._rc_state.values[index]
            for name, index in self._rc_state.indices.items()
            if 0 <= index < len(self._rc_state.values)
        }

    def get_channel_value(self, name: str) -> Optional[int]:
        index = self._rc_state.indices.get(name)
        if index is None or not (0 <= index < len(self._rc_state.values)):
            return None
        return self._rc_state.values[index]

    # --------------------------------------------------------------------- helpers

    def arm(self) -> None:
        self.set_aux("aux_arm", True)

    def disarm(self) -> None:
        self.set_aux("aux_arm", False)

    def set_angle_mode(self, enabled: bool = True) -> None:
        self.set_aux("aux_angle", enabled)

    def set_raw_channel(self, name: str, value: int) -> None:
        self._set_channel(name, value)
