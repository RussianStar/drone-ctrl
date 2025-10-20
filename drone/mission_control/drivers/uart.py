"""UART abstractions shared across MSP and sensor drivers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SerialParams:
    port: str
    baud: int
    timeout_s: float = 0.05


class SerialTransportFactory:
    def __init__(self) -> None:
        self._serial_module = self._import_serial()

    def _import_serial(self):  # pragma: no cover - optional dependency
        try:
            import serial  # type: ignore

            return serial
        except Exception:
            return None

    def create(self, params: SerialParams):
        if self._serial_module is None:
            raise RuntimeError("pyserial is required to open UART ports")
        return self._serial_module.Serial(
            params.port, baudrate=params.baud, timeout=params.timeout_s
        )

