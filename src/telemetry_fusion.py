"""Telemetry source: serial hardware (e.g. an Arduino) or a seeded simulator.

Hardware is expected to print one CSV line per reading:
``temp1,temp2,humidity,gas_ppm,motion``.
"""

from __future__ import annotations

import logging
import math
import os
import random
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class TelemetryManager:
    def __init__(
        self,
        serial_port: Optional[str] = None,
        baud_rate: Optional[int] = None,
        allow_simulation: Optional[bool] = None,
        seed: Optional[int] = None,
    ):
        """``serial_port`` empty or ``"auto"`` picks the first detected serial port."""
        self.port = os.getenv("SERIAL_PORT", "") if serial_port is None else serial_port
        if baud_rate is None:
            raw_baud = os.getenv("BAUD_RATE", "9600")
            try:
                self.baud = int(raw_baud)
            except ValueError as exc:
                raise ValueError(f"Environment variable BAUD_RATE must be an integer, got {raw_baud!r}") from exc
        else:
            self.baud = baud_rate
        if self.baud <= 0:
            raise ValueError("baud_rate must be > 0")
        self.allow_simulation = (
            os.getenv("SIMULATE_ARDUINO_IF_DISCONNECTED", "true").lower() == "true"
            if allow_simulation is None
            else allow_simulation
        )
        self._rng = random.Random(seed)
        self.ser = None
        self._init_serial()

    def _init_serial(self) -> None:
        try:
            import serial
            from serial.tools import list_ports

            port = self.port
            if not port or port.lower() == "auto":
                found = list(list_ports.comports())
                if not found:
                    raise OSError("no serial ports detected")
                port = found[0].device
            self.ser = serial.Serial(port, self.baud, timeout=0.1)
            logger.info("Connected to hardware telemetry on %s", port)
        except Exception as exc:  # pyserial missing, port absent, busy, ...
            if not self.allow_simulation:
                raise RuntimeError(f"Serial telemetry unavailable and simulation disabled: {exc}") from exc
            logger.info("Hardware telemetry unavailable (%s); using simulator.", exc)

    @property
    def source(self) -> str:
        return "hardware" if self.ser is not None else "simulation"

    def read_telemetry(self) -> Dict[str, Any]:
        if self.ser is not None:
            try:
                raw_line = self.ser.readline()
                if len(raw_line) > 512:
                    raise ValueError("serial line exceeds 512 bytes")
                line = raw_line.decode("utf-8").strip()
                if line:
                    parts = line.split(",")
                    if len(parts) < 5:
                        raise ValueError("expected at least 5 CSV telemetry fields")
                    t1, t2, hum, gas, motion = (float(p) for p in parts[:5])
                    if not all(math.isfinite(v) for v in (t1, t2, hum, gas, motion)):
                        raise ValueError("non-finite telemetry value")
                    if hum < 0 or gas < 0:
                        raise ValueError("humidity and gas_ppm must be non-negative")
                    return {
                        "temp_point_1": t1,
                        "temp_point_2": t2,
                        "ambient_hum": hum,
                        "gas_ppm": gas,
                        "motion": int(motion),
                        "altitude_m": None,
                        "battery_pct": None,
                        "source": "hardware",
                    }
            except (ValueError, UnicodeDecodeError, OSError) as exc:
                logger.warning("Bad serial reading, skipping: %s", exc)
            if not self.allow_simulation:
                return {"source": "hardware", "error": "no valid reading"}

        r = self._rng
        return {
            "temp_point_1": round(r.uniform(28.0, 34.5), 1),
            "temp_point_2": round(r.uniform(29.0, 36.0), 1),
            "ambient_hum": round(r.uniform(38.0, 48.0), 1),
            "gas_ppm": r.randint(280, 360),
            "motion": 1,
            "altitude_m": round(r.uniform(12.0, 16.5), 2),
            "battery_pct": 92,
            "source": "simulation",
        }

    def close(self) -> None:
        if self.ser is not None:
            close_fn = getattr(self.ser, "close", None)
            if callable(close_fn):
                close_fn()
            self.ser = None

    def __enter__(self) -> "TelemetryManager":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
