"""Surface-crack and thermal-hotspot detection for one inspection frame.

* Cracks: grayscale -> CLAHE -> Canny -> external contours; a contour whose area
  is at least ``crack_min_area`` px is reported, with severity
  ``clamp(floor(log4(area)), 1, severity_max)``.
* Hotspots: a *point* temperature reading above ``hotspot_temp_c`` is reported
  (severity 4, or ``severity_max`` when 5 degC above the threshold). A point
  sensor has no image position, so ``bbox`` is ``None``.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be numeric, got {raw!r}") from exc


class DefectSegmentationEngine:
    def __init__(
        self,
        crack_min_area: Optional[int] = None,
        hotspot_temp_c: Optional[float] = None,
        severity_max: Optional[int] = None,
    ):
        self.crack_min_area = _env_int("CRACK_MIN_CONTOUR_AREA", 80) if crack_min_area is None else crack_min_area
        self.hotspot_temp_c = _env_float("THERMAL_HOTSPOT_TEMP_C", 55.0) if hotspot_temp_c is None else hotspot_temp_c
        self.severity_max = _env_int("SEVERITY_SCALE_MAX", 5) if severity_max is None else severity_max
        if self.crack_min_area <= 0:
            raise ValueError("crack_min_area must be > 0")
        if self.severity_max < 1:
            raise ValueError("severity_max must be >= 1")

    def _crack_severity(self, area: float) -> int:
        return min(self.severity_max, max(1, int(math.log(max(area, 1.0), 4))))

    def analyze_surface(self, frame: Optional[np.ndarray] = None, temp_reading: Optional[float] = None) -> Dict[str, Any]:
        defects: List[Dict[str, Any]] = []

        if frame is not None and frame.size > 0:
            img = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
            if img.ndim == 3 and img.shape[2] == 4:
                gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            elif img.ndim == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img
            edges = cv2.Canny(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray), 70, 180)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area >= self.crack_min_area:
                    x, y, w, h = cv2.boundingRect(c)
                    defects.append(
                        {"type": "SURFACE_CRACK", "bbox": [x, y, w, h], "area_px": int(area), "severity": self._crack_severity(area)}
                    )

        if temp_reading is not None:
            if not math.isfinite(temp_reading):
                raise ValueError("temp_reading must be finite")
            if temp_reading > self.hotspot_temp_c:
                critical = temp_reading > self.hotspot_temp_c + 5.0
                defects.append(
                    {
                        "type": "THERMAL_HOTSPOT",
                        "bbox": None,
                        "temperature_c": temp_reading,
                        "severity": self.severity_max if critical else min(4, self.severity_max),
                    }
                )

        return {
            "defects": defects,
            "max_severity": max((d["severity"] for d in defects), default=0),
            "status": "ANOMALY_DETECTED" if defects else "NORMAL",
        }
