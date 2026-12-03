"""Simulated aerial inspection run: telemetry + defect detection + CSV log.

Runs without hardware. A synthetic crack is placed at waypoint 3 and a
temperature spike at waypoint 4. Output rows use the same columns as
data/sample_inspection_telemetry.csv.
"""

import argparse
import csv
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.defect_segmentation import DefectSegmentationEngine
from src.telemetry_fusion import TelemetryManager

LOG_COLUMNS = ["timestamp", "altitude_m", "battery_pct", "temp_point_1", "temp_point_2", "ambient_hum", "gas_ppm", "defect_type", "severity"]


def synthetic_frame(with_crack: bool) -> np.ndarray:
    frame = np.full((480, 640, 3), 180, np.uint8)
    if with_crack:
        cv2.line(frame, (120, 80), (380, 240), (40, 40, 40), 3)
    return frame


def run_mission(waypoints: int = 5, seed: int = 42, out_path: str = "output/inspection_log.csv") -> list:
    if waypoints <= 0:
        raise ValueError("waypoints must be > 0")
    seg = DefectSegmentationEngine()
    start = datetime.now().replace(microsecond=0)
    rows = []
    with TelemetryManager(seed=seed) as telemetry:
        print(f"Telemetry source: {telemetry.source}\n")
        for wp in range(1, waypoints + 1):
            telem = telemetry.read_telemetry()
            temp = 62.5 if wp == 4 else telem.get("temp_point_1")  # injected hotspot at waypoint 4
            result = seg.analyze_surface(synthetic_frame(wp == 3), temp_reading=temp)
            worst = max(result["defects"], key=lambda d: d["severity"], default=None)
            alt = telem.get("altitude_m")
            temp_str = f"{temp:.1f}" if temp is not None else "n/a"
            print(
                f"Waypoint {wp}/{waypoints} | alt {alt if alt is not None else 'n/a'} m | temp {temp_str} C | "
                f"{result['status']} | defects {len(result['defects'])} | max severity {result['max_severity']}/{seg.severity_max}"
            )
            rows.append(
                {
                    "timestamp": (start + timedelta(seconds=2 * wp)).isoformat(),
                    "altitude_m": alt,
                    "battery_pct": telem.get("battery_pct"),
                    "temp_point_1": temp,
                    "temp_point_2": telem.get("temp_point_2"),
                    "ambient_hum": telem.get("ambient_hum"),
                    "gas_ppm": telem.get("gas_ppm"),
                    "defect_type": worst["type"] if worst else "NONE",
                    "severity": result["max_severity"],
                }
            )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nInspection log written to {out}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--waypoints", type=int, default=5)
    p.add_argument("--seed", type=int, default=42, help="seed for simulated telemetry")
    p.add_argument("--out", default="output/inspection_log.csv")
    args = p.parse_args()
    if args.waypoints <= 0:
        p.error("--waypoints must be > 0")
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_mission(args.waypoints, args.seed, args.out)


if __name__ == "__main__":
    main()
