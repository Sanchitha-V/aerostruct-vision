# AeroStruct Vision

[![CI](https://github.com/Sanchitha-V/aerostruct-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitha-V/aerostruct-vision/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A prototype of the software side of a drone-based infrastructure inspection: it reads sensor telemetry (from a serial device such as an Arduino, or a built-in simulator), finds **surface cracks** in camera frames with classical computer vision, flags **thermal hotspots** from temperature readings, scores each finding on a 1-5 severity scale, and writes an inspection log as CSV.

> **Scope:** this project runs on simulated data out of the box. The crack detector is a simple edge/contour method tested on synthetic frames, not a validated defect classifier, and no real flight or camera hardware is included.

## How it works

```mermaid
flowchart LR
    S[Serial sensors or simulator] --> T[TelemetryManager]
    C[Camera frame] --> D[CLAHE → Canny → contours]
    T -->|point temperature| H[Hotspot check]
    D --> V[Severity 1-5]
    H --> V
    V --> L[(output/inspection_log.csv)]
```

**Cracks.** The frame is converted to grayscale, contrast-enhanced with CLAHE, edge-detected with Canny, and external contours are extracted. A contour with area `A ≥ CRACK_MIN_CONTOUR_AREA` (default 80 px) is reported with severity

`severity = clamp(floor(log₄ A), 1, SEVERITY_SCALE_MAX)`

so larger anomalies score higher (area 1024 px → 5).

**Hotspots.** A temperature above `THERMAL_HOTSPOT_TEMP_C` (default 55 °C) raises a hotspot with severity 4, or 5 when more than 5 °C above the threshold. The temperature comes from a point sensor, so a hotspot has no position in the image (`bbox` is `null`).

**Telemetry.** With `SERIAL_PORT` empty/`auto` the first detected serial port is used; otherwise the named port. The device should print `temp1,temp2,humidity,gas_ppm,motion` per line. If no hardware is available and `SIMULATE_ARDUINO_IF_DISCONNECTED=true` (default), seeded simulated readings are used instead; set it to `false` to fail loudly.

## Quick start

```bash
git clone https://github.com/Sanchitha-V/aerostruct-vision.git
cd aerostruct-vision
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                 # simulated 5-waypoint mission
python app.py --waypoints 8 --seed 7 --out output/run2.csv
```

The demo injects a crack at waypoint 3 and a temperature spike at waypoint 4:

```
Waypoint 3/5 | alt 14.53 m | temp 28.2 C | ANOMALY_DETECTED | defects 1 | max severity 5/5
Waypoint 4/5 | alt 14.65 m | temp 62.5 C | ANOMALY_DETECTED | defects 1 | max severity 5/5
```

It writes `output/inspection_log.csv` (git-ignored) with the same columns as [`data/sample_inspection_telemetry.csv`](data/sample_inspection_telemetry.csv). That sample is an illustrative example of the log format; it also contains a `CORROSION` row, a category this code does not detect.

## Configuration

Environment variables (see [`.env.example`](.env.example)): `SERIAL_PORT`, `BAUD_RATE`, `SIMULATE_ARDUINO_IF_DISCONNECTED`, `CRACK_MIN_CONTOUR_AREA`, `THERMAL_HOTSPOT_TEMP_C`, `SEVERITY_SCALE_MAX`, `LOG_LEVEL`.

## Docker / Container Execution

```bash
docker build -t aerostruct-vision .
docker run --rm -v "$PWD/output:/app/output" aerostruct-vision \
  python app.py --waypoints 10 --seed 42 --out /app/output/inspection_log.csv
```

The container runs as non-root `appuser` with `opencv-python-headless` and defaults to a simulated 5-waypoint run writing `/tmp/inspection_log.csv`.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Covers clean vs. cracked/BGRA frames, hotspot thresholds, `NaN` rejection, severity caps, env-driven configuration, seeded telemetry, serial parsing and auto-detection (with a fake serial port), `close()`, strict no-simulation mode, and the CSV schema. Real serial hardware is not exercised in CI.

## Layout

```
app.py                          mission demo + CSV logging
src/defect_segmentation.py      crack and hotspot detection, severity
src/telemetry_fusion.py         serial / simulated telemetry
data/                           sample log in the output format
tests/                          pytest suite
pyproject.toml                  package metadata + pytest config
Dockerfile                      non-root container build
```

## Design Trade-offs & Limitations
- **Point thermal sensor vs. radiometric camera:** Point temperature readings flag thermal hotspots cleanly without needing a FLIR camera, so `bbox` is intentionally `null` (`None`) on hotspot records rather than fabricated.
- **Hardware vs. simulation fields:** Serial CSV lines (`temp1,temp2,humidity,gas_ppm,motion`) do not include flight-controller altitude or battery yet, so hardware rows log `altitude_m` and `battery_pct` as `None` (empty CSV cells) and parse `gas_ppm` as `float`.
- **CLAHE + Canny heuristic:** Keeps inference fast on CPU without labeled training data, but shadows, paint lines, or rough textures on real concrete will trigger false positives until thresholds are calibrated or replaced by a trained segmenter.
- **Next steps:** Thermal image fusion, MAVLink altitude/battery integration, GPS geotagging, and a learned crack segmenter.

## License

MIT - see [LICENSE](LICENSE).
