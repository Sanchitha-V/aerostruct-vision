import csv
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from src.defect_segmentation import DefectSegmentationEngine
from src.telemetry_fusion import TelemetryManager

NOPORT = "/dev/does-not-exist"  # keep tests independent of attached hardware
SEG = dict(crack_min_area=80, hotspot_temp_c=55.0, severity_max=5)


def test_clean_frame_and_normal_temp_is_normal():
    r = DefectSegmentationEngine(**SEG).analyze_surface(app.synthetic_frame(False), 30.0)
    assert r == {"defects": [], "max_severity": 0, "status": "NORMAL"}


def test_crack_is_detected_with_bbox_and_bounded_severity():
    r = DefectSegmentationEngine(**SEG).analyze_surface(app.synthetic_frame(True), 30.0)
    cracks = [d for d in r["defects"] if d["type"] == "SURFACE_CRACK"]
    assert cracks and all(1 <= d["severity"] <= 5 and len(d["bbox"]) == 4 for d in cracks)
    assert r["status"] == "ANOMALY_DETECTED"


def test_hotspot_thresholds_and_no_fake_bbox():
    seg = DefectSegmentationEngine(**SEG)
    assert seg.analyze_surface(None, 55.0)["status"] == "NORMAL"  # must exceed, not equal
    warm = seg.analyze_surface(None, 58.0)["defects"][0]
    hot = seg.analyze_surface(None, 62.5)["defects"][0]
    assert (warm["severity"], hot["severity"]) == (4, 5)
    assert warm["bbox"] is None and hot["type"] == "THERMAL_HOTSPOT"


def test_severity_cap_and_threshold_configurable():
    seg = DefectSegmentationEngine(crack_min_area=10, hotspot_temp_c=40.0, severity_max=3)
    assert seg.analyze_surface(None, 50.0)["max_severity"] == 3
    assert seg._crack_severity(10**6) == 3 and seg._crack_severity(1) == 1


def test_env_values_are_used(monkeypatch):
    monkeypatch.setenv("THERMAL_HOTSPOT_TEMP_C", "70")
    assert DefectSegmentationEngine().analyze_surface(None, 62.5)["status"] == "NORMAL"


def test_simulated_telemetry_is_seeded_and_has_expected_keys():
    a, b = TelemetryManager(NOPORT, seed=1, allow_simulation=True), TelemetryManager(NOPORT, seed=1, allow_simulation=True)
    assert a.read_telemetry() == b.read_telemetry()
    assert a.source == "simulation"
    assert {"temp_point_1", "ambient_hum", "gas_ppm", "altitude_m"} <= set(a.read_telemetry())


def test_simulation_disabled_without_hardware_raises():
    with pytest.raises(RuntimeError):
        TelemetryManager(serial_port=NOPORT, allow_simulation=False)


class FakeSerial:
    def __init__(self, line):
        self.line = line

    def readline(self):
        return self.line


def test_hardware_line_parsing_and_bad_line_fallback():
    t = TelemetryManager(NOPORT, allow_simulation=True, seed=0)
    t.ser = FakeSerial(b"31.5,33.0,41.2,320,1\n")
    r = t.read_telemetry()
    assert (r["temp_point_1"], r["gas_ppm"], r["source"]) == (31.5, 320.0, "hardware")
    t.ser = FakeSerial(b"garbage\n")
    assert t.read_telemetry()["source"] == "simulation"  # falls back when allowed
    strict = TelemetryManager(NOPORT, allow_simulation=True, seed=0)
    strict.ser, strict.allow_simulation = FakeSerial(b"garbage\n"), False
    assert "error" in strict.read_telemetry()


def test_mission_logs_expected_defects_and_csv_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("SERIAL_PORT", NOPORT)
    out = tmp_path / "log.csv"
    rows = app.run_mission(5, seed=3, out_path=str(out))
    assert rows[2]["defect_type"] == "SURFACE_CRACK" and rows[3]["defect_type"] == "THERMAL_HOTSPOT"
    assert rows[3]["severity"] == 5 and rows[0]["defect_type"] == "NONE"
    with out.open() as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == app.LOG_COLUMNS and len(list(reader)) == 5


def test_sample_csv_matches_log_schema():
    sample_csv = Path(__file__).resolve().parents[1] / "data" / "sample_inspection_telemetry.csv"
    with sample_csv.open() as fh:
        assert csv.DictReader(fh).fieldnames == app.LOG_COLUMNS


def test_serial_autodetect_picks_first_port(monkeypatch):
    opened = {}

    class Port:
        device = "/dev/ttyFAKE0"

    fake_serial = types.ModuleType("serial")
    fake_serial.Serial = lambda port, baud, timeout: opened.update(port=port, baud=baud) or FakeSerial(b"")
    tools = types.ModuleType("serial.tools")
    list_ports = types.ModuleType("serial.tools.list_ports")
    list_ports.comports = lambda: [Port()]
    tools.list_ports, fake_serial.tools = list_ports, tools
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    monkeypatch.setitem(sys.modules, "serial.tools", tools)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", list_ports)

    t = TelemetryManager(serial_port="auto", baud_rate=19200)
    assert opened == {"port": "/dev/ttyFAKE0", "baud": 19200} and t.source == "hardware"


def test_empty_inputs_grayscale_and_combined_defects():
    seg = DefectSegmentationEngine(**SEG)
    assert seg.analyze_surface(None, None)["status"] == "NORMAL"
    assert seg.analyze_surface(np.empty((0, 0, 3), np.uint8), None)["status"] == "NORMAL"
    gray_crack = cv2.cvtColor(app.synthetic_frame(True), cv2.COLOR_BGR2GRAY)
    combined = seg.analyze_surface(gray_crack, 62.5)
    types_found = {d["type"] for d in combined["defects"]}
    assert types_found == {"SURFACE_CRACK", "THERMAL_HOTSPOT"}


def test_telemetry_close_releases_serial():
    closed = {"done": False}

    class ClosableSerial(FakeSerial):
        def close(self):
            closed["done"] = True

    t = TelemetryManager(NOPORT, allow_simulation=True, seed=0)
    t.ser = ClosableSerial(b"")
    t.close()
    assert closed["done"] and t.source == "simulation"


def test_validation_and_bgra_and_none_temp_mission(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        DefectSegmentationEngine(severity_max=0)
    with pytest.raises(ValueError):
        TelemetryManager(NOPORT, baud_rate=0)

    bgra = cv2.cvtColor(app.synthetic_frame(True), cv2.COLOR_BGR2BGRA)
    assert DefectSegmentationEngine(**SEG).analyze_surface(bgra, 30.0)["status"] == "ANOMALY_DETECTED"

    monkeypatch.setattr(TelemetryManager, "read_telemetry", lambda self: {"source": "hardware", "error": "no valid reading"})
    monkeypatch.setenv("SERIAL_PORT", NOPORT)
    rows = app.run_mission(2, seed=1, out_path=str(tmp_path / "none_temp.csv"))
    assert len(rows) == 2 and rows[0]["temp_point_1"] is None


def test_nan_telemetry_and_bad_env_rejected(monkeypatch):
    strict = TelemetryManager(NOPORT, allow_simulation=True, seed=0)
    strict.ser, strict.allow_simulation = FakeSerial(b"nan,30.0,40.0,300,1\n"), False
    assert "error" in strict.read_telemetry()
    strict.ser = FakeSerial(b"30.0,30.0,-5.0,300,1\n")
    assert "error" in strict.read_telemetry()

    with pytest.raises(ValueError):
        DefectSegmentationEngine(**SEG).analyze_surface(None, float("nan"))

    float_crack = app.synthetic_frame(True).astype(np.float32)
    assert DefectSegmentationEngine(**SEG).analyze_surface(float_crack, 30.0)["status"] == "ANOMALY_DETECTED"

    monkeypatch.setenv("BAUD_RATE", "invalid")
    with pytest.raises(ValueError, match="BAUD_RATE"):
        TelemetryManager(NOPORT)

