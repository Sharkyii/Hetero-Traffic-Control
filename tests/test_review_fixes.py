"""Tests for the 2026-12-17 review fixes: true vehicle size, length classes, max-pressure formula."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.config import PIXELS_PER_METER
from simulation.data_loader import estimate_true_size
from models.vehicle_classifier import classify_vehicle
from controllers.baseline_max_pressure import HeterogeneousMaxPressureController


def _axis_aligned_track(length_m, width_m, angle_deg, n=20, step_px=6.0):
    """Track of a vehicle driving straight at angle_deg, seen as axis-aligned boxes."""
    L, W = length_m * PIXELS_PER_METER, width_m * PIXELS_PER_METER
    th = math.radians(angle_deg)
    c, s = abs(math.cos(th)), abs(math.sin(th))
    w, h = L * c + W * s, L * s + W * c
    return [{"x": i * step_px * math.cos(th), "y": i * step_px * math.sin(th), "w": w, "h": h}
            for i in range(n)]


def test_true_size_recovered_on_diagonal_road():
    # A 4.2 x 1.8 m car on a 30 deg road: the raw box is about 4.5 x 3.7 m.
    track = _axis_aligned_track(4.2, 1.8, 30.0)
    raw_w_m = track[0]["w"] / PIXELS_PER_METER
    assert raw_w_m > 4.4
    L, W = estimate_true_size(track)
    assert abs(L / PIXELS_PER_METER - 4.2) < 0.05
    assert abs(W / PIXELS_PER_METER - 1.8) < 0.05


def test_true_size_axis_aligned_and_parked_fallback():
    L, W = estimate_true_size(_axis_aligned_track(2.0, 0.8, 90.0))
    assert abs(L / PIXELS_PER_METER - 2.0) < 1e-6 and abs(W / PIXELS_PER_METER - 0.8) < 1e-6
    parked = [{"x": 0.0, "y": 0.0, "w": 30.0, "h": 12.0} for _ in range(10)]
    assert estimate_true_size(parked) == (30.0, 12.0)


def test_classes_follow_vehicle_length():
    px = PIXELS_PER_METER
    assert classify_vehicle(1.8 * px, 0.8 * px) == "small"     # two-wheeler
    assert classify_vehicle(2.6 * px, 1.3 * px) == "medium"    # auto-rickshaw
    assert classify_vehicle(1.7 * px, 4.2 * px) == "medium"    # car (dimensions in any order)
    assert classify_vehicle(10.0 * px, 2.5 * px) == "large"    # bus


def test_max_pressure_counts_upstream_queue_once():
    ctrl = HeterogeneousMaxPressureController()
    queues = {2: 8, 4: 0, 6: 0, 8: 0}
    exits = {1: 2, 3: 2, 5: 2, 7: 2}
    p = ctrl.calculate_hetero_pressures(queues, approach_data=None, exit_data=exits)
    downstream = sum(ctrl.R_hat[2][m] * exits[m] for m in ctrl.exit_roads)
    assert np.isclose(p[2]["total_pressure"], 8 - downstream)
    assert p[4]["total_pressure"] == 0.0


def test_rebuild_reads_top_level_items_and_drops_pedestrians(tmp_path):
    """The export's categories block can hold its own empty "items" list; only the top-level
    items are frames. Pedestrian tracks are dropped, vehicles keep their type."""
    import json as _json
    from data.rebuild_trajectories import convert
    export = {
        "info": {},
        "categories": {"label": {"labels": [{"name": "Car"}, {"name": "Pedestrian"}]},
                       "points": {"items": []}},
        "items": [
            {"id": f"frame_{f:06d}", "annotations": [
                {"type": "bbox", "label_id": 0, "attributes": {"track_id": 1}, "bbox": [10.0 + 4 * f, 5.0, 30.0, 14.0]},
                {"type": "bbox", "label_id": 1, "attributes": {"track_id": 2}, "bbox": [50.0, 5.0 + f, 6.0, 5.0]},
            ]} for f in range(4)
        ],
    }
    path = tmp_path / "export.json"
    path.write_text(_json.dumps(export, indent=2))
    rows, track_type = convert(str(path), {"0": "4-Wheeler", "1": "Pedestrian"})
    assert track_type == {1: "4-Wheeler", 2: "Pedestrian"}
    assert {r["track_id"] for r in rows} == {1}
    assert [r["frame_num"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["x"] == 25.0 and rows[0]["vehicle_type"] == "4-Wheeler"
    assert abs(rows[1]["robust_speed"] - 4.0) < 1e-9


def test_class_comes_from_annotated_vehicle_type():
    from types import SimpleNamespace
    from models.vehicle_classifier import classify_track
    px = PIXELS_PER_METER
    loader = SimpleNamespace(vehicle_type={1: "3-Wheeler", 2: "Bus"},
                             true_size={1: (1.5 * px, 0.8 * px), 3: (1.5 * px, 0.8 * px)})
    assert classify_track(loader, 1) == "medium"   # annotation wins over a short measured length
    assert classify_track(loader, 2) == "large"
    assert classify_track(loader, 3) == "small"    # no annotation: by true length
