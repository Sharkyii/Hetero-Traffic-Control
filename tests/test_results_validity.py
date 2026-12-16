"""
Regression tests for the bugs that invalidated the October 2026 benchmark:
  - calibrated IDM parameters were written to models.idm.IDM_* but the simulator read DEFAULT_IDM_*
  - drone speeds (pixels per frame) were treated as pixels per second (4x too slow)
  - the EKF learner was fed observed_accel = 0 because car.acc never existed
  - the benchmark had no fixed-time baseline
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models.idm as idm
import simulation.road_geometry as RT
from calibration import param_space
from controllers.signal_schedule import FixedTimeController
from simulation.config import FPS, METERS_PER_PIXEL, px_per_frame_to_mps, desired_speed_mps
from simulation.real_observations import build_real_observations


def _car(x, v=0.0):
    return SimpleNamespace(
        track_id=int(x), pos=np.array([float(x), 0.0]), vel=np.array([float(v), 0.0]),
        radius=1.0, length_px=22.0, width_px=11.0, theta=0.0, target_dir=np.array([1.0, 0.0]),
        active=True, stopped_frames=0, stopped_at_line=False, v_desired=15.0, custom_params={},
    )


def test_calibrated_idm_values_reach_the_simulator():
    saved = param_space.capture()
    try:
        speeds = {}
        for t_headway in (0.5, 2.0):
            param_space.apply({"idm.IDM_T": t_headway})
            follower, leader = _car(0.0, v=4.0), _car(12.0, v=4.0)
            idm.apply_idm([follower, leader], road_direction=np.array([1.0, 0.0]),
                          stop_line_proj=1e6, red_light=False, dt=0.25)
            speeds[t_headway] = float(np.linalg.norm(follower.vel))
        # A longer calibrated headway must make the follower brake harder.
        assert speeds[2.0] < speeds[0.5]
        param_space.apply({"idm.IDM_A": 1.7})
        assert idm.compute_idm_acceleration(0.0, 5.0, 100.0, 0.0) > 1.6  # free road ~ a_max
    finally:
        param_space.apply(saved)


def test_transit_uses_live_idm_acceleration():
    saved = param_space.capture()
    try:
        param_space.apply({"idm.IDM_A": 3.0})
        assert RT.idm_mod.IDM_A == 3.0
    finally:
        param_space.apply(saved)


def test_speed_units_are_pixels_per_frame():
    assert abs(px_per_frame_to_mps(11.0) - FPS) < 1e-9          # 11 px = 1 m, per 0.25 s frame
    assert abs(desired_speed_mps(SimpleNamespace(v_desired=15.0)) - 15.0 * METERS_PER_PIXEL * FPS) < 1e-9


def test_fixed_time_controller_cycles_round_robin():
    c = FixedTimeController(green_frames=8, clearance_frames=4)
    served = []
    for _ in range(4 * 12):
        if c.phase_state == 'green' and c.phase_elapsed == 0:
            served.append(c.active_arm)
        c.step()
    assert served[:4] == [2, 4, 6, 8]
    assert not c.is_green(2) or c.active_arm == 2


def test_real_observations_use_the_real_leader():
    """Two real vehicles on road 2, one behind the other; the follower is accelerating."""
    roads = {2: {"polygon": [(-100, -50), (1000, -50), (1000, 50), (-100, 50)]}}
    cfg = {2: {"direction": np.array([1.0, 0.0])}}
    frames = {}
    for f in range(4):
        frames[f] = [
            {"track_id": 1, "x": 0.0 + 4 * f + 0.5 * f * f, "y": 0.0, "w": 22.0, "h": 11.0,
             "robust_speed": 4.0 + f},                         # follower, speeding up 1 px/frame each frame
            {"track_id": 2, "x": 120.0 + 4 * f, "y": 0.0, "w": 22.0, "h": 11.0,
             "robust_speed": 4.0},                             # leader, constant speed
        ]
    loader = SimpleNamespace(cars_by_frame=frames, static_ids=set())
    obs, crossings = build_real_observations(loader, roads, cfg)
    v, gap, dv, a = obs[2][1]
    assert 2 not in obs[2]                                      # the leader has no leader
    assert abs(v - px_per_frame_to_mps(6.0)) < 1e-9
    assert abs(dv - (px_per_frame_to_mps(6.0) - px_per_frame_to_mps(4.0))) < 1e-9
    assert abs(a - px_per_frame_to_mps(1.0) * FPS) < 1e-9       # +1 px/frame per frame
    expected_gap = ((120 + 8) - (0 + 8 + 2)) * METERS_PER_PIXEL - 22 * METERS_PER_PIXEL
    assert abs(gap - expected_gap) < 1e-6
    assert crossings[1]["entry_road"] == 2 and crossings[1]["exit_road"] is None


# --- Junction-model regressions (December 2026 rework) -----------------------------------

def _transit_car(tid, x, y, heading_deg, entry_frame, length=4.0, width=1.8, v=2.0):
    th = np.radians(heading_deg)
    d = np.array([np.cos(th), np.sin(th)])
    car = RT.make_car(tid, x / METERS_PER_PIXEL, y / METERS_PER_PIXEL, tuple(d * v), 15.0,
                      length / METERS_PER_PIXEL, width / METERS_PER_PIXEL, 0.0, 0.0, d)
    car.theta = th
    car.state, car.in_transit, car.dest_road, car.free_turn = "transit", True, tid, False
    car.transit_path = np.array([[x, y]]) + np.linspace(0, 30, 40)[:, None] * d
    car.transit_path_idx, car.transit_s, car.transit_entry_frame = 0, 0.5, entry_frame
    return car


def test_make_car_applies_the_offset_once():
    """make_car adds the offset itself; callers must pass raw drone pixels."""
    car = RT.make_car(1, 500.0, 300.0, (0.0, 0.0), 15.0, 22.0, 11.0, -448.0, -105.0, np.array([1.0, 0.0]))
    back = car.pos / METERS_PER_PIXEL - np.array([-448.0, -105.0])
    assert np.allclose(back, [500.0, 300.0])


def test_collision_radius_is_half_the_width():
    car = RT.make_car(1, 0.0, 0.0, (0.0, 0.0), 15.0, 44.0, 20.0, 0.0, 0.0, np.array([1.0, 0.0]))
    assert abs(car.radius - 0.5 * 20.0 * METERS_PER_PIXEL) < 1e-9


def test_no_yield_to_a_vehicle_beside_or_behind():
    """Lower-priority car must keep moving when the priority car is beside it, not ahead."""
    late = _transit_car(1, 0.0, 0.0, 0, entry_frame=10)
    beside = _transit_car(2, 0.5, 3.0, 90, entry_frame=1)          # 3 m to the side
    behind = _transit_car(3, -3.0, 0.0, 90, entry_frame=1)         # behind
    RT.step_transit([late, beside, behind], [], {}, dt=0.25)
    assert np.linalg.norm(late.vel) > 1.0


def test_yield_to_a_priority_vehicle_in_the_path():
    late = _transit_car(1, 0.0, 0.0, 0, entry_frame=10)
    ahead = _transit_car(2, 3.0, 0.0, 90, entry_frame=1)           # crossing right in front
    RT.step_transit([late, ahead], [], {}, dt=0.25)
    assert np.linalg.norm(late.vel) < 0.5


def test_vehicle_already_in_the_priority_path_goes_first():
    """A lower-priority car sitting in the priority car's path must not stop and wait
    for it (the priority car cannot drive through it): this deadlocked the box."""
    prio = _transit_car(1, 0.0, 0.0, 0, entry_frame=1)
    blocker = _transit_car(2, 3.0, -0.5, 60, entry_frame=10)       # in prio's path, prio not in its path
    RT.step_transit([prio, blocker], [], {}, dt=0.25)
    assert np.linalg.norm(blocker.vel) > 1.0


def test_grazing_contact_slides_instead_of_stopping():
    move = RT._slide_move(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 0.9, [(np.array([1.5, 1.2]), 0.9)])
    assert move[0] > 0.3                                            # keeps going past the neighbour
    assert np.linalg.norm(np.array([0.0, 0.0]) + move - [1.5, 1.2]) >= 1.8 - 1e-6  # without overlapping


def test_slip_road_and_box_traffic_do_not_interact():
    a = _transit_car(1, 0.0, 0.0, 0, entry_frame=10)
    b = _transit_car(2, 3.0, 0.0, 90, entry_frame=1)
    b.free_turn = True
    RT.step_transit([a, b], [], {}, dt=0.25)
    assert np.linalg.norm(a.vel) > 1.0


def test_destination_prefers_the_real_trajectory_exit():
    from experiments.evaluate_flight import choose_destination
    assert choose_destination(5, (6, 0.3), 5) == (5, 0.5)          # entry-road "exit" from the file is ignored
    assert choose_destination(5, (5, 0.3), 3) == (5, 0.3)          # agreeing file supplies the lateral position
    assert choose_destination(None, (2, 0.3), 5) == (5, 0.5)       # file names an entry road -> straight ahead
    assert choose_destination(None, (7, None), 5) == (7, 0.5)
    assert choose_destination(None, None, 3) == (3, 0.5)


def test_real_crossings_record_box_use_and_slip_path():
    roads = {2: {"polygon": [(0, 0), (100, 0), (100, 20), (0, 20)]},
             1: {"polygon": [(0, 40), (100, 40), (100, 60), (0, 60)]}}
    box = [(110, 0), (200, 0), (200, 60), (110, 60)]
    cfg = {2: {"direction": np.array([1.0, 0.0])}}
    frames = {0: [{"track_id": 1, "x": 50, "y": 10, "w": 20, "h": 10, "robust_speed": 3},   # slip: 2 -> 1 directly
                  {"track_id": 2, "x": 90, "y": 10, "w": 20, "h": 10, "robust_speed": 3}],  # via the box
              1: [{"track_id": 1, "x": 50, "y": 30, "w": 20, "h": 10, "robust_speed": 3},
                  {"track_id": 2, "x": 150, "y": 30, "w": 20, "h": 10, "robust_speed": 3}],
              2: [{"track_id": 1, "x": 50, "y": 50, "w": 20, "h": 10, "robust_speed": 3},
                  {"track_id": 2, "x": 90, "y": 50, "w": 20, "h": 10, "robust_speed": 3}]}
    loader = SimpleNamespace(cars_by_frame=frames, static_ids=set())
    _, cr = build_real_observations(loader, roads, cfg, box)
    assert cr[1]["exit_road"] == 1 and cr[1]["used_box"] is False
    assert cr[1]["slip_path_px"][0] == (50.0, 10.0) and cr[1]["slip_path_px"][-1] == (50.0, 50.0)
    assert cr[2]["used_box"] is True and "slip_path_px" not in cr[2]
