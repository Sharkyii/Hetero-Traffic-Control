"""
evaluate_flight.py — Head-to-head evaluation of signal controllers and driver models on one drone flight.

Model variants (MODEL_NAMES):
  baseline_fixed_time   Fixed-time round robin: 20 s green + 6 s all-red per arm, global calibrated IDM.
  baseline_max_pressure Classic max-pressure (acyclic, 2-20 s green, fixed 6 s all-red), global calibrated IDM.
  model1_h_qc_mpc       H-QC-MPC (queue clearing + event-driven box clearance), global calibrated IDM.
  model2_vehicle_online_learner
                        H-QC-MPC + per-driver IDM parameters estimated online by the EKF from each real
                        driver's observed car following in the drone data.

The three controllers share the same driver model, so comparing them measures the controller.
Model 1 vs Model 2 share the same controller, so comparing them measures driver-model fidelity
(which one reproduces the real crossings better), not a traffic-control improvement.

Original description:
  Model 1: H-QC-MPC (Heterogeneous Queue-Clearing Max-Pressure Controller)
           - Dynamic polygon box clearance (eliminates static 6s all-red delay)
           - Exhaustive queue service (holds green until queued platoon completely clears)
           - PCU-weighted pressure routing
           - Anti-starvation safety preemption

  Model 2: VehicleOnlineLearner (H-QC-MPC + Online Self-Optimizing Dual-EKF Vehicle Learner)
           - Online Bayesian estimation of microscopic IDM driving parameters (T_i, a_max^(i), s0_i)
           - Rapid adaptation to heterogeneous driving styles (aggressive vs cautious)
           - Real-time parameter trajectory logging

Saves, per model, into results/logs/single_flight/<source>/<model>/ (or --log-dir):
  - metrics.json, simulation_log.json, parameter_trajectories.json (Model 2 only)
  and results/logs/single_flight/<source>/comparison_summary.json

Usage:
  python experiments/evaluate_flight.py --source flight_dji003_21_8 --frames 400
"""

import os
from types import SimpleNamespace
import sys
import math
import json
import argparse
import numpy as np
from collections import defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)


from simulation.config import (
    PIXELS_PER_METER, METERS_PER_PIXEL, DT, FPS,
    VEHICLE_PARAMS, FORCES_ENABLED, STOP_BUFFER_METERS,
    ENTRY_ROADS, EXIT_ROADS, WIDTH, HEIGHT,
    px_per_frame_to_mps, desired_speed_mps,
)
from simulation.real_observations import build_real_observations
from controllers.signal_schedule import FixedTimeController
from controllers.baseline_max_pressure import HeterogeneousMaxPressureController
from simulation.data_loader import DataLoader
from models.potential_fields import compute_all_forces
from models.idm import apply_idm
from models.vehicle_classifier import classify_vehicle, classify_track
import simulation.road_geometry as RT
from calibration import param_profile

from controllers.max_pressure import (
    HeteroQueueClearingController,
    ENTRY_ROADS, ALL_EXITS, DEFAULT_PCU_WEIGHTS
)
from models.vehicle_learner import VehicleOnlineLearner
from simulation.road_geometry import (
    is_point_in_polygon, calculate_road_direction, make_car, clear_forces,
    _clamp_to_boundary, _strip_collision_forces, _resolve_collision_positions,
    _clip_movement_for_collision, sim_step,
)


def load_roads():
    json_path = os.path.join(ROOT_DIR, "data", "metadata", "intersection_roads.json")
    if not os.path.exists(json_path):
        json_path = os.path.join(ROOT_DIR, "picked_roads.json")
    data = json.load(open(json_path))
    roads = {r["road"]: r for r in data if r["road"] != "middle"}
    middle = next((r for r in data if r["road"] == "middle"), None)
    return roads, middle



def which_road(x, y, roads, allowed=None):
    for num, r in roads.items():
        if allowed is not None and num not in allowed:
            continue
        if is_point_in_polygon((x, y), r["polygon"]):
            return num
    return None


def resolve_dataset_paths(source_name, root="data/trajectories"):
    """
    Finds the CSV dataset for the chosen flight. data/trajectories_v2 (rebuilt without
    pedestrians and with every vehicle, see data/rebuild_trajectories.py) is used when present;
    set HTC_TRAJECTORIES=v1 to use the original data/trajectories files.
    """
    if os.environ.get("HTC_TRAJECTORIES", "v2") != "v1":
        candidate_v2 = os.path.join(ROOT_DIR, "data", "trajectories_v2", f"{source_name}.csv")
        if os.path.exists(candidate_v2):
            return candidate_v2
    candidate_clean = os.path.join(ROOT_DIR, "data", "trajectories", f"{source_name}.csv")
    if os.path.exists(candidate_clean):
        return candidate_clean
    candidate_new = os.path.join(ROOT_DIR, "segments_new_versions", source_name, "full_data.csv")
    if os.path.exists(candidate_new):
        return candidate_new
    candidate_old = os.path.join(ROOT_DIR, "segments", source_name, "full_data.csv")
    if os.path.exists(candidate_old):
        return candidate_old
    raise FileNotFoundError(f"Cannot find trajectory CSV dataset for source '{source_name}'.")



REAL_EXITS_CACHE_VERSION = 2


def compute_real_exits(csv_path, source, turning_movements_path, cfg, offset):
    import csv
    if not os.path.exists(turning_movements_path) or not os.path.exists(csv_path):
        return {}
    cache_path = os.path.join(os.path.dirname(csv_path), f".cache_real_exits_{source}.json")
    # The cache is valid only for the same inputs and geometry; anything else is recomputed.
    st_tm, st_csv = os.stat(turning_movements_path), os.stat(csv_path)
    cache_key = {"version": REAL_EXITS_CACHE_VERSION,
                 "inputs": [st_tm.st_size, int(st_tm.st_mtime), st_csv.st_size, int(st_csv.st_mtime)],
                 "offset": [round(float(o), 6) for o in offset]}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                raw = json.load(f)
            if raw.get("key") == cache_key:
                return {int(k): (v[0], v[1]) for k, v in raw["exits"].items()}
        except Exception:
            pass
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    tracks = defaultdict(list)
    for r in rows:
        tracks[int(r["track_id"])].append(r)

    tm = json.load(open(turning_movements_path)).get(source, {}).get("entry_exit_by_track", {})
    real_exits = {}
    for tid_str, (entry, exit_) in tm.items():
        tid = int(tid_str)
        if exit_ is None or tid not in tracks:
            continue
        dest_road = exit_
        if dest_road not in cfg:
            continue
        rc = cfg[dest_road]
        stop_left = rc["stop_left"]
        lat_vec = rc["lateral_vec"]
        lat_w2 = float(np.dot(lat_vec, lat_vec))
        if lat_w2 < 1e-4:
            continue

        pts_m = np.array([[(float(r["x"]) + offset[0]) * METERS_PER_PIXEL,
                           (float(r["y"]) + offset[1]) * METERS_PER_PIXEL] for r in tracks[tid]])
        dists = []
        for pt in pts_m:
            t = np.clip(np.dot(pt - stop_left, lat_vec) / lat_w2, 0.0, 1.0)
            proj = stop_left + t * lat_vec
            dists.append(np.linalg.norm(pt - proj))
        min_idx = np.argmin(dists)
        if dists[min_idx] < 3.0:
            s_exit = float(np.dot(pts_m[min_idx] - stop_left, lat_vec) / lat_w2)
            real_exits[tid] = (dest_road, float(np.clip(s_exit, 0.05, 0.95)))
        else:
            real_exits[tid] = (dest_road, None)

    try:
        with open(cache_path, "w") as f:
            json.dump({"key": cache_key, "exits": {str(k): list(v) for k, v in real_exits.items()}}, f)
    except Exception:
        pass
    return real_exits


def build_road_config(roads, offset):
    cfg = {}
    for num, r in roads.items():
        poly = r["polygon"]
        red_line = r["redLine"]
        direction = calculate_road_direction(poly, red_line)

        if num in [1, 3, 5, 7]:
            direction = -direction

        shifted = [(p[0] + offset[0], p[1] + offset[1]) for p in poly]
        all_edges = [
            (np.array(shifted[i]) * METERS_PER_PIXEL,
             np.array(shifted[(i + 1) % len(shifted)]) * METERS_PER_PIXEL)
            for i in range(len(shifted))
        ]
        boundaries = []
        for p1, p2 in all_edges:
            edge_vec = p2 - p1
            n = np.linalg.norm(edge_vec)
            if n < 1e-9:
                continue
            alignment = abs(float(np.dot(edge_vec / n, direction)))
            if alignment > 0.5:
                boundaries.append((p1, p2))

        road_projs = [p[0] * direction[0] + p[1] * direction[1] for p in poly]
        raw_max_proj = max(road_projs)

        rl_shifted = [(p[0] + offset[0], p[1] + offset[1]) for p in red_line]
        stop_p1 = np.array(rl_shifted[0]) * METERS_PER_PIXEL
        stop_p2 = np.array(rl_shifted[1]) * METERS_PER_PIXEL
        rl_mid_shifted = np.mean(rl_shifted, axis=0)
        stop_line_proj_m = (rl_mid_shifted[0] * direction[0] + rl_mid_shifted[1] * direction[1]) * METERS_PER_PIXEL

        v_right = np.array([-direction[1], direction[0]])
        if np.dot(stop_p2 - stop_p1, v_right) > 0:
            stop_left, stop_right = stop_p1, stop_p2
        else:
            stop_left, stop_right = stop_p2, stop_p1
        lateral_vec = stop_right - stop_left

        cfg[num] = {
            "direction": direction,
            "boundaries": boundaries,
            "polygon": poly,
            "polygon_m": [np.array(p) * METERS_PER_PIXEL for p in shifted],
            "red_line": red_line,
            "raw_max_proj": raw_max_proj,
            "stop_p1": stop_p1,
            "stop_p2": stop_p2,
            "stop_left": stop_left,
            "stop_right": stop_right,
            "lateral_vec": lateral_vec,
            "lane_width_m": float(np.linalg.norm(lateral_vec)),
            "stop_line_proj_m": stop_line_proj_m,
        }
    return cfg


MODEL_NAMES = [
    "baseline_fixed_time",
    "baseline_max_pressure",
    "model1_h_qc_mpc",
    "model2_vehicle_online_learner",
]

# Shared signal bounds so the controllers differ only in their logic, not their limits.
MAX_GREEN_FRAMES = 80        # 20 s cap (H-QC-MPC anti-starvation ceiling)
FIXED_CLEARANCE_FRAMES = 24  # 6 s IRC all-red


def choose_destination(traj_exit, tm_entry, straight_exit):
    """
    Exit road (and lateral exit position s in [0, 1]) for a vehicle crossing its stop line.

    traj_exit: exit road the real vehicle actually reached in the trajectories (None if it
               did not reach one during the recording); same definition as the ground truth.
    tm_entry:  (exit_road, s or None) from turning_movements.json, or None. That file names
               an ENTRY road as the exit for 8-20% of tracks and disagrees with the trajectory
               for 8-21%; such cars drove into oncoming queues, never arrived and deadlocked
               the box. It is a fallback only, and only when it names a real exit road.
    straight_exit: straight-ahead exit, used when neither source gives an exit road.
    """
    if traj_exit in ALL_EXITS:
        s = tm_entry[1] if (tm_entry and tm_entry[0] == traj_exit and tm_entry[1] is not None) else 0.5
        return traj_exit, s
    if tm_entry and tm_entry[0] in ALL_EXITS:
        return tm_entry[0], (tm_entry[1] if tm_entry[1] is not None else 0.5)
    return straight_exit, 0.5


def _real_heading(loader, tid: int, frame: int, min_move_m: float = 0.3):
    """Unit direction of the real vehicle's motion just before `frame` (up to 2 s back), or None."""
    recs = loader.cars_by_id.get(tid, [])
    now = next((r for r in recs if r["frame_num"] == frame), None)
    if now is None:
        return None
    for r in reversed(recs):
        if r["frame_num"] >= frame or r["frame_num"] < frame - 8:
            continue
        d = np.array([now["x"] - r["x"], now["y"] - r["y"]]) * METERS_PER_PIXEL
        n = float(np.linalg.norm(d))
        if n >= min_move_m:
            return d / n
    return None


_FLIGHT_CACHE = {}


def load_flight(source: str, cache: bool = False) -> SimpleNamespace:
    """
    Everything a simulation of one flight reads from disk: road geometry (roads, middle, offset,
    cfg), the trajectories (loader, csv_path), and the real ground truth (real_obs,
    real_crossings, real_exits). With cache=True the result is kept for later calls in this
    process (keyed by the CSV actually used).
    """
    csv_path = resolve_dataset_paths(source)
    key = (source, csv_path)
    if cache and key in _FLIGHT_CACHE:
        return _FLIGHT_CACHE[key]
    roads, middle = load_roads()
    loader = DataLoader(csv_path)

    all_pts = [p for r in roads.values() for p in r["polygon"]]
    if middle:
        all_pts += middle["polygon"]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    offset = (-min(xs) + 40, -min(ys) + 40)

    cfg = build_road_config(roads, offset)
    tm_path = os.path.join(ROOT_DIR, "data", "metadata", "turning_movements.json")
    if not os.path.exists(tm_path):
        tm_path = os.path.join(ROOT_DIR, "turning_movements.json")
    real_exits = compute_real_exits(csv_path, source, tm_path, cfg, offset)
    real_obs, real_crossings = build_real_observations(loader, roads, cfg,
                                                        middle["polygon"] if middle else None)
    fd = SimpleNamespace(source=source, csv_path=csv_path, roads=roads, middle=middle, loader=loader,
                         offset=offset, cfg=cfg, real_exits=real_exits, real_obs=real_obs,
                         real_crossings=real_crossings)
    if cache:
        _FLIGHT_CACHE[key] = fd
    return fd


class FrameView(SimpleNamespace):
    """Live simulation state after one frame (see iter_flight). Positions: car.pos in metres
    in the shifted frame; original drone pixels = car.pos * PIXELS_PER_METER - offset."""


def make_controller(model_name: str, max_green_frames: int = None):
    cap = MAX_GREEN_FRAMES if max_green_frames is None else int(max_green_frames)
    min_hold = min(8, cap)
    if model_name == "baseline_fixed_time":
        return FixedTimeController(entry_roads=ENTRY_ROADS, green_frames=cap,
                                   clearance_frames=FIXED_CLEARANCE_FRAMES)
    if model_name == "baseline_max_pressure":
        return HeterogeneousMaxPressureController(
            entry_roads=ENTRY_ROADS, exit_roads=ALL_EXITS, pcu_weights=DEFAULT_PCU_WEIGHTS,
            min_green_frames=min_hold, max_green_frames=cap,
            clearance_frames=FIXED_CLEARANCE_FRAMES, mode='acyclic')
    if model_name in ("model1_h_qc_mpc", "model2_vehicle_online_learner"):
        return HeteroQueueClearingController(
            entry_roads=ENTRY_ROADS, exit_roads=ALL_EXITS, pcu_weights=DEFAULT_PCU_WEIGHTS,
            min_hold_frames=min_hold, max_starvation_frames=cap,
            starvation_pcu_threshold=10.0, min_clearance_frames=2)
    raise ValueError(f"Unknown model '{model_name}'. Expected one of {MODEL_NAMES}")


def simulate_model(model_name: str, source: str = "flight_dji003_21_8",
                   max_frames: int = None, profile_path: str = None, progress: bool = True,
                   max_green_frames: int = None):
    """
    Simulates one model variant (see MODEL_NAMES) on one drone flight.
    max_frames=None simulates the whole recording.
    Returns (metrics, sim_log, param_trajectories).
    """
    gen = iter_flight(model_name, source, max_frames, profile_path, progress=progress,
                      max_green_frames=max_green_frames)
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value


def iter_flight(model_name: str, source: str = "flight_dji003_21_8",
                max_frames: int = None, profile_path: str = None, progress: bool = True,
                max_green_frames: int = None, start_frame: int = 0, controller=None,
                apply_profile: bool = True, cache_data: bool = False):
    """
    apply_profile=False keeps the parameter values already live on the modules instead of
    loading a profile file. cache_data=True reuses the flight's loaded data (load_flight) across
    calls in this process, for many short runs on the same flight; the data is only read.

    start_frame > 0 starts the simulation from the real state at that frame of the video:
    every vehicle then on an entry road is placed at its real position and speed, and every
    vehicle then inside the junction box continues across it to its real exit. With the
    online learner, each seeded driver is first updated on its real observations before
    start_frame. `controller` replaces the model's own signal controller (e.g. a replay of
    the real signal); it needs active_arm, phase_state and step(**kwargs).

    Generator form of simulate_model, the single simulation loop shared by the benchmark,
    the comparison-video renderer and the interactive visualizer. Yields a FrameView after
    every simulated frame; its return value (StopIteration.value) is
    (metrics, sim_log, param_trajectories).
    """
    # 1. Apply calibrated parameter profile (apply_profile=False: keep the values already live
    #    on the modules, e.g. a calibration candidate set with calibration.param_space.apply)
    if not apply_profile:
        pass
    elif profile_path and os.path.exists(profile_path):
        param_profile.apply_from_file(profile_path)
    elif os.path.exists(os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")):
        param_profile.apply_from_file(os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json"))
    elif os.path.exists(os.path.join(ROOT_DIR, "calibration", "profiles", "calibrated_hetero.json")):
        param_profile.apply_from_file(os.path.join(ROOT_DIR, "calibration", "profiles", "calibrated_hetero.json"))
    elif os.path.exists(os.path.join(ROOT_DIR, "params_profiles", "calibrated_new_versions.json")):
        param_profile.apply_from_file(os.path.join(ROOT_DIR, "params_profiles", "calibrated_new_versions.json"))

    fd = load_flight(source, cache=cache_data)
    roads, middle, loader, offset, cfg = fd.roads, fd.middle, fd.loader, fd.offset, fd.cfg
    real_exits, real_obs, real_crossings = fd.real_exits, fd.real_obs, fd.real_crossings

    if controller is None:
        controller = make_controller(model_name, max_green_frames=max_green_frames)
    start_frame = int(start_frame or 0)

    learner = None
    if model_name == "model2_vehicle_online_learner":
        learner = VehicleOnlineLearner(learning_rate=1.0)

    cars = []
    sim_frame = start_frame
    dt_sim = 1.0 / 4.0

    # Metrics Telemetry
    spawn_frames = {}
    completed_trip_frames = {}
    stopped_frames_per_car = {}
    vehicle_classes = {}
    collided_pairs = set()
    discharged_counts = {'small': 0, 'medium': 0, 'large': 0}
    speeds_recorded = []
    queue_history_by_arm = {r: [] for r in ENTRY_ROADS}

    # Frame-by-frame simulation log
    sim_log = []
    param_trajectories = defaultdict(list)

    frames_left = max(0, loader.max_frame + 1 - start_frame)
    total_frames = frames_left if max_frames is None else min(max_frames, frames_left)
    spawned_ids = set()
    # Real observations before start_frame, per driver, to warm-start the online learner.
    warm_obs = defaultdict(list)
    if start_frame > 0 and model_name == "model2_vehicle_online_learner":
        for f in sorted(k for k in real_obs if k < start_frame):
            for t_id, o in real_obs[f].items():
                warm_obs[t_id].append(o)
    ekf_updates = 0

    for step_idx in range(total_frames):
        # 1. Spawn new vehicles
        new_records = loader.get_cars_for_frame(sim_frame)
        for r in new_records:
            tid = int(r["track_id"])
            # Spawn each real vehicle once, at its first frame on an entry road. Without the
            # spawned_ids check a vehicle that finished in the simulation was re-spawned at its
            # real position on the next frame, and parked (static) vehicles drove off as traffic.
            if tid in spawned_ids or tid in loader.static_ids:
                continue
            orig_x, orig_y = float(r["x"]), float(r["y"])
            road_num = which_road(orig_x, orig_y, roads, allowed=ENTRY_ROADS)
            seed_mode = None  # 'box' / 'slip': placed mid-crossing at a mid-video start
            if road_num is None:
                # Starting mid-video: a vehicle already crossing (inside the box, or on a
                # slip road) keeps crossing to its real exit road.
                rc_mid = real_crossings.get(tid) if (step_idx == 0 and start_frame > 0) else None
                if not (rc_mid and rc_mid.get("exit_road") in cfg and rc_mid.get("exit_frame") is not None
                        and rc_mid["entry_frame"] < sim_frame <= rc_mid["exit_frame"]):
                    continue
                if rc_mid.get("used_box", True):
                    if not (middle and is_point_in_polygon((orig_x, orig_y), middle["polygon"])):
                        continue
                    seed_mode = "box"
                else:
                    if which_road(orig_x, orig_y, roads) is not None:  # already on its exit road
                        continue
                    seed_mode = "slip"
                road_num = rc_mid["entry_road"]

            # True size of the vehicle (length, width in px), corrected for the detector's
            # axis-aligned boxes; the raw box of the spawn frame is only a fallback.
            raw_w, raw_h = loader.true_size.get(tid) or (float(r.get("w", r.get("width", 20))),
                                                         float(r.get("h", r.get("height", 40))))
            v_class = classify_track(loader, tid, raw_w, raw_h)  # annotated type, else by length
            vp = VEHICLE_PARAMS[v_class]
            rc = cfg[road_num]

            raw_spd = float(r.get("robust_speed", r.get("speed", 0.0)))  # px/frame
            init_spd = float(np.clip(px_per_frame_to_mps(raw_spd), 0.0,
                                     px_per_frame_to_mps(vp['desired_speed'])))

            # make_car adds the offset itself; passing shifted coords here put every car
            # 40.7 m west / 9.5 m north of its real road (offset applied twice).
            car = make_car(tid, orig_x, orig_y,
                           rc["direction"] * init_spd,
                           vp['desired_speed'], max(raw_w, raw_h), min(raw_w, raw_h),
                           offset[0], offset[1], rc["direction"], vp)
            car.current_road = road_num
            car.entry_road = road_num
            car.state = 'entry'
            car.dest_road = None
            car.vehicle_class = v_class
            car.track_id = tid

            # Slip-road vehicles: the real driver reached its exit without entering the
            # junction box (free left turn, or turn into the other half of the same arm;
            # 22-31% of real crossings). They ignore the signal and follow their real path.
            rc_real = real_crossings.get(tid)
            car.free_turn = bool(rc_real and rc_real.get("used_box") is False)
            if car.free_turn:
                car.slip_dest = rc_real["exit_road"]
                car.slip_path_m = [np.array([(px + offset[0]) * METERS_PER_PIXEL,
                                             (py + offset[1]) * METERS_PER_PIXEL])
                                   for px, py in rc_real["slip_path_px"]]
                car.slip_start_proj = float(np.dot(car.slip_path_m[0], rc["direction"]))

            # Model 2: register into online learner
            if learner is not None:
                car.custom_params = learner.register_vehicle(
                    veh_id=tid,
                    veh_class=v_class,
                    length_px=max(raw_w, raw_h),
                    width_px=min(raw_w, raw_h),
                    meters_per_pixel=METERS_PER_PIXEL,
                    v_entry_m_s=init_spd,
                )
                param_trajectories[tid].append({
                    "frame": sim_frame,
                    "T": float(car.custom_params.get("IDM_T", car.custom_params.get("idm_T", 0.8))),
                    "a_max": float(car.custom_params.get("IDM_A", car.custom_params.get("idm_a", 0.7))),
                    "s0": float(car.custom_params.get("IDM_S0", car.custom_params.get("idm_s0", 0.3))),
                })
                # Starting mid-video: let the learner first see this driver's real history.
                for v_obs, g_obs, dv_obs, a_obs in warm_obs.get(tid, ()):
                    car.custom_params = learner.update_vehicle(
                        veh_id=tid, v=v_obs, v0=desired_speed_mps(car), g=g_obs,
                        dv=dv_obs, observed_accel=a_obs)

            if seed_mode is not None:
                # Mid-crossing: start with the real heading, not the entry road's direction.
                hd = _real_heading(loader, tid, sim_frame)
                if hd is not None:
                    car.theta = math.atan2(hd[1], hd[0])
                    car.vel = hd * init_spd
                    car.target_dir = hd.copy()
                if seed_mode == "box":
                    dest, s_exit = choose_destination(rc_real.get("exit_road"), real_exits.get(tid),
                                                      rc_real.get("exit_road"))
                    entrance_point_m = (cfg[dest]["stop_p1"] + cfg[dest]["stop_p2"]) / 2.0
                    RT.start_transit(car, dest, entrance_point_m, cfg, s_override=s_exit,
                                     sim_frame=sim_frame, start_dir=hd)
                else:
                    RT.start_slip_transit(car, car.slip_dest, car.slip_path_m, cfg,
                                          sim_frame=sim_frame, start_dir=hd)

            cars.append(car)
            spawned_ids.add(tid)
            spawn_frames[tid] = sim_frame
            vehicle_classes[tid] = v_class

        # 2. Build Queues & Road Buckets
        by_road = {num: [] for num in cfg}
        for car in cars:
            if car.active and car.state == 'entry' and car.current_road in by_road:
                by_road[car.current_road].append(car)

        # 3. Model 2 Online EKF Updates
        # The learner observes the REAL driver with the same track id in the drone data
        # (speed, gap and closing speed to its real leader, and its real acceleration) and
        # updates that driver's IDM parameters; the simulated vehicle then drives with them.
        # Only frames where the real driver is car-following on an entry approach are used.
        if learner is not None:
            frame_obs = real_obs.get(sim_frame, {})
            for c in cars:
                if not (c.active and c.state == 'entry' and c.current_road in ENTRY_ROADS):
                    continue
                o = frame_obs.get(c.track_id)
                if o is None:
                    continue
                v_obs, g_obs, dv_obs, a_obs = o
                updated_params = learner.update_vehicle(
                    veh_id=c.track_id,
                    v=v_obs,
                    v0=desired_speed_mps(c),
                    g=g_obs,
                    dv=dv_obs,
                    observed_accel=a_obs,
                )
                c.custom_params = updated_params
                ekf_updates += 1
                if step_idx % 4 == 0:  # sample every second
                    param_trajectories[c.track_id].append({
                        "frame": sim_frame,
                        "T": float(updated_params.get("IDM_T", 0.8)),
                        "a_max": float(updated_params.get("IDM_A", 0.7)),
                        "s0": float(updated_params.get("IDM_S0", 0.3)),
                    })

        # 4. Controller Phase Step (Exhaustive Queue Service + Dynamic Box Clearance)
        # Slip-road vehicles never enter the box, so they must not hold the clearance phase.
        active_transit_cars = [c for c in cars if c.active and c.state == 'transit'
                               and not getattr(c, 'free_turn', False)]
        box_occupied = (len(active_transit_cars) > 0)

        queue_hetero = {r: defaultdict(int) for r in ENTRY_ROADS}
        approach_hetero = {r: defaultdict(int) for r in ENTRY_ROADS}
        exit_hetero = {r: defaultdict(int) for r in ALL_EXITS}

        for car in cars:
            if not car.active:
                continue
            v_cls = getattr(car, 'vehicle_class', 'medium')
            if car.state == 'entry' and car.current_road in ENTRY_ROADS:
                rc = cfg[car.current_road]
                dir_ = rc["direction"]
                proj = np.dot(car.pos, dir_)
                d_to_stop = rc["stop_line_proj_m"] - proj
                spd = float(np.linalg.norm(car.vel))
                if spd < 0.8:
                    queue_hetero[car.current_road][v_cls] += 1
                elif d_to_stop <= 14.0:
                    approach_hetero[car.current_road][v_cls] += 1
            elif car.current_road in ALL_EXITS:
                exit_hetero[car.current_road][v_cls] += 1

        if isinstance(controller, HeteroQueueClearingController):
            controller.step(queue_data=queue_hetero, approach_data=approach_hetero,
                            exit_data=exit_hetero, box_occupied=box_occupied)
        else:
            controller.step(queue_data=queue_hetero, approach_data=approach_hetero,
                            exit_data=exit_hetero)

        current_green_road = controller.active_arm
        is_clearing = (controller.phase_state == 'clearance')
        queue_lengths = {r: sum(queue_hetero[r].values()) for r in ENTRY_ROADS}
        for r in ENTRY_ROADS:
            queue_history_by_arm[r].append(queue_lengths.get(r, 0))

        # 5. Physics & Forces
        for road_num, road_cars in by_road.items():
            rc = cfg[road_num]
            dir_ = rc["direction"]
            road_is_green = (road_num == current_green_road and not is_clearing)

            for car in road_cars:
                spd = float(np.linalg.norm(car.vel))
                speeds_recorded.append(spd)
                if spd < 0.2:
                    stopped_frames_per_car[car.track_id] = stopped_frames_per_car.get(car.track_id, 0) + 1

                px = car.pos * PIXELS_PER_METER
                orig = (px[0] - offset[0], px[1] - offset[1])
                car_proj = orig[0] * dir_[0] + orig[1] * dir_[1]
                clear_forces(car)
                compute_all_forces(car, [c for c in road_cars if c is not car],
                                   rc["boundaries"], FORCES_ENABLED,
                                   red_light=(not road_is_green), car_proj=car_proj,
                                   stop_line=(rc["stop_p1"], rc["stop_p2"]),
                                   road_direction=dir_)
                road_dir = dir_ / (np.linalg.norm(dir_) + 1e-9)
                road_lat = np.array([-road_dir[1], road_dir[0]])
                f_lat = np.dot(car.F_total, road_lat) * road_lat
                f_fwd = max(100.0, np.dot(car.F_drive, road_dir)) * road_dir
                car.F_steer = f_fwd + f_lat

        # 6. IDM Car Following
        # Only vehicles crossing the box are crossing threats. Including entry-state cars made
        # exit-road cars brake for oncoming traffic on the other half of the same divided road.
        crossing_pool_cars = [c for c in cars if c.active and c.state == 'transit']
        for road_num, road_cars in by_road.items():
            rc = cfg[road_num]
            red_light = not (road_num == current_green_road and not is_clearing)
            apply_idm(road_cars, road_direction=rc["direction"],
                      stop_line_proj=rc["stop_line_proj_m"], red_light=red_light, dt=dt_sim,
                      crossing_pool=crossing_pool_cars)

        # 7. Kinematic Update
        move_snapshot_by_road = {rn: [(c, c.pos.copy(), c.radius) for c in rc_cars]
                                 for rn, rc_cars in by_road.items()}
        for car in cars:
            if not car.active or car.state != 'entry':
                continue
            rc = cfg[car.current_road]
            spd = float(np.linalg.norm(car.vel))
            base_road_angle = math.atan2(rc["direction"][1], rc["direction"][0])

            if car.current_road in ENTRY_ROADS:
                if spd > 1e-4:
                    desired_angle = math.atan2(car.F_steer[1], car.F_steer[0])
                    ang_diff = math.atan2(math.sin(desired_angle - base_road_angle),
                                          math.cos(desired_angle - base_road_angle))
                    ang_diff = np.clip(ang_diff, -math.radians(5.0), math.radians(5.0))
                    desired_angle = base_road_angle + ang_diff
                    err = math.atan2(math.sin(desired_angle - car.theta),
                                     math.cos(desired_angle - car.theta))
                    if abs(err) > math.radians(0.5):
                        max_turn = float(np.clip(spd * math.radians(1.0) + math.radians(0.3),
                                                 math.radians(0.2), math.radians(1.0)))
                        w = float(np.clip(err * 0.18, -max_turn, max_turn))
                        car.theta += w

                theta_dev = math.atan2(math.sin(car.theta - base_road_angle),
                                       math.cos(car.theta - base_road_angle))
                if abs(theta_dev) > math.radians(5.0):
                    car.theta = base_road_angle + np.clip(theta_dev, -math.radians(5.0), math.radians(5.0))
            else:
                # Exit road: straighten out along the road (at most 12 deg per 0.25 s step).
                theta_dev = math.atan2(math.sin(car.theta - base_road_angle),
                                       math.cos(car.theta - base_road_angle))
                car.theta -= float(np.clip(theta_dev, -math.radians(12.0), math.radians(12.0)))

            delta = np.array([spd * math.cos(car.theta), spd * math.sin(car.theta)]) * dt_sim
            others = [(pos, r) for c2, pos, r in move_snapshot_by_road.get(car.current_road, []) if c2 is not car]
            t = _clip_movement_for_collision(car.pos, delta, car.radius, others)
            car.pos += delta * t
            car.vel = np.array([spd * math.cos(car.theta), spd * math.sin(car.theta)])

            # Deactivate vehicles that drive beyond exit roads (prevents ghost car CPU bloat)
            orig = (car.pos[0] * PIXELS_PER_METER - offset[0],
                    car.pos[1] * PIXELS_PER_METER - offset[1])
            proj = orig[0] * rc["direction"][0] + orig[1] * rc["direction"][1]
            left_road = proj > rc["raw_max_proj"] + 50 or not is_point_in_polygon(orig, rc["polygon"])
            if car.current_road not in ENTRY_ROADS:
                if left_road:
                    car.active = False
                    if learner is not None:
                        learner.deregister_vehicle(car.track_id)
                continue

        # 6. Stop Line Crossings -> Enter Transit
        for road_num in ENTRY_ROADS:
            rc = cfg[road_num]
            dir_ = rc["direction"]
            for car in list(by_road[road_num]):
                proj = np.dot(car.pos, dir_)
                if getattr(car, "free_turn", False):
                    if proj >= min(car.slip_start_proj, rc["stop_line_proj_m"]):
                        by_road[road_num].remove(car)
                        RT.start_slip_transit(car, car.slip_dest, car.slip_path_m, cfg, sim_frame=sim_frame)
                    continue
                if proj >= rc["stop_line_proj_m"] and (road_num != current_green_road or is_clearing):
                    # Red is a hard stop: only the green arm may enter the box. A car that could not
                    # brake in time (or was first seen past the line) is held at the stop line.
                    car.pos = car.pos - dir_ * (proj - (rc["stop_line_proj_m"] - 0.05))
                    car.vel = np.zeros(2)
                    continue
                if proj >= rc["stop_line_proj_m"]:
                    car.state = 'crossing'
                    discharged_counts[car.vehicle_class] += 1
                    by_road[road_num].remove(car)

                    ROUTES = {
                        2: {"straight": 5, "left": 3, "right": 7},
                        4: {"straight": 7, "left": 5, "right": 1},
                        6: {"straight": 1, "left": 7, "right": 3},
                        8: {"straight": 3, "left": 1, "right": 5}
                    }
                    r_opts = ROUTES.get(road_num, {"straight": 5})
                    dest, s_exit = choose_destination(
                        (real_crossings.get(car.track_id) or {}).get("exit_road"),
                        real_exits.get(car.track_id), r_opts["straight"])

                    if dest is not None and dest in cfg:
                        entrance_point_m = (cfg[dest]["stop_p1"] + cfg[dest]["stop_p2"]) / 2.0
                        RT.start_transit(car, dest, entrance_point_m, cfg, s_override=s_exit, sim_frame=sim_frame)
                    else:
                        car.active = False
                        if learner is not None:
                            learner.deregister_vehicle(car.track_id)

        for road_cars in by_road.values():
            _resolve_collision_positions(road_cars)

        # 7. Transit Simulation & Arrival
        middle_boundaries = []
        transit_cars = [c for c in cars if c.active and c.state == 'transit']
        just_arrived = []
        for car in transit_cars:
            # Arrive only in the second half of the path, so a path that clips the exit road's
            # polygon near its start does not hand the car over facing the wrong way.
            if (getattr(car, "transit_path_idx", 0) >= len(car.transit_path) // 2
                    and RT.check_arrival(car, cfg[car.dest_road]["polygon_m"])):
                dest_rc = cfg[car.dest_road]
                car.current_road = car.dest_road
                car.state = 'entry'
                car.target_dir = dest_rc["direction"].copy()
                just_arrived.append(car)
                completed_trip_frames[car.track_id] = sim_frame - spawn_frames.get(car.track_id, sim_frame)

        active_transit = [c for c in cars if c.active and c.state == 'transit']
        RT.step_transit(active_transit, middle_boundaries, FORCES_ENABLED, all_cars=cars, ghost_leaders=just_arrived)

        # Collision audit (unique colliding vehicle pairs with true physical overlap)
        for i in range(len(active_transit)):
            for j in range(i + 1, len(active_transit)):
                c1, c2 = active_transit[i], active_transit[j]
                d = np.linalg.norm(c1.pos - c2.pos)
                if d < (c1.radius + c2.radius) * 0.5:
                    pair = (min(c1.track_id, c2.track_id), max(c1.track_id, c2.track_id))
                    collided_pairs.add(pair)

        # Frame log
        sim_log.append({
            "step": step_idx,
            "sim_frame": sim_frame,
            "green_road": current_green_road,
            "is_clearing": is_clearing,
            "transit_count": len(active_transit),
            "queues": queue_lengths,
            "active_cars_total": len(cars),
        })

        cars = [c for c in cars if c.active]
        sim_frame += 1

        yield FrameView(
            step=step_idx, sim_frame=sim_frame, total_frames=total_frames, cars=cars,
            controller=controller, learner=learner, offset=offset, roads=roads, middle=middle,
            cfg=cfg, loader=loader, real_crossings=real_crossings,
            transit_count=len(active_transit), box_occupied=box_occupied,
            completed=len(completed_trip_frames), queues=queue_lengths,
        )

        # Live Progress Reporting every 25 frames
        if progress and ((step_idx + 1) % 25 == 0 or (step_idx + 1) == total_frames):
            cur_completed = len(completed_trip_frames)
            cur_pcu = sum(DEFAULT_PCU_WEIGHTS.get(vehicle_classes.get(tid, 'medium'), 1.0) for tid in completed_trip_frames)
            cur_clear_saved = getattr(controller, "saved_clearance_frames", 0) * dt_sim
            print(f"      [{model_name}] Step {step_idx+1:3d}/{total_frames} ({(step_idx+1)/total_frames*100:4.1f}%) | Active: {len(cars):2d} | Queues: {sum(queue_lengths.values()):2d} | Completed: {cur_completed:2d} ({cur_pcu:.1f} PCU) | Saved Clear: {cur_clear_saved:.1f}s", flush=True)

    # Aggregate Metrics Calculation
    completed_tids = list(completed_trip_frames.keys())
    n_completed = len(completed_tids)
    total_pcu = sum(DEFAULT_PCU_WEIGHTS.get(vehicle_classes.get(tid, 'medium'), 1.0) for tid in completed_tids)

    delays = [completed_trip_frames[tid] * dt_sim for tid in completed_tids]
    stopped = [stopped_frames_per_car.get(tid, 0) * dt_sim for tid in completed_tids]
    saved_clearance = getattr(controller, "saved_clearance_frames", 0) * dt_sim

    avg_speed = float(np.mean(speeds_recorded)) if speeds_recorded else 0.0

    # 1. Queue dynamics per arm & network stability (Lioris 2016 Proof Metrics)
    mean_queue_by_arm = {r: float(np.mean(queue_history_by_arm[r])) if queue_history_by_arm[r] else 0.0 for r in ENTRY_ROADS}
    max_queue_by_arm = {r: int(np.max(queue_history_by_arm[r])) if queue_history_by_arm[r] else 0 for r in ENTRY_ROADS}
    all_q_samples = [q for arm_q in queue_history_by_arm.values() for q in arm_q]
    overall_mean_queue = float(np.mean(all_q_samples)) if all_q_samples else 0.0
    overall_max_queue = int(np.max(all_q_samples)) if all_q_samples else 0

    # 2. Travel time distribution & delay percentiles
    p95_trip_time_s = float(np.percentile(delays, 95)) if delays else 0.0
    max_trip_time_s = float(np.max(delays)) if delays else 0.0
    stopped_count = sum(1 for tid in completed_tids if stopped_frames_per_car.get(tid, 0) * dt_sim >= 1.0)
    percent_vehicles_stopped = float((stopped_count / max(1, n_completed)) * 100.0) if n_completed > 0 else 0.0

    # 3. Hourly throughput flow rates (HCM saturation flow normalization)
    duration_s = total_frames * dt_sim
    duration_h = duration_s / 3600.0 if duration_s > 0 else (1.0 / 3600.0)
    throughput_pcu_per_hour = float(total_pcu / duration_h)
    throughput_veh_per_hour = float(n_completed / duration_h)

    # 4. Signal & Phase dynamics (Novel H-QC-MPC Contribution)
    mean_green_duration_s = float(np.mean([h[1] * dt_sim for h in controller.phase_history])) if controller.phase_history else 0.0
    cycle_count = getattr(controller, 'cycle_count', controller.total_phase_switches // max(1, len(controller.entry_roads)))
    early_cutoffs = getattr(controller, 'early_cutoffs', getattr(controller, 'preemption_events', 0))
    elastic_extensions = getattr(controller, 'extensions', 0)

    # 5. Time in system for EVERY spawned vehicle. Trip-time metrics above only cover vehicles
    #    that finished inside the window, so a model that finishes fewer (slow) vehicles looks
    #    faster. Here an unfinished vehicle counts the time it has spent so far.
    end_frame = sim_frame
    time_in_system = [
        (completed_trip_frames[tid] if tid in completed_trip_frames else end_frame - f0) * dt_sim
        for tid, f0 in spawn_frames.items()
    ]
    n_spawned = len(spawn_frames)

    # 6. Ground truth from the drone recording over the same frames and the same vehicles
    #    (non-static, first seen on an entry road).
    #    With start_frame > 0 only vehicles that enter after the start, or that were seeded
    #    into the simulation at the start, are compared; time is counted from the start.
    real_in_window = {t: c for t, c in real_crossings.items()
                      if c["entry_frame"] < end_frame
                      and (c["entry_frame"] >= start_frame or t in spawn_frames)}
    real_done = {t: c for t, c in real_in_window.items()
                 if c["exit_frame"] is not None and c["exit_frame"] < end_frame}
    real_trip = [(c["exit_frame"] - max(c["entry_frame"], start_frame)) * dt_sim for c in real_done.values()]
    real_tis = [((c["exit_frame"] if t in real_done else end_frame) - max(c["entry_frame"], start_frame)) * dt_sim
                for t, c in real_in_window.items()]
    real_pcu = sum(DEFAULT_PCU_WEIGHTS.get(c.get("vehicle_class") or classify_vehicle(c["w"], c["h"]), 1.0)
                   for c in real_done.values())

    def _pct_err(sim_v, real_v):
        return float((sim_v - real_v) / real_v * 100.0) if real_v else None

    if hasattr(controller, 'R_hat'):
        turning_ratios_r_hat = {
            f"arm_{r}": {f"exit_{e}": round(float(controller.R_hat[r][e]), 4) for e in controller.exit_roads}
            for r in controller.entry_roads
        }
    else:
        turning_ratios_r_hat = None

    metrics = {
        "model_name": model_name,
        "dataset_source": source,
        "simulated_frames": total_frames,
        "duration_seconds": duration_s,
        "duration_hours": duration_h,

        # Throughput & Discharge Flow (Lioris 2016 / HCM standards)
        "completed_vehicles": n_completed,
        "completed_pcu": total_pcu,
        "throughput_veh_per_hour": throughput_veh_per_hour,
        "throughput_pcu_per_hour": throughput_pcu_per_hour,
        "class_breakdown": discharged_counts,

        # All spawned vehicles (finished + still in the network at the end)
        "spawned_vehicles": n_spawned,
        "unfinished_vehicles": n_spawned - n_completed,
        "mean_time_in_system_s": float(np.mean(time_in_system)) if time_in_system else 0.0,
        "total_time_in_system_veh_h": float(np.sum(time_in_system) / 3600.0),

        # Ground truth: what actually happened in the drone recording (same window, same vehicles)
        "real_spawned_vehicles": len(real_in_window),
        "real_completed_vehicles": len(real_done),
        "real_completed_pcu": float(real_pcu),
        "real_mean_trip_time_s": float(np.mean(real_trip)) if real_trip else 0.0,
        "real_mean_time_in_system_s": float(np.mean(real_tis)) if real_tis else 0.0,
        "completed_vehicles_error_pct": _pct_err(n_completed, len(real_done)),
        "mean_time_in_system_error_pct": _pct_err(float(np.mean(time_in_system)) if time_in_system else 0.0,
                                                  float(np.mean(real_tis)) if real_tis else 0.0),

        # Delay & travel time, FINISHED VEHICLES ONLY (biased when completion counts differ)
        "mean_trip_time_s": float(np.mean(delays)) if delays else 0.0,
        "p95_trip_time_s": p95_trip_time_s,
        "max_trip_time_s": max_trip_time_s,
        "mean_stopped_s": float(np.mean(stopped)) if stopped else 0.0,
        "percent_vehicles_stopped": percent_vehicles_stopped,
        "average_speed_m_s": avg_speed,

        # Queue Dynamics & Stability (Core Lioris 2016 Proof Metric)
        "mean_queue_by_arm": mean_queue_by_arm,
        "max_queue_by_arm": max_queue_by_arm,
        "overall_mean_queue": overall_mean_queue,
        "overall_max_queue": overall_max_queue,
        "mean_queue": overall_mean_queue,
        "max_queue": overall_max_queue,

        # Signal Timing & Dynamic Clearance (Novel H-QC-MPC Contribution)
        "cycle_count": cycle_count,
        "phase_switches": controller.total_phase_switches,
        "mean_green_duration_s": mean_green_duration_s,
        "early_cutoffs_count": early_cutoffs,
        "elastic_extensions_count": elastic_extensions,
        "saved_clearance_s": saved_clearance,

        # Adaptive Turning Movement Estimation Matrix (The "Adaptive" in Adaptive MP)
        "adaptive_turning_ratios_R_hat": turning_ratios_r_hat,

        # Safety & Conflict Check
        "in_junction_collisions": len(collided_pairs),
    }

    if learner is not None:
        stats = learner.get_summary_stats()
        stats["total_registered"] = len(learner.vehicles) + len(learner.history)
        stats["total_updates"] = ekf_updates
        metrics["learner_stats"] = stats

    return metrics, sim_log, param_trajectories


def main():
    parser = argparse.ArgumentParser(description="Evaluate signal controllers and driver models on one drone flight.")
    parser.add_argument("--source", default="flight_dji003_21_8", help="Flight dataset source (default: flight_dji003_21_8)")
    parser.add_argument("--frames", type=int, default=None, help="Frames to simulate (default: the whole recording)")
    parser.add_argument("--profile", default="calibration/profiles/universal_profile.json", help="Calibrated parameter profile")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES, help="Model variants to run")
    parser.add_argument("--log-dir", default=None, help="Root directory for saving logs (default: results/logs/single_flight)")
    args = parser.parse_args()

    profile = args.profile if os.path.isabs(args.profile) else os.path.join(ROOT_DIR, args.profile)
    base_log_dir = os.path.join(ROOT_DIR, args.log_dir) if args.log_dir else os.path.join(ROOT_DIR, "results", "logs", "single_flight")
    print(f"\nDataset: {args.source} | frames: {args.frames or 'full recording'} | profile: {profile}", flush=True)

    results = {}
    for i, name in enumerate(args.models, 1):
        print(f"\n[{i}/{len(args.models)}] Simulating {name} ...", flush=True)
        metrics, sim_log, params = simulate_model(name, source=args.source, max_frames=args.frames, profile_path=profile)
        out = os.path.join(base_log_dir, args.source, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        with open(os.path.join(out, "simulation_log.json"), "w") as f:
            json.dump(sim_log, f, indent=2)
        if params:
            with open(os.path.join(out, "parameter_trajectories.json"), "w") as f:
                json.dump(params, f, indent=2)
        results[name] = metrics

    with open(os.path.join(base_log_dir, args.source, "comparison_summary.json"), "w") as f:
        json.dump({"dataset": args.source, "profile": profile, "models": results}, f, indent=2)

    any_m = next(iter(results.values()))
    rows = [
        ("Duration (s)", "duration_seconds", "{:.1f}", None),
        ("Vehicles spawned", "spawned_vehicles", "{}", "real_spawned_vehicles"),
        ("Vehicles completed (entry->exit)", "completed_vehicles", "{}", "real_completed_vehicles"),
        ("PCU completed", "completed_pcu", "{:.1f}", "real_completed_pcu"),
        ("Mean time in system, all veh (s)", "mean_time_in_system_s", "{:.1f}", "real_mean_time_in_system_s"),
        ("Mean trip time, finished only (s)", "mean_trip_time_s", "{:.1f}", "real_mean_trip_time_s"),
        ("Mean stopped time, finished (s)", "mean_stopped_s", "{:.1f}", None),
        ("Mean queue (veh)", "overall_mean_queue", "{:.1f}", None),
        ("Phase switches", "phase_switches", "{}", None),
        ("Mean green (s)", "mean_green_duration_s", "{:.1f}", None),
        ("Clearance saved vs 6 s (s)", "saved_clearance_s", "{:.1f}", None),
        ("Collisions (>50% overlap)", "in_junction_collisions", "{}", None),
    ]
    short = {"baseline_fixed_time": "FixedTime", "baseline_max_pressure": "MaxPress",
             "model1_h_qc_mpc": "HQC(M1)", "model2_vehicle_online_learner": "HQC+EKF(M2)"}
    header = f"{'Metric':<36}" + "".join(f"{short[n]:>13}" for n in results) + f"{'REAL':>10}"
    print("\n" + header + "\n" + "-" * len(header))
    for label, key, fmt, real_key in rows:
        line = f"{label:<36}" + "".join(f"{fmt.format(results[n].get(key, 0)):>13}" for n in results)
        line += f"{fmt.format(any_m[real_key]):>10}" if real_key else f"{'':>10}"
        print(line)
    print()


if __name__ == "__main__":
    main()
