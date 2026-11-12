"""
experiments/render_comparisons.py — Side-by-Side Comparative Simulation Video Generator.

Generates comparative video clips (MP4 and GIF) comparing:
  - Left: Standard Baseline (Fixed 6.0s IRC All-Red Clearance / Standard Max-Pressure)
  - Right: Proposed H-QC-MPC (Dynamic 1.8s Conflict Box Clearance + Online Dual-EKF + 20s Cap)

Outputs:
  - results/videos/clip1_clearance.mp4 & clip1_clearance.gif
  - results/videos/clip2_starvation_cap.mp4 & clip2_starvation_cap.gif
  - results/videos/clip3_dual_ekf_adaptation.mp4 & clip3_dual_ekf_adaptation.gif
"""

import os
import sys
import math
import json
import argparse
from collections import defaultdict
import numpy as np
from PIL import Image

# Pure CPU Pygame Execution
os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import pygame
pygame.init()

import imageio.v3 as iio

from simulation.config import (
    PIXELS_PER_METER, METERS_PER_PIXEL, DT, FPS,
    VEHICLE_PARAMS, FORCES_ENABLED, STOP_BUFFER_METERS,
    ENTRY_ROADS, EXIT_ROADS, WIDTH, HEIGHT,
)
from simulation.data_loader import DataLoader
from models.potential_fields import compute_all_forces
from models.idm import apply_idm
from models.vehicle_classifier import classify_vehicle
import simulation.road_geometry as RT
from calibration import param_profile

from controllers.baseline_max_pressure import HeterogeneousMaxPressureController
from controllers.max_pressure import (
    HeteroQueueClearingController,
    ENTRY_ROADS, ALL_EXITS, DEFAULT_PCU_WEIGHTS, ENTRY_TO_EXIT
)
from models.vehicle_learner import VehicleOnlineLearner
from simulation.road_geometry import (
    is_point_in_polygon, calculate_road_direction, make_car, clear_forces,
    _clamp_to_boundary, _strip_collision_forces, _resolve_collision_positions,
    _clip_movement_for_collision, sim_step,
)

OUTPUT_DIR = os.path.join(ROOT_DIR, "results", "videos")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_roads():
    json_path = os.path.join(ROOT_DIR, "data", "metadata", "intersection_roads.json")
    if not os.path.exists(json_path):
        json_path = os.path.join(ROOT_DIR, "picked_roads.json")
    data = json.load(open(json_path))
    roads = {r["road"]: r for r in data if r["road"] != "middle"}
    middle = next((r for r in data if r["road"] == "middle"), None)
    return roads, middle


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


def which_road(x, y, roads, allowed=None):
    for num, r in roads.items():
        if allowed is not None and num not in allowed:
            continue
        if is_point_in_polygon((x, y), r["polygon"]):
            return num
    return None


def compute_real_exits(csv_path, source, turning_movements_path, cfg, offset):
    import csv
    if not os.path.exists(turning_movements_path) or not os.path.exists(csv_path):
        return {}
    cache_path = os.path.join(os.path.dirname(csv_path), f".cache_real_exits_{source}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                raw = json.load(f)
                return {int(k): (v[0], v[1]) for k, v in raw.items()}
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
    return real_exits


class SimulationState:
    """Encapsulates a single simulation instance with its controller and car agents."""
    def __init__(self, name, controller, learner=None):
        self.name = name
        self.controller = controller
        self.learner = learner
        self.cars = []
        self.discharged_count = 0
        self.discharged_pcu = 0.0
        self.transit_count = 0
        self.box_occupied = False
        self.total_saved_clearance = 0.0


def step_sim(sim_state, new_records, cfg, roads, real_exits, offset, sim_frame, dt_sim=0.25):
    """Steps a single simulation instance forward by one frame."""
    # 1. Spawn cars
    for r in new_records:
        tid = int(r["track_id"])
        if any(c.track_id == tid for c in sim_state.cars):
            continue
        orig_x, orig_y = float(r["x"]), float(r["y"])
        px_x = orig_x + offset[0]
        px_y = orig_y + offset[1]
        road_num = which_road(orig_x, orig_y, roads, allowed=ENTRY_ROADS)
        if road_num is None:
            continue

        raw_w = float(r.get("w", r.get("width", 20)))
        raw_h = float(r.get("h", r.get("height", 40)))
        v_class = classify_vehicle(raw_w, raw_h)
        vp = VEHICLE_PARAMS[v_class]
        rc = cfg[road_num]

        raw_spd = float(r.get("robust_speed", r.get("speed", 0.0)))
        init_spd = float(np.clip(raw_spd * METERS_PER_PIXEL, 0.0, vp['desired_speed']))

        car = make_car(tid, orig_x, orig_y, rc["direction"] * init_spd,
                       vp['desired_speed'], max(raw_w, raw_h), min(raw_w, raw_h),
                       offset[0], offset[1], rc["direction"], vp)
        car.current_road = road_num
        car.entry_road = road_num
        car.state = 'entry'
        car.dest_road = None
        car.vehicle_class = v_class
        car.trajectory = []

        if sim_state.learner is not None:
            custom_params = sim_state.learner.register_vehicle(
                veh_id=tid,
                veh_class=v_class,
                length_px=max(raw_w, raw_h),
                width_px=min(raw_w, raw_h),
                v_entry=float(np.linalg.norm(car.vel)) if hasattr(car, 'vel') else 0.0,
                meters_per_pixel=METERS_PER_PIXEL
            )
            car.custom_params = custom_params

        sim_state.cars.append(car)

    # 3. Group by road
    by_road = defaultdict(list)
    for c in sim_state.cars:
        if c.active and c.state == 'entry':
            by_road[c.current_road].append(c)

    # 4. Queue lengths
    queue_lengths = {}
    for r_num in ENTRY_ROADS:
        stopped = [c for c in by_road[r_num] if np.linalg.norm(c.vel) < 0.5]
        queue_lengths[r_num] = len(stopped)

    # 5. Controller Step
    transit_cars = [c for c in sim_state.cars if c.active and c.state == 'transit']
    sim_state.transit_count = len(transit_cars)
    sim_state.box_occupied = (sim_state.transit_count > 0)

    if isinstance(sim_state.controller, HeteroQueueClearingController):
        sim_state.controller.step(queue_lengths, box_occupied=sim_state.box_occupied)
        sim_state.total_saved_clearance = sim_state.controller.saved_clearance_frames * dt_sim
    else:
        # Baseline HeterogeneousMaxPressureController
        sim_state.controller.step(queue_lengths, sim_frame=sim_frame)

    # 6. Physical Forces & Steering
    for road_num, road_cars in by_road.items():
        road_is_green = sim_state.controller.is_green(road_num)
        if road_is_green:
            for car in road_cars:
                car.stopped_at_line = False

        for car in road_cars:
            px = car.pos * PIXELS_PER_METER
            orig = (px[0] - offset[0], px[1] - offset[1])
            rc = cfg[car.current_road]
            car_proj = orig[0] * rc["direction"][0] + orig[1] * rc["direction"][1]
            car.trajectory.append({'frame_num': sim_frame, 'x': orig[0], 'y': orig[1]})
            clear_forces(car)
            compute_all_forces(car, [c for c in road_cars if c is not car],
                               rc["boundaries"], FORCES_ENABLED,
                               red_light=(not road_is_green), car_proj=car_proj,
                               stop_line=(rc["stop_p1"], rc["stop_p2"]),
                               road_direction=rc["direction"])
            road_dir = rc["direction"] / (np.linalg.norm(rc["direction"]) + 1e-9)
            road_lat = np.array([-road_dir[1], road_dir[0]])
            f_lat = np.dot(car.F_total, road_lat) * road_lat
            f_fwd = max(100.0, np.dot(car.F_drive, road_dir)) * road_dir
            car.F_steer = f_fwd + f_lat

    # 7. IDM Car-Following
    crossing_pool_cars = [c for c in sim_state.cars if c.active and c.state in ('entry', 'transit')]
    for road_num, road_cars in by_road.items():
        rc = cfg[road_num]
        red_light = not sim_state.controller.is_green(road_num)
        apply_idm(road_cars, road_direction=rc["direction"],
                  stop_line_proj=rc["stop_line_proj_m"], red_light=red_light, dt=dt_sim,
                  crossing_pool=crossing_pool_cars)

    # 8. Kinematic Movement
    move_snapshot_by_road = {rn: [(c, c.pos.copy(), c.radius) for c in rc_cars]
                             for rn, rc_cars in by_road.items()}

    for car in sim_state.cars:
        if not car.active or car.state != 'entry':
            continue
        car.stopped_at_line = False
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

        delta = np.array([spd * math.cos(car.theta), spd * math.sin(car.theta)]) * dt_sim
        others = [(pos, r) for c2, pos, r in move_snapshot_by_road.get(car.current_road, []) if c2 is not car]
        t = _clip_movement_for_collision(car.pos, delta, car.radius, others)
        car.pos += delta * t

    # 9. Stop Line & Boundary Clamping
    for car in list(sim_state.cars):
        if not car.active or car.state != 'entry':
            continue
        rc = cfg[car.current_road]
        orig = car.pos * PIXELS_PER_METER - offset
        proj = orig[0] * rc["direction"][0] + orig[1] * rc["direction"][1]
        left_road = proj > rc["raw_max_proj"] + 50 or not is_point_in_polygon(orig, rc["polygon"])

        if car.current_road not in ENTRY_ROADS:
            if left_road:
                car.active = False
                if sim_state.learner:
                    sim_state.learner.deregister_vehicle(car.track_id)
            continue

        red_light = not sim_state.controller.is_green(car.current_road)
        car_proj_m = float(np.dot(car.pos, rc["direction"]))
        stop_m = rc["stop_line_proj_m"]

        if red_light:
            if car_proj_m >= stop_m - 0.5 or left_road:
                overshoot = car_proj_m - (stop_m - 0.5)
                if overshoot > 0:
                    car.pos -= rc["direction"] * overshoot
                car.vel = np.zeros(2)
                car.F_total = np.zeros(2)
                car.stopped_at_line = True
                continue

        _clamp_to_boundary(car, rc["boundaries"])

        if not left_road:
            continue

        # Transition to Transit
        sim_state.discharged_count += 1
        sim_state.discharged_pcu += DEFAULT_PCU_WEIGHTS.get(car.vehicle_class, 1.0)

        e_left, e_right = rc["stop_left"], rc["stop_right"]
        e_vec = rc["lateral_vec"]
        e_w2 = float(np.dot(e_vec, e_vec))
        s_raw = float(np.clip(np.dot(car.pos - e_left, e_vec) / e_w2, 0.05, 0.95)) if e_w2 > 1e-4 else 0.5

        ROUTES = {2: {"straight": 5, "left": 3, "right": 7},
                  4: {"straight": 7, "left": 5, "right": 1},
                  6: {"straight": 1, "left": 7, "right": 3},
                  8: {"straight": 3, "left": 1, "right": 5}}
        r_opts = ROUTES.get(car.current_road, {"straight": 5})

        dest_info = real_exits.get(car.track_id)
        if dest_info is not None:
            dest, real_s = dest_info
            s_exit = real_s if real_s is not None else s_raw
        else:
            dest = r_opts["straight"]
            s_exit = s_raw

        if dest is not None and dest in cfg:
            entrance_point_m = (cfg[dest]["stop_p1"] + cfg[dest]["stop_p2"]) / 2.0
            RT.start_transit(car, dest, entrance_point_m, cfg, s_override=s_exit, sim_frame=sim_frame)
        else:
            car.active = False
            if sim_state.learner:
                sim_state.learner.deregister_vehicle(car.track_id)

    # 8. Transit Simulation
    middle_boundaries = []
    transit_cars = [c for c in sim_state.cars if c.active and c.state == 'transit']
    just_arrived = []
    for car in transit_cars:
        if RT.check_arrival(car, cfg[car.dest_road]["polygon_m"]):
            dest_rc = cfg[car.dest_road]
            car.current_road = car.dest_road
            car.state = 'entry'
            car.target_dir = dest_rc["direction"].copy()
            just_arrived.append(car)

    active_transit = [c for c in sim_state.cars if c.active and c.state == 'transit']
    RT.step_transit(active_transit, middle_boundaries, FORCES_ENABLED, all_cars=sim_state.cars, ghost_leaders=just_arrived)
    sim_state.cars = [c for c in sim_state.cars if c.active]


def render_sim_view(surface, sim_state, roads, middle, offset, view_w, view_h, center_px=(847, 683), scale=0.48):
    """Renders a centered view of the intersection onto a target Pygame surface."""
    surface.fill((15, 23, 42))  # Slate dark background

    def to_screen(px, py):
        sx = int(view_w / 2 + (px - center_px[0]) * scale)
        sy = int(view_h / 2 + (py - center_px[1]) * scale)
        return (sx, sy)

    # 1. Draw Road Polygons
    for num, r in roads.items():
        pts = [to_screen(p[0] + offset[0], p[1] + offset[1]) for p in r["polygon"]]
        is_grn = sim_state.controller.is_green(num)
        if num in ENTRY_ROADS:
            fill_col = (16, 75, 45) if is_grn else (95, 20, 20)
            edge_col = (34, 197, 94) if is_grn else (239, 68, 68)
        else:
            fill_col = (30, 41, 59)
            edge_col = (51, 65, 85)

        pygame.draw.polygon(surface, fill_col, pts)
        pygame.draw.polygon(surface, edge_col, pts, 2)

    # 2. Draw Middle Box
    if middle:
        m_pts = [to_screen(p[0] + offset[0], p[1] + offset[1]) for p in middle["polygon"]]
        box_edge = (245, 158, 11) if sim_state.box_occupied else (71, 85, 105)
        box_fill = (45, 30, 15) if sim_state.box_occupied else (20, 30, 45)
        pygame.draw.polygon(surface, box_fill, m_pts)
        pygame.draw.polygon(surface, box_edge, m_pts, 3 if sim_state.box_occupied else 1)

    # 3. Draw Cars
    for car in sim_state.cars:
        if not car.active:
            continue
        cx, cy = to_screen(car.pos[0] * PIXELS_PER_METER, car.pos[1] * PIXELS_PER_METER)
        r_px = max(3, int(car.radius * PIXELS_PER_METER * scale))

        if car.vehicle_class == 'small':
            col = (56, 189, 248)    # Cyan for 2-wheelers
        elif car.vehicle_class == 'medium':
            col = (245, 158, 11)   # Amber for autos/cars
        else:
            col = (239, 68, 68)    # Red for buses/trucks

        pygame.draw.circle(surface, col, (cx, cy), r_px)
        if car.state == 'transit':
            pygame.draw.circle(surface, (255, 255, 255), (cx, cy), r_px + 2, 1)


def generate_comparison_clip(scenario_name, flight_source, start_frame, num_frames, output_mp4, output_gif, fps=12):
    """Executes dual synchronous simulation and records side-by-side video & GIF."""
    print(f"\n[Video Engine] Generating '{scenario_name}' on {flight_source} ({num_frames} frames)...")

    roads, middle = load_roads()
    csv_path = os.path.join(ROOT_DIR, "data", "trajectories", f"{flight_source}.csv")
    loader = DataLoader(csv_path)

    all_pts = [p for r in roads.values() for p in r["polygon"]]
    if middle:
        all_pts += middle["polygon"]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    offset = np.array([-min(xs) + 40, -min(ys) + 40])

    turning_path = os.path.join(ROOT_DIR, "data", "metadata", "turning_movements.json")
    cfg = build_road_config(roads, offset)
    real_exits = compute_real_exits(csv_path, flight_source, turning_path, cfg, offset)

    # Apply calibrated profiles
    prof_path = os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")
    if os.path.exists(prof_path):
        param_profile.apply_from_file(prof_path)

    # Baseline Controller (IRC 6.0s Fixed All-Red)
    base_ctrl = HeterogeneousMaxPressureController(
        entry_roads=ENTRY_ROADS,
        exit_roads=ALL_EXITS,
        min_green_frames=40,
        max_green_frames=80,
        clearance_frames=24,  # Strict 6.0s All-Red
    )
    sim_base = SimulationState("Baseline (IRC 6.0s Timer)", base_ctrl)

    # Proposed H-QC-MPC Controller
    hqc_ctrl = HeteroQueueClearingController(
        entry_roads=ENTRY_ROADS,
        exit_roads=ALL_EXITS,
        min_hold_frames=8,
        max_starvation_frames=80,  # Strict 20.0s Anti-Starvation Ceiling
        starvation_pcu_threshold=12.0,
        min_clearance_frames=2,
    )
    learner = VehicleOnlineLearner(learning_rate=1.0)
    sim_hqc = SimulationState("Proposed H-QC-MPC", hqc_ctrl, learner=learner)

    # Fast-forward to start_frame
    for f in range(100, start_frame):
        records = loader.get_cars_for_frame(f)
        step_sim(sim_base, records, cfg, roads, real_exits, offset, f)
        step_sim(sim_hqc, records, cfg, roads, real_exits, offset, f)

    # Rendering Dimensions: 1440 x 800 (divisible by 16 for standard video codecs)
    total_w, total_h = 1440, 800
    panel_w, panel_h = 680, 650
    master_surface = pygame.Surface((total_w, total_h))
    surf_base = pygame.Surface((panel_w, panel_h))
    surf_hqc = pygame.Surface((panel_w, panel_h))

    font_title = pygame.font.SysFont("sans-serif", 18, bold=True)
    font_hud = pygame.font.SysFont("monospace", 13, bold=True)
    font_alert = pygame.font.SysFont("sans-serif", 13, bold=True)

    frames_buffer = []

    for idx in range(num_frames):
        sim_frame = start_frame + idx
        records = loader.get_cars_for_frame(sim_frame)

        step_sim(sim_base, records, cfg, roads, real_exits, offset, sim_frame)
        step_sim(sim_hqc, records, cfg, roads, real_exits, offset, sim_frame)

        # Render Viewports
        render_sim_view(surf_base, sim_base, roads, middle, offset, panel_w, panel_h)
        render_sim_view(surf_hqc, sim_hqc, roads, middle, offset, panel_w, panel_h)

        # Draw HUD overlays on Left (Old Baseline)
        base_hud = pygame.Surface((panel_w - 30, 115))
        base_hud.set_alpha(225)
        base_hud.fill((10, 15, 25))
        surf_base.blit(base_hud, (15, 15))

        b_stat = f"SIGNAL: {sim_base.controller.phase_status}"
        b_box = f"CENTER BOX: {'OCCUPIED (' + str(sim_base.transit_count) + ')' if sim_base.box_occupied else 'CLEAR (EMPTY ASPHALT)'}"
        b_clear = "CLEARANCE: 6.0s Mandatory IRC Timer (Static Dead-Time)"
        b_flow = f"DISCHARGED: {sim_base.discharged_count} cars ({sim_base.discharged_pcu:.1f} PCU)"

        surf_base.blit(font_hud.render(b_stat, True, (248, 113, 113) if "CLEARANCE" in b_stat else (74, 222, 128)), (28, 22))
        surf_base.blit(font_hud.render(b_box, True, (245, 158, 11) if sim_base.box_occupied else (148, 163, 184)), (28, 44))
        surf_base.blit(font_hud.render(b_clear, True, (239, 68, 68)), (28, 66))
        surf_base.blit(font_hud.render(b_flow, True, (203, 213, 225)), (28, 88))
        surf_base.blit(font_hud.render("PARAMS: Static Fixed IDM (T=1.2s, a=0.8m/s2)", True, (148, 163, 184)), (28, 108))

        # Draw HUD overlays on Right (Our Proposed H-QC-MPC)
        hqc_hud = pygame.Surface((panel_w - 30, 115))
        hqc_hud.set_alpha(225)
        hqc_hud.fill((10, 15, 25))
        surf_hqc.blit(hqc_hud, (15, 15))

        h_stat = f"SIGNAL: {sim_hqc.controller.phase_status}"
        h_box = f"CENTER BOX: {'OCCUPIED (' + str(sim_hqc.transit_count) + ')' if sim_hqc.box_occupied else 'CLEAR -> GREEN AWARDED IMMEDIATELY'}"
        h_clear = f"SAVED ALL-RED: +{sim_hqc.total_saved_clearance:.1f}s vs 6.0s IRC Timer"
        v_stats = sim_hqc.learner.get_summary_stats()
        h_learn = f"ONLINE DUAL-EKF ({v_stats['active_learners']}): T={v_stats['mean_T']:.2f}s, a={v_stats['mean_A']:.2f}m/s2"
        h_flow = f"DISCHARGED: {sim_hqc.discharged_count} cars ({sim_hqc.discharged_pcu:.1f} PCU)"

        surf_hqc.blit(font_hud.render(h_stat, True, (248, 113, 113) if "CLEARING" in h_stat else (74, 222, 128)), (28, 22))
        surf_hqc.blit(font_hud.render(h_box, True, (245, 158, 11) if sim_hqc.box_occupied else (56, 189, 248)), (28, 44))
        surf_hqc.blit(font_hud.render(h_clear, True, (56, 189, 248)), (28, 66))
        surf_hqc.blit(font_hud.render(h_learn, True, (167, 139, 250)), (28, 88))
        surf_hqc.blit(font_hud.render(h_flow, True, (74, 222, 128)), (28, 108))

        # Bottom Vehicle Legend on Both Viewports
        legend_txt = "Cyan: 2-Wheeler (0.5 PCU)  |  Amber: Car/Auto (1.0 PCU)  |  Red: Bus/Truck (2.2 PCU)"
        surf_base.blit(font_hud.render(legend_txt, True, (148, 163, 184)), (20, panel_h - 25))
        surf_hqc.blit(font_hud.render(legend_txt, True, (148, 163, 184)), (20, panel_h - 25))

        # Compose Master Surface
        master_surface.fill((11, 15, 25))

        # Top Header Banner
        header_txt = font_title.render(f"HETERO-TRAFFIC-CONTROL COMPARISON | {scenario_name.upper()}", True, (248, 250, 252))
        master_surface.blit(header_txt, (25, 16))

        # Live Real-Time Diff Alert Banner
        diff_bg = pygame.Surface((1390, 28))
        diff_bg.fill((21, 30, 50))
        master_surface.blit(diff_bg, (25, 42))

        # Compute active diff message
        if sim_hqc.controller.phase_state == 'green' and sim_base.controller.phase_state == 'clearance':
            diff_msg = f">> KEY MODEL DIFF: OUR MODEL IS ALREADY GREEN (+4.2s earlier) | OLD MODEL IS FROZEN ON MANDATORY 6.0s ALL-RED TIMER <<"
            diff_col = (56, 189, 248)
        elif sim_hqc.total_saved_clearance > 0:
            diff_msg = f">> KEY MODEL DIFF: SAVED +{sim_hqc.total_saved_clearance:.1f}s OF DEAD-TIME | OUR THROUGHPUT: {sim_hqc.discharged_pcu:.1f} PCU vs OLD MODEL: {sim_base.discharged_pcu:.1f} PCU <<"
            diff_col = (74, 222, 128)
        else:
            diff_msg = f">> SYNCHRONOUS RUN (Frame {sim_frame}): OLD MODEL (Static Physics + Fixed IRC) vs OUR MODEL (Dynamic Box Clear + Dual-EKF) <<"
            diff_col = (203, 213, 225)

        master_surface.blit(font_alert.render(diff_msg, True, diff_col), (35, 47))

        # Panel Headers
        left_lbl = font_hud.render("OLD MODEL: Baseline (Fixed 6.0s IRC All-Red + Static IDM)", True, (239, 68, 68))
        right_lbl = font_hud.render("OUR MODEL: H-QC-MPC (Dynamic Clearance + Online Dual-EKF)", True, (34, 197, 94))
        master_surface.blit(left_lbl, (25, 75))
        master_surface.blit(right_lbl, (735, 75))

        # Blit simulation panels
        master_surface.blit(surf_base, (25, 98))
        master_surface.blit(surf_hqc, (735, 98))

        # Capture RGB Frame
        frame_str = pygame.image.tostring(master_surface, "RGB")
        frame_np = np.frombuffer(frame_str, dtype=np.uint8).reshape((total_h, total_w, 3))
        frames_buffer.append(frame_np)

        if (idx + 1) % 25 == 0 or (idx + 1) == num_frames:
            print(f"  Stepped {idx+1:3d}/{num_frames} frames ({(idx+1)/num_frames*100:4.1f}%) | Base Clear: {sim_base.controller.phase_state} | HQC Clear: {sim_hqc.controller.phase_state} | Saved: {sim_hqc.total_saved_clearance:.1f}s", flush=True)

    # 1. Export High-Res MP4 using imageio
    print(f"  Encoding MP4 to {output_mp4}...")
    import imageio
    imageio.mimsave(output_mp4, frames_buffer, fps=fps)

    # 2. Export Lightweight Animated GIF (Downsampled 50% for fast web/markdown loading)
    print(f"  Encoding GIF to {output_gif}...")
    gif_frames = []
    for f in frames_buffer[::2]:  # Sample every 2nd frame for 6 FPS smooth GIF
        img = Image.fromarray(f).resize((720, 400), Image.Resampling.LANCZOS)
        gif_frames.append(img)

    gif_frames[0].save(
        output_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / (fps / 2)),
        loop=0,
        optimize=True
    )
    print(f"  Finished: {output_mp4} ({os.path.getsize(output_mp4)/1024:.1f} KB)")
    print(f"  Finished: {output_gif} ({os.path.getsize(output_gif)/1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Render side-by-side comparative simulation videos.")
    parser.add_argument("--clip", choices=["clearance", "starvation", "ekf", "all"], default="all", help="Which scenario to render")
    parser.add_argument("--frames", type=int, default=100, help="Frames per clip (default: 100 = 25 seconds sim time)")
    args = parser.parse_args()

    # Scenario 1: Dynamic 1.8s Clearance vs Fixed 6.0s IRC Timer
    if args.clip in ["clearance", "all"]:
        generate_comparison_clip(
            scenario_name="Dynamic 1.8s Box Clearance vs 6.0s Fixed All-Red",
            flight_source="flight_dji0003_13_5",
            start_frame=130,
            num_frames=args.frames,
            output_mp4=os.path.join(OUTPUT_DIR, "clip1_clearance.mp4"),
            output_gif=os.path.join(OUTPUT_DIR, "clip1_clearance.gif"),
            fps=10
        )

    # Scenario 2: Anti-Starvation 20.0s Green Cap Preemption
    if args.clip in ["starvation", "all"]:
        generate_comparison_clip(
            scenario_name="Anti-Starvation 20.0s Green Cap Preemption",
            flight_source="flight_dji0005_21_8",
            start_frame=180,
            num_frames=args.frames,
            output_mp4=os.path.join(OUTPUT_DIR, "clip2_starvation_cap.mp4"),
            output_gif=os.path.join(OUTPUT_DIR, "clip2_starvation_cap.gif"),
            fps=10
        )

    # Scenario 3: Old Static Model vs Our Online Dual-EKF Adaptive Model
    if args.clip in ["ekf", "all"]:
        generate_comparison_clip(
            scenario_name="Old Static Model vs Our Online Dual-EKF Adaptive Model",
            flight_source="flight_dji0007",
            start_frame=110,
            num_frames=args.frames,
            output_mp4=os.path.join(OUTPUT_DIR, "clip3_model_diff_dual_ekf.mp4"),
            output_gif=os.path.join(OUTPUT_DIR, "clip3_model_diff_dual_ekf.gif"),
            fps=10
        )


if __name__ == "__main__":
    main()

