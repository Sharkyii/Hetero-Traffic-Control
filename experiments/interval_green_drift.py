"""
interval_green_drift.py — 1..10s Interval Green-Time Optimization & Sim-to-Real Drift Analysis.

Answers two core questions cleanly against the real drone recordings:
  1. Green-time selection across intervals 1, 2, ..., 10 s (vs current 20 s baseline):
     Sweeps max green duration g in {1, 2, ..., 10, 20} s across models and flights,
     identifying the best green time g* (lowest drift vs Real / highest throughput) and
     comparing adaptive models against the fixed-time baseline and real junction.
  2. Prediction drift across 1..10 s horizons (t = 1, 2, ..., 10 s):
     Compares cars passed (exit + stop-line), queue, density (veh/100m), rush (PCU &
     near-stop-line demand), speed, and trajectory ADE/FDE against the real drone data,
     both at startup (0-10 s) and across rolling 10 s windows over the full flight.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from matplotlib.path import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import experiments.evaluate_flight as ef
from models.vehicle_classifier import classify_vehicle
from simulation.config import (
    DT,
    ENTRY_ROADS,
    EXIT_ROADS,
    FPS,
    METERS_PER_PIXEL,
    px_per_frame_to_mps,
)

FLIGHTS = [
    "flight_dji003_21_8",
    "flight_dji0003_13_5",
    "flight_dji0007",
    "flight_dji0005_21_8",
]
MODELS = list(ef.MODEL_NAMES)
IRC_PCU = {"small": 0.5, "medium": 1.0, "large": 2.5}

_LOADER_CACHE = {}
_OBS_CACHE = {}
_EXITS_CACHE = {}


def _install_process_caches(roads, middle, cfg, offset):
    """Cache DataLoader, real_observations, and real_exits per CSV within each worker."""
    orig_loader_cls = ef.DataLoader
    orig_obs_fn = ef.build_real_observations
    orig_exits_fn = ef.compute_real_exits

    def cached_loader(csv_path):
        if csv_path not in _LOADER_CACHE:
            _LOADER_CACHE[csv_path] = orig_loader_cls(csv_path)
        return _LOADER_CACHE[csv_path]

    def cached_obs(loader, rds, c, box_poly=None):
        key = loader.csv_path
        if key not in _OBS_CACHE:
            _OBS_CACHE[key] = orig_obs_fn(loader, rds, c, box_poly)
        return _OBS_CACHE[key]

    def cached_exits(csv_path, source_name, tm_path, c, off):
        key = (csv_path, source_name)
        if key not in _EXITS_CACHE:
            _EXITS_CACHE[key] = orig_exits_fn(csv_path, source_name, tm_path, c, off)
        return _EXITS_CACHE[key]

    ef.DataLoader = cached_loader
    ef.build_real_observations = cached_obs
    ef.compute_real_exits = cached_exits


def _entry_road_length_m(cfg):
    total = 0.0
    for r in ENTRY_ROADS:
        d = cfg[r]["direction"]
        projs = [float(np.dot(p, d)) for p in cfg[r]["polygon_m"]]
        total += max(projs) - min(projs)
    return max(total, 1e-6)


def compute_real_timeline(source, max_frames=None):
    """Extract frame-by-frame real ground-truth metrics matching simulator definitions."""
    roads, middle = ef.load_roads()
    all_pts = [p for r in roads.values() for p in r["polygon"]] + (middle["polygon"] if middle else [])
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    offset = (-min(xs) + 40, -min(ys) + 40)
    cfg = ef.build_road_config(roads, offset)

    csv_path = ef.resolve_dataset_paths(source)
    loader = ef.DataLoader(csv_path)
    tm_path = os.path.join(ROOT_DIR, "data", "metadata", "turning_movements.json")
    if not os.path.exists(tm_path):
        tm_path = os.path.join(ROOT_DIR, "turning_movements.json")
    ef.compute_real_exits(csv_path, source, tm_path, cfg, offset)
    _, real_crossings = ef.build_real_observations(
        loader, roads, cfg, middle["polygon"] if middle else None
    )

    total_frames = loader.max_frame + 1 if max_frames is None else min(max_frames, loader.max_frame + 1)
    total_len_m = _entry_road_length_m(cfg)
    entry_paths = {r: Path(np.asarray(roads[r]["polygon"], dtype=float)) for r in ENTRY_ROADS}

    # Build per-track first frame leaving entry road (stop-line departure frame)
    stopline_frame = {}
    for tid, info in real_crossings.items():
        er = info["entry_road"]
        eframe = info["entry_frame"]
        epath = entry_paths[er]
        recs = loader.cars_by_id.get(tid, [])
        left_f = None
        for rec in recs:
            fn = rec["frame_num"]
            if fn < eframe:
                continue
            if not epath.contains_point((rec["x"], rec["y"])):
                left_f = fn
                break
        if left_f is None and info["exit_frame"] is not None:
            left_f = info["exit_frame"]
        stopline_frame[tid] = left_f

    exit_counts_by_f = np.zeros(total_frames, dtype=int)
    stop_counts_by_f = np.zeros(total_frames, dtype=int)
    for tid, info in real_crossings.items():
        xf = info["exit_frame"]
        if xf is not None and 0 <= xf < total_frames:
            exit_counts_by_f[xf] += 1
        sf = stopline_frame.get(tid)
        if sf is not None and 0 <= sf < total_frames:
            stop_counts_by_f[sf] += 1
    cum_exit = np.cumsum(exit_counts_by_f)
    cum_stopline = np.cumsum(stop_counts_by_f)

    # Pre-index road polygons for fast vectorized frame lookup
    real_frames = []
    real_pos_by_frame = {}
    for f in range(total_frames):
        recs = [
            r for r in loader.get_cars_for_frame(f)
            if r["track_id"] in real_crossings and real_crossings[r["track_id"]]["entry_frame"] <= f
        ]
        pos_map = {}
        entry_speeds = []
        q_veh = 0
        q_pcu = 0.0
        entry_veh = 0
        rush_pcu = 0.0
        app_14m = 0

        if recs:
            pts_px = np.array([[r["x"], r["y"]] for r in recs], dtype=float)
            in_road = {}
            for rn in ENTRY_ROADS:
                in_road[rn] = entry_paths[rn].contains_points(pts_px)

            for idx, r in enumerate(recs):
                tid = int(r["track_id"])
                px_m = (r["x"] + offset[0]) * METERS_PER_PIXEL
                py_m = (r["y"] + offset[1]) * METERS_PER_PIXEL
                pos_map[tid] = np.array([px_m, py_m], dtype=float)

                rn_found = None
                for rn in ENTRY_ROADS:
                    if in_road[rn][idx]:
                        rn_found = rn
                        break
                if rn_found is not None:
                    entry_veh += 1
                    spd = px_per_frame_to_mps(r["robust_speed"])
                    entry_speeds.append(spd)
                    cls = classify_vehicle(r["w"], r["h"])
                    pcu = IRC_PCU.get(cls, 1.0)
                    rush_pcu += pcu
                    if spd < 0.8:
                        q_veh += 1
                        q_pcu += pcu
                    else:
                        rc = cfg[rn_found]
                        proj = px_m * rc["direction"][0] + py_m * rc["direction"][1]
                        if rc["stop_line_proj_m"] - proj <= 14.0:
                            app_14m += 1

        real_pos_by_frame[f] = pos_map
        real_frames.append({
            "frame": f,
            "t_s": (f + 1) * DT,
            "passed_exit": int(cum_exit[f]),
            "passed_stopline": int(cum_stopline[f]),
            "queue_veh": int(q_veh),
            "queue_pcu": float(q_pcu),
            "entry_veh": int(entry_veh),
            "density_veh_100m": float(entry_veh / total_len_m * 100.0),
            "rush_pcu": float(rush_pcu),
            "approach_14m": int(app_14m),
            "mean_speed_mps": float(np.mean(entry_speeds)) if entry_speeds else 0.0,
        })

    return {
        "cfg": cfg,
        "total_frames": total_frames,
        "total_entry_length_m": total_len_m,
        "frames": real_frames,
        "pos_by_frame": real_pos_by_frame,
    }


def _pct_err(sim_val, real_val):
    if abs(real_val) < 1e-9:
        return None
    return float((sim_val - real_val) / abs(real_val) * 100.0)


def _abs_pct_err(sim_val, real_val):
    e = _pct_err(sim_val, real_val)
    return abs(e) if e is not None else None


def run_one_job(job):
    source = job["source"]
    model_name = job["model"]
    green_cap_s = job["green_cap_s"]
    max_frames = job["frames"]
    profile_path = job["profile_path"]

    roads, middle = ef.load_roads()
    all_pts = [p for r in roads.values() for p in r["polygon"]] + (middle["polygon"] if middle else [])
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    offset = (-min(xs) + 40, -min(ys) + 40)
    cfg = ef.build_road_config(roads, offset)
    _install_process_caches(roads, middle, cfg, offset)

    real_tl = compute_real_timeline(source, max_frames=max_frames)
    total_len_m = real_tl["total_entry_length_m"]

    t0 = time.time()
    gen = ef.iter_flight(
        model_name,
        source=source,
        max_frames=max_frames,
        profile_path=profile_path,
        progress=False,
        max_green_frames=int(round(green_cap_s * FPS)),
    )

    sim_frames = []
    spawned_ever = set()
    all_pos_errs = []

    while True:
        try:
            fv = next(gen)
        except StopIteration as done:
            metrics, _, _ = done.value
            break

        f = fv.step
        entry_cars = []
        q_pcu = 0.0
        rush_pcu = 0.0
        app_14m = 0
        entry_speeds = []
        frame_pos_errs = []
        rpos = real_tl["pos_by_frame"].get(f, {})

        for c in fv.cars:
            if not c.active:
                continue
            tid = c.track_id
            spawned_ever.add(tid)
            if tid in rpos:
                err_m = float(np.linalg.norm(c.pos - rpos[tid]))
                frame_pos_errs.append(err_m)
                all_pos_errs.append(err_m)
            if c.state == "entry" and c.current_road in ENTRY_ROADS:
                entry_cars.append(c)
                spd = float(np.linalg.norm(c.vel))
                entry_speeds.append(spd)
                cls = getattr(c, "vehicle_class", "medium")
                pcu = IRC_PCU.get(cls, 1.0)
                rush_pcu += pcu
                if spd < 0.8:
                    q_pcu += pcu
                else:
                    rc = cfg[c.current_road]
                    proj = float(np.dot(c.pos, rc["direction"]))
                    if rc["stop_line_proj_m"] - proj <= 14.0:
                        app_14m += 1

        q_veh = int(sum(fv.queues.values()))
        entry_veh = len(entry_cars)
        passed_stopline = len(spawned_ever) - entry_veh
        ade_so_far = float(np.mean(all_pos_errs)) if all_pos_errs else 0.0
        fde_now = float(np.mean(frame_pos_errs)) if frame_pos_errs else 0.0

        sim_frames.append({
            "frame": f,
            "t_s": (f + 1) * DT,
            "passed_exit": int(fv.completed),
            "passed_stopline": int(passed_stopline),
            "queue_veh": q_veh,
            "queue_pcu": float(q_pcu),
            "entry_veh": int(entry_veh),
            "density_veh_100m": float(entry_veh / total_len_m * 100.0),
            "rush_pcu": float(rush_pcu),
            "approach_14m": int(app_14m),
            "mean_speed_mps": float(np.mean(entry_speeds)) if entry_speeds else 0.0,
            "pos_ade_m": ade_so_far,
            "pos_fde_m": fde_now,
            "green_arm": int(fv.controller.active_arm),
            "is_clearing": bool(fv.controller.phase_state == "clearance"),
        })

    wall_s = time.time() - t0
    rf = real_tl["frames"]
    n_f = min(len(sim_frames), len(rf))

    # 1. Startup 1..10s checkpoints (frames 3, 7, ..., 39)
    startup_1_10s = []
    for sec in range(1, 11):
        idx = sec * FPS - 1
        if idx >= n_f:
            break
        s_row, r_row = sim_frames[idx], rf[idx]
        startup_1_10s.append({
            "sec": sec,
            "real_passed_exit": r_row["passed_exit"],
            "sim_passed_exit": s_row["passed_exit"],
            "drift_passed_exit": s_row["passed_exit"] - r_row["passed_exit"],
            "real_passed_stopline": r_row["passed_stopline"],
            "sim_passed_stopline": s_row["passed_stopline"],
            "drift_passed_stopline": s_row["passed_stopline"] - r_row["passed_stopline"],
            "real_queue_veh": r_row["queue_veh"],
            "sim_queue_veh": s_row["queue_veh"],
            "drift_queue_veh": s_row["queue_veh"] - r_row["queue_veh"],
            "real_density_veh_100m": r_row["density_veh_100m"],
            "sim_density_veh_100m": s_row["density_veh_100m"],
            "drift_density_veh_100m": s_row["density_veh_100m"] - r_row["density_veh_100m"],
            "real_rush_pcu": r_row["rush_pcu"],
            "sim_rush_pcu": s_row["rush_pcu"],
            "drift_rush_pcu": s_row["rush_pcu"] - r_row["rush_pcu"],
            "real_speed_mps": r_row["mean_speed_mps"],
            "sim_speed_mps": s_row["mean_speed_mps"],
            "drift_speed_mps": s_row["mean_speed_mps"] - r_row["mean_speed_mps"],
            "pos_ade_m": s_row["pos_ade_m"],
            "pos_fde_m": s_row["pos_fde_m"],
            "green_arm": "CLEAR" if s_row["is_clearing"] else s_row["green_arm"],
        })

    # 2. Rolling 1..10s horizon drift across the full flight (window starts every 10s)
    rolling_1_10s = []
    window_step = 10 * FPS
    for sec in range(1, 11):
        k = sec * FPS
        d_exit_sim, d_exit_real = [], []
        d_stop_sim, d_stop_real = [], []
        q_drifts, dens_drifts, rush_drifts, spd_drifts = [], [], [], []
        for f0 in range(0, n_f - k, window_step):
            f1 = f0 + k
            d_exit_sim.append(sim_frames[f1]["passed_exit"] - sim_frames[f0]["passed_exit"])
            d_exit_real.append(rf[f1]["passed_exit"] - rf[f0]["passed_exit"])
            d_stop_sim.append(sim_frames[f1]["passed_stopline"] - sim_frames[f0]["passed_stopline"])
            d_stop_real.append(rf[f1]["passed_stopline"] - rf[f0]["passed_stopline"])
            q_drifts.append(sim_frames[f1]["queue_veh"] - rf[f1]["queue_veh"])
            dens_drifts.append(sim_frames[f1]["density_veh_100m"] - rf[f1]["density_veh_100m"])
            rush_drifts.append(sim_frames[f1]["rush_pcu"] - rf[f1]["rush_pcu"])
            spd_drifts.append(sim_frames[f1]["mean_speed_mps"] - rf[f1]["mean_speed_mps"])

        if d_exit_sim:
            rolling_1_10s.append({
                "sec": sec,
                "n_windows": len(d_exit_sim),
                "real_window_exit": float(np.mean(d_exit_real)),
                "sim_window_exit": float(np.mean(d_exit_sim)),
                "drift_window_exit": float(np.mean(np.array(d_exit_sim) - np.array(d_exit_real))),
                "real_window_stopline": float(np.mean(d_stop_real)),
                "sim_window_stopline": float(np.mean(d_stop_sim)),
                "drift_window_stopline": float(np.mean(np.array(d_stop_sim) - np.array(d_stop_real))),
                "mae_queue_veh": float(np.mean(np.abs(q_drifts))),
                "bias_queue_veh": float(np.mean(q_drifts)),
                "mae_density_veh_100m": float(np.mean(np.abs(dens_drifts))),
                "bias_density_veh_100m": float(np.mean(dens_drifts)),
                "mae_rush_pcu": float(np.mean(np.abs(rush_drifts))),
                "bias_rush_pcu": float(np.mean(rush_drifts)),
                "bias_speed_mps": float(np.mean(spd_drifts)),
            })

    # 3. Full-flight summary vs Real
    real_mean_q = float(np.mean([r["queue_veh"] for r in rf[:n_f]]))
    sim_mean_q = float(np.mean([s["queue_veh"] for s in sim_frames[:n_f]]))
    real_mean_dens = float(np.mean([r["density_veh_100m"] for r in rf[:n_f]]))
    sim_mean_dens = float(np.mean([s["density_veh_100m"] for s in sim_frames[:n_f]]))
    real_mean_rush = float(np.mean([r["rush_pcu"] for r in rf[:n_f]]))
    sim_mean_rush = float(np.mean([s["rush_pcu"] for s in sim_frames[:n_f]]))
    real_mean_spd = float(np.mean([r["mean_speed_mps"] for r in rf[:n_f]]))
    sim_mean_spd = float(np.mean([s["mean_speed_mps"] for s in sim_frames[:n_f]]))

    real_comp = int(metrics["real_completed_vehicles"])
    sim_comp = int(metrics["completed_vehicles"])
    real_tis = float(metrics["real_mean_time_in_system_s"])
    sim_tis = float(metrics["mean_time_in_system_s"])
    real_stop_tot = int(rf[n_f - 1]["passed_stopline"])
    sim_stop_tot = int(sim_frames[n_f - 1]["passed_stopline"])

    err_terms = [
        _abs_pct_err(sim_comp, real_comp),
        _abs_pct_err(sim_tis, real_tis),
        _abs_pct_err(sim_mean_q, real_mean_q),
        _abs_pct_err(sim_mean_dens, real_mean_dens),
        _abs_pct_err(sim_mean_rush, real_mean_rush),
    ]
    err_terms = [e for e in err_terms if e is not None]
    composite_drift_pct = float(np.mean(err_terms)) if err_terms else float("nan")

    # Analytical queue-clearing green estimate based on observed mean per-arm queue & discharge rate
    dur_s = float(metrics["duration_seconds"])
    discharge_pcu_s = max(0.1, float(metrics["completed_pcu"]) / max(1.0, dur_s))
    mean_arm_q_pcu = float(np.mean([s["queue_pcu"] for s in sim_frames[:n_f]])) / max(1, len(ENTRY_ROADS))
    analytical_green_s = float(np.clip(mean_arm_q_pcu / discharge_pcu_s, 1.0, 10.0))

    summary = {
        "source": source,
        "model": model_name,
        "green_cap_s": green_cap_s,
        "duration_s": dur_s,
        "wall_clock_s": wall_s,
        "real_completed": real_comp,
        "sim_completed": sim_comp,
        "drift_completed": sim_comp - real_comp,
        "completed_err_pct": _pct_err(sim_comp, real_comp),
        "real_stopline_passed": real_stop_tot,
        "sim_stopline_passed": sim_stop_tot,
        "drift_stopline_passed": sim_stop_tot - real_stop_tot,
        "real_tis_s": real_tis,
        "sim_tis_s": sim_tis,
        "drift_tis_s": sim_tis - real_tis,
        "real_mean_queue_veh": real_mean_q,
        "sim_mean_queue_veh": sim_mean_q,
        "drift_queue_veh": sim_mean_q - real_mean_q,
        "real_mean_density_veh_100m": real_mean_dens,
        "sim_mean_density_veh_100m": sim_mean_dens,
        "drift_density_veh_100m": sim_mean_dens - real_mean_dens,
        "real_mean_rush_pcu": real_mean_rush,
        "sim_mean_rush_pcu": sim_mean_rush,
        "drift_rush_pcu": sim_mean_rush - real_mean_rush,
        "real_mean_speed_mps": real_mean_spd,
        "sim_mean_speed_mps": sim_mean_spd,
        "drift_speed_mps": sim_mean_spd - real_mean_spd,
        "mean_pos_ade_m": float(np.mean(all_pos_errs)) if all_pos_errs else 0.0,
        "mean_green_duration_s": float(metrics["mean_green_duration_s"]),
        "analytical_green_est_s": analytical_green_s,
        "phase_switches": int(metrics["phase_switches"]),
        "in_junction_collisions": int(metrics["in_junction_collisions"]),
        "composite_drift_pct": composite_drift_pct,
    }

    return {
        "summary": summary,
        "startup_1_10s": startup_1_10s,
        "rolling_1_10s": rolling_1_10s,
    }


def main():
    parser = argparse.ArgumentParser(description="1..10s green optimization and Sim-vs-Real drift.")
    parser.add_argument("--flights", nargs="+", default=FLIGHTS, choices=FLIGHTS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--green-caps", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20],
                        help="Green duration caps in seconds (default: 1..10 and 20 baseline)")
    parser.add_argument("--frames", type=int, default=None, help="Frames per flight (default: full recording)")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    parser.add_argument("--profile", default="results/gcp_run_2026-12-16/calibration/universal_profile.json")
    parser.add_argument("--out-dir", default="results/interval_green_drift")
    args = parser.parse_args()

    profile_path = args.profile if os.path.isabs(args.profile) else os.path.join(ROOT_DIR, args.profile)
    if not os.path.exists(profile_path):
        profile_path = os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")

    os.makedirs(args.out_dir, exist_ok=True)
    flight_priority = {f: i for i, f in enumerate(FLIGHTS)}
    jobs = [
        {"source": f, "model": m, "green_cap_s": g, "frames": args.frames, "profile_path": profile_path}
        for f in sorted(args.flights, key=lambda x: flight_priority.get(x, 99))
        for g in args.green_caps
        for m in args.models
    ]

    print(f"Running {len(jobs)} jobs ({len(args.flights)} flights x {len(args.green_caps)} green caps x {len(args.models)} models) with {args.workers} workers...", flush=True)
    t0 = time.time()
    results = []

    if args.workers <= 1 or len(jobs) == 1:
        for idx, j in enumerate(jobs, 1):
            res = run_one_job(j)
            results.append(res)
            s = res["summary"]
            print(f"[{idx}/{len(jobs)}] {s['source']} g={s['green_cap_s']}s {s['model']} | comp={s['sim_completed']}/{s['real_completed']} drift={s['composite_drift_pct']:.1f}% ({s['wall_clock_s']:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futs = {pool.submit(run_one_job, j): j for j in jobs}
            done_n = 0
            for fut in as_completed(futs):
                done_n += 1
                res = fut.result()
                results.append(res)
                s = res["summary"]
                print(f"[{done_n}/{len(jobs)}] {s['source']} g={s['green_cap_s']}s {s['model']} | comp={s['sim_completed']}/{s['real_completed']} drift={s['composite_drift_pct']:.1f}% ({s['wall_clock_s']:.1f}s)", flush=True)

    # Aggregate across flights by (green_cap_s, model)
    by_gm = defaultdict(list)
    for res in results:
        s = res["summary"]
        by_gm[(s["green_cap_s"], s["model"])].append(s)

    agg_rows = []
    for (g, m), rows in sorted(by_gm.items()):
        agg_rows.append({
            "green_cap_s": g,
            "model": m,
            "n_flights": len(rows),
            "sum_real_completed": sum(r["real_completed"] for r in rows),
            "sum_sim_completed": sum(r["sim_completed"] for r in rows),
            "sum_drift_completed": sum(r["drift_completed"] for r in rows),
            "mean_completed_err_pct": float(np.mean([r["completed_err_pct"] for r in rows if r["completed_err_pct"] is not None])),
            "mean_drift_tis_s": float(np.mean([r["drift_tis_s"] for r in rows])),
            "mean_drift_queue_veh": float(np.mean([r["drift_queue_veh"] for r in rows])),
            "mean_drift_density_veh_100m": float(np.mean([r["drift_density_veh_100m"] for r in rows])),
            "mean_drift_rush_pcu": float(np.mean([r["drift_rush_pcu"] for r in rows])),
            "mean_drift_speed_mps": float(np.mean([r["drift_speed_mps"] for r in rows])),
            "mean_pos_ade_m": float(np.mean([r["mean_pos_ade_m"] for r in rows])),
            "mean_actual_green_s": float(np.mean([r["mean_green_duration_s"] for r in rows])),
            "mean_composite_drift_pct": float(np.mean([r["composite_drift_pct"] for r in rows])),
            "total_collisions": sum(r["in_junction_collisions"] for r in rows),
        })

    # Find best green duration in 1..10s per model (by throughput and by lowest composite drift)
    best_by_model = {}
    for m in args.models:
        cand_1_10 = [r for r in agg_rows if r["model"] == m and 1 <= r["green_cap_s"] <= 10]
        if cand_1_10:
            best_comp = min(cand_1_10, key=lambda r: r["mean_composite_drift_pct"])
            best_thru = max(cand_1_10, key=lambda r: r["sum_sim_completed"])
            base_20 = next((r for r in agg_rows if r["model"] == m and r["green_cap_s"] == 20), None)
            best_by_model[m] = {
                "best_by_lowest_drift_1_10s": best_comp,
                "best_by_max_passed_1_10s": best_thru,
                "baseline_20s": base_20,
            }

    # Save JSON + CSVs
    out_json = os.path.join(args.out_dir, "interval_green_drift.json")
    with open(out_json, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wall_clock_s": time.time() - t0,
            "profile_path": profile_path,
            "flights": args.flights,
            "green_caps_s": args.green_caps,
            "aggregated_by_green_and_model": agg_rows,
            "best_green_1_10s_by_model": best_by_model,
            "runs": results,
        }, f, indent=2)

    sweep_csv = os.path.join(args.out_dir, "green_sweep_summary.csv")
    if results:
        keys = list(results[0]["summary"].keys())
        with open(sweep_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for res in results:
                w.writerow(res["summary"])

    rolling_csv = os.path.join(args.out_dir, "rolling_drift_1_10s.csv")
    r_rows = []
    for res in results:
        s = res["summary"]
        for rr in res["rolling_1_10s"]:
            r_rows.append({"source": s["source"], "model": s["model"], "green_cap_s": s["green_cap_s"], **rr})
    if r_rows:
        with open(rolling_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r_rows[0].keys()))
            w.writeheader()
            w.writerows(r_rows)

    startup_csv = os.path.join(args.out_dir, "startup_drift_1_10s.csv")
    s_rows = []
    for res in results:
        s = res["summary"]
        for sr in res["startup_1_10s"]:
            s_rows.append({"source": s["source"], "model": s["model"], "green_cap_s": s["green_cap_s"], **sr})
    if s_rows:
        with open(startup_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(s_rows[0].keys()))
            w.writeheader()
            w.writerows(s_rows)

    print("\n=== AGGREGATED GREEN TIMING SWEEP (ALL FLIGHTS) ===")
    print(f"{'Green':>5} | {'Model':<30} | {'Passed':>7} | {'Real':>6} | {'Drift':>7} | {'Q-Drift':>8} | {'DensDrft':>8} | {'RushDrft':>8} | {'CompDrift%':>10}")
    print("-" * 112)
    for r in agg_rows:
        print(
            f"{r['green_cap_s']:>4}s | {r['model']:<30} | {r['sum_sim_completed']:>7d} | "
            f"{r['sum_real_completed']:>6d} | {r['sum_drift_completed']:>+7d} | "
            f"{r['mean_drift_queue_veh']:>+8.1f} | {r['mean_drift_density_veh_100m']:>+8.1f} | "
            f"{r['mean_drift_rush_pcu']:>+8.1f} | {r['mean_composite_drift_pct']:>9.2f}%"
        )
    print(f"\nSaved to {args.out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
