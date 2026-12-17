"""
window_drift.py: short simulations started from the real state of the video, compared with the
video at horizons of 1..10 s. Shared by the calibration (calibrate_main_sim.py) and the drift
study (drift_study.py).

A window starts at frame f0: every vehicle then on an entry road is placed at its real position
and speed, vehicles inside the junction continue to their real exits (iter_flight start_frame),
and the signal replays the real one read from the video (simulation.real_signal). After h
seconds the simulation is compared with the video at the same frame:

  stopline   vehicles that left an entry road since f0 (into the box or a slip road)
  queue      vehicles on entry roads slower than 0.8 m/s
  density    vehicles on entry roads per 100 m of entry road
  rush_pcu   PCU on entry roads
  speed      mean speed on entry roads (m/s)
  pos_err    mean distance (m) between each simulated vehicle and the same vehicle (track id)
             in the video, for the vehicles that were on the road at f0 ("start" set), and for
             every matched vehicle ("all" set)
  pos_err_stay_still   reference for pos_err_start: the error of predicting that every vehicle
             stays where it was at f0 (real position at f0 vs real position now), same vehicles

Frame alignment: the state yielded by iter_flight with sim_frame = f is compared with the video
frame f (a vehicle spawned at frame f at its real position has moved one step when yielded).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
from matplotlib.path import Path

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import experiments.evaluate_flight as ef  # noqa: E402
from controllers.baseline_max_pressure import DEFAULT_PCU_WEIGHTS  # noqa: E402
from controllers.signal_replay import ReplayController  # noqa: E402
from models.vehicle_classifier import classify_track  # noqa: E402
from simulation.config import ENTRY_ROADS, FPS, METERS_PER_PIXEL, px_per_frame_to_mps  # noqa: E402
from simulation.real_signal import infer_real_signal  # noqa: E402

HORIZONS_S = list(range(1, 11))
QUEUE_SPEED_MPS = 0.8
METRICS = ["stopline", "queue", "density", "rush_pcu", "speed", "pos_err_start", "pos_err_all",
           "pos_err_stay_still"]

# flight_dji0003_13_5 is the first 145 s of the recording in flight_dji003_21_8 (same vehicles,
# same positions), so the studies use the three distinct recordings.
STUDY_FLIGHTS = ["flight_dji0005_21_8", "flight_dji0007", "flight_dji003_21_8"]

_REAL = {}


def entry_length_m(cfg) -> float:
    total = 0.0
    for r in ENTRY_ROADS:
        d = cfg[r]["direction"]
        projs = [float(np.dot(p, d)) for p in cfg[r]["polygon_m"]]
        total += max(projs) - min(projs)
    return max(total, 1e-6)


def real_index(source: str) -> SimpleNamespace:
    """Per-frame real state of a flight (cached per process): positions in simulator metres,
    the vehicles on entry roads (track id, speed, PCU), stop-line frames and the real signal."""
    if source in _REAL:
        return _REAL[source]
    fd = ef.load_flight(source, cache=True)
    loader, roads, offset = fd.loader, fd.roads, fd.offset
    n = loader.max_frame + 1
    paths = {r: Path(np.asarray(roads[r]["polygon"], dtype=float)) for r in ENTRY_ROADS}
    pcu = {}
    pos, entry = [], []
    for f in range(n):
        recs = [r for r in loader.get_cars_for_frame(f) if int(r["track_id"]) not in loader.static_ids]
        pm, ev = {}, []
        if recs:
            pts = np.array([[r["x"], r["y"]] for r in recs], dtype=float)
            inside = {rn: paths[rn].contains_points(pts) for rn in ENTRY_ROADS}
            for i, r in enumerate(recs):
                tid = int(r["track_id"])
                pm[tid] = ((r["x"] + offset[0]) * METERS_PER_PIXEL, (r["y"] + offset[1]) * METERS_PER_PIXEL)
                if any(inside[rn][i] for rn in ENTRY_ROADS):
                    if tid not in pcu:
                        pcu[tid] = DEFAULT_PCU_WEIGHTS.get(classify_track(loader, tid, r["w"], r["h"]), 1.0)
                    ev.append((tid, px_per_frame_to_mps(r["robust_speed"]), pcu[tid]))
        pos.append(pm)
        entry.append(ev)
    stopline = {t: c["stopline_frame"] for t, c in fd.real_crossings.items() if c.get("stopline_frame") is not None}
    ri = SimpleNamespace(source=source, n_frames=n, pos=pos, entry=entry, stopline=stopline,
                         segments=infer_real_signal(fd.real_crossings, n),
                         entry_len_m=entry_length_m(fd.cfg))
    _REAL[source] = ri
    return ri


def window_starts(source: str, every_s: float = 5.0, horizon_s: int = 10, first_s: float = 5.0):
    """Window start frames every `every_s` seconds, leaving room for the horizon."""
    n = real_index(source).n_frames
    step, first = int(round(every_s * FPS)), int(round(first_s * FPS))
    return list(range(first, n - horizon_s * FPS - 1, step))


def split_windows(starts):
    """Alternate windows: even positions calibrate, odd positions are held out."""
    return starts[0::2], starts[1::2]


def _real_metrics(ri, f0, f):
    ev = ri.entry[f]
    speeds = [s for _, s, _ in ev]
    return {
        "stopline": sum(1 for t, sf in ri.stopline.items() if f0 < sf <= f),
        "queue": sum(1 for s in speeds if s < QUEUE_SPEED_MPS),
        "density": len(ev) / ri.entry_len_m * 100.0,
        "rush_pcu": float(sum(p for _, _, p in ev)),
        "speed": float(np.mean(speeds)) if speeds else 0.0,
    }


def run_window(model_name: str, source: str, f0: int, horizon_s: int = 10, profile_path: str = None,
               apply_profile: bool = True) -> dict:
    """
    Simulate [f0, f0 + horizon_s] with the real signal replayed. Returns
    {"source", "f0", "model", "rows": [{"h_s", "real_<m>", "sim_<m>", "n_start", "n_all"}...]}.
    apply_profile=False keeps the parameter values already live (set by the caller).
    """
    ri = real_index(source)
    fd = ef.load_flight(source, cache=True)
    ctrl = ReplayController(ri.segments, start_frame=f0)
    gen = ef.iter_flight(model_name, source, max_frames=horizon_s * FPS, profile_path=profile_path,
                         progress=False, start_frame=f0, controller=ctrl, apply_profile=apply_profile,
                         cache_data=True)
    checkpoints = {f0 + h * FPS: h for h in range(1, horizon_s + 1)}
    start_ids, seen_entry, left_entry = None, set(), set()
    rows = []
    try:
        while True:
            fv = next(gen)
            on_entry = {c.track_id: c for c in fv.cars
                        if c.active and c.state == "entry" and c.current_road in ENTRY_ROADS}
            if start_ids is None:
                start_ids = {c.track_id for c in fv.cars if c.active}
            # stop-line crossings: on an entry road at some point in the window, now off it
            for tid in list(seen_entry - left_entry):
                if tid not in on_entry:
                    left_entry.add(tid)
            seen_entry.update(on_entry)
            f = fv.sim_frame
            if f not in checkpoints:
                continue
            speeds = [float(np.linalg.norm(c.vel)) for c in on_entry.values()]
            sim = {
                "stopline": len(left_entry),
                "queue": sum(1 for s in speeds if s < QUEUE_SPEED_MPS),
                "density": len(on_entry) / ri.entry_len_m * 100.0,
                "rush_pcu": float(sum(DEFAULT_PCU_WEIGHTS.get(getattr(c, "vehicle_class", "medium"), 1.0)
                                      for c in on_entry.values())),
                "speed": float(np.mean(speeds)) if speeds else 0.0,
            }
            real = _real_metrics(ri, f0, f)
            rp = ri.pos[f] if f < ri.n_frames else {}
            p0 = ri.pos[f0]
            err_start, err_all, err_still = [], [], []
            for c in fv.cars:
                if c.active and c.track_id in rp:
                    t = c.track_id
                    e = float(np.hypot(c.pos[0] - rp[t][0], c.pos[1] - rp[t][1]))
                    err_all.append(e)
                    if t in start_ids:
                        err_start.append(e)
                        if t in p0:
                            err_still.append(float(np.hypot(p0[t][0] - rp[t][0], p0[t][1] - rp[t][1])))
            sim["pos_err_start"] = float(np.mean(err_start)) if err_start else float("nan")
            sim["pos_err_all"] = float(np.mean(err_all)) if err_all else float("nan")
            sim["pos_err_stay_still"] = float(np.mean(err_still)) if err_still else float("nan")
            real["pos_err_start"] = real["pos_err_all"] = real["pos_err_stay_still"] = 0.0
            row = {"h_s": checkpoints[f], "n_start": len(err_start), "n_all": len(err_all)}
            row.update({f"real_{k}": v for k, v in real.items()})
            row.update({f"sim_{k}": v for k, v in sim.items()})
            rows.append(row)
    except StopIteration:
        pass
    # stop-line semantics for vehicles placed inside the box at f0: they never were on an entry
    # road in the simulation, and in the video their stop-line frame is before f0, so neither
    # side counts them.
    return {"source": source, "f0": f0, "model": model_name, "rows": rows}


def aggregate(results, metrics=METRICS, horizons=HORIZONS_S) -> list:
    """Per horizon and metric over windows: mean real, mean sim, bias, MAE, % error of the means,
    and WAPE (sum |sim - real| / sum |real|, %). Position error is already an error: its real
    value is 0 and only the sim column (mean metres) is meaningful."""
    out = []
    for h in horizons:
        rows = [r for res in results for r in res["rows"] if r["h_s"] == h]
        if not rows:
            continue
        for m in metrics:
            sim = np.array([r[f"sim_{m}"] for r in rows], dtype=float)
            real = np.array([r[f"real_{m}"] for r in rows], dtype=float)
            ok = ~np.isnan(sim)
            sim, real = sim[ok], real[ok]
            if not len(sim):
                continue
            d = sim - real
            rm, sm = float(real.mean()), float(sim.mean())
            out.append({"h_s": h, "metric": m, "n_windows": int(len(sim)), "real_mean": rm, "sim_mean": sm,
                        "bias": float(d.mean()), "mae": float(np.abs(d).mean()),
                        "pct_err_of_means": (sm - rm) / rm * 100.0 if abs(rm) > 1e-9 else None,
                        "wape_pct": float(np.abs(d).sum() / np.abs(real).sum() * 100.0)
                        if np.abs(real).sum() > 1e-9 else None})
    return out
