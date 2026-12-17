"""
Ground-truth quantities extracted from the drone trajectories.

1. Car-following observations for the online EKF learner (Model 2).
   For every non-static vehicle on an entry approach with a same-lane leader ahead,
   per frame: own speed v, bumper gap g to the leader, closing speed dv and own
   longitudinal acceleration a, all in SI units. The learner fits each driver's IDM
   parameters to what that real driver did, not to the simulator's own output.

2. Real entry->exit crossings, the validation target for the simulator:
   which vehicles first seen on an entry approach reached an exit road, and when.

Speeds come from the CSV `robust_speed` column, which is in pixels per frame.
"""

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
from matplotlib.path import Path

from simulation.config import (
    ENTRY_ROADS, EXIT_ROADS, FPS, METERS_PER_PIXEL,
)
from models.vehicle_classifier import classify_track

LATERAL_THRESHOLD_M = 1.5   # same as models.idm.LATERAL_THRESHOLD
MAX_FOLLOWING_GAP_M = 40.0  # beyond this the driver is not car-following
MIN_FOLLOWING_GAP_M = 0.1


def _road_membership(xs: np.ndarray, ys: np.ndarray, roads: dict) -> np.ndarray:
    """Road number containing each point (0 = none), entry roads checked first like which_road()."""
    pts = np.column_stack([xs, ys])
    out = np.zeros(len(xs), dtype=int)
    for num in list(ENTRY_ROADS) + list(EXIT_ROADS):
        if num not in roads:
            continue
        inside = Path(np.asarray(roads[num]["polygon"], dtype=float)).contains_points(pts)
        out[(out == 0) & inside] = num
    return out


def build_real_observations(loader, roads: dict, cfg: dict,
                            box_polygon=None) -> Tuple[Dict[int, Dict[int, tuple]], Dict[int, dict]]:
    """
    Returns
    -------
    obs : {frame: {track_id: (v_mps, gap_m, dv_mps, accel_mps2)}}
    crossings : {track_id: {"entry_road", "exit_road", "entry_frame", "exit_frame", "w", "h"}}
        ("w", "h" = true length, width in px when the loader provides true_size)
        One entry per non-static track seen on an entry road; exit_* are None if it never
        reached an exit road during the recording.
        With box_polygon (the junction "middle" polygon, original pixels) each completed
        crossing also gets "used_box" (did any sample between leaving the entry road and
        reaching the exit road fall inside the box) and, for crossings that never used it
        (free-left slip roads, same-arm turns), "slip_path_px": the real path in original
        pixels from the last entry-road sample to the first exit-road sample.
    """
    static = loader.static_ids
    # Columnar arrays straight from the loader (a list of per-row tuples plus a
    # (track, frame) dict cost ~580 MB on the 1.5 M-row flight 003).
    n = sum(1 for recs in loader.cars_by_frame.values() for r in recs if r["track_id"] not in static)
    if n == 0:
        return {}, {}
    frame = np.empty(n, dtype=np.int64)
    tid = np.empty(n, dtype=np.int64)
    x, y, w, h, spd = (np.empty(n) for _ in range(5))
    k = 0
    for fn, recs in loader.cars_by_frame.items():
        for r in recs:
            if r["track_id"] in static:
                continue
            frame[k], tid[k] = fn, r["track_id"]
            x[k], y[k], w[k], h[k], spd[k] = r["x"], r["y"], r["w"], r["h"], r["robust_speed"]
            k += 1
    v = spd * METERS_PER_PIXEL * FPS  # px/frame -> m/s (same as px_per_frame_to_mps)
    del spd
    road = _road_membership(x, y, roads)

    # --- per-track speed history for causal acceleration estimates ---
    # Speed at (track, frame) via a sorted key array; for a duplicated (track, frame)
    # the last row wins, as in a dict built in row order.
    key = tid * (int(frame.max()) + 3) + frame
    order_k = np.argsort(key, kind="stable")
    key_sorted = key[order_k]
    last = np.r_[key_sorted[1:] != key_sorted[:-1], True]
    ukeys, uvals = key_sorted[last], v[order_k][last]
    stride = int(frame.max()) + 3

    def _speed(t: int, f: int):
        q = t * stride + f
        i = int(np.searchsorted(ukeys, q))
        return float(uvals[i]) if i < len(ukeys) and ukeys[i] == q else None

    def accel(t: int, f: int):
        v_now = _speed(t, f)
        if v_now is None:
            return None
        v_prev2 = _speed(t, f - 2)
        if v_prev2 is not None:
            return (v_now - v_prev2) * FPS / 2.0
        v_prev1 = _speed(t, f - 1)
        if v_prev1 is not None:
            return (v_now - v_prev1) * FPS
        return None

    # --- car-following observations on entry roads ---
    obs: Dict[int, Dict[int, tuple]] = defaultdict(dict)
    # Vehicle length from the track's true size (loader.true_size) when available: the raw
    # axis-aligned box overstates the length of vehicles on a diagonal road.
    true_size = getattr(loader, "true_size", None) or {}
    if true_size:
        uniq, inv = np.unique(tid, return_inverse=True)
        tl = np.array([true_size[int(t)][0] if int(t) in true_size else np.nan for t in uniq])[inv]
        length_px = np.where(np.isnan(tl), np.maximum(w, h), tl)
    else:
        length_px = np.maximum(w, h)
    half_len = length_px * METERS_PER_PIXEL / 2.0
    pos_m = np.column_stack([x, y]) * METERS_PER_PIXEL
    order = np.lexsort((road, frame))
    frame_s, road_s = frame[order], road[order]
    boundaries = np.flatnonzero(np.diff(frame_s) | np.diff(road_s)) + 1
    for grp in np.split(order, boundaries):
        r = int(road[grp[0]])
        if r not in ENTRY_ROADS or len(grp) < 2:
            continue
        d = np.asarray(cfg[r]["direction"], dtype=float)
        d = d / (np.linalg.norm(d) + 1e-12)
        perp = np.array([-d[1], d[0]])
        p = pos_m[grp] @ d
        lat = pos_m[grp] @ perp
        front = p + half_len[grp]
        back = p - half_len[grp]
        ahead = p[None, :] > p[:, None]                      # [i, j]: j is ahead of i
        same_lane = np.abs(lat[None, :] - lat[:, None]) < LATERAL_THRESHOLD_M
        cand = np.where(ahead & same_lane, p[None, :], np.inf)
        j = np.argmin(cand, axis=1)
        has_leader = np.isfinite(cand[np.arange(len(grp)), j])
        f = int(frame[grp[0]])
        for i in np.flatnonzero(has_leader):
            gi, gj = grp[i], grp[j[i]]
            gap = float(back[j[i]] - front[i])
            if not (MIN_FOLLOWING_GAP_M < gap < MAX_FOLLOWING_GAP_M):
                continue
            a = accel(int(tid[gi]), f)
            if a is None:
                continue
            obs[f][int(tid[gi])] = (float(v[gi]), gap, float(v[gi] - v[gj]), float(a))

    # --- real entry -> exit crossings ---
    crossings: Dict[int, dict] = {}
    box_path = Path(np.asarray(box_polygon, dtype=float)) if box_polygon is not None else None
    by_track = defaultdict(list)
    for k in np.argsort(frame, kind="stable"):
        by_track[int(tid[k])].append(k)
    for t, idxs in by_track.items():
        entry_k = next((k for k in idxs if road[k] in ENTRY_ROADS), None)
        if entry_k is None:
            continue
        exit_k = next((k for k in idxs if frame[k] > frame[entry_k] and road[k] in EXIT_ROADS), None)
        crossings[t] = {
            "entry_road": int(road[entry_k]),
            "entry_frame": int(frame[entry_k]),
            "exit_road": int(road[exit_k]) if exit_k is not None else None,
            "exit_frame": int(frame[exit_k]) if exit_k is not None else None,
            "vehicle_class": classify_track(loader, t, float(w[entry_k]), float(h[entry_k])),
            "w": float(true_size[t][0]) if t in true_size else float(w[entry_k]),
            "h": float(true_size[t][1]) if t in true_size else float(h[entry_k]),
        }
        # Stop-line crossing: the first sample after the vehicle's last sample on an entry road
        # (before it reached an exit road), i.e. when it left its approach for the box or a
        # slip road. None if the track ends on the approach. "left_into_box": did it then enter
        # the box (up to its exit road, or within 10 s if it never reached one).
        end = idxs.index(exit_k) if exit_k is not None else len(idxs) - 1
        on_entry = [i for i in range(end + 1) if road[idxs[i]] in ENTRY_ROADS]
        last_on = on_entry[-1]
        if last_on < len(idxs) - 1:
            crossings[t]["stopline_frame"] = int(frame[idxs[last_on + 1]])
            if box_polygon is not None:
                after = idxs[last_on + 1:(end + 1) if exit_k is not None else min(len(idxs), last_on + 41)]
                crossings[t]["left_into_box"] = bool(
                    box_path.contains_points(np.column_stack([x[after], y[after]])).any())
        else:
            crossings[t]["stopline_frame"] = None
        if box_polygon is not None and exit_k is not None:
            pos = idxs.index(exit_k)
            last_entry = max(i for i in range(pos) if road[idxs[i]] in ENTRY_ROADS)
            seg = idxs[last_entry:pos + 1]
            pts = np.column_stack([x[seg], y[seg]])
            used = bool(box_path.contains_points(pts).any())
            crossings[t]["used_box"] = used
            if not used:
                crossings[t]["slip_path_px"] = [(float(a), float(b)) for a, b in pts]
    return dict(obs), crossings
