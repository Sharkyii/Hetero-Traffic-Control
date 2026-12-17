"""
calibrate_main_sim.py: calibrate the driver parameters in the main simulator against the video.

Each candidate parameter set is scored on the calibration windows (window_drift.py): the
simulation starts from the real state at a window's first frame and the real signal is replayed.
Two errors are measured over horizons 1..10 s and averaged over windows:
  P  mean distance (m) between simulated and real vehicles (same track id), for the vehicles on
     the road at the window start
  D  mean absolute error in the number of vehicles that crossed a stop line since the start
The score is P / P0 + D / D0, with P0, D0 the errors of the starting profile (equal weight).
Position error alone is not used: for queued vehicles "stay still" is a strong prediction, so
minimising P alone drives the drivers to accelerate less and the discharge falls further
below the video (seen in a local test: P 4.44 -> 4.01 m, stop-line deficit 11 -> 15 vehicles
per 10 s). --objective pos restores the position-only score.
Windows start every 5 s; even windows calibrate, odd windows are held out for drift_study.py.

Only parameters that change the main simulation are tuned (the other entries of the profile
have no effect on it and are copied unchanged from the starting profile):
  idm.IDM_A, idm.IDM_B, idm.IDM_T, idm.IDM_S0, lane.WALL_REPULSION_STRENGTH, lane.WALL_REPULSION_RANGE
within the bounds of calibration/param_space.py. Search: (1+lambda) evolution strategy in
log-scaled, bound-normalised coordinates, starting from the given profile; the step size grows
after an improving generation and shrinks otherwise. Candidates of one generation run in
parallel (fork pool; the flights are loaded once in the parent).

Usage:
  python experiments/calibrate_main_sim.py --out results/signal_study/calibration \
      --start-profile calibration/profiles/segment_fit_2026-12-16.json \
      --workers 32 --lam 24 --generations 8
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from calibration import param_profile, param_space  # noqa: E402
from experiments import window_drift as wd  # noqa: E402

TUNED = ["idm.IDM_A", "idm.IDM_B", "idm.IDM_T", "idm.IDM_S0",
         "lane.WALL_REPULSION_STRENGTH", "lane.WALL_REPULSION_RANGE"]
BOUNDS = {name: (lo, hi) for name, _, _, lo, hi in param_space.PARAMS}
MODEL = "model1_h_qc_mpc"   # driver model of the simulation (the signal is the replayed one)


def to_z(values):
    return np.array([math.log(values[n] / BOUNDS[n][0]) / math.log(BOUNDS[n][1] / BOUNDS[n][0]) for n in TUNED])


def from_z(z, base):
    v = dict(base)
    for n, zi in zip(TUNED, np.clip(z, 0.0, 1.0)):
        lo, hi = BOUNDS[n]
        v[n] = float(lo * (hi / lo) ** zi)
    return v


def _window_task(args):
    cand_id, values, source, f0, horizon_s = args
    param_space.apply(values)
    res = wd.run_window(MODEL, source, f0, horizon_s=horizon_s, apply_profile=False)
    return cand_id, res


def window_errors(res):
    """(position error m, stop-line count MAE) of one window, averaged over horizons."""
    errs = [r["sim_pos_err_start"] for r in res["rows"] if not math.isnan(r["sim_pos_err_start"])]
    dis = [abs(r["sim_stopline"] - r["real_stopline"]) for r in res["rows"]]
    return (float(np.mean(errs)) if errs else float("nan"), float(np.mean(dis)) if dis else float("nan"))


def score(r, ref, objective):
    if objective == "pos":
        return r["pos_err_m"]
    return r["pos_err_m"] / ref["pos_err_m"] + r["stopline_mae"] / max(ref["stopline_mae"], 1e-6)


def evaluate(pool, candidates, windows, horizon_s):
    """candidates: list of value dicts. Returns per candidate: score and side metrics."""
    tasks = [(i, c, src, f0, horizon_s) for i, c in enumerate(candidates) for src, f0 in windows]
    # longest flights first, so the slowest windows do not finish last
    order = {s: k for k, s in enumerate(["flight_dji003_21_8", "flight_dji0003_13_5", "flight_dji0007",
                                         "flight_dji0005_21_8"])}
    tasks.sort(key=lambda t: order.get(t[2], 9))
    per = [[] for _ in candidates]
    for cid, res in pool.imap_unordered(_window_task, tasks, chunksize=1):
        per[cid].append(res)
    out = []
    for results in per:
        errs = np.array([window_errors(r) for r in results], dtype=float)
        agg = {(a["h_s"], a["metric"]): a for a in wd.aggregate(results)}
        out.append({
            "pos_err_m": float(np.nanmean(errs[:, 0])) if len(errs) else float("inf"),
            "stopline_mae": float(np.nanmean(errs[:, 1])) if len(errs) else float("inf"),
            "pos_err_10s_m": agg.get((10, "pos_err_start"), {}).get("sim_mean"),
            "stopline_bias_10s": agg.get((10, "stopline"), {}).get("bias"),
            "queue_bias_10s": agg.get((10, "queue"), {}).get("bias"),
            "speed_bias_10s": agg.get((10, "speed"), {}).get("bias"),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "signal_study", "calibration"))
    ap.add_argument("--start-profile", default=os.path.join(ROOT_DIR, "calibration", "profiles",
                                                            "segment_fit_2026-12-16.json"))
    ap.add_argument("--flights", nargs="*", default=wd.STUDY_FLIGHTS)
    ap.add_argument("--every-s", type=float, default=5.0, help="window spacing (s)")
    ap.add_argument("--horizon-s", type=int, default=10)
    ap.add_argument("--max-windows", type=int, default=0, help="cap calibration windows per flight (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--lam", type=int, default=24, help="candidates per generation")
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--sigma0", type=float, default=0.08, help="initial step in normalised log units")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--objective", choices=["pos+discharge", "pos"], default="pos+discharge")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = param_profile.load(args.start_profile)
    param_space.apply(base)
    base = param_space.capture()    # every parameter, starting-profile values

    windows, held_out = [], []
    for src in args.flights:
        wd.real_index(src)          # load in the parent; workers inherit it on fork
        cal, ho = wd.split_windows(wd.window_starts(src, every_s=args.every_s, horizon_s=args.horizon_s))
        if args.max_windows:
            cal = cal[:: max(1, len(cal) // args.max_windows)][: args.max_windows]
        windows += [(src, f) for f in cal]
        held_out += [(src, f) for f in ho]
    with open(os.path.join(args.out, "windows.json"), "w") as f:
        json.dump({"calibration": windows, "held_out": held_out, "every_s": args.every_s,
                   "horizon_s": args.horizon_s}, f, indent=1)
    print(f"{len(windows)} calibration windows, {len(held_out)} held out; {args.workers} workers", flush=True)

    rng = np.random.default_rng(args.seed)
    hist_path = os.path.join(args.out, "history.csv")
    fields = ["generation", "candidate", "accepted"] + TUNED + ["score", "pos_err_m", "stopline_mae", "pos_err_10s_m",
                                                                "stopline_bias_10s", "queue_bias_10s",
                                                                "speed_bias_10s", "sigma"]
    hist = open(hist_path, "w", newline="")
    writer = csv.DictWriter(hist, fieldnames=fields)
    writer.writeheader()

    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(args.workers) as pool:
        parent = dict(base)
        res = evaluate(pool, [parent], windows, args.horizon_s)[0]
        ref = base_res = res
        res["score"] = best = score(res, ref, args.objective)
        writer.writerow({"generation": 0, "candidate": 0, "accepted": True, "sigma": args.sigma0,
                         **{n: parent[n] for n in TUNED}, **res})
        hist.flush()
        print(f"gen 0  start profile  score {best:.3f}  position {res['pos_err_m']:.3f} m  "
              f"stop-line MAE {res['stopline_mae']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
        sigma = args.sigma0
        z_parent = to_z(parent)
        best_res = res
        for g in range(1, args.generations + 1):
            zs = [z_parent + sigma * rng.standard_normal(len(TUNED)) for _ in range(args.lam)]
            cands = [from_z(z, parent) for z in zs]
            results = evaluate(pool, cands, windows, args.horizon_s)
            for r in results:
                r["score"] = score(r, ref, args.objective)
            k = int(np.argmin([r["score"] for r in results]))
            improved = results[k]["score"] < best
            for i, (c, r) in enumerate(zip(cands, results)):
                writer.writerow({"generation": g, "candidate": i, "accepted": improved and i == k,
                                 "sigma": sigma, **{n: c[n] for n in TUNED}, **r})
            hist.flush()
            if improved:
                best, parent, z_parent, best_res = results[k]["score"], cands[k], to_z(cands[k]), results[k]
                sigma *= 1.3
            else:
                sigma *= 0.7
            print(f"gen {g}  best {best:.3f}  position {best_res['pos_err_m']:.3f} m  stop-line MAE "
                  f"{best_res['stopline_mae']:.2f}  (this gen {results[k]['score']:.3f})  sigma {sigma:.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    hist.close()

    meta = {"method": "(1+lambda)-ES on calibration windows, main simulator, real signal replayed",
            "objective": args.objective,
            "objective_definition": "P/P0 + D/D0: P mean position error (m) over 1..10 s of vehicles present "
                                    "at window start; D mean |stop-line count error|; 0 = starting profile"
                                    if args.objective != "pos" else "P: mean position error (m)",
            "start_profile": os.path.relpath(args.start_profile, ROOT_DIR),
            "start_metrics": base_res, "best_metrics": best_res, "best_score": best, "tuned": TUNED, "flights": args.flights,
            "calibration_windows": len(windows), "lam": args.lam, "generations": args.generations,
            "seed": args.seed, "wall_clock_s": round(time.time() - t0, 1)}
    param_profile.save(os.path.join(args.out, "calibrated_profile.json"), parent, meta)
    print("saved", os.path.join(args.out, "calibrated_profile.json"))
    for n in TUNED:
        print(f"  {n:30s} {base[n]:10.4f} -> {parent[n]:10.4f}")


if __name__ == "__main__":
    main()
