"""
drift_study.py: Result 1. Drift and error between the simulation and the video at 1..10 s.

On the held-out windows (window_drift.py; every other 5 s window, not used for calibration),
each configuration is started from the real state of the video and run with the real signal
replayed. At every horizon h = 1..10 s it is compared with the video:
  stop-line crossings since the start, queue, density, rush PCU, mean speed on entry roads,
  and the position error of the vehicles that were on the road at the start (with the error of
  a "stay where you are" prediction as a reference).

Configurations (driver models; the signal is always the replayed real one):
  model1_calibrated   IDM drivers, profile calibrated in the main simulator
  model1_previous     IDM drivers, previous profile (calibrated on road segments only)
  model2_calibrated   drivers with the online EKF learner, warm-started on the video before the
                      window, on top of the calibrated profile
  model2_previous     the same on the previous profile

Writes to --out: window_rows.csv (every window, horizon and metric), drift_by_horizon.csv
(aggregated over all flights), drift_by_flight.csv, drift_summary.json, and fig_drift_1_10s.png.

Usage:
  python experiments/drift_study.py --calibrated results/gcp_run_2026-12-17/calibration/calibrated_profile.json \
      --windows results/gcp_run_2026-12-17/calibration/windows.json --out results/signal_study/drift
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from experiments import window_drift as wd  # noqa: E402

PREVIOUS = os.path.join(ROOT_DIR, "calibration", "profiles", "segment_fit_2026-12-16.json")
LABELS = {
    "stopline": "Stop-line crossings since start (veh)",
    "queue": "Queue on entry roads (veh < 0.8 m/s)",
    "density": "Density on entry roads (veh / 100 m)",
    "rush_pcu": "Rush on entry roads (PCU)",
    "speed": "Mean speed on entry roads (m/s)",
    "pos_err_start": "Position error, vehicles present at start (m)",
}


def _task(args):
    label, model, profile, source, f0, horizon_s = args
    res = wd.run_window(model, source, f0, horizon_s=horizon_s, profile_path=profile, apply_profile=True)
    res["config"] = label
    return res


def plot(by_h, configs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a6fdb", "#e0782f", "#1a9e77", "#b04fb0"]   # fixed order, one per configuration
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for ax, (m, title) in zip(axes.flat, LABELS.items()):
        rows = [r for r in by_h if r["metric"] == m]
        if not rows:
            continue
        hs = sorted({r["h_s"] for r in rows})
        if m != "pos_err_start":
            real = [next(r["real_mean"] for r in rows if r["h_s"] == h and r["config"] == configs[0]) for h in hs]
            ax.plot(hs, real, color="#222222", lw=2.2, label="Video (real)")
        else:
            still = [next((r["sim_mean"] for r in by_h if r["metric"] == "pos_err_stay_still"
                           and r["h_s"] == h and r["config"] == configs[0]), None) for h in hs]
            ax.plot(hs, still, color="#888888", lw=2, ls="--", label="Stay-still prediction")
        for c, col in zip(configs, colors):
            ys = [next((r["sim_mean"] for r in rows if r["h_s"] == h and r["config"] == c), None) for h in hs]
            ax.plot(hs, ys, color=col, lw=2, marker="o", ms=4, label=c)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Horizon (s)")
        ax.set_xticks(hs)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Simulation vs video at 1-10 s horizons (held-out windows, real signal replayed)", fontsize=12)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", required=True, help="calibrated profile from calibrate_main_sim.py")
    ap.add_argument("--previous", default=PREVIOUS)
    ap.add_argument("--windows", default=None, help="windows.json from calibrate_main_sim.py (held_out used)")
    ap.add_argument("--flights", nargs="*", default=wd.STUDY_FLIGHTS)
    ap.add_argument("--horizon-s", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-windows", type=int, default=0, help="cap windows per flight (0 = all)")
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "signal_study", "drift"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.windows:
        windows = [tuple(w) for w in json.load(open(args.windows))["held_out"] if w[0] in args.flights]
    else:
        windows = [(s, f) for s in args.flights for f in wd.split_windows(wd.window_starts(s, horizon_s=args.horizon_s))[1]]
    if args.max_windows:
        capped = []
        for s in args.flights:
            ws = [w for w in windows if w[0] == s]
            capped += ws[:: max(1, len(ws) // args.max_windows)][: args.max_windows]
        windows = capped
    for s in {w[0] for w in windows}:
        wd.real_index(s)            # load once in the parent; workers inherit it on fork

    configs = {"model1_calibrated": ("model1_h_qc_mpc", args.calibrated),
               "model1_previous": ("model1_h_qc_mpc", args.previous),
               "model2_calibrated": ("model2_vehicle_online_learner", args.calibrated),
               "model2_previous": ("model2_vehicle_online_learner", args.previous)}
    order = {s: k for k, s in enumerate(["flight_dji003_21_8", "flight_dji0003_13_5", "flight_dji0007",
                                         "flight_dji0005_21_8"])}
    tasks = sorted([(lab, m, p, s, f, args.horizon_s) for lab, (m, p) in configs.items() for s, f in windows],
                   key=lambda t: order.get(t[3], 9))
    print(f"{len(windows)} held-out windows x {len(configs)} configurations, {args.workers} workers", flush=True)
    t0 = time.time()
    results = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
            results.append(res)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} windows done ({time.time() - t0:.0f} s)", flush=True)

    with open(os.path.join(args.out, "window_rows.csv"), "w", newline="") as f:
        w = None
        for res in sorted(results, key=lambda r: (r["config"], r["source"], r["f0"])):
            for row in res["rows"]:
                out = {"config": res["config"], "source": res["source"], "f0": res["f0"], **row}
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(out))
                    w.writeheader()
                w.writerow(out)

    by_h, by_flight = [], []
    for lab in configs:
        rs = [r for r in results if r["config"] == lab]
        by_h += [{"config": lab, **a} for a in wd.aggregate(rs)]
        for s in args.flights:
            by_flight += [{"config": lab, "source": s, **a} for a in wd.aggregate([r for r in rs if r["source"] == s])]
    for name, rows in (("drift_by_horizon.csv", by_h), ("drift_by_flight.csv", by_flight)):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary = {"windows": len(windows), "configs": {k: {"model": m, "profile": os.path.relpath(p, ROOT_DIR)}
                                                     for k, (m, p) in configs.items()},
               "flights": args.flights, "wall_clock_s": round(time.time() - t0, 1),
               "at_10s": [r for r in by_h if r["h_s"] == args.horizon_s]}
    with open(os.path.join(args.out, "drift_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    plot(by_h, list(configs), os.path.join(args.out, "fig_drift_1_10s.png"))

    print("\nAt 10 s (all held-out windows):")
    print(f"  {'metric':20s} {'config':20s} {'real':>8} {'sim':>8} {'diff':>8} {'MAE':>8} {'%err':>7} {'WAPE%':>7}")
    for r in summary["at_10s"]:
        pe = "" if r["pct_err_of_means"] is None else f"{r['pct_err_of_means']:7.1f}"
        wp = "" if r["wape_pct"] is None else f"{r['wape_pct']:7.1f}"
        print(f"  {r['metric']:20s} {r['config']:20s} {r['real_mean']:8.2f} {r['sim_mean']:8.2f} "
              f"{r['bias']:8.2f} {r['mae']:8.2f} {pe:>7} {wp:>7}")


if __name__ == "__main__":
    main()
