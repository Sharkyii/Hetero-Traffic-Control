"""
run_monte_carlo.py — Parallel benchmark over all drone flights and all model variants.

Runs every model in experiments.evaluate_flight.MODEL_NAMES on every flight (whole recording by
default) and writes per-run metrics plus a summary with two separate questions:

  1. Controller comparison (same driver model, different signal logic):
       H-QC-MPC (model1) vs fixed-time, and H-QC-MPC vs classic max-pressure.
  2. Driver-model fidelity (same controller, different driver model):
       which of model1 (one calibrated IDM for everyone) and model2 (per-driver online EKF)
       reproduces the real crossings in the drone data more closely.

Statistics. The simulator is deterministic: replaying a flight with the same parameters gives
identical results, so repeated "seeds" are copies, not samples (the previous version reported
p < 1e-9 from ten identical copies). The independent samples are the flights. Comparisons are
therefore paired per flight; with only a few flights report the per-flight differences and
treat the paired t-test as indicative only.
"""

import os
import sys
import json
import time
import argparse
from multiprocessing import cpu_count
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

import numpy as np

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from experiments.evaluate_flight import simulate_model, MODEL_NAMES

FLIGHTS = [
    "flight_dji003_21_8",
    "flight_dji0003_13_5",
    "flight_dji0007",
    "flight_dji0005_21_8",
]

# metric key -> True if higher is better
CONTROLLER_METRICS = {
    "completed_pcu": True,
    "completed_vehicles": True,
    "mean_time_in_system_s": False,
    "overall_mean_queue": False,
}
CONTROLLER_PAIRS = [
    ("model1_h_qc_mpc", "baseline_fixed_time"),
    ("model1_h_qc_mpc", "baseline_max_pressure"),
]
FIDELITY_MODELS = ["model1_h_qc_mpc", "model2_vehicle_online_learner"]
FIDELITY_METRICS = {  # sim key -> real key
    "completed_vehicles": "real_completed_vehicles",
    "mean_time_in_system_s": "real_mean_time_in_system_s",
}


def _worker(job):
    t0 = time.time()
    metrics, sim_log, params = simulate_model(
        model_name=job["model"], source=job["source"],
        max_frames=job["frames"], profile_path=job["profile_path"])
    elapsed = time.time() - t0
    save_dir = os.path.join(job["out_dir"], job["source"], job["model"])
    os.makedirs(save_dir, exist_ok=True)
    metrics["wall_clock_s"] = elapsed
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(save_dir, "simulation_log.json"), "w") as f:
        json.dump(sim_log, f)
    if params:
        with open(os.path.join(save_dir, "parameter_trajectories.json"), "w") as f:
            json.dump(params, f)
    return job, metrics, elapsed


def paired_comparison(a_vals, b_vals, higher_is_better):
    """Per-flight paired differences a - b, win count for a, and a paired t-test if n >= 3."""
    a, b = np.asarray(a_vals, float), np.asarray(b_vals, float)
    diff = a - b
    better = diff > 0 if higher_is_better else diff < 0
    out = {
        "n_flights": int(len(diff)),
        "mean_diff": float(np.mean(diff)) if len(diff) else None,
        "a_better_in": f"{int(better.sum())}/{len(diff)}",
        "paired_t_test": None,
    }
    if len(diff) >= 3 and np.ptp(diff) > 0:
        from scipy import stats
        t, p = stats.ttest_rel(a, b)
        out["paired_t_test"] = {"t": float(t), "p": float(p), "df": int(len(diff) - 1),
                                "note": "few flights: indicative only"}
    return out


def build_summary(runs, profile_path, frames, t_start):
    """runs: {source: {model: metrics}}"""
    flights = sorted(runs)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_clock_s": time.time() - t_start,
        "profile_path": profile_path,
        "frames": frames if frames is not None else "full recording",
        "note": ("Deterministic simulator: one run per flight and model. Samples are flights; "
                 "comparisons are paired per flight."),
        "flights": {},
        "controller_comparison": {},
        "driver_model_fidelity": {},
    }
    keep = ["duration_seconds", "spawned_vehicles", "completed_vehicles", "completed_pcu",
            "unfinished_vehicles", "mean_time_in_system_s", "mean_trip_time_s", "p95_trip_time_s",
            "mean_stopped_s", "overall_mean_queue", "phase_switches", "mean_green_duration_s",
            "saved_clearance_s", "in_junction_collisions", "wall_clock_s"]
    for src in flights:
        any_m = next(iter(runs[src].values()))
        summary["flights"][src] = {
            "real": {k: any_m.get(k) for k in ("real_spawned_vehicles", "real_completed_vehicles",
                                               "real_completed_pcu", "real_mean_trip_time_s",
                                               "real_mean_time_in_system_s")},
            **{m: {k: runs[src][m].get(k) for k in keep} for m in MODEL_NAMES if m in runs[src]},
        }

    for a, b in CONTROLLER_PAIRS:
        both = [s for s in flights if a in runs[s] and b in runs[s]]
        if not both:
            continue
        entry = {"flights": both}
        for key, hib in CONTROLLER_METRICS.items():
            entry[key] = {
                "per_flight": {s: {"a": runs[s][a][key], "b": runs[s][b][key]} for s in both},
                **paired_comparison([runs[s][a][key] for s in both], [runs[s][b][key] for s in both], hib),
            }
        summary["controller_comparison"][f"{a}_vs_{b}"] = entry

    fid = {}
    for key, real_key in FIDELITY_METRICS.items():
        fid[key] = {}
        for m in FIDELITY_MODELS:
            errs = {}
            for s in flights:
                if m not in runs[s]:
                    continue
                real = runs[s][m].get(real_key)
                if real:
                    errs[s] = abs(runs[s][m][key] - real) / real * 100.0
            fid[key][m] = {"abs_pct_error_per_flight": errs,
                           "mean_abs_pct_error": float(np.mean(list(errs.values()))) if errs else None}
    summary["driver_model_fidelity"] = fid
    return summary


def print_summary(summary):
    short = {"baseline_fixed_time": "FixedTime", "baseline_max_pressure": "MaxPress",
             "model1_h_qc_mpc": "HQC(M1)", "model2_vehicle_online_learner": "HQC+EKF(M2)"}
    for src, d in summary["flights"].items():
        models = [m for m in MODEL_NAMES if m in d]
        print(f"\n{src}  ({d[models[0]]['duration_seconds']:.0f} s)")
        print(f"  {'':30}" + "".join(f"{short[m]:>13}" for m in models) + f"{'REAL':>10}")
        for label, key, real_key in [("completed vehicles", "completed_vehicles", "real_completed_vehicles"),
                                     ("completed PCU", "completed_pcu", "real_completed_pcu"),
                                     ("mean time in system (s)", "mean_time_in_system_s", "real_mean_time_in_system_s"),
                                     ("mean queue (veh)", "overall_mean_queue", None),
                                     ("clearance saved vs 6 s (s)", "saved_clearance_s", None)]:
            vals = "".join(f"{d[m][key]:>13.1f}" for m in models)
            real = f"{d['real'][real_key]:>10.1f}" if real_key else ""
            print(f"  {label:30}{vals}{real}")

    print("\nController comparison (paired per flight):")
    for name, entry in summary["controller_comparison"].items():
        print(f"  {name}")
        for key in CONTROLLER_METRICS:
            e = entry[key]
            tt = e["paired_t_test"]
            p = f"p={tt['p']:.3f}" if tt else "no test"
            print(f"    {key:24} mean diff {e['mean_diff']:+8.2f}   H-QC-MPC better in {e['a_better_in']}   ({p})")

    print("\nDriver-model fidelity (mean |sim - real| / real, lower is better):")
    for key, per_model in summary["driver_model_fidelity"].items():
        vals = "   ".join(f"{short[m]}: {v['mean_abs_pct_error']:.1f}%" for m, v in per_model.items()
                         if v["mean_abs_pct_error"] is not None)
        print(f"  {key:24} {vals}")


def run_benchmark(frames=None, workers=None, profile_path=None, out_dir="results/logs/benchmark",
                  flights=None, models=None):
    workers = workers or max(1, min(16, cpu_count()))
    profile_path = profile_path or os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")
    flights = flights or FLIGHTS
    models = models or MODEL_NAMES
    out_abs = out_dir if os.path.isabs(out_dir) else os.path.join(ROOT_DIR, out_dir)
    os.makedirs(out_abs, exist_ok=True)

    jobs = [{"model": m, "source": s, "frames": frames, "profile_path": profile_path, "out_dir": out_abs}
            for s in flights for m in models]
    print(f"\nBenchmark: {len(flights)} flights x {len(models)} models = {len(jobs)} runs | "
          f"{workers} workers | frames: {frames or 'full recording'}\nProfile: {profile_path}\nOutput: {out_abs}\n",
          flush=True)

    t_start = time.time()
    runs = defaultdict(dict)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_worker, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                _, metrics, elapsed = fut.result()
            except Exception as exc:  # keep the other runs going
                failures.append({"source": job["source"], "model": job["model"], "error": repr(exc)})
                print(f"  [{i}/{len(jobs)}] FAILED {job['source']} {job['model']}: {exc!r}", flush=True)
                continue
            runs[job["source"]][job["model"]] = metrics
            print(f"  [{i}/{len(jobs)}] {job['source']:<20} {job['model']:<30} {elapsed:6.0f}s | "
                  f"{metrics['completed_vehicles']} done (real {metrics['real_completed_vehicles']})", flush=True)

    summary = build_summary(runs, profile_path, frames, t_start)
    summary["failures"] = failures
    out_file = os.path.join(out_abs, "benchmark_summary.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print_summary(summary)
    print(f"\nSummary written to {out_file}  (total {summary['wall_clock_s'] / 60:.1f} min)\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark all model variants on all drone flights.")
    parser.add_argument("--frames", type=int, default=None, help="Frames per flight (default: whole recording)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default: min(16, cpu_count))")
    parser.add_argument("--profile", default=None, help="Calibrated profile (default: calibration/profiles/universal_profile.json)")
    parser.add_argument("--out-dir", default="results/logs/benchmark", help="Output directory")
    parser.add_argument("--flights", nargs="+", default=None, choices=FLIGHTS, help="Subset of flights")
    parser.add_argument("--models", nargs="+", default=None, choices=MODEL_NAMES, help="Subset of models")
    parser.add_argument("--seeds", type=int, default=None, help=argparse.SUPPRESS)  # accepted for old commands; ignored
    args = parser.parse_args()
    if args.seeds and args.seeds > 1:
        print("Note: --seeds is ignored. The simulator is deterministic, so extra seeds would be identical copies.")
    run_benchmark(frames=args.frames, workers=args.workers, profile_path=args.profile,
                  out_dir=args.out_dir, flights=args.flights, models=args.models)
