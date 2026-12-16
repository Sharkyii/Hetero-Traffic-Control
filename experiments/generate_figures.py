"""
experiments/generate_figures.py — publication figures, read only from benchmark output.

Input: a benchmark directory containing benchmark_summary.json and per-run metrics/logs.
Output: six PNG figures and figure_data.csv in the requested output directory.

Figures
  1  Completed vehicles per flight: four models vs the real drone count
  2  Mean time in system per flight: four models vs real
  3  Mean queue per approach arm, per flight (small multiples)
  4  Calibration objective before and after tuning
  5  Online-EKF parameter trajectories of the longest-observed drivers, with the global
     calibrated prior and the EKF's hard bounds (a driver sitting on a bound is pinned)
  6  Completion relative to real counts and in-junction collision counts

No significance labels are drawn: this deterministic benchmark has one run per controller
and flight, so comparisons are paired across the four flights.
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
OUTPUT_DIR = os.path.join(ROOT_DIR, "results", "figures")
BENCH_DIR = os.path.join(ROOT_DIR, "results", "logs", "benchmark")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.labelsize": 10, "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})
COLOR_SPINE = "#475569"
COLOR_GRID = "#E2E8F0"
COLOR_TEXT = "#191919"
COLOR_TEXT_2 = "#666666"
COLOR_REAL = "#191919"

# Fixed categorical order (validated: CVD-separable; values are labelled on every bar).
MODELS = [
    ("baseline_fixed_time", "Fixed-time", "#257de0"),
    ("baseline_max_pressure", "Max-pressure", "#f47230"),
    ("model1_h_qc_mpc", "H-QC-MPC", "#00b894"),
    ("model2_vehicle_online_learner", "H-QC-MPC + EKF drivers", "#f2a600"),
]
FLIGHT_LABELS = {
    "flight_dji0003_13_5": "Flight 0003",
    "flight_dji0005_21_8": "Flight 0005",
    "flight_dji0007": "Flight 0007",
    "flight_dji003_21_8": "Flight 003",
}


def style_axis(ax, grid_axis="y"):
    """Applies clean academic styling by removing superfluous spines and setting subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_SPINE)
    ax.spines["bottom"].set_color(COLOR_SPINE)
    ax.tick_params(colors=COLOR_SPINE, width=0.8, length=4)
    if grid_axis == "y":
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.85)
        ax.xaxis.grid(False)
    elif grid_axis == "x":
        ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.85)
        ax.yaxis.grid(False)
    elif grid_axis == "both":
        ax.grid(True, linestyle="--", linewidth=0.7, color=COLOR_GRID, alpha=0.85)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def plot_figure_4(summary, bench_dir, rows):
    """Figure 4: calibration objective before tuning and at the selected profile."""
    profile_path = os.path.join(os.path.dirname(bench_dir),
                                "calibration", "universal_profile.json")
    if not os.path.exists(profile_path):
        profile_path = summary.get("profile_path", "")
    if not profile_path or not os.path.exists(profile_path):
        return
    with open(profile_path) as f:
        profile = json.load(f)
    meta = profile.get("meta", {})
    baseline = meta.get("baseline_score")
    best = meta.get("best_score")
    if baseline is None or best is None:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    style_axis(ax, grid_axis="y")
    labels = ["Initial profile", "Best tuned profile"]
    vals = [baseline, best]
    bars = ax.bar(labels, vals, color=["#94A3B8", "#00b894"], width=0.58)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                ha="center", va="bottom", color=COLOR_TEXT, fontweight="bold")
    note = f"{meta.get('trials', '?')} trials total; lower is better."
    ax.set_ylabel("Calibration objective score")
    ax.set_title("Calibration result: modest objective improvement", loc="left")
    ax.text(0.5, 0.96, note, transform=ax.transAxes, ha="center", va="top", color=COLOR_TEXT_2)
    ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig4_calibration_score.png"))
    plt.close(fig)
    rows.extend([("fig4", "calibration", "initial", "objective_score", baseline),
                 ("fig4", "calibration", "best", "objective_score", best)])




def _load(bench_dir):
    path = os.path.join(bench_dir, "benchmark_summary.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run `python3 main.py --benchmark` first.")
    with open(path) as f:
        summary = json.load(f)
    flights = [f for f in FLIGHT_LABELS if f in summary["flights"]] + \
              [f for f in summary["flights"] if f not in FLIGHT_LABELS]
    return summary, flights


def _model_metrics(bench_dir, flight, model):
    p = os.path.join(bench_dir, flight, model, "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _grouped_bars(ax, flights, values, real, fmt):
    """values[model_key][i] per flight; real[i] drawn as a black reference tick."""
    n = len(MODELS)
    width = 0.8 / n
    x = np.arange(len(flights))
    for k, (key, label, color) in enumerate(MODELS):
        xs = x - 0.4 + width * (k + 0.5)
        vals = [np.nan if v is None else v for v in values[key]]
        bars = ax.bar(xs, vals, width * 0.92, color=color, label=label, zorder=2)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom",
                        fontsize=7.5, color=COLOR_TEXT_2, zorder=3)
    for i, r in enumerate(real):
        if r is not None:
            ax.plot([x[i] - 0.44, x[i] + 0.44], [r, r], color=COLOR_REAL, linewidth=2, zorder=4,
                    label="Real (drone)" if i == 0 else None)
            ax.text(x[i] + 0.45, r, f"real {fmt(r)}", va="center", ha="left", fontsize=8, color=COLOR_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([FLIGHT_LABELS.get(f, f) for f in flights], color=COLOR_TEXT)
    ax.set_xlim(-0.6, len(flights) - 0.25)


def plot_figure_1(summary, flights, rows):
    fig, ax = plt.subplots(figsize=(11, 5))
    style_axis(ax, grid_axis="y")
    vals = {k: [summary["flights"][f].get(k, {}).get("completed_vehicles") for f in flights] for k, _, _ in MODELS}
    real = [summary["flights"][f]["real"].get("real_completed_vehicles") for f in flights]
    _grouped_bars(ax, flights, vals, real, lambda v: f"{v:.0f}")
    ax.set_ylabel("Vehicles completing a crossing")
    ax.set_title("Completed crossings per flight: simulated models vs real drone count", loc="left")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig1_throughput_comparison.png"))
    plt.close(fig)
    for f, r in zip(flights, real):
        rows.append(("fig1", f, "real", "completed_vehicles", r))
        for k, _, _ in MODELS:
            rows.append(("fig1", f, k, "completed_vehicles", summary["flights"][f].get(k, {}).get("completed_vehicles")))


def plot_figure_2(summary, flights, rows):
    fig, ax = plt.subplots(figsize=(11, 5))
    style_axis(ax, grid_axis="y")
    vals = {k: [summary["flights"][f].get(k, {}).get("mean_time_in_system_s") for f in flights] for k, _, _ in MODELS}
    real = [summary["flights"][f]["real"].get("real_mean_time_in_system_s") for f in flights]
    _grouped_bars(ax, flights, vals, real, lambda v: f"{v:.1f}")
    ax.set_ylabel("Mean time in system (s), all vehicles")
    ax.set_title("Mean time in system per flight: simulated models vs real", loc="left")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_delay_and_tail_latency.png"))
    plt.close(fig)
    for f, r in zip(flights, real):
        rows.append(("fig2", f, "real", "mean_time_in_system_s", r))
        for k, _, _ in MODELS:
            rows.append(("fig2", f, k, "mean_time_in_system_s", summary["flights"][f].get(k, {}).get("mean_time_in_system_s")))


def plot_figure_3(bench_dir, flights, rows):
    arms = [2, 4, 6, 8]
    ncols = 2
    nrows = int(np.ceil(len(flights) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 4.2 * nrows), sharey=True, squeeze=False)
    axes = axes.flatten()
    width = 0.8 / len(MODELS)
    for ax, f in zip(axes, flights):
        style_axis(ax, grid_axis="y")
        x = np.arange(len(arms))
        for k, (key, label, color) in enumerate(MODELS):
            m = _model_metrics(bench_dir, f, key) or {}
            q = m.get("mean_queue_by_arm", {})
            vals = [float(q.get(str(a), q.get(a, np.nan))) for a in arms]
            ax.bar(x - 0.4 + width * (k + 0.5), vals, width * 0.92, color=color, label=label, zorder=2)
            for a, v in zip(arms, vals):
                rows.append(("fig3", f, key, f"mean_queue_arm_{a}", v))
        ax.set_xticks(x)
        ax.set_xticklabels([f"Arm {a}" for a in arms], color=COLOR_TEXT)
        ax.set_title(FLIGHT_LABELS.get(f, f), loc="left")
    for ax in axes[len(flights):]:
        ax.axis("off")
    axes[0].set_ylabel("Mean queue (vehicles)")
    if nrows > 1:
        axes[ncols].set_ylabel("Mean queue (vehicles)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("Mean queue per approach arm", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(os.path.join(OUTPUT_DIR, "fig3_queue_dynamics_per_arm.png"))
    plt.close(fig)


def plot_figure_5(summary, bench_dir, flights, rows):
    from models.vehicle_learner import PARAM_BOUNDS
    prior = {}
    prof = summary.get("profile_path") or ""
    if not os.path.exists(prof):
        prof = os.path.join(os.path.dirname(bench_dir),
                            "calibration", "universal_profile.json")
    if not os.path.exists(prof):
        prof = os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")
    if prof and os.path.exists(prof):
        with open(prof) as f:
            p = json.load(f)
        params = p.get("params", p)
        prior = {"T": params.get("idm.IDM_T"), "a_max": params.get("idm.IDM_A"), "s0": params.get("idm.IDM_S0")}
    # longest flight with trajectories
    traj = None
    for f in sorted(flights, key=lambda f: -summary["flights"][f].get("model1_h_qc_mpc", {}).get("duration_seconds", 0)):
        pth = os.path.join(bench_dir, f, "model2_vehicle_online_learner", "parameter_trajectories.json")
        if os.path.exists(pth):
            with open(pth) as fh:
                traj, flight = json.load(fh), f
            break
    if not traj:
        return
    cars = sorted(traj.items(), key=lambda kv: len(kv[1]), reverse=True)[:5]
    keys = [("T", "Headway T (s)", "IDM_T"), ("a_max", "Max acceleration a (m/s²)", "IDM_A"), ("s0", "Standstill gap s0 (m)", "IDM_S0")]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    palette = [c for _, _, c in MODELS] + ["#ee7fac"]
    for (key, ylabel, bi), ax in zip(keys, axes):
        style_axis(ax, grid_axis="both")
        lo, hi = PARAM_BOUNDS[bi]
        for i, (cid, pts) in enumerate(cars):
            t = [q["frame"] * 0.25 for q in pts]
            ax.plot(t, [q[key] for q in pts], color=palette[i], linewidth=2, label=f"Vehicle {cid}")
            for q in pts:
                rows.append(("fig5", flight, f"vehicle_{cid}", f"{key}@{q['frame'] * 0.25:.2f}s", q[key]))
        if prior.get(key) is not None:
            ax.axhline(prior[key], color=COLOR_REAL, linestyle="--", linewidth=1.3, label="Calibrated global prior")
        for b in (lo, hi):
            ax.axhline(b, color=COLOR_SPINE, linestyle=":", linewidth=1.1)
        ax.text(1.0, lo, f" lower bound {lo:g}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=COLOR_TEXT_2)
        ax.text(1.0, hi, f" upper bound {hi:g}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=COLOR_TEXT_2)
        ax.set_ylabel(ylabel)
    axes[-1].set_xlabel("Simulation time (s)")
    axes[0].set_title(f"Online-EKF driver parameters, {FLIGHT_LABELS.get(flight, flight)} "
                      f"(5 longest-observed drivers; dotted = EKF bounds)", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04, 0.94, 1])
    fig.savefig(os.path.join(OUTPUT_DIR, "fig5_dual_ekf_trajectories.png"))
    plt.close(fig)


def plot_figure_6(summary, flights, rows):
    """Figure 6: completion relative to the recorded junction and collision counts."""
    fig, (ax, cx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
    style_axis(ax, grid_axis="y")
    style_axis(cx, grid_axis="both")
    x = np.arange(len(flights))
    width = 0.8 / len(MODELS)
    collision_grid = []
    for i, (key, label, color) in enumerate(MODELS):
        offsets = x - 0.4 + width * (i + 0.5)
        rates, collisions = [], []
        for flight in flights:
            fdata = summary["flights"][flight]
            real = fdata.get("real", {}).get("real_completed_vehicles") or 0
            count = fdata.get(key, {}).get("completed_vehicles")
            rate = 100 * count / real if real else np.nan
            rates.append(rate)
            collisions.append(fdata.get(key, {}).get("in_junction_collisions", 0))
            rows.append(("fig6", flight, key, "completed_as_pct_of_real", rate))
            rows.append(("fig6", flight, key, "in_junction_collisions", collisions[-1]))
        ax.bar(offsets, rates, width * 0.92, color=color, label=label)
        collision_grid.append(collisions)
    ax.axhline(100, color=COLOR_REAL, linewidth=1.5, linestyle="--", label="Recorded real = 100%")
    ax.set_xticks(x)
    ax.set_xticklabels([FLIGHT_LABELS.get(f, f) for f in flights])
    ax.set_ylabel("Completed vehicles as % of recorded real count")
    ax.set_title("Simulation completion relative to real traffic", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    image = cx.imshow(collision_grid, aspect="auto", cmap="YlOrRd", vmin=0)
    cx.set_xticks(np.arange(len(flights)))
    cx.set_xticklabels([FLIGHT_LABELS.get(f, f) for f in flights], rotation=25, ha="right")
    cx.set_yticks(np.arange(len(MODELS)))
    cx.set_yticklabels([label for _, label, _ in MODELS], fontsize=8)
    for i, row in enumerate(collision_grid):
        for j, count in enumerate(row):
            cx.text(j, i, str(count), ha="center", va="center", color=COLOR_TEXT)
    cx.set_title("In-junction collisions per run", loc="left")
    fig.colorbar(image, ax=cx, label="Collision count", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig6_real_gap_and_collisions.png"))
    plt.close(fig)


def generate_all_figures(bench_dir=BENCH_DIR, out_dir=None):
    global OUTPUT_DIR
    if out_dir:
        OUTPUT_DIR = out_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary, flights = _load(bench_dir)
    rows = []
    plot_figure_1(summary, flights, rows)
    plot_figure_2(summary, flights, rows)
    plot_figure_3(bench_dir, flights, rows)
    plot_figure_4(summary, bench_dir, rows)
    plot_figure_5(summary, bench_dir, flights, rows)
    plot_figure_6(summary, flights, rows)
    with open(os.path.join(OUTPUT_DIR, "figure_data.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "flight", "series", "quantity", "value"])
        w.writerows(rows)
    print(f"Figures and figure_data.csv written to {OUTPUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render publication figures from benchmark output.")
    ap.add_argument("--bench-dir", default=BENCH_DIR)
    ap.add_argument("--out-dir", default=None, help="default results/figures")
    a = ap.parse_args()
    generate_all_figures(a.bench_dir, a.out_dir)
