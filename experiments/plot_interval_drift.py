"""
plot_interval_drift.py — Clean publication figures for the 1..10s green-time sweep
and 1..10s Sim-vs-Real drift results saved in results/interval_green_drift/.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_META = [
    ("baseline_max_pressure", "Max-Pressure", "#0284C7", "o", "-"),
    ("model1_h_qc_mpc", "H-QC-MPC", "#059669", "s", "-"),
    ("baseline_fixed_time", "Fixed-Time (baseline)", "#64748B", "^", "--"),
    ("model2_vehicle_online_learner", "H-QC-MPC + EKF", "#D97706", "D", "-."),
]


def _style():
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_green_sweep(data, out_path):
    _style()
    agg = data["aggregated_by_green_and_model"]
    caps = sorted({int(r["green_cap_s"]) for r in agg})
    x_pos = np.arange(len(caps))
    x_labels = [f"{c}s" if c != 20 else "20s\n(curr)" for c in caps]

    by_mg = {(r["model"], int(r["green_cap_s"])): r for r in agg}
    real_total = agg[0]["sum_real_completed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)

    # Panel A: Vehicles Passed
    for m_key, label, color, marker, ls in MODEL_META:
        ys = [by_mg[(m_key, c)]["sum_sim_completed"] for c in caps]
        ax1.plot(x_pos, ys, label=label, color=color, marker=marker,
                 linestyle=ls, linewidth=2.1, markersize=5.5)

    ax1.axhline(real_total, color="#111827", linestyle=":", linewidth=1.8,
                label=f"Recorded Real ({real_total:,} veh)")
    ax1.axvspan(caps.index(10) - 0.35, caps.index(10) + 0.35,
                color="#10B981", alpha=0.10, label="Best in 1–10s (10s)")

    ax1.annotate("Short green loses time\nto 6–8s all-red switches",
                 xy=(1.5, 502), xytext=(1.2, 1180),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
                 fontsize=8.8, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Max Green Duration Setting (seconds)")
    ax1.set_ylabel("Total Vehicles Passed (all 4 flights)")
    ax1.set_title("(a) Vehicles Passed vs. Green Duration (1–10s & 20s)")
    ax1.set_ylim(250, 1800)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2)

    # Panel B: Composite Drift %
    for m_key, label, color, marker, ls in MODEL_META:
        ys = [by_mg[(m_key, c)]["mean_composite_drift_pct"] for c in caps]
        ax2.plot(x_pos, ys, label=label, color=color, marker=marker,
                 linestyle=ls, linewidth=2.1, markersize=5.5)

    ax2.axvspan(caps.index(10) - 0.35, caps.index(10) + 0.35,
                color="#10B981", alpha=0.10)
    ax2.annotate("Best in 1–10s:\n10s (62.2%–73.3%)",
                 xy=(caps.index(10), 62.19), xytext=(5.6, 51.5),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                 fontsize=8.8, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Max Green Duration Setting (seconds)")
    ax2.set_ylabel("Composite Sim-to-Real Drift (%)  [lower = closer to real]")
    ax2.set_title("(b) Overall Sim-to-Real Drift vs. Green Duration")
    ax2.set_ylim(45, 105)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle("Green Signal Timing Sweep (1–10s vs. Current 20s Baseline) Across All 4 Flights",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_drift_1_10s(rolling_csv, startup_csv, out_path):
    _style()
    roll_rows = list(csv.DictReader(open(rolling_csv)))
    start_rows = list(csv.DictReader(open(startup_csv)))

    def agg_rows(rows, green_s):
        by_ms = defaultdict(list)
        for r in rows:
            if int(r["green_cap_s"]) == green_s:
                by_ms[(r["model"], int(r["sec"]))].append(r)
        return by_ms

    roll_10 = agg_rows(roll_rows, 10)
    roll_20 = agg_rows(roll_rows, 20)
    start_10 = agg_rows(start_rows, 10)
    secs = list(range(1, 11))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)
    ax1, ax2, ax3, ax4 = axes.flat

    # (a) Cars passed in rolling 1..10s windows (g = 10s + Max-Pressure 20s + Real)
    real_pass = [np.mean([float(x["real_window_exit"]) for x in roll_10[("model1_h_qc_mpc", s)]]) for s in secs]
    ax1.plot(secs, real_pass, color="#111827", linestyle=":", marker="*",
             markersize=7.5, linewidth=2.3, label="Recorded Real (ground truth)")
    for m_key, label, color, marker, ls in MODEL_META:
        vals = [np.mean([float(x["sim_window_exit"]) for x in roll_10[(m_key, s)]]) for s in secs]
        ax1.plot(secs, vals, color=color, marker=marker, linestyle=ls,
                 linewidth=2.0, markersize=5.0, label=f"{label} (10s)")
    mp20 = [np.mean([float(x["sim_window_exit"]) for x in roll_20[("baseline_max_pressure", s)]]) for s in secs]
    ax1.plot(secs, mp20, color="#0369A1", linestyle="-", marker="P",
             linewidth=1.8, markersize=5.5, alpha=0.85, label="Max-Pressure (20s curr)")

    ax1.set_xticks(secs)
    ax1.set_xlabel("Prediction / Evaluation Window (seconds)")
    ax1.set_ylabel("Mean Vehicles Exited per Window")
    ax1.set_title("(a) Cars Passed Over 1–10s Windows (Sim vs. Real)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)

    # (b) Queue Drift (Sim - Real) across 1..10s
    for m_key, label, color, marker, ls in MODEL_META:
        vals = [np.mean([float(x["bias_queue_veh"]) for x in roll_10[(m_key, s)]]) for s in secs]
        ax2.plot(secs, vals, color=color, marker=marker, linestyle=ls,
                 linewidth=2.0, markersize=5.0, label=f"{label} (10s)")
    mp20_q = [np.mean([float(x["bias_queue_veh"]) for x in roll_20[("baseline_max_pressure", s)]]) for s in secs]
    ax2.plot(secs, mp20_q, color="#0369A1", linestyle="-", marker="P",
             linewidth=1.8, markersize=5.5, alpha=0.85, label="Max-Pressure (20s curr)")
    ax2.set_xticks(secs)
    ax2.set_xlabel("Prediction / Evaluation Window (seconds)")
    ax2.set_ylabel("Queue Drift: Sim − Real (vehicles)")
    ax2.set_title("(b) Queue Backlog Drift Across 1–10s Windows")
    ax2.set_ylim(135, 205)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3, ncol=2)

    # (c) Density & Rush PCU Drift (Sim - Real) at g = 10s
    for m_key, label, color, marker, ls in MODEL_META:
        dens = [np.mean([float(x["bias_density_veh_100m"]) for x in roll_10[(m_key, s)]]) for s in secs]
        ax3.plot(secs, dens, color=color, marker=marker, linestyle=ls,
                 linewidth=2.0, markersize=5.0, label=f"{label} (10s)")
    mp20_d = [np.mean([float(x["bias_density_veh_100m"]) for x in roll_20[("baseline_max_pressure", s)]]) for s in secs]
    ax3.plot(secs, mp20_d, color="#0369A1", linestyle="-", marker="P",
             linewidth=1.8, markersize=5.5, alpha=0.85, label="Max-Pressure (20s curr)")
    ax3.set_xticks(secs)
    ax3.set_xlabel("Prediction / Evaluation Window (seconds)")
    ax3.set_ylabel("Density Drift: Sim − Real (veh / 100 m)")
    ax3.set_title("(c) Approach Density Drift Across 1–10s Windows")
    ax3.set_ylim(56, 87)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3, ncol=2)

    # (d) Startup Position Drift (ADE & FDE in metres, 1..10s from frame 0)
    ade_hqc = [np.mean([float(x["pos_ade_m"]) for x in start_10[("model1_h_qc_mpc", s)]]) for s in secs]
    fde_hqc = [np.mean([float(x["pos_fde_m"]) for x in start_10[("model1_h_qc_mpc", s)]]) for s in secs]
    fde_ekf = [np.mean([float(x["pos_fde_m"]) for x in start_10[("model2_vehicle_online_learner", s)]]) for s in secs]
    spd_hqc = [np.mean([float(x["bias_speed_mps"]) for x in roll_10[("model1_h_qc_mpc", s)]]) for s in secs]

    ax4.plot(secs, fde_hqc, color="#059669", marker="s", linewidth=2.1,
             label="H-QC-MPC Final Error FDE (m)")
    ax4.plot(secs, fde_ekf, color="#D97706", marker="D", linestyle="-.", linewidth=2.0,
             label="H-QC-MPC + EKF Final Error FDE (m)")
    ax4.plot(secs, ade_hqc, color="#0284C7", marker="o", linestyle="--", linewidth=2.0,
             label="H-QC-MPC Mean Error ADE (m)")
    ax4.set_xticks(secs)
    ax4.set_xlabel("Time Since Start (seconds)")
    ax4.set_ylabel("Position Drift vs. Real Vehicles (metres)")
    ax4.set_title("(d) Vehicle Trajectory Position Drift Over 1–10s")
    ax4.annotate(f"Speed bias: {np.mean(spd_hqc):.2f} m/s\n(sim discharges slower)",
                 xy=(7, 5.28), xytext=(1.6, 5.8),
                 fontsize=8.8, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))
    ax4.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    fig.suptitle("Second-by-Second Sim-to-Real Drift Across 1–10s Horizons (All 4 Flights)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", default="results/interval_green_drift")
    parser.add_argument("--out-dir", default="results/figures_2026-12-16")
    args = parser.parse_args()

    in_dir = os.path.join(ROOT_DIR, args.in_dir) if not os.path.isabs(args.in_dir) else args.in_dir
    out_dir = os.path.join(ROOT_DIR, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(in_dir, "interval_green_drift.json")) as f:
        data = json.load(f)

    p1 = os.path.join(out_dir, "fig7_green_timing_sweep.png")
    p2 = os.path.join(out_dir, "fig8_prediction_drift_1_10s.png")
    plot_green_sweep(data, p1)
    plot_drift_1_10s(
        os.path.join(in_dir, "rolling_drift_1_10s.csv"),
        os.path.join(in_dir, "startup_drift_1_10s.csv"),
        p2,
    )
    print(f"Wrote {p1}\nWrote {p2}")


if __name__ == "__main__":
    main()
