"""
green_search.py: Result 2. The best green time for each arm.

The junction runs a fixed cycle in the real arm order (2 -> 8 -> 6 -> 4) with one green time
per arm (controllers.signal_replay.ArmPlanController). Every plan is simulated over the full
recordings of the three distinct flights with the same drivers (model 1, given profile), and
scored by the mean time in system of all vehicles (vehicle-weighted over the flights), with the
condition that the number of completed vehicles is not below the baseline plan.

Plans
  baseline   the real junction: each arm's green = its mean observed discharge time in the
             video (first to last box entry of complete greens), then --clearance-s of all-red.
             This reproduces the real cycle (green + clearance = replayed green + its 3 s margin).
  replay     the real signal replayed segment by segment (reference, not a plan)
  webster    Webster (1958) from the real flows: C0 = (1.5 L + 5) / (1 - Y), greens shared in
             proportion to y_i = q_i / s_i (q: PCU/s that entered the box from arm i over the
             recordings; s: PCU/s discharged by arm i during its complete greens)
  round 1    one arm at a time: its green x {0.5, 0.75, 1.25, 1.5, 2.0}, the others at baseline
  round 2    every arm at its best round-1 multiplier together, then each arm again x
             {0.85, 0.93, 1.08, 1.15} around that combination

The first green of each flight ends when the real first green ended (the recording starts in
the middle of a green), so all plans start in step with the video.

Usage:
  python experiments/green_search.py --profile results/gcp_run_2026-12-17/calibration/calibrated_profile.json \
      --real-signal results/gcp_run_2026-12-17/real_signal --out results/signal_study/green_search
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import experiments.evaluate_flight as ef  # noqa: E402
from controllers.baseline_max_pressure import DEFAULT_PCU_WEIGHTS  # noqa: E402
from controllers.signal_replay import ArmPlanController, ReplayController  # noqa: E402
from simulation.config import FPS  # noqa: E402

ORDER = [2, 8, 6, 4]
FLIGHTS = ["flight_dji0005_21_8", "flight_dji0007", "flight_dji003_21_8"]
ROUND1 = [0.5, 0.75, 1.25, 1.5, 2.0]
ROUND2 = [0.85, 0.93, 1.08, 1.15]
MODEL = "model1_h_qc_mpc"


def load_segments(real_dir, source):
    return json.load(open(os.path.join(real_dir, f"segments_{source}.json")))["segments"]


def webster(real_dir, flights, clearance_s, startup_lost_s=2.0, cap_cycle_s=180.0):
    """Webster plan from the real flows and discharge rates (complete greens; cut-off greens only
    for an arm that has no complete one)."""
    served, sat_pcu, sat_s, dur = defaultdict(float), defaultdict(float), defaultdict(float), 0.0
    for src in flights:
        fd = ef.load_flight(src, cache=True)
        segs = load_segments(real_dir, src)
        dur += (fd.loader.max_frame + 1) / FPS
        box = [(c["stopline_frame"], c["entry_road"], DEFAULT_PCU_WEIGHTS.get(c.get("vehicle_class") or "medium", 1.0))
               for c in fd.real_crossings.values() if c.get("stopline_frame") is not None and c.get("left_into_box")]
        for _, arm, p in box:
            served[arm] += p
        for s in segs:
            key = s["arm"] if not s["truncated"] else ("cut", s["arm"])
            sat_pcu[key] += sum(p for f, a, p in box if a == s["arm"] and s["first_entry"] <= f <= s["last_entry"])
            sat_s[key] += (s["last_entry"] + 1 - s["first_entry"]) / FPS
    for a in ORDER:     # an arm with no complete green in these flights: use its cut-off greens
        if not sat_s[a] and sat_s[("cut", a)]:
            sat_pcu[a], sat_s[a] = sat_pcu[("cut", a)], sat_s[("cut", a)]
    q = {a: served[a] / dur for a in ORDER}
    s = {a: sat_pcu[a] / sat_s[a] if sat_s[a] else None for a in ORDER}
    y = {a: (q[a] / s[a]) if s[a] else 0.0 for a in ORDER}
    Y = sum(y.values())
    L = len(ORDER) * (clearance_s + startup_lost_s)
    c0 = (1.5 * L + 5.0) / (1.0 - Y) if Y < 1.0 else float("inf")
    cycle = min(c0, cap_cycle_s)
    greens = {a: (cycle - L) * y[a] / Y for a in ORDER}
    return {"q_pcu_s": q, "s_pcu_s": s, "y": y, "Y": Y, "lost_time_s": L, "C0_s": c0, "cycle_used_s": cycle,
            "capped": c0 > cap_cycle_s, "greens_s": greens}


def _run(args):
    plan_id, greens_s, source, profile, clearance_s, real_dir = args
    segs = load_segments(real_dir, source)
    if greens_s == "replay":
        ctrl = ReplayController(segs, start_frame=0)
    else:
        first = segs[0]["arm"]
        k = ORDER.index(first)
        order = ORDER[k:] + ORDER[:k]
        gf = {a: int(round(greens_s[a] * FPS)) for a in ORDER}
        # start part-way into the first green so that it ends when the real first green ended
        offset = max(0, gf[first] - segs[0]["end_frame"]) if gf[first] > 0 else 0
        ctrl = ArmPlanController(gf, order, clearance_frames=int(round(clearance_s * FPS)), offset_frames=offset)
    t0 = time.time()
    gen = ef.iter_flight(MODEL, source, profile_path=profile, progress=False, controller=ctrl, cache_data=True)
    try:
        while True:
            next(gen)
    except StopIteration as e:
        m = e.value[0]
    return plan_id, source, {"completed": m["completed_vehicles"], "spawned": m["spawned_vehicles"],
                             "mean_tis_s": m["mean_time_in_system_s"], "total_tis_veh_h": m["total_time_in_system_veh_h"],
                             "mean_queue": m["overall_mean_queue"], "real_completed": m["real_completed_vehicles"],
                             "real_mean_tis_s": m["real_mean_time_in_system_s"], "wall_s": round(time.time() - t0, 1)}


class Search:
    def __init__(self, pool, args):
        self.pool, self.args = pool, args
        self.plans = {}       # plan_id -> {"greens_s", "tag"}
        self.results = {}     # plan_id -> {source: metrics}

    def evaluate(self, plans):
        """plans: {plan_id: (greens_s or 'replay', tag)}; runs the ones not yet evaluated."""
        new = {k: v for k, v in plans.items() if k not in self.plans}
        for k, (g, tag) in new.items():
            self.plans[k] = {"greens_s": g, "tag": tag}
        order = {s: i for i, s in enumerate(["flight_dji003_21_8", "flight_dji0007", "flight_dji0005_21_8"])}
        tasks = sorted([(k, g, s, self.args.profile, self.args.clearance_s, self.args.real_signal)
                        for k, (g, _) in new.items() for s in self.args.flights], key=lambda t: order.get(t[2], 9))
        t0 = time.time()
        for i, (k, src, m) in enumerate(self.pool.imap_unordered(_run, tasks, chunksize=1), 1):
            self.results.setdefault(k, {})[src] = m
            if i % 10 == 0 or i == len(tasks):
                print(f"    {i}/{len(tasks)} runs ({time.time() - t0:.0f} s)", flush=True)

    def totals(self, k):
        r = self.results[k]
        n = sum(v["spawned"] for v in r.values())
        return {"completed": sum(v["completed"] for v in r.values()), "spawned": n,
                "mean_tis_s": sum(v["mean_tis_s"] * v["spawned"] for v in r.values()) / max(1, n),
                "total_tis_veh_h": sum(v["total_tis_veh_h"] for v in r.values())}

    def best(self, ids, min_completed):
        ok = [k for k in ids if self.totals(k)["completed"] >= min_completed]
        return min(ok, key=lambda k: self.totals(k)["mean_tis_s"]) if ok else None


def pid(greens):
    return "g_" + "_".join(f"{a}-{greens[a]:.2f}" for a in ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--real-signal", default=os.path.join(ROOT_DIR, "results", "gcp_run_2026-12-17", "real_signal"))
    ap.add_argument("--flights", nargs="*", default=FLIGHTS)
    ap.add_argument("--clearance-s", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--rounds", type=int, default=2, choices=[1, 2])
    ap.add_argument("--max-frames", type=int, default=None, help="testing only: shorter runs")
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "signal_study", "green_search"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = json.load(open(os.path.join(args.real_signal, "real_signal_summary.json")))
    base = {a: float(summary["observed_discharge_by_arm"][str(a)]["mean_s"]) for a in ORDER}
    for s in args.flights:
        ef.load_flight(s, cache=True)       # load once in the parent; workers inherit it on fork
    web = webster(args.real_signal, args.flights, args.clearance_s)
    print("baseline greens (real):", base)
    print(f"Webster: Y={web['Y']:.2f}  C0={web['C0_s']:.1f} s  greens {({a: round(g, 1) for a, g in web['greens_s'].items()})}")

    if args.max_frames:
        _orig = ef.iter_flight

        def _short(*a, **kw):
            kw["max_frames"] = args.max_frames
            return _orig(*a, **kw)
        ef.iter_flight = _short

    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        S = Search(pool, args)
        base_id = pid(base)
        r1 = {base_id: (base, "baseline (real greens)"), "replay": ("replay", "real signal replayed"),
              pid(web["greens_s"]): (web["greens_s"], "webster")}
        for a in ORDER:
            for mlt in ROUND1:
                g = dict(base)
                g[a] = base[a] * mlt
                r1[pid(g)] = (g, f"round1 arm {a} x{mlt}")
        print(f"round 1: {len(r1)} plans x {len(args.flights)} flights", flush=True)
        S.evaluate(r1)
        min_completed = S.totals(base_id)["completed"]
        if args.rounds >= 2:
            comb = dict(base)
            for a in ORDER:
                ids = [pid({**base, a: base[a] * m}) for m in ROUND1] + [base_id]
                b = S.best(ids, min_completed)
                comb[a] = S.plans[b]["greens_s"][a] if b else base[a]
            r2 = {pid(comb): (comb, "round2 combined")}
            for a in ORDER:
                for mlt in ROUND2:
                    g = dict(comb)
                    g[a] = comb[a] * mlt
                    r2[pid(g)] = (g, f"round2 arm {a} x{mlt}")
            print(f"round 2: {len(r2)} plans", flush=True)
            S.evaluate(r2)

    plan_ids = [k for k in S.plans if k != "replay"]
    best_id = S.best(plan_ids, min_completed) or base_id
    rows = []
    for k, p in S.plans.items():
        t = S.totals(k)
        row = {"plan": k, "tag": p["tag"], **{f"green_{a}_s": (round(p["greens_s"][a], 2) if p["greens_s"] != "replay" else "")
                                               for a in ORDER},
               "cycle_s": (round(sum(p["greens_s"].values()) + len(ORDER) * args.clearance_s, 2)
                           if p["greens_s"] != "replay" else ""),
               **t, "feasible": t["completed"] >= min_completed}
        for s in args.flights:
            r = S.results[k][s]
            row[f"{s}_completed"] = r["completed"]
            row[f"{s}_mean_tis_s"] = round(r["mean_tis_s"], 2)
        rows.append(row)
    rows.sort(key=lambda r: (not r["feasible"], r["mean_tis_s"]))
    with open(os.path.join(args.out, "plans.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    real = {s: {"completed": S.results[base_id][s]["real_completed"],
                "mean_tis_s": S.results[base_id][s]["real_mean_tis_s"]} for s in args.flights}
    out = {"best_plan": {"greens_s": S.plans[best_id]["greens_s"], "tag": S.plans[best_id]["tag"], **S.totals(best_id)},
           "baseline_plan": {"greens_s": base, **S.totals(base_id)},
           "replay": S.totals("replay"), "webster": web, "real_video": real,
           "clearance_s": args.clearance_s, "order": ORDER, "flights": args.flights,
           "profile": os.path.relpath(args.profile, ROOT_DIR), "min_completed": min_completed,
           "per_flight": S.results, "wall_clock_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "green_search.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    plot(S, base, base_id, best_id, web, args, os.path.join(args.out, "fig_green_search.png"))

    print(f"\nBaseline (real greens): completed {S.totals(base_id)['completed']}, "
          f"mean time in system {S.totals(base_id)['mean_tis_s']:.1f} s")
    print(f"Replayed real signal:   completed {S.totals('replay')['completed']}, "
          f"mean time in system {S.totals('replay')['mean_tis_s']:.1f} s")
    print(f"Best plan ({S.plans[best_id]['tag']}): completed {S.totals(best_id)['completed']}, "
          f"mean time in system {S.totals(best_id)['mean_tis_s']:.1f} s")
    print("  arm   real green   best green   Webster")
    for a in ORDER:
        print(f"  {a:>3} {base[a]:11.1f} {S.plans[best_id]['greens_s'][a]:12.1f} {web['greens_s'][a]:9.1f}")


def plot(S, base, base_id, best_id, web, args, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {2: "#2a6fdb", 8: "#e0782f", 6: "#1a9e77", 4: "#b04fb0"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    b_tis = S.totals(base_id)["mean_tis_s"]
    for a in ORDER:
        xs, ys = [1.0], [b_tis]
        for m in ROUND1:
            k = pid({**base, a: base[a] * m})
            if k in S.results:
                xs.append(m)
                ys.append(S.totals(k)["mean_tis_s"])
        xs, ys = zip(*sorted(zip(xs, ys)))
        a1.plot(xs, ys, marker="o", ms=4, lw=2, color=colors[a], label=f"arm {a}")
    a1.axhline(b_tis, color="#888888", lw=1, ls="--")
    a1.set_xlabel("Green of one arm / real green (others at real)")
    a1.set_ylabel("Mean time in system (s)")
    a1.set_title("Round 1: one arm at a time", fontsize=10)
    a1.legend(frameon=False)
    import numpy as np
    x = np.arange(len(ORDER))
    w = 0.27
    a2.bar(x - w, [base[a] for a in ORDER], w, color="#555555", label="Real (video)")
    a2.bar(x, [S.plans[best_id]["greens_s"][a] for a in ORDER], w, color="#2a6fdb", label="Best found")
    a2.bar(x + w, [web["greens_s"][a] for a in ORDER], w, color="#e0782f", label="Webster")
    a2.set_xticks(x, [f"arm {a}" for a in ORDER])
    a2.set_ylabel("Green time (s)")
    a2.set_title("Green time per arm", fontsize=10)
    a2.legend(frameon=False)
    for ax in (a1, a2):
        ax.grid(alpha=0.25, lw=0.6, axis="y")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
