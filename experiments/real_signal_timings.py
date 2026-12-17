"""
real_signal_timings.py: the real junction's green times, read from the drone videos.

For every flight, infers the real signal (simulation.real_signal.infer_real_signal) from the
frames at which real vehicles leave their approach into the junction box, and writes:
  <out>/segments_<flight>.json   green segments of that flight (used to replay the signal)
  <out>/real_signal_summary.json per-arm green statistics over all flights
  <out>/real_signal_table.csv    one row per green segment

Usage:
  python experiments/real_signal_timings.py --out results/signal_study/real_signal
"""

import argparse
import csv
import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from experiments.evaluate_flight import load_flight  # noqa: E402
from simulation.real_signal import FPS, infer_real_signal, signal_summary  # noqa: E402

FLIGHTS = ["flight_dji0005_21_8", "flight_dji0007", "flight_dji0003_13_5", "flight_dji003_21_8"]
# flight_dji0003_13_5 is the first 145 s of the same recording as flight_dji003_21_8 (597 of
# 602 vehicle positions identical at frame 100), so pooled statistics leave it out.
DUPLICATES = {"flight_dji0003_13_5": "flight_dji003_21_8"}


def flight_segments(source: str):
    fd = load_flight(source)
    return infer_real_signal(fd.real_crossings, fd.loader.max_frame + 1), fd.loader.max_frame + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "signal_study", "real_signal"))
    ap.add_argument("--flights", nargs="*", default=FLIGHTS)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    segs_by_flight, rows = {}, []
    for src in args.flights:
        segs, n = flight_segments(src)
        segs_by_flight[src] = segs
        with open(os.path.join(args.out, f"segments_{src}.json"), "w") as f:
            json.dump({"source": src, "n_frames": n, "fps": FPS, "segments": segs}, f, indent=1)
        print(f"\n{src}  ({n / FPS:.1f} s)")
        print(f"  {'arm':>3} {'green from':>10} {'to':>7} {'green s':>8} {'entries':>7} {'off-phase':>9}  note")
        for s in segs:
            g = (s["end_frame"] - s["start_frame"]) / FPS
            note = "cut by recording edge" if s["truncated"] else ""
            print(f"  {s['arm']:>3} {s['start_frame'] / FPS:>10.1f} {s['end_frame'] / FPS:>7.1f} {g:>8.1f} "
                  f"{s['entries']:>7} {s['off_phase_entries']:>9}  {note}")
            rows.append({"flight": src, "arm": s["arm"], "green_start_s": s["start_frame"] / FPS,
                         "green_end_s": s["end_frame"] / FPS, "green_s": g,
                         "first_entry_s": s["first_entry"] / FPS, "last_entry_s": s["last_entry"] / FPS,
                         "entries": s["entries"], "off_phase_entries": s["off_phase_entries"],
                         "truncated": s["truncated"]})

    pooled = {k: v for k, v in segs_by_flight.items()
              if not (k in DUPLICATES and DUPLICATES[k] in segs_by_flight)}
    summary = signal_summary(pooled)
    summary["flights_pooled"] = sorted(pooled)
    with open(os.path.join(args.out, "real_signal_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, "real_signal_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nComplete greens per arm (all flights):")
    for a, st in summary["green_by_arm"].items():
        print(f"  arm {a}: {st}")
    print("All-red between greens:", summary["all_red_between_greens"])
    print("Transitions:", summary["transitions"])
    print("Off-phase share of box entries:", summary["off_phase_share"])


if __name__ == "__main__":
    main()
