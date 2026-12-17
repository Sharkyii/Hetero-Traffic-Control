"""
simulation/real_signal.py: the real junction's signal, read from the drone video.

The recordings have no signal data, but an arm can only discharge into the junction box on
green. Every real vehicle that leaves its approach into the box is a "box entry" at its
stop-line frame (real_observations: stopline_frame, left_into_box). Slip-road (free-left)
departures never wait for the signal and are ignored.

Method
  1. At every frame, the arm with the most box entries within +/- WINDOW_S is dominant
     (ties keep the previous arm; frames with no entries keep the previous arm too, so short
     gaps inside a green are bridged).
  2. Runs of the same dominant arm are green segments. Segments with fewer than
     MIN_EVENTS entries of their own arm are merged into the neighbouring segments.
  3. A segment's observed discharge is [first, last] box entry of its arm. Entries of other
     arms inside it are "off-phase" (late vehicles after the switch, or red-light runners).
  4. The replayed green is the observed discharge widened by LEAD_S before the first entry
     (start-up: the first queued vehicle crosses about 1-2 s after green) and TAIL_S after the
     last, without overlapping the neighbouring greens. Between greens: all-red.
  Segments touching the start or end of the recording are truncated, and their length is not
  a complete green.

Limitation: an arm that has green with nobody waiting discharges nothing and looks red, so
observed greens are lower bounds where demand is low.
"""

from collections import Counter, defaultdict
from typing import Dict, List

FPS = 4
WINDOW_S = 3.0      # dominance window: +/- 3 s around each frame
MIN_EVENTS = 3      # a green needs at least this many box entries of its own arm
LEAD_S = 2.0        # green starts this long before the first box entry
TAIL_S = 1.0        # and ends this long after the last


def box_entries(real_crossings: dict) -> List[tuple]:
    """(stop-line frame, arm) of every real vehicle that left its approach into the box."""
    return sorted((c["stopline_frame"], c["entry_road"]) for c in real_crossings.values()
                  if c.get("stopline_frame") is not None and c.get("left_into_box"))


def infer_real_signal(real_crossings: dict, n_frames: int, window_s: float = WINDOW_S,
                      min_events: int = MIN_EVENTS, lead_s: float = LEAD_S,
                      tail_s: float = TAIL_S) -> List[dict]:
    """
    Green segments of the real signal, in time order:
      {"arm", "start_frame", "end_frame" (replayed green, end exclusive),
       "first_entry", "last_entry" (observed discharge), "entries", "off_phase_entries",
       "truncated" (touches the start or end of the recording)}
    """
    events = box_entries(real_crossings)
    if not events:
        return []
    w = int(round(window_s * FPS))
    by_frame = defaultdict(list)
    for f, a in events:
        by_frame[f].append(a)

    # 1. dominant arm per frame (sliding window)
    counts = Counter()
    for f in range(0, min(w, n_frames)):
        counts.update(by_frame.get(f, []))
    dominant = [None] * n_frames
    prev = None
    for f in range(n_frames):
        hi = f + w
        if hi < n_frames:
            counts.update(by_frame.get(hi, []))
        lo = f - w - 1
        if lo >= 0:
            counts.subtract(by_frame.get(lo, []))
        best = max(counts.values(), default=0)
        if best > 0:
            leaders = [a for a, c in counts.items() if c == best]
            prev = prev if prev in leaders else min(leaders)
        dominant[f] = prev
    first_dom = next((d for d in dominant if d is not None), None)
    dominant = [first_dom if d is None else d for d in dominant]

    # 2. runs of the same dominant arm
    runs = []
    for f, a in enumerate(dominant):
        if runs and runs[-1]["arm"] == a:
            runs[-1]["end"] = f + 1
        else:
            runs.append({"arm": a, "start": f, "end": f + 1})

    def own_events(r):
        return [f for f, a in events if a == r["arm"] and r["start"] <= f < r["end"]]

    # merge runs with too few own entries into their neighbours, then re-join equal arms
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, r in enumerate(runs):
            if len(own_events(r)) < min_events:
                j = i - 1 if i > 0 else i + 1
                runs[j]["start"] = min(runs[j]["start"], r["start"])
                runs[j]["end"] = max(runs[j]["end"], r["end"])
                del runs[i]
                changed = True
                break
        merged = []
        for r in runs:
            if merged and merged[-1]["arm"] == r["arm"]:
                merged[-1]["end"] = r["end"]
            else:
                merged.append(r)
        runs = merged

    # 3-4. observed discharge and replayed green
    segs = []
    lead, tail = int(round(lead_s * FPS)), int(round(tail_s * FPS))
    for r in runs:
        own = own_events(r)
        if not own:
            continue
        inside = [a for f, a in events if r["start"] <= f < r["end"]]
        segs.append({"arm": r["arm"], "first_entry": own[0], "last_entry": own[-1],
                     "entries": len(own), "off_phase_entries": len(inside) - len(own),
                     "start_frame": max(0, own[0] - lead), "end_frame": min(n_frames, own[-1] + 1 + tail)})
    for prev_s, s in zip(segs, segs[1:]):       # no overlapping greens
        if s["start_frame"] < prev_s["end_frame"]:
            mid = (prev_s["last_entry"] + 1 + s["first_entry"]) // 2
            prev_s["end_frame"] = max(prev_s["last_entry"] + 1, min(prev_s["end_frame"], mid))
            s["start_frame"] = max(prev_s["end_frame"], s["start_frame"])
    for i, s in enumerate(segs):
        s["truncated"] = (i == 0 and s["first_entry"] < lead + w) or \
                         (i == len(segs) - 1 and s["last_entry"] >= n_frames - 1 - w)
    return segs


def signal_summary(segs_by_flight: Dict[str, List[dict]]) -> dict:
    """Per-arm green statistics over complete (non-truncated) greens, plus the arm order."""
    greens = defaultdict(list)
    discharge = defaultdict(list)
    gaps = []
    order = Counter()
    entries = off = 0
    for segs in segs_by_flight.values():
        for s in segs:
            entries += s["entries"]
            off += s["off_phase_entries"]
            if not s["truncated"]:
                greens[s["arm"]].append((s["end_frame"] - s["start_frame"]) / FPS)
                discharge[s["arm"]].append((s["last_entry"] + 1 - s["first_entry"]) / FPS)
        for a, b in zip(segs, segs[1:]):
            order[(a["arm"], b["arm"])] += 1
            gaps.append((b["start_frame"] - a["end_frame"]) / FPS)

    def stats(v):
        return {"n": len(v), "mean_s": round(sum(v) / len(v), 2), "min_s": round(min(v), 2),
                "max_s": round(max(v), 2)} if v else {"n": 0}

    return {"green_by_arm": {a: stats(v) for a, v in sorted(greens.items())},
            "observed_discharge_by_arm": {a: stats(v) for a, v in sorted(discharge.items())},
            "all_red_between_greens": stats(gaps),
            "transitions": {f"{a}->{b}": n for (a, b), n in order.most_common()},
            "off_phase_share": round(off / max(1, entries + off), 3)}
