"""
data/rebuild_trajectories.py: rebuild the flight trajectory CSVs from the original CVAT
annotation exports, dropping pedestrians and keeping every vehicle.

Why: the first conversion (Traffic-Modelling-/new_sim/convert_cvat.py) removed pedestrians by
label name ("pedestrian"/"pedestraian") or, for exports without label names, by assuming
label_id 0 is the pedestrian. The label numbering differs between the four exports, so:
  flight_dji003_21_8   kept all 1,264 pedestrian tracks ("Pedestrians", plural, did not match)
  flight_dji0003_13_5  kept 690 pedestrian tracks and dropped 185 auto-rickshaw tracks (id 0)
  flight_dji0007       kept 401 pedestrian tracks and dropped 238 car tracks (id 0)
  flight_dji0005_21_8  was correct.
The label map of every export is in data/metadata/annotation_labels.json (names from the
export where present, otherwise identified from measured vehicle size and speed).

The conversion itself is the original one (box centre as position, robust speed = median of
the local frame-to-frame displacements, rows sorted by frame then track), so every track that
was already in the old CSV gets exactly the same rows; check with --verify.
One column is added: vehicle_type (2-Wheeler, 3-Wheeler, 4-Wheeler, Bus, Truck).

Usage:
  python data/rebuild_trajectories.py --annotations ../Traffic-Modelling-/downloaded_annotations
  python data/rebuild_trajectories.py --annotations ... --verify    # compare with data/trajectories/
Writes data/trajectories_v2/<flight>.csv; the old data/trajectories/ files are left untouched.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
from collections import defaultdict, Counter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(ROOT_DIR, "data", "metadata", "annotation_labels.json")
OLD_DIR = os.path.join(ROOT_DIR, "data", "trajectories")
OUT_DIR = os.path.join(ROOT_DIR, "data", "trajectories_v2")
FIELDS = ["frame", "frame_num", "track_id", "x", "y", "w", "h", "robust_speed"]


def _frame_num_of(item):
    """Frame number of one export item (same rules as convert_cvat._frame_num_of)."""
    attr = item.get("attr") or {}
    if isinstance(attr.get("frame"), int):
        return int(attr["frame"])
    if isinstance(item.get("frame"), int):
        return int(item["frame"])
    for v in (item.get("frame"), item.get("id")):
        if isinstance(v, str):
            m = re.search(r"(\d+)", v)
            if m:
                return int(m.group(1))
    path = (item.get("image") or {}).get("path", "")
    m = re.search(r"(\d+)", path)
    if m:
        return int(m.group(1))
    raise ValueError(f"Could not determine frame number for item: {item.get('id')}")


def compute_robust_speeds(points, window=2):
    """px/frame speed per point: median of the local displacements (same as convert_cvat)."""
    n = len(points)
    speeds = [0.0] * n
    for i in range(n):
        lo, hi = max(0, i - window), min(n - 1, i + window)
        local = []
        for j in range(lo, hi):
            dframe = points[j + 1]["frame_num"] - points[j]["frame_num"]
            if dframe <= 0:
                continue
            dx = points[j + 1]["x"] - points[j]["x"]
            dy = points[j + 1]["y"] - points[j]["y"]
            local.append(math.hypot(dx, dy) / dframe)
        speeds[i] = statistics.median(local) if local else 0.0
    return speeds


def iter_items(json_path):
    """Yield the export's items one at a time (the largest export is 290 MB; json.load of it
    needs several GB)."""
    with open(json_path) as f:
        text = f.read()
    dec = json.JSONDecoder()
    n = len(text)

    def skip_ws(j, chars=" \t\r\n"):
        while j < n and text[j] in chars:
            j += 1
        return j

    # Walk the top-level object's keys; parse every other value whole (they are small) and
    # stream only the top-level "items" array. (The "categories" block can contain its own
    # empty "items" list, so a text search for "items" is not enough.)
    i = skip_ws(0)
    assert text[i] == "{", "export is not a JSON object"
    i += 1
    while True:
        i = skip_ws(i, " \t\r\n,")
        if text[i] == "}":
            return
        key, i = dec.raw_decode(text, i)
        i = skip_ws(i)
        assert text[i] == ":"
        i = skip_ws(i + 1)
        if key == "items":
            break
        _, i = dec.raw_decode(text, i)
    assert text[i] == "["
    i += 1
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            return
        item, i = dec.raw_decode(text, i)
        yield item


def convert(json_path, label_map, exclude_types=("Pedestrian",)):
    """Rows (dicts) of the trajectory CSV, and per-track vehicle type, from one export."""
    by_track = defaultdict(list)
    track_labels = defaultdict(Counter)
    for item in iter_items(json_path):
        frame_num = _frame_num_of(item)
        for ann in item.get("annotations", []):
            if ann.get("type") != "bbox":
                continue
            track_id = ann.get("attributes", {}).get("track_id")
            if track_id is None:
                continue
            x0, y0, w, h = ann["bbox"]
            track_labels[track_id][ann.get("label_id")] += 1
            by_track[track_id].append({"frame_num": frame_num, "x": x0 + w / 2.0,
                                       "y": y0 + h / 2.0, "w": w, "h": h})
    # One type per track: its most frequent label (tracks never change label in these exports).
    track_type = {t: label_map[str(c.most_common(1)[0][0])] for t, c in track_labels.items()}

    rows = []
    for track_id, pts in by_track.items():
        if track_type[track_id] in exclude_types:
            continue
        pts.sort(key=lambda p: p["frame_num"])
        for p, spd in zip(pts, compute_robust_speeds(pts)):
            rows.append({"frame": f"frame_{p['frame_num']:06d}.PNG", "frame_num": p["frame_num"],
                         "track_id": track_id, "x": p["x"], "y": p["y"], "w": p["w"], "h": p["h"],
                         "robust_speed": spd, "vehicle_type": track_type[track_id]})
    rows.sort(key=lambda r: (r["frame_num"], r["track_id"]))
    return rows, track_type


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + ["vehicle_type"])
        writer.writeheader()
        writer.writerows(rows)


def verify(flight, new_path, old_path):
    """Every row of a track in the old CSV must appear unchanged in the new one."""
    def load(p):
        with open(p, newline="") as f:
            return {(r["frame_num"], r["track_id"]): tuple(r[k] for k in FIELDS) for r in csv.DictReader(f)}
    old, new = load(old_path), load(new_path)
    old_tracks = {k[1] for k in old}
    new_tracks = {k[1] for k in new}
    kept = old_tracks & new_tracks
    mismatched = [k for k, v in old.items() if k[1] in kept and new.get(k) != v]
    extra_rows = [k for k in new if k[1] in kept and k not in old]
    return {"old_tracks": len(old_tracks), "new_tracks": len(new_tracks), "kept": len(kept),
            "removed": len(old_tracks - new_tracks), "added": len(new_tracks - old_tracks),
            "rows_changed_in_kept_tracks": len(mismatched) + len(extra_rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--annotations", required=True, help="folder with the original CVAT exports")
    ap.add_argument("--flights", nargs="*", default=None, help="flights to rebuild (default: all)")
    ap.add_argument("--verify", action="store_true", help="compare with the old data/trajectories CSVs")
    args = ap.parse_args()

    labels = json.load(open(LABELS_PATH))["flights"]
    os.makedirs(OUT_DIR, exist_ok=True)
    for flight, spec in labels.items():
        if args.flights and flight not in args.flights:
            continue
        rows, track_type = convert(os.path.join(args.annotations, spec["export"]), spec["label_map"])
        out = os.path.join(OUT_DIR, f"{flight}.csv")
        write_csv(rows, out)
        kept_types = Counter(t for t in track_type.values())
        print(f"{flight}: {len(rows)} rows -> {out}\n  tracks by type (pedestrians dropped): {dict(kept_types)}", flush=True)
        del rows
        if args.verify:
            print(f"  check vs old CSV: {verify(flight, out, os.path.join(OLD_DIR, f'{flight}.csv'))}", flush=True)


if __name__ == "__main__":
    main()
