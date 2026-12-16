"""
experiments/render_comparisons.py — side-by-side comparison videos of two model variants.

Both panels are driven by experiments.evaluate_flight.iter_flight, the same simulation
loop the benchmark uses, so the video shows exactly what was measured. Every number on
screen is read from the live simulation (signal state, box occupancy, completed vehicles,
saved clearance, EKF parameter means); nothing is hard-coded.

Clips (same output files as before):
  clearance   flight_dji0003_13_5  fixed-time (6 s all-red)  vs  H-QC-MPC (event-driven clearance)
  starvation  flight_dji0005_21_8  max-pressure              vs  H-QC-MPC
  ekf         flight_dji0007       H-QC-MPC                  vs  H-QC-MPC + online EKF drivers

Colour = vehicle class; white ring = crossing the box; green ring = slip-road vehicle
(the real driver reached its exit without entering the box).

Needs pygame (and imageio for MP4; without it only the GIF is written).
"""

import os
import sys
import argparse

import numpy as np
from PIL import Image

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import pygame  # noqa: E402

from simulation.config import PIXELS_PER_METER, ENTRY_ROADS  # noqa: E402
from experiments.evaluate_flight import iter_flight, MODEL_NAMES  # noqa: E402

OUTPUT_DIR = os.path.join(ROOT_DIR, "results", "videos")
PROFILE = os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json")

LABELS = {
    "baseline_fixed_time": "Fixed-time (20 s green, 6 s all-red)",
    "baseline_max_pressure": "Max-pressure (6 s all-red)",
    "model1_h_qc_mpc": "H-QC-MPC (event-driven clearance)",
    "model2_vehicle_online_learner": "H-QC-MPC + online EKF drivers",
}
CLASS_COL = {"small": (56, 189, 248), "medium": (245, 158, 11), "large": (239, 68, 68)}

CLIPS = {
    "clearance": ("flight_dji0003_13_5", "baseline_fixed_time", "model1_h_qc_mpc", 130, "clip1_clearance"),
    "starvation": ("flight_dji0005_21_8", "baseline_max_pressure", "model1_h_qc_mpc", 180, "clip2_starvation_cap"),
    "ekf": ("flight_dji0007", "model1_h_qc_mpc", "model2_vehicle_online_learner", 110, "clip3_model_diff_dual_ekf"),
}


def render_panel(surface, fv, view_w, view_h, center_px=(1280, 760), scale=0.36):
    """Draw roads, box and vehicles of one FrameView (coordinates: original drone pixels)."""
    surface.fill((15, 23, 42))
    off = np.asarray(fv.offset, dtype=float)
    font = pygame.font.SysFont("monospace", 14, bold=True)

    def to_screen(px, py):
        return (int(view_w / 2 + (px - center_px[0]) * scale), int(view_h / 2 + (py - center_px[1]) * scale))

    ctrl = fv.controller
    for num, r in fv.roads.items():
        pts = [to_screen(*p) for p in r["polygon"]]
        if num in ENTRY_ROADS:
            grn = ctrl.phase_state == "green" and ctrl.active_arm == num
            fill, edge = ((16, 75, 45), (34, 197, 94)) if grn else ((95, 20, 20), (239, 68, 68))
        else:
            fill, edge = (30, 41, 59), (51, 65, 85)
        pygame.draw.polygon(surface, fill, pts)
        pygame.draw.polygon(surface, edge, pts, 2)
        cx, cy = np.mean(pts, axis=0)
        surface.blit(font.render(str(num), True, (226, 232, 240)), (cx, cy))

    if fv.middle:
        m = [to_screen(*p) for p in fv.middle["polygon"]]
        occ = fv.box_occupied
        pygame.draw.polygon(surface, (45, 30, 15) if occ else (20, 30, 45), m)
        pygame.draw.polygon(surface, (245, 158, 11) if occ else (71, 85, 105), m, 3 if occ else 1)

    for car in fv.cars:
        if not car.active:
            continue
        px = car.pos * PIXELS_PER_METER - off
        c = to_screen(px[0], px[1])
        r = max(3, int(car.radius * PIXELS_PER_METER * scale))
        pygame.draw.circle(surface, CLASS_COL.get(car.vehicle_class, (200, 200, 200)), c, r)
        if getattr(car, "free_turn", False) and car.state == "transit":
            pygame.draw.circle(surface, (74, 222, 128), c, r + 2, 2)
        elif car.state == "transit":
            pygame.draw.circle(surface, (255, 255, 255), c, r + 2, 1)


def hud_lines(fv):
    ctrl = fv.controller
    if ctrl.phase_state == "green":
        sig = f"SIGNAL: arm {ctrl.active_arm} green"
    else:
        sig = f"SIGNAL: all-red clearance ({getattr(ctrl, 'phase_elapsed', 0) / 4:.1f} s)"
    lines = [
        sig,
        f"BOX: {fv.transit_count} vehicles crossing" if fv.box_occupied else "BOX: empty",
        f"COMPLETED: {fv.completed}   QUEUED: {sum(fv.queues.values())}",
        f"CLEARANCE SAVED vs 6 s: {getattr(ctrl, 'saved_clearance_frames', 0) / 4:.1f} s",
    ]
    if fv.learner is not None:
        st = fv.learner.get_summary_stats()
        lines.append(f"EKF drivers {st.get('active_learners', 0)}: mean T={st.get('mean_T', 0):.2f} s, "
                     f"a={st.get('mean_A', 0):.2f} m/s2")
    return lines


def generate_clip(source, left, right, start_frame, num_frames, stem, fps=10, out_dir=OUTPUT_DIR):
    print(f"\n[render] {stem}: {source}, {left} vs {right}, frames {start_frame}-{start_frame + num_frames}")
    gens = [iter_flight(m, source, start_frame + num_frames, PROFILE, progress=False) for m in (left, right)]

    total_w, total_h = 1440, 800
    panel_w, panel_h = 690, 640
    master = pygame.Surface((total_w, total_h))
    panels = [pygame.Surface((panel_w, panel_h)) for _ in range(2)]
    f_title = pygame.font.SysFont("sans-serif", 18, bold=True)
    f_hud = pygame.font.SysFont("monospace", 13, bold=True)

    frames = []
    while True:
        try:
            views = [next(g) for g in gens]
        except StopIteration:
            break
        if views[0].sim_frame <= start_frame:
            continue
        master.fill((11, 15, 25))
        master.blit(f_title.render(f"{source}   t = {views[0].sim_frame / 4:6.1f} s   "
                                   f"(same drone vehicles and driver physics; only the models differ)",
                                   True, (248, 250, 252)), (25, 16))
        for i, (fv, model, surf) in enumerate(zip(views, (left, right), panels)):
            render_panel(surf, fv, panel_w, panel_h)
            hud = pygame.Surface((panel_w - 30, 22 + 20 * 5))
            hud.set_alpha(220)
            hud.fill((10, 15, 25))
            surf.blit(hud, (15, 15))
            for k, line in enumerate(hud_lines(fv)):
                surf.blit(f_hud.render(line, True, (203, 213, 225)), (28, 22 + 20 * k))
            surf.blit(f_hud.render("cyan 2W | amber car/auto | red bus/truck | "
                                   "white ring: in box | green: slip road",
                                   True, (148, 163, 184)), (15, panel_h - 25))
            x0 = 25 + i * (panel_w + 35)
            master.blit(f_hud.render(LABELS[model], True, (226, 232, 240)), (x0, 60))
            master.blit(surf, (x0, 85))
        frames.append(np.frombuffer(pygame.image.tostring(master, "RGB"), dtype=np.uint8)
                      .reshape((total_h, total_w, 3)).copy())
        if len(frames) % 25 == 0:
            print(f"  {len(frames)}/{num_frames} frames", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    mp4 = os.path.join(out_dir, stem + ".mp4")
    gif = os.path.join(out_dir, stem + ".gif")
    try:
        import imageio
        imageio.mimsave(mp4, frames, fps=fps)
        print(f"  wrote {mp4}")
    except Exception as e:  # imageio / ffmpeg missing
        print(f"  MP4 skipped ({e.__class__.__name__}: {e})")
    imgs = [Image.fromarray(f).resize((720, 400), Image.Resampling.LANCZOS) for f in frames[::2]]
    if imgs:
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(2000 / fps), loop=0, optimize=True)
        print(f"  wrote {gif}")


def main():
    p = argparse.ArgumentParser(description="Render side-by-side comparison videos.")
    p.add_argument("--clip", choices=list(CLIPS) + ["all"], default="all")
    p.add_argument("--frames", type=int, default=100, help="frames per clip (4 frames = 1 s)")
    p.add_argument("--source", help="override the clip's flight")
    p.add_argument("--left", choices=MODEL_NAMES, help="override the left model")
    p.add_argument("--right", choices=MODEL_NAMES, help="override the right model")
    p.add_argument("--start", type=int, help="override the clip's first frame")
    p.add_argument("--out-dir", default=OUTPUT_DIR, help="where to write the MP4/GIF (default results/videos)")
    a = p.parse_args()
    pygame.init()
    for name in (CLIPS if a.clip == "all" else [a.clip]):
        src, left, right, start, stem = CLIPS[name]
        generate_clip(a.source or src, a.left or left, a.right or right,
                      start if a.start is None else a.start, a.frames, stem, out_dir=a.out_dir)


if __name__ == "__main__":
    main()
