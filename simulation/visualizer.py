"""
simulation/visualizer.py — interactive real-time view of one model variant on one drone flight,
drawn like new_sim/sim.py: on the drone photo, every vehicle as a rotated rectangle with its
real length, width and heading, stop lines coloured by the signal.

Thin viewer over experiments.evaluate_flight.iter_flight: it runs exactly the simulation the
benchmark measures (same spawning, routing, slip roads, physics, controller and EKF).

Vehicle fill = class (cyan 2-wheeler, amber car/auto, red bus/truck).
Outline: white = waiting/driving on its approach or exit road, yellow = crossing the box,
green = slip-road vehicle (free left turn that never enters the box), blue = stopped.
Stop lines: green = that arm has green, red = red, amber = all-red clearance.

Keys: SPACE pause/resume, R restart, I toggle vehicle IDs, +/- playback speed,
      Q or window close to quit.

Usage:
  python simulation/visualizer.py --source flight_dji0005_21_8 --model model1_h_qc_mpc
"""

import os
import sys
import math
import argparse

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import pygame  # noqa: E402

from simulation.config import PIXELS_PER_METER, ENTRY_ROADS  # noqa: E402
from experiments.evaluate_flight import iter_flight, MODEL_NAMES  # noqa: E402

LABELS = {
    "baseline_fixed_time": "Fixed-time (20 s green, 6 s all-red)",
    "baseline_max_pressure": "Max-pressure (6 s all-red)",
    "model1_h_qc_mpc": "H-QC-MPC (event-driven clearance)",
    "model2_vehicle_online_learner": "H-QC-MPC + online EKF drivers",
}
CLASS_COL = {"small": (56, 189, 248), "medium": (245, 158, 11), "large": (239, 68, 68)}
DEFAULT_BG = [
    os.path.join(ROOT_DIR, "data", "metadata", "overlay_middle.png"),
    os.path.join(os.path.dirname(ROOT_DIR), "Traffic-Modelling-", "new_sim", "overlay_middle.png"),
]
# Crop of the 2688 x 1512 drone frame that contains the junction and its approaches.
CROP = (650, 150, 2350, 1300)   # x0, y0, x1, y1 in original drone pixels


def load_background(path, scale, dim):
    if not path or not os.path.exists(path):
        return None
    img = pygame.image.load(path).convert()
    x0, y0, x1, y1 = CROP
    img = img.subsurface(pygame.Rect(x0, y0, x1 - x0, y1 - y0)).copy()
    img = pygame.transform.smoothscale(img, (int((x1 - x0) * scale), int((y1 - y0) * scale)))
    shade = pygame.Surface(img.get_size())
    shade.fill((0, 0, 0))
    shade.set_alpha(int(255 * dim))
    img.blit(shade, (0, 0))
    return img


def draw_vehicle(screen, car, pos, theta, to_screen, scale, show_id, font):
    px = pos * PIXELS_PER_METER - car._offset
    cx, cy = to_screen(px[0], px[1])
    L = max(4, int(car.length_px * scale))
    W = max(3, int(car.width_px * scale))
    surf = pygame.Surface((L, W), pygame.SRCALPHA)
    pygame.draw.rect(surf, CLASS_COL.get(car.vehicle_class, (200, 200, 200)), (0, 0, L, W), border_radius=3)
    speed = float(np.linalg.norm(car.vel))
    if getattr(car, "free_turn", False) and car.state == "transit":
        edge = (74, 222, 128)
    elif car.state == "transit":
        edge = (250, 204, 21)
    elif speed < 0.1:
        edge = (59, 130, 246)
    else:
        edge = (255, 255, 255)
    pygame.draw.rect(surf, edge, (0, 0, L, W), 2, border_radius=3)
    rot = pygame.transform.rotate(surf, -math.degrees(theta))
    screen.blit(rot, rot.get_rect(center=(cx, cy)))
    if show_id:
        t = font.render(str(car.track_id), True, (255, 255, 255))
        screen.blit(t, t.get_rect(center=(cx, cy)))


def main():
    p = argparse.ArgumentParser(description="Interactive junction simulation viewer (sim.py style).")
    p.add_argument("--source", default="flight_dji0005_21_8", help="flight name in data/trajectories")
    p.add_argument("--model", default="model2_vehicle_online_learner", choices=MODEL_NAMES)
    p.add_argument("--profile", default=os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json"))
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole recording)")
    p.add_argument("--fps", type=float, default=4.0, help="simulation steps per second; one step = 0.25 s, so 4 = real time")
    p.add_argument("--scale", type=float, default=0.75, help="window scale relative to drone pixels")
    p.add_argument("--background", default=None, help="drone image aligned with the trajectories (2688x1512)")
    p.add_argument("--dim", type=float, default=0.35, help="darken the background 0..1 so vehicles stand out")
    p.add_argument("--ids", action="store_true", help="show vehicle IDs from the start (toggle with I)")
    p.add_argument("--no-paths", action="store_true", help="hide transit paths at start (toggle with P)")
    args = p.parse_args()

    pygame.init()
    x0, y0, x1, y1 = CROP
    scale = args.scale
    view_w, view_h = int((x1 - x0) * scale), int((y1 - y0) * scale) + 46
    screen = pygame.display.set_mode((view_w, view_h), pygame.DOUBLEBUF)
    pygame.display.set_caption(f"Sim [{args.model}] {args.source} | SPACE=pause  R=reset  I=ids  P=paths  +/-=speed  Q=quit")
    clock = pygame.time.Clock()
    f = pygame.font.SysFont("Arial", 18)
    fb = pygame.font.SysFont("Arial", 18, bold=True)
    fid = pygame.font.SysFont("Arial", 11, bold=True)

    bg_path = args.background or next((b for b in DEFAULT_BG if os.path.exists(b)), None)
    bg = load_background(bg_path, scale, args.dim)

    def to_screen(px, py):
        return (int((px - x0) * scale), int((py - y0) * scale))

    def start():
        screen.fill((20, 20, 20))
        if bg:
            screen.blit(bg, (0, 0))
        msg = fb.render(f"Loading {args.source} and building the simulation...", True, (255, 255, 255))
        screen.blit(msg, msg.get_rect(center=(view_w // 2, view_h // 2)))
        pygame.display.flip()
        pygame.event.pump()
        return iter_flight(args.model, args.source, args.max_frames or None, args.profile, progress=False)

    sim, fv, result = start(), None, None
    paused, running, show_id, fps = False, True, args.ids, args.fps
    show_paths = not args.no_paths
    prev = {}     # id(car) -> (car, pos, theta) at the previous sim step, for smooth in-between drawing
    acc = 0.0     # wall time since the last sim step
    while running:
        dt_wall = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim, fv, result, paused, prev, acc = start(), None, None, False, {}, 0.0
                elif event.key == pygame.K_i:
                    show_id = not show_id
                elif event.key == pygame.K_p:
                    show_paths = not show_paths
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    fps = min(60.0, fps * 1.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps = max(0.5, fps / 1.5)
        if not paused and result is None:
            acc += dt_wall
        if (fv is None or acc >= 1.0 / fps) and result is None:
            acc = 0.0 if fv is None else min(acc - 1.0 / fps, 1.0 / fps)
            if fv is not None:
                prev = {id(c): (c, c.pos.copy(), float(c.theta)) for c in fv.cars if c.active}
            try:
                fv = next(sim)
            except StopIteration as done:
                result = done.value
                paused = True
        if fv is None:
            continue

        # ── draw ──────────────────────────────────────────────────────────────
        screen.fill((40, 40, 40))
        if bg:
            screen.blit(bg, (0, 0))
        off = np.asarray(fv.offset, dtype=float)
        ctrl = fv.controller
        clearing = ctrl.phase_state != "green"

        # box outline, amber while occupied
        if fv.middle:
            pygame.draw.polygon(screen, (250, 204, 21) if fv.box_occupied else (148, 163, 184),
                                [to_screen(*q) for q in fv.middle["polygon"]], 2)
        # stop lines, coloured like sim.py
        for num, r in fv.roads.items():
            if num not in ENTRY_ROADS or "redLine" not in r:
                continue
            if clearing:
                col = (245, 158, 11)
            else:
                col = (0, 255, 0) if num == ctrl.active_arm else (255, 0, 0)
            a, b = r["redLine"][0], r["redLine"][1]
            pygame.draw.line(screen, col, to_screen(*a), to_screen(*b), 5)
            mid = to_screen(*np.mean([a, b], axis=0))
            screen.blit(fb.render(str(num), True, col), (mid[0] + 6, mid[1] + 6))

        # Bezier / recorded transit paths of vehicles crossing the box (remaining part only)
        if show_paths:
            for car in fv.cars:
                path = getattr(car, "transit_path", None)
                if not car.active or car.state != "transit" or path is None or len(path) < 2:
                    continue
                k = min(int(getattr(car, "transit_path_idx", 0)), len(path) - 2)
                pts = [to_screen(*(q * PIXELS_PER_METER - off)) for q in path[k:]]
                col = (74, 222, 128) if getattr(car, "free_turn", False) else (250, 204, 21)
                pygame.draw.lines(screen, col, False, pts, 2)
                pygame.draw.circle(screen, col, pts[-1], 4)

        for car in fv.cars:
            if car.active:
                car._offset = off
                pos, th = car.pos, float(car.theta)
                # Interpolate only if the stored entry is this very object (ids of removed cars
                # get reused by new ones) and it did not jump (e.g. held at a red stop line).
                ent = prev.get(id(car))
                if ent is not None and ent[0] is car and result is None \
                        and float(np.linalg.norm(car.pos - ent[1])) < 5.0:
                    a = min(1.0, acc * fps)
                    _, p0, t0 = ent
                    pos = p0 + (car.pos - p0) * a
                    th = t0 + math.atan2(math.sin(th - t0), math.cos(th - t0)) * a
                draw_vehicle(screen, car, pos, th, to_screen, scale, show_id, fid)

        # status bar (bottom, like sim.py)
        sig = "ALL-RED CLEARANCE" if clearing else f"GREEN arm {ctrl.active_arm}"
        in_box = sum(1 for c in fv.cars if c.active and c.state == "transit" and not getattr(c, "free_turn", False))
        stopped_box = sum(1 for c in fv.cars if c.active and c.state == "transit" and np.linalg.norm(c.vel) < 0.1)
        line1 = (f"[{args.model}] {args.source} | t={fv.sim_frame / 4:6.1f}s | {sig} | "
                 f"cars {sum(1 for c in fv.cars if c.active)} | in box {in_box} (stopped {stopped_box}) | "
                 f"queued {sum(fv.queues.values())} | speed x{fps / 4:.2f}" + ("  [PAUSED]" if paused else ""))
        line2 = (f"COMPLETED {fv.completed}   |   clearance saved vs 6 s: "
                 f"{getattr(ctrl, 'saved_clearance_frames', 0) / 4:.1f}s")
        if fv.learner is not None:
            st = fv.learner.get_summary_stats()
            line2 += f"   |   EKF mean T={st.get('mean_T', 0):.2f}s a={st.get('mean_A', 0):.2f}m/s2"
        if result is not None:
            m = result[0]
            line2 = (f"FINISHED: completed {m['completed_vehicles']} (real {m['real_completed_vehicles']}), "
                     f"time in system {m['mean_time_in_system_s']:.1f}s (real {m['real_mean_time_in_system_s']:.1f}s)"
                     f"   |   R = replay, Q = quit")
        pygame.draw.rect(screen, (15, 15, 15), (0, view_h - 46, view_w, 46))
        screen.blit(f.render(line1, True, (255, 255, 255)), (10, view_h - 44))
        screen.blit(fb.render(line2, True, (255, 255, 0)), (10, view_h - 23))
        pygame.display.flip()

    if result is not None:
        m = result[0]
        print(f"[{args.model}] {args.source}: completed {m['completed_vehicles']} (real {m['real_completed_vehicles']}), "
              f"mean time in system {m['mean_time_in_system_s']:.1f} s (real {m['real_mean_time_in_system_s']:.1f} s)")
    pygame.quit()


if __name__ == "__main__":
    main()
