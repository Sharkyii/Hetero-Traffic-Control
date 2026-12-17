"""
simulation/compare_viewer.py — the real drone recording and the simulation, side by side,
on the same clock.

Left: the real vehicles, replayed from the drone trajectories (position, true size, heading).
Right: the simulation of the same flight (experiments.evaluate_flight.iter_flight, the same
loop the benchmark measures), started from the same first frame and fed the same arrivals.

Both panels show the same video frame at every moment. The left stop lines follow the signal
inferred from the video (simulation.real_signal); the right ones follow the model's controller,
or the same real signal with --signal real.

Vehicle fill = class (cyan 2-wheeler, amber car/auto, red bus/truck).
Outline: yellow = inside the junction box, blue = stopped (< 0.3 m/s), white = moving.
Stop lines: green = that arm has green, red = red, amber = between greens.

Keys: SPACE pause/resume, R restart, I toggle vehicle IDs, +/- playback speed,
      RIGHT step one frame while paused, Q or window close to quit.

Usage:
  python simulation/compare_viewer.py --source flight_dji003_21_8
  python simulation/compare_viewer.py --source flight_dji0005_21_8 --model model1_h_qc_mpc --signal real
"""

import os
import sys
import math
import argparse

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import pygame  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

from simulation.config import PIXELS_PER_METER, ENTRY_ROADS, FPS  # noqa: E402
from experiments.evaluate_flight import iter_flight, load_flight, MODEL_NAMES  # noqa: E402
from simulation.real_signal import infer_real_signal, box_entries  # noqa: E402
from controllers.signal_replay import ReplayController  # noqa: E402
from models.vehicle_classifier import classify_track  # noqa: E402
from simulation.visualizer import CROP, DEFAULT_BG, CLASS_COL, LABELS, load_background  # noqa: E402

STOP_MPS = 0.3          # below this a vehicle is drawn as stopped (both panels)
GAP = 8                 # pixels between the two panels
TOP = 30                # panel title bar height
BOTTOM = 52             # shared status bar height


class RealTracks:
    """Per-frame positions, headings and speeds of the real vehicles of one flight."""

    def __init__(self, fd):
        self.loader = fd.loader
        self.n_frames = fd.loader.max_frame + 1
        self.by_frame = {}                       # frame -> {tid: (x_px, y_px, theta, speed_mps)}
        self.size, self.cls = {}, {}
        for tid, recs in fd.loader.cars_by_id.items():
            recs = sorted(recs, key=lambda r: r["frame_num"])
            if not recs:
                continue
            xy = np.array([[r["x"], r["y"]] for r in recs], dtype=float)
            fr = np.array([r["frame_num"] for r in recs], dtype=int)
            w, h = fd.loader.true_size.get(tid) or (float(recs[0].get("w", 20)), float(recs[0].get("h", 40)))
            self.size[tid] = (max(w, h), min(w, h))
            self.cls[tid] = classify_track(fd.loader, tid, w, h)
            heading = self._headings(xy)
            for i, f in enumerate(fr):
                # speed over up to 1 s around the frame, robust to detection jitter
                a, b = max(0, i - 2), min(len(fr) - 1, i + 2)
                dt = (fr[b] - fr[a]) / FPS
                v = float(np.linalg.norm(xy[b] - xy[a])) / PIXELS_PER_METER / dt if dt > 0 else 0.0
                self.by_frame.setdefault(int(f), {})[tid] = (xy[i, 0], xy[i, 1], heading[i], v)
        # vehicles that crossed their stop line into the box (slip-road turns excluded),
        # the same events the sim counter below counts
        self.crossing_frames = [f for f, _ in box_entries(fd.real_crossings)]

    @staticmethod
    def _headings(xy, min_move_px=0.5 * PIXELS_PER_METER):
        """Direction of motion at each point, from the nearest points at least 0.5 m apart;
        a vehicle that has not moved keeps its last (or first known) heading."""
        n = len(xy)
        th = np.full(n, np.nan)
        for i in range(n):
            for k in range(1, 9):
                a, b = max(0, i - k), min(n - 1, i + k)
                d = xy[b] - xy[a]
                if np.hypot(*d) >= min_move_px:
                    th[i] = math.atan2(d[1], d[0])
                    break
        valid = np.where(~np.isnan(th))[0]
        if len(valid) == 0:
            return np.zeros(n)
        th[:valid[0]] = th[valid[0]]
        for i in range(1, n):
            if np.isnan(th[i]):
                th[i] = th[i - 1]
        return th


def draw_box(surf, length_px, width_px, scale, fill, edge, center, theta):
    L = max(4, int(length_px * scale))
    W = max(3, int(width_px * scale))
    s = pygame.Surface((L, W), pygame.SRCALPHA)
    pygame.draw.rect(s, fill, (0, 0, L, W), border_radius=3)
    pygame.draw.rect(s, edge, (0, 0, L, W), 2, border_radius=3)
    rot = pygame.transform.rotate(s, -math.degrees(theta))
    surf.blit(rot, rot.get_rect(center=center))


def edge_colour(in_box, speed):
    if in_box:
        return (250, 204, 21)
    if speed < STOP_MPS:
        return (59, 130, 246)
    return (255, 255, 255)


def main():
    p = argparse.ArgumentParser(description="Real drone recording vs simulation, side by side.")
    p.add_argument("--source", default="flight_dji003_21_8", help="flight name in data/trajectories")
    p.add_argument("--model", default="model2_vehicle_online_learner", choices=MODEL_NAMES)
    p.add_argument("--signal", choices=["model", "real"], default="model",
                   help="model = the model's own controller; real = replay the signal inferred from the video")
    p.add_argument("--profile", default=os.path.join(ROOT_DIR, "calibration", "profiles", "universal_profile.json"))
    p.add_argument("--fps", type=float, default=4.0, help="frames per second; one frame = 0.25 s, so 4 = real time")
    p.add_argument("--scale", type=float, default=0.0, help="panel scale vs drone pixels (0 = fit the screen)")
    p.add_argument("--dim", type=float, default=0.35, help="darken the background 0..1")
    p.add_argument("--ids", action="store_true", help="show vehicle IDs (toggle with I)")
    args = p.parse_args()

    pygame.init()
    info = pygame.display.Info()
    x0, y0, x1, y1 = CROP
    cw, ch = x1 - x0, y1 - y0
    scale = args.scale or min((info.current_w * 0.96 - GAP) / (2 * cw),
                              (info.current_h * 0.85 - TOP - BOTTOM) / ch)
    pw, ph = int(cw * scale), int(ch * scale)
    W, H = 2 * pw + GAP, TOP + ph + BOTTOM
    screen = pygame.display.set_mode((W, H), pygame.DOUBLEBUF)
    sig_txt = "real signal replayed" if args.signal == "real" else "model's own signal"
    pygame.display.set_caption(f"Real vs sim | {args.source} | SPACE=pause R=restart I=ids +/-=speed Q=quit")
    clock = pygame.time.Clock()
    f = pygame.font.SysFont("Arial", 17)
    fb = pygame.font.SysFont("Arial", 17, bold=True)
    fid = pygame.font.SysFont("Arial", 10, bold=True)

    def splash(msg):
        screen.fill((20, 20, 20))
        t = fb.render(msg, True, (255, 255, 255))
        screen.blit(t, t.get_rect(center=(W // 2, H // 2)))
        pygame.display.flip()
        pygame.event.pump()

    splash(f"Loading {args.source} ...")
    bg_path = next((b for b in DEFAULT_BG if os.path.exists(b)), None)
    bg = load_background(bg_path, scale, args.dim)
    fd = load_flight(args.source, cache=True)
    real = RealTracks(fd)
    segments = infer_real_signal(fd.real_crossings, real.n_frames)
    box = MplPath(np.asarray(fd.middle["polygon"], dtype=float)) if fd.middle else None
    off = np.asarray(fd.offset, dtype=float)

    def to_screen(px, py):
        return (int((px - x0) * scale), int((py - y0) * scale))

    def real_green(frame):
        for s in segments:
            if s["start_frame"] <= frame < s["end_frame"]:
                return s["arm"]
        return None

    def start():
        splash(f"Building the simulation of {args.source} ...")
        ctrl = ReplayController(segments, start_frame=0) if args.signal == "real" else None
        gen = iter_flight(args.model, args.source, None, args.profile, progress=False,
                          controller=ctrl, cache_data=True)
        return gen, None, None, {}, {}, set()

    sim, fv, result, prev_sim, prev_real, sim_crossed = start()
    paused, running, show_id, fps, acc, step_once = False, True, args.ids, args.fps, 0.0, False

    def draw_static(surf, green_arm, clearing, occupied):
        if bg:
            surf.blit(bg, (0, 0))
        else:
            surf.fill((40, 40, 40))
        if fd.middle:
            pygame.draw.polygon(surf, (250, 204, 21) if occupied else (148, 163, 184),
                                [to_screen(*q) for q in fd.middle["polygon"]], 2)
        for num, r in fd.roads.items():
            if num not in ENTRY_ROADS or "redLine" not in r:
                continue
            col = (245, 158, 11) if clearing else ((0, 255, 0) if num == green_arm else (255, 0, 0))
            a, b = r["redLine"][0], r["redLine"][1]
            pygame.draw.line(surf, col, to_screen(*a), to_screen(*b), 5)
            mid = to_screen(*np.mean([a, b], axis=0))
            surf.blit(fb.render(str(num), True, col), (mid[0] + 6, mid[1] + 6))

    left = pygame.Surface((pw, ph))
    right = pygame.Surface((pw, ph))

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
                    sim, fv, result, prev_sim, prev_real, sim_crossed = start()
                    paused, acc = False, 0.0
                elif event.key == pygame.K_i:
                    show_id = not show_id
                elif event.key == pygame.K_RIGHT and paused:
                    step_once = True
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    fps = min(60.0, fps * 1.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps = max(0.5, fps / 1.5)
        if not paused and result is None:
            acc += dt_wall
        if result is None and (fv is None or acc >= 1.0 / fps or step_once):
            acc = 0.0 if (fv is None or step_once) else min(acc - 1.0 / fps, 1.0 / fps)
            step_once = False
            if fv is not None:
                prev_sim = {id(c): (c, c.pos.copy(), float(c.theta)) for c in fv.cars if c.active}
                prev_real = dict(real.by_frame.get(fv.sim_frame, {}))
            try:
                fv = next(sim)
            except StopIteration as done:
                result, paused = done.value, True
            if fv is not None:
                for c in fv.cars:
                    if c.active and c.state == "transit" and not getattr(c, "free_turn", False):
                        sim_crossed.add(c.track_id)
        if fv is None:
            continue

        frame = fv.sim_frame
        a = 1.0 if (paused or result is not None) else min(1.0, acc * fps)

        # ── left: real recording ─────────────────────────────────────────────
        now = real.by_frame.get(frame, {})
        g = real_green(frame)
        in_box = {tid for tid, (x, y, _, _) in now.items() if box is not None and box.contains_point((x, y))}
        draw_static(left, g, g is None, bool(in_box))
        real_speeds = []
        for tid, (x, y, th, v) in now.items():
            if tid in prev_real and a < 1.0:
                px0, py0, th0, _ = prev_real[tid]
                x, y = px0 + (x - px0) * a, py0 + (y - py0) * a
                th = th0 + math.atan2(math.sin(th - th0), math.cos(th - th0)) * a
            Lp, Wp = real.size[tid]
            draw_box(left, Lp, Wp, scale, CLASS_COL.get(real.cls[tid], (200, 200, 200)),
                     edge_colour(tid in in_box, v), to_screen(x, y), th)
            if show_id:
                t = fid.render(str(tid), True, (255, 255, 255))
                left.blit(t, t.get_rect(center=to_screen(x, y)))
            if v >= 1.0:
                real_speeds.append(v)

        # ── right: simulation ────────────────────────────────────────────────
        ctrl = fv.controller
        clearing = ctrl.phase_state != "green"
        draw_static(right, ctrl.active_arm, clearing, fv.box_occupied)
        sim_speeds, n_sim = [], 0
        for car in fv.cars:
            if not car.active:
                continue
            n_sim += 1
            pos, th = car.pos, float(car.theta)
            ent = prev_sim.get(id(car))
            if ent is not None and ent[0] is car and a < 1.0 and float(np.linalg.norm(car.pos - ent[1])) < 5.0:
                _, p0, t0 = ent
                pos = p0 + (car.pos - p0) * a
                th = t0 + math.atan2(math.sin(th - t0), math.cos(th - t0)) * a
            v = float(np.linalg.norm(car.vel))
            pxy = pos * PIXELS_PER_METER - off
            draw_box(right, car.length_px, car.width_px, scale,
                     CLASS_COL.get(car.vehicle_class, (200, 200, 200)),
                     edge_colour(car.state == "transit", v), to_screen(*pxy), th)
            if show_id:
                t = fid.render(str(car.track_id), True, (255, 255, 255))
                right.blit(t, t.get_rect(center=to_screen(*pxy)))
            if v >= 1.0:
                sim_speeds.append(v)

        # ── compose ──────────────────────────────────────────────────────────
        screen.fill((15, 15, 15))
        screen.blit(left, (0, TOP))
        screen.blit(right, (pw + GAP, TOP))
        real_sig = f"GREEN arm {g}" if g is not None else "between greens"
        sim_sig = "CLEARANCE" if clearing else f"GREEN arm {ctrl.active_arm}"
        screen.blit(fb.render(f"REAL (drone video)  |  {real_sig}", True, (255, 255, 255)), (10, 6))
        screen.blit(fb.render(f"SIM: {LABELS.get(args.model, args.model)}, {sig_txt}  |  {sim_sig}",
                              True, (255, 255, 255)), (pw + GAP + 10, 6))

        real_cross = sum(1 for c in real.crossing_frames if c <= frame)
        med = lambda xs: f"{np.median(xs):.1f}" if xs else "-"  # noqa: E731
        line1 = (f"t = {frame / FPS:6.1f} s / {real.n_frames / FPS:.0f} s   |   playback x{fps / FPS:.2f}"
                 + ("   [PAUSED]" if paused and result is None else ""))
        line2 = (f"entered the box so far: real {real_cross}  sim {len(sim_crossed)}   |   "
                 f"vehicles on screen: real {len(now)}  sim {n_sim}   |   "
                 f"median speed of moving vehicles: real {med(real_speeds)}  sim {med(sim_speeds)} m/s")
        if result is not None:
            m = result[0]
            line2 = (f"FINISHED: completed {m['completed_vehicles']} (real {m['real_completed_vehicles']}), "
                     f"mean time in system {m['mean_time_in_system_s']:.1f} s "
                     f"(real {m['real_mean_time_in_system_s']:.1f} s)   |   R = replay, Q = quit")
        screen.blit(f.render(line1, True, (255, 255, 255)), (10, TOP + ph + 4))
        screen.blit(fb.render(line2, True, (255, 255, 0)), (10, TOP + ph + 27))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
