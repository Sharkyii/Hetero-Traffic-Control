"""
Signal Schedule and Phase Transitions.

Defines fixed-time multi-arm signal phase scheduling with an All-Red Gate,
ensuring strict clearance intervals between phase switches.
"""

from typing import Tuple, List, Optional, Any

GREEN_FRAMES = 125           # Flowing green frames per arm (31.25s @ 4 FPS)
CLEARANCE_FRAMES = 24        # Exactly 6.0s @ 4 FPS all-red gap between green phases
PHASE_FRAMES = GREEN_FRAMES + CLEARANCE_FRAMES  # 149 frames (37.25s @ 4 FPS)

ENTRY_ROADS = [2, 4, 6, 8]
ENTRY_TO_EXIT = {2: 5, 4: 7, 6: 1, 8: 3}  # straight-through exit (dominant real movement: 2->5, 4->7, 6->1, 8->3); {2:1,...} was the same street, i.e. a U-turn
EXIT_ROADS = set(ENTRY_TO_EXIT.values())
CYCLE_LENGTH = PHASE_FRAMES * len(ENTRY_ROADS)  # 596 frames (149.0s)


def green_arm_index(sim_frame: int) -> int:
    return (sim_frame % CYCLE_LENGTH) // PHASE_FRAMES


def active_arm(sim_frame: int) -> int:
    return ENTRY_ROADS[green_arm_index(sim_frame)]


def green_roads(sim_frame: int, transit_cars: Optional[list] = None) -> Tuple[int, ...]:
    pos_in_phase = (sim_frame % CYCLE_LENGTH) % PHASE_FRAMES
    if pos_in_phase < GREEN_FRAMES:
        if transit_cars:
            phase_start = sim_frame - pos_in_phase
            still_crossing = [
                tc for tc in transit_cars
                if tc.active and getattr(tc, "state", "") == "transit"
                and getattr(tc, "transit_entry_frame", -1) < phase_start
            ]
            if still_crossing:
                return ()
        return (ENTRY_ROADS[green_arm_index(sim_frame)],)
    return ()


def is_green(road: int, sim_frame: int, transit_cars: Optional[list] = None) -> bool:
    if road in EXIT_ROADS:
        return True
    return road in green_roads(sim_frame, transit_cars=transit_cars)


def remaining_green_frames(road: int, sim_frame: int) -> int:
    if road in EXIT_ROADS:
        return 999999
    current_green = green_roads(sim_frame)
    if road not in current_green:
        return 0
    pos_in_phase = (sim_frame % CYCLE_LENGTH) % PHASE_FRAMES
    return max(0, GREEN_FRAMES - pos_in_phase)


def phase_status(sim_frame: int) -> str:
    pos_in_phase = (sim_frame % CYCLE_LENGTH) % PHASE_FRAMES
    if pos_in_phase < GREEN_FRAMES:
        return "GREEN"
    rem_gap = (PHASE_FRAMES - pos_in_phase) / 4.0
    return f"CLEARANCE ({rem_gap:.1f}s GAP)"


class FixedTimeController:
    """
    Fixed-time round-robin signal plan (2 -> 4 -> 6 -> 8), the standard baseline for any
    adaptive controller: a fixed green per arm followed by a fixed all-red clearance,
    regardless of demand. Exposes the same interface the evaluation loop uses for the
    adaptive controllers (step / active_arm / phase_state / is_green / telemetry).
    """

    def __init__(self, entry_roads=ENTRY_ROADS, green_frames: int = 80,
                 clearance_frames: int = CLEARANCE_FRAMES):
        self.entry_roads = list(entry_roads)
        self.green_frames = int(green_frames)
        self.clearance_frames = int(clearance_frames)
        self.current_arm_idx = 0
        self.phase_state = 'green'
        self.phase_elapsed = 0
        self.total_phase_switches = 0
        self.cycle_count = 0
        self.phase_history = []          # (arm, green_frames, reason)
        self.saved_clearance_frames = 0  # fixed clearance never saves time

    @property
    def active_arm(self) -> int:
        return self.entry_roads[self.current_arm_idx]

    def is_green(self, road: int) -> bool:
        if road in EXIT_ROADS:
            return True
        return self.phase_state == 'green' and road == self.active_arm

    def step(self, *args, **kwargs) -> bool:
        self.phase_elapsed += 1
        if self.phase_state == 'green' and self.phase_elapsed >= self.green_frames:
            self.phase_history.append((self.active_arm, self.phase_elapsed, "Fixed green"))
            self.phase_state = 'clearance'
            self.phase_elapsed = 0
            return True
        if self.phase_state == 'clearance' and self.phase_elapsed >= self.clearance_frames:
            self.current_arm_idx = (self.current_arm_idx + 1) % len(self.entry_roads)
            if self.current_arm_idx == 0:
                self.cycle_count += 1
            self.phase_state = 'green'
            self.phase_elapsed = 0
            self.total_phase_switches += 1
            return True
        return False
