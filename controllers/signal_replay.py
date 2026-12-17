"""
controllers/signal_replay.py: signals that follow a given timing instead of reacting to queues.

ReplayController   plays back the real junction's signal read from the video
                   (simulation.real_signal.infer_real_signal): green for the recorded arm
                   during each recorded green, all-red in between.
ArmPlanController  a fixed cycle with its own green time per arm (and a fixed all-red after
                   each green), in a given arm order; used to search for the best green per arm.

Both expose the interface the simulation loop uses (experiments.evaluate_flight.iter_flight):
step(**kwargs), active_arm, phase_state ('green' | 'clearance'), is_green(road), and the
telemetry fields read at the end of a run (phase_history, total_phase_switches, entry_roads,
cycle_count, saved_clearance_frames).
"""

from typing import Dict, List, Optional

from simulation.config import ENTRY_ROADS, EXIT_ROADS


class ReplayController:
    """Plays back recorded green segments. step() is called once per simulated frame, before
    the frame's state is read, starting at start_frame."""

    def __init__(self, segments: List[dict], start_frame: int = 0, entry_roads=ENTRY_ROADS):
        self.segments = sorted(segments, key=lambda s: s["start_frame"])
        self.entry_roads = list(entry_roads)
        self.exit_roads = list(EXIT_ROADS)
        self.frame = int(start_frame) - 1
        self.phase_history = []          # (arm, green_frames, reason)
        self.total_phase_switches = 0
        self.cycle_count = 0
        self.saved_clearance_frames = 0
        self._seg = None                 # index of the current green segment, or None
        self._last_arm = self.segments[0]["arm"] if self.segments else self.entry_roads[0]
        self._green_frames = 0

    def _segment_at(self, f: int) -> Optional[int]:
        for i, s in enumerate(self.segments):
            if s["start_frame"] <= f < s["end_frame"]:
                return i
            if s["start_frame"] > f:
                break
        return None

    @property
    def active_arm(self) -> int:
        return self.segments[self._seg]["arm"] if self._seg is not None else self._last_arm

    @property
    def phase_state(self) -> str:
        return "green" if self._seg is not None else "clearance"

    def is_green(self, road: int) -> bool:
        if road in EXIT_ROADS:
            return True
        return self._seg is not None and road == self.active_arm

    def step(self, **kwargs) -> bool:
        self.frame += 1
        seg = self._segment_at(self.frame)
        changed = seg != self._seg
        if changed:
            if self._seg is not None:
                self.phase_history.append((self._last_arm, self._green_frames, "Replayed green"))
            if seg is not None:
                self.total_phase_switches += 1
                self._last_arm = self.segments[seg]["arm"]
                self._green_frames = 0
            self._seg = seg
        if self._seg is not None:
            self._green_frames += 1
        return changed


class ArmPlanController:
    """
    Fixed cycle: each arm in `order` gets green_frames[arm] of green, then clearance_frames of
    all-red, then the next arm. An arm with 0 green frames is skipped. `offset_frames` shifts
    where in the cycle the simulation starts.
    """

    def __init__(self, green_frames: Dict[int, int], order: List[int], clearance_frames: int = 24,
                 offset_frames: int = 0, entry_roads=ENTRY_ROADS):
        self.entry_roads = list(entry_roads)
        self.exit_roads = list(EXIT_ROADS)
        self.order = [a for a in order if int(green_frames.get(a, 0)) > 0]
        if not self.order:
            raise ValueError("every arm has zero green")
        self.green_frames = {a: int(green_frames[a]) for a in self.order}
        self.clearance_frames = int(clearance_frames)
        self.cycle_frames = sum(self.green_frames.values()) + self.clearance_frames * len(self.order)
        self.frame = int(offset_frames) - 1
        self.phase_history = []
        self.total_phase_switches = 0
        self.cycle_count = 0
        self.saved_clearance_frames = 0
        self._state = ("green", self.order[0])

    def _state_at(self, f: int):
        t = f % self.cycle_frames
        for a in self.order:
            g = self.green_frames[a]
            if t < g:
                return "green", a
            t -= g
            if t < self.clearance_frames:
                return "clearance", a
            t -= self.clearance_frames
        return "clearance", self.order[-1]

    @property
    def active_arm(self) -> int:
        return self._state[1]

    @property
    def phase_state(self) -> str:
        return self._state[0]

    def is_green(self, road: int) -> bool:
        if road in EXIT_ROADS:
            return True
        return self._state[0] == "green" and road == self._state[1]

    def step(self, **kwargs) -> bool:
        self.frame += 1
        new = self._state_at(self.frame)
        changed = new != self._state
        if changed:
            if self._state[0] == "green":
                self.phase_history.append((self._state[1], self.green_frames[self._state[1]], "Planned green"))
            if new[0] == "green":
                self.total_phase_switches += 1
                if new[1] == self.order[0]:
                    self.cycle_count += 1
            self._state = new
        return changed
