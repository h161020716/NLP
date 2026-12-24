"""R1Pro grasp estimate shared by the simulator's map and the navigation tools."""

import math
import os
from collections import deque


GRIPPER_EMPTY_M = 0.003 if os.getenv("HV_THIN_GRIP") == "1" else 0.005
GRIPPER_OPEN_M = 0.09
NEAR_LIMIT_M = 0.097
WINDOW = 5
MIN_CLOSED = 15
STABILITY_M = 0.001


def tri_enabled():
    return os.getenv("HV_GRIP_TRISTATE") == "1"


def base_frame():
    """HV_BASE_FRAME=1, a trial. The Agent's arm tools, hand_xyz and measured points use the robot's base frame,
    the frame of proprioception and the demonstrations, so an arm step needs no SLAM pose."""
    return os.getenv("HV_BASE_FRAME") == "1"


def judge_enabled():
    """The Agent states what each hand holds. No width window or grip verdict is computed."""
    if os.getenv("HV_AGENT_JUDGE") != "1":
        return False
    if tri_enabled() or os.getenv("HV_PHASE_STATE") == "1":
        raise ValueError("HV_AGENT_JUDGE=1 replaces HV_GRIP_TRISTATE and HV_PHASE_STATE. Unset both.")
    return True


TURN_STEP_RAD = 0.1  # the arm servo's per-step orientation clip: the most one step turns the wrist back


def keep_wrist():
    """HV_ARM_KEEP_WRIST=1, a trial with HV_AGENT_JUDGE=1. move_to and move_delta stop a hand the Agent states as
    holding once its wrist has turned past TURN_STEP_RAD, and report how far each call turned the wrist."""
    return os.getenv("HV_ARM_KEEP_WRIST") == "1" and judge_enabled()


def grip_settings():
    if not tri_enabled():
        return {"grip_min_m": GRIPPER_EMPTY_M}
    return dict(grip_min_m=.003, grip_mode="tri1", near_limit_m=NEAR_LIMIT_M, window=WINDOW,
                min_closed=MIN_CLOSED, stability_m=STABILITY_M)


def classify(command, age, recent):
    """Meters, positive opens. Observation at t follows the command applied to reach t."""
    if command > 0:
        return "empty"
    if not command < 0 or len(recent) < WINDOW or not all(map(math.isfinite, recent)):
        return "uncertain"
    low, high = min(recent), max(recent)
    if high - low > STABILITY_M + 1e-9:
        return "uncertain"
    if high < .001:
        return "empty"
    if age >= MIN_CLOSED and low > .003 and high < NEAR_LIMIT_M:
        return "held"
    return "uncertain"


class GripTracker:
    """One per arm and episode. Advance once per applied action, never on an RPC read."""

    def __init__(self):
        self.recent = deque(maxlen=WINDOW)
        self.command = 1.
        self.age = self.stable = 0
        self.grip = "empty"

    def update(self, command, width):
        if (command > 0, command < 0) != (self.command > 0, self.command < 0):
            self.recent.clear()
            self.age = self.stable = 0
        self.command = float(command)
        self.age += 1
        self.recent.append(float(width))
        if max(self.recent) - min(self.recent) <= STABILITY_M + 1e-9:
            self.stable = max(self.stable + 1, len(self.recent))
        else:
            self.stable = 1
            for n in range(2, len(self.recent) + 1):
                tail = list(self.recent)[-n:]
                if max(tail) - min(tail) > STABILITY_M + 1e-9:
                    break
                self.stable = n
        self.grip = classify(command, self.age, self.recent)
        return self.grip


def grasped(command, width, *, age=0, recent=()) -> bool | None:
    """Legacy boolean or, in tri mode, None if temporal evidence is unavailable or ambiguous."""
    if tri_enabled():
        return {"held": True, "empty": False, "uncertain": None}[classify(command, age, recent)]
    return bool(command < 0 and GRIPPER_EMPTY_M < width < GRIPPER_OPEN_M)
