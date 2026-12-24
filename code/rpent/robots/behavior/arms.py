"""Execute explicit R1Pro arm joint targets in simulation. No task, demo or retry policy."""

import numpy as np


def move_arms(p, left_rad=None, right_rad=None):
    state = p.state
    sides = ("left", "right")
    targets = {side: q for side, q in zip(sides, (left_rad, right_rad)) if q is not None}
    if not targets or any(np.shape(q) != (7,) for q in targets.values()):
        return {"error": "Provide seven absolute joint angles in radians for each requested arm."}
    if "arm_qpos" not in state or "arm_limits" not in state:
        return {"error": "Arm observations unavailable. Check HV_NAV_BODY, or HV_TASK_ICL with HV_ARM_HANDOFF, on the simulator."}
    selected = np.repeat([side in targets for side in sides], 7)
    q = np.asarray(state["arm_qpos"])[selected]
    lower, upper, speed = np.asarray(state["arm_limits"])[selected].T
    goal = np.concatenate(list(targets.values()))
    if (not np.isfinite([q, goal, lower, upper, speed]).all() or np.any(speed <= 0)
            or np.any(goal < lower) or np.any(goal > upper)):
        return {"error": "Check joint limits and supply finite angles within each joint's range."}

    # Smoothstep at 30 Hz, peak speed <= 25% of each URDF limit.
    start = q.clip(lower, upper)
    count = max(1, int(np.ceil(1.5 * 30 * np.max(np.abs(start - goal) / (.25 * speed)))))
    for i in range(1, count + 1):
        if p.state["finished"]:
            return dict(ok=False, reason="ended", steps=i - 1)
        t = i / count
        cmd = start + (goal - start) * (t * t * (3 - 2 * t))
        p._step(**{f"arm_{side}": v for side, v in zip(targets, cmd.reshape(-1, 7))})
        # This compares the measured joint angles with the last servo command during the move.
        tracking_error = np.max(abs(np.asarray(p.state["arm_qpos"])[selected] - cmd))
        hands = np.array([p.state["eef_in_base"][a][:3] for a in sides])
        if not tracking_error <= .12 or hands[:, 2].min() < .055 or np.linalg.norm(hands[0] - hands[1]) < .16:
            return dict(ok=False, reason="tracking_or_proximity_stop", steps=i)
    return dict(ok=True, reason="completed", steps=count)
