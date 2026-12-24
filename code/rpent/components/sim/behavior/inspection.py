"""Bimanual inspection using the same calibrated URDF and proprioception as the return filter."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from components.sim.behavior.slam_map import RES


def _solve(origins, axes, start, target, q, lower, upper, waypoint):
    """Rotate the measured hand about each joint axis, working back from the wrist.

    The EEF sensor origin need not coincide with the URDF gripper link. The orientation
    residual is the change from the observed wrist, independent of its mounting offset.
    """
    def transform(candidate):
        point = start
        rotation = Rotation.identity()
        turns = Rotation.from_rotvec(axes * (candidate - q)[:, None])
        for origin, turn in zip(origins[::-1], turns[::-1]):
            point = origin + turn.apply(point - origin)
            rotation = turn * rotation
        return point, rotation.as_rotvec()

    def error(candidate, xyz):
        point, turn = transform(candidate)
        return np.r_[point - xyz, turn * 5, (candidate - q) * 0.001]

    def locked(guess):
        # A straight joint-space interpolation can tilt a loaded wrist even when both endpoints agree.
        def residual(candidate):
            return np.r_[transform(candidate)[1], (candidate - guess) * 0.01]

        return least_squares(residual, guess, bounds=(lower, upper), max_nfev=15).x

    q0 = q.clip(lower, upper)

    def solve(xyz):
        return least_squares(error, q0, args=(xyz,), bounds=(lower, upper), max_nfev=80).x

    via = solve(waypoint) if waypoint is not None else q0
    return (q0, via, solve(target)), locked


def inspection_plan(model, proprio, seeking=()):
    """Fixed, separated targets relative to the torso. Interpolate with wrist orientation locked."""
    frames = {name: (p, r) for name, p, r, _ in model._frames(proprio)}
    torso, rotation = frames["torso_link4"]
    paths, targets, velocities = [], {}, []
    for arm, side in (("left", 1), ("right", -1)):
        links = [f"{arm}_arm_link{i}" for i in range(1, 8)]
        axes, lower, upper, speed = zip(*(model.arm_limits[name] for name in links))
        origins = np.array([frames[name][0] for name in links])
        axes = np.array([frames[name][1].apply(axis) for name, axis in zip(links, axes)])
        q = proprio(f"arm_{arm}_qpos")
        start = proprio(f"eef_{arm}_pos")
        target = torso + rotation.apply([0.52, side * 0.25, -0.12])
        targets[arm] = target.tolist()
        velocities.extend(speed)
        # A hand already at the goal cannot demonstrate co-motion. Move just that hand outward
        # two cells, so both the outbound and return legs can supply a one-cell baseline.
        waypoint = None
        if arm in seeking and np.linalg.norm(target - start) < RES:
            waypoint = start + rotation.apply([0, side * 2 * RES, 0])
        paths.append(_solve(origins, axes, start, target, q, lower, upper, waypoint))

    # Smoothstep peaks at 1.5 times average velocity. Use a quarter of the rated speed at 30 Hz.
    trajectory = []
    for i in (0, 1):
        legs = [(q[i], q[i + 1] - q[i], locked) for q, locked in paths]
        travel = np.concatenate([abs(delta) for _, delta, _ in legs])
        if i == 0 and not travel.any():
            continue
        count = max(1, int(np.ceil(1.5 * 30 * 4 * max(travel / velocities))))
        times = np.linspace(0, 1, count + 1)[1:]
        for t in times**2 * (3 - 2 * times):
            trajectory.append(np.concatenate([locked(q + delta * t) for q, delta, locked in legs]))
    return dict(targets=targets, trajectory=np.array(trajectory))
