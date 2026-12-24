"""JoyLo's R1Pro trunk coordinates, camera geometry and bounded, task-independent motion."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# joylo/gello/utils/og_teleop_cfg.py and og_teleop_utils.infer_torso_qpos_from_trunk_translate.
KEYS = np.array([[.45, -.4, 0., 0.], [1.6, -2.5, -.94, 0.], [1.735, -2.57, -2.1, 0.]])
CRUISE = (.5, 0.)
# P10, median, P90 of (crouch, tilt in degrees) at task-0001 pickup starts. See research/torso_phase0.md.
REFERENCES = {
    "trash can": ((.4993, .4994, .5509), (-6.8174, -1.0267, 3.4986)),
    "soda can": ((.3855, .7677, 1.0613), (-26.7288, -8.2712, .3901)),
}
# R1Pro URDF, torso_link4 -> zed_link -> USD Camera. Camera looks along local -Z.
ZED = Rotation.from_euler("xyz", [-1.9199, 0, -1.5708])
EYE = ZED.apply([.06, 0, .01]) + [.065511, .060003, .47598]
OPTICS = ZED * Rotation.from_euler("x", math.pi)


def joints(crouch, tilt):
    """Radians. JoyLo adds the offset after interpolation and limits the third joint."""
    if not (0 <= crouch <= 2 and math.isfinite(tilt)):
        raise ValueError("Use crouch in [0,2] and a finite tilt.")
    i = int(crouch > 1)
    q = KEYS[i] + (crouch - i) * (KEYS[i + 1] - KEYS[i])
    q[2] += tilt
    if not -1.8326 <= q[2] <= 1.5708:
        raise ValueError("This crouch/tilt pair exceeds torso_joint3 travel.")
    return q


def decompose(q):
    """Nearest point on either segment in q1,q2. Preserve the observed q3 as an offset."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Invalid trunk_qpos.")
    fits = []
    for i, (a, b) in enumerate(zip(KEYS, KEYS[1:])):
        d = b[:2] - a[:2]
        u = np.clip((q[:2] - a[:2]) @ d / (d @ d), 0, 1)
        base = a + u * (b - a)
        fits.append((np.linalg.norm(q[:2] - base[:2]), i + u, q[2] - base[2]))
    error, c, t = min(fits)
    return float(c), float(t), float(error)


def torso_frame(q):
    """Base -> torso_link4. Both arms and head are rigid in this frame for held arm joints."""
    a, b, c, d = q
    r = Rotation.from_euler("y", a + b - c)
    p = np.array([-.079032, 0, .34265]) + Rotation.from_euler("y", a).apply([0, 0, .4])
    p += Rotation.from_euler("y", a + b).apply([0, .0001005, .3])
    p += r.apply([0, -.00010015, .09962])
    return p, r * Rotation.from_euler("z", d)


def head(q):
    p, r = torso_frame(q)
    return p + r.apply(EYE), r * OPTICS


def describe(q, camera=None):
    c, t, error = decompose(q)
    p, r = head(q)
    if camera is not None:
        p, r = camera[:3], Rotation.from_quat(camera[3:])
    return dict(crouch=round(c, 5), tilt_deg=round(math.degrees(t), 4), head_z_m=round(float(p[2]), 4),
                pitch_down_deg=round(math.degrees(math.asin(np.clip(-r.apply([0, 0, -1])[2], -1, 1))), 3),
                trunk_qpos=np.round(q, 6).tolist(), q12_residual_rad=round(error, 5))


@dataclass(frozen=True)
class Limits:
    translate: float = .1
    tilt: float = .05
    floor: float = .30

    @classmethod
    def configured(cls):
        x = cls(float(os.getenv("HV_TORSO_TRANSLATE_RATE", ".1")), float(os.getenv("HV_TORSO_TILT_RATE", ".05")),
                float(os.getenv("HV_TORSO_MIN_EEF_M", ".30")))
        if not (0 < x.translate <= .1 and 0 < x.tilt <= .05 and 0 < x.floor < 2):
            raise ValueError("Invalid height or rate above the JoyLo limit.")
        return x

    def path(self, q, goal):
        """Same synchronized 30 Hz command path for the preview and executor."""
        q = np.asarray(q, dtype=float)
        target = joints(*goal)
        c, t, _ = decompose(q)
        i = int(c > 1)
        base = KEYS[i] + (c - i) * (KEYS[i + 1] - KEYS[i])
        # A measured policy pose can be off the JoyLo surface. The projected start is a
        # coordinate estimate, never a four-joint path from q to its projection.
        start = np.array([c, np.clip(base[2] + t, -1.8326, 1.5708) - base[2]])
        delta = np.asarray(goal, dtype=float) - start
        n = math.ceil(30 * max(abs(delta[0]) / self.translate, abs(delta[1]) / self.tilt))
        if (c - 1) * (goal[0] - 1) < 0:
            # Across the key at 1, q3 can peak above both endpoints. Split only if necessary.
            mid = start[1] + (1 - c) * delta[1] / delta[0]
            if KEYS[1, 2] + mid > 1.5708:
                via = (1., 1.5708 - KEYS[1, 2] - 1e-8)
                yield from self.path(q, via)
                yield from self.path(joints(*via), goal)
                return
        for k in range(1, n):
            yield joints(*(start + delta * (k / n)))
        yield target


def base_frame(q, camera):
    """Recover SLAM base transform from the measured head, including roll and pitch."""
    p, r = head(q)
    rot = Rotation.from_quat(camera[3:]) * r.inv()
    return np.array(camera[:3]) - rot.apply(p), rot


def project(q, base, xyz):
    p, r = head(q)
    pos, rot = base
    origin = pos + rot.apply(p)
    x, y, z = (rot * r).inv().apply(np.asarray(xyz) - origin)
    if z >= -1e-5:
        return float(origin[2]), None, False
    # Official eval_utils.CAMERA_INTRINSICS["R1Pro"]["head"], scaled from 720 to 224.
    u, v = 112 - 95.2 * x / z, 112 + 95.2 * y / z
    return float(origin[2]), [round(float(u), 2), round(float(v), 2)], bool(0 <= u < 224 and 0 <= v < 224)


class Guard:
    """Forecast EEF height with arm joints fixed. Never use object poses or simulator held flags."""

    def __init__(self, state, grasped, base, floor):
        self.base = base
        self.floor = floor
        p, r = torso_frame(state["trunk_qpos"])
        origin, rot = base
        self.points = {}
        for arm, held in grasped.items():
            if held or held is None:
                hand = np.array(state["eef_pose"][arm][:3])
                self.points[arm] = r.inv().apply(rot.inv().apply(hand - origin) - p)

    def heights(self, q):
        if not self.points:
            return {}
        p, r = torso_frame(q)
        origin, rot = self.base
        return {k: float(origin[2] + rot.apply(p + r.apply(pt))[2]) for k, pt in self.points.items()}

    def low(self, heights):
        return next((k for k, z in heights.items() if z < self.floor), None)

    def actual(self, state):
        return {k: float(state["eef_pose"][k][2]) for k in self.points}


def preview(state, camera, xyz, reference, row, grasped, limits):
    """Predict geometry only. A box in a real observation is still needed after moving."""
    q = np.array(state["trunk_qpos"])
    c, t, _ = decompose(q)
    base = base_frame(q, camera)
    guard = Guard(state, grasped, base, limits.floor)
    choices = []

    def add(kind, ct, angles):
        h, xy, inside = project(angles, base, xyz)
        cc, tt = ct
        deg = math.degrees(tt)
        low = guard.actual(state)
        if kind != "current" and low:
            for cmd in limits.path(q, ct):
                low = {k: min(low[k], z) for k, z in guard.heights(cmd).items()}
        valid = None
        if reference:
            cr, tr = reference
            valid = cr[0] <= cc <= cr[2] and tr[0] <= deg <= tr[2]
        choices.append(dict(kind=kind, crouch=round(cc, 6), tilt_deg=round(deg, 5), head_z_m=round(h, 4),
                            pixel_xy=xy, in_frame=inside, in_demo_p10_p90=valid, feasible=not guard.low(low),
                            min_eef_m={k: round(z, 4) for k, z in low.items()}))

    add("current", (c, t), q)
    if reference:
        ref = (reference[0][1], math.radians(reference[1][1]))
        add("demo_reference", ref, joints(*ref))
    else:
        add("cruise", CRUISE, joints(*CRUISE))
    # Search tilt separately at four depths. No preference for an object, hand or task stage.
    for depth in (.25, .5, .8, 1.05):
        def cost(deg):
            angles = joints(depth, math.radians(deg))
            _, xy, inside = project(angles, base, xyz)
            if xy is None:
                return math.inf
            return abs(xy[1] - row) + (0 if inside else 224)
        tilt = math.radians(min(range(-37, 21), key=cost))
        if any(abs(k["crouch"] - depth) < .001 and abs(k["tilt_deg"] - math.degrees(tilt)) < .05 for k in choices):
            continue
        add("row_fit", (depth, tilt), joints(depth, tilt))
    return choices


class Motion:
    """One rate-limited command stream shared by navigation and manual posture adjustment."""

    def __init__(self, primitives, goal, camera=None, *, cruising=False):
        self.cruising = cruising
        self.p = primitives
        state = primitives.state
        q = state["trunk_qpos"]
        self.goal = joints(*goal)
        self.path = primitives.torso_limits.path(q, goal)
        if camera is not None:
            base = base_frame(q, camera)
        else:
            x, y, yaw = state["base_pose"]
            base = np.array([x, y, 0.]), Rotation.from_euler("z", yaw)
        self.guard = Guard(state, primitives._grasped(), base, primitives.torso_limits.floor)
        self.minimum = self.guard.actual(state)
        self.blocked = None
        self.done = False
        self.count = 0

    def advance(self, base):
        # Keep calling the regular base controller even when cruise is inhibited by the height guard.
        args = {"base": base}
        if not self.done and not self.blocked:
            cmd = next(self.path, None)
            if cmd is None:
                self.done = True
            else:
                self.blocked = self.guard.low(self.guard.actual(self.p.state)) or self.guard.low(self.guard.heights(cmd))
                if not self.blocked:
                    args["trunk"] = cmd
                    self.count += 1
                    self.done = bool(np.allclose(cmd, self.goal, rtol=0, atol=1e-8))
        if self.blocked and not self.cruising:
            return
        self.p._step(**args)
        actual = self.guard.actual(self.p.state)
        self.minimum = {k: min(z, self.minimum[k]) for k, z in actual.items()}
        self.blocked = self.blocked or self.guard.low(actual)

    def result(self):
        q = self.p.state["trunk_qpos"]
        error = np.asarray(q) - self.goal
        return dict(torso_steps=self.count, blocked_hand=self.blocked, min_eef_m=self.minimum,
                    threshold_m=self.guard.floor, q_error_rad=error.round(5).tolist(),
                    max_error_rad=round(float(np.max(abs(error))), 5))
