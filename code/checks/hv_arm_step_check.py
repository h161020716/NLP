"""CPU check of the arm servo step behind move_to and move_delta, and of the HV_ARM_KEEP_WRIST stop for a hand stated
as holding, replayed on the kinematics of an R1Pro arm. Same PYTHONPATH as hv_unified_check: the env server module
imports the rpent package. The replay needs the R1Pro URDF and is skipped without it."""

import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.behavior.env_server import arm_step
from robots.behavior.gripper import TURN_STEP_RAD

ASSETS = Path(os.environ.get("OMNIGIBSON_DATA_PATH", "/path/to/local/datasets"))
URDF = ASSETS / "omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
# Trunk postures of logged arm moves (crouched) and of an episode start (standing).
TRUNKS = ([1.6, -2.5, -1.324, 0.], [1.63, -2.515, -1.457, 0.], [1.29, -1.933, -.861, 0.], [1.0227, -1.4452, -.4699, 0.])


class R1ProArm:
    """One R1Pro arm in the base frame with the trunk held still, from the URDF. The end effector is OmniGibson's
    eef link, 6 cm below the gripper link (r1pro_source_cfg.yaml); its fixed rotation cancels in every turn."""

    def __init__(self, side, trunk):
        joints = {joint.find("child").get("link"): joint for joint in ET.parse(URDF).iter("joint")}
        chain, link = [], f"{side}_gripper_link"
        while link != "base_link":
            chain.insert(0, joints[link])
            link = joints[link].find("parent").get("link")
        self.chain, trunk = [], iter(trunk)
        for joint in chain:
            origin, place = np.eye(4), joint.find("origin")
            origin[:3, :3] = Rotation.from_euler("xyz", np.fromstring(place.get("rpy"), sep=" ")).as_matrix()
            origin[:3, 3] = np.fromstring(place.get("xyz"), sep=" ")
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ") if joint.find("axis") is not None else None
            kind = "trunk" if joint.get("type") == "revolute" else "fixed"
            kind = "arm" if "_arm_joint" in joint.get("name") else kind
            # A trunk joint is turned once, here, by its logged angle.
            if kind == "trunk":
                origin[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(axis * next(trunk)).as_matrix()
            self.chain.append((kind, origin, axis))
        limits = [joint.find("limit") for joint in chain if "_arm_joint" in joint.get("name")]
        self.lower, self.upper = (np.array([float(limit.get(k)) for limit in limits]) for k in ("lower", "upper"))

    def forward(self, q):
        """End-effector position, rotation and 6 x 7 geometric Jacobian (position rows first), all in the base frame."""
        frame, axes, origins, q = np.eye(4), [], [], iter(q)
        for kind, origin, axis in self.chain:
            frame = frame @ origin
            if kind == "arm":
                axes.append(frame[:3, :3] @ axis)
                origins.append(frame[:3, 3])
                frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * next(q)).as_matrix()
        tip = frame[:3, 3] + frame[:3, :3] @ [0, 0, -.06]
        axes = np.array(axes)
        return tip, Rotation.from_matrix(frame[:3, :3]), np.vstack([np.cross(axes, tip - origins).T, axes.T])


def replay(arm, q, dxyz, holding, step_clip=.02, max_steps=80, tol=.012):
    """BehaviorPrimitives.move_to and arm_joint_targets on exact kinematics, each joint target reached at once; a
    holding hand stops as move_to stops it under HV_ARM_KEEP_WRIST. Returns the start and final distances, the wrist
    turn in degrees and the final joints."""
    tip, hold, _ = arm.forward(q)
    target = tip + dxyz
    for _ in range(max_steps):
        tip, rotation, jacobian = arm.forward(q)
        err = target - tip
        dist = np.linalg.norm(err)
        turn = (hold * rotation.inv()).as_rotvec()
        if dist < tol or holding and np.linalg.norm(turn) > TURN_STEP_RAD:
            break
        dpos = err if dist <= step_clip else err / dist * step_clip
        q = arm_step(jacobian, dpos, np.clip(turn, -TURN_STEP_RAD, TURN_STEP_RAD), q, arm.lower, arm.upper)
    tip, rotation, _ = arm.forward(q)
    return np.linalg.norm(dxyz), np.linalg.norm(target - tip), np.degrees((rotation * hold.inv()).magnitude()), q


def random_moves(count):
    """Starts anywhere inside the joint limits and targets within 0.3 m, both arms, every trunk posture, fixed seed."""
    rng = np.random.default_rng(0)
    arms = [R1ProArm(side, trunk) for side in ("left", "right") for trunk in TRUNKS]
    for trial in range(count):
        arm = arms[trial % len(arms)]
        q = rng.uniform(arm.lower, arm.upper)
        dxyz = rng.normal(size=3)
        yield arm, q, dxyz * rng.uniform(0, .3) / np.linalg.norm(dxyz)


def previous(jacobian, dpos, turn, q, lower, upper):
    """The step of arm_joint_targets before HV_ARM_KEEP_WRIST (7379d59f7), copied unchanged."""
    free = np.ones(len(q), dtype=bool)
    for _ in q:
        jp, jo = jacobian[:3, free], jacobian[3:, free]
        move = jp.T @ np.linalg.solve(jp @ jp.T + 0.02**2 * np.eye(3), dpos)
        null = np.eye(int(free.sum())) - np.linalg.pinv(jp) @ jp
        jn = jo @ null
        step = np.zeros(len(q))
        step[free] = move + null @ (
            jn.T @ np.linalg.solve(jn @ jn.T + 0.1**2 * np.eye(3), turn - jo @ move)
        )
        step *= min(1.0, 0.1 / max(float(np.abs(step).max()), 1e-9))  # rad per step
        blocked = free & (
            ((q <= lower + 1e-3) & (step < 0)) | ((q >= upper - 1e-3) & (step > 0))
        )
        if not blocked.any():
            break
        free &= ~blocked
    return np.clip(q + step, lower, upper)


def arm(rng, locked=0):
    """Geometric Jacobian of a random 7-joint arm, position rows first. Locked joints get zero columns."""
    axes = rng.normal(size=(7, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    jacobian = np.vstack([np.cross(axes, rng.uniform(-.6, .6, size=(7, 3))).T, axes.T])
    jacobian[:, rng.choice(7, locked, replace=False)] = 0
    return jacobian


class ArmStepTest(unittest.TestCase):
    def test_step_is_the_previous_step(self):
        rng = np.random.default_rng(0)
        for trial in range(500):
            jacobian = arm(rng, locked=trial % 4)
            dpos, turn = rng.uniform(-.02, .02, 3), rng.uniform(-.1, .1, 3)
            lower, upper = rng.uniform(-3, -1, 7), rng.uniform(1, 3, 7)
            q = rng.uniform(lower, upper)
            on_limit = rng.random(7) < .3  # some joints sit on a limit, so the loop drops joints
            q[on_limit] = np.where(rng.random(7) < .5, lower, upper)[on_limit]
            expected = previous(jacobian, dpos, turn, q, lower, upper)
            self.assertTrue(np.array_equal(arm_step(jacobian, dpos, turn, q, lower, upper), expected))


@unittest.skipUnless(URDF.exists(), f"no R1Pro URDF at {URDF}")
class HoldingReplayTest(unittest.TestCase):
    def test_holding_hand_stops_before_turning(self):
        # A step moves each of the 7 joints at most 0.1 rad (arm_step's cap), so it turns the wrist at most 0.7 rad.
        bound = np.degrees(TURN_STEP_RAD + 7 * .1)
        for robot, q, dxyz in random_moves(400):
            start, final, turn, _ = replay(robot, q, dxyz, holding=True)
            self.assertLessEqual(final, start + 1e-9)  # a target already within tol takes no step
            self.assertLessEqual(turn, bound)


if __name__ == "__main__":
    unittest.main()
