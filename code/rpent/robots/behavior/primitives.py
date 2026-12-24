# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BEHAVIOR-1K primitives for R1Pro, ported from ``robots/robocasa/primitives.py``.

Same tools and control laws; what differs is the robot. R1Pro takes absolute
joint targets for two arms (so the arm servo goes through an IK step and every
arm tool names its arm), its gripper command is a position (+1 open), and an
all-zero action is not "hold" (so every step repeats the last command of
whatever it does not drive). The primitives read only the base pose, the
end-effector poses, the gripper widths and the step/success flags.
"""

from __future__ import annotations

import os
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from robots.behavior.gripper import TURN_STEP_RAD, base_frame, grasped, judge_enabled, keep_wrist, tri_enabled
from rpent.tools import ToolResult, tool

# Fractions of the base controller limits (0.75 m/s, 1.0 rad/s): about 0.38 m/s and 0.5 rad/s.
DRIVE_COMMAND = 0.5
TURN_COMMAND = 0.5
# Lean in degrees past the lean at the start that stops a drive and, with HV_POLICY_TILT=1, a pi0.5 call.
TIP_RISE_DEG = 5
# The body follower's own pursuit translates at its full command from this distance to the aim on.
PURSUIT_M = 0.1

Arm = Literal["left", "right"]


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class BehaviorPrimitives:
    """Holds the env and VLA clients; ``env.last_obs`` is the latest state."""

    def __init__(
        self,
        env_client,
        vla_client,
        instruction: str,
        check_cancelled=None,
        allow_reset: bool = False,
    ) -> None:
        self.env = env_client
        self.vla = vla_client
        # The task instruction pi0.5 was trained with; every VLA call uses it.
        self.instruction = instruction
        # Cancellation checkpoint (Toolkit.raise_if_cancelled), polled inside step loops.
        self._check_cancelled = check_cancelled
        self._allow_reset = allow_reset
        self._idx = self.env.get_action_layout()

    @property
    def state(self) -> dict:
        return self.env.last_obs

    def _step(self, **commands) -> None:
        """One env step: the named controllers get new commands, the base stops, the rest repeat their last command."""
        if self._check_cancelled is not None:
            self._check_cancelled()
        action = np.array(self.state["hold_action"], dtype=np.float32)
        for name, value in commands.items():
            action[self._idx[name]] = value
        self.env.step(action)

    def _pose(self) -> np.ndarray:
        return np.asarray(self.state["base_pose"], dtype=np.float64)

    def _eef(self, arm: str) -> np.ndarray:
        return np.asarray(self._hand(arm)[:3], dtype=np.float64)

    def _hand(self, arm: str) -> list:
        return self.state["eef_in_base" if base_frame() else "eef_pose"][arm]

    def _turned(self, arm: str, quat) -> float:
        """Angle in rad between the hand's orientation now and ``quat``."""
        from scipy.spatial.transform import Rotation

        return float((Rotation.from_quat(self._hand(arm)[3:]) * Rotation.from_quat(quat).inv()).magnitude())

    def _gripper(self, arm: str, gripper) -> dict:
        """Gripper override for a step: none for 'hold', else +1 close / -1 open turned into R1Pro's +1 open."""
        if gripper is None or isinstance(gripper, str):
            return {}
        return {f"gripper_{arm}": -float(np.clip(gripper, -1, 1))}

    def _grasped(self) -> dict[str, bool | None]:
        """True, False or None. Only the height guard treats uncertainty as carrying."""
        state = self.state
        if judge_enabled():
            # The Agent's statement decides. An unstated closed hand is unknown, so the guard protects it.
            hands, carrying = state.get("hands", {}), {}
            for arm in state["gripper_width"]:
                said = hands.get(arm, {}).get("declared")
                closed = state["hold_action"][self._idx[f"gripper_{arm}"][0]] < 0
                carrying[arm] = True if said == "holding" else None if closed and said is None else False
            return carrying
        if tri_enabled():
            return {arm: {"held": True, "empty": False, "uncertain": None}[hand["evidence"]["grip"]]
                    for arm, hand in state.get("hands", state.get("grip_panel", {})).items()}
        return {
            arm: grasped(state["hold_action"][self._idx[f"gripper_{arm}"][0]], width)
            for arm, width in state["gripper_width"].items()
        }

    # ---- arm servo ----
    @tool
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        arm: Arm,
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 200,
        tol: float = 0.012,
    ) -> ToolResult:
        """Scripted servo of ONE arm's end effector (EEF) to a world-frame XYZ target, by joint-space IK. Position comes first; the wrist keeps the orientation it had when the call started as far as the arm allows. Only this arm moves; the other arm, the torso and the base hold still. gripper='hold' (DEFAULT) keeps the current gripper command — carry-safe. Pass +1 to close, -1 to open. No collision checking. NEVER command a single move_to with |dxyz| > 0.30 — split long traversal into 2-3 mid waypoints at carry z. ok=false with a large final_dist means the target is out of this arm's reach or the arm is blocked: move the base or use the other arm. Every step counts against the episode step budget.

        Args:
            xyz: World-frame target [x, y, z] in meters
            arm: Which arm to move: 'left' or 'right'
            gripper: Gripper: +1 close, -1 open, or 'hold' to keep the current command (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget at 30 Hz (default 200)
            tol: Position tolerance, m (default 0.012)
        """
        target = np.asarray(xyz, dtype=np.float64)
        hold_quat = self._hand(arm)[3:]
        override = self._gripper(arm, gripper)
        holding = keep_wrist() and self._grasped()[arm]
        dist = steps = 0
        for steps in range(max_steps + 1):
            err = target - self._eef(arm)
            dist = float(np.linalg.norm(err))
            if dist < tol or steps == max_steps or self.state["finished"]:
                break
            # Past what one servo step turns back, orientation is losing to position: stop before the object tips.
            if holding and self._turned(arm, hold_quat) > TURN_STEP_RAD:
                break
            step_world = err if dist <= step_clip else err / dist * step_clip
            joints = self.env.arm_joint_targets(arm, step_world, hold_quat, base_frame())
            self._step(**{f"arm_{arm}": joints}, **override)
        turn = {"wrist_turn_deg": round(float(np.degrees(self._turned(arm, hold_quat))), 1)} if keep_wrist() else {}
        return ToolResult(
            data={
                "ok": dist < tol,
                "steps": steps,
                "final_dist": round(dist, 4),
                "arm": arm,
                "eef": self._eef(arm).tolist(),
                "gripper_width": self.state["gripper_width"][arm],
                **turn,
            }
        )

    @tool
    def move_delta(
        self,
        dxyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        arm: Arm,
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 80,
    ) -> ToolResult:
        """Relative EEF displacement of one arm from its current position. Computes target = current_eef + dxyz (world frame) and delegates to move_to. Use for small adjustments (micro-align, approach, lift). gripper='hold' (DEFAULT) keeps the current gripper command.

        Args:
            dxyz: Relative displacement [dx, dy, dz] in meters, world frame
            arm: Which arm to move: 'left' or 'right'
            gripper: Gripper: +1 close, -1 open, or 'hold' (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget at 30 Hz (default 80)
        """
        return self.move_to(
            (self._eef(arm) + np.asarray(dxyz)).tolist(),
            arm,
            gripper,
            step_clip,
            max_steps,
        )

    @tool
    def set_gripper(self, arm: Arm, gripper: float = 1, steps: int = 15) -> ToolResult:
        """Hold everything in place and drive one gripper for `steps` env steps. Use to firm up a grip mid-carry or to actively open/close the gripper. The command stays in force afterwards.

        Args:
            arm: Which gripper: 'left' or 'right'
            gripper: Gripper command: +1 close, -1 open (default +1)
            steps: Number of env steps at 30 Hz (default 15)
        """
        for _ in range(steps):
            if self.state["finished"]:
                break
            self._step(**self._gripper(arm, gripper))
        return ToolResult(
            data={
                "ok": True,
                "arm": arm,
                "gripper_width": self.state["gripper_width"][arm],
            }
        )

    @tool
    def release(self, arm: Arm, steps: int = 15) -> ToolResult:
        """Open one gripper for `steps` env steps while everything else holds in place. Delegates to set_gripper(arm, -1, steps). Use to drop a grasped object.

        Args:
            arm: Which gripper: 'left' or 'right'
            steps: Number of env steps at 30 Hz (default 15)
        """
        return self.set_gripper(arm, -1.0, steps=steps)

    # ---- navigation (same control law as robots/robocasa/primitives.py) ----
    @tool
    def navigate_to(
        self,
        xy: Annotated[list[float], Field(min_length=2, max_length=2)],
        tol: float = 0.2,
        max_steps: int = 300,
    ) -> ToolResult:
        """Drive the mobile base toward a WORLD (x, y) target: turns to face it, then drives forward closed-loop in a straight line. No path planning and no obstacle avoidance. Arms, torso and grippers hold their last command (carry-safe). Use tol = expected approach distance + object radius. Every step counts against the episode step budget.

        Args:
            xy: World-frame target [x, y] in meters
            tol: Distance threshold to stop, m (default 0.20)
            max_steps: Step budget at 30 Hz (default 300)
        """
        target = np.asarray(xy[:2], dtype=np.float64)
        start = self._pose()
        arrived = False
        steps = 0
        for steps in range(max_steps + 1):
            pose = self._pose()
            to = target - pose[:2]
            arrived = float(np.linalg.norm(to)) < tol
            if arrived or steps == max_steps or self.state["finished"]:
                break
            dyaw = _wrap(np.arctan2(to[1], to[0]) - pose[2])
            if abs(dyaw) > 0.30:  # turn to face the target
                self._step(base=[0.0, 0.0, TURN_COMMAND * float(np.sign(dyaw))])
            else:  # drive forward + small steer
                steer = float(np.clip(dyaw * 1.5, -0.4, 0.4))
                self._step(base=[DRIVE_COMMAND, 0.0, steer])
        pose = self._pose()
        moved = float(np.linalg.norm(pose[:2] - start[:2]))
        data = {
            "ok": arrived,
            "steps": steps,
            "final_dist": round(float(np.linalg.norm(target - pose[:2])), 3),
            "moved": round(moved, 3),
            "start_pose": start.tolist(),
            "base_pose": pose.tolist(),
        }
        if not arrived:
            # stuck = ran out of steps having barely moved (rammed something, no path planning)
            data["stuck"] = moved < 0.12
        return ToolResult(data=data)

    @tool
    def move_base(
        self,
        forward: float = 0,
        lateral: float = 0,
        turn: float = 0,
        steps: int = 30,
    ) -> ToolResult:
        """Raw base velocity command in the robot's LOCAL frame for fine adjustments near a target or to back away from an obstacle. +forward drives forward (1.0 = 0.75 m/s), +lateral strafes LEFT (1.0 = 0.75 m/s), +turn rotates counter-clockwise (1.0 = 1 rad/s). All values clamped [-1, 1]. 30 steps = 1 second. Arms, torso and grippers hold their last command. Use navigate_to for long-range navigation.

        Args:
            forward: Forward velocity command, [-1, 1] (default 0)
            lateral: Leftward velocity command, [-1, 1] (default 0)
            turn: Counter-clockwise yaw velocity command, [-1, 1] (default 0)
            steps: Number of env steps at 30 Hz (default 30)
        """
        start = self._pose()
        command = np.clip([forward, lateral, turn], -1.0, 1.0)
        for _ in range(steps):
            if self.state["finished"]:
                break
            self._step(base=command)
        pose = self._pose()
        return ToolResult(
            data={
                "ok": True,
                "moved": round(float(np.linalg.norm(pose[:2] - start[:2])), 3),
                "turned": round(_wrap(pose[2] - start[2]), 3),
                "base_pose": pose.tolist(),
            }
        )

    # ---- VLA execution ----
    def _run_pi05(
        self, prompt: str, base_clip: float | None, max_chunks: int, n_action_steps: int
    ) -> ToolResult:
        """Run pi0.5 with the task instruction until success, the end of the episode, or the chunk cap."""
        if max_chunks < 1 or not 1 <= n_action_steps <= 32:
            return ToolResult(
                data={
                    "error": "max_chunks must be >= 1 and n_action_steps in 1..32; VLA was not executed"
                }
            )
        start = self.state
        # HV_POLICY_TILT=1: a base leaning as far past its start as a stopped drive ends the call between chunks.
        lean = start.get("body", {}).get("tilt_deg") if os.getenv("HV_POLICY_TILT") == "1" else None
        chunks = 0
        for chunks in range(max_chunks + 1):
            state = self.state
            tipping = lean is not None and state["body"]["tilt_deg"] - lean >= TIP_RISE_DEG
            if state["success"] or state["finished"] or chunks == max_chunks or tipping:
                break
            if self._check_cancelled is not None:
                self._check_cancelled()
            actions = np.array(
                self.vla.predict(self.env.policy_obs(), {"prompt": self.instruction}),
                dtype=np.float32,
            )[:n_action_steps]
            if base_clip is not None:
                # pi05_arm: the policy may micro-align the base but cannot drive off.
                actions[:, self._idx["base"]] = np.clip(
                    actions[:, self._idx["base"]], -abs(base_clip), abs(base_clip)
                )
            self.env.chunk_step(actions)
        state = self.state
        data = {
            "ok": True,
            "status": "success"
            if state["success"]
            else "episode_over"
            if state["finished"]
            else "tipping"
            if tipping
            else "cap",
            "chunks": chunks,
            "steps_applied": state["step"] - start["step"],
            **({} if lean is None else {"tilt_deg": state["body"]["tilt_deg"], "start_tilt_deg": lean}),
            **({} if judge_enabled() else {"grasped": self._grasped()}),
            **({"grip": {k: v["evidence"] for k, v in state.get("hands", state.get("grip_panel", {})).items()}}
               if tri_enabled() else {}),
            "gripper_width": state["gripper_width"],
            "base_clip": base_clip,
            "base_drift": round(
                float(
                    np.linalg.norm(
                        np.subtract(state["base_pose"][:2], start["base_pose"][:2])
                    )
                ),
                3,
            ),
            "effective_prompt": self.instruction,
            "prompt_overridden": prompt != self.instruction,
        }
        if data["prompt_overridden"]:
            data["requested_prompt"] = prompt
        return ToolResult(data=data)

    @tool
    def pi05_skill(
        self,
        prompt: str,
        base_clip: float | None = None,
        max_chunks: int = 40,
        n_action_steps: int = 16,
        target: str | None = None,
    ) -> ToolResult:
        """pi0.5 VLA closed-loop skill — FULL base motion allowed. The VLA drives the whole body (base, torso, both arms, both grippers) from the head and wrist cameras plus proprioception. Use for full-body tasks where the base must reposition while reaching. Pass the complete live task_language verbatim; the runtime always uses that task language for pi0.5. Returns status 'success' (task solved), 'cap' (chunk budget used; not a failure) or 'episode_over', and per-arm 'grasped' judged from the gripper width.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default null = no clamp)
            max_chunks: Action-chunk budget (default 40)
            n_action_steps: Actions executed per VLA chunk, 1 to 32 (default 16)
            target: Scene-memory node id of the object this call is meant to act on (e.g. 'soda_can_2'), used only when interaction recording is enabled. Does not change what pi0.5 does.
        """
        return self._run_pi05(prompt, base_clip, max_chunks, n_action_steps)

    @tool
    def pi05_arm(
        self,
        prompt: str,
        base_clip: float | None = 0.1,
        max_chunks: int = 40,
        n_action_steps: int = 16,
        target: str | None = None,
    ) -> ToolResult:
        """pi0.5 VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 default). The VLA drives the torso, arms and grippers for precise manipulation (e.g. a grasp from where the base already stands) but cannot drive the base away. Pass the complete live task_language verbatim; the runtime always uses that task language for pi0.5. Returns the same fields as pi05_skill.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default 0.1 = small)
            max_chunks: Action-chunk budget (default 40)
            n_action_steps: Actions executed per VLA chunk, 1 to 32 (default 16)
            target: Scene-memory node id of the object this call is meant to act on, used only when interaction recording is enabled. Does not change what pi0.5 does.
        """
        return self._run_pi05(prompt, base_clip, max_chunks, n_action_steps)

    # ---- reset ----
    @tool
    def reset(self) -> ToolResult:
        """Restart the episode: the same task instance is reloaded from its initial state and the step budget starts over. DISABLED in no-reset evaluation — the scene must be solved in one shot. Only available in EXPLORE mode."""
        if not self._allow_reset:
            return ToolResult(
                data={
                    "error": (
                        "reset is DISABLED in this run (no-reset evaluation). "
                        "Solve the scene in one shot; do not restart the episode."
                    )
                }
            )
        self.env.reset()
        return ToolResult(data={"ok": True, "reset": True})


# Path following for the planned navigate_to (values from 5396d9284).
LOOKAHEAD_M = 0.4
MIN_WAYPOINT_DISTANCE_M = 0.02  # A* can end one 5 cm cell short of the requested goal.
STUCK_WINDOW = 60  # steps
STUCK_DISTANCE_M = 0.03
STUCK_YAW_RAD = 0.05


class PathPlannedPrimitives(BehaviorPrimitives):
    """The primitives with navigate_to over the scene's ground-truth traversability map: a temporary
    stand-in for memory layer 1 while layers 2 and 3 are developed (user 2026-12-13). The straight-line
    navigate_to of RPent stays in BehaviorPrimitives (HV_NAV=straight)."""

    @tool
    def navigate_to(
        self,
        xy: Annotated[list[float], Field(min_length=2, max_length=2)],
        tol: float = 0.8,
        max_steps: int = 900,
    ) -> ToolResult:
        """Drive the mobile base until it is within tol (path length) of a WORLD (x, y) target, ending turned to face it. The route is the shortest path over the scene's walkable map, so walls and scene furniture are avoided; the base turns toward the next waypoint, then drives forward with small steering corrections. Task objects and anything the arms hold out are NOT in the map, so the base can still get stuck (reason 'stuck'): back off with move_base and retry, possibly via an intermediate point. Arms, torso and grippers hold their last command (carry-safe). Every step counts against the episode step budget.

        Args:
            xy: World-frame target [x, y] in meters
            tol: Remaining path length at which to stop, m (default 0.8, about arm's reach of an object; use 0.2 to stand on a point)
            max_steps: Step budget at 30 Hz (default 900)
        """
        target = np.asarray(xy[:2], dtype=np.float64)
        path = [np.asarray(point) for point in self.env.plan_path(target.tolist())]
        planned = bool(path)  # without a path this is the straight line to the target
        path.append(target)
        start = self._pose()
        history = [start]
        reason = "max_steps"
        for _ in range(max_steps):
            pose = self._pose()
            while len(path) > 1 and np.linalg.norm(path[0] - pose[:2]) < LOOKAHEAD_M:
                path.pop(0)
            remaining = float(
                np.linalg.norm(path[0] - pose[:2])
                + sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))
            )
            aim = (target if remaining < tol else path[0]) - pose[:2]
            dyaw = _wrap(np.arctan2(aim[1], aim[0]) - pose[2])
            if self.state["finished"]:
                reason = "episode_over"
                break
            if remaining < tol and abs(dyaw) < 0.1:
                reason = "arrived"
                break
            if len(history) > STUCK_WINDOW:
                past = history[-STUCK_WINDOW]
                if (
                    np.linalg.norm(pose[:2] - past[:2]) < STUCK_DISTANCE_M
                    and abs(_wrap(pose[2] - past[2])) < STUCK_YAW_RAD
                ):
                    reason = "stuck"
                    break
            if remaining < tol or abs(dyaw) > 0.30:  # turn in place
                self._step(base=[0.0, 0.0, TURN_COMMAND * float(np.sign(dyaw))])
            else:  # drive forward with a small steering correction
                self._step(base=[DRIVE_COMMAND, 0.0, float(np.clip(dyaw * 1.5, -0.4, 0.4))])
            history.append(self._pose())
        pose = self._pose()
        return ToolResult(
            data={
                "ok": reason == "arrived",
                "reason": reason,
                "planned": planned,
                "steps": len(history) - 1,
                "final_dist": round(float(np.linalg.norm(target - pose[:2])), 3),
                "moved": round(float(np.linalg.norm(pose[:2] - start[:2])), 3),
                "start_pose": start.tolist(),
                "base_pose": pose.tolist(),
            }
        )


class SlamPrimitives(BehaviorPrimitives):
    """Follow sensor-map paths with feedback from LiDAR/IMU SLAM."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.torso_limits = None
        if os.environ.get("HV_TORSO_POSTURE") == "1":
            from robots.behavior.torso import Limits

            self.torso_limits = Limits.configured()

    def set_torso(self, crouch, tilt, camera=None):
        """Adjust the trunk on the JoyLo manifold. Tilt is an offset in radians."""
        if self.torso_limits is None:
            return ToolResult(data={"error": "Torso control disabled."})
        from robots.behavior.torso import Motion

        motion = Motion(self, (crouch, tilt), camera)
        first = self.state["step"]
        settle = 0
        while not self.state["finished"] and not motion.blocked:
            motion.advance([0., 0., 0.])
            if motion.done:
                if motion.result()["max_error_rad"] < .012 or settle >= 12:
                    break
                settle += 1
        outcome = motion.result()
        reason = ("eef_height_guard" if motion.blocked else "episode_over" if self.state["finished"] else
                  "reached" if outcome["max_error_rad"] < .012 else "tracking_error")
        return ToolResult(data=dict(ok=reason == "reached", reason=reason, steps=self.state["step"] - first, **outcome))

    def opening_scan(self, sectors=6):
        """Turn once before planning, yielding each settled heading in the same episode."""
        if "slam" not in self.state or self.state["step"] != 0:
            raise RuntimeError("The opening scan requires a fresh SLAM episode")
        yield from self._turn_headings(sectors, 2 * np.pi / sectors, 510 + max(0, sectors - 6) * 10)

    def turn_for_view(self, direction):
        if os.getenv("HV_NAV_BODY") == "1":
            pose = self._pose()
            # Turn on the spot only when the planner finds the swept arms and payload clear.
            route = self.env.slam_path(pose[:2].tolist(), 0.08, float(pose[2] + direction * np.pi / 6))
            if not route or max(np.linalg.norm(np.subtract(p[:2], pose[:2])) for p in route) > 0.08:
                return dict(error="Arms or payload would sweep an obstacle while turning here.",
                            arm_posture_blocks=True, **self.state["body"])
        return next(self._turn_headings(1, direction * np.pi / 6, 100))

    def _body_blocked(self, xy, tol, known=None):
        """True when the base alone has a route: the arm posture or payload is what blocks it."""
        if np.linalg.norm(np.subtract(self._pose()[:2], xy)) <= tol:
            return True
        route = self.env.slam_path([float(v) for v in xy], tol, None, False, known=known)
        return bool(route) and float(np.linalg.norm(np.subtract(route[-1][:2], xy))) <= tol

    def _turn_headings(self, sectors, increment, budget):
        first = self.state["step"]
        prev = self._pose()[2]
        swept = 0.0
        waits = settled = 0
        sector = 1
        while sector <= sectors:
            if self.state["finished"] or self.state["step"] - first >= budget:
                raise RuntimeError("Turn incomplete within the episode or scan budget")
            tracking = self.state["slam"]
            if not tracking["tracking"]:
                waits += 1
                if waits > (15 if tracking.get("scan_step") else 45):
                    raise RuntimeError("Opening scan stopped without reliable SLAM tracking")
                self._step(base=[0., 0., 0.])
                settled = 0
                continue
            waits = 0
            yaw = self._pose()[2]
            swept += _wrap(yaw - prev)
            prev = yaw
            remaining = sector * increment - swept
            if remaining * np.sign(increment) > 0.035:
                self._step(base=[0., 0., float(np.sign(increment)) * TURN_COMMAND])
                settled = 0
                continue
            # At least one new 10 Hz scan after braking. Align each view with the recorded depth/mask.
            if settled < 4 or self.state["step"] % 3:
                self._step(base=[0., 0., 0.])
                settled += 1
                continue
            if abs(remaining) > 0.12:
                raise RuntimeError("Opening scan exceeded heading tolerance")
            yield dict(sector=sector, swept_deg=round(float(np.degrees(swept)), 1), step=self.state["step"])
            sector += 1
            settled = 0

    @tool
    def navigate_to(
        self,
        xy: Annotated[list[float], Field(min_length=2, max_length=2)],
        tol: float = 0.8,
        max_steps: int = 900,
    ) -> ToolResult:
        """Drive to world xy on the observed SLAM grid and face it within tol metres.
        Replans as new scans arrive. On blocked or stuck, inspect the view and try a visible intermediate
        floor point. Arms and torso hold their targets. SLAM starts with stationary scans on the first call.
        """
        return self.follow_path(xy, tol, max_steps, pause_for_review=False)

    def follow_path(self, *args, **kwargs):
        try:
            return self._follow_path(*args, **kwargs)
        finally:
            if os.getenv("HV_NAV2") == "1" and os.getenv("HV_NAV_BODY") == "1":
                self.env.nav2_stop()  # also when the call is cancelled: no Nav2 exchange outside navigation

    def _follow_path(self, xy, tol, max_steps, *, pause_for_review, final_yaw=None, camera=None, known=None):
        """Stop at the next measured feedback boundary when the caller owns the navigation decision."""
        if "slam" not in self.state or not np.isfinite(xy).all() or not 0.05 <= tol <= 5:
            return ToolResult(data={"error": "Need SLAM, a finite target and a 0.05–5 m tolerance"})
        target = np.asarray(xy, dtype=float)
        start, first = self._pose(), self.state["step"]
        cruise = None
        manual = os.getenv("HV_TASK_ICL") and os.getenv("HV_ARM_HANDOFF") == "1"
        if self.torso_limits and pause_for_review and not manual and os.environ.get("HV_TORSO_CRUISE", "1") == "1":
            from robots.behavior.torso import CRUISE, Motion

            cruise = Motion(self, CRUISE, camera, cruising=True)

        def drive(velocity):
            if undo:  # where each step started from, base and trunk command, to go back over it
                trail.append((self._pose(), np.asarray(self.state["hold_action"])[self._idx["trunk"]]))
            # HV_NAV_SPEED replays the same closed loop faster; command 1 is the base limit (0.75 m/s, 1.0 rad/s).
            velocity = np.clip(np.multiply(velocity, pace), -1, 1).tolist()
            if cruise:
                cruise.advance(velocity)
            else:
                self._step(base=velocity)

        body = os.getenv("HV_NAV_BODY") == "1"
        pace = float(os.getenv("HV_NAV_SPEED", "1"))
        early = os.getenv("HV_TIP_EARLY") == "1"
        # HV_NAV2=1: Nav2 drives each constant-heading leg of the body route; turns in place stay ours.
        nav2 = body and os.getenv("HV_NAV2") == "1"
        # HV_NAV_UNDO=1: a drive that stops with tipping or torso_pushed first goes back over its own motion.
        undo = body and os.getenv("HV_NAV_UNDO") == "1"
        leg = None
        record = dict(legs=0, aborts=0, timeouts=0, steps=0, wall_ms=0., error=None, own_steps=0)

        def follow(reply, hold):
            # Nav2's base-frame m/s on the command scale (1 = 0.75 m/s), as drive() scales it by the pace.
            record.update(steps=record["steps"] + 1, wall_ms=record["wall_ms"] + reply["wall_ms"],
                          timeouts=record["timeouts"] + reply["timeout"])
            vx, vy, _ = reply["cmd_vel"]
            drive([vx / (0.75 * pace), vy / (0.75 * pace), hold])

        def toward(aim, pose):
            # Holonomic base: translate toward the aim in the base frame while the turn holds a heading.
            aim = aim[:2] - pose[:2]
            gap = float(np.linalg.norm(aim))
            c, s = np.cos(pose[2]), np.sin(pose[2])
            scale = 0.4 * min(1., gap / PURSUIT_M) / max(gap, 1e-6)
            return [float((c * aim[0] + s * aim[1]) * scale), float((c * aim[1] - s * aim[0]) * scale)]

        def contact():
            # Contact shows in sensors a real robot has: a trunk pushed off its command or a base
            # leaning further than when this drive (or its undo) began. Hand the decision back.
            nonlocal lean, tip, alarm
            lean = self.state["body"]["tilt_deg"] if lean is None else lean
            pushed = float(np.max(np.abs(np.subtract(self.state["trunk_qpos"], self.state["hold_action"][3:7]))))
            # HV_TIP_EARLY=1: 5 deg over 9 steps caught leans at 12-18 deg; 2 deg held two scans is rare otherwise.
            tip = tip + 1 if early and self.state["body"]["tilt_deg"] - lean >= 2 else 0
            tipping = self.state["body"]["tilt_deg"] - lean >= TIP_RISE_DEG or tip >= 6
            alarm = alarm + 1 if tipping or pushed > 0.1 else 0
            return tipping

        path, history, trail = [], [], []
        plans = waits = settled = alarm = tip = 0
        lean = None
        reason = "max_steps"
        for i in range(max_steps):
            if self.state["finished"]:
                reason = "episode_over"
                break
            tracking = self.state["slam"]
            if not tracking["tracking"]:
                waits += 1
                # FAST-LIO2 first answered on step 20 in the single-episode integration run.
                initializing = not tracking.get("scan_step")
                if waits > (45 if initializing else 15):
                    reason = "initializing" if initializing else "tracking_lost"
                    break
                drive([0., 0., 0.])
                path = []
                settled = 0
                continue
            waits = 0
            pose = self._pose()
            if body:
                tipping = contact()
                if alarm >= 9 or tip >= 6:
                    reason = "tipping" if tipping else "torso_pushed"
                    break
            if pause_for_review and (np.linalg.norm(pose[:2] - start[:2]) >= 0.5
                                     or abs(_wrap(pose[2] - start[2])) >= np.pi / 6):
                reason = "review"
                break
            history.append(pose)
            if len(history) > STUCK_WINDOW:
                past = history[-STUCK_WINDOW]
                if (np.linalg.norm(pose[:2] - past[:2]) < STUCK_DISTANCE_M
                        and abs(_wrap(pose[2] - past[2])) < STUCK_YAW_RAD):
                    reason = "stuck"
                    break
            close = np.linalg.norm(target - pose[:2]) <= tol
            if body:
                if not path and not close or i % 18 == 0:
                    path = [np.asarray(p) for p in self.env.slam_path(target.tolist(), tol, final_yaw, known=known)]
                    plans += 1
                # A waypoint is a cell and heading the planner verified. Reach both before the next,
                # and stand in the cell itself before a turn.
                while path and abs(_wrap(path[0][2] - pose[2])) < 0.1 and (
                        close if len(path) == 1 else np.linalg.norm(path[0][:2] - pose[:2])
                        < (0.12 if path[1][2] == path[0][2] else 0.05)):
                    path.pop(0)
                if not path and not close:
                    reason = "blocked"
                    break
                dyaw = _wrap((path[0][2] if path else pose[2] if final_yaw is None else final_yaw) - pose[2])
                if leg and not (path and abs(dyaw) <= 0.15):
                    self.env.nav2_stop()  # our own turn or stop follows
                    leg = None
                if not path and (abs(dyaw) > 0.15 or abs(dyaw) < 0.05):
                    # In place. Past 0.15 rad the planner found no verified turn to the requested heading:
                    # stand here and report the heading left over, never swing the arms round.
                    if settled < 4:
                        drive([0., 0., 0.])
                        settled += 1
                        continue
                    reason = "arrived"
                    break
                settled = 0
                turn = float(np.clip(dyaw * 2, -TURN_COMMAND, TURN_COMMAND))
                if not path or abs(dyaw) > 0.15:
                    drive([0., 0., turn])
                    continue
                if nav2:
                    if leg != (plans, path[0][2]):  # a new leg, or this one replanned: slice and leg go out again
                        run = next((k for k, p in enumerate(path) if p[2] != path[0][2]), len(path))
                        reply = self.env.nav2_leg([p.tolist() for p in path[:run]], known)
                        leg = plans, path[0][2]
                        record["legs"] += 1
                    else:
                        reply = self.state["nav2"]
                    if reply["state"] == "error":
                        record["error"] = reply["error"]
                        break
                    if reply["state"] == "aborted":
                        record["aborts"] += 1
                        reason = "blocked"
                        break
                    if reply["state"] != "succeeded":
                        follow(reply, turn)
                        continue
                    # Nav2 stops within its goal tolerance of the leg's end; our own pursuit below drives the rest
                    # until the waypoint pops (its 5 cm cells keep DWB from converging further).
                    record["own_steps"] += 1
                drive([*toward(path[0], pose), turn])
                continue
            if not close and (not path or i % 18 == 0):
                path = [np.asarray(p) for p in self.env.slam_path(target.tolist(), tol, known=known)]
                plans += 1
            if not close:
                while len(path) > 1 and np.linalg.norm(path[0] - pose[:2]) < 0.24:
                    path.pop(0)
                if not path or np.linalg.norm(path[0] - pose[:2]) < MIN_WAYPOINT_DISTANCE_M:
                    reason = "blocked"
                    break
            aim = (target if close else path[0]) - pose[:2]
            heading = final_yaw if close and final_yaw is not None else np.arctan2(aim[1], aim[0])
            dyaw = _wrap(heading - pose[2])
            if close and abs(dyaw) < (0.05 if final_yaw is not None else 0.09):
                # Brake and check a fresh scan before handing off to the manipulation policy.
                if (final_yaw is not None or self.torso_limits and pause_for_review) and settled < 4:
                    drive([0., 0., 0.])
                    settled += 1
                    continue
                reason = "arrived"
                break
            settled = 0
            speed = 0. if close or abs(dyaw) > 0.38 else 0.4
            drive([speed, 0., float(np.clip(dyaw * 2, -TURN_COMMAND, TURN_COMMAND))])
        reason = "nav2_error" if record["error"] else reason
        undone = None
        if undo and reason in ("tipping", "torso_pushed"):
            # Back over the recorded poses, newest first, aiming PURSUIT_M ahead so the pursuit keeps its full
            # command, and the trunk back over its commands one per step to the posture it held at the start. At
            # most the call's own steps. It stops only when the lean grows again from here (9 steps in a row, or
            # the HV_TIP_EARLY rule); a trunk push that persists does not stop it: relieving it is the point.
            if nav2:
                self.env.nav2_stop()
            lean, rise, tip, j, done = None, 0, 0, len(trail) - 1, 0
            for _, held in reversed(trail):
                if self.state["finished"] or not self.state["slam"]["tracking"]:
                    break
                rise = rise + 1 if contact() else 0
                if rise >= 9 or tip >= 6:
                    break
                pose = self._pose()
                while j > 0 and np.linalg.norm(trail[j][0][:2] - pose[:2]) < PURSUIT_M:
                    j -= 1
                back = trail[j][0]
                turn = float(np.clip(_wrap(back[2] - pose[2]) * 2, -TURN_COMMAND, TURN_COMMAND))
                self._step(base=np.clip(np.multiply([*toward(back, pose), turn], pace), -1, 1).tolist(), trunk=held)
                done += 1
            undone = dict(steps=done, left_m=round(float(np.linalg.norm(self._pose()[:2] - start[:2])), 3),
                          tilt_deg=self.state["body"]["tilt_deg"])
        pose = self._pose()
        return ToolResult(data=dict(ok=reason == "arrived", reason=reason, navigation="slam", plans=plans,
                                    steps=self.state["step"] - first, tracking=self.state["slam"]["tracking"],
                                    final_dist=round(float(np.linalg.norm(target - pose[:2])), 3),
                                    moved=round(float(np.linalg.norm(pose[:2] - start[:2])), 3),
                                    start_pose=start.tolist(), base_pose=pose.tolist(),
                                    **({"cruise": cruise.result()} if cruise else {}),
                                    **({"undo": undone} if undone else {}),
                                    **({"nav2": dict(legs=record["legs"], aborts=record["aborts"],
                                                     timeouts=record["timeouts"],
                                                     wait_ms=round(record["wall_ms"] / max(1, record["steps"]), 1),
                                                     own_steps=record["own_steps"],
                                                     **({"error": record["error"]} if record["error"] else {}))}
                                       if nav2 else {}),
                                    **(dict(self.state["body"], **({"arm_posture_blocks": self._body_blocked(target, tol, known)}
                                                                   if reason == "blocked" else {})) if body else {})))
