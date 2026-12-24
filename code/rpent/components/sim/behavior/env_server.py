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
"""BEHAVIOR-1K env server: the official ``BatchedEvaluator`` behind RPent's env RPC.

Runs in the OmniGibson (Isaac Sim) environment. The official evaluator builds
the environment, loads the task instance, enforces the timeout, and computes the
metrics, so a run here is scored exactly like ``omnigibson.eval.eval``. This
facade only replaces the evaluator's policy loop with RPC-driven steps and adds
what the harness tools need. First version (user 12/6): world coordinates, as in
RPent's original: the base pose, the hands and per-pixel world maps (RGB-D, the
camera pose relative to the base, then the base pose), and one arm IK step.
Only the legacy profile carries debug-only ground truth in ``get_state``. The
SAM 3 profile exposes a smaller sensor-only state in start-relative SLAM coordinates.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

# Launched by path with another environment's interpreter, where RPent is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from rpent.components.env.action_spec import box_action_spec  # noqa: E402
from rpent.components.env.facade import BaseEnvFacade  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402


# Queue head detections for memory every DETECT_EVERY steps, in addition to the 10 Hz sensor trace.
DETECT_EVERY = 10
DETECT_MIN_PIXELS = 10
STRUCTURE = {"walls", "floors", "ceilings", "lawn", "roof", "driveway", "paver", "baseboard"}


class _NoPolicy:
    """Actions arrive over RPC; the evaluator only ever resets its policy."""

    def reset(self) -> None:
        pass


def _largest_change(reference: dict, current: dict) -> dict[str, list]:
    """Largest position (m), rotation (rad) and joint change between two digests, each with its object."""
    worst = {"pos_m": [0.0, None], "rot_rad": [0.0, None], "joint": [0.0, None]}
    for name, (position, quaternion, joints) in current.items():
        position0, quaternion0, joints0 = reference[name]
        change = {
            "pos_m": np.linalg.norm(position - position0),
            "rot_rad": 2 * np.arccos(min(1.0, abs(float(quaternion @ quaternion0)))),
            "joint": np.abs(joints - joints0).max(initial=0.0),
        }
        for key, value in change.items():
            if value > worst[key][0]:
                worst[key] = [round(float(value), 4), name]
    return worst


def _plain(value: Any) -> Any:
    """Convert tensors and NumPy values into JSON types for result files."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def arm_step(jacobian, dpos, turn, q, lower, upper) -> np.ndarray:
    """Joint targets for one servo step, all in the base frame: the arm's 6 x n Jacobian (position rows
    first), a position step ``dpos`` (m), a rotation vector ``turn`` (rad), the joint values and limits.
    The position gets a damped-least-squares step and the orientation a step inside its null space.
    """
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


class BehaviorEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """One BEHAVIOR task instance at a time, stepped with native 23-D R1Pro actions.

    Mixes in :class:`MainThreadServeMixin` because Isaac Sim must be driven
    from a single thread.
    """

    def __init__(
        self,
        *,
        task_name: str,
        instance_index: int,
        mode: str,
        max_steps: int | None,
        env_wrapper: str,
        output_dir: str,
    ) -> None:
        import torch as th
        from omegaconf import OmegaConf

        from omnigibson.eval.evaluator import BatchedEvaluator, resolve_instance_ids
        from omnigibson.eval.utils.eval_utils import (
            DEFAULT_EVAL_SEED,
            EVAL_TIMEOUT_MULTIPLIER,
            seed_everything,
        )
        from omnigibson.macros import gm

        gm.HEADLESS = True
        gm.RENDER_VIEWER_CAMERA = False
        seed_everything(DEFAULT_EVAL_SEED)

        class Evaluator(BatchedEvaluator):
            def load_policy(self) -> _NoPolicy:
                return _NoPolicy()

        self._th = th
        self._meta = {
            "task_name": task_name,
            "instance_index": instance_index,
            "mode": mode,
        }
        # _meta stays what the server was started with (clients check it on connect);
        # reset(instance_index) moves these two to another instance of the same task.
        self._instance_index = instance_index
        self._instance_id = resolve_instance_ids(
            task_name, [instance_index], mode=mode
        )[0]
        self._video_dir = os.path.join(output_dir, "videos")
        self._sim_dir = Path(output_dir)
        self._slam_enabled = os.environ.get("HV_NAV") == "slam"
        self._nav2 = None
        if os.environ.get("HV_NAV2") == "1":
            from components.sim.behavior.nav2_link import Link

            self._nav2 = Link(os.environ["HV_NAV2_ADDRESS"])
        self._ticks = 0  # steps since start-up: Nav2's clock never runs back, also across episodes
        self._sam3_address = os.environ.get("HV_SAM3_SOCKET")
        sam3_wrapper = env_wrapper.endswith(".SlamSam3Wrapper")
        if os.environ.get("HV_UNIFIED_AGENT") == "1" and not sam3_wrapper:
            raise ValueError("Unified exploration requires the SAM 3 RGB-D profile")
        if sam3_wrapper != bool(self._sam3_address) or (sam3_wrapper and not self._slam_enabled):
            raise ValueError("SAM 3 requires HV_SAM3_SOCKET, SlamSam3Wrapper and HV_NAV=slam together")
        self._torso = os.environ.get("HV_TORSO_POSTURE") == "1"
        self._torso_log = self._torso or os.environ.get("HV_TORSO_TRACE") == "1"
        os.makedirs(self._video_dir, exist_ok=True)
        # A separate recording for paired, offline comparisons. The online map keeps its 3 Hz cadence.
        self._trace_dir = Path(output_dir) / "trace" if os.environ.get("HV_SCENE_TRACE") == "1" else None
        if sam3_wrapper and not self._trace_dir:
            raise ValueError("SAM 3 scene evidence requires HV_SCENE_TRACE=1")
        if self._trace_dir:
            self._trace_dir.mkdir(exist_ok=False)
        # Same configuration as omnigibson.eval.eval, with one logical environment.
        self._ev = Evaluator(
            OmegaConf.create(
                {
                    "env_wrapper": {"_target_": env_wrapper},
                    "policy_name": "rpent",
                    "model": None,
                    "headless": True,
                    "partial_scene_load": True,
                    "max_steps": max_steps,
                    "write_video": True,
                    "mode": mode,
                    "seed": DEFAULT_EVAL_SEED,
                    "num_envs": 1,
                    "task": {"name": task_name},
                    "robot": None,
                }
            )
        )
        self._max_steps = max_steps or int(
            self._ev.human_stats["length"] * EVAL_TIMEOUT_MULTIPLIER
        )
        self._slot = self._ev.instance_eval_states[0]
        # Memory layer 2: instance-ID segmentation on the head camera only, added after creation like the
        # official replay (joylo/scripts/replay_data.py); the wrist cameras keep their modalities.
        from hydra.utils import get_class

        head_modalities = getattr(get_class(env_wrapper), "HEAD_MODALITIES", ())
        if head_modalities:
            sensor = self._slot.env_accessor.robot.sensors[self._camera_key("head").split("::", 1)[1]]
            for modality in head_modalities:
                sensor.add_modality(modality)
            self._ev.env.load_observation_space()
        self._seg_objects: dict[str, Any] = {}  # segmented prim path -> its scene object (None if not one)
        # The whole scene as the simulator first built it: the official loader only rewrites the robot
        # and the task-relevant objects, so reset() puts everything else back to this first.
        self._scene0 = copy.deepcopy(
            self._slot.env_accessor.scene.dump_state(serialized=False)
        )
        self._start_ref: dict | None = None  # non-task objects at the first episode's start
        self._start_check: dict = {}
        self._rollout = 0
        self._start_pose: list[float] | None = None
        self._arm_joints: dict[str, tuple] = {}  # arm -> (joint indices, lower, upper)
        self._clear_episode()
        super().__init__()

    def _clear_episode(self) -> None:
        self._nav = None
        self._returns = None
        self._grip_trackers = {}
        self._sam3 = None
        self._recorded_step = -1
        self._prompt_version = 0
        self._steps = 0
        self._done: tuple[bool, bool] | None = None
        self._last_action: np.ndarray | None = None
        self._result: dict | None = None
        self._detections: list[dict] = []  # head-camera detections not yet collected by the planner side
        self._nav2_reply: dict | None = None

    def _register_rpc(self) -> None:
        super()._register_rpc()
        for name in (
            "get_state",
            "policy_obs",
            "get_action_layout",
            "get_result",
            "arm_joint_targets",
            "world_map",
            "plan_path",
            "navigation_bev",
            "commit_observation",
            "scene_observation",
            "declare_payload",
            "inspection_plan",
            "pop_detections",
            "detect_now",
            "nav2_leg",
            "nav2_stop",
        ):
            self._rpc[f"env.{name}"] = getattr(self, name)
        self._readonly_methods.update(
            [
                "env.get_state",
                "env.policy_obs",
                "env.get_action_layout",
                "env.arm_joint_targets",
                "env.world_map",
                "env.plan_path",
                "env.navigation_bev",
            ]
        )

    # ---- framework ----
    def get_env_meta(self) -> dict:
        return self._meta

    def get_action_spec(self) -> dict:
        space = self._slot.env_accessor.robot.action_space
        return {
            "r1pro.action": box_action_spec(
                space.low,
                space.high,
                "Native R1Pro action: base velocity (3), torso joint positions (4), "
                "left arm (7), left gripper (1), right arm (7), right gripper (1).",
            )
        }

    def get_action_layout(self) -> dict[str, list[int]]:
        """Indices of each controller's slice of the flat action vector."""
        robot = self._slot.env_accessor.robot
        return {
            name: [int(i) for i in idx]
            for name, idx in robot.controller_action_idx.items()
        }

    def get_task_language(self) -> str:
        return self._meta["task_name"]

    def close(self) -> None:
        import omnigibson as og

        self._ev._set_video_writer(self._slot, None)
        super().close()
        og.shutdown()

    # ---- episode ----
    def reset(self, instance_index: int | None = None) -> dict:
        """Load a task instance (default: the current one) and start a fresh episode with fresh metrics."""
        if instance_index is not None and instance_index != self._instance_index:
            from omnigibson.eval.evaluator import resolve_instance_ids

            self._instance_id = resolve_instance_ids(
                self._meta["task_name"], [instance_index], mode=self._meta["mode"]
            )[0]
            self._instance_index = instance_index
            self._rollout = 0  # videos are named <task>_<instance id>_<rollout>
        # The loader moves the robot to its start pose before its grasp release has completed, so an
        # object still in a gripper is carried there instead of going back to its place. One load
        # leaves the hands empty, so load twice. The loader also snapshots the whole scene as the new
        # initial state, so whatever else the previous episode moved (drawers, furniture) would carry
        # over: put the scene back to its start-of-process state between the two loads.
        accessor = self._slot.env_accessor
        self._ev.load_batch({0: self._instance_id})
        held = [] if self._sam3_address else [o.name for o in accessor.robot._ag_obj_in_hand.values() if o is not None]
        if held:
            raise RuntimeError(
                f"still holding {held} after a load; the next load would misplace it"
            )
        accessor.scene.load_state(self._scene0, serialized=False)
        self._ev.load_batch(
            {0: self._instance_id},
            write_video=True,
            video_path=self._video_dir,
            rollout_id=self._rollout,
        )
        self._rollout += 1
        self._clear_episode()
        if self._nav2 is not None:
            self.nav2_stop()
        if self._slam_enabled:
            from components.sim.behavior.slam_filter import ReturnFilter
            from components.sim.behavior.slam_map import SlamMap
            self._returns = ReturnFilter(accessor.robot.urdf_path)
            if self._sam3_address:
                from components.sim.behavior.sam3_scene import Sam3Scene
                from lioslam import link
                from robots.behavior.scene_vocab import initial_terms

                origin = link.IDENTITY
                terms = initial_terms(self._meta["task_name"])
                self._sam3 = Sam3Scene(self._sam3_address, self._returns, terms, DETECT_MIN_PIXELS)
                if os.getenv("HV_SAM3_REJECT_LOG") == "1":
                    self._sam3.reject_log = self._sim_dir / "sam3_rejected.jsonl"
            else:
                from lioslam.wrapper import pose7

                origin = pose7(*accessor.robot.get_position_orientation())
            self._nav = SlamMap(origin, self._ev.env.slam["frame"])
            self._arm_home = None
            self._body_shape = None, None
            self._grip_trackers = self._returns.trackers
        elif os.getenv("HV_GRIP_TRISTATE") == "1":
            from robots.behavior.gripper import GripTracker

            self._grip_trackers = {s: GripTracker() for s in ("left", "right")}
        self._detections = self._detect(record=self._trace_dir is not None)
        if self._sam3:
            self._start_pose = self._base_pose()
            return self.get_state()
        self._start_pose = self._gt_base_pose()
        digest = self._non_task_digest()
        self._start_ref = self._start_ref or digest
        self._start_check = _largest_change(self._start_ref, digest)
        return {**self.get_state(), "start_check": self._start_check}

    def _non_task_digest(self) -> dict[str, list[np.ndarray]]:
        """Position, quaternion and joint positions of every object the task instance does not place (ground truth)."""
        from omnigibson.utils.bddl_utils import is_system_bddl_inst

        accessor = self._slot.env_accessor
        placed = {
            entity.name
            for instance, entity in accessor.object_scope.items()
            if entity is not None and not is_system_bddl_inst(instance)
        }
        digest = {}
        for obj in accessor.scene.objects:
            if obj.name in placed:
                continue
            position, quaternion = obj.get_position_orientation()
            joints = obj.get_joint_positions() if obj.n_joints else position[:0]
            digest[obj.name] = [
                part.cpu().numpy().astype(np.float64)
                for part in (position, quaternion, joints)
            ]
        return digest

    def _apply(self, action: np.ndarray) -> None:
        robot = self._slot.env_accessor.robot
        if action.shape != (robot.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"action must be {robot.action_dim} finite numbers")
        terminated, truncated, _ = self._ev._apply_actions(
            self._th.from_numpy(action)[None], [0]
        )
        self._ev._write_video(self._slot)
        self._steps += 1
        self._ticks += 1
        self._last_action = action
        if self._torso_log:
            # Sensor-only logging, also available for an unmodified baseline policy.
            with (self._sim_dir / "torso.jsonl").open("a") as stream:
                print(json.dumps(dict(step=self._steps, q=self._proprio("trunk_qpos").tolist(),
                                      command=action[3:7].tolist(), grippers=action[[14, 22]].tolist(),
                                      eef_z=[float(self._proprio(f"eef_{arm}_pos")[2]) for arm in ("left", "right")])),
                      file=stream)
        if self._nav is not None:
            env = self._ev.env
            self._returns.observe(self._proprio, action)
            self._nav.update(env.slam, env.scan, self._steps, self._returns, self._proprio)
            if self._nav2 is not None and self._nav2.active:
                self._nav2_reply = self._nav2.call(dict(op="step", **self._nav2_now()))
            if self._sam3:
                if (self._returns.trackers or self._sam3.judge
                        or (os.getenv("HV_PHASE_STATE") == "1" and os.getenv("HV_TASK_ICL"))):
                    self._sam3.record_commands(self._steps, action)
                self._sam3.observe_hands(self._nav.pose)
            with (self._sim_dir / "slam.jsonl").open("a") as stream:
                row = dict(step=self._steps, pose=self._base_pose(), **self._tracking(),
                           tilt=round(self._nav.tilt_deg, 2))
                if not self._sam3:
                    row["gt"] = self._gt_base_pose()
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        elif self._grip_trackers:
            for arm, tracker in self._grip_trackers.items():
                tracker.update(action[14 if arm == "left" else 22], self._proprio(f"gripper_{arm}_qpos").sum())
        online = self._steps % DETECT_EVERY == 0
        record = self._trace_dir is not None and self._steps % 3 == 0
        if online or record:
            detections = self._detect(record=record)
            if online:
                self._detections.extend(detections)
        if bool(terminated[0]) or bool(truncated[0]):
            self._done = (bool(terminated[0]), bool(truncated[0]))

    def step(self, action) -> tuple:
        return self.chunk_step([action])

    def chunk_step(self, actions, return_all_frames: bool = False) -> tuple:
        """Execute actions until the episode ends; images are fetched separately."""
        del return_all_frames
        for action in np.asarray(actions, dtype=np.float32):
            if self._done is not None or self._result is not None:
                break
            self._apply(action)
        state = self.get_state()
        if self._nav2 is not None and self._nav2.active:
            state["nav2"] = self._nav2_reply  # computed from the pose of the last step
        return state, 0.0, state["terminated"], state["truncated"], {}

    def get_result(self) -> dict:
        """End the episode and return the official metrics (q_score, time, distance)."""
        if self._result is None:
            if self._nav is not None:
                from components.sim.behavior.slam_map import RES

                heights = {} if self._nav._heights is None else dict(heights=self._nav._heights)  # 5 cm bits, offline
                np.savez_compressed(self._sim_dir / "occupancy.npz", grid=self._nav.grid, offset=self._nav.offset,
                                    resolution=RES, **heights)
            terminated, truncated = self._done or (False, False)
            result = {
                **self._meta,
                "instance_index": self._instance_index,
                "instance_id": self._instance_id,
                "steps": self._steps,
                "max_steps": self._max_steps,
                "terminated": terminated,
                "truncated": truncated,
                "success": self._slot.env_accessor.success,
                # How far any non-task object was, at this episode's start, from where it stood at
                # the first episode's start in this process: [largest change, object].
                "start_check": self._start_check,
                # SAM 3 uses the same local SLAM coordinates as the graph and occupancy grid.
                "base_pose_start": self._start_pose,
                "base_pose_end": self._base_pose() if self._sam3 else self._gt_base_pose(),
            }
            for metric in self._slot.metrics:
                result.update(metric.aggregate())
            self._ev._set_video_writer(self._slot, None)
            self._result = _plain(result)
        return self._result

    # ---- observations ----
    def _sensor_state(self):
        """Public episode flags, proprioception and start-relative SLAM only."""
        from lioslam import link

        eef, local_eef, widths = {}, {}, {}
        for arm in ("left", "right"):
            local = np.r_[self._proprio(f"eef_{arm}_pos"), self._proprio(f"eef_{arm}_quat")]
            local_eef[arm] = local.tolist()
            eef[arm] = link.compose(self._nav.pose, local).round(4).tolist()
            widths[arm] = float(self._proprio(f"gripper_{arm}_qpos").sum())
        trunk = self._proprio("trunk_qpos")
        hold = self._last_action
        if hold is None:
            hold = np.r_[np.zeros(3), trunk, self._proprio("arm_left_qpos"), 1, self._proprio("arm_right_qpos"), 1]
        hold = hold.astype(np.float32)
        hold[:3] = 0
        terminated, truncated = self._done or (False, False)
        probe = {}
        if self._nav.body:
            centers, radii = self._returns.body(self._proprio)
            # Sensor-only attitude and extent for the planner's stop rule and the Agent's posture choice.
            probe["body"] = dict(tilt_deg=round(self._nav.tilt_deg, 2),
                                 reach_m=round(float((np.linalg.norm(centers[:, :2], axis=1) + radii).max()), 3))
            if self._arm_home is None:
                # The episode's first arm angles: the compact pose every demonstration starts from.
                self._arm_home = np.r_[self._proprio("arm_left_qpos"), self._proprio("arm_right_qpos")].tolist()
            probe["arm_home"] = self._arm_home
        if (self._nav.body or os.getenv("HV_HANDOFF_PROBE") == "arm"
                or (os.getenv("HV_TASK_ICL") and os.getenv("HV_ARM_HANDOFF") == "1")):
            probe["arm_qpos"] = np.r_[self._proprio("arm_left_qpos"), self._proprio("arm_right_qpos")].tolist()
            probe["arm_limits"] = [self._returns.arm_limits[f"{side}_arm_link{i}"][1:]
                                   for side in ("left", "right") for i in range(1, 8)]
        if os.getenv("HV_HANDOFF_PROBE") == "carry":
            probe["carry"] = self._returns.carry_view(self._nav, self._proprio)
        panel = self._returns.trackers or (os.getenv("HV_PHASE_STATE") == "1" and os.getenv("HV_TASK_ICL"))
        hands = self._sam3.hand_state(widths, self._steps) if panel else self._sam3.hand_state(widths)
        return dict(
            step=self._steps, max_steps=self._max_steps, finished=self._done is not None or self._result is not None,
            success=bool(terminated and self._slot.env_accessor.success), terminated=terminated, truncated=truncated,
            base_pose=self._base_pose(), slam=self._tracking(), eef_pose=eef, gripper_width=widths,
            eef_in_base=local_eef, base_frame=np.asarray(self._nav.pose).tolist(), hands=hands,
            hold_action=hold, trunk_qpos=trunk.tolist(), perception="sam3", **probe,
        )

    def get_state(self) -> dict:
        """Robot and episode state. Only legacy profiles include simulator diagnostics."""
        if self._sam3_address:
            if self._sam3 is None:
                raise RuntimeError("Reset the SAM 3 environment before requesting observations")
            return self._sensor_state()
        from omnigibson.metrics import TaskMetric
        from omnigibson.metrics.task_metric import compute_q_score
        from omnigibson.utils.bddl_utils import is_system_bddl_inst

        accessor = self._slot.env_accessor
        robot, scene = accessor.robot, accessor.scene

        def room(position) -> str | None:
            try:
                return scene.seg_map.get_room_instance_by_point(position[:2])
            except Exception:
                return None

        position, quaternion = robot.get_position_orientation()
        joints = robot.get_joint_positions().cpu().numpy()
        width, held, eef = {}, {}, {}
        for arm in robot.arm_names:
            if self._nav is not None:
                from lioslam import link

                local = np.r_[self._proprio(f"eef_{arm}_pos"), self._proprio(f"eef_{arm}_quat")]
                eef[arm] = link.compose(self._nav.pose, local).round(4).tolist()
            else:
                eef[arm] = [
                    round(float(v), 4)
                    for part in robot.eef_links[arm].get_position_orientation()
                    for v in part
                ]  # world x, y, z, then quaternion xyzw
            width[arm] = round(
                float(joints[np.asarray(robot.gripper_control_idx[arm])].sum()), 4
            )
            grasped = robot._ag_obj_in_hand[arm]  # assisted-grasp ground truth
            held[arm] = grasped.name if grasped is not None else None

        objects = {}
        for instance, entity in accessor.object_scope.items():
            if (
                instance.startswith("agent.")
                or is_system_bddl_inst(instance)
                or entity is None
            ):
                continue
            where = entity.get_position_orientation()[0]
            objects[instance] = {
                "name": entity.name,
                "position": [round(float(v), 3) for v in where],
                "room": room(where),
            }

        options = [
            [bool(x) for x in option]
            for option in accessor.get_goal_option_satisfaction()
        ]
        initial = next(
            metric for metric in self._slot.metrics if isinstance(metric, TaskMetric)
        ).initial_predicate_states
        success = bool(accessor.success)
        best = max(options, key=sum, default=[])
        terminated, truncated = self._done or (False, False)

        if self._last_action is not None:
            hold = self._last_action.copy()
        else:
            # Before the first action: stay at the reset joint positions, grippers open.
            hold = np.zeros(robot.action_dim, dtype=np.float32)
            for name, idx in robot.controller_action_idx.items():
                if len(idx) == 0 or name == "base":
                    continue
                if name.startswith("gripper"):
                    hold[np.asarray(idx)] = 1.0
                else:
                    hold[np.asarray(idx)] = joints[
                        np.asarray(robot.controller_joint_idx[name])
                    ]
        hold[np.asarray(robot.controller_action_idx["base"])] = 0.0

        extra = {}
        if self._grip_trackers:
            from robots.behavior.phase_state import evidence

            extra["grip_panel"] = {
                arm: dict(evidence=evidence(t.command, width[arm], t.age, tracker=t))
                for arm, t in self._grip_trackers.items()
            }

        return {
            **extra,
            "step": self._steps,
            "max_steps": self._max_steps,
            "terminated": terminated,
            "truncated": truncated,
            "finished": self._done is not None or self._result is not None,
            "success": success,
            "q_score": float(compute_q_score(success, options, initial)),
            "goal_satisfied": int(sum(best)),
            "goal_total": len(best),
            "base_pose": self._base_pose(),
            **({"slam": self._tracking()} if self._nav is not None else {}),
            "eef_pose": eef,
            "gripper_width": width,
            "hold_action": hold,
            **({"trunk_qpos": self._proprio("trunk_qpos").tolist()} if self._torso else {}),
            # Ground truth for debug drivers and checks; the planner's tools read none of what follows.
            "gt_base_pose": [round(float(v), 4) for v in (*position, *quaternion)],
            "room": room(position),
            "held": held,
            "objects": objects,
        }

    def _tracking(self):
        return dict(frame=self._nav.frame, tracking=self._nav.tracking, scan_step=self._nav.last)

    def _base_pose(self):
        if self._nav is None:
            return self._gt_base_pose()
        from components.sim.behavior.slam_map import planar

        return planar(self._nav.pose)

    def _base_transform(self):
        if self._nav is not None:
            return self._nav.pose[:3], self._nav.pose[3:]
        return tuple(np.asarray(_plain(v), dtype=float)
                     for v in self._slot.env_accessor.robot.get_position_orientation())

    def _gt_base_pose(self) -> list[float]:
        """Ground-truth base x, y, yaw in the world."""
        (x, y, _), (qx, qy, qz, qw) = (
            [float(v) for v in part]
            for part in self._slot.env_accessor.robot.get_position_orientation()
        )
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return [round(x, 4), round(y, 4), round(float(yaw), 4)]

    def _proprio(self, name: str) -> np.ndarray:
        """One entry of the official proprioception vector, the robot state a policy is given."""
        from omnigibson.eval.utils.eval_utils import PROPRIOCEPTION_INDICES

        robot = self._slot.env_accessor.robot
        proprio = self._slot.obs[f"{robot.name}::proprio"].detach().cpu().numpy()
        return proprio.reshape(-1)[PROPRIOCEPTION_INDICES["R1Pro"][name]].astype(np.float64)

    def arm_joint_targets(self, arm: str, dpos, hold_quat, in_base: bool = False) -> list[float]:
        """Joint position targets for one servo step of an arm.

        Moves the end effector by ``dpos`` (world, m) and turns it back toward the world
        orientation ``hold_quat`` (xyzw) as far as that costs no position. Both are turned
        into the robot's base frame, where the step is solved: a damped-least-squares step
        on the position rows of the arm's Jacobian (read the way OmniGibson's IK controller
        reads it), plus an orientation step inside the null space of that position task.
        Solving the six rows together stalled 1-2 cm short whenever position and orientation
        pulled against each other (a joint on its limit, a hand hanging straight down). A
        joint sitting on a limit that the step pushes against is left out of the solve.
        """
        from scipy.spatial.transform import Rotation

        from omnigibson.utils.usd_utils import ControllableObjectViewAPI as View
        from robots.behavior.gripper import TURN_STEP_RAD

        robot = self._slot.env_accessor.robot  # num_envs = 1: row 0 of its view
        path = robot.articulation_root_path
        joints = np.asarray(_plain(robot.get_joint_positions()))
        if arm not in self._arm_joints:  # indices and limits never change
            dof = [int(i) for i in robot.controller_joint_idx[f"arm_{arm}"]]
            self._arm_joints[arm] = (
                dof,
                np.asarray(_plain(robot.joint_lower_limits))[dof],
                np.asarray(_plain(robot.joint_upper_limits))[dof],
            )
        dof, lower, upper = self._arm_joints[arm]
        jacobians = View.get_all_relative_jacobians(path)  # base frame
        # PhysX layout: a fixed-base articulation has no row for its root body; a
        # floating one keeps that row and puts 6 base DOFs before the joints.
        offset = jacobians.shape[-1] - len(joints)
        row = View.get_link_index(path, robot.eef_link_names[arm]) - (offset == 0)
        jacobian = np.asarray(_plain(jacobians[0, row]))[:, [i + offset for i in dof]]

        # in_base (HV_BASE_FRAME=1): the step and the orientation already are in the base frame.
        to_base = Rotation.identity() if in_base else Rotation.from_quat(self._base_transform()[1]).inv()
        dpos = to_base.apply(np.asarray(dpos, dtype=np.float64))
        turn = (
            to_base
            * Rotation.from_quat(hold_quat)
            * Rotation.from_quat(self._proprio(f"eef_{arm}_quat")).inv()
        ).as_rotvec()
        turn = np.clip(turn, -TURN_STEP_RAD, TURN_STEP_RAD)  # rad per step
        return arm_step(jacobian, dpos, turn, joints[dof], lower, upper).tolist()

    def _intrinsics(self, camera_name: str, size: int) -> np.ndarray:
        """The official intrinsics of the challenge cameras (given for head 720x720 and wrists 480x480),
        scaled to a ``size`` x ``size`` render of the same camera. The simulator's own value is the same
        numbers but comes from an annotator that can still be empty on first use."""
        from omnigibson.eval.utils.eval_utils import CAMERA_INTRINSICS

        k = CAMERA_INTRINSICS["R1Pro"][camera_name].astype(np.float64)
        k[:2] *= size / (2 * k[1, 2])
        return k

    def _camera_in_base(self, camera_name):
        if self._sam3:
            if camera_name != "head":
                return self._returns.wrist_pose(camera_name.removesuffix("_wrist"), self._proprio)
            from robots.behavior.torso import head

            position, rotation = head(self._proprio("trunk_qpos"))
            return np.r_[position, rotation.as_quat()]
        robot = self._slot.env_accessor.robot
        at = 7 * list(self._ev.robot_camera_names).index(camera_name)
        return self._slot.obs[f"{robot.name}::cam_rel_poses"].detach().cpu().numpy().reshape(-1)[at : at + 7]

    def world_map(self, camera_name: str) -> np.ndarray:
        """World xyz of every pixel of a camera's latest depth frame: (H, W, 3), row 0 = image top, zeros where depth is invalid.

        SAM 3 uses depth, calibrated intrinsics, forward kinematics and the local SLAM estimate.
        """
        from scipy.spatial.transform import Rotation

        depth = self._depth(camera_name).squeeze().astype(np.float64)
        if depth.ndim != 2 or depth.shape[0] != depth.shape[1]:
            raise RuntimeError(f"{camera_name} depth is {depth.shape}; the intrinsics are for a square image")
        valid = np.isfinite(depth) & (depth > 0)
        depth = np.where(valid, depth, 0.0)
        k = self._intrinsics(camera_name, depth.shape[0])
        pose = self._camera_in_base(camera_name)
        rows, cols = np.indices(depth.shape)
        # USD camera frame: +x right, +y up, looking down -z; depth_linear is the distance along the view axis.
        points = np.stack(
            [
                (cols - k[0, 2]) / k[0, 0] * depth,
                -(rows - k[1, 2]) / k[1, 1] * depth,
                -depth,
            ],
            axis=-1,
        )
        points = Rotation.from_quat(pose[3:].astype(np.float64)).apply(
            points.reshape(-1, 3)
        ).reshape(points.shape) + pose[:3].astype(np.float64)
        base_pos, base_quat = self._base_transform()
        points = Rotation.from_quat(base_quat).apply(points.reshape(-1, 3)).reshape(points.shape) + base_pos
        points[~valid] = 0.0
        return points.astype(np.float32)

    # ---- memory layer 2: head-camera detections ----
    def _detect_sam3(self):
        from lioslam import link
        from PIL import Image

        obs = self._slot.obs
        if any("::seg_" in key for key in obs):
            raise RuntimeError("SAM 3 mode requires RGB-D cameras without simulator segmentation")
        if self._recorded_step == self._steps:
            return self._scene_view["detections"]
        rgb = obs[f"{self._camera_key('head')}::rgb"].detach().cpu().numpy()[..., :3]
        camera = link.compose(self._nav.pose, self._camera_in_base("head"))
        xyz = self.world_map("head")
        detections, masks = self._sam3.detect(
            self._steps, rgb, xyz, camera, self._intrinsics("head", len(rgb)), self._nav, self._proprio,
        )
        stem = f"r{self._rollout:03d}_s{self._steps:05d}"
        if not self._steps and self._prompt_version:
            stem += f"_v{self._prompt_version}"
        path = self._sim_dir / "frames" / f"{stem}.jpg"
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(self.render_camera("head")).save(path, quality=95)
        data = self._trace_dir / f"{stem}.npz"
        stack = np.asarray(masks, dtype=bool).reshape(-1, *xyz.shape[:2])
        np.savez_compressed(data, depth=self._depth("head").squeeze(), masks=np.packbits(stack, axis=-1))
        for d in detections:
            d.update(mask_file=str(data.relative_to(self._sim_dir)))
        self._scene_view = dict(step=self._steps, camera=camera.round(6).tolist(), detections=detections)
        frame = dict(**self._scene_view, source="sam3", image=str(path), base=self._base_pose(),
                     terms=self._sam3.terms, templates={a: t.source for a, t in self._sam3.templates.items()},
                     attached=sorted(self._returns.grasps), unconfirmed_since=dict(self._sam3.unconfirmed))
        with (self._trace_dir / f"r{self._rollout:03d}.jsonl").open("a") as stream:
            stream.write(json.dumps(frame, allow_nan=False) + "\n")
        self._recorded_step = self._steps
        return detections

    def _detect(self, *, record: bool = False) -> list[dict]:
        """Dispatch before accessing any legacy instance identifiers."""
        if self._sam3_address:
            if self._sam3 is None:
                raise RuntimeError("Reset the SAM 3 environment before requesting detections")
            return self._detect_sam3()
        from omnigibson.sensors.vision_sensor import VisionSensor
        from PIL import Image

        key = self._camera_key("head")
        obs = self._slot.obs
        if f"{key}::seg_instance_id" not in obs:
            if record:
                raise RuntimeError("HV_SCENE_TRACE requires RGBDSeg224Wrapper on the simulator")
            return []
        seg = np.squeeze(obs[f"{key}::seg_instance_id"].detach().cpu().numpy())
        points = self.world_map("head")
        valid = np.abs(points).sum(axis=-1) > 1e-6
        accessor = self._slot.env_accessor
        mapping = self._nav is not None and self._nav.tracking
        robot_prefix = accessor.robot.prim_path + "/" if mapping else None
        robot_ids = set()
        groups: dict[str, tuple[Any, list[int]]] = {}  # ids are per visual mesh: gather each object's meshes
        for instance in np.unique(seg):
            path = VisionSensor.INSTANCE_ID_REGISTRY.get(int(instance), "")
            obj = self._seg_object(path)
            if obj is accessor.robot or (mapping and path.startswith(robot_prefix)):
                robot_ids.add(int(instance))
                continue
            if obj is None or obj.category in STRUCTURE:
                continue
            groups.setdefault(obj.name, (obj, []))[1].append(int(instance))
        out = []
        segments = []
        for obj, ids in groups.values():
            mask = np.isin(seg, ids)
            inside = points[mask & valid]
            if len(inside) < DETECT_MIN_PIXELS:
                continue
            if mapping:
                segments.append((ids, inside))
            rows, cols = np.nonzero(mask)
            out.append(
                {
                    "step": self._steps,
                    "name": obj.name,
                    "category": obj.category,
                    "fixed": bool(obj.fixed_base),
                    "pixels": int(len(inside)),
                    "px_box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
                    "center": np.median(inside, axis=0).round(3).tolist(),
                    "lo": np.percentile(inside, 5, axis=0).round(3).tolist(),
                    "hi": np.percentile(inside, 95, axis=0).round(3).tolist(),
                }
            )
        if mapping:
            # Keep full detections and unmodified traces for perception and evaluation.
            omit = robot_ids | self._returns.camera(segments, self._nav.pose)
            keep = ~np.isin(seg[::3, ::3], list(omit))
            self._nav.obstacles(points[::3, ::3][keep])
        if out or record:
            frame_dir = Path(self._video_dir).parent / "frames"
            frame_dir.mkdir(exist_ok=True)
            path = frame_dir / f"r{self._rollout:03d}_s{self._steps:05d}.jpg"
            Image.fromarray(self.render_camera("head")).save(path, quality=85)
            for det in out:
                det["frame"] = str(path)
            if record:
                self._record_view(key, path, seg, out)
        return out

    def _record_view(self, key, path, seg, detections) -> None:
        """One 10 Hz head view. Instance names, masks and room labels are reserved for scoring."""
        from scipy.spatial.transform import Rotation

        obs, accessor = self._slot.obs, self._slot.env_accessor
        robot = accessor.robot
        base, quat = self._base_transform()
        at = 7 * list(self._ev.robot_camera_names).index("head")
        rel = obs[f"{robot.name}::cam_rel_poses"].detach().cpu().numpy().reshape(-1)[at : at + 7]
        rot = Rotation.from_quat(quat)
        camera = np.r_[base + rot.apply(rel[:3]), (rot * Rotation.from_quat(rel[3:])).as_quat()]
        rooms = {}
        for det in detections:
            try:
                rooms[det["name"]] = accessor.scene.seg_map.get_room_instance_by_point(
                    self._th.tensor(det["center"][:2])
                )
            except (ValueError, IndexError, KeyError):
                rooms[det["name"]] = None
        depth = obs[f"{key}::depth_linear"].detach().cpu().numpy().squeeze()
        np.savez_compressed(self._trace_dir / f"{path.stem}.npz", depth=depth, seg=seg)
        frame = dict(step=self._steps, image=str(path), base=self._base_pose(), camera=camera.round(5).tolist(),
                     detections=detections, rooms=rooms)
        with (self._trace_dir / f"r{self._rollout:03d}.jsonl").open("a") as stream:
            stream.write(json.dumps(frame, allow_nan=False) + "\n")
        self._recorded_step = self._steps
        self._scene_view = dict(step=self._steps, camera=frame["camera"], detections=[
            {k: det[k] for k in ("category", "px_box", "center", "pixels")} for det in detections
        ])

    def _point_observation(self, point):
        """Extend a frame without running the map or advancing attachment evidence a second time."""
        if not self._sam3:
            raise ValueError("Point prompts require SAM 3")
        existing = self._scene_view["detections"]
        if any(d.get("point") == point for d in existing):
            return
        rgb = self._slot.obs[f"{self._camera_key('head')}::rgb"].detach().cpu().numpy()[..., :3]
        detections, masks = self._sam3.detect(
            self._steps, rgb, self.world_map("head"), np.array(self._scene_view["camera"]),
            self._intrinsics("head", len(rgb)), self._nav, self._proprio, point=point,
        )
        if not detections:
            return self._sam3.far
        stem = f"r{self._rollout:03d}_s{self._steps:05d}_v{self._prompt_version}_p{len(existing)}"
        data = self._trace_dir / f"{stem}.npz"
        np.savez_compressed(data, depth=self._depth("head").squeeze(), masks=np.packbits(masks, axis=-1))
        for d in detections:
            d.update(mask_file=str(data.relative_to(self._sim_dir)), point=point)
        with (self._trace_dir / f"r{self._rollout:03d}_points.jsonl").open("a") as stream:
            stream.write(json.dumps(detections, allow_nan=False) + "\n")
        existing.extend(detections)

    def declare_payload(self, arm, state):
        if not self._sam3:
            raise ValueError("Payload declarations require SAM 3")
        self._sam3.declare(arm, state, self._steps, self._nav.pose)
        observation = self._sensor_state()
        with (self._sim_dir / "payload.jsonl").open("a") as stream:
            print(json.dumps(dict(step=self._steps, arm=arm, state=state, hands=observation["hands"])), file=stream)
        return observation

    def inspection_plan(self):
        from components.sim.behavior.inspection import inspection_plan

        if not self._sam3:
            raise ValueError("Hand inspection requires SAM 3")
        self._sam3.prepare_inspection(self._steps, self._nav.pose)
        return inspection_plan(self._returns, self._proprio, self._sam3.seeking)

    def scene_observation(self, terms=None, point=None) -> dict:
        """Return only the current anonymous detections and head pose, including between scan ticks."""
        if terms is not None and self._sam3 and terms != self._sam3.terms:
            if self._steps or any(not t.strip() or t.startswith("@") for t in terms):
                raise ValueError("Set SAM 3 text prompts at step zero using non-reserved nouns")
            self._sam3.terms = list(terms)
            self._prompt_version += 1
            self._recorded_step = -1
        self.commit_observation()
        far = self._point_observation(point) if point is not None else None
        if self._sam3:
            self._sam3.review(self._steps)
        # A copy, so the far candidate never enters the scene view that trace frames reuse.
        return dict(self._scene_view, far_candidate=far) if far else self._scene_view

    def commit_observation(self) -> int:
        """Flush an exact action endpoint even between regular 10 Hz samples, including termination."""
        if self._trace_dir is None:
            raise RuntimeError("A live memory worker requires HV_SCENE_TRACE")
        if self._recorded_step != self._steps:
            self._detect(record=True)
        # At reset the queue and the SAM 3 view share a list. Keep step-zero observations intact.
        self._detections = []
        return self._recorded_step

    def navigation_bev(self) -> dict:
        """Only the sensor map is exposed, never a scene traversability map."""
        if self._nav is None:
            raise RuntimeError("BEV requires SLAM")
        return dict(self._nav.bev(), step=self._steps)

    def _seg_object(self, path: str):
        """The scene object whose prim a segmented mesh path is under, e.g. '/World/scene_0/breakfast_table'
        for '/World/scene_0/breakfast_table/base_link/visuals'; None for background and particles."""
        if path not in self._seg_objects:
            registry = self._slot.env_accessor.scene.object_registry
            obj, prefix = None, path
            while obj is None and prefix.count("/") > 2:
                obj = registry("prim_path", prefix)
                prefix = prefix.rsplit("/", 1)[0]
            self._seg_objects[path] = obj
        return self._seg_objects[path]

    def pop_detections(self) -> list[dict]:
        """Detections since the last call (sampled during every step), then forget them."""
        out, self._detections = self._detections, []
        return out

    def detect_now(self) -> list[dict]:
        """Detections in the current head frame (also queued for ``pop_detections``)."""
        out = self._detect()
        self._detections.extend(out)
        return out

    def plan_path(self, xy, tol=0.8, yaw=None, body=True, known=None) -> list[list[float]]:
        """Waypoints (about 0.2 m apart) from the base toward a world (x, y): A* over the scene's ground-truth
        traversability map (walls and scene furniture, no task objects) eroded by the robot footprint. Both
        ends move to the nearest traversable cell. Empty when there is no path. Temporary stand-in for memory
        layer 1 while layers 2 and 3 are developed (user 2026-12-13; first written in 5396d9284)."""
        if self._slam_enabled:
            if self._nav is None:
                raise RuntimeError("SLAM was not initialized")
            if self._nav.body and body:
                return self._nav.body_path(np.asarray(xy[:2], dtype=float), float(tol), self._shape(), yaw, known)
            return self._nav.path(np.asarray(xy[:2], dtype=float), float(tol), known)
        from omnigibson.utils.motion_planning_utils import astar

        th = self._th
        accessor = self._slot.env_accessor
        robot, trav = accessor.robot, accessor.scene.trav_map
        free = trav._erode_trav_map(th.clone(trav.floor_map[0]), robot=robot)
        cells = th.nonzero(free)

        def nearest_free(world_xy) -> tuple[int, int]:
            at = trav.world_to_map(th.as_tensor(world_xy, dtype=th.float32))
            return tuple(cells[(cells - at).abs().sum(1).argmin()].tolist())

        path = astar(free, nearest_free(robot.get_position_orientation()[0][:2]), nearest_free(list(xy)[:2]))
        if path is None:
            return []
        return trav.map_to_world(path)[:: trav.waypoint_interval].tolist()

    def _shape(self):
        from components.sim.behavior.slam_map import body_shape

        # Arms hold their targets while driving. Rebuild the shape only when the posture changes.
        centers, radii = self._returns.body(self._proprio, self._nav.bold)
        key = np.round(centers, 2).tobytes()
        if key != self._body_shape[0]:
            self._body_shape = key, body_shape(centers, radii, self._nav.bold)
        return self._body_shape[1]

    def _nav2_now(self) -> dict:
        """This step for Nav2: its time, the SLAM pose and the measured base velocity (wheel odometry)."""
        from components.sim.behavior.nav2_link import DT, T0

        return dict(t=T0 + self._ticks * DT, pose=self._base_pose(), velocity=self._proprio("base_qvel").tolist())

    def nav2_leg(self, leg, known=None) -> dict:
        """HV_NAV2: Nav2 follows one constant-heading leg (x, y, yaw rows) of the body route over the free-space
        slice of its heading. Returns Nav2's first command, computed from the current pose."""
        from components.sim.behavior.nav2_link import leg_grid
        from components.sim.behavior.slam_map import RES

        origin, free = leg_grid(self._nav, self._shape(), leg, known)
        self._nav2_reply = self._nav2.call(dict(op="leg", origin=origin, resolution=RES, path=leg, **self._nav2_now()),
                                           free=free.astype(np.uint8))
        return self._nav2_reply

    def nav2_stop(self) -> None:
        """HV_NAV2: end Nav2's goal. Steps are no longer sent to it."""
        if self._nav2.active:
            self._nav2.call({"op": "stop"})

    def policy_obs(self) -> dict[str, np.ndarray]:
        """What a policy sees: RGB per camera role (head, left_wrist, right_wrist) and proprioception."""
        obs = self._slot.obs
        out = {role: self.render_camera(role) for role in self._ev.robot_camera_names}
        robot = self._slot.env_accessor.robot
        out["proprio"] = obs[f"{robot.name}::proprio"].detach().cpu().numpy()
        return out

    def _camera_key(self, camera_name: str) -> str:
        names = self._ev.robot_camera_names
        if camera_name not in names:
            raise ValueError(f"unknown camera {camera_name!r}; use one of {sorted(names)}")
        return names[camera_name]

    def _depth(self, camera_name):
        key = self._camera_key(camera_name)
        depth = self._slot.obs[f"{key}::depth_linear"].detach().cpu().numpy()
        if self._sam3 and camera_name == "head":
            from components.sim.behavior.sam3_scene import sample_grid

            return sample_grid(depth, (224, 224))
        return depth

    def render_camera(self, camera_name: str, depth: bool = False):
        """Latest frame of ``head`` / ``left_wrist`` / ``right_wrist`` (RGB, optionally metric depth)."""
        key = self._camera_key(camera_name)
        obs = self._slot.obs
        rgb = np.ascontiguousarray(obs[f"{key}::rgb"].detach().cpu().numpy()[..., :3])
        if self._sam3 and camera_name == "head":
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BOX))
        if not depth:
            return rgb
        return rgb, self._depth(camera_name)

    def get_camera_meta(self, camera_name: str) -> dict:
        """Resolution, intrinsics, and pose relative to the robot base."""
        if self._sam3:
            pose = self._camera_in_base(camera_name)
            return _plain(dict(height=224, width=224, intrinsics=self._intrinsics(camera_name, 224),
                               position_in_base=pose[:3], quaternion_in_base_xyzw=pose[3:]))
        import omnigibson.utils.transform_utils as T

        robot = self._slot.env_accessor.robot
        camera = robot.sensors[self._camera_key(camera_name).split("::")[1]]
        position, quaternion = T.relative_pose_transform(
            *camera.get_position_orientation(), *robot.get_position_orientation()
        )
        return _plain(
            {
                "height": camera.image_height,
                "width": camera.image_width,
                "intrinsics": self._intrinsics(camera_name, camera.image_height),
                "position_in_base": position,
                "quaternion_in_base_xyzw": quaternion,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--instance-index", type=int, default=0)
    parser.add_argument(
        "--mode", choices=("train", "public_test", "hidden_test"), default="public_test"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Episode timeout in steps (default: 1.5x the mean human demonstration).",
    )
    parser.add_argument(
        "--env-wrapper",
        default=os.environ.get(
            "HV_ENV_WRAPPER",
            "components.sim.behavior.slam_wrapper.SlamSam3Wrapper"
            if os.environ.get("HV_SAM3_SOCKET") or os.environ.get("HV_UNIFIED_AGENT") == "1"
            else "components.sim.behavior.wrappers.RGBDSeg224Wrapper"
            if "2" in os.environ.get("HV_MEMORY_LAYERS", "") or os.environ.get("HV_SCENE_TRACE") == "1"
            else "components.sim.behavior.wrappers.RGBD224Wrapper",
        ),
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    facade = BehaviorEnvFacade(
        task_name=args.task_name,
        instance_index=args.instance_index,
        mode=args.mode,
        max_steps=args.max_steps,
        env_wrapper=args.env_wrapper,
        output_dir=args.output_dir,
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
