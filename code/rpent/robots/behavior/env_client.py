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
"""BEHAVIOR-1K env client — thin RPC layer over the env server."""

from __future__ import annotations

import os

import numpy as np

from rpent.components.env.client import BaseEnvClient


class BehaviorEnvClient(BaseEnvClient):
    """``last_obs`` is the env server's state dict, refreshed by every step."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 900.0,  # loading a task instance settles physics and re-renders
        "env.chunk_step": 300.0,
        "env.get_result": 120.0,
    }

    def __init__(self, client, *, expected_meta: dict, reset_on_connect: bool = True):
        # One simulator serves every instance of its task, and its meta keeps the instance
        # it was started with: check the rest of the meta, then load the wanted instance.
        started_with = client.call(
            "env.get_env_meta", timeout_s=self._TIMEOUT_S["default"]
        )
        super().__init__(
            client,
            expected_meta={
                **expected_meta,
                "instance_index": started_with.get("instance_index"),
            },
            reset_on_connect=False,
        )
        if reset_on_connect:
            self.load_instance(expected_meta["instance_index"])

    def load_instance(self, instance_index: int) -> dict:
        """Switch the running server to another instance of its task and start a fresh episode."""
        self.last_obs = self._client.call(
            "env.reset", args=(instance_index,), timeout_s=self._TIMEOUT_S["env.reset"]
        )
        return self.last_obs

    def get_state(self) -> dict:
        self.last_obs = self._client.call(
            "env.get_state", timeout_s=self._TIMEOUT_S["default"]
        )
        return self.last_obs

    def get_action_layout(self) -> dict[str, list[int]]:
        return self._client.call(
            "env.get_action_layout", timeout_s=self._TIMEOUT_S["default"]
        )

    def arm_joint_targets(self, arm: str, dpos, hold_quat, in_base: bool = False) -> np.ndarray:
        """Joint targets that move one arm's end effector by ``dpos`` (world, m) and turn it toward ``hold_quat`` (world xyzw)."""
        return np.asarray(
            self._client.call(
                "env.arm_joint_targets",
                args=(arm, [float(v) for v in dpos], [float(v) for v in hold_quat], bool(in_base)),
                timeout_s=self._TIMEOUT_S["default"],
            ),
            dtype=np.float32,
        )

    def world_map(self, camera_name: str) -> np.ndarray:
        """(H, W, 3) world xyz per pixel of a camera's latest depth frame, pixel-aligned with render_camera()."""
        return self._client.call(
            "env.world_map",
            args=(camera_name,),
            timeout_s=self._TIMEOUT_S["env.render_camera"],
        )

    def plan_path(self, xy: list[float]) -> list[list[float]]:
        """Waypoints over the ground-truth traversability map from the base toward a world (x, y)."""
        return self._client.call("env.plan_path", args=(list(xy),), timeout_s=120.0)

    def slam_path(self, xy: list[float], tol: float, yaw: float | None = None, body: bool = True,
                  known: list | None = None) -> list[list[float]]:
        """Approach waypoints from the scan map, queried only on an active SLAM server.
        With HV_NAV_BODY they are (x, y, yaw) for the measured arms and payload. body=False asks for the base alone.
        known lists [lo, hi] boxes (HV_NAV_KNOWN) the server keeps out of this plan only.
        """
        if "slam" not in self.last_obs:
            raise RuntimeError("SLAM navigation needs an environment with LiDAR tracking")
        args = (list(xy), tol, yaw, body) if os.getenv("HV_NAV_BODY") == "1" else (list(xy), tol)
        if known is not None:
            args = (list(xy), tol, yaw, body, known)
        return self._client.call("env.plan_path", args=args, timeout_s=120.0)

    def nav2_leg(self, leg: list[list[float]], known: list | None = None) -> dict:
        """HV_NAV2: hand one constant-heading leg (x, y, yaw rows) to Nav2. Returns its first command."""
        return self._client.call("env.nav2_leg", args=(leg, known), timeout_s=self._TIMEOUT_S["default"])

    def nav2_stop(self) -> None:
        self._client.call("env.nav2_stop", timeout_s=self._TIMEOUT_S["default"])

    def navigation_bev(self) -> dict:
        return self._client.call("env.navigation_bev", timeout_s=self._TIMEOUT_S["default"])

    def commit_observation(self) -> int:
        return self._client.call("env.commit_observation", timeout_s=self._TIMEOUT_S["default"])

    def scene_observation(self, terms=None, point=None) -> dict:
        args = () if terms is None and point is None else (terms, point)
        return self._client.call("env.scene_observation", args=args, timeout_s=self._TIMEOUT_S["env.render_camera"])

    def declare_payload(self, arm, state) -> dict:
        self.last_obs = self._client.call("env.declare_payload", args=(arm, state), timeout_s=self._TIMEOUT_S["default"])
        return self.last_obs["hands"]

    def inspection_plan(self) -> dict:
        return self._client.call("env.inspection_plan", timeout_s=self._TIMEOUT_S["default"])

    def pop_detections(self) -> list[dict]:
        """Head-camera detections sampled since the last call (memory layer 2)."""
        return self._client.call("env.pop_detections", timeout_s=self._TIMEOUT_S["default"])

    def detect_now(self) -> list[dict]:
        """Detections in the current head frame."""
        return self._client.call("env.detect_now", timeout_s=self._TIMEOUT_S["env.render_camera"])

    def policy_obs(self) -> dict[str, np.ndarray]:
        """RGB and proprioception in the format the pi0.5 server consumes."""
        return self._client.call(
            "env.policy_obs", timeout_s=self._TIMEOUT_S["env.render_camera"]
        )

    def get_result(self) -> dict:
        """End the episode and return the official metrics."""
        return self._client.call(
            "env.get_result", timeout_s=self._TIMEOUT_S["env.get_result"]
        )
