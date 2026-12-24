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
"""pi0.5 server for BEHAVIOR-1K: a JAX openpi checkpoint behind RPent's VLA RPC.

Runs in the openpi environment that holds the BEHAVIOR-1K training code
(``openpi.configs``, ``openpi.policies.b1k_policy``). Unlike openpi's
``serve_b1k.py``, the prompt comes with each request, so the planner can change
the instruction between skills, and a whole action chunk is returned, so the
caller decides how many steps to execute before replanning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Launched by path with another environment's interpreter, where RPent is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import threading  # noqa: E402

import numpy as np  # noqa: E402

from rpent.components.models.facade import BaseVLAFacade  # noqa: E402


class Pi05B1KFacade(BaseVLAFacade):
    """Stateless ``vla.predict(obs, {"prompt": ...})`` returning ``[horizon, 23]`` actions."""

    def __init__(self, *, config_name: str, checkpoint_dir: str, robot: str) -> None:
        from openpi.configs.robots import ROBOT_REGISTRY
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        config = openpi_config.get_config(config_name)
        self._policy = policy_config.create_trained_policy(config, checkpoint_dir)
        # The HTTP transport serves each request on its own thread and several simulators may share
        # one server: one inference at a time (about 0.1 s), so the policy's RNG state is never raced.
        self._lock = threading.Lock()
        # Policy image slot (image_0..2) -> camera role (head, left_wrist, right_wrist).
        self._cameras = {
            slot: camera.name
            for slot, camera in ROBOT_REGISTRY[robot].observations.items()
        }
        super().__init__(
            model_meta={
                "config": config_name,
                "checkpoint": checkpoint_dir,
                "robot": robot,
                "action_horizon": config.model.action_horizon,
                "cameras": self._cameras,
            }
        )

    def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
        """``obs`` holds one RGB image per camera role and ``proprio``; ``options['prompt']`` the instruction."""
        from openpi_client.image_tools import resize_with_pad

        prompt = (options or {}).get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("options['prompt'] must be a non-empty string")
        request = {
            f"observation/{slot}": resize_with_pad(np.asarray(obs[role]), 224, 224)
            for slot, role in self._cameras.items()
        }
        request["observation/state"] = np.asarray(obs["proprio"], dtype=np.float32)
        request["prompt"] = prompt
        with self._lock:
            actions = self._policy.infer(request)["actions"]
        return np.asarray(actions, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="openpi training config name")
    parser.add_argument("--checkpoint", required=True, help="checkpoint step directory")
    parser.add_argument("--robot", default="b1k/R1Pro")
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    args = parser.parse_args()

    facade = Pi05B1KFacade(
        config_name=args.config, checkpoint_dir=args.checkpoint, robot=args.robot
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
