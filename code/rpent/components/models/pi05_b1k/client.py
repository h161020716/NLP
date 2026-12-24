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
"""Agent-side client of the pi0.5 BEHAVIOR-1K server."""

from __future__ import annotations

from rpent.components.models.client import BaseVLAClient


class Pi05B1KClient(BaseVLAClient):
    """``predict(policy_obs, {"prompt": ...})`` returns a ``[horizon, 23]`` action chunk."""

    # The first request compiles the JAX sampling graph.
    _TIMEOUT_S = {**BaseVLAClient._TIMEOUT_S, "predict": 600.0}
