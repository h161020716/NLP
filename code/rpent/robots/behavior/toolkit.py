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
"""BEHAVIOR-1K toolkit: common tools plus the R1Pro primitives.

Follows ``robots/robocasa/toolkit.py``: an evaluation mode (one shot, reset
disabled) and an exploration mode (reset and finish gated by an attempt budget).
"""

from __future__ import annotations

import os
import threading
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.behavior import tools as behavior_tools
from robots.behavior.bev import BEVNavigation
from robots.behavior.memory_tools import AgentSceneTools, CurrentView, MemoryTools
from robots.behavior.scene_graph import ObjectMemory, SceneGraph
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager


class BehaviorToolkit(Toolkit):
    """Toolkit for R1Pro on a BEHAVIOR-1K task instance."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
        scene_dir: Path | str | None = None,
        task_name: str = "",
    ) -> None:
        from robots.behavior.primitives import BehaviorPrimitives, PathPlannedPrimitives, SlamPrimitives

        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported BEHAVIOR toolkit mode: {mode!r}")
        output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(output_dir)
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = max(0, int(attempts_per_session))
        self._state.reset()
        env = runtime_kwargs["env_client"]
        if env.get_state()["step"] or env.last_obs["finished"]:
            # A later exploration session: the previous one used and closed the episode.
            env.reset()
        # HV_NAV=plan (default since 2026-12-13): navigate_to over the ground-truth walkable map, the stand-in for
        # memory layer 1; HV_NAV=straight: RPent's straight line (the runs up to 12/7).
        primitives = {"plan": PathPlannedPrimitives, "slam": SlamPrimitives,
                      "straight": BehaviorPrimitives}[os.environ.get("HV_NAV", "plan")]
        self._primitives = primitives(
            check_cancelled=self.raise_if_cancelled,
            allow_reset=mode == "exploration",
            **runtime_kwargs,
        )
        self._memory_tools = self._make_memory_tools(scene_dir, output_dir / "scene", task_name)
        self._live = isinstance(self._memory_tools, AgentSceneTools)
        self._sync_error = None
        self._live_lock = threading.Lock()
        self._bev = None
        self._detector_only = self._memory_tools is None and os.environ.get("HV_ENV_WRAPPER", "").endswith("RGBDSeg224Wrapper")
        # The first pi0.5 inference compiles for about 4 minutes; done inside a tool call it outlasts Codex's 300 s tool timeout.
        self._primitives.vla.predict(
            env.policy_obs(), {"prompt": self._primitives.instruction}
        )
        if self._memory_tools is not None:
            self._memory_tools.sync()
        self._publish_step(
            behavior_tools.dump_state(self._primitives, self._state, log=None)
        )
        if self._live:
            self._memory_tools.read_graph(action="initial")
        self._opening_result = None
        if os.environ.get("HV_INITIAL_SCAN") == "1":
            if mode != "exploration" or not isinstance(self._primitives, SlamPrimitives) or not self._live:
                raise ValueError("The initial scan requires single-episode SLAM exploration with a live graph")
            self._bev = BEVNavigation(self._primitives, self._memory_tools)
            self.add_tools(iter_tools(self._bev))
            self._opening_result = self._scan_before_planning()
        self.add_tools(iter_tools(self._primitives))
        if self._detector_only:
            self.add_tools(iter_tools(CurrentView(env)))
        if self._memory_tools is not None:
            self.add_tools(iter_tools(self._memory_tools))
            if self._memory_tools.objects is not None:
                for name in ("pi05_skill", "pi05_arm"):
                    inner = getattr(self._primitives, name)
                    self.add_tool(inner.with_handler(partial(self._memory_tools.recorded, inner)), replace=True)
        for definition in iter_tools(behavior_tools):
            handler = (
                definition
                if definition.name == "finish"
                else partial(definition, state=self._state)
            )
            if definition.name == "view_env_state" and self._opening_result is not None:
                handler = self._view_with_scan
            self.add_tool(
                definition.with_handler(handler), replace=definition.name == "finish"
            )
        if mode == "exploration":
            self.add_tool(
                self._primitives.reset.with_handler(self._reset_episode), replace=True
            )
            self.add_tool(
                behavior_tools.finish.with_handler(
                    partial(self._guarded_finish, behavior_tools.finish)
                ),
                replace=True,
            )

    def _scan_before_planning(self) -> ToolResult:
        views = []
        for view in self._primitives.opening_scan():
            self._memory_tools.sync()
            log = {"command": {"action": "initial_scan", "sector": view["sector"]}, "result": view}
            record = behavior_tools.dump_state(self._primitives, self._state, log=log)
            graph = self._memory_tools.read_graph(action="initial_scan", sector=view["sector"])
            self._publish_step(record)
            views.append(dict(step=record.step_idx, sim_step=view["step"], base_pose=record.state["base_pose"],
                              swept_deg=view["swept_deg"]))

        result = behavior_tools.view_env_state(state=self._state)
        # The latest observation already contains the final head frame and both wrists.
        result.images[:0] = [self._state.load_bytes("head.png", step=v["step"]) for v in views[:-1]]
        result.data["images"][:1] = [dict(camera="head", artifact="head.png", step=v["step"]) for v in views]
        result.data["opening_views"] = views
        result.data["opening_memory"] = graph
        bev = self._bev.observe(graph)
        result.images.extend(bev.images)
        result.data["images"].append(dict(camera="bev", step=record.step_idx))
        result.data["bev"] = bev.data
        return result

    def _view_with_scan(self, step: int | None = None) -> ToolResult:
        if self._opening_result is not None and step is None:
            result, self._opening_result = self._opening_result, None
            return result
        return behavior_tools.view_env_state(step, state=self._state)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        if not self._live:
            return super().execute_tool(name, input_dict)
        # Serialize admission too, so an already queued action cannot bypass a failed sync.
        with self._live_lock:
            if self._sync_error:
                return ToolResult(data={"error": self._sync_error})
            if self._opening_result is not None and (name != "view_env_state" or input_dict.get("step") is not None):
                return ToolResult(data={"error": "First call view_env_state() without a step to inspect the six views."})
            if self._bev and not self._bev.started and name in ("move_base", "navigate_to", "navigate_to_node", "pi05_skill"):
                return ToolResult(data={"error": "Select the first destination with navigate_bev on the opening map."})
            return super().execute_tool(name, input_dict)

    def _make_memory_tools(self, scene_dir, run_dir: Path, task_name: str) -> MemoryTools | None:
        """Memory layers 2 and 3 per HV_MEMORY_LAYERS ('23' default, '2', or '' for none). The task's memory
        is read from ``scene_dir``; exploration writes the furniture layout and the pi0.5 records back there,
        evaluation only into this run's directory, so evaluations never feed each other (user 2026-12-12)."""
        layers = os.environ.get("HV_MEMORY_LAYERS", "23")
        if "2" not in layers:
            return None
        if live := os.environ.get("HV_AGENT_GRAPH"):
            if layers != "2" or self._attempts_per_session != 1:
                raise ValueError("The live graph requires a single layer-2-only attempt")
            return AgentSceneTools(self._primitives, Path(live))
        scene_dir = Path(scene_dir) if scene_dir else None
        graph = SceneGraph()
        if scene_dir is not None:
            graph.load(scene_dir / "scene_graph.json", include_interactions="3" in layers)
        objects = None
        if "3" in layers:
            records = scene_dir / "object_memory.jsonl" if scene_dir is not None else None
            writes = records if self._mode == "exploration" and records is not None else run_dir / "object_memory.jsonl"
            objects = ObjectMemory(load_from=records, write_to=writes)

        def save() -> None:
            graph.save(run_dir / "scene_graph.json")  # everything this run saw, with simulator names for scoring
            if self._mode == "exploration" and scene_dir is not None:
                graph.save(scene_dir / "scene_graph.json", persistent_only=True)

        return MemoryTools(self._primitives, graph, objects, save, task_name)

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        budget = self._attempts_per_session
        if budget and not self.solved() and self._attempt < budget:
            return ToolResult(
                data={
                    "error": "finish refused",
                    "reason": (
                        f"This session has {budget - self._attempt} of its {budget} "
                        "attempts left. Archive the attempt, reset, and change the plan."
                    ),
                }
            )
        return inner(**kwargs)

    def _reset_episode(self) -> ToolResult:
        if self.solved():
            return ToolResult(
                data={
                    "error": "reset refused",
                    "reason": "The task is already solved; save artifacts and finish.",
                }
            )
        budget = self._attempts_per_session
        if budget and self._attempt >= budget:
            return ToolResult(
                data={
                    "error": "reset refused",
                    "reason": (
                        f"This session's attempt budget is spent ({budget} attempts). "
                        "Update the handoff notes and finish this session."
                    ),
                }
            )
        result = self._primitives.reset().to_dict()
        if result.get("error"):
            return ToolResult(data=result)
        if self._memory_tools is not None:
            self._memory_tools.graph.new_episode()
            self._memory_tools.sync()
        self._attempt += 1
        return ToolResult(
            data={
                **result,
                "attempt": self._attempt,
                "notice": "Fresh episode started. Re-run perception before acting.",
            }
        )

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        try:
            return self._capture_action(command, result, elapsed_s)
        except Exception as exc:
            if self._live:
                self._sync_error = f"Action stopped during memory sync: {exc}"
                (Path(os.environ["HV_AGENT_GRAPH"]).parent.parent / "sync_failed").write_text(self._sync_error)
            raise

    def _capture_action(self, command, result, elapsed_s) -> ToolResult:
        if self._memory_tools is not None:
            self._memory_tools.sync()
        elif self._detector_only:
            self._primitives.env.pop_detections()
        record = behavior_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        out = behavior_tools.view_env_state(record.step_idx, state=self._state)
        if self._live:
            # dump_state publishes the boundary consumed by the graph worker. Wait only after that commit.
            graph = self._memory_tools.read_graph(action=command["action"])
            out.data["memory"] = dict(through_step=graph["through_step"], waited_s=graph["waited_s"],
                                      updated=[n["id"] for n in graph["nodes"] if n["age_steps"] == 0])
        out.data["agent_elapsed_s"] = elapsed_s
        return out

    def solved(self) -> bool:
        """Return the BDDL goal verdict read from the simulator."""
        return bool(self._primitives.env.get_state()["success"])

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """End the episode and return the official evaluator metrics (q_score, time, distance)."""
        return self._primitives.env.get_result()

    def write_recipe(self, recipe_tag: str) -> str:
        """Write the recipe JSONL from the dumped state trace."""
        return behavior_tools.write_recipe_from_states(
            self._state,
            recipe_tag,
            output_dir=get_output_dir() if self._mode == "exploration" else None,
        )
