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
"""Planner tools for memory layers 2 (scene graph) and 3 (object memory); the data lives in scene_graph.py.

The graph grows from the env server's head-camera detections, collected after every tool call. Every
pi0.5 call is recorded against the object it acted on (layer 3) by wrapping the pi0.5 tools.
"""

from __future__ import annotations

import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Annotated, Callable

from pydantic import Field

from robots.behavior.scene_graph import ObjectMemory, SceneGraph, relative
from robots.behavior.scene_vocab import SCENE_VOCAB
from rpent.tools import ToolResult, tool

DEFAULT_STOP_M = 0.8  # navigate_to's own default
_NODE_LIMIT = 40


def _rel(base_pose, xyz) -> dict:
    d, b = relative(base_pose, xyz)
    return {"distance_m": round(d, 3), "bearing_deg": round(math.degrees(b), 1)}


class CurrentView:
    """Same single-frame detector for the baseline, without a persistent graph or previous observations."""

    def __init__(self, env):
        self.env = env

    @tool(readonly=True, uncertain_on_error=False)
    def segment(self, terms: Annotated[list[str], Field(min_length=1, max_length=10)]) -> ToolResult:
        """Find objects matching terms in the current head view. Returns pixel boxes and world centres."""
        detections = self.env.detect_now()
        self.env.pop_detections()
        matcher = SceneGraph()
        found = []
        for det in detections:
            label = matcher.label_for(det, terms)
            if label:
                found.append({"label": label, "px_box": det["px_box"], "pixels": det["pixels"],
                              "world_center": [round(v, 3) for v in det["center"]]})
        return ToolResult(data={"found": found, "step": self.env.last_obs["step"]})


class MemoryTools:
    def __init__(
        self,
        primitives,
        graph: SceneGraph,
        objects: ObjectMemory | None,
        save: Callable[[], None],
        task_name: str,
    ) -> None:
        self._p = primitives
        self.graph = graph
        self.objects = objects
        self._save = save
        self._task = task_name
        self._lock = threading.Lock()

    def sync(self) -> list[str]:
        """Fold in the detections the env server sampled since the last call."""
        with self._lock:
            touched = self.graph.add(self._p.env.pop_detections())
            self._save()
        return touched

    def _node(self, node_id: str) -> dict | None:
        return self.graph.resolve(node_id)

    # ---- layer 2 ----
    @tool(readonly=True, uncertain_on_error=False)
    def scene_memory(
        self,
        label: str | None = None,
        near_xy: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
        radius: float = 3.0,
        include_furniture: bool = True,
    ) -> ToolResult:
        """Read the scene memory: objects the head camera has seen, nearest first. Each node has an id, a label (a broad scene class such as 'table', 'counter', 'refrigerator', or one of your search terms), the region and description you wrote on it (region null = not named yet), a world position (the current world frame: safe to navigate to), its size, its distance and bearing from the base (bearing 0 = straight ahead, + = left), and when it was last seen. Furniture (scene) nodes are kept from earlier episodes of this task, so they are known before you see them again; movable objects only from this episode, at the place they were last seen, with the furniture they stand 'on' or are 'in'. Optional interaction summaries are returned only when layer 3 is enabled.

        Args:
            label: Only nodes with this label, e.g. 'soda can' or 'table' (dining tables, coffee tables and desks are all 'table': tell them apart by region and description); null = all
            near_xy: Only nodes within radius of this world (x, y); null = anywhere
            radius: Radius for near_xy, m (default 3.0)
            include_furniture: Include furniture nodes (default true)
        """
        self.sync()
        pose = self._p.state["base_pose"]
        want = label.strip().lower() if label else None
        nodes = [
            n
            for n in self.graph.nodes.values()
            if (want is None or want == n["label"])
            and (include_furniture or not n["persistent"])
            and (near_xy is None or math.dist(n["pos"][:2], near_xy) <= radius)
        ]
        views = sorted((self.graph.view(n, pose) for n in nodes), key=lambda v: v["distance_m"])
        data = {"your_search_terms": self.graph.terms, "nodes": views[:_NODE_LIMIT], "total": len(views)}
        if want and self.objects is not None:
            data["object_memory"] = self.objects.summary(want)
        return ToolResult(data=data)

    @tool(readonly=True, uncertain_on_error=False)
    def set_search_terms(
        self, terms: Annotated[list[str], Field(max_length=20)]
    ) -> ToolResult:
        """Set the object names the head camera keeps looking for while the robot moves; scene memory only makes nodes for objects these names (or the always-on scene vocabulary, returned as always_on) describe. Give the objects of your task early, e.g. ['soda can', 'trash can']. Replaces your previous list. A new name is also looked up in everything seen earlier in this episode. Use plain object nouns; if a name never finds anything, try another name for the same object.

        Args:
            terms: Object names, at most 20
        """
        before = set(self.graph.nodes)
        self.sync()
        new = self.graph.set_terms(terms)
        self._save()
        found = [self.graph.view(self.graph.nodes[k], self._p.state["base_pose"]) for k in self.graph.nodes if k not in before]
        return ToolResult(data={"your_search_terms": self.graph.terms, "new_terms": new, "always_on": list(SCENE_VOCAB),
                                "new_nodes": found[:_NODE_LIMIT]})  # fmt: skip

    @tool(readonly=True, uncertain_on_error=False)
    def segment(self, terms: Annotated[list[str], Field(min_length=1, max_length=10)]) -> ToolResult:
        """Look for objects by name in the CURRENT head image, like an open-vocabulary segmenter: per object found, its scene-memory node id, its pixel box [row0, col0, row1, col1] in the 224x224 head image, and its world centre. Found objects are added to scene memory; to keep looking for a name while moving, add it with set_search_terms.

        Args:
            terms: Object names to look for, e.g. ['trash can']
        """
        detections = self._p.env.detect_now()
        self.sync()  # also stores them for later search terms
        wanted = [t.strip().lower() for t in terms if t.strip()]
        found = []
        for det in detections:
            label = self.graph.label_for(det, wanted)
            if label is None:
                continue
            node_id = self.graph.add([det], terms=[label], keep=False)[0]
            found.append({"node": node_id, "label": label, "px_box": det["px_box"], "pixels": det["pixels"],
                          "world_center": [round(v, 3) for v in det["center"]]})  # fmt: skip
        self._save()
        return ToolResult(data={"found": found, "step": self._p.state["step"]})

    @tool(readonly=True, uncertain_on_error=False)
    def view_keyframe(self, node: str) -> ToolResult:
        """Show the saved head-camera image in which a scene-memory node was seen best (most pixels), with its box drawn in red, and the step and episode it is from. Use it to check what a remembered object looked like or what was around it.

        Args:
            node: Scene-memory node id, e.g. 'trash_can_1'
        """
        from PIL import Image, ImageDraw

        found = self._node(node)
        if found is None:
            return ToolResult(data={"error": f"no node {node!r}; see scene_memory for ids"})
        frame = found["keyframe"]
        if not frame or not Path(frame["path"]).is_file():
            return ToolResult(data={"error": f"no saved image for {node!r}"})
        image = Image.open(frame["path"]).convert("RGB")
        if frame.get("px_box"):
            r0, c0, r1, c1 = frame["px_box"]
            ImageDraw.Draw(image).rectangle([c0, r0, c1, r1], outline=(255, 0, 0), width=2)
        png = io.BytesIO()
        image.save(png, format="PNG")
        return ToolResult(
            data={"node": node, "px_box": frame.get("px_box"), "step": frame["step"],
                  "episode": "this" if frame["episode"] == self.graph.episode else "earlier"},  # fmt: skip
            images=[png.getvalue()],
        )

    @tool(readonly=True, uncertain_on_error=False)
    def update_node(
        self, node: str, region: str | None = None, description: str | None = None, furniture: bool | None = None
    ) -> ToolResult:
        """Write what you know about a scene-memory node, after looking at it (view_keyframe or the current image). region: the room or area it is in, a name you choose from what you see ('kitchen', 'living room', 'hallway'); use one name per area for all its nodes. description: a few words that tell it apart from other nodes of its label ('low table in front of the sofa', 'cabinet left of the sink'). furniture: true = part of the scene layout, kept for later episodes; false = a movable object, forgotten when the episode ends. Region and description of furniture are kept too.

        Args:
            node: Scene-memory node id, e.g. 'table_2'
            region: Room or area name; null = unchanged
            description: Short distinguishing description; null = unchanged
            furniture: Scene (true) or movable object (false); null = unchanged
        """
        with self._lock:
            found = self._node(node)
            if found is None:
                return ToolResult(data={"error": f"no node {node!r}; see scene_memory for ids"})
            if region is not None:
                found["region"] = region.strip().lower() or None
            if description is not None:
                found["description"] = description.strip() or None
            if furniture is not None:
                found["persistent"] = bool(furniture)
            self._save()
        return ToolResult(data=self.graph.view(found, self._p.state["base_pose"]))

    @tool
    def navigate_to_node(self, node: str, stop_distance: float | None = None, max_steps: int = 900) -> ToolResult:
        """Drive to a scene-memory node: navigate_to its remembered position, stopping stop_distance (path length) short of it, facing it. Default stop_distance: 0.8 m unless layer 3 supplies an estimate. Returns navigate_to's result plus the distance used and its source. A movable object may have moved since it was last seen: look again after arriving.

        Args:
            node: Scene-memory node id, e.g. 'soda_can_2'
            stop_distance: Remaining path length at which to stop, m (default 0.8 without a learned estimate)
            max_steps: Step budget at 30 Hz (default 900)
        """
        found = self._node(node)
        if found is None:
            return ToolResult(data={"error": f"no node {node!r}; see scene_memory for ids"})
        source = "argument"
        if stop_distance is None:
            summary = self.objects.summary(found["label"]) if self.objects is not None else None
            stop_distance = (summary or {}).get("suggested_stop_distance_m")
            source = "object memory" if stop_distance is not None else "default"
            stop_distance = stop_distance if stop_distance is not None else DEFAULT_STOP_M
        result = self._p.navigate_to(xy=found["pos"][:2], tol=float(stop_distance), max_steps=max_steps)
        result.data.update(node=node, stop_distance=stop_distance, stop_distance_source=source)
        return result

    # ---- layer 3 ----
    def _in_front(self) -> dict | None:
        """The nearest movable node seen this episode within 1.5 m and 60 degrees of the heading."""
        pose = self._p.state["base_pose"]
        best, best_d = None, math.inf
        for node in self.graph.nodes.values():
            if node["persistent"] or not node["seen_this_episode"]:
                continue
            d, b = relative(pose, node["pos"])
            if d < 1.5 and abs(b) < math.radians(60) and d < best_d:
                best, best_d = node, d
        return best

    def recorded(self, inner, **kwargs) -> ToolResult:
        """Run a pi0.5 tool and record it against its target node: where the base stood relative to the
        object before and after, the base drift, and the outcome."""
        self.sync()
        target = kwargs.get("target")
        node = self._node(target) if target else None
        source = "agent" if node is not None else None
        if node is None:
            node = self._in_front()
            source = "nearest in front" if node is not None else None
        state = self._p.state
        pose0, step0, grasped0 = list(state["base_pose"]), state["step"], self._p._grasped()
        position = list(node["pos"]) if node is not None else None
        result = inner(**kwargs)
        data = result.data
        if data.get("error"):
            return result
        state = self._p.state
        record = {
            "task": self._task,
            "episode": self.graph.episode,
            "step": step0,
            "tool": inner.name,
            "target": node["id"] if node is not None else None,
            "target_source": source,
            "label": node["label"] if node is not None else None,
            "furniture": node["persistent"] if node is not None else None,
            "before": _rel(pose0, position) if position else None,
            "after": _rel(state["base_pose"], position) if position else None,
            "status": data.get("status"),
            "steps": data.get("steps_applied"),
            "base_drift": data.get("base_drift"),
            "grasped_before": grasped0,
            "grasped_after": data.get("grasped", self._p._grasped()),
            "success": bool(state["success"]),
        }
        if self.objects is not None:
            self.objects.add(record)
        if node is not None:
            contact = ObjectMemory.good(record)
            node["task_history"].append({"step": step0, "tool": inner.name, "contact": contact, "status": record["status"]})
            if any(record["grasped_after"][arm] and grasped0[arm] is False for arm in grasped0):
                node["properties"]["pickable"] = {"value": True, "confidence": 0.9, "source": "interaction"}
        self.sync()
        data["recorded_against"] = record["target"]
        if record["target"] is None:
            data["memory_note"] = "no target node: pass target=<node id> to record this call in object memory"
        return result


class AgentSceneTools(MemoryTools):
    """The memory worker is the only writer. Pair each node with its latest observation at read time."""

    set_search_terms = update_node = None
    segment = CurrentView.segment

    def __init__(self, primitives, snapshot: Path):
        super().__init__(primitives, SceneGraph(), None, lambda: None, "")
        self.env = primitives.env
        self._snapshot = snapshot

    def sync(self):
        # Commit to the trace before states.json publishes the boundary to the writer.
        if self.env.commit_observation() != self._p.state["step"]:
            raise RuntimeError("Simulator did not commit the current memory frame")

    def _read(self):
        try:
            return json.loads(self._snapshot.read_text())
        except FileNotFoundError:
            return dict(status="starting", nodes=[], terms=[], through=-1, blocks=0, evidence={})

    def _current(self) -> dict:
        step = self._p.state["step"]
        snapshot = self._read()
        # Each model request has a 150 s timeout. Long actions may contain many requests.
        deadline = time.monotonic() + 210
        while snapshot["through"] < step and snapshot["status"] in ("starting", "running"):
            if snapshot.get("invalid") or time.monotonic() >= deadline:
                break
            if self._p._check_cancelled:
                self._p._check_cancelled()
            time.sleep(0.5)
            previous = snapshot["through"]
            snapshot = self._read()
            if snapshot["through"] > previous:
                deadline = time.monotonic() + 210
        if (snapshot["status"] not in ("running", "complete") or snapshot.get("invalid")
                or snapshot["through"] != step):
            raise RuntimeError(f"Memory sync failed at step {step}, through={snapshot['through']}, "
                               f"status={snapshot['status']}, invalid={snapshot.get('invalid', 0)}")
        return snapshot

    def _node(self, node_id: str):
        snapshot = self._current()
        item = next((n for n in snapshot["nodes"] if n["id"] == node_id), None)
        if item is None:
            return None
        obs = snapshot["evidence"][node_id]
        x, y, right, bottom = obs["box"]
        return dict(item, pos=obs["xyz"], keyframe=dict(path=obs["image"], step=obs["step"],
                    episode=self.graph.episode, px_box=[y, x, bottom, right]))

    @tool(readonly=True, uncertain_on_error=False)
    def scene_memory(self, label: str | None = None) -> ToolResult:
        """Read the synchronized graph, nearest nodes first. Optionally filter by exact label.
        Check each node's age_steps. A processed frame need not show a previously seen object.
        """
        return ToolResult(data=self.read_graph(label=label))

    def read_graph(self, *, label: str | None = None, action: str | None = None, sector: int = 0) -> dict:
        started = time.monotonic()
        snapshot = self._current()
        step = self._p.state["step"]
        if sector and snapshot.get("blocks") != sector + 1:
            raise RuntimeError("Missing opening observation")
        nodes = []
        for n in snapshot["nodes"]:
            if label and n["label"] != label.strip().lower():
                continue
            obs = snapshot["evidence"][n["id"]]
            xyz = obs["xyz"]
            nodes.append(dict(n, pos=xyz, age_steps=step - obs["step"], **_rel(self._p.state["base_pose"], xyz)))
        nodes.sort(key=lambda n: n["distance_m"])
        timing = dict(waited_s=round(time.monotonic() - started, 2), blocks=snapshot.get("blocks"))
        with (self._snapshot.parent.parent / "graph_reads.jsonl").open("a") as f:
            print(json.dumps(dict(step=step, through=snapshot["through"], label=label, action=action, sector=sector,
                                  ids=[n["id"] for n in nodes[:_NODE_LIMIT]], **timing)), file=f)
        return dict(nodes=nodes[:_NODE_LIMIT], total=len(nodes), status=snapshot["status"],
                    terms=snapshot["terms"], through_step=snapshot["through"], current_step=step, **timing)
