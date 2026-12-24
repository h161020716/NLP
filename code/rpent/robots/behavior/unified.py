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
"""A single RPent session owns the task, scene edits and every motion decision."""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image, ImageDraw
from pydantic import Field

from robots.behavior import tools as behavior_tools
from robots.behavior.bev import TOP, BirdEyeMap
from robots.behavior.gripper import base_frame, keep_wrist
from robots.behavior.primitives import SlamPrimitives
from robots.behavior.unified_scene import UnifiedScene, merge_recall, numbered_view, recall_view
from robots.behavior.scene_vocab import initial_terms
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_output_dir

SECTORS = 12
TOL = 0.18
POSE_TOL = 0.08


def relative_xy(point, pose):
    """Horizontal target coordinates in the robot frame, estimated from the SLAM map."""
    dx, dy = point[0] - pose[0], point[1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return dict(forward_m=round(c * dx + s * dy, 3), left_m=round(-s * dx + c * dy, 3))


class UnifiedToolkit(Toolkit):
    """One observation must be committed before any further motion, map selection or finish."""

    # Callable without a committed frame.
    _FREE = ("observe", "read_scene_graph", "view_keyframe", "update_scene_graph", "query_demo", "query_demo_poses")
    # Hand steps that may follow one another without a commit: the base and the head view stay where they were.
    _HAND = ()

    def _register_common_tools(self):
        # The episode has no file, reset or external memory tools.
        self._memory.check_layout()

    def __init__(self, *, runtime_kwargs, dashboard_events, memory, mode, attempts_per_session,
                 state_output_dir, task_name, scene_dir):
        if (mode != "exploration" or attempts_per_session != 1 or os.getenv("HV_AGENT_GRAPH")
                or os.getenv("HV_MEMORY_LAYERS") != "2" or os.getenv("HV_NAV") != "slam"
                or os.getenv("HV_SCENE_TRACE") != "1"):
            raise ValueError("Unified exploration requires one attempt, SLAM, a sensor trace and layer 2 only.")
        output = Path(state_output_dir or get_output_dir())
        super().__init__(dashboard_events=dashboard_events, state=EnvState(output), memory=memory)
        self._state.reset()
        self._lock = threading.Lock()
        self._p = SlamPrimitives(check_cancelled=self.raise_if_cancelled, **runtime_kwargs)
        env = self._p.env
        if env.get_state()["step"] or self._p.state["finished"] or "slam" not in self._p.state:
            raise ValueError("Start a fresh SLAM episode. Unified exploration never resets an existing run.")
        if os.environ.get("HV_SAM3_SOCKET") and self._p.state.get("perception") != "sam3":
            raise ValueError("The attached simulator is missing the SAM 3 sensor profile")
        terms = initial_terms(task_name)
        self.scene = UnifiedScene(output / "scene", terms)
        self._opening = self._p.opening_scan(sectors=SECTORS)
        self._sector = 0
        self._target = self._board = None
        self._stopped = False
        self._p.vla.predict(env.policy_obs(), {"prompt": self._p.instruction})
        self._publish_step(self._capture(None))
        self.add_tools(iter_tools(self))
        self.add_tool(behavior_tools.finish)

    def _capture(self, log):
        raw = self._p.env.scene_observation()
        record = behavior_tools.dump_state(self._p, self._state, log=log)
        if raw["step"] != record.state["step"]:
            raise RuntimeError("Camera and action steps disagree. Motion is blocked.")
        self._raw = raw
        self._view = behavior_tools.view_env_state(record.step_idx, state=self._state)
        self._frame = dict(step=raw["step"], record=record.step_idx, camera=raw["camera"])
        self._annotate()
        self._board = None
        return record

    def _annotate(self):
        head = self._state.load_bytes("head.png", step=self._frame["record"])
        items, image = numbered_view(self._raw, self.scene.terms, head)
        self._frame["items"] = items
        self._view.images[0] = image

    def _observation(self, *, wrists=False):
        data = self._view.to_dict()
        robot = self._p.state
        if self._p.torso_limits:
            data["torso"] = self._torso()
        if "arm_qpos" in robot:
            q = [round(v, 5) for v in robot["arm_qpos"]]
            data["arms_rad"] = dict(left_rad=q[:7], right_rad=q[7:])
        if robot["slam"]["tracking"]:
            data["heading_deg"] = round(math.degrees(robot["base_pose"][2]), 1)
            data["right_minus_left_z_m"] = round(robot["eef_pose"]["right"][2] - robot["eef_pose"]["left"][2], 3)
            data["relative_detections"] = [
                dict(obs=item["obs"], **relative_xy(item["xyz"], robot["base_pose"]))
                for item in self._frame["items"] if item["label"] in self.scene.terms
            ]
        detections = [{k: v for k, v in item.items() if k not in ("recall", "lo", "hi")}
                      for item in self._frame["items"]]
        data.update(step=self._frame["step"], camera=self._frame["camera"], detections=detections,
                    search_terms=self.scene.terms, graph_through=self.scene.through, progress=self.scene.progress,
                    review_required=self.scene.through != self._frame["step"], opening_turns_left=SECTORS - self._sector,
                    navigation_paused=self._target is not None)
        # Select by camera name so a right-only warning cannot accidentally return the left wrist.
        hands = robot.get("hands", {})
        if hands:
            data["hands"] = hands
        extra = {f"{arm}_wrist" for arm, hand in hands.items() if hand["binding"] == "unconfirmed"}
        keep = [i for i, meta in enumerate(data["images"]) if wrists or meta["camera"] == "head" or
                meta["camera"] in extra]
        images = [self._view.images[i] for i in keep]
        data["images"] = [data["images"][i] for i in keep]
        if self.scene.through != self._frame["step"]:
            self._frame["image_count"] = self._frame.get("image_count", 0) + len(images)
        return ToolResult(data=data, images=images)

    def _review_merge(self, merge, edits):
        frame = self._frame
        hits = merge_recall(frame["items"], self.scene.history, self.scene.through, merge, edits,
                            frame.get("shown", []))
        if not hits:
            return None
        images, added = [], []
        for hit in hits:
            event = self.scene.history[hit["step"]]
            head = self._state.load_bytes("head.png", step=event["record"])
            added.append(dict(step=hit["step"], node=hit["node"], image_index=len(images),
                              matches=[dict(obs=m["obs"], votes=m["votes"]) for m in hit["matches"]]))
            images.append(recall_view(head, event, hit["matches"]))
        frame.setdefault("shown", []).extend(added)
        frame.setdefault("merge_reviews", []).append(dict(merge=merge, edits=edits))
        frame["image_count"] = frame.get("image_count", 0) + len(images)
        note = ("历史图只说明这块地方以前被看到过，是否同一物体由你判断。"
                "青色实线是当时的节点，黄色虚线是当前 obs 的投影。"
                "尚未写入。请看图后重新提交完整的 update_scene_graph，保留或撤销合并。")
        return ToolResult(data=dict(step=frame["step"], committed=False, review_required=True,
                                    merge=merge, recall=added, recall_note=note), images=images)

    def execute_tool(self, name, input_dict):
        # Serialize the check and dispatch together, including queued calls and graph writes.
        with self._lock:
            step = self._p.state["step"]
            if self._stopped or step != self._frame["step"]:
                return ToolResult(data={"error": "Episode closed or observation capture failed."})
            if name not in self._FREE:
                if self.scene.through != step and name not in self._HAND:
                    return ToolResult(data={"error": f"Commit step {step} with update_scene_graph first."})
                if name != "finish" and (self._p.state["finished"] or self._p.state["success"]):
                    return ToolResult(data={"error": "The episode ended. Call finish."})
                if self._sector < SECTORS and name not in ("rotate", "finish"):
                    return ToolResult(data={"error": "Complete the opening turns with rotate first."})
                if name == "finish" and input_dict.get("status") == "success" and not self.solved():
                    return ToolResult(data={"error": "The environment has not reported success."})
            result = super().execute_tool(name, input_dict)
            if result.data.get("_finish"):
                self._stopped = True
            return result

    def get_env_state(self, *, command, result, elapsed_s):
        # RPent calls this for every exclusive tool, including graph writes and rejected pixels.
        if self._p.state["step"] == self._frame["step"]:
            if command["action"] == "refresh_observation":
                return self._observation()
            return ToolResult(data=result)
        try:
            self._capture(dict(command=command, result=result, elapsed_s=elapsed_s))
            wrists = command["action"] in ("manipulate", "adjust_torso", "adjust_arms", "tuck_arms", "inspect_hands",
                                           "move_to", "move_delta", "set_gripper") or (
                result.get("reason") == "arrived"
            )
            return self._observation(wrists=wrists)
        except Exception:
            self._stopped = True
            raise

    @tool(readonly=True)
    def observe(self, terms: list[str] | None = None, label: str | None = None,
                point: list[int] | None = None) -> ToolResult:
        """Read this boundary. Set task nouns before the first commit. For a missed object, give a search
        label and one foreground point [x, y] on the current 224x224 head grid before committing this step.
        SAM 3 appends clicked regions without renumbering existing observations. The numbered head view
        includes an extra wrist image for each visually unconfirmed payload.
        """
        if point is not None or label is not None:
            if (self._p.state.get("perception") != "sam3" or self.scene.through == self._frame["step"]
                    or label not in self.scene.terms or not point or len(point) != 2
                    or any(not 0 <= value < 224 for value in point) or terms is not None):
                return ToolResult(data={"error": "Use a current search term and [x, y] in 0..223 before graph commit."})
            self._raw = self._p.env.scene_observation(point=[label, *point])
            far = self._raw.pop("far_candidate", None)
            self._annotate()
            if far:
                result = self._observation()
                result.data["far_candidate"] = dict(far, point=point, score=round(far["score"], 2), note=(
                    "SAM 3 returned a region at this pixel, but it covers too few pixels to measure its position, "
                    "so it was not added to the observations. It may be the object seen from far away. "
                    "Decide whether to move closer and observe again."))
                return result
        if terms is not None:
            if self.scene.through >= 0 or not terms or any(not t.strip() or t.strip().startswith("@") for t in terms):
                return ToolResult(data={"error": "Set non-empty search terms at the initial observation only."})
            self.scene.terms = list(dict.fromkeys(t.strip().lower() for t in terms))
            if self._p.state.get("perception") == "sam3":
                self._raw = self._p.env.scene_observation(self.scene.terms)
            self._annotate()
        return self._observation()

    @tool(readonly=True)
    def read_scene_graph(self) -> ToolResult:
        """Recover your episode progress and stable IDs. Geometry stays in the observation evidence."""
        return ToolResult(data=dict(through=self.scene.through, progress=self.scene.progress,
                                    nodes=list(self.scene.nodes.values()), terms=self.scene.terms))

    @tool(readonly=True)
    def view_keyframe(self, node: str) -> ToolResult:
        """Inspect the latest head image supporting a node, with its detection outlined in yellow."""
        e = self.scene.evidence.get(node)
        if e is None:
            return ToolResult(data={"error": "Unknown node. Call read_scene_graph."})
        head = self._state.load_bytes("head.png", step=e["record"])
        image = Image.open(io.BytesIO(head)).convert("RGB")
        ImageDraw.Draw(image).rectangle(e["box"], outline="yellow", width=2)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return ToolResult(data=dict(node=node, step=e["step"], camera=e["camera"], xyz=e["xyz"]),
                          images=[buf.getvalue()])

    @tool
    def update_scene_graph(self, step: int, edits: list[dict], progress: str | None = None,
                           merge: list[list[str]] | None = None, remove: list[str] | None = None) -> ToolResult:
        """Commit one observed step. Each edit has obs (current index), node ('new' or an ID), optional
        status ('tentative' or 'confirmed'), description and relation ('' or 'on ID' or 'in ID').
        Use edits=[] for no changes. Optional merge pairs [source, target] and remove IDs apply before edits.
        A proposed merge may return historical views and committed=false. Inspect them and call again with
        the complete edits and your final merge list. Labels may vary across views. A merge keeps the target ID
        and its original label. progress replaces your brief episode note. Omit it to keep the previous note.
        """
        if step != self._frame["step"]:
            return ToolResult(data={"error": "Use the current simulation step from observe."})
        try:
            if merge and os.getenv("HV_FRAME_RECALL", "committed") in ("1", "committed"):
                self.scene.commit(self._frame, edits, merge, remove or [], progress, validate_only=True)
                review = self._review_merge(merge, edits)
                if review is not None:
                    return review
            result = self.scene.commit(self._frame, edits, merge or [], remove or [], progress)
        except (KeyError, ValueError, TypeError) as exc:
            return ToolResult(data={"error": f"No changes committed. Check observation and node IDs. {exc}"})
        try:
            with (self.scene.folder / "commits.jsonl").open("a") as f:
                event = dict(result, record=self._frame["record"], edits=edits, merge=merge, remove=remove,
                             items=self.scene.history[step]["items"], recall=self._frame.get("shown", []),
                             merge_reviews=self._frame.get("merge_reviews", []),
                             image_count=self._frame.get("image_count", 0), committed_at=time.time())
                print(json.dumps(event, ensure_ascii=False), file=f)
        except OSError:
            self._stopped = True
            raise
        return ToolResult(data=result)

    @tool
    def rotate(self, direction: Literal["left", "right"] = "left") -> ToolResult:
        """Take one settled 30-degree view. The twelve opening turns go left. Cancels a paused route."""
        self._target = None
        if self._sector < SECTORS:
            if direction != "left":
                return ToolResult(data={"error": "Opening scan turns left."})
            view = next(self._opening)
            self._sector = view["sector"]
            return ToolResult(data=dict(view, opening=True))
        return ToolResult(data=self._p.turn_for_view(1 if direction == "left" else -1))

    @tool(readonly=True)
    def get_bev(self, landmarks: list[str] | None = None) -> ToolResult:
        """Render the latest SLAM BEV with your chosen node IDs. Omit landmarks for all except doors."""
        self._board = None
        try:
            nodes = self.scene.landmarks(landmarks)
        except KeyError as exc:
            return ToolResult(data={"error": f"Unknown landmark {exc}. Use IDs without a question mark."})
        data = self._p.env.navigation_bev()
        if data["step"] != self.scene.through or not self._p.state["slam"]["tracking"]:
            return ToolResult(data={"error": "No synchronized, tracked SLAM map at this step."})
        board = BirdEyeMap(data, nodes, suggestions=False)
        image = board.render()
        (self.scene.folder / f"bev-{board.step}.png").write_bytes(image)
        self._board = board
        return ToolResult(data=dict(map_step=board.step, width=board.width, height=TOP + board.height + 44,
                                    heading_deg=round(math.degrees(board.pose[2]), 1),
                                    task_nodes=[self._node_pose(n["id"]) for n in nodes if n["label"] in self.scene.terms]),
                          images=[image])

    def _node_pose(self, node):
        evidence = self.scene.evidence[node]
        return dict(node=node, last_seen=evidence["step"], status=self.scene.nodes[node]["status"],
                    **relative_xy(evidence["xyz"], self._p.state["base_pose"]))

    @tool(readonly=True)
    def preview_handoff(self, map_step: int, node: str, forward_m: float, left_m: float, yaw_deg: float) -> ToolResult:
        """Preview your own proposed pose on get_bev. Specify the target's desired forward and left
        offsets from the base (negative left = right) and the base's final map heading in degrees.
        Uses the node's last visual evidence. No movement or automatic alternative selection.
        """
        board = self._board
        if board is None or board.step != map_step or map_step != self.scene.through:
            return ToolResult(data={"error": "Call get_bev for this step first."})
        if not any(n["id"] == node for n in board.nodes):
            return ToolResult(data={"error": "Choose a landmark on this BEV."})
        if not (all(map(math.isfinite, (forward_m, left_m, yaw_deg))) and -180 <= yaw_deg <= 180):
            return ToolResult(data={"error": "Use finite offsets and a map heading in [-180,180] degrees."})
        angle = math.radians(yaw_deg)
        c, s = math.cos(angle), math.sin(angle)
        x, y = self.scene.evidence[node]["xyz"][:2]
        xy = [x - c * forward_m + s * left_m, y - s * forward_m - c * left_m]
        if math.dist(xy, board.pose[:2]) > math.hypot(*board.cells.shape) * board.res:
            return ToolResult(data=dict(map_step=map_step, reachable=False, reason="outside map"))
        col, row = board._pixel(xy)
        goal = board.from_pixel([row, col])
        data = dict(map_step=map_step, row=row, col=col, yaw_deg=yaw_deg, current=self._node_pose(node),
                    reachable=False)
        if goal is not None:
            data["expected"] = relative_xy([x, y], [*goal, angle])
            data["reachable"] = self._reachable(goal, POSE_TOL)
        if not (0 <= col < board.width and TOP <= row < TOP + board.height):
            return ToolResult(data=dict(data, reason="outside map"))
        return ToolResult(data=data, images=[board.render(preview=(col, row, angle))])

    def _known(self):
        return None  # KnownNavToolkit (HV_NAV_KNOWN) returns the boxes each navigation plan keeps out of

    def _reachable(self, xy, tol, yaw=None, known=None):
        self._route = None
        if math.dist(xy, self._p.state["base_pose"][:2]) <= tol:
            return True
        self._route = route = self._p.env.slam_path(xy, tol, yaw, known=known)
        if not route or math.dist(route[-1][:2], xy) > tol:
            return False
        # A body route ends on the requested heading. Otherwise it is only the closest approach.
        return yaw is None or len(route[-1]) < 3 or abs(math.remainder(route[-1][2] - yaw, math.tau)) < 0.01

    def _drive(self, xy, yaw_deg=None):
        angle = math.radians(yaw_deg) if yaw_deg is not None else None
        result = self._p.follow_path(xy, POSE_TOL if angle is not None else TOL, 900,
                                     pause_for_review=True, final_yaw=angle,
                                     camera=self._frame["camera"] if self._p.torso_limits else None,
                                     known=self._known())
        self._target = (xy, yaw_deg) if result.data.get("reason") == "review" else None
        if angle is not None:
            error = math.degrees(self._p.state["base_pose"][2] - angle)
            result.data.update(yaw_deg=yaw_deg, yaw_error_deg=round((error + 180) % 360 - 180, 2))
        result.data.update(xy=xy, paused=self._target is not None)
        return result

    @tool
    def navigate_bev(self, map_step: int, row: int, col: int, yaw_deg: float | None = None) -> ToolResult:
        """Drive to a reachable BEV pixel. Optional final heading in degrees (-180..180, right 0, up 90)
        selects a precise handoff pose. Omitting it keeps regular exploration navigation.
        """
        board = self._board
        if board is None or map_step != board.step or map_step != self.scene.through:
            return ToolResult(data={"error": "Call get_bev again before selecting a new point."})
        xy = board.from_pixel([row, col])
        if yaw_deg is not None and not -180 <= yaw_deg <= 180:
            return ToolResult(data={"error": "Use a heading in [-180,180] degrees."})
        if xy is None or (yaw_deg is None and math.dist(xy, board.pose[:2]) <= TOL):
            return ToolResult(data={"error": "Choose a reachable pixel. Turning in place requires yaw_deg."})
        tol = POSE_TOL if yaw_deg is not None else TOL
        yaw = None if yaw_deg is None else math.radians(yaw_deg)
        known = self._known()
        if not self._reachable(xy, tol, yaw, known):
            route = self._route  # the route just tried: it ends at the closest approach
            if known and self._reachable(xy, tol, yaw):
                data = dict(error="Known low objects block the route. Pass the one you drive up to or hold in "
                                  "ignore, or choose another pixel.", known_objects_block=True)
                if route:
                    col, row = board._pixel(route[-1][:2])
                    turn = round(math.degrees(route[-1][2]), 1) if len(route[-1]) > 2 else None
                    data["closest"] = dict(row=row, col=col, yaw_deg=turn,
                                           short_m=round(math.dist(route[-1][:2], xy), 2))
                return ToolResult(data=data)
            if os.getenv("HV_NAV_BODY") == "1" and self._p._body_blocked(xy, tol, known):
                data = dict(error="The base alone has a route. The current arms or payload do not.",
                            arm_posture_blocks=True, **self._p.state["body"])
                if route:
                    col, row = board._pixel(route[-1][:2])
                    data["closest"] = dict(row=row, col=col, yaw_deg=round(math.degrees(route[-1][2]), 1),
                                           short_m=round(math.dist(route[-1][:2], xy), 2))
                return ToolResult(data=data)
            return ToolResult(data={"error": "No complete SLAM route to that pixel. Choose another."})
        return self._drive(xy, yaw_deg)

    @tool
    def continue_navigation(self) -> ToolResult:
        """Resume the paused world target on the updated SLAM map until the next review or arrival."""
        if self._target is None:
            return ToolResult(data={"error": "No paused route. Select a new point with get_bev."})
        return self._drive(*self._target)

    @tool
    def declare_payload(self, arm: Literal["left", "right"], state: Literal["empty", "held"]) -> ToolResult:
        """Declare one hand empty to stop filtering, or held to rebuild from head RGB-D on movement.
        Does not move or actuate the gripper. A declaration alone cannot prove attachment.
        """
        hands = self._p.state.get("hands")
        if not hands:
            return ToolResult(data={"error": "Payload declarations require SAM 3."})
        unverified = state == "held" and not hands[arm]["grasped"]
        if unverified and "evidence" not in hands[arm]:
            return ToolResult(data={"error": "Fingers open or closed on air.", "hands": hands})
        updated = self._p.env.declare_payload(arm, state)
        if unverified:
            return ToolResult(data=dict(step=self._frame["step"], arm=arm, declared=state, hands=updated,
                                        status="declared_unverified", evidence=updated[arm]["evidence"]))
        return ToolResult(data=dict(step=self._frame["step"], arm=arm, declared=state, hands=updated))

    @tool
    def inspect_hands(self) -> ToolResult:
        """Move both hands forward and apart while holding wrist orientations and finger commands.
        Use in clear space. Returns head and both wrists, measured target errors and peak rotation.
        """
        import numpy as np
        from scipy.spatial.transform import Rotation

        p = self._p
        if "hands" not in p.state:
            return ToolResult(data={"error": "Hand inspection requires SAM 3."})
        plan = p.env.inspection_plan()
        start = p.state["step"]
        initial = {a: Rotation.from_quat(pose[3:]) for a, pose in p.state["eef_in_base"].items()}
        peak = dict.fromkeys(initial, 0.)
        self._target = None
        for row in plan["trajectory"]:
            if p.state["finished"]:
                break
            p._step(arm_left=row[:7], arm_right=row[7:])
            for arm, pose in p.state["eef_in_base"].items():
                delta = Rotation.from_quat(pose[3:]) * initial[arm].inv()
                peak[arm] = max(peak[arm], round(math.degrees(delta.magnitude()), 3))
        errors = {arm: round(float(np.linalg.norm(np.array(xyz) - p.state["eef_in_base"][arm][:3])), 4)
                  for arm, xyz in plan["targets"].items()}
        return ToolResult(data=dict(steps=p.state["step"] - start, target_error_m=errors, peak_rotation_deg=peak))

    @tool
    def manipulate(self, mode: Literal["arm", "body"] = "arm",
                   max_chunks: Annotated[int, Field(ge=1, le=40)] = 8, target: str | None = None) -> ToolResult:
        """Run pi0.5 on the live task instruction for up to max_chunks of 16 steps. Arm limits base drift.
        Body permits full policy motion. Optional target is a graph ID for logging your intent only.
        Check success, grippers and images when it returns.
        """
        return self._manipulate(mode, max_chunks, target)

    def _manipulate(self, mode, max_chunks, target):
        if target is not None and target not in self.scene.evidence:
            return ToolResult(data={"error": "Use a known target node ID or omit target."})
        start = self._p.state
        handoff = dict(step=start["step"], base_pose=start["base_pose"], tracking=start["slam"]["tracking"],
                       target=self._node_pose(target) if target else None, grippers=start["gripper_width"])
        self._target = None
        skill = self._p.pi05_arm if mode == "arm" else self._p.pi05_skill
        result = skill(prompt=self._p.instruction, max_chunks=max_chunks)
        result.data["handoff"] = handoff
        return result

    def solved(self) -> bool:
        return bool(self._p.env.get_state()["success"])

    def evaluation_metrics(self, *, success: bool | None) -> dict:
        return self._p.env.get_result()


def _robot_frame(text: str) -> str:
    return text.replace("world-frame", "robot-frame").replace("World-frame", "Robot-frame").replace("world frame", "robot frame")


# HV_ARM_KEEP_WRIST=1, added to move_to and move_delta. It names no frame, so _robot_frame leaves it as it is.
KEEP_WRIST = ("A hand you have stated as holding stops once its wrist has turned more than one servo step takes back "
              "(about 6 degrees); wrist_turn_deg reports the turn. Then choose a closer stance or a shorter move.")


class AgentJudge:
    """HV_AGENT_JUDGE=1 mixin. The Agent keeps a subtask checklist, judges every pi0.5 call itself and
    may finish a step with the first HarnessVLA's scripted arm and gripper tools."""

    _FREE = (*UnifiedToolkit._FREE, "set_subtasks", "judge_manipulation", "back_project_batch")
    _HAND = ("move_to", "move_delta", "set_gripper", "declare_payload")
    inspect_hands = None  # move_to and move_delta bring a hand into view, and they return both wrists

    def __init__(self, **kwargs):
        self._subtasks = []
        self._pending = None
        self._judge_lock = threading.Lock()
        super().__init__(**kwargs)
        for name in ("move_to", "move_delta", "set_gripper"):  # names, arguments and texts unchanged
            inner = getattr(self._p, name)
            own = inner.with_handler(partial(self._own, inner))
            if base_frame():  # the same tools, described in the frame they now work in
                own = replace(own, description=_robot_frame(own.description),
                              _input_schema=json.loads(_robot_frame(json.dumps(own._input_schema))))
            if keep_wrist() and name != "set_gripper":
                own = replace(own, description=f"{own.description} {KEEP_WRIST}")
            self.add_tool(own)

    def _own(self, inner, **kwargs):
        result = inner(**kwargs)
        self._target = self._preview = self._decision = self._arrival = None
        state = self._p.state
        # An open gripper holds nothing, whatever was stated before.
        self._state_hands({arm: "empty" for arm in state["gripper_width"]
                           if state["hold_action"][self._p._idx[f"gripper_{arm}"][0]] > 0})
        self._record(inner.name, **kwargs, result=result.data)
        return result

    def _checklist(self):
        return dict(subtasks=[dict(s) for s in self._subtasks], pending_judgment=self._pending)

    def _record(self, event, **details):
        with (self.scene.folder / "subtasks.jsonl").open("a") as stream:
            print(json.dumps(dict(event=event, step=self._p.state["step"], **details), ensure_ascii=False),
                  file=stream)

    def execute_tool(self, name, input_dict):
        # The base lock is not reentrant. Hold a second one so this check and the dispatch stay together.
        with self._judge_lock:
            tool = self._tools.get(name)
            if (self._pending and tool is not None and not tool.readonly
                    and name not in ("update_scene_graph", "judge_manipulation")):
                return ToolResult(data=dict(error="Call judge_manipulation for the last manipulate first.",
                                            pending_judgment=self._pending))
            return super().execute_tool(name, input_dict)

    def _observation(self, *, wrists=False):
        result = super()._observation(wrists=wrists)
        result.data.update(self._checklist())
        if self._p.state["slam"]["tracking"]:
            # The frame of the arm tools: detections[].xyz, so a hand and its target subtract directly, or with
            # HV_BASE_FRAME=1 the robot's base.
            result.data["hand_xyz"] = {arm: [round(v, 3) for v in self._p._hand(arm)[:3]] for arm in ("left", "right")}
        return result

    def _state_hands(self, said):
        """Pass the Agent's statements to the map filter. Returns an error text, or None."""
        hands = self._p.state.get("hands") or {}
        for arm, state in said.items():
            if hands and state == "holding" and hands[arm]["command"] == "open":
                return f"The {arm} gripper command is open, so that hand cannot be holding anything."
        for arm, state in said.items():
            if hands and hands[arm]["declared"] != state:
                hands = self._p.env.declare_payload(arm, "held" if state == "holding" else "empty")
        return None

    @tool(readonly=True)
    def read_scene_graph(self) -> ToolResult:
        """Recover your episode progress, subtask checklist and stable IDs. Geometry stays in the
        observation evidence.
        """
        result = super().read_scene_graph()
        result.data.update(self._checklist())
        return result

    @tool
    def set_subtasks(self, subtasks: list[str]) -> ToolResult:
        """Define or revise your ordered checklist, 1 to 30 short subtasks. IDs are 1-based positions.
        An entry whose text is unchanged keeps its done flag and attempts.
        """
        names = [name.strip() for name in subtasks]
        if not 1 <= len(names) <= 30 or len(set(names)) < len(names) or any(not 1 <= len(n) <= 120 for n in names):
            return ToolResult(data={"error": "Give 1 to 30 distinct subtasks of at most 120 characters each."})
        old = {entry["name"]: entry for entry in self._subtasks}
        self._subtasks = [dict(id=i, name=name, done=old.get(name, {}).get("done", False),
                               attempts=old.get(name, {}).get("attempts", 0)) for i, name in enumerate(names, 1)]
        self._record("set", subtasks=self._subtasks)
        return ToolResult(data=self._checklist())

    @tool
    def manipulate(self, subtask: int, mode: Literal["arm", "body"] = "arm",
                   max_chunks: Annotated[int, Field(ge=1, le=40)] = 8, target: str | None = None,
                   skip_head_check: bool = False, skip_reason: str | None = None) -> ToolResult:
        """Start pi0.5 with the original instruction for one checklist subtask, named by its id.
        No torso adjustment. Arm limits only the base. Associate target with a current head detection
        first. For an intentional exception provide skip_head_check=true and skip_reason. When it
        returns, judge the outcome from the images with judge_manipulation before any further motion.
        """
        if not 1 <= subtask <= len(self._subtasks):
            return ToolResult(data=dict(error="Name a subtask id from your checklist. Write it with set_subtasks.",
                                        **self._checklist()))
        result = super().manipulate(mode=mode, max_chunks=max_chunks, target=target,
                                    skip_head_check=skip_head_check, skip_reason=skip_reason)
        if result.data.get("steps_applied"):
            entry = self._subtasks[subtask - 1]
            entry["attempts"] += 1
            self._pending = dict(subtask=subtask, name=entry["name"], attempt=entry["attempts"])
            self._record("attempt", **self._pending, mode=mode, target=target)
            result.data["subtask"] = subtask
        return result

    @tool
    def judge_manipulation(self, success: bool, left: Literal["holding", "empty"],
                           right: Literal["holding", "empty"], note: str | None = None,
                           subtask: int | None = None) -> ToolResult:
        """Judge the manipulate call that just returned, from the head and wrist images. success says
        whether the subtask you named is now complete. left and right say what each hand holds. The
        statements steer the map filter and the torso hand-height guard. They never move a gripper.
        With no call waiting, give subtask to judge your own arm and gripper work on it.
        """
        judged = self._pending
        if not judged:
            if subtask is None or not 1 <= subtask <= len(self._subtasks):
                return ToolResult(data=dict(error="No manipulate call is waiting. To judge your own arm and "
                                                  "gripper work, give its subtask id.", **self._checklist()))
            judged = dict(subtask=subtask, name=self._subtasks[subtask - 1]["name"], own=True)
        said = dict(left=left, right=right)
        error = self._state_hands(said)
        if error:
            return ToolResult(data=dict(error=error, **self._checklist()))
        entry = self._subtasks[judged["subtask"] - 1]
        entry["done"] = success
        self._record("judgment", **judged, success=success, hands=said, note=(note or "")[:400])
        self._pending = None
        return ToolResult(data=dict(step=self._frame["step"], judged=dict(entry), **self._checklist()))

    @tool(readonly=True)
    def back_project_batch(self, pixels: Annotated[list[Annotated[list[int], Field(min_length=2, max_length=2)]],
                                                   Field(min_length=1, max_length=50)],
                           camera: Literal["head", "left_wrist", "right_wrist"] = "head") -> ToolResult:
        """Measure where pixels of the current frame are in 3D, in the frame of hand_xyz and the arm tools.
        pixels are [x, y] on that camera's 224x224 grid, as in observe(point) and the detection boxes.
        Sample 3 to 8 pixels on one surface and read summary.median_xyz. A depth hole comes back invalid.
        """
        # The first HarnessVLA's tool, on this frame's recorded depth. It takes [row, col].
        result = behavior_tools.back_project_batch([[y, x] for x, y in pixels], step=self._frame["record"],
                                                   camera=camera, state=self._state)
        if base_frame():
            import numpy as np
            from scipy.spatial.transform import Rotation

            # Out of the map and into the robot's base frame, by the pose this frame was mapped with.
            pose = np.asarray(self._p.state["base_frame"])
            turn = Rotation.from_quat(pose[3:]).inv()
            points = []
            for item in result.data.get("results", ()):
                xyz = item.pop("world_xyz")
                item["robot_xyz"] = xyz and [round(float(v), 4) for v in turn.apply(np.subtract(xyz, pose[:3]))]
                points += [item["robot_xyz"]] if xyz else []
            if points:
                result.data["summary"]["median_xyz"] = [round(float(v), 4) for v in np.median(points, axis=0)]
        for item in result.data.get("results", ()):
            item["pixel"] = item["pixel"][::-1]
        if "step" in result.data:
            result.data["step"] = self._frame["step"]
        return result

    @tool
    def declare_payload(self, arm: Literal["left", "right"], state: Literal["empty", "holding"]) -> ToolResult:
        """Correct what one hand holds between manipulations. empty stops map filtering for that hand.
        holding seeks a head template that must then move with the hand. Does not move or actuate
        the gripper.
        """
        if not self._p.state.get("hands"):
            return ToolResult(data={"error": "Payload declarations require SAM 3."})
        error = self._state_hands({arm: state})
        if error:
            return ToolResult(data={"error": error})
        return ToolResult(data=dict(step=self._frame["step"], arm=arm, declared=state, hands=self._p.state["hands"]))


class PostureToolkit(UnifiedToolkit):
    """Opt-in tool surface. An unchanged legacy session never sees posture tools or parameters."""

    def __init__(self, **kwargs):
        self._task_name = kwargs["task_name"]
        self._preview = None
        self._decision = None
        self._arrival = None
        self._preview_seq = 0
        super().__init__(**kwargs)

    def _audit(self, event, **details):
        with (self.scene.folder / "postures.jsonl").open("a") as stream:
            print(json.dumps(dict(event=event, step=self._p.state["step"], arrival=self._arrival, **details),
                             allow_nan=False), file=stream)

    def _torso(self):
        from robots.behavior.torso import describe

        return describe(self._p.state["trunk_qpos"], self._frame["camera"])

    def _drive(self, xy, yaw_deg=None):
        result = super()._drive(xy, yaw_deg)
        self._decision = self._preview = None
        self._arrival = self._p.state["step"] if result.data.get("reason") == "arrived" else None
        if self._arrival is not None:
            self._audit("arrived", xy=xy, yaw_deg=yaw_deg)
        return result

    def _box(self, node):
        # Identity is the Agent's current visual association, never a simulator instance lookup.
        ev = self.scene.evidence.get(node)
        if ev and ev["record"] == self._frame["record"] and ev["step"] == self._frame["step"]:
            return ev["box"]
        return None

    @tool(readonly=True)
    def preview_posture(self, target: str, target_row: float | None = None) -> ToolResult:
        """Estimate head pixels for a committed graph node without moving. Row 0 is top, 223 bottom.
        Positive tilt raises the view. Geometry does not predict occlusion or arm reach.
        """
        from robots.behavior.torso import REFERENCES, preview

        ev = self.scene.evidence.get(target)
        if ev is None:
            return ToolResult(data={"error": "Select an existing node."})
        if target_row is not None and not 0 <= target_row <= 223:
            return ToolResult(data={"error": "target_row must be in [0,223]."})
        if not self._p.state["slam"]["tracking"]:
            return ToolResult(data={"error": "SLAM is not tracking."})
        label = self.scene.nodes[target]["label"]
        ref = REFERENCES.get(label) if self._task_name == "picking_up_trash" else None
        row = 175. if target_row is None else target_row
        choices = preview(self._p.state, self._frame["camera"], ev["xyz"], ref, row, self._p._grasped(),
                          self._p.torso_limits)
        self._preview_seq += 1
        for i, item in enumerate(choices):
            item["candidate_id"] = f"p{self._preview_seq}-{i}"
        self._preview = dict(step=self._frame["step"], target=target, evidence_step=ev["step"],
                             stale=ev["step"] != self._frame["step"], target_row=row, candidates=choices,
                             current_box_xyxy=self._box(target), reference_p10_p50_p90=ref,
                             note="Evidence may be stale. Feasible checks held-hand height only. "
                                  "Check measured torso and head view after adjusting.")
        self._audit("preview", preview=self._preview)
        return ToolResult(data=self._preview)

    @tool
    def adjust_torso(self, reason: str, candidate_id: str | None = None, crouch: float | None = None,
                     tilt_deg: float | None = None) -> ToolResult:
        """Select a preview ID or give both crouch and tilt_deg. Briefly justify the choice.
        'current' candidates preserve all commands. Use 'replan' to decline the set and pick another BEV point.
        """
        from robots.behavior.torso import joints

        step = self._frame["step"]
        choices = self._preview if self._preview and self._preview["step"] == step else None
        if not reason.strip():
            return ToolResult(data={"error": "Give a reason for this choice."})
        if candidate_id is not None:
            if crouch is not None or tilt_deg is not None or not choices:
                return ToolResult(data={"error": "Use one current preview ID, or pass both coordinates alone."})
            if candidate_id == "replan":
                self._audit("replan", reason=reason, target=choices["target"])
                self._decision = self._preview = self._arrival = None
                return ToolResult(data={"reason": "replan", "steps": 0, "next": "get_bev"})
            pick = next((x for x in choices["candidates"] if x["candidate_id"] == candidate_id), None)
            if pick is None:
                return ToolResult(data={"error": "Stale or invalid candidate. Preview this frame again."})
            if not pick["feasible"] and pick["kind"] != "current":
                return ToolResult(data={"error": "eef_height_guard", "candidate": pick, "steps": 0})
            crouch, tilt_deg = pick["crouch"], pick["tilt_deg"]
        else:
            if crouch is None or tilt_deg is None:
                return ToolResult(data={"error": "Supply both crouch and tilt_deg."})
            pick = dict(kind="explicit", crouch=crouch, tilt_deg=tilt_deg)
        decision = dict(step=step, target=choices["target"] if choices else None, selected=pick, reason=reason[:400])
        if pick["kind"] == "current":
            result = ToolResult(data={"ok": True, "reason": "kept", "steps": 0, "torso": self._torso()})
        else:
            try:
                joints(crouch, math.radians(tilt_deg))
            except ValueError as exc:
                return ToolResult(data={"error": str(exc)})
            self._target = None
            result = self._p.set_torso(crouch, math.radians(tilt_deg), self._frame["camera"])
        self._decision = decision if result.data["ok"] else None
        self._audit("decision", choice=decision, result=result.data)
        result.data["decision"] = decision
        return result

    @tool
    def manipulate(self, mode: Literal["arm", "body"] = "arm",
                   max_chunks: Annotated[int, Field(ge=1, le=40)] = 8, target: str | None = None,
                   skip_head_check: bool = False, skip_reason: str | None = None) -> ToolResult:
        """Start pi0.5 with the original instruction. No torso adjustment. Arm limits only the base.
        Associate target with a current head detection first. For an intentional exception provide
        skip_head_check=true and skip_reason, for example when carrying an object between views.
        """
        from robots.behavior.torso import describe

        if target is not None and target not in self.scene.evidence:
            return ToolResult(data={"error": "Use a known graph node."})
        if skip_head_check and not (skip_reason or "").strip():
            return ToolResult(data={"error": "Give skip_reason to bypass the head view check."})
        box = self._box(target)
        before = self._torso()
        if target and not box and not skip_head_check:
            self._audit("rejected", target=target, reason="target_not_in_head_view")
            return ToolResult(data=dict(error="target_not_in_head_view", target=target, torso=before,
                                        hint="Check the target in the head view or choose another approach."))
        extra = dict(torso=before, head_box_xyxy=box, skip_head_check=skip_head_check,
                     skip_reason=skip_reason, posture_decision=self._decision)
        index = getattr(self, "_phase_index", None)
        if index and self._phase_checks:
            sig = self._signature()
            label = self.scene.nodes[target]["label"] if target else None
            entry = index.assess(label, sig)
            if entry.get("warn") and not (skip_reason or "").strip():
                self._audit("phase_warning", target=target, entry=entry, signature=sig)
                return ToolResult(data=dict(error="phase_state_mismatch", steps=0, target=target,
                                            entry=entry, state=sig, hint="Check wrists or give skip_reason."))
            extra["entry_check"] = dict(entry, state=sig)
        result = self._manipulate(mode, max_chunks, target)
        result.data["handoff"].update(extra)
        if index and self._phase_checks:
            check = index.exit_check(entry, sig, self._panel())
            result.data["exit_check"] = check
            self._audit("exit_check", target=target, entry=entry, exit_check=check)
        result.data["end_torso"] = describe(self._p.state["trunk_qpos"])
        self._arrival = self._preview = None
        return result


class TaskIclToolkit(PostureToolkit):
    """Expose the training reference only in a session with a matching task book."""

    def __init__(self, **kwargs):
        from robots.behavior.phase_state import PhaseIndex, ReleaseHistory, enabled, panel_enabled
        from robots.behavior.task_icl import task_book

        self._phase_checks = enabled()
        self._phase_index = PhaseIndex(task_book(kwargs["task_name"])) if panel_enabled() else None
        self._releases = ReleaseHistory()
        super().__init__(**kwargs)

    def _panel(self):
        current = self._p.state
        return {arm: state["evidence"] for arm, state in current.get("hands", current.get("grip_panel", {})).items()}

    def _capture(self, log):
        record = super()._capture(log)
        if self._phase_index:
            self._releases.update(self._panel())
        return record

    def _signature(self):
        from robots.behavior.phase_state import signature

        return signature(self._panel(), self._releases.placed)

    @tool(readonly=True)
    def query_demo(self, phase: int, hands: Literal["empty", "L", "R", "LR", "unknown"],
                   skill: str | None = None, payload: str | None = None) -> ToolResult:
        """Look up one numbered manipulation phase. Use observed grip sides, or unknown if uncertain.
        For alternatives, supply the exact skill name. Optional payload format L=object,R=object.
        A check_hands or check_payload response calls for rechecking the previous exit and current views.
        """
        from robots.behavior.task_icl import lookup, task_book

        if self._phase_index:
            data = self._phase_index.query(phase, hands, skill, payload, self._signature())
        else:
            data = lookup(task_book(self._task_name), phase, hands, skill, payload)
        self._audit("query_demo", query=data)
        return ToolResult(data=data)


class ArmHandoffToolkit(TaskIclToolkit):
    """Opt-in manual posture tools, separate from the phase-only comparison."""

    @tool(readonly=True)
    def query_demo_poses(self, phase: int, hands: Literal["empty", "L", "R", "LR", "unknown"],
                         skill: str | None = None, payload: str | None = None,
                         edge: Literal["L_close", "R_close", "L_open", "R_open"] | None = None,
                         xy_m: list[float] | None = None, offset: int = 0) -> ToolResult:
        """Browse three real skill-start poses per page (offset 0, 3, ...), typical first.
        hands is the entry grip. Optional edge selects a recorded event, never commands a gripper.
        Give edge and xy_m=[forward_m,left_m] to sort by hand position at that event in the start base frame.
        Compare the current torso and arms with each example. Nothing moves.
        """
        from robots.behavior.task_icl import lookup_poses, task_book

        data = lookup_poses(task_book(self._task_name), phase, hands, skill, payload, edge, xy_m, offset)
        if data.get("candidates"):
            torso = self._torso()
            q = self._p.state.get("arm_qpos")
            for pose in data["candidates"]:
                delta = dict(crouch=round(pose["crouch"] - torso["crouch"], 5),
                             tilt_deg=round(pose["tilt_deg"] - torso["tilt_deg"], 3))
                if q is not None:
                    delta.update(left_l2_rad=round(math.dist(pose["left_rad"], q[:7]), 4),
                                 right_l2_rad=round(math.dist(pose["right_rad"], q[7:]), 4))
                pose["from_current"] = delta
        self._audit("query_demo_poses", query=data)
        return ToolResult(data=data)

    @tool
    def adjust_arms(self, left_rad: list[float] | None = None, right_rad: list[float] | None = None) -> ToolResult:
        """Move one or both arms to seven absolute joint angles each. You choose the sides and values.
        Hold the other arm, torso and BOTH gripper commands. Check clearance and payloads before moving.
        No obstacle planner. Review the resulting posture and wrist images before the next action.
        """
        from robots.behavior.arms import move_arms

        data = move_arms(self._p, left_rad, right_rad)
        if data.get("steps"):
            self._target = self._preview = self._decision = self._arrival = None
            self._audit("adjust_arms", left_rad=left_rad, right_rad=right_rad, result=data)
        return ToolResult(data=data)


class BodyNavToolkit:
    """HV_NAV_BODY mixin. Routes use the measured arms and payload. The Agent may fold arms before driving."""

    @tool
    def tuck_arms(self, arms: Literal["left", "right", "both"] = "both") -> ToolResult:
        """Fold the chosen empty arm(s) to this episode's starting joint angles, the compact pose every
        demonstration begins with. The other arm, the torso and BOTH gripper commands hold.
        No obstacle planner: check clearance first, then the wrist views.
        """
        from robots.behavior.arms import move_arms

        held = self._p._grasped()
        busy = [arm for arm in ("left", "right") if arms in (arm, "both") and held[arm] is not False]
        if busy:
            return ToolResult(data=dict(error="tuck_arms folds an empty hand only. Holding or not stated: "
                                              f"{', '.join(busy)}."))
        home = self._p.state["arm_home"]
        data = move_arms(self._p, home[:7] if arms != "right" else None, home[7:] if arms != "left" else None)
        if data.get("steps"):
            self._target = self._preview = self._decision = self._arrival = None
            self._audit("tuck_arms", arms=arms, result=data)
        return ToolResult(data=dict(data, **self._p.state["body"]))


class KnownNavToolkit:
    """HV_NAV_KNOWN mixin. Each navigation plan keeps out of the boxes of known nodes with no relation, except
    those the Agent names in ignore. The map takes points from 7 cm up only, and no laser beam clears a low column."""

    _ignore = ()

    def _known(self):
        return [[e["lo"], e["hi"]] for key, e in self.scene.evidence.items()
                if "lo" in e and not self.scene.nodes[key]["relation"] and key not in self._ignore]

    @tool
    def navigate_bev(self, map_step: int, row: int, col: int, yaw_deg: float | None = None,
                     ignore: list[str] | None = None) -> ToolResult:
        """Drive to a reachable BEV pixel. Optional final heading in degrees (-180..180, right 0, up 90)
        selects a precise handoff pose. Omitting it keeps regular exploration navigation. ignore names the
        graph IDs the route may pass over: the object you drive up to and anything you hold.
        """
        if any(key not in self.scene.nodes for key in ignore or ()):
            return ToolResult(data={"error": "Name only graph node IDs in ignore."})
        kept, self._ignore = self._ignore, ignore or ()
        result = super().navigate_bev(map_step=map_step, row=row, col=col, yaw_deg=yaw_deg)
        if "error" in result.data:
            self._ignore = kept  # Not driven: a paused route resumes with its own ignore.
        return result
