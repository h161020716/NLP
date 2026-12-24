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
"""BEHAVIOR-1K tool schemas and handlers backed by the run's ``EnvState``.

Ported from ``robots/robocasa/tools.py``: every step records the robot state,
the camera images and a per-pixel world map per camera; the perception tools
read those maps. Nothing recorded here is simulator ground truth about objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from robots.behavior.primitives import BehaviorPrimitives
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult
from rpent.tools.base import tool

CAMERAS = ("head", "left_wrist", "right_wrist")
Camera = Literal["head", "left_wrist", "right_wrist"]
# World maps are megabytes each; only the latest steps are worth keeping on disk.
_KEEP_WORLD_MAPS = 25


def dump_state(
    primitives: BehaviorPrimitives, env_state: EnvState, log: dict | None = None
) -> StepRecord:
    """Record one observation: robot state, the three camera frames and their world maps."""
    raw = primitives.env.get_state()
    log = log or {}
    with env_state.record_step(
        state={
            "base_pose": raw["base_pose"],
            **({"slam": raw["slam"]} if "slam" in raw else {}),
            "eef_pos": {arm: pose[:3] for arm, pose in raw["eef_pose"].items()},
            "gripper_width": raw["gripper_width"],
            **({"trunk_qpos": raw["trunk_qpos"]} if "trunk_qpos" in raw else {}),
            "step": raw["step"],
            "max_steps": raw["max_steps"],
        },
        terminated=raw["terminated"],
        truncated=raw["truncated"],
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={"task_language": primitives.instruction, "success": raw["success"]},
    ) as step_idx:
        for camera in CAMERAS:
            env_state.save(
                f"{camera}.png", primitives.env.render_camera(camera), step=step_idx
            )
            env_state.save(
                f"{camera}_world.npz", primitives.env.world_map(camera), step=step_idx
            )
        env_state.prune_artifacts(
            tuple(f"{camera}_world.npz" for camera in CAMERAS),
            step=step_idx,
            keep_last=_KEEP_WORLD_MAPS,
        )
    return env_state.get(step_idx)


def _xyz(point) -> list[float]:
    return [round(float(v), 4) for v in point[:3]]


def _load_world_map(state: EnvState, step: int | None, camera: str):
    """Return (step index, world map) or (None, error text)."""
    if camera not in CAMERAS:
        return None, f"bad camera '{camera}' (use head, left_wrist, or right_wrist)"
    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return None, f"state step not available: {exc}"
    name = f"{camera}_world.npz"
    try:
        return record.step_idx, state.load(name, step=record.step_idx)
    except Exception as exc:
        return None, f"{name} not found for step {record.step_idx} (only the latest {_KEEP_WORLD_MAPS} steps keep world maps): {exc}"


# ---- tool handlers (perception tools read the recorded EnvState) ----


@tool(readonly=True, exclude=("state",))
def view_env_state(step: int | None = None, *, state: EnvState) -> ToolResult:
    """Read step NN from states.json + the matching state images in the output dir. If step is null, returns the latest entry. Each entry contains the robot state (base_pose [x, y, yaw], eef_pos per arm in the world frame, gripper_width per arm, step / max_steps), task_language, the terminated / truncated flags, success, and log. Embeds the head, left_wrist and right_wrist PNGs (224x224 each) as multimodal image content blocks. Use the head image for pixel back-projection and for checking the floor ahead; use the wrist images for close-range details near each gripper.

    Args:
        step: Step number; 0 = initial. Null = latest.
    """
    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})
    images, listed = [], []
    for camera in CAMERAS:
        name = f"{camera}.png"
        if name not in record.artifacts:
            continue
        try:
            images.append(state.load_bytes(name, step=record.step_idx))
        except FileNotFoundError:
            continue
        listed.append({"camera": camera, "artifact": name})
    return ToolResult(
        data={
            "step": record.step_idx,
            "task_language": record.extras.get("task_language", ""),
            "state": record.state,
            "terminated": record.terminated,
            "truncated": record.truncated,
            "success": record.extras.get("success", False),
            "log": {
                "command": record.command,
                "result": record.result,
                "elapsed_s": record.elapsed_s,
            },
            "images": listed,
        },
        images=images,
    )


@tool(readonly=True, exclude=("state",))
def back_project_batch(
    pixels: Annotated[
        list[Annotated[list[int], Field(min_length=2, max_length=2)]],
        Field(min_length=1, max_length=50),
    ],
    step: int | None = None,
    camera: Camera = "head",
    *,
    state: EnvState,
) -> ToolResult:
    """Back-project MULTIPLE pixels to world XYZ points in a single call. Loads the world map once and queries all pixels. Returns each pixel's world_xyz plus a summary with median_xyz across valid pixels.

    USE THIS for robust object localization: sample 3-8 pixels on the target object and read summary.median_xyz. Maximum 50 pixels per call. Pixels are [row, col] in the camera image as recorded (224x224 for every camera; row 0 = top).

    Args:
        pixels: List of [row, col] pixel coordinates (max 50)
        step: Depth / world-map step to use (default latest).
        camera: Camera to back-project from (default head).
    """
    nn, world_map = _load_world_map(state, step, camera or "head")
    if nn is None:
        return ToolResult(data={"error": world_map})
    h, w = world_map.shape[:2]
    results, valid = [], []
    for pixel in pixels:
        row, col = int(pixel[0]), int(pixel[1])
        error = None
        if not (0 <= row < h and 0 <= col < w):
            error = f"pixel ({row},{col}) out of bounds ({h}x{w})"
        elif (
            not np.isfinite(world_map[row, col]).all()
            or np.abs(world_map[row, col]).sum() <= 1e-6
        ):
            error = "invalid world xyz at pixel"
        xyz = None if error else _xyz(world_map[row, col])
        if xyz:
            valid.append(xyz)
        results.append(
            {"pixel": [row, col], "world_xyz": xyz, "valid": not error, "error": error}
        )
    summary: dict = {"valid_count": len(valid), "total_count": len(pixels)}
    if valid:
        summary["median_xyz"] = _xyz(np.median(valid, axis=0))
    return ToolResult(
        data={"results": results, "summary": summary, "step": nn, "camera": camera}
    )


@tool(readonly=True, exclude=("state",))
def query_world_map(
    z_min: float = 0.02,
    z_max: float = 0.30,
    x_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    y_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    camera: Camera = "head",
    min_cluster_size: int = 10,
    *,
    state: EnvState,
) -> ToolResult:
    """Query the latest world map by Z-range / XY region to find objects at specific heights. Loads the world map once, filters pixels by z_min <= z <= z_max, optionally restricts to x_range / y_range, then groups the matching pixels by image cell into clusters.

    TYPICAL USES:
    - z_min=0.02, z_max=0.30 -> things standing on the floor
    - z_min=-0.05, z_max=0.02 -> walkable floor in view
    - z_min=0.70, z_max=1.00 -> table / counter height
    - add x_range=[0,2], y_range=[-3,-1] to look only at one region

    Args:
        z_min: Minimum Z in meters (default 0.02).
        z_max: Maximum Z in meters (default 0.30).
        x_range: Optional X range [min, max] in meters; null = no filter.
        y_range: Optional Y range [min, max] in meters; null = no filter.
        camera: Camera world map to query (default head).
        min_cluster_size: Minimum sampled pixels per cluster to report (default 10).
    """
    nn, world_map = _load_world_map(state, None, camera or "head")
    if nn is None:
        return ToolResult(data={"error": world_map})
    z = world_map[:, :, 2]
    # Invalid depth is stored as an all-zero point.
    mask = (z >= z_min) & (z <= z_max) & (np.abs(world_map).sum(axis=2) > 1e-6)
    if x_range:
        mask &= (world_map[:, :, 0] >= x_range[0]) & (world_map[:, :, 0] <= x_range[1])
    if y_range:
        mask &= (world_map[:, :, 1] >= y_range[0]) & (world_map[:, :, 1] <= y_range[1])
    ys, xs = np.where(mask)
    h, w = world_map.shape[:2]
    grid = max(8, min(32, h // 32))
    cell_h, cell_w = max(1, h // grid), max(1, w // grid)
    cells: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y, x in zip(ys[::5].tolist(), xs[::5].tolist()):
        cells.setdefault((y // cell_h, x // cell_w), []).append((y, x))
    clusters = []
    for pixels in cells.values():
        if len(pixels) < min_cluster_size:
            continue
        points = np.array([world_map[y, x] for y, x in pixels])
        clusters.append(
            {
                "center_xyz": _xyz(np.median(points, axis=0)),
                "pixel_count": len(pixels),
                "bbox_xyz": {
                    "min": _xyz(points.min(axis=0)),
                    "max": _xyz(points.max(axis=0)),
                },
                "sample_pixels": [list(pixels[len(pixels) // 2])],
            }
        )
    clusters.sort(key=lambda cluster: -cluster["pixel_count"])
    return ToolResult(
        data={
            "clusters": clusters[:20],
            "summary": {
                "total_clusters": len(clusters[:20]),
                "total_pixels_matched": int(len(ys)),
            },
            "step": nn,
            "camera": camera,
        }
    )


@tool(readonly=True)
def finish(status: Literal["success", "failure", "stuck"], summary: str) -> ToolResult:
    """Declare the task finished. Call when success becomes true, when the step budget is spent (terminated or truncated), or when genuinely stuck after honest exploration. Provide a 1-3 sentence summary of what worked and what failed.

    Args:
        status: Task outcome classification.
        summary: 1-3 sentence summary of what worked / what failed.
    """
    return ToolResult(data={"_finish": True, "status": status, "summary": summary})


# ---- recipe export ----

_PRIMITIVE_ACTIONS = frozenset(
    {
        "move_to",
        "move_delta",
        "set_gripper",
        "release",
        "pi05_skill",
        "pi05_arm",
        "navigate_to",
        "move_base",
        "reset",
    }
)


def write_recipe_from_states(
    state: EnvState, recipe_tag: str, *, output_dir: Path | str | None = None
) -> str:
    """Export primitive commands, restricted to the winning attempt in exploration."""
    records = state.records()
    if output_dir is not None:
        if not records or not records[-1].extras.get("success", False):
            return ""
        last_reset = max(
            (
                record.step_idx
                for record in records
                if (record.command or {}).get("action") == "reset"
                and not (isinstance(record.result, dict) and record.result.get("error"))
            ),
            default=-1,
        )
        records = [record for record in records if record.step_idx > last_reset]
    commands = [
        record.command
        for record in records
        if isinstance(record.command, dict)
        and record.command.get("action") in _PRIMITIVE_ACTIONS
        and not (isinstance(record.result, dict) and record.result.get("error"))
    ]
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    destination = EnvState(Path(output_dir)) if output_dir is not None else state
    destination.save(recipe_name, commands, step=None)
    return recipe_name
