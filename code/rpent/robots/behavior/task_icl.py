"""Read-only references shared by the offline compiler and unified planner."""

import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

from robots.behavior.gripper import grip_settings


def task_book(task):
    return _load(Path(os.environ["HV_TASK_ICL"]).resolve(), task, tuple(grip_settings().items()))


@lru_cache(maxsize=1)
def _load(path, task, settings):
    if path.is_dir():
        index = json.loads((path / "index.json").read_text())
        if task not in index:
            raise ValueError(f"Missing training reference for {task} at {path}")
        path = path / f"task-{index[task]:04d}.json"
    book = json.loads(path.read_text())
    if book.get("schema") != 1 or not task or book.get("task") != task or not book.get("episodes"):
        raise ValueError(f"Incompatible training reference for {task} at {path}")
    if book.get("grip_mode") != dict(settings).get("grip_mode") or any(
        book.get(k, .005 if k == "grip_min_m" else None) != v for k, v in settings
    ):
        raise ValueError(f"Rebuild {path} with the same HV_THIN_GRIP and HV_GRIP_TRISTATE settings as the agent")
    return book


def intro(book):
    n, top = book["episodes"], book["modes"][0]["count"]
    common = Counter(book["pickups_before_place"]).most_common(1)
    pattern = ""
    if common:
        count, support = common[0]
        noun = "pickup" if int(count) == 1 else "pickups"
        pattern = f"Observed {count} {noun} before the first placement in {support}/{n} episodes. "
    chain = []
    for i, r in enumerate(book["example"], 1):
        move = r["move"] + " / " if r["move"] else ""
        chain.append(f"{i}. {move}{r['skill']} [{r['held_hint']}→{r['after']}]")
    return (
        f"{book['task']} | {n} training episodes. Example {book['example_episode']}. "
        f"Manipulation order occurs {top}/{n} times. {pattern}Hand labels estimate grip only (L left, R right). "
        "Check current views and payload identity before changing phase. Move annotations suggest boundaries. "
        "Consult the matching phase before choosing a stance, on a grip change or after stalled progress. "
        "A chunk cap alone does not end a skill.\n" + "\n".join(chain)
    )


def _group(book, phase, hands, skill, payload):
    choices = book["phases"].get(str(phase), {})
    result = dict(task=book["task"], phase=phase, hands=hands)
    if not choices:
        return dict(result, status="unknown_phase"), None
    if skill is None and len(choices) == 1:
        skill = next(iter(choices))
    if skill not in choices:
        ranked = Counter({k: sum(v["n"] for v in groups.values()) for k, groups in choices.items()})
        return dict(result, status="choose_skill", alternatives=ranked.most_common(5)), None
    groups = choices[skill]
    result.update(skill=skill, observed={k: g["n"] for k, g in groups.items()})
    if hands == "unknown" or hands not in groups:
        hint = "Verify wrists, the held object and the previous skill's exit."
        return dict(result, status="check_hands", hint=hint), None
    g = groups[hands]
    if payload is not None and payload not in g["held_hint"]:
        return dict(result, status="check_payload", expected=Counter(g["held_hint"]).most_common(3)), None
    return result, g


def lookup_poses(book, phase, hands, skill=None, payload=None, edge=None, xy_m=None, offset=0):
    """Page through real skill starts. Optional distances use the same side and gripper event only."""
    result, group = _group(book, phase, hands, skill, payload)
    if group is None:
        return result
    if "poses" not in group:
        return dict(result, status="rebuild_pose_index")
    if offset < 0 or (xy_m is not None and (not edge or len(xy_m) != 2 or not all(map(math.isfinite, xy_m)))):
        return dict(result, status="invalid_query", hint="Use offset >= 0. For xy_m give an edge and [forward, left].")
    poses = [
        p for p in group["poses"]
        if (payload is None or p["payload"] == payload) and (edge is None or edge in p["edge_xy_m"])
    ]
    if xy_m is not None:
        poses = sorted(
            (dict(p, distance_m=math.dist(p["edge_xy_m"][edge], xy_m)) for p in poses),
            key=lambda p: p["distance_m"],
        )
    elif 1 < len(poses) < group["n"]:
        # Recenter after selecting a hand or payload so the other branch cannot bias the order.
        def joints(p):
            return [*p["left_rad"], *p["right_rad"], *p["trunk_rad"]]

        center = list(map(median, zip(*(joints(p) for p in poses))))
        poses.sort(key=lambda p: math.dist(joints(p), center))
    return dict(
        result, status="poses" if poses else "no_matches", group_n=group["n"], matches=len(poses),
        order="distance_m" if xy_m is not None else "distance_to_group_median_rad",
        payload=payload, edge=edge, xy_m=xy_m, offset=offset, candidates=[p.copy() for p in poses[offset:offset + 3]],
        note="Skill starts. eef_xyz_m is left then right. Edge XY is the hand at a gripper command in "
             "the start base frame (+forward,+left). Check object geometry and clearance separately.",
    )


def lookup(book, phase, hands, skill=None, payload=None):
    """Return a small, non-executing reference. Never silently substitute a different grip pattern."""
    result, g = _group(book, phase, hands, skill, payload)
    if g is None:
        return result
    result.update(
        n=g["n"],
        held_hint=Counter(g["held_hint"]).most_common(3),
        after=g["after"],
        next=Counter(g["next"]).most_common(3),
        move_before=Counter(g["navigation"]).most_common(3),
    )
    if g["n"] < 5:
        return dict(result, status="example_only", episode=g["example"]["episode"])
    result.update(
        status="reference",
        quantiles="P10/P50/P90",
        max_xy_m=g["max_xy_m"],
        max_yaw_deg=g["max_yaw_deg"],
        clip_fraction=g["clip_fraction"],
        duration_s=g["duration_s"],
        closed_commands=g["start"]["closed"],
    )
    if "transit" in g and g["transit"]["n"] >= 5:
        result["transit"] = dict(hands=g["transit"]["hands"], median_eef_xyz_m=g["transit"]["eef_xyz_m"][1])
    for when in ("arrival", "start"):
        if when not in g or g[when]["n"] < 5:
            continue
        result[when] = {k: g[when][k] for k in ("n", "crouch", "tilt_deg")}
        result[when]["edge_xy_m"] = {
            edge: dict(n=values[when]["n"], xy=[p[:2] for p in values[when]["xyz"]])
            for edge, values in g["edges"].items()
            if when in values and values[when]["n"] >= 5
        }
    result["note"] = (
        "Hand at gripper command in the indicated base frame (+forward,+left). Object center may differ. "
        "Check visibility, identity and clearance. clip_fraction is the share exceeding arm base limits."
    )
    return result
