"""Compile annotated LeRobot v3 R1Pro training demos into read-only task and phase references.

Use PYTHONPATH=rpent. See research/task_icl.md for the query contract and limitations.
"""

import argparse
import csv
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from robots.behavior.gripper import WINDOW, classify, grasped, grip_settings, tri_enabled
from robots.behavior.operation_memory import review_memory
from robots.behavior.task_icl import intro, lookup
from robots.behavior.torso import decompose


@lru_cache
def categories():
    mapping = Path(__file__).resolve().parents[2] / "bddl3/bddl/generated_data/category_mapping.csv"
    if not mapping.is_file():
        return set()
    with mapping.open(newline="") as f:
        return {r["category"] for r in csv.DictReader(f)}


def category(name):
    # Only drop a model code if the remaining category exists. Keep e.g. wicker_basket intact.
    name = re.sub(r"_\d+$", "", name)
    stem = re.sub(r"_[a-z]{6}$", "", name)
    return stem if name not in categories() and stem in categories() else name


def object_names(skill):
    objects = (skill.get("object_id") or [[]])[0]
    primary = skill.get("manipulating_object_id") or objects or ["unknown"]
    return category(primary[0]), [category(x) for x in objects[1:]]


def label(skill):
    verb = skill["skill_description"][0]
    obj, other = object_names(skill)
    if verb == "pick up from":
        return f"pick up {obj}" + (f" from {other[0]}" if other else "")
    if verb.startswith("place ") and other:
        return f"place {obj} {verb.split()[1]} {other[0]}" + (f" next to {other[1]}" if len(other) > 1 else "")
    return f"{verb} {obj}" + (" / " + " / ".join(other) if other else "")


def odometry(state, fps):
    # Robot-local measured velocities. Only short relative displacements within one demonstration are used.
    yaw = np.cumsum(np.r_[0, state[1:, 2] / fps])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    xy = np.cumsum(np.einsum("tij,tj->ti", rot, state[:, :2] / fps), axis=0)
    return xy, rot, yaw


def describe_episode(annotations, state, action, fps):
    """Return one record per manipulation, preserving navigation before it and both hands at command edges."""
    if state.shape != (len(action), 61) or action.shape[1:] != (23,) or fps <= 0:
        raise ValueError("Expected R1Pro observations/actions (61/23) and positive fps")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Non-finite observation or action")
    xy, rot, yaw = odometry(state, fps)
    cmd = action[:, [14, 22]]
    tri = tri_enabled()
    if tri:
        # action[t-1] produced state[t]. Never use the outgoing action to label the entry.
        t = np.arange(len(cmd))[:, None]
        applied = np.vstack(([1., 1.], cmd[:-1]))
        age = t - np.maximum.accumulate(np.where(applied < 0, 0, t), axis=0)
        gaps = np.stack([state[:, i:i + 2].sum(1) for i in (24, 49)], axis=1)
    edges = np.argwhere((cmd[1:] < 0) != (cmd[:-1] < 0))
    edges[:, 0] += 1

    def posture(t):
        v = state[t]
        widths = [v[24:26].sum(), v[49:51].sum()]
        grip = cmd[max(0, t - 1)]
        if tri:
            grip = applied[t]
            labels = [classify(c, age[t, j], gaps[t + 1 - min(WINDOW, age[t, j]):t + 1, j])
                      for j, c in enumerate(grip)]
            hands = "".join(h for h, v in zip("LR", labels) if v == "held")
            unknown = "uncertain" in labels
        else:
            hands = "".join(h for h, c, w in zip("LR", grip, widths) if grasped(c, w))
            unknown = len(hands) != sum(c < 0 for c in grip)
        closed = "".join(h for h, c in zip("LR", grip) if c < 0)
        crouch, tilt, _ = decompose(v[53:57])
        return dict(
            hands="unknown" if unknown else hands or "empty",
            closed=closed or "empty",
            crouch=crouch,
            tilt_deg=math.degrees(tilt),
            eef_xyz_m=np.r_[v[17:20], v[42:45]],
            arms_rad=np.r_[v[3:10], v[28:35]],
            trunk_rad=v[53:57],
        )

    def relative(t, side, origin):
        pos = state[t, 17 + side * 25 : 20 + side * 25]
        return np.r_[rot[origin].T @ (xy[t] - xy[origin] + rot[t] @ pos[:2]), pos[2]]

    records = []
    nav = None
    last = -1
    payload = {}
    previous_end = 0
    for skill in annotations:
        span = skill["frame_duration"]
        spans = span if isinstance(span[0], list) else [span]
        lo, hi = spans[0][0], spans[-1][1]
        if lo < last or any(not 0 <= i < len(state) or not i <= j <= len(state) for i, j in spans):
            raise ValueError(f"Invalid frame span {span}")
        # Some final annotations use the episode length as an exclusive end.
        hi = min(hi, len(state) - 1)
        last = lo
        verb = skill["skill_description"][0]
        if verb == "move to":
            nav = (label(skill), lo, hi)
            continue
        row = dict(
            skill=label(skill),
            lo=lo,
            hi=hi,
            start=posture(lo),
            end=posture(hi),
            duration_s=(hi - lo + 1) / fps,
            max_xy_m=np.linalg.norm(xy[lo : hi + 1] - xy[lo], axis=1).max(),
            max_yaw_deg=np.degrees(abs(yaw[lo : hi + 1] - yaw[lo]).max()),
            clip_fraction=(abs(action[lo : hi + 1, :3]).max(axis=1) > 0.1).mean(),
            edges={},
        )
        if nav:
            target, begin, arrival = nav
            row.update(
                nav=target,
                gap_s=(lo - arrival) / fps,
                arrival=posture(arrival),
                transit=posture((begin + arrival) // 2),
            )
        for t, side in edges:
            if not lo <= t <= hi:
                continue
            # Retain the last edge of each polarity on each side separately, including bimanual grasps.
            key = "LR"[side] + ("_close" if cmd[t, side] < 0 else "_open")
            row["edges"][key] = {"start": relative(t, side, lo)}
            if nav:
                row["edges"][key]["arrival"] = relative(t, side, arrival)
        # Carry a category forward only while the grip and command support continuity.
        before, after = row["start"]["hands"], row["end"]["hands"]
        hints = {}
        for side, hand in enumerate("LR"):
            if hand in before:
                same = (cmd[previous_end:lo, side] < 0).all() and previous_end <= lo
                hints[hand] = payload.get(hand, "?") if same else "?"
        row["held_hint"] = ",".join(f"{k}={v}" for k, v in hints.items()) or before
        payload = {}
        for hand in "LR":
            if hand not in after:
                continue
            if verb == "pick up from" and hand + "_close" in row["edges"]:
                payload[hand] = object_names(skill)[0]
            elif hand in hints and hand + "_open" not in row["edges"]:
                payload[hand] = hints[hand]
        previous_end = hi
        records.append(row)
        nav = None
    return records


def read_training(root, task_ids):
    """Stream one parquet file at a time, joining by explicit episode and frame ids."""
    import pyarrow.parquet as pq

    if not categories():
        warnings.warn("Missing BDDL category mapping. Model-specific labels may split otherwise identical skills.")
    info = json.loads((root / "meta/info.json").read_text())
    with (root / "meta/tasks.jsonl").open() as f:
        tasks = {t["task_index"]: t["task_name"] for t in map(json.loads, f)}
    files = defaultdict(list)
    fields = ["episode_index", "task_index", "length", "annotation_path", "data/chunk_index", "data/file_index"]
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        for m in pq.read_table(path, columns=fields, use_threads=False).to_pylist():
            if m["task_index"] in task_ids:
                files[m["data/chunk_index"], m["data/file_index"]].append(m)
    missing = set(task_ids) - {m["task_index"] for records in files.values() for m in records}
    if missing:
        raise ValueError(f"No episodes for task ids {sorted(missing)}")
    for (chunk, file), records in sorted(files.items()):
        path = root / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        columns = ["episode_index", "frame_index", "observation.state", "action"]
        data = pq.read_table(path, columns=columns, use_threads=False)
        ids, frames = (data[k].to_numpy() for k in columns[:2])
        state, action = (data[k].combine_chunks().flatten().to_numpy().reshape(len(ids), -1) for k in columns[2:])
        for m in records:
            ep, task = m["episode_index"], m["task_index"]
            idx = np.flatnonzero(ids == ep)
            if not np.array_equal(frames[idx], np.arange(m["length"])):
                raise ValueError(f"Episode {ep} frame mismatch in {path}")
            try:
                ann = json.loads((root / m["annotation_path"]).read_text())["skill_annotation"]
                seq = describe_episode(ann, state[idx].astype(float), action[idx], info["fps"])
                if not seq:
                    raise ValueError("No annotated manipulation")
            except (KeyError, ValueError, IndexError, TypeError, OSError) as exc:
                yield task, tasks[task], ep, None, str(exc)
            else:
                yield task, tasks[task], ep, seq, None
        del data, state, action


def quantiles(values):
    return np.round(np.quantile(values, [0.1, 0.5, 0.9], axis=0), 4).tolist()


def posture_distance(rows):
    # Select a real row near the group's center, not a joint-wise median as a motion target.
    x = np.array([np.r_[r["start"]["arms_rad"], r["start"]["trunk_rad"]] for r in rows])
    return np.linalg.norm(x - np.median(x, axis=0), axis=1)


def summarize(samples):
    rows = [x[1] for x in samples]
    order = np.argsort(posture_distance(rows), kind="stable")
    episode, example, _ = samples[order[0]]
    # Keep the original synchronized poses. The center determines the default browsing order only.
    poses = []
    for i in order:
        ep, row, _ = samples[i]
        start = row["start"]
        poses.append(dict(
            episode=ep, frame=row["lo"], payload=row["held_hint"], after=row["end"]["hands"],
            crouch=round(start["crouch"], 5), tilt_deg=round(start["tilt_deg"], 3),
            left_rad=start["arms_rad"][:7], right_rad=start["arms_rad"][7:],
            trunk_rad=start["trunk_rad"], eef_xyz_m=start["eef_xyz_m"],
            edge_xy_m={k: e["start"][:2] for k, e in row["edges"].items()},
        ))
    group = dict(
        n=len(rows),
        example=dict(episode=episode, frame=example["lo"], start=example["start"]),
        poses=poses,
        held_hint=Counter(r["held_hint"] for r in rows),
        after=Counter(r["end"]["hands"] for r in rows),
        next=Counter(x[2] for x in samples),
        navigation=Counter(r.get("nav", "none") for r in rows),
        edges={},
    )
    for key in ("duration_s", "max_xy_m", "max_yaw_deg", "clip_fraction"):
        group[key] = quantiles([r[key] for r in rows])
    for when in ("start", "arrival", "transit"):
        poses = [r[when] for r in rows if when in r]
        if poses:
            group[when] = dict(
                n=len(poses), hands=Counter(p["hands"] for p in poses), closed=Counter(p["closed"] for p in poses)
            )
            for key in ("crouch", "tilt_deg", "eef_xyz_m", "arms_rad"):
                group[when][key] = quantiles([p[key] for p in poses])
    if "arrival" in group:
        group["gap_s"] = quantiles([r["gap_s"] for r in rows if "arrival" in r])
    for edge in sorted({k for r in rows for k in r["edges"]}):
        group["edges"][edge] = {}
        for when in ("arrival", "start"):
            xyz = [r["edges"][edge][when] for r in rows if when in r["edges"].get(edge, {})]
            if xyz:
                group["edges"][edge][when] = dict(n=len(xyz), xyz=quantiles(xyz))
    return group


def compile_task(name, episodes, skipped):
    if not episodes:
        raise ValueError(f"No usable demonstrations for {name}: {skipped}")
    sequences = Counter()
    pickups_before_place = Counter()
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for ep, seq in sorted(episodes.items()):
        sequences[tuple(r["skill"] for r in seq)] += 1
        for j, row in enumerate(seq):
            if row["skill"].startswith("place "):
                pickups_before_place[sum(r["skill"].startswith("pick up ") for r in seq[:j])] += 1
                break
        for i, r in enumerate(seq, 1):
            after = "end"
            if i < len(seq):
                after = ("move then " if "nav" in seq[i] else "direct ") + seq[i]["skill"]
            groups[str(i)][r["skill"]][r["start"]["hands"]].append((ep, r, after))
    mode = sequences.most_common(1)[0][0]
    candidates = [ep for ep, seq in sorted(episodes.items()) if tuple(r["skill"] for r in seq) == mode]
    costs = sum(posture_distance([episodes[ep][i] for ep in candidates]) for i in range(len(mode)))
    ep = candidates[int(np.argmin(costs))]
    phases = {}
    for i, choices in groups.items():
        phases[i] = {
            skill: {hand: summarize(rows) for hand, rows in by_hand.items()} for skill, by_hand in choices.items()
        }
    example = [
        dict(
            skill=r["skill"],
            move=r.get("nav"),
            hands=r["start"]["hands"],
            held_hint=r["held_hint"],
            after=r["end"]["hands"],
            lo=r["lo"],
            hi=r["hi"],
        )
        for r in episodes[ep]
    ]
    return dict(
        schema=1,
        pose_schema=1,
        **grip_settings(),
        memory_review=review_memory(name, phases),
        task=name,
        episodes=len(episodes),
        skipped=skipped,
        sequence_count=len(sequences),
        pickups_before_place=pickups_before_place,
        modes=[dict(count=n, skills=s) for s, n in sequences.most_common(3)],
        example_episode=ep,
        example=example,
        phases=phases,
    )


def changed_tasks(root, output):
    """Find new or resized tasks. For same-size data corrections use an explicit --tasks rebuild."""
    import pyarrow.parquet as pq

    with (root / "meta/tasks.jsonl").open() as stream:
        names = {r["task_index"]: r["task_name"] for r in map(json.loads, stream)}
    counts = Counter()
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        counts.update(pq.read_table(path, columns=["task_index"], use_threads=False)["task_index"].to_pylist())
    if not counts:
        raise ValueError("No training episode metadata")
    changed = []
    for task, size in sorted(counts.items()):
        path = output / f"task-{task:04d}.json"
        book = json.loads(path.read_text()) if path.is_file() else {}
        if (book.get("schema") != 1 or book.get("pose_schema") != 1 or book.get("task") != names[task]
                or book.get("grip_mode") != grip_settings().get("grip_mode")
                or any(book.get(k) != v for k, v in grip_settings().items())
                or book.get("memory_review") != review_memory(names[task], book["phases"])
                or book["episodes"] + len(book["skipped"]) != size or not path.with_suffix(".txt").is_file()):
            changed.append(task)
    return changed


def publish_index(output):
    index = {}
    for path in sorted(output.glob("task-*.json")):
        book = json.loads(path.read_text())
        if book["task"] in index or book["schema"] != 1:
            raise ValueError(f"Duplicate or incompatible reference at {path}")
        index[book["task"]] = int(path.stem.split("-")[1])
    tmp = output / "index.json.tmp"
    tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(output / "index.json")


def build(root, tasks, output):
    output.mkdir(exist_ok=True, parents=True)
    if tasks is None:
        tasks = changed_tasks(root, output)
        print("New or changed tasks", tasks)
        if not tasks:
            publish_index(output)
            return
    records, rejected, names = defaultdict(dict), defaultdict(dict), {}
    for task, name, ep, seq, error in read_training(root, tasks):
        names[task] = name
        if ep in records[task] or ep in rejected[task]:
            raise ValueError(f"Duplicate episode {ep}")
        if error is None:
            records[task][ep] = seq
        else:
            rejected[task][ep] = error
    for task in sorted(names):
        book = compile_task(names[task], records[task], rejected[task])
        path = output / f"task-{task:04d}.json"
        data = json.dumps(book, ensure_ascii=False, allow_nan=False, default=lambda x: x.round(5).tolist())
        for target, text in ((path, data), (path.with_suffix(".txt"), intro(book))):
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(text + "\n")
            tmp.replace(target)
        print(path, "accepted", len(records[task]), "rejected", len(rejected[task]))
    publish_index(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("dataset", type=Path)
    create.add_argument("output", type=Path)
    selection = create.add_mutually_exclusive_group(required=True)
    selection.add_argument("--tasks", type=int, nargs="+")
    selection.add_argument("--sync", action="store_true", help="Build new tasks and tasks with changed episode counts")
    query = commands.add_parser("query")
    query.add_argument("book", type=Path)
    query.add_argument("--phase", type=int, required=True)
    query.add_argument("--hands", choices=("empty", "L", "R", "LR", "unknown"), required=True)
    query.add_argument("--skill")
    query.add_argument("--payload", help="Optional observed categories, e.g. L=water_glass,R=water_glass")
    args = parser.parse_args()
    if args.command == "build":
        build(args.dataset, args.tasks, args.output)
    else:
        answer = lookup(json.loads(args.book.read_text()), args.phase, args.hands, args.skill, args.payload)
        print(json.dumps(answer, ensure_ascii=False))


if __name__ == "__main__":
    main()
