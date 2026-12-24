"""Cross-validate read-only ICL statistics on training episodes, without running a policy.

Only score cases where the queried phase, skill and incoming grip are given. A single example is
scored under the same conditions as the grouped reference. This measures predictability, not task Q.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from hv_task_icl import compile_task, read_training


def move(seq, i):
    if i + 1 < len(seq):
        return "move" if "nav" in seq[i + 1] else "direct"
    return "end"


def validate(name, episodes):
    counts = Counter()
    errors = defaultdict(list)
    for fold in range(5):
        train = {ep: seq for ep, seq in episodes.items() if ep % 5 != fold}
        if not train:
            continue
        data = compile_task(name, train, {})
        single = train[data["example_episode"]]
        for ep, seq in episodes.items():
            if ep % 5 != fold:
                continue
            counts["episodes"] += 1
            for i, row in enumerate(seq):
                skill, hand = row["skill"], row["start"]["hands"]
                counts["total"] += 1
                group = data["phases"].get(str(i + 1), {}).get(skill, {}).get(hand)
                if not group or group["n"] < 5 or hand == "unknown":
                    continue
                counts["supported"] += 1
                if i >= len(single) or skill != single[i]["skill"] or single[i]["start"]["hands"] != hand:
                    continue
                example = single[i]
                counts["common"] += 1
                after = row["end"]["hands"]
                if after != "unknown":
                    counts["known_after"] += 1
                    counts["one_after"] += example["end"]["hands"] == after
                    counts["group_after"] += max(group["after"], key=group["after"].get) == after
                if i + 1 < len(seq):
                    counts["switches"] += 1
                    transitions = Counter()
                    for k, n in group["next"].items():
                        transitions[k.split()[0]] += n
                    counts["one_move"] += move(single, i) == move(seq, i)
                    counts["group_move"] += transitions.most_common(1)[0][0] == move(seq, i)
                for edge, point in row["edges"].items():
                    stats = group["edges"].get(edge, {}).get("start")
                    if not stats or stats["n"] < 5 or edge not in example["edges"]:
                        continue
                    xy = point["start"][:2]
                    est = {"one": example["edges"][edge]["start"][:2], "group": stats["xyz"][1][:2]}
                    for key, pred in est.items():
                        errors[key].append(np.linalg.norm(xy - pred) * 100)
    return counts, errors


def report(name, counts, errors):
    row = dict(task=name)
    for key in ("episodes", "total", "supported", "common", "known_after", "one_after", "group_after",
                "switches", "one_move", "group_move"):
        row[key] = counts[key]
    row["edges"] = len(errors["one"])
    for key in ("one", "group"):
        for p in (50, 90):
            row[f"{key}_p{p}_cm"] = round(float(np.percentile(errors[key], p)), 2) if errors[key] else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    args = parser.parse_args()
    records = defaultdict(dict)
    for _, name, ep, seq, error in read_training(args.dataset, args.tasks):
        if not error:
            if ep in records[name]:
                raise ValueError(f"Duplicate episode {ep}")
            records[name][ep] = seq
    rows, total, pooled = [], Counter(), defaultdict(list)
    for name, episodes in sorted(records.items()):
        counts, errors = validate(name, episodes)
        total.update(counts)
        for key, values in errors.items():
            pooled[key].extend(values)
        rows.append(report(name, counts, errors))
        print(rows[-1], flush=True)
    rows.append(report("all", total, pooled))
    print(rows[-1])
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
