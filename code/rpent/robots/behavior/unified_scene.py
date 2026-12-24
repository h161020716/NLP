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
"""Transactional layer-2 memory. Only the episode planner can associate observations."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from robots.behavior.scene_graph import SceneGraph, node_id
from robots.behavior.scene_vocab import SCENE_VOCAB


def numbered_view(frame: dict, terms: list[str], head: bytes) -> tuple[list[dict], bytes]:
    """Keep observation numbers local to one head image. Input boxes use row, column order."""
    vocabulary = SceneGraph(terms)
    items = []

    # Appending a click must not renumber any observation already referenced by a historical image.
    def order(d):
        return (1,) if d.get("source") == "sam3_point" else (0, *d["px_box"])

    for det in sorted(frame["detections"], key=order):
        label = det["category"] if det.get("source", "").startswith("sam3_") else vocabulary.label_for(det)
        if not label:
            continue
        y, x, bottom, right = det["px_box"]
        items.append(dict(obs=len(items), label=label, box=[x, y, right, bottom],
                          xyz=det["center"], pixels=det["pixels"]))
        if "mask_file" in det:
            items[-1].update({k: det[k] for k in ("source", "score", "mask_file", "mask_index")})
        if "lo" in det:  # the 3-D box, for the graph evidence only: the Agent never sees it
            items[-1].update(lo=det["lo"], hi=det["hi"])
        if det.get("source") in ("sam3_text", "sam3_point") and det.get("recall"):
            items[-1]["recall"] = det["recall"]
    image = Image.open(io.BytesIO(head)).convert("RGB")
    image = image.resize((image.width * 2, image.height * 2))
    draw = ImageDraw.Draw(image)
    for item in items:
        x, y, right, bottom = [2 * v for v in item["box"]]
        draw.rectangle((x, y, right, bottom), outline="#00ffff")
        a, b = min(x, image.width - 20), max(0, y - 13)
        draw.rectangle((a, b, a + 19, b + 12), fill="black")
        draw.text((a + 1, b), str(item["obs"]), fill="yellow")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return items, buffer.getvalue()


def select_recall(items, history, latest, shown=()):
    """Cover different observations first. A shared historical image costs only one slot."""
    sent = {hit["step"] for hit in shown}
    budget = 4 - len(sent)
    if budget <= 0:
        return []
    candidates = {}
    for item in items:
        for hit in item.get("recall", []):
            step = hit["step"]
            if step in history and step != latest and step not in sent:
                candidates.setdefault(step, []).append(dict(obs=item["obs"], votes=hit["votes"], box=hit["px_box"]))
    coverage = {step: {m["obs"] for m in matches} for step, matches in candidates.items()}

    def fits(remaining, slots):
        # Branch on one uncovered observation. It has at most three candidate frames.
        if not remaining:
            return True
        if not slots:
            return False
        obs = next(iter(remaining))
        return any(fits(remaining - group, slots - 1) for group in coverage.values() if obs in group)

    selected, counts = {}, {}
    for limit in (1, 2):
        while True:
            options = {}
            for step, matches in candidates.items():
                if step not in selected and len(selected) == budget:
                    continue
                eligible = [m for m in matches if counts.get(m["obs"], 0) < limit
                            and m not in selected.get(step, [])]
                if eligible:
                    options[step] = eligible
            if not options:
                break
            # Prefer coverage in round one and the strongest remaining vote in round two.
            def rank(s):
                votes = [m["votes"] for m in options[s]]
                return (len(votes) if limit == 1 else max(votes), sum(votes), s)

            ranked = sorted(options, key=rank, reverse=True)
            step = ranked[0]
            if limit == 1 and len(options) > budget - len(selected):
                remaining = set().union(*(coverage[s] for s in options)) - counts.keys()
                slots = budget - len(selected) - 1
                step = next((s for s in ranked if fits(remaining - coverage[s], slots)), step)
            selected.setdefault(step, []).extend(options[step])
            for m in options[step]:
                counts[m["obs"]] = counts.get(m["obs"], 0) + 1
    return [dict(step=step, matches=matches) for step, matches in selected.items()]


def merge_recall(items, history, latest, merge, edits, shown=()):
    """Choose one supporting head view per proposed ID, preferring a projection of its current observation."""
    sent = {hit["step"] for hit in shown}
    selected = []
    for pair in merge:
        relevant = [items[e["obs"]] for e in edits if e["node"] in pair]
        for node in pair:
            if len(sent) >= 4:
                return selected
            frames = {step: event for step, event in history.items()
                      if step != latest and node in event["assignments"].values()}
            if not frames or sent.intersection(frames):
                continue
            hits = select_recall(relevant, frames, latest)
            # Two old IDs can be merged with edits=[]. Show direct evidence without inventing a projection.
            hit = hits[0] if hits else dict(step=max(frames), matches=[])
            selected.append(dict(hit, node=node))
            sent.add(hit["step"])
    return selected


def recall_view(head, event, matches):
    """Cyan solid boxes are the old assignments. Gold dashes are current observations."""
    image = Image.open(io.BytesIO(head)).convert("RGB").resize((448, 448))
    draw = ImageDraw.Draw(image)

    def caption(x, y, text, color):
        _, _, width, height = draw.textbbox((0, 0), text)
        x, y = max(0, min(x, 445 - width)), max(0, min(y, 445 - height))
        draw.rectangle((x, y, x + width + 3, y + height + 2), fill="#091622")
        draw.text((x + 1, y), text, fill=color)

    for item in event["items"]:
        node = event["assignments"].get(str(item["obs"]))
        if node:
            x, y, right, bottom = [2 * p for p in item["box"]]
            draw.rectangle((x, y, right, bottom), outline="cyan", width=2)
            caption(x, y - 15, node, "cyan")
    for match in matches:
        y, x, bottom, right = [2 * p for p in match["box"]]
        for a in range(x, right, 10):
            for b in (y, bottom):
                draw.line((a, b, min(right, a + 6), b), fill="gold", width=2)
        for a in range(y, bottom, 10):
            for b in (x, right):
                draw.line((b, a, b, min(bottom, a + 6)), fill="gold", width=2)
        caption(x, bottom + 1, f"obs {match['obs']}", "gold")
    caption(2, 2, f"step {event['through']}", "white")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class UnifiedScene:
    """Commit exactly one decision per observed boundary, including explicit no-change decisions."""

    def __init__(self, folder: Path, terms: list[str]):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.terms = terms
        self.through = -1
        self.progress = ""
        self.nodes = {}
        self.evidence = {}
        self.counts = {}
        self.history = {}

    def commit(self, frame: dict, edits: list[dict], merge: list[list[str]], remove: list[str],
               progress: str | None, *, validate_only=False) -> dict:
        step = frame["step"]
        if step <= self.through:
            raise ValueError("This observation was already committed.")
        nodes, evidence, counts = copy.deepcopy((self.nodes, self.evidence, self.counts))
        for source, target in merge:
            if source == target:
                raise ValueError("Merge two distinct nodes.")
            old, kept = evidence[source], evidence[target]
            if set(old["seen"]) & set(kept["seen"]):
                raise ValueError("Two objects seen together cannot be merged.")
            nodes[target]["labels"] = list(dict.fromkeys(nodes[target]["labels"] + nodes[source]["labels"]))
            if old["step"] > kept["step"]:
                evidence[target] = copy.deepcopy(old)
                nodes[target]["last_seen"] = old["step"]
            evidence[target]["seen"] = sorted(old["seen"] + kept["seen"])
            for n in nodes.values():
                if n["relation"] in ("on " + source, "in " + source):
                    n["relation"] = n["relation"].split()[0] + " " + target
            del nodes[source], evidence[source]
        for key in remove:
            del nodes[key], evidence[key]
        assignments = {}
        for edit in edits:
            if set(edit) - {"obs", "node", "status", "description", "relation"}:
                raise ValueError("Use only obs, node, status, description and relation.")
            i, key = edit["obs"], edit["node"]
            if type(i) is not int or not 0 <= i < len(frame["items"]) or i in assignments:
                raise ValueError("Use each current observation number at most once.")
            item = frame["items"][i]
            label = item["label"]
            if key == "new":
                counts[label] = counts.get(label, 0) + 1
                key = node_id(label, counts[label])
                if key in nodes:
                    raise ValueError("Duplicate node ID.")
                nodes[key] = dict(id=key, label=label, labels=[label], persistent=label in SCENE_VOCAB,
                                  description="", relation="", status="confirmed")
            n = nodes[key]
            if key in assignments.values():
                raise ValueError("Each detection needs a distinct node.")
            if label not in n["labels"]:
                n["labels"].append(label)
            status = edit.get("status", n["status"])
            if status not in ("tentative", "confirmed"):
                raise ValueError("Use tentative or confirmed.")
            for field in ("description", "relation"):
                if field in edit:
                    if not isinstance(edit[field], str):
                        raise ValueError(f"{field} must be a string.")
                    n[field] = edit[field].strip()[:160]
            n.update(status=status, last_seen=step)
            seen = evidence.get(key, {}).get("seen", [])
            evidence[key] = dict(step=step, seen=seen + [step], record=frame["record"],
                                 camera=frame["camera"], xyz=item["xyz"], box=item["box"])
            if "mask_file" in item:
                evidence[key].update({k: item[k] for k in ("source", "score", "mask_file", "mask_index")})
            if "lo" in item:
                evidence[key].update(lo=item["lo"], hi=item["hi"])
            assignments[i] = key
        for key, n in nodes.items():
            relation = n["relation"].split()
            if not relation:
                continue
            if len(relation) != 2 or relation[0] not in ("on", "in") or relation[1] == key:
                raise ValueError("Relation must be empty, on <id> or in <id>.")
            if relation[1] in remove:
                n["relation"] = ""
            elif relation[1] not in nodes:
                raise ValueError(f"Unknown relation target {relation[1]}.")
        note = self.progress if progress is None else progress.strip()
        if validate_only:
            return {}
        data = dict(through=step, terms=self.terms, progress=note, nodes=list(nodes.values()),
                    evidence=evidence, counts=counts)
        path = self.folder / "live.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
        tmp.replace(path)
        self.nodes, self.evidence, self.counts = nodes, evidence, counts
        self.through, self.progress = step, note
        items = [{k: item[k] for k in ("obs", "label", "box")} for item in frame["items"]]
        self.history[step] = dict(through=step, record=frame["record"], items=items,
                                  assignments={str(i): node for i, node in assignments.items()})
        return dict(through=step, assignments=assignments, total=len(nodes), progress=note)

    def landmarks(self, names: list[str] | None) -> list[dict]:
        keys = self.nodes if names is None else dict.fromkeys(names)
        return [dict(self.nodes[k], pos=self.evidence[k]["xyz"]) for k in keys if self.nodes[k]["label"] != "door"]
