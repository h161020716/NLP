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
"""Memory layers 2 and 3: a scene graph built from head-camera detections, and per-object interaction records.

Pure Python + NumPy, no simulator. A detection is one segmented object in one head frame, already
lifted to world coordinates (centre and 5-95 percentile box of its depth points). A detection is named by
the preset scene vocabulary (``scene_vocab.py``: 12 broad furniture classes; always on) or by the agent's
own search terms. Today the masks come from the simulator's instance segmentation and the scene class from
the category; later from SAM3 prompted with the same names, so nothing here changes.

Layer 2 follows MessyMem (arXiv 2609.15976, A.3): a detection joins the nearest node of the same label
that is close or overlaps it, else becomes a new node ``<label>_<n>``; nodes are never removed within an
episode. Node fields: label, pos, first_seen_frame, bbox_3d, properties, contents, task_history, plus a
keyframe, and the region and description the agent writes. Scene or object (user 2026-12-14): a node of a
scene class is scene (``persistent``: outlives the episode, unlike MessyMem), any other is an object of this
episode; the agent may switch a node either way.

Layer 3 records every pi0.5 call against the object it worked on (where the robot stood relative to the
object, where pi0.5 left it, the outcome) and summarises them per label, e.g. the distance from which
pi0.5 calls that got a grasp started.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np

from robots.behavior.scene_vocab import CATEGORY_TERM, SCENE_VOCAB, kind, may_move

SAME_OBJECT_M = 0.25  # centres closer than this are one object
OVERLAP = 0.3  # or footprints overlapping this share of the smaller one
MARGIN = 0.05  # boxes grow this much per side before the overlap test (a thin edge seen next to the rest)
TRACK_M = 0.35  # a movable object is followed from its last position (it may be carried)
PROPERTIES = ("accessible", "pickable", "pushable", "fullness", "openable")  # MessyMem's seeded set
_LINKERS = ("of", "no", "with", "for")


def _tokens(text: str) -> list[str]:
    words = [w for w in re.split(r"[\s_\-]+", text.lower().strip()) if w]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def _head(tokens: list[str]) -> str:
    """The noun a name is about: 'can of soda' -> can, 'bottom cabinet no top' -> cabinet, 'table lamp' -> lamp."""
    cut = next((i for i, t in enumerate(tokens) if t in _LINKERS and i > 0), len(tokens))
    return tokens[cut - 1]


def matches(term: str, category: str, synset: str = "") -> bool:
    """Whether a search term names a category: all its words occur and it is about the same noun."""
    words = _tokens(term)
    if not words:
        return False
    for name in (category, synset.split(".")[0]):
        tokens = _tokens(name or "")
        if tokens and set(words) <= set(tokens) and _head(words) == _head(tokens):
            return True
    return False


def node_id(label: str, n: int) -> str:
    return f"{'_'.join(_tokens(label))}_{n}"


def relative(base_pose, xyz) -> tuple[float, float]:
    """Distance (m) and bearing (rad, 0 = straight ahead, + = left) of a world point from the base."""
    dx, dy = xyz[0] - base_pose[0], xyz[1] - base_pose[1]
    bearing = math.atan2(dy, dx) - base_pose[2]
    return math.hypot(dx, dy), (bearing + math.pi) % (2 * math.pi) - math.pi


def _overlap(lo_a, hi_a, lo_b, hi_b) -> float:
    """Shared footprint (xy) over the smaller footprint, both grown by MARGIN; 0 when the heights do not
    overlap (a wall cabinet above a base cabinet: both are 'cabinet' since the 12 classes)."""
    if min(hi_a[2], hi_b[2]) + 2 * MARGIN <= max(lo_a[2], lo_b[2]):
        return 0.0
    lo_a, lo_b = np.asarray(lo_a[:2]) - MARGIN, np.asarray(lo_b[:2]) - MARGIN
    hi_a, hi_b = np.asarray(hi_a[:2]) + MARGIN, np.asarray(hi_b[:2]) + MARGIN
    w = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
    if (w <= 0).any():
        return 0.0
    return float(np.prod(w) / min(np.prod(hi_a - lo_a), np.prod(hi_b - lo_b)))


def _order(frame: dict) -> tuple[int, int]:
    return frame["episode"], frame["step"]


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


class SceneGraph:
    """Layer 2. ``persistent`` (scene) nodes survive ``new_episode``; the rest live for one episode."""

    def __init__(self, terms=()) -> None:
        self.nodes: dict[str, dict] = {}
        self.terms: list[str] = []
        self.raw: list[dict] = []  # this episode's detections, so a new term also finds what was already seen
        self.aliases: dict[str, str] = {}  # id of a node merged away -> the node it went into
        self.episode = 0
        self._count: dict[str, int] = {}
        self.set_terms(terms)

    # ---- vocabulary ----
    def set_terms(self, terms) -> list[str]:
        """Replace the agent's own search terms (the scene vocabulary is always on). Detections seen
        earlier in the episode are searched again for the new terms; returns the new terms."""
        old = set(self.terms)
        self.terms = list(dict.fromkeys(t.strip().lower() for t in terms if t and t.strip()))
        self.terms = [t for t in self.terms if t not in SCENE_VOCAB]
        new = [t for t in self.terms if t not in old]
        if new:  # objects the scene vocabulary names are in the graph already
            self.add([d for d in self.raw if d["category"] not in CATEGORY_TERM], terms=new, keep=False)
        return new

    def label_for(self, det: dict, terms=None) -> str | None:
        """The node label of a detection that ``terms`` (default: the scene vocabulary, the agent's terms and
        the labels the agent made scene) name, or None. An object a scene class covers always gets the class,
        so it has one label whichever term found it ('coffee table' finds tables); otherwise the most
        specific term."""
        scene = CATEGORY_TERM.get(det["category"])
        if terms is None:
            if scene:
                return scene
            terms = self.terms + sorted({n["label"] for n in self.nodes.values() if n["persistent"]} - set(SCENE_VOCAB))
        hits = [t for t in terms if (scene and _tokens(t) and _head(_tokens(t)) == scene) or matches(t, det["category"], det.get("synset", ""))]
        if not hits:
            return None
        return scene or max(hits, key=lambda t: len(_tokens(t)))

    # ---- building ----
    def add(self, detections, terms=None, keep: bool = True) -> list[str]:
        """Fold detections in; returns the ids of the nodes they touched. ``terms`` (e.g. a one-off
        ``segment`` request) replaces the standing vocabulary for these detections; ``keep`` stores
        them for later terms."""
        if keep:
            self.raw.extend(detections)
        touched = []
        for det in detections:
            label = self.label_for(det, terms)
            if label is not None:
                touched.append(self._fold(label, det))
        return touched

    def _fold(self, label: str, det: dict) -> str:
        center, lo, hi = (np.asarray(det[k], dtype=float) for k in ("center", "lo", "hi"))
        persistent = label in SCENE_VOCAB  # the simulator's fixed-base flag is privileged: not used
        best, best_d = None, math.inf
        for node in self.nodes.values():
            if node["label"] != label:
                continue
            pos = np.asarray(node["pos"])
            d = float(np.linalg.norm(pos - center))
            near = d < (SAME_OBJECT_M if node["persistent"] else TRACK_M)
            lo_n, hi_n = np.asarray(node["bbox_3d"]["min"]), np.asarray(node["bbox_3d"]["max"])
            if (near or _overlap(lo_n, hi_n, lo, hi) > OVERLAP) and d < best_d:
                best, best_d = node, d
        frame = {"episode": self.episode, "step": int(det["step"])}
        if best is None:
            self._count[label] = n = self._count.get(label, 0) + 1
            nid = node_id(label, n)
            while nid in self.nodes or nid in self.aliases:  # ids loaded from an earlier episode or merged away
                self._count[label] = n = n + 1
                nid = node_id(label, n)
            best = self.nodes[nid] = {
                "id": nid,
                "label": label,
                "pos": center.tolist(),
                "bbox_3d": {"min": lo.tolist(), "max": hi.tolist()},
                "first_seen_frame": frame,
                "last_seen_frame": frame,
                "persistent": persistent,
                "region": None,  # written by the agent (update_node)
                "description": None,
                "seen_this_episode": True,
                "observations": 0,
                "keyframe": None,
                "properties": {
                    p: {"value": "unknown", "confidence": 0.3 if p == "fullness" else 0.5, "source": "perception"}
                    for p in PROPERTIES
                },
                "contents": [],
                "contents_empty": None,
                "task_history": [],
                "_gt": [],  # simulator names merged into this node: only for scoring the graph offline
            }
        n = best["observations"]
        if best["persistent"]:  # furniture: running mean of the centre, union of partial views
            best["pos"] = ((np.asarray(best["pos"]) * n + center) / (n + 1)).tolist()
            box = best["bbox_3d"]
            box["min"] = np.minimum(box["min"], lo).tolist()
            box["max"] = np.maximum(box["max"], hi).tolist()
        else:  # movable: where it was seen last
            best["pos"] = center.tolist()
            best["bbox_3d"] = {"min": lo.tolist(), "max": hi.tolist()}
        best["observations"] = n + 1
        best["last_seen_frame"] = frame
        best["seen_this_episode"] = True
        if det.get("frame") and (best["keyframe"] is None or det["pixels"] >= best["keyframe"]["pixels"]
                                 or best["keyframe"]["episode"] != self.episode):  # fmt: skip
            best["keyframe"] = {"path": det["frame"], "pixels": int(det["pixels"]), "px_box": det.get("px_box"), **frame}
        if det.get("name") and det["name"] not in best["_gt"]:
            best["_gt"].append(det["name"])
        return self._absorb(best)["id"] if best["persistent"] else best["id"]

    def _absorb(self, node: dict) -> dict:
        """Merge the scene nodes of ``node``'s label that its grown box now overlaps: views of one object
        that became separate nodes before the box covered them. The earliest node survives; the others'
        ids become aliases of it. Returns the survivor."""
        while True:
            lo, hi = node["bbox_3d"]["min"], node["bbox_3d"]["max"]
            other = next((n for n in self.nodes.values() if n is not node and n["persistent"] and n["label"] == node["label"]
                          and _overlap(lo, hi, n["bbox_3d"]["min"], n["bbox_3d"]["max"]) > OVERLAP), None)  # fmt: skip
            if other is None:
                return node
            keep, gone = sorted((node, other), key=lambda n: _order(n["first_seen_frame"]))
            n, m = keep["observations"], gone["observations"]
            keep["pos"] = ((np.asarray(keep["pos"]) * n + np.asarray(gone["pos"]) * m) / max(n + m, 1)).tolist()
            keep["bbox_3d"] = {"min": np.minimum(keep["bbox_3d"]["min"], gone["bbox_3d"]["min"]).tolist(),
                               "max": np.maximum(keep["bbox_3d"]["max"], gone["bbox_3d"]["max"]).tolist()}  # fmt: skip
            keep["observations"] = n + m
            keep["last_seen_frame"] = max(keep["last_seen_frame"], gone["last_seen_frame"], key=_order)
            keep["seen_this_episode"] = keep["seen_this_episode"] or gone["seen_this_episode"]
            frames = [k for k in (keep["keyframe"], gone["keyframe"]) if k]
            keep["keyframe"] = max(frames, key=lambda k: (k["episode"], k["pixels"]), default=None)
            for p, value in gone["properties"].items():
                if value["confidence"] > keep["properties"][p]["confidence"]:
                    keep["properties"][p] = value
            for field in ("region", "description"):
                keep[field] = keep.get(field) or gone.get(field)
            keep["contents"] += [c for c in gone["contents"] if c not in keep["contents"]]
            keep["task_history"] = sorted(keep["task_history"] + gone["task_history"], key=lambda h: h["step"])
            keep["_gt"] += [g for g in gone["_gt"] if g not in keep["_gt"]]
            del self.nodes[gone["id"]]
            self.aliases = {k: (keep["id"] if v == gone["id"] else v) for k, v in self.aliases.items()}
            self.aliases[gone["id"]] = keep["id"]
            node = keep

    def resolve(self, node_id: str) -> dict | None:
        """A node by id, following the aliases of merged nodes."""
        node_id = node_id.strip()
        return self.nodes.get(self.aliases.get(node_id, node_id))

    # ---- episodes and files ----
    def new_episode(self) -> None:
        """Forget movable objects; keep the furniture, marked as not yet seen in this episode."""
        self.episode += 1
        self.raw = []
        self.nodes = {k: v for k, v in self.nodes.items() if v["persistent"]}
        for node in self.nodes.values():
            node["seen_this_episode"] = False
            node["task_history"] = []

    def save(self, path, persistent_only: bool = False) -> None:
        nodes = [n for n in self.nodes.values() if n["persistent"] or not persistent_only]
        aliases = {k: v for k, v in self.aliases.items() if v in self.nodes and (self.nodes[v]["persistent"] or not persistent_only)}
        _write_json(Path(path), {"version": 1, "episode": self.episode, "terms": self.terms, "nodes": nodes, "aliases": aliases})

    def load(self, path, *, include_interactions: bool = True) -> int:
        """Load the persistent nodes of an earlier episode (the layout); returns how many."""
        path = Path(path)
        if not path.is_file():
            return 0
        data = json.loads(path.read_text())
        self.episode = int(data.get("episode", 0)) + 1
        for node in data["nodes"]:
            if node.get("persistent"):
                node.update(seen_this_episode=False, task_history=[])
                if not include_interactions:
                    for prop in node["properties"].values():
                        if prop.get("source") == "interaction":
                            prop.update(value="unknown", confidence=0.5, source="perception")
                self.nodes[node["id"]] = node
                n = node["id"].rpartition("_")[2]
                key = node["label"]
                self._count[key] = max(self._count.get(key, 0), int(n) if n.isdigit() else 0)
        self.aliases.update({k: v for k, v in data.get("aliases", {}).items() if v in self.nodes})
        return len(self.nodes)

    # ---- reading ----
    def support(self, node: dict) -> tuple[str, str] | None:
        """('on' | 'in', furniture id) for a movable node standing on or inside a furniture node."""
        if node["persistent"]:
            return None
        x, y, z = node["pos"]
        best = None
        for other in self.nodes.values():
            k = kind(other["label"])
            if not other["persistent"] or k in ("passage", "landmark"):  # nothing stands in a door or on a tree
                continue
            lo, hi = other["bbox_3d"]["min"], other["bbox_3d"]["max"]
            if not (lo[0] - 0.05 <= x <= hi[0] + 0.05 and lo[1] - 0.05 <= y <= hi[1] + 0.05):
                continue
            inside = lo[2] + 0.02 < z < hi[2] - 0.05 and k not in ("surface", "seating")
            relation = "in" if inside else "on" if hi[2] - 0.05 <= z <= hi[2] + 0.4 else None
            if relation and (best is None or hi[2] > best[2]):
                best = (relation, other["id"], hi[2])
        return best[:2] if best else None

    def view(self, node: dict, base_pose=None) -> dict:
        """What the planner sees of a node (no simulator names)."""
        lo, hi = np.asarray(node["bbox_3d"]["min"]), np.asarray(node["bbox_3d"]["max"])
        out = {
            "id": node["id"],
            "label": node["label"],
            "pos": [round(v, 2) for v in node["pos"]],
            "size": [round(float(v), 2) for v in hi - lo],
            "furniture": node["persistent"],
            "region": node.get("region"),
            "seen": "this episode" if node["seen_this_episode"]
            else "earlier episode (may have been moved)" if may_move(node["label"])
            else "earlier episode",
            "last_seen_step": node["last_seen_frame"]["step"] if node["seen_this_episode"] else None,
            "keyframe": node["keyframe"] is not None,
        }
        if node.get("description"):
            out["description"] = node["description"]
        if base_pose is not None:
            d, b = relative(base_pose, node["pos"])
            out["distance_m"], out["bearing_deg"] = round(d, 2), round(math.degrees(b))
        where = self.support(node)
        if where:
            out[where[0]] = where[1]
        known = {k: v["value"] for k, v in node["properties"].items() if v["value"] != "unknown"}
        if known:
            out["properties"] = known
        if node["contents"]:
            out["contents"] = node["contents"]
        if node["task_history"]:
            out["task_history"] = node["task_history"][-3:]
        return out


class ObjectMemory:
    """Layer 3: one record per pi0.5 call, read back as per-label summaries. Records come from
    ``load_from`` (memory of earlier episodes) and are appended to ``write_to``."""

    def __init__(self, load_from=None, write_to=None) -> None:
        self.records: list[dict] = []
        if load_from and Path(load_from).is_file():
            self.records = [json.loads(line) for line in Path(load_from).read_text().splitlines() if line.strip()]
        self._write_to = Path(write_to) if write_to else None

    def add(self, record: dict) -> None:
        self.records.append(record)
        if self._write_to is not None:
            self._write_to.parent.mkdir(parents=True, exist_ok=True)
            with self._write_to.open("a") as f:
                f.write(json.dumps(record) + "\n")

    @staticmethod
    def good(record: dict) -> bool:
        """The call achieved contact: a grasp it did not start with, or the task solved."""
        gained = any(record["grasped_after"][a] and record["grasped_before"][a] is False
                     for a in record["grasped_after"])
        return gained or bool(record.get("success"))

    def summary(self, label: str) -> dict | None:
        mine = [r for r in self.records if r.get("label") == label and r.get("before")]
        if not mine:
            return None
        good = [r for r in mine if self.good(r)]

        def stat(values):
            return [round(float(np.min(values)), 2), round(float(np.median(values)), 2), round(float(np.max(values)), 2)] if values else None

        out = {
            "pi05_calls": len(mine),
            "with_contact": len(good),
            "start_distance_m_when_contact": stat([r["before"]["distance_m"] for r in good]),
            "start_bearing_deg_when_contact": stat([abs(r["before"]["bearing_deg"]) for r in good]),
            "pi05_end_distance_m": stat([r["after"]["distance_m"] for r in mine if r.get("after")]),
            "base_drift_m": stat([r["base_drift"] for r in mine]),
            "start_distance_m_without_contact": stat([r["before"]["distance_m"] for r in mine if r not in good]),
        }
        out["suggested_stop_distance_m"] = (out["start_distance_m_when_contact"] or [None, None])[1]
        return out
