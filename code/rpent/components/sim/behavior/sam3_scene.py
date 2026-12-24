"""Shared, episode-local SAM 3 observations for the graph and the navigation map."""

import itertools
import json
import os
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from components.sim.behavior.sam3_client import segment
from components.sim.behavior.slam_map import RES
from robots.behavior.gripper import judge_enabled
from robots.behavior.scene_vocab import SCENE_VOCAB


def sample_grid(image, shape):
    """Use identical source pixels for depth and SAM masks on the planner's RGB-D grid."""
    rows, cols = [((np.arange(n) + 0.5) * src / n).astype(int) for src, n in zip(image.shape, shape)]
    return image[rows[:, None], cols]


def foreground(points, cell=RES):
    """Reject disconnected background depth at mask edges using the map's voxel size (or a coarser cell)."""
    voxels, inverse, counts = np.unique(np.rint(points / cell), axis=0, return_inverse=True, return_counts=True)
    tree = cKDTree(voxels)
    edges = tree.sparse_distance_matrix(tree, 1, p=np.inf, output_type="coo_matrix")
    _, labels = connected_components(edges, directed=False)
    return labels[inverse.reshape(-1)] == np.bincount(labels, weights=counts).argmax()


def project_box(points, camera, k, shape):
    """Project an observed 3-D template into the current USD camera, without an object pose."""
    p = Rotation.from_quat(camera[3:]).inv().apply(points - camera[:3])
    p = p[p[:, 2] < 0]
    if not len(p):
        return None
    xy = p[:, :2] / -p[:, 2:] * [k[0, 0], -k[1, 1]] + k[:2, 2]
    lo = np.maximum(xy.min(0), 0)
    hi = np.minimum(xy.max(0), np.array(shape[::-1]) - 1)
    return np.r_[lo, hi].tolist() if np.all(hi > lo) else None


class FrameMemory:
    """One source per view quadrant per 5 cm voxel. No labels or node IDs enter the index."""

    def __init__(self):
        self.index = {}
        self.cameras = {}
        # Dense columns keep box queries vectorized even when the observed volume is sparse.
        self.cells = np.full((7, 4096), -1, dtype=np.int32)

    def insert(self, step, camera, k, shape, voxels):
        if not len(voxels):
            return
        self.cameras[step] = (np.array(camera), np.array(k), shape)
        rows = np.fromiter((self.index.setdefault(tuple(v), len(self.index)) for v in voxels.tolist()), np.intp)
        if len(self.index) > self.cells.shape[1]:
            extra = max(len(self.index) - self.cells.shape[1], self.cells.shape[1])
            self.cells = np.pad(self.cells, ((0, 0), (0, extra)), constant_values=-1)
        self.cells[:3, rows] = voxels.T
        delta = voxels[:, :2] * RES - camera[:2]
        quadrant = (delta[:, 0] < 0).astype(int) + 2 * (delta[:, 1] < 0)
        self.cells[3 + quadrant, rows] = step

    def query(self, step, lo, hi):
        low, high = (lo - 0.25) / RES, (hi + 0.25) / RES
        cells = self.cells[:, :len(self.index)]
        inside = np.all((cells[:3] >= low[:, None]) & (cells[:3] <= high[:, None]), axis=0)
        sources = cells[3:, inside]
        votes = np.bincount(sources[(sources >= 0) & (sources < step)])
        corners = np.array(list(itertools.product(*zip(lo, hi))))
        found = []
        for old in sorted(np.flatnonzero(votes >= 5).tolist(), key=lambda s: (-votes[s], -s)):
            box = project_box(corners, *self.cameras[old])
            if box is None:
                continue
            x, y, right, bottom = box
            pixels = [int(y), int(x), int(np.ceil(bottom)), int(np.ceil(right))]
            found.append(dict(step=old, votes=int(votes[old]), px_box=pixels))
            if len(found) == 3:
                break
        return found

    def annotate(self, detection, points):
        lo, hi = np.percentile(points, [5, 95], axis=0)
        detection.update(lo=lo.tolist(), hi=hi.tolist(), recall=self.query(detection["step"], lo, hi))


@dataclass
class Template:
    term: str
    world: np.ndarray
    local: np.ndarray
    source: int


class Sam3Scene:
    """Use RGB, calibrated depth, proprioception and estimated local poses only."""

    def __init__(self, address, returns, terms, min_pixels):
        self.address, self.returns = address, returns
        self.terms = list(terms)
        self.min_pixels = min_pixels
        # Keep task evidence outside the graph. This is a capacity limit, not a recognition threshold.
        self.history = deque(maxlen=64)
        # Only review boundaries have graph IDs. Use "1" for all sensor ticks or "0" to disable retrieval.
        mode = os.getenv("HV_FRAME_RECALL", "committed")
        self.frames = FrameMemory() if mode in ("1", "committed") else None
        self.committed_only = mode == "committed"
        self.pending = None
        self.reviewed = False
        self.trace = Path(os.environ["HV_RECALL_TRACE"]) if os.getenv("HV_RECALL_TRACE") else None
        if self.trace:
            self.trace.mkdir(parents=True, exist_ok=True)
        self.templates = {}
        self.closed = set()
        self.unconfirmed = {}
        self.seeking = set()
        # A manual release disables both filtering and box prompts. Keep at most one inactive
        # visual reference per hand until the fingers open, in case the declaration is corrected.
        self.empty = {}
        self.declarations = {}
        self.command_since = {}
        self.commands = {}
        self.reject_log = None
        self.judge = judge_enabled()

    def record_commands(self, step, action):
        for arm, idx in (("left", 14), ("right", 22)):
            command = float(action[idx])
            if arm not in self.commands or np.sign(command) != np.sign(self.commands[arm]):
                self.command_since[arm] = step
                self.declarations.pop(arm, None)
            self.commands[arm] = command

    def review(self, step):
        """Keep the prior index intact for any more point prompts at this boundary."""
        if self.pending is not None and self.pending[0] == step:
            self.reviewed = True

    def observe_hands(self, pose):
        """Anchor the last contact view at closure, before the hand lifts the object."""
        closed = set(self.returns.hands)
        for arm in self.closed - closed:
            self.templates.pop(arm, None)
            self.unconfirmed.pop(arm, None)
            self.seeking.discard(arm)
            self.empty.pop(arm, None)
        for arm in closed - self.closed:
            self._anchor(arm, pose)
        self.closed = closed

    def _anchor(self, arm, pose, current=None):
        base = Rotation.from_quat(pose[3:])
        p, r = self.returns.hands[arm]
        hand = pose[:3] + base.apply(p)
        for step, name, points in reversed(self.history):
            if current is not None and step != current:
                break
            if np.linalg.norm(points - hand, axis=1).min() <= RES:
                local = (base * r).inv().apply(points - hand)
                self.templates[arm] = Template(name, points, local, step)
                return

    def hand_state(self, widths, step=None):
        hands = {}
        for arm, width in widths.items():
            since = self.unconfirmed.get(arm)
            bound = arm in self.returns.grasps
            hands[arm] = dict(grasped=arm in self.closed, width_m=round(float(width), 5),
                              binding="unconfirmed" if since is not None else "confirmed" if bound else "unbound",
                              unconfirmed_since=since, awaiting_motion=arm in self.seeking)
            if self.judge:
                # Command, gap and the Agent's own statement. No grasp verdict.
                del hands[arm]["grasped"], hands[arm]["width_m"]
                said = {"held": "holding", "empty": "empty"}.get(self.declarations.get(arm))
                hands[arm] = dict(command="closed" if arm in self.closed else "open",
                                  width_mm=round(1000 * float(width), 1), declared=said, **hands[arm])
                continue
            if step is not None:
                from robots.behavior.phase_state import evidence

                template = self.templates.get(arm)
                age = step - self.command_since[arm] + 1 if arm in self.command_since else 0
                hands[arm]["evidence"] = evidence(
                    self.commands.get(arm, 1.), float(width), age, template.term if template else None,
                    hands[arm]["binding"], since, self.declarations.get(arm), self.returns.trackers.get(arm),
                )
                if self.returns.uncertain(arm):
                    hands[arm]["grasped"] = None
        return hands

    def declare(self, arm, state, step, pose):
        """An assertion never creates geometry. A new anchor needs independent motion evidence."""
        if arm not in ("left", "right") or state not in ("empty", "held"):
            raise ValueError("Choose left/right and empty/held")
        from robots.behavior.phase_state import panel_enabled

        if panel_enabled():
            self.declarations[arm] = state
            if state == "held" and (arm not in self.closed or self.returns.uncertain(arm)):
                if arm in self.empty:
                    prior = self.empty.pop(arm)
                    if prior is not None:
                        self.templates[arm] = prior
                    self.seeking.add(arm)
                return
        if state == "held" and arm not in self.closed:
            raise ValueError("That gripper command is open, so the hand cannot be holding anything." if self.judge
                             else "The fingers are open or closed on air. Check the wrist before declaring held.")
        if self.judge:
            self.declarations[arm] = state
            if state == "held" and arm in self.returns.grasps and arm not in self.unconfirmed.keys() | self.seeking:
                return  # The statement agrees with a confirmed binding. Keep its geometry.
        prior = self.templates.pop(arm, None)
        if state == "empty":
            self.returns.grasps.pop(arm, None)
            self.unconfirmed.pop(arm, None)
            self.seeking.discard(arm)
            if arm in self.closed:
                self.empty.setdefault(arm, prior)
        else:
            prior = self.empty.pop(arm, None) or prior
            self.seeking.add(arm)
            self._anchor(arm, pose, step)
            if arm not in self.templates and prior is not None:
                # The visible rim can be far from the fingers or entirely occluded. Prompt SAM
                # from the old view, but test motion relative to this declaration, not the old lift.
                world = self._transport(arm, prior.local, pose)
                self.templates[arm] = Template(prior.term, world, prior.local, prior.source)

    def prepare_inspection(self, step, pose):
        for arm in self.closed - self.empty.keys() - self.returns.grasps.keys():
            if arm not in self.seeking:
                self.seeking.add(arm)
                self._anchor(arm, pose, step)

    def _transport(self, arm, local, pose):
        p, r = self.returns.hands[arm]
        return Rotation.from_quat(pose[3:]).apply(r.apply(local) + p) + pose[:3]

    def _guides(self, pose, camera, k, shape):
        guides, predictions = [], {}
        for arm, template in self.templates.items():
            moved = self._transport(arm, template.local, pose)
            box = project_box(moved, camera, k, shape)
            if box is not None:
                guides.append(dict(label="@" + arm, box=box))
                predictions[arm] = moved
        return guides, predictions

    def _confirm(self, arm, observed, moved, pose, step):
        """Compare visible surface distances under rigid transport and a static object."""
        template = self.templates[arm]
        fresh = arm not in self.returns.grasps or arm in self.seeking
        # Even at full travel a wide object can follow the hand. Fresh bindings always need
        # the same visible displacement and static comparison, regardless of the grip label.
        if fresh and np.linalg.norm((moved - template.world).mean(0)) < RES:
            return False
        carried = cKDTree(moved).query(observed)[0]
        if np.median(carried) > RES:
            return False
        if fresh:
            static = cKDTree(template.world).query(observed)[0]
            if np.median(carried) >= np.median(static):
                return False
        # Refresh from measured inliers while retaining the original occluded faces. Never grow
        # recursively from a previous prediction, which could accumulate pixels on neighbouring furniture.
        p, r = self.returns.hands[arm]
        inliers = observed[carried <= RES]
        base = Rotation.from_quat(pose[3:]).inv().apply(inliers - pose[:3])
        measured = r.inv().apply(base - p)
        self.returns.attach(arm, np.vstack((template.local, measured)))
        if arm in self.seeking:
            # Keep the old extent for occluded returns, but guide future images from this new measurement.
            self.templates[arm] = Template(template.term, inliers, measured, step)
            self.seeking.remove(arm)
        return True

    def _head_evidence(self, step, confirmed):
        # A missed mask, an inconsistent box and an out-of-view hand all lack visual confirmation.
        for arm in self.returns.grasps:
            if arm in confirmed:
                self.unconfirmed.pop(arm, None)
            else:
                self.unconfirmed.setdefault(arm, step)

    def detect(self, step, rgb, xyz, camera, k, nav, proprio, *, full=True, write_map=True, point=None):
        """One RGB encoder pass for graph queries and projected hand templates."""
        self.far = None  # HV_FAR_CANDIDATE=1: a clicked region too small to measure
        far = point is not None and os.getenv("HV_FAR_CANDIDATE") == "1"
        if self.pending is not None and self.pending[0] < step:
            if self.reviewed or not self.committed_only:
                self.frames.insert(*self.pending)
            self.pending, self.reviewed = None, False
        prompts = list(dict.fromkeys([*SCENE_VOCAB, *self.terms])) if full else self.terms
        if point is None:
            guides, predicted = self._guides(nav.pose, camera, k, rgb.shape[:2])
        else:
            term, x, y = point
            if term not in self.terms or not (0 <= x < xyz.shape[1] and 0 <= y < xyz.shape[0]):
                raise ValueError("Select one current task noun and one visible head pixel")
            scale = np.array(rgb.shape[1::-1]) / xyz.shape[1::-1]
            xy = (np.array([x, y]) + 0.5) * scale - 0.5
            prompts, predicted, write_map = [], {}, False
            guides = [dict(label=term, points=[xy.tolist()], labels=[1])]
        path = self.reject_log or os.getenv("HV_SAM3_REJECT_LOG")
        if path == "0":
            path = None
        elif path == "1":
            path = "sam3_rejected.jsonl"
        rejected, records = [], []
        opts = {"rejected": rejected} if path else {}
        outputs = segment(self.address, rgb, prompts, guides, **opts) if prompts or guides else []
        valid = np.isfinite(xyz).all(-1) & np.any(xyz != 0, axis=-1)

        def record(label, score, mask, reason):
            if not path or score < .2:
                return
            r, c = np.where(mask)
            box = [int(r.min()), int(c.min()), int(r.max()), int(c.max())] if len(r) else None
            source = "point" if point is not None else "box" if label.startswith("@") else "text"
            records.append(dict(step=step, source=source, label=label, score=float(score),
                                pixels=len(r), px_box=box, reason=reason))

        for label, score, mask in rejected:
            record(label, score, sample_grid(mask, valid.shape) & valid, "score")
        detections, masks = [], []
        omitted = np.zeros_like(valid)
        confirmed = set()
        # A guided instance and a text query can describe the same pixels.
        for name, score, mask in sorted(outputs, key=lambda item: (not item[0].startswith("@"), -item[1])):
            label = name
            guided = name in ("@left", "@right")
            arm = name[1:] if guided else None
            if guided:
                name = self.templates[arm].term
            mask = sample_grid(mask, valid.shape) & valid
            if mask.sum() < self.min_pixels:
                record(label, score, mask, "area")
                if far:
                    self.far = dict(label=name, score=float(score), pixels=int(mask.sum()))
                continue
            if guided or name in self.terms:
                cell = RES
                if os.getenv("HV_FG_RANGE") == "1":
                    # Far away, neighbouring depth pixels lie more than one map voxel apart: connect at their spacing.
                    focal = k[0, 0] * valid.shape[1] / rgb.shape[1]
                    cell = max(RES, float(np.median(np.linalg.norm(xyz[mask] - camera[:3], axis=1))) / focal)
                mask[mask] = foreground(xyz[mask], cell)
            if path and mask.sum() < self.min_pixels:
                record(label, score, mask, "foreground_area")
            if far and mask.sum() < self.min_pixels:
                self.far = dict(label=name, score=float(score), pixels=int(mask.sum()))
            if point is not None and not mask[y, x]:
                continue
            if mask.sum() < self.min_pixels:
                continue
            if any(
                d["category"] == name and (mask & m).sum() * 2 > min(mask.sum(), m.sum())
                for d, m in zip(detections, masks)
            ):
                continue
            points = xyz[mask]
            if guided:
                # A box has no class of its own. Do not label arbitrary foreground as the held item.
                first_contact = arm not in self.returns.grasps and arm not in self.seeking
                if not nav.tracking or not self._confirm(arm, points, predicted[arm], nav.pose, step):
                    continue
                if write_map and first_contact:
                    nav.forget_payload(self.templates[arm].world)
                confirmed.add(arm)
                omitted |= mask
            if name in self.terms and nav.tracking:
                self.history.append((step, name, points))
            rows, cols = np.where(mask)
            lo, hi = np.percentile(points, [5, 95], axis=0)  # the box of annotate(), for every source
            detections.append(
                dict(
                    step=step,
                    category=name,
                    score=score,
                    pixels=len(points),
                    px_box=[int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
                    center=np.median(points, axis=0).astype(float).round(4).tolist(),
                    lo=lo.tolist(),
                    hi=hi.tolist(),
                    mask_index=len(masks),
                    source="sam3_point" if point is not None else "sam3_box" if guided else "sam3_text",
                )
            )
            masks.append(mask)
            if self.frames is not None and detections[-1]["source"] in ("sam3_text", "sam3_point"):
                self.frames.annotate(detections[-1], points)

        if records:
            try:
                with Path(path).open("a") as stream:
                    for row in records:
                        print(json.dumps(row), file=stream)
            except OSError as exc:
                warnings.warn(f"Could not save SAM 3 audit: {exc}")
        if point is None:
            self._head_evidence(step, confirmed)
        if nav.tracking:
            for arm in self.seeking - self.templates.keys():
                self._anchor(arm, nav.pose, step)

        if write_map and nav.tracking:
            # Self geometry and confirmed payloads also mask camera hits during full occlusion.
            stride = max(1, round(xyz.shape[0] / 75))
            samples = np.s_[::stride, ::stride]
            hits = xyz[samples][(valid & ~omitted)[samples]]
            local = Rotation.from_quat(nav.pose[3:]).inv().apply(hits - nav.pose[:3])
            clean = hits[~self.returns.lidar_mask(local, proprio)]
            nav.obstacles(clean)
            if self.frames is not None or self.trace:
                # Address historical images on the 224 px planner grid, not the SAM encoder grid.
                intrinsics = k.astype(float).copy()
                intrinsics[:2] *= (np.array(valid.shape[::-1]) / rgb.shape[1::-1])[:, None]
                voxels = np.unique(np.rint(clean / RES).astype(np.int32), axis=0)
                if self.frames is not None:
                    self.pending = step, camera.copy(), intrinsics, valid.shape, voxels
                if self.trace:
                    np.savez(self.trace / f"{step:05d}.npz", voxels=voxels, k=intrinsics, camera=camera)
        return detections, masks
