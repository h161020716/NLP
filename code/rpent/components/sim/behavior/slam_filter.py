"""R1Pro self returns and grasped geometry, local to a single navigation map."""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from components.sim.behavior.slam_map import RES
from robots.behavior.gripper import GripTracker, grasped, judge_enabled, tri_enabled


# Support planes on 13 axes (one of each opposite pair), expressed in the gripper frame.
_AXES = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if v > (0, 0, 0)], dtype=float)
_AXES /= np.linalg.norm(_AXES, axis=1, keepdims=True)
_CARTESIAN = np.count_nonzero(_AXES, axis=1) == 1

# Project the half-extent of one depth voxel onto each plane normal.
_HALF_VOXEL = (RES / 2) * np.abs(_AXES).sum(axis=1)


@dataclass
class _Grasp:
    ids: frozenset
    world: np.ndarray | None
    local: np.ndarray | None
    bounds: np.ndarray | None = None


def _bounds(local):
    projection = local @ _AXES.T
    return np.stack([projection.min(axis=0) - _HALF_VOXEL, projection.max(axis=0) + _HALF_VOXEL])


class ReturnFilter:
    """Use only joint sensors, gripper commands and segmented depth. Never consult task/held truth."""

    def __init__(self, urdf):
        self.grasps = {}
        self.hands = {}
        self.trackers = {s: GripTracker() for s in ("left", "right")} if tri_enabled() else {}
        # Use the shipped link-local collision spheres without starting a motion planner.
        model = Path(urdf).parent.parent
        config = model / "curobo" / "r1pro_description_curobo_default.yaml"
        spheres = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
        self.chain = []
        self.arm_limits = {}
        for joint in ET.parse(urdf).iter("joint"):
            name = joint.get("name")
            if not name.startswith(("torso_", "left_", "right_", "zed_")):
                continue
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz"), sep=" ")
            rot = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if "_arm_joint" in name and joint.get("type") == "revolute":
                limit = joint.find("limit")
                self.arm_limits[child] = (axis, *(float(limit.get(k)) for k in ("lower", "upper", "velocity")))
            balls = np.array([(*s["center"], s["radius"]) for s in spheres.get(child, [])])
            self.chain.append((name, joint.get("type"), parent, child, xyz, rot, axis, balls))

    def observe(self, proprio, action):
        """Refresh hand frames before either sensor contributes to the map."""
        self.hands.clear()
        for arm, index in (("left", 14), ("right", 22)):
            width = proprio(f"gripper_{arm}_qpos").sum()
            if judge_enabled():
                # No width window. A hand closed on air finds no template and filters nothing.
                active = action[index] < 0
            elif self.trackers:
                label = self.trackers[arm].update(action[index], width)
                active = label != "empty" and (action[index] < 0 or arm in self.grasps)
            else:
                active = grasped(action[index], width)
            # A tentative contact needs a frame for anchoring and for carrying a previous binding.
            if active:
                self.hands[arm] = proprio(f"eef_{arm}_pos"), Rotation.from_quat(proprio(f"eef_{arm}_quat"))
            else:
                self.grasps.pop(arm, None)

    def uncertain(self, arm):
        return arm in self.trackers and self.trackers[arm].grip == "uncertain"

    def camera(self, groups, pose):
        """Bind a near-contact segment only after it moves with the hand. Return mesh IDs to omit."""
        skip = set()
        base = Rotation.from_quat(pose[3:])
        for arm, (pos, rot) in self.hands.items():
            if self.uncertain(arm):
                prior = self.grasps.get(arm)
                if prior is not None and prior.bounds is not None:
                    skip.update(prior.ids)
                    continue
                # An unbound tentative contact must pass the independent motion test below.
            hand = pose[:3] + base.apply(pos)
            orientation = base * rot
            grasp = self.grasps.get(arm)
            candidates = []
            for ids, points in groups:
                distance = np.linalg.norm(points - hand, axis=1).min()
                same = grasp is not None and not grasp.ids.isdisjoint(ids)
                if distance <= RES:
                    candidates.append((not same, distance, ids, points))
                elif same:
                    # A visible object separated from the fingers is no longer carried.
                    self.grasps.pop(arm, None)
                    grasp = None
            if not candidates:
                continue
            new, _, ids, points = min(candidates, key=lambda item: item[:2])
            local = orientation.inv().apply(points - hand)
            if new:
                if grasp is not None and grasp.bounds is not None:
                    # A neighbouring object cannot replace a temporarily occluded payload.
                    continue
                self.grasps[arm] = _Grasp(frozenset(ids), points.mean(axis=0), local.mean(axis=0))
                continue
            if grasp.bounds is None:
                # Wait until the static and hand-attached predictions differ by a map cell.
                predicted = hand + orientation.apply(grasp.local)
                if np.linalg.norm(predicted - grasp.world) < RES:
                    continue
                observed = points.mean(axis=0)
                if np.linalg.norm(observed - predicted) >= np.linalg.norm(observed - grasp.world):
                    self.grasps[arm] = _Grasp(frozenset(ids), observed, local.mean(axis=0))
                    continue
            grasp.ids = frozenset(ids)
            grasp.bounds = _bounds(local)
            skip.update(ids)
        return skip

    def attach(self, arm, local):
        """Install a motion-confirmed RGB-D template in the current hand frame, without mesh IDs."""
        if arm not in self.hands:
            raise ValueError("Cannot bind an open hand")
        bounds = _bounds(local)
        previous = self.grasps.get(arm)
        if previous is not None and previous.bounds is not None:
            bounds[0] = np.minimum(previous.bounds[0], bounds[0])
            bounds[1] = np.maximum(previous.bounds[1], bounds[1])
        self.grasps[arm] = _Grasp(frozenset(), None, None, bounds)

    def _frames(self, proprio):
        joints = {f"torso_joint{i}": q for i, q in enumerate(proprio("trunk_qpos"), 1)}
        for arm in ("left", "right"):
            for link in ("arm", "gripper"):
                prefix = "arm" if link == "arm" else "gripper_finger"
                for i, q in enumerate(proprio(f"{link}_{arm}_qpos"), 1):
                    joints[f"{arm}_{prefix}_joint{i}"] = q
        frames = {"base_link": (np.zeros(3), Rotation.identity())}
        for name, kind, parent, child, xyz, rot, axis, balls in self.chain:
            p, r = frames[parent]
            p, r = p + r.apply(xyz), r * rot
            if kind == "revolute":
                r = r * Rotation.from_rotvec(axis * joints[name])
            elif kind == "prismatic":
                p = p + r.apply(axis * joints[name])
            frames[child] = p, r
            yield child, p, r, balls

    def wrist_pose(self, arm, proprio):
        """R1Pro wrist optics relative to the base, from URDF and the fixed sensor calibration."""
        for link, p, r, _ in self._frames(proprio):
            if link == f"{arm}_realsense_link":
                # Both wrist cameras are at their mount origin, rotated 180° about (1,-1,0).
                optics = Rotation.from_quat([1, -1, 0, 0])
                return np.r_[p, (r * optics).as_quat()]
        raise ValueError(f"No wrist camera for {arm}")

    def _spheres(self, proprio):
        for _, p, r, balls in self._frames(proprio):
            if len(balls):
                yield p + r.apply(balls[:, :3]), balls[:, 3]

    def body(self, proprio, bold=False):
        """Links and attached payloads as base-frame spheres for the planner. Same sensors as the masks.

        Bold keeps the payload to the 13 planes of the lidar mask without their voxel padding.
        """
        centers, radii = map(list, zip(*self._spheres(proprio)))
        for side, grasp in self.grasps.items():
            if grasp.bounds is None or side not in self.hands:
                continue
            p, r = self.hands[side]
            planes = grasp.bounds + bold * np.outer([1, -1], _HALF_VOXEL)
            lo, hi = planes[:, _CARTESIAN] @ _AXES[_CARTESIAN]
            # Fill the hand-frame box at map resolution, faces included.
            axes = (np.linspace(a, b, int(np.ceil((b - a) / RES)) + 1) for a, b in zip(lo, hi))
            fill = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            if bold:
                side = fill @ _AXES.T
                fill = fill[((side >= planes[0] - 1e-9) & (side <= planes[1] + 1e-9)).all(axis=1)]
            centers.append(p + r.apply(fill))
            radii.append(np.full(len(centers[-1]), RES / 2))
        return np.concatenate(centers), np.concatenate(radii)

    def carry_view(self, nav, proprio):
        """Probe only. Local obstacle cells, link disks and projected hand-frame boxes from live sensors."""
        rotation = Rotation.from_quat(nav.pose[3:])
        view = dict(tilt_deg=nav.tilt_deg,  # the map pose is level by construction
                    up=rotation.as_matrix()[:, 2].tolist(),
                    boxes={}, disks=[], cells=[], resolution=RES)
        if not self.hands or not nav.tracking:
            return view
        # Project using the current body attitude. Map obstacles are vertical columns.
        for centers, radii in self._spheres(proprio):
            world = rotation.apply(centers)
            keep = (world[:, 2] + radii > .07) & (world[:, 2] - radii < 1.45)
            view["disks"].extend(np.c_[world[keep, :2], radii[keep]].tolist())
        for side, grasp in self.grasps.items():
            if grasp.bounds is None or side not in self.hands:
                continue
            p, r = self.hands[side]
            # Cartesian axes in _AXES are z,y,x. Recover x,y,z before rotating all eight corners.
            lo, hi = grasp.bounds[:, _CARTESIAN] @ _AXES[_CARTESIAN]
            corners = rotation.apply(p + r.apply(list(itertools.product(*zip(lo, hi)))))
            if corners[:, 2].max() > .07 and corners[:, 2].min() < 1.45:
                view["boxes"][side] = corners[:, :2].tolist()
        center = nav.cells(nav.pose[:2])
        radius = max((np.linalg.norm(p) for box in view["boxes"].values() for p in box), default=0.)
        extent = int(np.ceil((max(1.4, radius) + .35) / RES))
        x, y = np.maximum(0, center - extent)
        grid = nav.grid[x:center[0]+extent+1, y:center[1]+extent+1]
        view["cells"] = ((np.argwhere(grid > 0) + [x, y]) * RES + nav.offset - nav.pose[:2]).tolist()
        return view

    def lidar_mask(self, points, proprio):
        """True for returns on the robot or attached geometry. Input is in the base frame."""
        hit = np.zeros(len(points), dtype=bool)
        groups, sizes = zip(*self._spheres(proprio))
        centers = np.concatenate(groups)
        radii = np.concatenate(sizes) + RES / 2
        lo = (centers - radii[:, None]).min(axis=0)
        hi = (centers + radii[:, None]).max(axis=0)
        # The box only limits the search. Keep returns in gaps between links.
        idx = np.flatnonzero(((points >= lo) & (points <= hi)).all(axis=1))
        if len(idx):
            d = points[idx, None] - centers
            hit[idx] = (np.sum(d * d, axis=2) <= radii**2).any(axis=1)
        for arm, grasp in self.grasps.items():
            if grasp.bounds is None:
                continue
            pos, rot = self.hands[arm]
            lo, hi = grasp.bounds
            # Bound the search by the three Cartesian projections of the same payload.
            extent = np.maximum(abs(lo[_CARTESIAN]), abs(hi[_CARTESIAN]))
            delta = points - pos
            idx = np.flatnonzero(np.sum(delta**2, axis=1) <= extent @ extent)
            if len(idx):
                proj = rot.inv().apply(delta[idx]) @ _AXES.T
                hit[idx] |= ((proj >= lo) & (proj <= hi)).all(axis=1)
        return hit
