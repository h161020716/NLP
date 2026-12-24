"""Episode-local occupancy grid. Only registered sensor observations enter the planner."""
from __future__ import annotations

import heapq
import math
import os

import numpy as np
from scipy.ndimage import binary_propagation, distance_transform_edt, maximum_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from lioslam import link
from lioslam.scan import MOUNT, SELF_RADIUS, drop_robot

RES = 0.05
SIZE = int(os.getenv("HV_MAP_CELLS", "800"))  # cells per side, centred on the start: 800 x 5 cm = a 40 m map
RADIUS = 0.33
NEIGHBORS = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
HEADINGS = 16  # HV_NAV_BODY plans over cell and heading.
STEP = 2 * math.pi / HEADINGS
MARGIN = 0.05  # one cell for position quantization and tracking
TURN = 2.  # cost of one heading step in cells: a half turn costs as much as 0.8 m forward


def body_shape(centers, radii, bold=False):
    """Per heading: cell offsets and the lowest height bin the measured body fills there.

    Input is spheres in the base frame (links and payload). Each heading covers its whole bin,
    so a turn between neighbouring headings is checked along the way. Cells inside the base
    circle are left to the clearance test. Bold drops the margin and checks the bin centre only.
    """
    margin = 0. if bold else MARGIN
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1) + margin
    half = RES / 2
    n = int(np.ceil((np.linalg.norm(centers[:, :2], axis=1) + radii).max(initial=0.) / half)) + 1
    # Sample points off the cell borders, so one heading alone leaves no holes when binned.
    axis = (np.arange(-n, n) + .5) * half
    low = np.full((len(axis), len(axis)), 99, dtype=np.int16)
    # One registration bin below the surface, as in forget_payload.
    bins = np.maximum(0, np.rint((centers[:, 2] - radii + margin) / RES).astype(int) - 1)
    for (x, y, _), r, z in zip(centers, radii, bins):
        i = slice(*np.searchsorted(axis, [x - r, x + r]))
        j = slice(*np.searchsorted(axis, [y - r, y + r]))
        inside = (axis[i, None] - x)**2 + (axis[None, j] - y)**2 <= r * r
        low[i, j][inside] = np.minimum(low[i, j][inside], z)
    i, j = np.nonzero(low < 99)
    points, height = np.c_[axis[i], axis[j]], low[i, j]
    reach = np.linalg.norm(points, axis=1).max(initial=0.)
    turns = max(2, int(np.ceil(reach * STEP / half)) + 1)
    size = int(np.ceil(reach / RES)) + 1
    shape = []
    for h in range(HEADINGS):
        cells = np.full((2 * size + 1, 2 * size + 1), 99, dtype=np.int16)
        for angle in h * STEP + (np.zeros(1) if bold else np.linspace(-STEP / 2, STEP / 2, turns)):
            c, s = math.cos(angle), math.sin(angle)
            i = np.rint((points[:, 0] * c - points[:, 1] * s) / RES).astype(int) + size
            j = np.rint((points[:, 0] * s + points[:, 1] * c) / RES).astype(int) + size
            np.minimum.at(cells, (i, j), height)
        i, j = np.nonzero(cells < 99)
        keep = np.hypot(i - size, j - size) * RES > RADIUS - RES
        shape.append(np.c_[i - size, j - size, cells[i, j]][keep])
    return shape


def _enter(grid):
    """Cells a route may enter: observed free, or unknown within 20 cm of observed free (holes between beams)."""
    return (grid < 0) | (grid == 0) & maximum_filter(grid < 0, size=9, mode="constant")


def _top(occupied, heights):
    """Highest observed bin per occupied column, -1 when free. An unrecorded height is full height."""
    return np.where(occupied > 0, np.where(heights > 0, np.log2(np.maximum(heights, 1)), 29), -1).astype(np.int8)


def _contacts(top, cells, x, y):
    """Body cells of one heading whose column reaches their lowest height, with the base centre on map cells x, y."""
    i = np.clip(np.add.outer(x, cells[:, 0]), 0, SIZE - 1)
    j = np.clip(np.add.outer(y, cells[:, 1]), 0, SIZE - 1)
    return np.count_nonzero(top[i, j] >= cells[:, 2], axis=-1)


def _togo(grid, clearance, seeds):
    """Cost of the base-only route of path() from every cell to the goal cells. Infinite where there is none."""
    n, m = grid.shape
    index = np.arange(n * m).reshape(n, m)
    enter = _enter(grid)
    weight = 1 + 4 * np.maximum(0, 0.5 - clearance) + 0.25 * (grid == 0)
    edges = []
    for dx, dy, length in NEIGHBORS:
        here = slice(max(0, -dx), n - max(0, dx)), slice(max(0, -dy), m - max(0, dy))
        nxt = slice(max(0, dx), n - max(0, -dx)), slice(max(0, dy), m - max(0, -dy))
        ok = enter[nxt] & (clearance[nxt] >= np.minimum(RADIUS, clearance[here]))
        edges.append((length * weight[nxt][ok], index[nxt][ok], index[here][ok]))
    cost, source, sink = map(np.concatenate, zip(*edges))
    # Reversed edges: one pass from the goal gives the cost to go from everywhere.
    return dijkstra(csr_matrix((cost, (source, sink)), shape=(n * m, n * m)), indices=seeds, min_only=True).reshape(n, m)


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def planar(pose):
    x, y, _z, qx, qy, qz, qw = pose
    return [round(float(x), 4), round(float(y), 4),
            round(math.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz)), 4)]


class SlamMap:
    """Pose in the start-aligned world frame, with laser free space and laser/depth obstacles."""

    def __init__(self, origin, frame):
        self.origin = self.pose = np.asarray(origin, dtype=float)
        self.frame = frame
        self.tracking = False
        self.last = 0
        self.grid = np.zeros((SIZE, SIZE), dtype=np.int8)  # negative free, zero unknown, positive occupied
        self.offset = self.origin[:2] - SIZE // 2 * RES
        # One bit per 5 cm vertical bin up to 1.45 m. Retain independent support in the same column.
        self.body = os.getenv("HV_NAV_BODY") == "1"
        self.bold = os.getenv("HV_NAV_BOLD") == "1"
        self._heights = (np.zeros_like(self.grid, dtype=np.uint32)
                         if self.body or os.getenv("HV_PAYLOAD_ORIGIN") == "1" else None)

    def cells(self, xy):
        return np.rint((xy - self.offset) / RES).astype(int)

    def _on_map(self):
        cell = self.cells(self.pose[:2])
        return bool(((cell >= 0) & (cell < SIZE)).all())

    def _indices(self, xy):
        ij = self.cells(xy)
        return tuple(ij[((ij >= 0) & (ij < SIZE)).all(axis=1)].T)

    def _columns(self, points):
        ij = self.cells(points[:, :2])
        valid = ((ij >= 0) & (ij < SIZE)).all(axis=1)
        z = np.rint(points[valid, 2] / RES).astype(np.uint32)
        return tuple(ij[valid].T), np.left_shift(np.uint32(1), z)

    def obstacles(self, xyz):
        p = xyz.reshape(-1, 3)
        distance = np.linalg.norm(p[:, :2] - self.pose[:2], axis=1)
        valid = (p[:, 2] > 0.07) & (p[:, 2] < 1.45) & (distance > SELF_RADIUS) & (distance < 7)
        if self.body:
            # Laser beams pass above a low column. Only the floor seen through it removes it.
            floor = self._indices(p[(np.abs(p[:, 2]) < 0.03) & (distance < 7), :2])
            low = (self.grid[floor] > 0) & (self._heights[floor] < self._beam)
            self.grid[floor] = np.where(low, self.grid[floor] - 2, self.grid[floor])
        if self._heights is None:
            idx = self._indices(p[valid, :2])
        else:
            idx, bins = self._columns(p[valid])
            self._heights[idx] = np.where(self.grid[idx] > 0, self._heights[idx], 0)
            np.bitwise_or.at(self._heights, idx, bins)
        self.grid[idx] = np.minimum(8, np.maximum(0, self.grid[idx]) + 3)

    def forget_payload(self, xyz):
        """Invalidate only columns explained by the original object mask after confirmed transport."""
        if self._heights is None or not self.tracking:
            return 0
        valid = (xyz[:, 2] > .07) & (xyz[:, 2] < 1.45)
        idx, bins = self._columns(xyz[valid])
        if not len(bins):
            return 0
        # Account for one voxel of registration error in the height test only. Never enlarge
        # the set of XY columns to clear beyond the actual contact mask.
        x, y = (i - i.min() + 1 for i in idx)
        patch = np.zeros((x.max() + 2, y.max() + 2), dtype=np.uint32)
        np.bitwise_or.at(patch, (x, y), bins | (bins << 1) | (bins >> 1))
        support = np.bitwise_or.reduce([patch[x + i, y + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        seen = self._heights[idx]
        explained = (self.grid[idx] > 0) & (seen != 0) & ((seen & ~support) == 0)
        remove = np.unique(np.ravel_multi_index(idx, self.grid.shape)[explained])
        self.grid.flat[remove] = 0  # Unknown until observed. A lifted object does not prove free space.
        self._heights.flat[remove] = 0
        return len(remove)

    def update(self, slam, scan, step, returns=None, proprio=None):
        if slam["frame"] != self.frame:
            raise RuntimeError("SLAM frame changed during navigation")
        self.tracking = bool(slam["tracking"] and slam["base"] is not None and step - slam["step"] <= 3)
        if not self.tracking or slam["step"] == self.last:
            return
        self.last = slam["step"]
        # The base rolls on a level floor, and FAST-LIO2's height and lean drift with nothing to correct them
        # (46 cm and 4.7 deg in bm24 t94-i00), which lifts the floor into the obstacle band. Keep x, y and yaw.
        base = np.asarray(slam["base"], dtype=float)
        self.tilt_deg = float(np.degrees(np.arccos(np.clip(Rotation.from_quat(base[3:]).as_matrix()[2, 2], -1, 1))))
        yaw = Rotation.from_euler("z", planar(base)[2])
        self.pose = link.compose(self.origin, np.r_[base[:2], 0., yaw.as_quat()])
        rotation = Rotation.from_quat(self.pose[3:])
        lidar = self.pose[:3] + rotation.apply(MOUNT)
        hits = drop_robot(scan, MOUNT, SELF_RADIUS)
        points = rotation.apply(hits) + lidar
        # Near-horizontal beams clear observed space. Never clear through the endpoint of a ray.
        rays = points[np.abs(points[:, 2] - lidar[2]) < 0.065, :2] - lidar[:2]
        if len(rays):
            lengths = np.linalg.norm(rays, axis=1)
            bins = np.rint(np.arctan2(rays[:, 1], rays[:, 0]) * (240 / math.pi)).astype(int) % 480
            order = np.argsort(lengths)
            idx = order[np.unique(bins[order], return_index=True)[1]]
            distances = np.arange(0, 6, RES * 0.8)
            i, j = np.where(distances[None, :] < lengths[idx, None] - 0.07)
            free = lidar[:2] + rays[idx[i]] * (distances[j] / lengths[idx[i]])[:, None]
            cells = self._indices(free)
            if self.body:
                # A beam at sensor height says nothing about a column that ends below it.
                keep = (self.grid[cells] <= 0) | (self._heights[cells] >= self._beam)
                cells = tuple(c[keep] for c in cells)
            self.grid[cells] = np.maximum(-5, self.grid[cells] - 1)
        # Self hits still terminate their rays. Filtering before ray selection would clear behind a held object.
        if returns is not None:
            points = points[~returns.lidar_mask(hits + MOUNT, proprio)]
        self.obstacles(points)
        x, y = self.cells(self.pose[:2])
        self.grid[x-5:x+6, y-5:y+6] = -5

    # Height bits below the lowest clearing beam (sensor height minus the 6.5 cm band).
    _beam = np.uint32(1 << round((MOUNT[2] - 0.065) / RES))

    tilt_deg = 0.  # SLAM's lean of the base in its start frame: the tipping reading, not used for geometry

    def _overlay(self, known):
        """Grid and heights with the footprints of known low boxes [lo, hi] stamped in, for one plan only."""
        if not known:
            return self.grid, self._heights
        grid = self.grid.copy()
        heights = None if self._heights is None else self._heights.copy()
        for lo, hi in known:
            bottom, top = (max(0, round(z / RES)) for z in (lo[2], hi[2]))
            if 1 << top >= int(self._beam):
                continue  # The laser sees it. Its axis-aligned box would only close gaps and doorways.
            a = np.clip(self.cells(np.asarray(lo[:2])), 0, SIZE)
            b = np.clip(self.cells(np.asarray(hi[:2])) + 1, 0, SIZE)
            cells = np.s_[a[0]:b[0], a[1]:b[1]]
            if heights is not None:
                # As in obstacles(): the bits of a column no longer occupied are stale.
                heights[cells] = np.where(grid[cells] > 0, heights[cells], 0) | np.uint32((2 << top) - (1 << bottom))
            grid[cells] = np.maximum(grid[cells], 1)
        return grid, heights

    def body_path(self, target, tol, shape, yaw=None, known=None):
        """A* over cell and heading for the measured body. Waypoints are (x, y, yaw).

        The base circle keeps the rule of path(). Beyond it a column blocks a body cell when its
        highest return reaches that cell's lowest height: arms pass over a table, not through it.
        Contact at the start may not grow and only translates, and each step costs by the columns
        still touched: the route backs out the quickest way before it turns.
        """
        if not self.tracking or not np.isfinite(target).all() or not self._on_map():
            return []
        yaw0 = planar(self.pose)[2]
        start = self.cells(self.pose[:2])
        goal = self.cells(target)
        lo = np.maximum(0, np.minimum(start, goal) - 64)
        hi = np.minimum(SIZE, np.maximum(start, goal) + 65)
        occupied, heights = self._overlay(known)
        grid = occupied[lo[0]:hi[0], lo[1]:hi[1]]
        clearance = distance_transform_edt(grid <= 0) * RES
        enter = _enter(grid)
        top = _top(occupied, heights)
        goal -= lo
        turn = None if yaw is None else round(yaw / STEP) % HEADINGS
        start = (*(start - lo).tolist(), round(yaw0 / STEP) % HEADINGS)

        def distance(state):
            return math.hypot(state[0] - goal[0], state[1] - goal[1])

        reach = max(1, (tol - 0.055) / RES)
        x, y = np.ogrid[:grid.shape[0], :grid.shape[1]]
        # The route of path() bounds every body route from below and already knows the obstacles.
        togo = _togo(grid, clearance, np.flatnonzero(np.hypot(x - goal[0], y - goal[1]) <= reach))
        if not np.isfinite(togo[start[:2]]):
            return []
        contact = {}

        def hits(state):
            if state not in contact:
                contact[state] = int(_contacts(top, shape[state[2]], state[0] + lo[0], state[1] + lo[1]))
            return contact[state]

        queue = [(togo[start[:2]], 0., start)]
        costs, prev = {start: 0.}, {}
        best = start
        done = False
        while queue and len(costs) < 60000:
            _, cost, here = heapq.heappop(queue)
            if cost > costs[here]:
                continue
            if distance(here) < distance(best):
                best = here
            if distance(here) <= reach and turn in (None, here[2]):
                best, done = here, True
                break
            cx, cy, h = here
            now = hits(here)
            moves = []
            for dx, dy, length in NEIGHBORS:
                x, y = cx + dx, cy + dy
                if not (0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]):
                    continue
                d = clearance[x, y]
                if d < min(RADIUS, clearance[cx, cy]) or not enter[x, y]:
                    continue
                # The head camera looks forward: prefer driving that way, strafe or back up when needed.
                away = 1 - math.cos(math.atan2(dy, dx) - h * STEP)
                moves.append(((x, y, h), length * (1 + 4 * max(0, 0.5 - d) + 0.25 * (grid[x, y] == 0) + away)))
            moves += [((cx, cy, (h + i) % HEADINGS), TURN) for i in (-1, 1)]
            for nxt, step in moves:
                n = hits(nxt)
                # Contact may not grow, and only translates: back out before any turn.
                if n and (n > now or nxt[2] != h):
                    continue
                new = cost + step * (1 + n)
                if new < costs.get(nxt, math.inf):
                    costs[nxt], prev[nxt] = new, here
                    heapq.heappush(queue, (new + togo[nxt[:2]], new, nxt))
        path = []
        while best != start:
            xy = (np.asarray(best[:2]) + lo) * RES + self.offset
            path.append([*xy.round(4).tolist(), round(_wrap(best[2] * STEP), 4)])
            best = prev[best]
        if path and done and yaw is not None:
            path[0][2] = round(_wrap(yaw), 4)
        return path[::-1]

    def body_free(self, shape, heading, lo, hi, known=None):
        """Map cells [lo, hi) where the base centre may stand at one heading bin, as a boolean grid.

        body_path's test for a node entered from one clear of the base circle and of contact. Its start rule
        (closeness and contact may only shrink) depends on the route taken, so a cell that is too close or in
        contact is never free here: whoever starts there adds the cells of the route body_path verified.
        """
        pad = int(np.ceil(RADIUS / RES)) + 4  # clearance and the unknown-cell bridge look past the window
        a, b = np.maximum(0, np.subtract(lo, pad)), np.minimum(SIZE, np.add(hi, pad))
        occupied, heights = self._overlay(known)
        grid = occupied[a[0]:b[0], a[1]:b[1]]
        free = (_enter(grid) & (distance_transform_edt(grid <= 0) * RES >= RADIUS))[
            lo[0] - a[0]:hi[0] - a[0], lo[1] - a[1]:hi[1] - a[1]]
        x, y = np.nonzero(free)
        free[x, y] = _contacts(_top(occupied, heights), shape[heading], x + lo[0], y + lo[1]) == 0
        return free

    def bev(self) -> dict:
        """Observed ground-plane cells reachable from the robot, in the A* coordinate frame."""
        if not self.tracking:
            raise RuntimeError("BEV needs a tracked SLAM pose")
        if not self._on_map():
            raise RuntimeError(f"The robot has left the {SIZE * RES:g} m SLAM map. No BEV or route exists here.")
        start = self.cells(self.pose[:2])
        known = np.vstack((np.argwhere(self.grid != 0), start))
        lo = np.maximum(0, known.min(axis=0) - 10)
        hi = np.minimum(SIZE, known.max(axis=0) + 11)
        grid = self.grid[lo[0]:hi[0], lo[1]:hi[1]]
        clearance = distance_transform_edt(grid <= 0) * RES if (grid > 0).any() else np.full(grid.shape, 7.)
        # Match A*'s short gaps between laser beams. Never offer an unobserved cell as a destination.
        passable = (grid <= 0) & maximum_filter(grid < 0, size=9)
        seed = np.zeros_like(passable)
        seed[tuple(start - lo)] = True
        # Like path(), allow a close start to escape only along non-decreasing clearance.
        if clearance[seed].item() < RADIUS:
            while True:
                floor = minimum_filter(np.where(seed, clearance, np.inf), size=3, mode="constant", cval=np.inf)
                more = passable & (clearance >= floor) & ~seed
                if not more.any() or (clearance[more] >= RADIUS).any():
                    seed |= more
                    break
                seed |= more
        reached = binary_propagation(seed, structure=np.ones((3, 3)), mask=passable & (clearance >= RADIUS))
        # 0 unknown, 1 obstacles, 2 observed but too close or disconnected, 3 selectable.
        cells = np.zeros_like(grid, dtype=np.uint8)
        cells[grid > 0] = 1
        cells[grid < 0] = 2
        cells[(grid < 0) & reached & (clearance >= RADIUS)] = 3
        return dict(cells=cells, offset=(self.offset + lo * RES).tolist(), resolution=RES,
                    pose=planar(self.pose), frame=self.frame, scan_step=self.last)

    def path(self, target, tol, known=None):
        """A* to an observed approach point. Replan as scans reveal more of the route."""
        if not self.tracking or not np.isfinite(target).all() or not self._on_map():
            return []
        start = tuple(self.cells(self.pose[:2]).tolist())
        goal = self.cells(target)
        # Work in a local window, allowing detours of at least 3 m around obstructions.
        lo = np.maximum(0, np.minimum(start, goal) - 64)
        hi = np.minimum(SIZE, np.maximum(start, goal) + 65)
        grid = self._overlay(known)[0][lo[0]:hi[0], lo[1]:hi[1]]
        clearance = distance_transform_edt(grid <= 0) * RES
        start = tuple((start - lo).tolist())
        goal -= lo
        def distance(cell):
            return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

        queue = [(distance(start), 0., start)]
        costs, prev = {start: 0.}, {}
        best = start
        # Only escape a too-close start along a direction of increasing clearance.
        while queue and len(costs) < 36000:
            _, cost, here = heapq.heappop(queue)
            if cost > costs[here]:
                continue
            if distance(here) < distance(best):
                best = here
            if distance(here) * RES <= max(RES, tol - 0.055):
                best = here
                break
            for dx, dy, length in NEIGHBORS:
                x, y = nxt = (here[0]+dx, here[1]+dy)
                if not (0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]):
                    continue
                d = clearance[nxt]
                if d < min(RADIUS, clearance[here]) or grid[nxt] > 0:
                    continue
                # Scan rays have holes at range. Bridge at most 20 cm of unknown at the edge of a view.
                if grid[nxt] == 0 and not np.any(grid[max(x-4, 0):x+5, max(y-4, 0):y+5] < 0):
                    continue
                new = cost + length * (1 + 4 * max(0, 0.5 - d) + 0.25 * (grid[nxt] == 0))
                if new < costs.get(nxt, math.inf):
                    costs[nxt], prev[nxt] = new, here
                    heapq.heappush(queue, (new + distance(nxt), new, nxt))
        path = []
        while best != start:
            path.append(((np.asarray(best) + lo) * RES + self.offset).round(4).tolist())
            best = prev[best]
        return path[::-1]
