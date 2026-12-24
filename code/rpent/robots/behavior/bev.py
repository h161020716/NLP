"""Select observed, reachable base positions in the accumulated SLAM map."""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rpent.tools import ToolResult, tool

# Unknown, obstacle, observed but excluded, observed and reachable.
COLORS = np.array([[31, 45, 63], [239, 111, 85], [115, 136, 152], [213, 242, 227]], dtype=np.uint8)
TOP = 50


class BirdEyeMap:
    """SLAM arrays are indexed by world x, y. Display pixels are row, column, with +y up."""

    def __init__(self, data, nodes, *, suggestions=True):
        self.step = data["step"]
        self.cells = np.asarray(data["cells"])
        self.offset = np.asarray(data["offset"])
        self.res = data["resolution"]
        self.pose = data["pose"]
        self.nodes = nodes
        self.scale = 880 / max(self.cells.shape)
        self.width, self.height = np.rint(np.asarray(self.cells.shape) * self.scale).astype(int).tolist()
        self.suggestions = suggestions
        self.points = self._waypoints() if suggestions else []

    def _pixel(self, xy):
        x, y = (np.asarray(xy[:2]) - self.offset) / self.res
        return (int((x + .5) * self.width / self.cells.shape[0]),
                TOP + int((self.cells.shape[1] - .5 - y) * self.height / self.cells.shape[1]))

    def from_pixel(self, pixel):
        if len(pixel) != 2:
            return None
        row, col = pixel
        if not (0 <= col < self.width and TOP <= row < TOP + self.height):
            return None
        x = int((col + .5) * self.cells.shape[0] / self.width)
        y = self.cells.shape[1] - 1 - int((row - TOP + .5) * self.cells.shape[1] / self.height)
        if self.cells[x, y] != 3:
            return None
        return (self.offset + np.array([x, y]) * self.res).round(4).tolist()

    def _waypoints(self):
        xy = self.offset + np.argwhere(self.cells == 3) * self.res
        delta = xy - self.pose[:2]
        dist = np.linalg.norm(delta, axis=1)
        available = dist >= .45
        points = []

        def add(mask, cost, near=None):
            indices = np.flatnonzero(available & mask)
            if not len(indices):
                return
            i = indices[np.argmin(cost[indices])]
            points.append(dict(waypoint=len(points) + 1, xy=xy[i].round(4).tolist(),
                               distance_m=round(float(dist[i]), 2), near=near))
            available[np.linalg.norm(xy - xy[i], axis=1) < .65] = False

        # Offer standoffs beside task objects and distributed alternatives for exploring unseen areas.
        for node in self.nodes:
            if node["persistent"]:
                continue
            d = np.linalg.norm(xy - node["pos"][:2], axis=1)
            add((d >= .6) & (d <= 1.15), abs(d - .8) + .08 * dist, node["id"])
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        for a in np.arange(8) * math.pi / 4:
            diff = np.abs((angle - a + math.pi) % (2 * math.pi) - math.pi)
            add(diff < math.pi / 8, np.abs(dist - 2.5) + diff)
        return points

    def render(self, *, preview=None):
        pixels = COLORS[self.cells.T[::-1]]
        board = Image.new("RGB", (self.width, TOP + self.height + 44), "#101e30")
        board.paste(Image.fromarray(pixels).resize((self.width, self.height), Image.Resampling.NEAREST), (0, TOP))
        draw = ImageDraw.Draw(board, "RGBA")
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
        draw.text((15, 24), f"SLAM     /     STEP {self.step}", font=font, anchor="lm", fill="white")
        if self.suggestions:
            draw.text((self.width-15, 24), "+X right     +Y up     1 m grid", font=small, anchor="rm", fill="#bcd9eb")
        else:
            legend = "0° right    +90° up" + ("    Pink = preview" if preview else "")
            draw.text((self.width-15, 24), legend, font=small, anchor="rm", fill="#bcd9eb")
        for axis in range(2 if self.suggestions else 0):
            for tick in np.arange(math.ceil(self.offset[axis]), self.offset[axis] + self.res*self.cells.shape[axis]):
                x, y = self._pixel([tick, tick])
                line = (x, TOP, x, TOP+self.height-1) if axis == 0 else (0, y, self.width, y)
                draw.line(line, fill=(160, 186, 203, 65))
        for i, (color, label) in enumerate(zip(COLORS, ["Unknown", "Obstacle", "Excluded", "Reachable"])):
            x, y = 14 + i*self.width//4, TOP+self.height+22
            draw.rectangle((x, y-6, x+12, y+6), fill=tuple(color.tolist()))
            draw.text((x+20, y), label, font=small, anchor="lm", fill="white")
        placed = []
        for n in self.nodes:
            x, y = self._pixel(n["pos"])
            if not (0 <= x < self.width and TOP <= y < TOP + self.height):
                continue
            color = "#ccdaf3" if n["persistent"] else "#ffda6a"
            draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline="#0f2134")
            if self.suggestions:
                draw.text((x, y-9), n["id"], anchor="mb", font=small, fill=color, stroke_width=2, stroke_fill="#0f2134")
                continue
            label = n["id"] + ("?" if n.get("status") == "tentative" else "")
            w = int(draw.textlength(label, font=small)) + 8
            left = max(2, min(x - w // 2, self.width - w - 2))
            for shift in (-26, 8, -48, 30, -70, 52):
                top = min(TOP + self.height - 20, max(TOP + 2, y + shift))
                box = (left, top, left + w, top + 18)
                if not any(a < box[2] and left < c and b < box[3] and top < d for a, b, c, d in placed):
                    break
            placed.append(box)
            draw.line((x, y, left + w // 2, top + 9), fill=color)
            draw.rounded_rectangle(box, radius=3, fill="#0f2134", outline=color)
            draw.text((left + 4, top + 8), label, anchor="lm", font=small, fill=color)
        for p in self.points:
            x, y = self._pixel(p["xy"])
            draw.ellipse((x-13, y-13, x+13, y+13), fill="#1754cd", outline="white", width=2)
            draw.text((x, y), str(p["waypoint"]), anchor="mm", font=font, fill="white")
        x, y = self._pixel(self.pose)
        yaw = self.pose[2]
        triangle = [(x+r*math.cos(a+yaw), y-r*math.sin(a+yaw)) for r, a in [(19, 0), (14, 2.4), (14, -2.4)]]
        draw.polygon(triangle, fill="#00e2eb", outline="#071a31", width=3)
        if preview:
            col, row, angle = preview
            arrow = [(col+r*math.cos(a+angle), row-r*math.sin(a+angle))
                     for r, a in [(22, 0), (12, 2.4), (6, math.pi), (12, -2.4)]]
            draw.polygon(arrow, fill="#ff81cc", outline="#401f3b", width=2)
            draw.ellipse((col-3, row-3, col+3, row+3), fill="white")
        buf = io.BytesIO()
        board.save(buf, format="PNG")
        return buf.getvalue()


class BEVNavigation:
    def __init__(self, primitives, memory):
        self._p = primitives
        self._memory = memory
        self._map = None
        self.started = False

    def observe(self, graph):
        data = self._p.env.navigation_bev()
        if data["step"] != graph["through_step"] or data["step"] != self._p.state["step"]:
            raise RuntimeError("BEV and scene graph steps disagree")
        board = BirdEyeMap(data, graph["nodes"])
        image = board.render()
        self._map = board
        return ToolResult(data=dict(map_step=board.step, scan_step=data["scan_step"], pose=board.pose,
                                    resolution_m=board.res, waypoints=board.points,
                                    legend="Cyan arrow = robot. Blue numbers = reachable waypoints. Gold = task nodes."),
                          images=[image])

    @tool(readonly=True, uncertain_on_error=False)
    def view_bev(self) -> ToolResult:
        """Get the current top-down SLAM grid with scene nodes and selectable waypoints. +X right, +Y up."""
        return self.observe(self._memory.read_graph())

    @tool
    def navigate_bev(self, map_step: int, waypoint: int | None = None, pixel: list[int] | None = None,
                     max_steps: int = 900) -> ToolResult:
        """Drive to a blue numbered waypoint OR a reachable map pixel [row, col] from view_bev.
        Use the latest map_step. Pixel coordinates refer to the BEV PNG including its header.
        """
        board = self._map
        if board is None or board.step != map_step or map_step != self._p.state["step"]:
            return ToolResult(data={"error": "Map expired. Call view_bev() again."})
        if (waypoint is None) == (pixel is None):
            return ToolResult(data={"error": "Specify one waypoint or one BEV pixel."})
        if waypoint is not None:
            xy = next((p["xy"] for p in board.points if p["waypoint"] == waypoint), None)
        else:
            xy = board.from_pixel(pixel)
        if xy is None or math.dist(xy, board.pose[:2]) <= .18:
            return ToolResult(data={"error": "Choose another observed reachable point outside the robot."})
        # A* may return a partial path to the closest cell. Reject it before moving.
        route = self._p.env.slam_path(xy, .18)
        if not route or math.dist(route[-1], xy) > .18:
            return ToolResult(data={"error": "No complete SLAM route. Choose another BEV point."})
        self.started = True
        result = self._p.navigate_to(xy=xy, tol=.18, max_steps=max_steps)
        result.data.update(map_step=map_step, waypoint=waypoint, xy=xy)
        return result
