"""The wire between the simulator and the Nav2 process (HV_NAV2=1): one request per simulator step while Nav2
drives, one reply.

Same format as lioslam/link.py (a JSON header, then raw array buffers). nav2_side.py imports this file in the Nav2
environment, so it needs only numpy and pyzmq at the top level.
Requests (poses x, y, yaw in the SLAM map frame; velocities vx, vy, wz measured in the base frame; t sim seconds):
  {"op": "leg", "t", "pose", "velocity", "origin", "resolution", "path"} + array "free" (x-major slice, 1 = free):
      publish the slice as the map, cancel any goal, follow the path (x, y, yaw rows) with the controller
  {"op": "step", "t", "pose", "velocity"}: publish this step's pose
  {"op": "stop"}: cancel any goal; {"op": "close"}: shut down
Reply to the first two: {"cmd_vel": [vx, vy, wz], "state", "timeout"}. cmd_vel was computed from this pose;
state is idle, active, succeeded, aborted or canceled; on timeout cmd_vel is zero and timeout is true. When the action
server does not answer or rejects the goal, state is "error" with the text in "error" (Nav2 is not working; not an
abort).
"""

from __future__ import annotations

import json
import time

import numpy as np
import zmq

DT = 1.0 / 30.0  # the simulator's step
T0 = 1.0  # a zero stamp reads as "no time yet" to some ROS nodes
# Half of Nav2's default 3 m local costmap: room around the leg for DWB's 1.7 s trajectories at 0.45 m/s.
MARGIN_M = 1.5


def send(socket, header: dict, **arrays: np.ndarray) -> None:
    header = {**header, "arrays": [[name, str(a.dtype), list(a.shape)] for name, a in arrays.items()]}
    socket.send_multipart([json.dumps(header).encode()] + [np.ascontiguousarray(a).tobytes() for a in arrays.values()])


def receive(socket) -> tuple[dict, dict[str, np.ndarray]]:
    parts = socket.recv_multipart()
    header = json.loads(parts[0])
    arrays = {name: np.frombuffer(raw, dtype=dtype).reshape(shape)
              for (name, dtype, shape), raw in zip(header.pop("arrays"), parts[1:])}
    return header, arrays


class Link:
    """Simulator side. `active` while a leg runs: then every simulator step is sent."""

    def __init__(self, address: str, timeout_s: float = 60.0) -> None:
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(address)
        self.active = False

    def call(self, header: dict, **arrays: np.ndarray) -> dict:
        began = time.perf_counter()
        send(self._socket, header, **arrays)
        try:
            reply = receive(self._socket)[0]
        except zmq.Again:
            raise RuntimeError(f"the Nav2 process did not answer {header['op']!r} in time: is nav2_side.py running?") from None
        self.active = header["op"] == "leg" or self.active and header["op"] == "step"
        return dict(reply, wall_ms=round(1000 * (time.perf_counter() - began), 2))


def leg_grid(nav, shape, leg, known=None):
    """The slice for the leg's heading around the leg and the base, with the base cell and the leg's own cells free.

    body_path verified those cells under its start rules (contact and closeness may only shrink), which the slice
    alone cannot express. Returns the outer corner of cell [0, 0] and the boolean grid (x-major).
    """
    from components.sim.behavior.slam_map import HEADINGS, RES, SIZE, STEP

    leg = np.asarray(leg, dtype=float)
    cells = nav.cells(np.vstack([leg[:, :2], nav.pose[:2]]))
    margin = int(np.ceil(MARGIN_M / RES))
    lo = np.clip(cells.min(axis=0) - margin, 0, SIZE)
    hi = np.clip(cells.max(axis=0) + margin + 1, 0, SIZE)
    free = nav.body_free(shape, round(leg[0, 2] / STEP) % HEADINGS, lo, hi, known)
    inside = cells[((cells >= lo) & (cells < hi)).all(axis=1)] - lo
    free[tuple(inside.T)] = True
    return (nav.offset + (lo - 0.5) * RES).tolist(), free
