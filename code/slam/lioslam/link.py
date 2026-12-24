"""The wire between the simulator process and the ROS process: one request per simulator step, one reply.

Both sides import this file. It needs only numpy and pyzmq, so it loads in the simulator's interpreter and in
the ROS one. A message is a JSON header followed by raw array buffers (no pickle: the two sides run different
numpy versions).

Requests: {"op": "reset"} starts SLAM afresh (every episode begins with it); {"op": "close"} stops the bridge;
{"op": "step", "t", "gyro", "force"} with optional arrays "scan" (N, 3 float32, LiDAR frame, robot removed) and
"rgb" + "depth_mm" (then the header also carries "camera": pose of the optical frame in the LiDAR frame, and "k").
Step reply: {"odom_stamp", "odom", "correction", "answered"}; poses are x y z qx qy qz qw.
"""

from __future__ import annotations

import json

import numpy as np
import zmq
from scipy.spatial.transform import Rotation

IDENTITY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
DT = 1.0 / 30.0  # the simulator's action step
T0 = 1.0  # stamp of an episode's first step: a zero stamp reads as "no time yet" to some ROS nodes
USD_TO_OPTICAL = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # USD cameras look down -z with +y up: half a turn about x


def send(socket, header: dict, **arrays: np.ndarray) -> None:
    header = {**header, "arrays": [[name, str(a.dtype), list(a.shape)] for name, a in arrays.items()]}
    socket.send_multipart([json.dumps(header).encode()] + [np.ascontiguousarray(a).tobytes() for a in arrays.values()])


def receive(socket) -> tuple[dict, dict[str, np.ndarray]]:
    parts = socket.recv_multipart()
    header = json.loads(parts[0])
    arrays = {name: np.frombuffer(raw, dtype=dtype).reshape(shape) for (name, dtype, shape), raw in zip(header.pop("arrays"), parts[1:])}
    return header, arrays


def compose(parent, child) -> np.ndarray:
    """The pose `child` (given in the frame of `parent`) in the frame `parent` is given in."""
    parent, child = np.asarray(parent, dtype=np.float64), np.asarray(child, dtype=np.float64)
    rotation = Rotation.from_quat(parent[3:])
    return np.concatenate([rotation.apply(child[:3]) + parent[:3], (rotation * Rotation.from_quat(child[3:])).as_quat()])


def inverse(pose) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    rotation = Rotation.from_quat(pose[3:]).inv()
    return np.concatenate([-rotation.apply(pose[:3]), rotation.as_quat()])


class Client:
    def __init__(self, address: str, timeout_s: float = 60.0) -> None:
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(address)

    def call(self, header: dict, **arrays: np.ndarray) -> dict:
        send(self._socket, header, **arrays)
        try:
            return receive(self._socket)[0]
        except zmq.Again:
            raise RuntimeError(f"the SLAM bridge did not answer {header['op']!r} in time: is ros/bridge.py running?") from None


if __name__ == "__main__":  # self-check: python link.py
    context = zmq.Context.instance()
    server = context.socket(zmq.REP)
    server.bind("inproc://check")
    client = Client("inproc://check", timeout_s=1)
    scan = np.arange(12, dtype=np.float32).reshape(4, 3)
    send(client._socket, {"op": "step", "t": 1.5}, scan=scan, empty=np.zeros((0, 3), np.float32))
    header, arrays = receive(server)
    assert header == {"op": "step", "t": 1.5} and np.array_equal(arrays["scan"], scan) and arrays["empty"].shape == (0, 3)
    a = np.r_[1.0, 2.0, 3.0, Rotation.from_euler("zyx", [0.3, -0.2, 0.1]).as_quat()]
    b = np.r_[-0.5, 0.2, 0.1, Rotation.from_euler("zyx", [1.0, 0.1, -0.4]).as_quat()]
    assert np.allclose(compose(inverse(a), compose(a, b)), b)
    assert np.allclose(compose(a, inverse(a))[:3], 0, atol=1e-12)
    print("link self-check ok")
