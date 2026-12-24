"""The official full-resolution RGB-D eval wrapper, plus a chassis LiDAR and SLAM on it.

Nothing in the simulator or the environment service is edited: the service takes the wrapper class as an
argument. With src/LioSlam on PYTHONPATH and a bridge running (ros/bridge.py):
    LIOSLAM_ADDRESS=ipc://... env_server.py --env-wrapper lioslam.wrapper.LioSlamWrapper
Whoever holds the evaluator reads the result as `evaluator.env.slam`:
    frame     which coordinate frame `base` is in: poses compare only within one frame. SLAM restarts in a new
              frame at every reset for now, so it equals the episode count; a mid-episode restart after drift
              or relocalizing into a saved map would break that, which is why it is not called `episode`
    tracking  whether `base` can be trusted right now
    base      the base link in the SLAM frame (x y z qx qy qz qw). The frame is the base link at the start of
              the episode: the robot starts at the origin facing +x
    step      the episode step (1 = after the first action) of the scan `base` comes from
    odom_base `base` from FAST-LIO2 alone, without RTAB-Map's correction (the same when RTAB-Map is off)
and the latest raw scan (LiDAR frame, robot not removed) as `evaluator.env.scan`.
Set LIOSLAM_CAMERA=1 to also send the head RGB-D (RTAB-Map needs it).
"""

from __future__ import annotations

import os

import numpy as np
from omnigibson.eval.utils.eval_utils import CAMERA_INTRINSICS, flatten_obs_dict
from omnigibson.eval.wrappers import RGBDFullResWrapper

from lioslam import link
from lioslam.imu import synthesize
from lioslam.lidar import ChassisLidar
from lioslam.scan import MOUNT, SELF_RADIUS, drop_robot

LIDAR_EVERY = 3  # steps between scans: 10 Hz
CAMERA_EVERY = 6  # steps between head frames: 5 Hz
WARMUP = 30  # steps of standing still FAST-LIO2 needs to find gravity and the IMU bias
MAX_JUMP = (0.25, 0.5)  # m and rad between scans 0.1 s apart: several times what the base can do
LIDAR_IN_BASE = [*MOUNT, 0.0, 0.0, 0.0, 1.0]


def pose7(position, quaternion) -> np.ndarray:
    return np.concatenate([np.asarray(v.detach().cpu().numpy(), dtype=np.float64) for v in (position, quaternion)])


class LioSlamWrapper(RGBDFullResWrapper):
    def __init__(self, env) -> None:
        super().__init__(env=env)
        self._client = link.Client(os.environ["LIOSLAM_ADDRESS"])
        self._camera = os.environ.get("LIOSLAM_CAMERA", "0") == "1"
        self._lidar = self._head = None
        self._poses: list[np.ndarray] = []
        self._tick = self._episode_step = 0
        self.slam = {"frame": 0, "tracking": False, "base": None, "step": 0}
        self.scan = np.zeros((0, 3), dtype=np.float32)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        started = self._client.call({"op": "reset"})
        if not started["ok"]:
            raise RuntimeError(f"SLAM did not start: {started['error']}")
        self._poses, self._tick, self._episode_step = [], 0, 0
        self.slam = {"frame": self.slam["frame"] + 1, "tracking": False, "base": None, "step": 0}
        return out

    def step(self, action, n_render_iterations=1):
        out = self.env.step(action, n_render_iterations=n_render_iterations)
        self._episode_step += 1
        if self._lidar is None:
            robot = self.scenes[0].robots[0]
            self._lidar = ChassisLidar(getattr(robot, "base_footprint_link", None) or robot.root_link, MOUNT)
            self._head = next(sensor for name, sensor in robot.sensors.items() if "zed_link" in name)
            return out  # the sensor has no data until the next physics step
        body = self._lidar.pose()
        if not self._poses:
            # The LiDAR's buffer is from before the reset until a step has run, so the standing start FAST-LIO2
            # needs is given here, without spending simulator steps: the scan and pose of this first step, held
            # for WARMUP steps. The robot has moved at most a centimetre since the reset.
            self.scan = self._lidar.read()
            for _ in range(WARMUP):
                self._send(body, self.scan, None)
        self._send(body, self._lidar.read() if self._tick % LIDAR_EVERY == 0 else None,
                   out[0][0] if self._camera and self._tick % CAMERA_EVERY == 0 else None)
        return out

    def _send(self, body: np.ndarray, scan: np.ndarray | None, obs: dict | None) -> None:
        self._poses = (self._poses + [body])[-3:]
        gyro, force = synthesize(np.asarray(self._poses), link.DT)
        header, arrays = {"op": "step", "t": link.T0 + self._tick * link.DT, "gyro": gyro[-1].tolist(), "force": force[-1].tolist()}, {}
        if scan is not None and self._tick % LIDAR_EVERY == 0:
            self.scan = scan
            points = drop_robot(scan, MOUNT, SELF_RADIUS)
            if len(points) > 100:
                arrays["scan"] = points
        if obs is not None:
            flat = flatten_obs_dict(obs)
            rgb = next(v for k, v in flat.items() if "zed_link" in k and k.endswith("::rgb")).detach().cpu().numpy()
            depth = next(v for k, v in flat.items() if "zed_link" in k and k.endswith("::depth_linear")).detach().cpu().numpy()
            depth = np.squeeze(depth).astype(np.float64)
            arrays["rgb"] = np.ascontiguousarray(np.squeeze(rgb)[..., :3].astype(np.uint8))
            arrays["depth_mm"] = np.where(np.isfinite(depth) & (depth > 0) & (depth < 65.0), depth * 1000.0, 0.0).astype(np.uint16)
            camera = pose7(*self._head.get_position_orientation())
            header["camera"] = link.compose(link.compose(link.inverse(body), camera), link.USD_TO_OPTICAL).tolist()
            header["k"] = CAMERA_INTRINSICS["R1Pro"]["head"].reshape(-1).tolist()
        reply = self._client.call(header, **arrays)
        self._tick += 1
        if "scan" not in arrays:
            return
        if not reply["answered"]:
            self.slam = {**self.slam, "tracking": False}
            return
        lidar = link.compose(reply["correction"], reply["odom"])
        base = link.compose(link.compose(LIDAR_IN_BASE, lidar), link.inverse(LIDAR_IN_BASE))
        previous = self.slam["base"]
        steady = previous is None or (
            np.linalg.norm(base[:3] - previous[:3]) < MAX_JUMP[0]
            and 2 * np.arccos(min(1.0, abs(float(np.dot(base[3:], previous[3:]))))) < MAX_JUMP[1]
        )
        # shortcut: a jump only marks this one scan untrusted, there is no recovery; upgrade to restarting SLAM
        # in a new frame (as MobileRUA does after 12 bad checks) once drift is seen in real runs.
        odom_base = link.compose(link.compose(LIDAR_IN_BASE, reply["odom"]), link.inverse(LIDAR_IN_BASE))
        self.slam = {"frame": self.slam["frame"], "tracking": bool(steady), "base": base, "step": self._episode_step,
                     "odom_base": odom_base}
