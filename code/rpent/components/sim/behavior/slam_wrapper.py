"""Keep the harness's RGB-D and head mask while running the project's LiDAR/IMU SLAM."""

import numpy as np
from lioslam.wrapper import LioSlamWrapper

from components.sim.behavior.wrappers import RGBDSeg224Wrapper


class _CameraLink:
    """Scale the full-resolution calibration on the wire, leaving the evaluator's constants unchanged."""

    def __init__(self, client):
        self.client = client

    def call(self, header, **arrays):
        if "rgb" in arrays:
            height, width = arrays["rgb"].shape[:2]
            k = np.array(header["k"], dtype=float).reshape(3, 3)
            k[0] *= width / (2 * k[0, 2])
            k[1] *= height / (2 * k[1, 2])
            header = {**header, "k": k.ravel().tolist()}
        return self.client.call(header, **arrays)


class SlamRGBDSeg224Wrapper(LioSlamWrapper):
    HEAD_MODALITIES = RGBDSeg224Wrapper.HEAD_MODALITIES

    @classmethod
    def camera_spec(cls):
        return RGBDSeg224Wrapper.camera_spec()

    def __init__(self, env):
        super().__init__(env)
        self._client = _CameraLink(self._client)

    def reset(self, **kwargs):
        # The harness loads twice to clear old grasps. No scans were sent between these loads.
        if self.slam["frame"] and self._episode_step == 0:
            return self.env.reset(**kwargs)
        return super().reset(**kwargs)


class SlamSam3Wrapper(SlamRGBDSeg224Wrapper):
    """RGB-D only on cameras. Feed FAST-LIO the chassis ranges and inertial estimates from proprioception."""

    HEAD_MODALITIES = ()

    @classmethod
    def camera_spec(cls):
        from omnigibson.eval.utils.eval_utils import HEAD_RESOLUTION
        from components.sim.behavior.wrappers import RGBD224Wrapper

        spec = RGBD224Wrapper.camera_spec()
        spec["resolution"]["head"] = HEAD_RESOLUTION
        return spec

    def reset(self, **kwargs):
        from lioslam import link

        self._odometry = np.array(link.IDENTITY)
        return super().reset(**kwargs)

    def step(self, action, n_render_iterations=1):
        from lioslam import link
        from lioslam.lidar import ChassisLidar
        from lioslam.wrapper import CAMERA_EVERY, LIDAR_EVERY, LIDAR_IN_BASE, MOUNT, WARMUP
        from omnigibson.eval.utils.eval_utils import PROPRIOCEPTION_INDICES, flatten_obs_dict
        from robots.behavior.torso import head
        from scipy.spatial.transform import Rotation

        out = self.env.step(action, n_render_iterations=n_render_iterations)
        self._episode_step += 1
        robot = self.scenes[0].robots[0]
        if self._lidar is None:
            self._lidar = ChassisLidar(getattr(robot, "base_footprint_link", None) or robot.root_link, MOUNT)
            self._head = _KinematicCamera()
            return out

        # The default LiDAR wrapper differentiates simulator world poses. Integrate only the measured
        # body-frame velocities instead. The odometry is used for IMU synthesis, not as a SLAM fix.
        obs = out[0][0]
        q = flatten_obs_dict(obs)[f"{robot.name}::proprio"].detach().cpu().numpy().reshape(-1)
        indices = PROPRIOCEPTION_INDICES["R1Pro"]
        dx, dy, yaw = q[indices["base_qvel"]].astype(float) * link.DT
        delta = np.r_[dx, dy, 0.0, Rotation.from_euler("z", yaw).as_quat()]
        self._odometry = link.compose(self._odometry, delta)
        body = link.compose(self._odometry, LIDAR_IN_BASE)
        if not self._poses:
            # A standing second of inertial samples and no scan. Held for the warm-up, the LiDAR's first buffer became
            # FAST-LIO2's first map in 21 of 125 episodes, and 5 of those began 0.2-0.9 m off and up to 16 deg tilted.
            for _ in range(WARMUP):
                self._send(body, None, None)
        image = self._camera and self._tick % CAMERA_EVERY == 0
        if image:
            p, r = head(q[indices["trunk_qpos"]])
            self._head.pose = link.compose(self._odometry, np.r_[p, r.as_quat()])
        self._send(body, self._lidar.read() if self._tick % LIDAR_EVERY == 0 else None, obs if image else None)
        return out


class _KinematicCamera:
    """Adapter for the head pose expected by the existing SLAM transport."""

    def get_position_orientation(self):
        import torch

        return torch.as_tensor(self.pose[:3]), torch.as_tensor(self.pose[3:])
