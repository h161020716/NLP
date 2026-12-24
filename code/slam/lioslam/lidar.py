"""A 3-D LiDAR on the robot's chassis, from Isaac Sim's PhysX range sensor.

Stands in for the 360 x 59 degree unit on the real R1 Pro's chassis. All rays are cast at the same instant
(rotation rate 0), so a scan has no motion distortion and no per-point time. The rays hit collision
geometry, the robot's own included: the caller filters those hits out.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# 480 x 40 rays: about the 20 000 points per 10 Hz frame of a Livox MID-360.
SPEC = {
    "minRange": 0.1, "maxRange": 30.0, "horizontalFov": 360.0, "verticalFov": 59.0,
    "horizontalResolution": 0.75, "verticalResolution": 1.5, "rotationRate": 0.0,
    "highLod": True, "yawOffset": 0.0, "drawPoints": False, "drawLines": False,
}


class ChassisLidar:
    def __init__(self, link, mount) -> None:
        import omni.kit.commands
        import omnigibson as og
        from isaacsim.sensors.physx import _range_sensor
        from pxr import Gf, UsdGeom

        self._link, self._mount = link, np.asarray(mount, dtype=np.float64)
        self.path = f"{link.prim_path}/lioslam_lidar"
        missing = []
        # OmniGibson syncs USD to Fabric lazily: an edit outside this block desynchronizes them (segfault on the next step).
        with og.sim.editing_usd():
            _, lidar = omni.kit.commands.execute("RangeSensorCreateLidar", path=self.path)
            prim = lidar.GetPrim()
            for name, value in SPEC.items():
                attribute = prim.GetAttribute(name)
                if attribute and attribute.IsValid():
                    attribute.Set(value)
                else:
                    missing.append(name)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*self._mount))
        if missing:  # the schema changed: say what it offers instead of running with the wrong sensor
            raise RuntimeError(f"LiDAR prim has no {missing}; it has {[a.GetName() for a in prim.GetAttributes()]}")
        self._rs = _range_sensor.acquire_lidar_sensor_interface()
        self.info = {**SPEC, "path": self.path}

    def pose(self) -> np.ndarray:
        """World position and xyzw quaternion of the sensor (the SLAM body frame): the link's, moved to the mount."""
        position, quaternion = (np.asarray(v.detach().cpu().numpy(), dtype=np.float64) for v in self._link.get_position_orientation())
        return np.concatenate([position + Rotation.from_quat(quaternion).apply(self._mount), quaternion])

    def read(self) -> np.ndarray:
        """Hits of the latest scan in the sensor frame (x forward, z up): float32 (N, 3)."""
        depth = np.asarray(self._rs.get_linear_depth_data(self.path), dtype=np.float64)
        azimuth = np.asarray(self._rs.get_azimuth_data(self.path), dtype=np.float64)
        zenith = np.asarray(self._rs.get_zenith_data(self.path), dtype=np.float64)
        if depth.shape != (len(azimuth), len(zenith)):
            raise RuntimeError(f"LiDAR depth is {depth.shape} for {len(azimuth)} x {len(zenith)} rays")
        hit = (depth > SPEC["minRange"]) & (depth < SPEC["maxRange"] - 1e-3)
        az, ze = np.meshgrid(azimuth, zenith, indexing="ij")
        # The interface's zenith is positive downward (checked 12/13: with +sin the floor came out above the sensor).
        points = depth[..., None] * np.stack([np.cos(ze) * np.cos(az), np.cos(ze) * np.sin(az), -np.sin(ze)], axis=-1)
        return points[hit].astype(np.float32)
