"""An IMU reading from consecutive poses of the frame it is fixed to.

The simulator has no IMU for the R1 Pro, so the reading is derived from how the sensor frame moved over the
last steps: what an ideal IMU rigidly mounted there would have measured. Backward differences only, so the
same code runs online. Noise-free.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

GRAVITY = 9.81


def synthesize(body: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Gyro (rad/s) and specific force (m/s^2) in the body frame, one sample per pose.

    body: (N, 7) world position and xyzw quaternion at a fixed step dt. A sample describes the step that
    ends at its pose; the first two have no history and read as standing still.
    """
    position, rotation = body[:, :3], Rotation.from_quat(body[:, 3:])
    n = len(body)
    gyro, velocity, acceleration = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    if n > 1:
        gyro[1:] = (rotation[:-1].inv() * rotation[1:]).as_rotvec() / dt
        velocity[1:] = np.diff(position, axis=0) / dt
        acceleration[2:] = np.diff(velocity[1:], axis=0) / dt
    return gyro, rotation.inv().apply(acceleration + [0.0, 0.0, GRAVITY])


if __name__ == "__main__":  # self-check: python imu.py
    dt, n = 1 / 30, 60
    still = np.tile([1.0, 2.0, 0.45, 0, 0, 0, 1], (n, 1))
    gyro, force = synthesize(still, dt)
    assert np.allclose(gyro, 0) and np.allclose(force, [0, 0, GRAVITY])
    # Turning at 0.5 rad/s on a 1 m circle: gyro z = 0.5, centripetal 0.25 m/s^2 toward the centre (+y in the body frame).
    angle = 0.5 * dt * np.arange(n)
    circle = np.column_stack([np.sin(angle), 1 - np.cos(angle), np.full(n, 0.45), Rotation.from_euler("z", angle[:, None]).as_quat()])
    gyro, force = synthesize(circle, dt)
    assert np.allclose(gyro[1:], [0, 0, 0.5], atol=1e-9)
    assert np.allclose(force[3:], [0, 0.25, GRAVITY], atol=5e-3), force[3:6]
    # Tilted 0.2 rad about y and still: gravity shows up along -x of the body.
    tilted = np.tile(np.r_[0, 0, 0.45, Rotation.from_euler("y", 0.2).as_quat()], (n, 1))
    assert np.allclose(synthesize(tilted, dt)[1], [-GRAVITY * np.sin(0.2), 0, GRAVITY * np.cos(0.2)])
    print("imu self-check ok")
