"""What every consumer of a chassis LiDAR scan needs: drop the hits on the robot itself."""

from __future__ import annotations

import numpy as np

# R1 Pro: the LiDAR sits above the rear of the chassis, clear of the torso (position in the base link frame, m).
MOUNT = (-0.25, 0.0, 0.45)
SELF_RADIUS = 0.6


def drop_robot(points: np.ndarray, mount, radius: float) -> np.ndarray:
    """Keep the hits farther than `radius` (m, horizontal) from the base link's vertical axis.

    points: (N, 3) in the LiDAR frame; mount: the LiDAR's position in the base link frame. The R1 Pro's
    wheels, torso and resting arms are within 0.4 m of that axis; an arm reaching forward is not removed.
    """
    return points[np.hypot(points[:, 0] + mount[0], points[:, 1] + mount[1]) > radius]
