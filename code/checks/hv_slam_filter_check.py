"""CPU regression for the BEHAVIOR obstacle map. Put RPent and src/LioSlam on PYTHONPATH."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.behavior.slam_filter import ReturnFilter
from components.sim.behavior.slam_map import RES, SlamMap
from lioslam.scan import MOUNT


IDENTITY = np.array([0., 0., 0., 0., 0., 0., 1.])
ASSETS = Path(os.environ.get("OMNIGIBSON_DATA_PATH", "/path/to/local/datasets"))
URDF = ASSETS / "omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"


class ReturnFilterTest(unittest.TestCase):
    def setUp(self):
        self.f = ReturnFilter(URDF)
        self.action = np.zeros(23)
        self.q = {"trunk_qpos": np.array([1.025, -1.45, -.47, 0.])}
        for arm in ("left", "right"):
            self.q[f"arm_{arm}_qpos"] = np.zeros(7)
            self.q[f"gripper_{arm}_qpos"] = np.array([.01, .01])
            self.q[f"eef_{arm}_pos"] = np.array([.8, .22 if arm == "left" else -.22, .7])
            self.q[f"eef_{arm}_quat"] = IDENTITY[3:]
        self.shape = np.array([[x, y, z] for x in (0., .13) for y in (-.02, .02) for z in (0., -.05, -.1)])

    def test_hand_motion_occlusion_and_release(self):
        for arm, index in (("left", 14), ("right", 22)):
            pos = self.q[f"eef_{arm}_pos"]
            self.action[index] = -1
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.camera([([5, 8], self.shape + pos)], IDENTITY))
            pos[0] += .07
            self.f.observe(self.q.get, self.action)
            self.assertEqual(self.f.camera([([5, 8], self.shape + pos)], IDENTITY), {5, 8})
            # Without a new image the return mask still follows the hand's translation and rotation.
            before = pos + [.10, 0., -.05]
            pos[0] -= .10
            self.q[f"eef_{arm}_quat"] = Rotation.from_euler("z", np.pi / 2).as_quat()
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.camera([([9], self.shape + pos)], IDENTITY))
            points = np.array([before, pos + [0., .10, -.05], pos + [.08, .10, -.05]])
            self.assertEqual(self.f.lidar_mask(points, self.q.get).tolist(), [False, True, False])
            self.action[index] = 1
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.lidar_mask(points, self.q.get).any())
            self.assertFalse(self.f.camera([([5, 8], self.shape + pos)], IDENTITY))

    def test_stationary_object_is_not_a_payload(self):
        self.action[22] = -1
        pos = self.q["eef_right_pos"]
        points = self.shape + pos
        for _ in range(3):
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.camera([([17], points)], IDENTITY))
            pos[0] += .05

    def test_slip_and_empty_fingers_clear_the_binding(self):
        self.action[22] = -1
        pos = self.q["eef_right_pos"]
        for slipped in (True, False):
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.camera([([17], self.shape + pos)], IDENTITY))
            pos[1] -= .07
            self.f.observe(self.q.get, self.action)
            self.assertEqual(self.f.camera([([17], self.shape + pos)], IDENTITY), {17})
            point = np.array([pos + [.10, 0., -.05]])
            self.assertTrue(self.f.lidar_mask(point, self.q.get)[0])
            if slipped:
                fallen = self.shape + pos - [0., 0., .3]
                self.assertFalse(self.f.camera([([17], fallen)], IDENTITY))
            else:
                self.q["gripper_right_qpos"][:] = 0.
                self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.lidar_mask(point, self.q.get)[0])

    def test_base_turn_binds_only_the_carried_segment(self):
        self.action[22] = -1
        pos = self.q["eef_right_pos"]
        self.f.observe(self.q.get, self.action)
        obstacle = self.shape + pos + [0., -.15, 0.]
        self.assertFalse(self.f.camera([([17], self.shape + pos), ([3], obstacle)], IDENTITY))
        turn = Rotation.from_euler("z", .2)
        pose = np.r_[np.zeros(3), turn.as_quat()]
        carried = turn.apply(self.shape + pos)
        self.assertEqual(self.f.camera([([17], carried), ([3], obstacle)], pose), {17})

    def test_partial_depth_covers_the_rim_but_not_a_nearby_surface(self):
        self.action[22] = -1
        pos = self.q["eef_right_pos"]
        self.f.observe(self.q.get, self.action)
        self.f.camera([([17], self.shape + pos)], IDENTITY)
        pos[0] += .07
        self.f.observe(self.q.get, self.action)
        self.f.camera([([17], self.shape + pos)], IDENTITY)
        # A return in the edge voxel and a separate surface just beyond it.
        edge = pos + [.06, 0., -.1]
        xyz = edge + np.array([[0., 0., -RES * .49], [0., 0., -RES * .51]])
        self.assertEqual(self.f.lidar_mask(xyz, self.q.get).tolist(), [True, False])

    def test_agent_judge_takes_any_closed_hand(self):
        self.action[22] = -1
        self.q["gripper_right_qpos"][:] = .0475
        self.f.observe(self.q.get, self.action)
        self.assertFalse(self.f.hands)  # 95 mm is outside the default width window
        with patch.dict(os.environ, HV_AGENT_JUDGE="1"):
            for width in (.00497, .095, .1, 0.):
                self.q["gripper_right_qpos"][:] = width / 2
                self.f.observe(self.q.get, self.action)
                self.assertEqual(list(self.f.hands), ["right"])
            self.action[22] = 1
            self.f.observe(self.q.get, self.action)
            self.assertFalse(self.f.hands)
            with patch.dict(os.environ, HV_GRIP_TRISTATE="1"), self.assertRaisesRegex(ValueError, "HV_AGENT_JUDGE"):
                self.f.observe(self.q.get, self.action)

    def test_articulated_self_geometry(self):
        def centers():
            return np.concatenate([c for c, _ in self.f._spheres(self.q.get)])

        before = centers()
        self.q["arm_right_qpos"][0] = -1.5
        after = centers()
        extended = after[np.linalg.norm(after[:, :2], axis=1) > .6]
        self.assertTrue(len(extended))
        self.assertTrue(self.f.lidar_mask(extended, self.q.get).all())
        self.assertFalse(self.f.lidar_mask(np.array([[.85, 0., .5]]), self.q.get)[0])
        self.q["arm_right_qpos"][0] = 0
        self.assertFalse(self.f.lidar_mask(extended, self.q.get).all())
        np.testing.assert_allclose(centers(), before)

    def test_masked_return_still_occludes_farther_ray(self):
        nav = SlamMap(IDENTITY, 1)
        behind = tuple(nav.cells([1.1, 0.]))
        nav.grid[behind] = 3
        scan = np.array([[.8, 0., .45], [1.6, 0., .45]]) - MOUNT
        original = scan.copy()
        self.f.lidar_mask = lambda points, proprio: points[:, 0] < 1.
        nav.update(dict(frame=1, tracking=True, step=2, base=IDENTITY), scan, 2, self.f, self.q.get)
        np.testing.assert_array_equal(scan, original)
        self.assertEqual(nav.grid[tuple(nav.cells([.8, 0.]))], 0)
        self.assertEqual(nav.grid[behind], 3)
        self.assertGreater(nav.grid[tuple(nav.cells([1.6, 0.]))], 0)
        self.assertLess(nav.grid[tuple(nav.cells([.5, 0.]))], 0)

    def test_slam_height_and_lean_drift_do_not_lift_the_floor(self):
        # A ring of floor and one 30 cm post, scanned from a pose that SLAM reports 25 cm high and leaning 4 degrees.
        angle = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        floor = np.concatenate([np.c_[r * np.cos(angle), r * np.sin(angle), np.zeros(240)] for r in (1., 2., 3.)])
        post = np.array([[1.5, 0., z] for z in (.1, .2, .3)])
        scan = np.concatenate([floor, post]) - MOUNT
        drifted = np.r_[.4, -.2, .25, (Rotation.from_euler("z", 30, degrees=True) * Rotation.from_euler("y", 4, degrees=True)).as_quat()]
        level = np.r_[.4, -.2, 0., Rotation.from_euler("z", 30, degrees=True).as_quat()]
        grids = []
        for base in (drifted, level):
            nav = SlamMap(IDENTITY, 1)
            nav.update(dict(frame=1, tracking=True, step=2, base=base), scan, 2)
            grids.append(nav.grid.copy())
            self.assertAlmostEqual(nav.pose[2], 0.)
            self.assertAlmostEqual(nav.tilt_deg, 4. if base is drifted else 0., places=3)
            occupied = np.argwhere(nav.grid > 0)
            self.assertTrue(len(occupied) and (np.abs(occupied - nav.cells(nav.pose[:2] + Rotation.from_euler(
                "z", 30, degrees=True).apply([1.5, 0., 0.])[:2])) <= 1).all(), "only the post is an obstacle")
        np.testing.assert_array_equal(*grids)


if __name__ == "__main__":
    unittest.main()
