"""CPU check for HV_NAV_BODY map upkeep and planning. Same PYTHONPATH and Python as hv_slam_filter_check."""

import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from components.sim.behavior.slam_filter import ReturnFilter
from components.sim.behavior.slam_map import RADIUS, RES, SIZE, SlamMap, body_shape
from hv_slam_filter_check import IDENTITY, URDF
from lioslam.scan import MOUNT

BASE = np.array([[0., 0., .2]]), np.array([.25])
# A straight arm 0.9 m ahead of the base axis, 0.9 m above the floor.
ARM = np.array([[x, 0., .9] for x in np.arange(.3, .95, .1)]), np.full(7, .05)


def robot(arm=True, bold=False):
    parts = [BASE, ARM] if arm else [BASE]
    return body_shape(np.concatenate([c for c, _ in parts]), np.concatenate([r for _, r in parts]), bold)


def world(body=True, floor=True):
    with patch.dict(os.environ, HV_NAV_BODY="1" if body else "0"):
        nav = SlamMap(IDENTITY, 1)
    nav.tracking = True
    if floor:
        nav.grid[:] = -5
    return nav


def block(nav, x, y, top):
    """Occupied columns over a rectangle, with returns up to top metres."""
    lo, hi = nav.cells(np.array([x[0], y[0]])), nav.cells(np.array([x[1], y[1]]))
    nav.grid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = 8
    nav._heights[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = np.uint32(1 << round(top / RES))


def clear(nav, route, slack=RES / 2):
    """Independent of the planner: no arm sphere over a column that reaches its height."""
    cells = np.argwhere(nav.grid > 0)
    xy = cells * RES + nav.offset
    tops = np.log2(nav._heights[tuple(cells.T)]) * RES
    centers, radii = ARM
    for x, y, yaw in route:
        c, s = np.cos(yaw), np.sin(yaw)
        gaps = np.linalg.norm((centers[:, :2] @ [[c, s], [-s, c]] + [x, y])[:, None] - xy, axis=2)
        if ((gaps < radii[:, None] + slack) & (tops >= centers[:, None, 2] - radii[:, None])).any():
            return False
    return True


class BodyNavTest(unittest.TestCase):
    def test_low_column_outlives_beams_until_the_floor_shows(self):
        can = np.array([[1., 0., .12]])
        beam = np.array([[1.6, 0., .45]]) - MOUNT
        for body in (False, True):
            nav = world(body, floor=False)
            nav.obstacles(can)
            cell = tuple(nav.cells(can[0, :2]))
            if body:
                nav.obstacles(np.array([[1.3, 0., .45]]))
            for step in range(2, 32, 3):
                nav.update(dict(frame=1, tracking=True, step=step, base=IDENTITY), beam, step)
            # The frozen map forgets the can within a second. The body map keeps it.
            self.assertEqual(bool(nav.grid[cell] > 0), body)
        # A column the beam can reach is still cleared, and the floor seen through the can removes it.
        self.assertLessEqual(nav.grid[tuple(nav.cells(np.array([1.3, 0.])))], 0)
        for _ in range(4):
            nav.obstacles(np.array([[1., 0., 0.]]))
        self.assertLessEqual(nav.grid[cell], 0)

    def test_arm_passes_over_a_table_and_backs_out_of_a_shelf(self):
        for top, backs, bold in ((.75, False, False), (1.4, True, False), (1.4, True, True)):
            nav = world()
            block(nav, (.5, 1.), (-.6, .6), top)
            route = np.array(nav.body_path(np.zeros(2), .08, robot(bold=bold), np.pi / 2))
            self.assertAlmostEqual(route[-1, 2], np.pi / 2, places=3)
            self.assertLess(np.linalg.norm(route[-1, :2]), .08)
            turning = np.flatnonzero(route[:, 2] != 0)[0]
            if backs:
                # The arm starts inside the shelf columns: straight back until it is out, then turn.
                self.assertTrue((np.diff(route[:turning + 1, 0]) <= 0).all())
                self.assertLess(route[turning, 0], -.35 if bold else -.4)
                self.assertTrue((np.abs(route[:turning, 1]) < 1e-6).all())
                self.assertFalse(clear(nav, route[:1]))
                # Bold has no margin: a sphere may graze a column edge, never reach its centre.
                self.assertTrue(clear(nav, route[turning:], 0. if bold else RES / 2))
            else:
                self.assertLess(np.linalg.norm(route[:, :2], axis=1).max(), .08)

    def test_short_moves_strafe_or_back_up_and_long_moves_turn(self):
        nav = world()
        left = np.array(nav.body_path(np.array([0., .3]), .08, robot(), 0.))
        self.assertTrue((left[:, 2] == 0).all() and (np.diff(left[:, 1]) >= 0).all() and left[-1, 1] > .2)
        back = np.array(nav.body_path(np.array([-.3, 0.]), .08, robot(), 0.))
        self.assertTrue((back[:, 2] == 0).all() and (np.diff(back[:, 0]) <= 0).all() and back[-1, 0] < -.2)
        far = np.array(nav.body_path(np.array([-2., 0.]), .18, robot()))
        self.assertAlmostEqual(abs(far[-1, 2]), np.pi, places=3)
        self.assertLess(np.linalg.norm(far[-1, :2] - [-2., 0.]), .18)

    def test_corridor_backs_out_with_the_arm_and_turns_when_folded(self):
        nav = world()
        block(nav, (-.3, 1.5), (.55, 1.5), 1.4)
        block(nav, (-.3, 1.5), (-1.5, -.55), 1.4)
        target = np.array([-2., 0.])
        began = time.time()
        route = np.array(nav.body_path(target, .18, robot()))
        self.assertLess(time.time() - began, 5.)
        self.assertLess(np.linalg.norm(route[-1, :2] - target), .18)
        # Between the walls the arm cannot swing: the heading holds until the base is out,
        # and the turn it then makes never sweeps a wall.
        self.assertTrue((route[route[:, 0] > -.25, 2] == 0).all())
        self.assertTrue(clear(nav, route))
        folded = np.array(nav.body_path(target, .18, robot(arm=False)))
        self.assertLess(np.linalg.norm(folded[0, :2]), .03)
        self.assertNotEqual(folded[0, 2], 0)
        # No heading fits: the request is refused instead of sweeping the walls.
        self.assertFalse(nav.body_path(np.zeros(2), .08, robot(), np.pi / 2))
        # The base alone keeps the frozen planner.
        self.assertTrue(nav.path(target, .18))

    def test_far_goal_around_a_wall_is_found(self):
        nav = world()
        block(nav, (2., 2.2), (-6., 1.5), 1.4)
        target = np.array([6., 0.])
        route = np.array(nav.body_path(target, .18, robot()))
        self.assertLess(np.linalg.norm(route[-1, :2] - target), .18)
        self.assertTrue(clear(nav, route))
        # Walled in: no base route, so no search.
        block(nav, (2., 2.2), (1.5, 6.), 1.4)
        block(nav, (-6., 2.2), (-3.4, -3.2), 1.4)
        block(nav, (-6., 2.2), (3.2, 3.4), 1.4)
        block(nav, (-3.4, -3.2), (-6., 6.), 1.4)
        self.assertEqual(nav.body_path(target, .18, robot()), [])

    def test_bold_drops_the_margin_and_the_bin_sweep(self):
        nav = world()
        # A post beside the arm's next heading: only the swept shape with its margin reaches it.
        block(nav, (.9 * np.cos(.55),) * 2, (.9 * np.sin(.55),) * 2, 1.4)
        tight, bold = robot(), robot(bold=True)
        self.assertTrue(all(len(b) < len(a) for a, b in zip(tight, bold)))
        self.assertFalse(nav.body_path(np.zeros(2), .08, tight, np.pi / 8))
        turned = nav.body_path(np.zeros(2), .08, bold, np.pi / 8)
        self.assertEqual(len(turned), 1)
        self.assertAlmostEqual(turned[0][2], np.pi / 8, places=3)

    def test_known_low_boxes_close_routes_for_one_plan_only(self):
        target, shape = np.array([2., 0.]), robot()
        can = [[.9, -.1, 0.], [1.1, .1, .15]]
        tall = [[.9, -.1, 0.], [1.1, .1, MOUNT[2] - .065]]  # reaches the laser plane: the scan map has it

        def gap(route):
            """Distance of a route from the can's footprint, independent of the planner."""
            xy = np.array(route)[:, :2]
            return np.hypot(*np.maximum(0, np.maximum([.9, -.1] - xy, xy - [1.1, .1])).T).min()

        for body in (False, True):
            nav = world(body)
            saved = nav.grid.copy(), None if nav._heights is None else nav._heights.copy()
            plans = [lambda known=None: nav.path(target, .18, known)]
            if body:
                plans.append(lambda known=None: nav.body_path(target, .18, shape, known=known))
            for plan in plans:
                straight = plan()
                self.assertLess(gap(straight), RES)
                detour = plan([can])
                self.assertLess(np.linalg.norm(np.array(detour)[-1, :2] - target), .18)
                self.assertGreaterEqual(gap(detour), RADIUS - RES)
                self.assertEqual(plan([tall]), straight)
                self.assertEqual(plan(), straight)
            # The overlay never enters the map.
            self.assertTrue(np.array_equal(nav.grid, saved[0]))
            self.assertTrue(saved[1] is None or np.array_equal(nav._heights, saved[1]))
        # Across the only gap, the can refuses the route instead of being driven over.
        block(nav, (.9, 1.1), (-4., -.45), 1.4)
        block(nav, (.9, 1.1), (.45, 4.), 1.4)
        self.assertLess(np.linalg.norm(np.array(nav.path(target, .18))[-1] - target), .18)
        self.assertTrue(nav.body_path(target, .18, shape))
        self.assertGreater(np.linalg.norm(np.array(nav.path(target, .18, [can]))[-1] - target), .18)
        self.assertEqual(nav.body_path(target, .18, shape, known=[can]), [])

    def test_off_the_map_there_is_no_route_and_a_named_bev_error(self):
        nav = world()
        # pi0.5 can walk the robot off the fixed grid. That used to raise an index error.
        nav.pose = np.array([SIZE * RES, 0., 0., 0., 0., 0., 1.])  # the map spans SIZE * RES / 2 each side of the start
        self.assertEqual((nav.body_path(np.zeros(2), .08, robot()), nav.path(np.zeros(2), .18)), ([], []))
        with self.assertRaisesRegex(RuntimeError, f"left the {SIZE * RES:g} m"):
            nav.bev()

    def test_measured_body_includes_the_bound_payload(self):
        f = ReturnFilter(URDF)
        q = {"trunk_qpos": np.array([1.025, -1.45, -.47, 0.])}
        for arm in ("left", "right"):
            q[f"arm_{arm}_qpos"] = np.zeros(7)
            q[f"gripper_{arm}_qpos"] = np.array([.01, .01])
            q[f"eef_{arm}_pos"] = np.array([.8, .22 if arm == "left" else -.22, .7])
            q[f"eef_{arm}_quat"] = IDENTITY[3:]
        bare = len(f.body(q.get)[0])
        action = np.zeros(23)
        action[22] = -1
        shape = np.array([[x, y, z] for x in (0., .13) for y in (-.02, .02) for z in (0., -.05, -.1)])
        pos = q["eef_right_pos"]
        f.observe(q.get, action)
        f.camera([([5], shape + pos)], IDENTITY)
        pos[0] += .07
        f.observe(q.get, action)
        self.assertEqual(f.camera([([5], shape + pos)], IDENTITY), {5})
        centers, radii = f.body(q.get)
        payload = centers[bare:]
        self.assertTrue(len(payload) and len(radii) == len(centers))
        # Every point of the carried object lies inside the volume the planner sweeps.
        gaps = np.linalg.norm((shape + pos)[:, None] - payload, axis=2).min(axis=1)
        self.assertLessEqual(gaps.max(), RES)
        self.assertGreater(payload[:, 0].max(), pos[0] + .1)
        # Bold: the observed extent without the voxel padding, still covering the object.
        bold = f.body(q.get, bold=True)[0][bare:]
        self.assertTrue(np.allclose(np.ptp(payload, axis=0) - np.ptp(bold, axis=0), RES))
        self.assertLessEqual(np.linalg.norm((shape + pos)[:, None] - bold, axis=2).min(axis=1).max(), RES)


if __name__ == "__main__":
    unittest.main()
