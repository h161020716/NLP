"""CPU check for HV_NAV_BODY path following and its tools. Same PYTHONPATH and Python as hv_unified_check."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robots.behavior.primitives import SlamPrimitives

os.environ.pop("HV_NAV_UNDO", None)  # each test sets it

LAYOUT = dict(base=[0, 1, 2], trunk=[3, 4, 5, 6], gripper_left=[14], gripper_right=[22],
              arm_left=list(range(7, 14)), arm_right=list(range(15, 22)))


def wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class Holonomic:
    """Integrates base-frame (forward, left, turn) commands. Routes hold the heading, then turn at the goal."""

    def __init__(self, push_at=None, tip_at=None, tilt=0., route=True, rise=6.):
        self.xy, self.yaw = np.zeros(2), 0.
        self.push_at, self.tip_at, self.tilt, self.route, self.rise = push_at, tip_at, tilt, route, rise
        self.actions, self.asked, self.poses = [], [], []
        self.last_obs = dict(step=0, finished=False, success=False, base_pose=[0., 0., 0.], hold_action=[0.] * 23,
                             trunk_qpos=[0.] * 4, slam=dict(tracking=True, scan_step=1),
                             body=dict(tilt_deg=tilt, reach_m=.9), gripper_width=dict(left=.1, right=.1))

    def get_action_layout(self):
        return LAYOUT

    def policy_obs(self):
        return {}

    def chunk_step(self, actions):
        for action in actions:
            self.step(action)

    def step(self, action):
        s = self.last_obs = copy.deepcopy(self.last_obs)
        s["step"] += 1
        self.actions.append(np.array(action))
        c, si = np.cos(self.yaw), np.sin(self.yaw)
        self.xy += np.array([c * action[0] - si * action[1], si * action[0] + c * action[1]]) / 40
        self.yaw += action[2] / 30
        s["base_pose"] = [*self.xy.tolist(), wrap(self.yaw)]
        self.poses.append(s["base_pose"])
        s["slam"] = dict(tracking=True, scan_step=s["step"])
        s["trunk_qpos"] = [.2 if self.push_at is not None and s["step"] >= self.push_at else 0.] * 4
        s["body"]["tilt_deg"] = self.tilt + (self.rise if self.tip_at is not None and s["step"] >= self.tip_at else 0.)

    def slam_path(self, xy, tol, yaw=None, body=True, known=None):
        self.asked.append((list(xy), yaw, body))
        if not body:
            return [list(xy)]
        if not self.route:
            return []
        gap = np.asarray(xy) - self.xy
        cells = int(np.linalg.norm(gap) / .05)
        heading = round(self.yaw / (np.pi / 8)) * np.pi / 8
        route = [[*(self.xy + gap * i / cells), wrap(heading)] for i in range(1, cells + 1)]
        if yaw is not None and getattr(self, "turnable", True):
            turns = int(abs(wrap(yaw - heading)) / (np.pi / 8))
            spot = route[-1][:2] if route else self.xy.tolist()
            route += [[*spot, wrap(heading + np.sign(wrap(yaw - heading)) * (i + 1) * np.pi / 8)] for i in range(turns)]
            if route:
                route[-1][2] = yaw
        return route


class Furniture(Holonomic):
    """Furniture from x = `at` on stops the base there. In contact the trunk is pushed 0.2 rad off its command
    (`push`) or the base leans `rise` degrees more; a `lasting` push and a `growing` lean (a further degree each
    step) keep on from the first contact, wherever the base goes. As in the env server, the hold is the last command with the base stopped;
    the trunk follows its command and starts at the posture `trunk`."""

    def __init__(self, at=.15, push=True, lasting=False, growing=False, trunk=(.3, 0.), **kwargs):
        from robots.behavior.torso import joints

        super().__init__(**kwargs)
        self.at, self.push, self.lasting, self.growing, self.began = at, push, lasting, growing, None
        self.posture = joints(*trunk).tolist()
        self.last_obs["hold_action"][3:7] = self.last_obs["trunk_qpos"] = list(self.posture)

    def step(self, action):
        super().step(action)
        s = self.last_obs
        if self.xy[0] > self.at:
            self.xy[0] = self.at
            s["base_pose"] = self.poses[-1] = [*self.xy.tolist(), wrap(self.yaw)]
        touching = self.xy[0] >= self.at - 1e-9
        self.began = s["step"] if self.began is None and touching else self.began
        s["hold_action"] = [0., 0., 0.] + [float(a) for a in action[3:]]
        pushed = self.push and (touching or self.lasting and self.began is not None)
        s["trunk_qpos"] = [float(a) + .2 * pushed for a in action[3:7]]
        leaning = not self.push and (touching or self.growing and self.began is not None)
        s["body"]["tilt_deg"] = self.tilt + (self.rise + self.growing * (s["step"] - (self.began or 0))) * leaning


def drive(env, xy, tol=.08, yaw=None, steps=900):
    with patch.dict(os.environ, HV_NAV_BODY="1"):
        return SlamPrimitives(env, None, "").follow_path(xy, tol, steps, pause_for_review=False, final_yaw=yaw).data


def undo(env, xy, **flags):
    # Cruise moves the trunk on a reviewed drive with HV_TORSO_POSTURE=1.
    flags = dict(dict(HV_NAV_BODY="1", HV_TORSO_POSTURE="1", HV_NAV_UNDO="1"), **flags)
    with patch.dict(os.environ, **flags):
        return SlamPrimitives(env, None, "").follow_path(xy, .08, 900, pause_for_review=True).data


class FollowTest(unittest.TestCase):
    def test_strafes_and_backs_up_before_the_final_turn(self):
        env = Holonomic()
        result = drive(env, [-.3, .4], yaw=np.pi / 2)
        self.assertEqual(result["reason"], "arrived", result)
        self.assertLessEqual(result["final_dist"], .08)
        self.assertLess(abs(wrap(env.yaw - np.pi / 2)), .05)
        moves, poses = np.array(env.actions), np.array(env.poses)
        # The base moved back and left at the starting heading, and turned only in the goal cell.
        self.assertTrue(moves[:, 0].min() < -.1 and moves[:, 1].max() > .1)
        away = np.linalg.norm(poses[:, :2] - [-.3, .4], axis=1) > .06
        self.assertTrue(away.sum() > 20 and (np.abs(poses[away, 2]) < .02).all())
        self.assertEqual(result["reach_m"], .9)
        self.assertEqual(env.asked[0][1:], (np.pi / 2, True))

    def test_unverified_final_turn_is_not_made(self):
        env = Holonomic()
        env.turnable = False
        result = drive(env, [.5, 0.], yaw=np.pi / 2)
        # The route is only the closest approach: stand there and report arrival, never swing the arms round.
        self.assertEqual(result["reason"], "arrived", result)
        self.assertLess(abs(env.yaw), .02)
        self.assertLessEqual(result["final_dist"], .08)

    def test_contact_signs_stop_the_drive(self):
        self.assertEqual(drive(Holonomic(push_at=10), [2., 0.])["reason"], "torso_pushed")
        tipping = Holonomic(tip_at=10)
        self.assertEqual(drive(tipping, [2., 0.])["reason"], "tipping")
        self.assertLess(len(tipping.actions), 30)
        # A base that already leans may still drive off whatever it sits on.
        self.assertEqual(drive(Holonomic(tilt=8.), [.5, 0.], tol=.18)["reason"], "arrived")

    def test_early_tipping_stop(self):
        ends = []
        for early in (True, False):
            env = Holonomic(tip_at=10, rise=3.)
            with patch.dict(os.environ, HV_TIP_EARLY="1"):
                if not early:
                    del os.environ["HV_TIP_EARLY"]
                ends.append((drive(env, [.5, 0.])["reason"], len(env.actions)))
        # The 3 degree rise is read before the 11th command. The sixth reading in a row stops the drive.
        self.assertEqual(ends[0], ("tipping", 15))
        self.assertEqual(ends[1][0], "arrived")

    def test_undo_goes_back_over_base_and_trunk(self):
        # A trunk push that stays above 0.1 rad for the whole undo does not stop it; only a growing lean does.
        for push, lasting in ((True, False), (True, True), (False, False)):
            env = Furniture(push=push, lasting=lasting)
            result = undo(env, [1., 0.])
            self.assertEqual(result["reason"], "torso_pushed" if push else "tipping", result)
            if lasting:
                self.assertTrue(np.allclose(np.subtract(env.last_obs["trunk_qpos"], env.posture), .2))
            # The whole call undone, within its own number of steps: base at its start pose, trunk at its posture.
            done = result["undo"]["steps"]
            self.assertEqual(done, len(env.actions) - done)
            self.assertLess(result["undo"]["left_m"], .02)
            self.assertEqual(result["undo"]["left_m"], result["moved"])
            self.assertEqual(result["undo"]["tilt_deg"], 0.)
            self.assertTrue(np.allclose(env.actions[-1][3:7], env.posture, rtol=0, atol=1e-7))
            self.assertTrue(np.allclose(env.last_obs["hold_action"][3:7], env.posture, rtol=0, atol=1e-7))
            # The cruise had moved the trunk; going back retraced its commands one per step.
            trunk = np.array(env.actions)[:, 3:7]
            self.assertGreater(np.abs(trunk[:-done] - env.posture).max(), .05)
            self.assertTrue(np.allclose(trunk[-done:], trunk[:done][::-1][1:].tolist() + [env.posture], atol=1e-7))

    def test_undo_stops_when_the_lean_grows_again(self):
        env = Furniture(push=False, growing=True)
        result = undo(env, [1., 0.])
        self.assertEqual(result["reason"], "tipping", result)
        # The lean at the start of the undo plus a degree a step: 5 degrees more on the 5th reading, the 9th such
        # reading stops it before its step.
        self.assertEqual(result["undo"]["steps"], 13)
        self.assertGreater(result["undo"]["left_m"], .02)

    def test_undo_off_and_other_reasons_unchanged(self):
        for setup, call, reason in ((dict(), dict(xy=[.1, 0.]), "arrived"), (dict(route=False), dict(xy=[1., 0.]),
                                                                               "blocked")):
            self.assertEqual(undo(Furniture(**setup), **call)["reason"], reason)
            self.assertNotIn("undo", undo(Furniture(**setup), **call))
        env = Furniture()
        self.assertNotIn("undo", undo(env, [1., 0.], HV_NAV_UNDO="0"))

    def test_refusals_name_the_arm_posture(self):
        env = Holonomic(route=False)
        result = drive(env, [1., 0.])
        self.assertEqual((result["reason"], result["arm_posture_blocks"], len(env.actions)), ("blocked", True, 0))
        with patch.dict(os.environ, HV_NAV_BODY="1"):
            turn = SlamPrimitives(env, None, "").turn_for_view(1)
        self.assertTrue(turn["arm_posture_blocks"] and "error" in turn and not env.actions)
        self.assertAlmostEqual(env.asked[-1][1], np.pi / 6)

    def test_speed_scales_each_command_up_to_the_limit(self):
        def first(xy, yaw, speed=None):
            env = Holonomic()
            with patch.dict(os.environ, HV_NAV_SPEED=speed or "1"):
                if speed is None:
                    del os.environ["HV_NAV_SPEED"]
                drive(env, xy, yaw=yaw, steps=1)
            return env.actions[0][:3]

        # The first command from the same start pose: a full translation, then an in-place turn at the goal.
        for xy, yaw, unset, tripled in (([1., 0.], None, [.4, 0., 0.], [1., 0., 0.]),
                                        ([0., 0.], np.pi / 2, [0., 0., .5], [0., 0., 1.])):
            self.assertTrue(np.allclose(first(xy, yaw), unset))
            self.assertTrue(np.allclose(first(xy, yaw, "1.5"), np.multiply(unset, 1.5)))
            self.assertTrue(np.allclose(first(xy, yaw, "3"), tripled))

    def test_policy_call_stops_when_the_base_tips(self):
        vla = SimpleNamespace(predict=lambda obs, params: np.zeros((16, 23)))

        def call(env, tilt):
            with patch.dict(os.environ, HV_POLICY_TILT=tilt):
                return SlamPrimitives(env, vla, "").pi05_skill(prompt="", max_chunks=6).data

        # The lean rises 6 degrees at step 32, the end of the second chunk of 16.
        stopped = call(Holonomic(tip_at=32), "1")
        self.assertEqual((stopped["status"], stopped["chunks"], stopped["steps_applied"]), ("tipping", 2, 32))
        self.assertEqual((stopped["tilt_deg"], stopped["start_tilt_deg"]), (6., 0.))
        off = call(Holonomic(tip_at=32), "0")
        self.assertEqual((off["status"], off["steps_applied"]), ("cap", 96))
        self.assertFalse({"tilt_deg", "start_tilt_deg"} & off.keys())
        # A base that already leans 19 degrees and leans no further runs to the cap.
        level = call(Holonomic(tilt=19.), "1")
        self.assertEqual((level["status"], level["steps_applied"], level["tilt_deg"]), ("cap", 96, 19.))

    def test_tool_surface_and_prompt_follow_the_switch(self):
        from hv_unified_check import FLAGS, Policy, TestEnv, create
        from rpent.utils.logging import init_output_dir

        for body in ("0", "1"):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, **FLAGS, HV_TORSO_POSTURE="1",
                                                                   HV_POSE_ICL="0", HV_NAV_BODY=body):
                init_output_dir(Path(tmp))
                env = TestEnv()
                kit, system, _ = create(Path(tmp), env, Policy())
                self.assertEqual("tuck_arms" in {t.name for t in kit.list_tools()}, body == "1")
                self.assertEqual("Arms while driving" in system, body == "1")
                if body == "0":
                    continue
                self.assertNotIn("gone back over its own motion", system)
                with patch.dict(os.environ, HV_NAV_UNDO="1"):
                    self.assertIn("gone back over its own motion, base and trunk; undo reports how far",
                                  create(Path(tmp), TestEnv(), Policy())[1])
                home = [.2] * 7 + [.3] * 7
                env.last_obs.update(arm_qpos=[.25] * 14, arm_limits=[[-1., 1., 4.]] * 14, arm_home=home,
                                    body=dict(tilt_deg=0., reach_m=.8),
                                    eef_in_base=dict(left=[.5, .25, .65], right=[.5, -.25, .65]))
                env.last_obs["hold_action"][7:14] = env.last_obs["hold_action"][15:22] = [.25] * 7
                grippers = env.last_obs["hold_action"][14], env.last_obs["hold_action"][22]
                moved = kit.tuck_arms("right").data
                self.assertTrue(moved.get("steps") and moved["reach_m"] == .8, moved)
                self.assertTrue(np.allclose(env.last_obs["arm_qpos"], [.25] * 7 + [.3] * 7, atol=2e-3))
                self.assertTrue(np.allclose([env.last_obs["hold_action"][14], env.last_obs["hold_action"][22]], grippers))
                # A hand that holds something is never folded.
                env.last_obs["hold_action"][22], env.last_obs["gripper_width"]["right"] = -1., .04
                steps = len(env.actions)
                self.assertIn("right", kit.tuck_arms("both").data["error"])
                self.assertEqual(len(env.actions), steps)
                self.assertTrue(kit.tuck_arms("left").data.get("steps"))
                # A pose the arms do not allow is refused with the closest pose they do allow.
                from robots.behavior.bev import BirdEyeMap

                board = kit._board = BirdEyeMap(env.navigation_bev(), {}, suggestions=False)
                kit.scene.through = board.step
                col, row = board._pixel([1., .5])
                goal = board.from_pixel([row, col])
                env.slam_path = lambda xy, tol, yaw=None, body=True, known=None: (
                    [list(xy)] if not body else [[xy[0] - .1, xy[1], 0.]])
                refused = kit.navigate_bev(board.step, row, col, 90.).data
                self.assertTrue(refused["arm_posture_blocks"] and "error" in refused, refused)
                closest = refused["closest"]
                self.assertEqual((closest["short_m"], closest["yaw_deg"]), (.1, 0.))
                self.assertTrue(np.allclose(board.from_pixel([closest["row"], closest["col"]]), [goal[0] - .1, goal[1]]))
        with patch.dict(os.environ, **FLAGS, HV_TORSO_POSTURE="0", HV_NAV_BODY="1"), self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as tmp:
                create(Path(tmp), TestEnv(), Policy())


if __name__ == "__main__":
    unittest.main()
