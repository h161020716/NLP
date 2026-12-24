"""CPU regressions for the SAM 3 scene and carried geometry. Run beside hv_slam_filter_check.py."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from components.sim.behavior.sam3_scene import Sam3Scene, foreground, project_box, sample_grid
from components.sim.behavior.slam_filter import ReturnFilter
from components.sim.behavior.slam_map import SlamMap
from hv_slam_filter_check import IDENTITY, URDF
from robots.behavior.unified_scene import UnifiedScene, numbered_view


class Sam3Test(unittest.TestCase):
    def setUp(self):
        self.nav = SlamMap(IDENTITY.copy(), 1)
        self.nav.tracking = True
        self.f = ReturnFilter(URDF)
        self.s = Sam3Scene("test", self.f, ["parcel"], 10)
        self.q = {"trunk_qpos": np.array([1.025, -1.45, -0.47, 0.0])}
        self.action = np.zeros(23)
        for arm in ("left", "right"):
            self.q[f"arm_{arm}_qpos"] = np.zeros(7)
            self.q[f"gripper_{arm}_qpos"] = np.array([0.01, 0.01])
            self.q[f"eef_{arm}_pos"] = np.array([0.8, -0.22, 0.7])
            self.q[f"eef_{arm}_quat"] = IDENTITY[3:]
        self.hand = self.q["eef_right_pos"]
        row, col = np.indices((10, 10))
        self.prior = self.hand + np.stack((col, row, -row), -1) * 0.02
        self.mask = np.ones((20, 20), bool)
        self.rgb = np.zeros((20, 20, 3), np.uint8)
        self.camera = np.r_[0.9, -0.22, 1.5, IDENTITY[3:]]
        self.k = np.array([[20, 0, 10], [0, 20, 10], [0, 0, 1]])

    def observe(self):
        self.f.observe(self.q.get, self.action)
        self.s.observe_hands(self.nav.pose)

    def detect(self, step, cloud, instances):
        with patch("components.sim.behavior.sam3_scene.segment", return_value=instances) as call:
            result = self.s.detect(step, self.rgb, cloud, self.camera, self.k, self.nav, self.q.get)
            _, image, prompts, guides = call.call_args.args
            self.assertIs(image, self.rgb)
            self.assertIn("parcel", prompts)
            self.assertIn("chair", prompts)
            if step == 1:
                self.assertEqual(guides, [])
            if step == 2:
                self.assertEqual(list(guides[0]), ["label", "box"])
        return result

    def close(self):
        self.detect(1, self.prior, [("parcel", 0.9, self.mask)])
        self.assertFalse(self.f.grasps)
        self.action[22] = -1
        self.observe()
        self.assertEqual(self.s.templates["right"].source, 1)
        self.hand[2] += 0.16
        self.observe()

    @patch.dict(os.environ, HV_GRIP_TRISTATE="1")
    def test_uncertain_retains_without_creating(self):
        self.setUp()
        self.action[14] = 1
        self.s.record_commands(0, self.action)
        self.s.declare("right", "held", 0, self.nav.pose)
        self.assertNotIn("right", self.f.grasps)
        self.assertEqual(self.s.hand_state({"right": .1}, 0)["right"]["evidence"]["declared"], "held")
        self.close()
        self.s.record_commands(2, self.action)
        self.s.declare("right", "held", 2, self.nav.pose)
        moved = self.prior + [0, 0, .16]
        self.detect(2, self.prior, [("@right", .9, self.mask)])
        self.assertNotIn("right", self.f.grasps)
        self.assertIsNone(self.s.hand_state({"right": .02}, 2)["right"]["grasped"])
        for _ in range(13):
            self.observe()
        self.detect(3, moved, [("@right", .9, self.mask)])
        prior = self.f.grasps["right"]
        self.q["gripper_right_qpos"][:] = .0495
        for _ in range(15):
            self.observe()
        self.assertTrue(self.f.uncertain("right"))
        self.f.camera([], self.nav.pose)
        self.assertIs(prior, self.f.grasps["right"])
        self.detect(4, moved, [])
        self.assertIn("right", self.f.grasps)
        self.assertEqual(self.s.hand_state({"right": .099}, 30)["right"]["evidence"]["grip"], "uncertain")
        self.q["gripper_right_qpos"][:] = .00025
        for _ in range(5):
            self.observe()
        self.assertFalse(self.f.grasps)
        self.assertNotIn("right", self.s.templates)
        self.assertEqual(self.f.trackers["right"].grip, "empty")

    @patch.dict(os.environ, HV_GRIP_TRISTATE="1")
    def test_near_limit_needs_independent_motion(self):
        self.setUp()
        self.action[14] = 1
        self.q["gripper_right_qpos"][:] = .05
        self.close()
        for _ in range(14):
            self.observe()
        self.assertTrue(self.f.uncertain("right"))
        self.assertFalse(self.f.grasps)
        self.detect(2, self.prior, [("@right", .9, self.mask)])
        self.assertFalse(self.f.grasps)
        self.detect(3, self.prior + [0, 0, .16], [("@right", .9, self.mask)])
        self.assertIn("right", self.f.grasps)
        hand = self.s.hand_state({"right": .1}, 16)["right"]
        self.assertEqual(hand["binding"], "confirmed")
        self.assertEqual(hand["evidence"]["grip"], "uncertain")
        self.action[22] = 1
        self.observe()
        self.assertFalse(self.f.grasps)

    @patch.dict(os.environ, HV_GRIP_TRISTATE="1")
    def test_declare_empty_while_uncertain(self):
        self.setUp()
        self.close()
        self.s.declare("right", "empty", 3, self.nav.pose)
        self.assertNotIn("right", self.s.templates)
        self.assertNotIn("right", self.f.grasps)
        self.s.declare("right", "held", 4, self.nav.pose)
        self.assertNotIn("right", self.f.grasps)

    @patch.dict(os.environ, HV_AGENT_JUDGE="1")
    def test_agent_judge_binds_at_any_width_from_motion_alone(self):
        moved = self.prior + [0, 0, .16]
        for width in (.00497, .095, .1):
            self.setUp()
            self.q["gripper_right_qpos"][:] = width / 2
            self.close()
            self.detect(2, self.prior, [("@right", .9, self.mask)])
            self.assertFalse(self.f.grasps)  # The hand moved alone.
            self.detect(3, moved, [("@right", .9, self.mask)])
            self.assertIn("right", self.f.grasps)
            self.assertTrue(self.f.lidar_mask(moved[-1], self.q.get).all())
            panel = self.s.hand_state({"left": .1, "right": width})
            self.assertEqual(panel["right"], dict(command="closed", width_mm=round(1000 * width, 1), declared=None,
                                                  binding="confirmed", unconfirmed_since=None, awaiting_motion=False))
            self.assertEqual(panel["left"]["command"], "open")
        # Closed on air: no view of anything at the fingers, so no template and no filtering.
        self.setUp()
        self.q["gripper_right_qpos"][:] = 0.
        self.action[22] = -1
        self.observe()
        self.detect(3, self.prior + [.5, 0, 0], [("parcel", .9, self.mask)])
        self.hand[2] += .16
        self.observe()
        self.detect(4, moved + [.5, 0, 0], [("parcel", .9, self.mask)])
        self.assertIn("right", self.s.closed)
        self.assertFalse(self.s.templates or self.f.grasps)
        self.assertFalse(self.f.lidar_mask(moved[-1], self.q.get).any())
        with patch.dict(os.environ, HV_PHASE_STATE="1"), self.assertRaisesRegex(ValueError, "HV_AGENT_JUDGE"):
            Sam3Scene("test", self.f, ["parcel"], 10)

    @patch.dict(os.environ, HV_AGENT_JUDGE="1")
    def test_agent_judge_statements_and_release(self):
        self.setUp()
        with self.assertRaisesRegex(ValueError, "command is open"):
            self.s.declare("right", "held", 0, self.nav.pose)
        self.q["gripper_right_qpos"][:] = .0475
        self.close()
        moved = self.prior + [0, 0, .16]
        self.detect(2, moved, [("@right", .9, self.mask)])
        self.s.record_commands(2, self.action)
        self.s.declare("right", "held", 2, self.nav.pose)
        self.assertFalse(self.s.seeking)  # Agreeing with a confirmed binding keeps its geometry.
        self.assertEqual(self.s.hand_state({"right": .095})["right"]["declared"], "holding")
        self.s.declare("right", "empty", 2, self.nav.pose)
        self.observe()
        self.assertFalse(self.f.grasps or self.s.templates)
        self.assertFalse(self.f.lidar_mask(moved[-1], self.q.get).any())
        self.assertEqual(self.s.hand_state({"right": .095})["right"]["declared"], "empty")
        self.detect(3, moved, [])
        self.assertFalse(self.f.grasps or self.s.templates)  # Still closed, but stated empty.
        self.s.declare("right", "held", 3, self.nav.pose)
        self.assertIn("right", self.s.seeking)
        self.action[22] = 1
        self.s.record_commands(4, self.action)
        self.observe()
        panel = self.s.hand_state({"right": .1})["right"]
        self.assertEqual((panel["command"], panel["declared"], panel["binding"]), ("open", None, "unbound"))
        self.assertFalse(self.s.templates or self.s.seeking or self.s.empty or self.f.grasps)

    def test_reject_log_is_private(self):
        tiny = np.zeros_like(self.mask)
        tiny[:4, :4] = True

        def fake(*args, rejected=None):
            if rejected is not None:
                rejected.extend([("parcel", .35, self.mask), ("@right", .4, tiny)])
            return [("chair", .7, tiny), ("parcel", .9, self.mask)]

        with tempfile.TemporaryDirectory() as tmp, patch("components.sim.behavior.sam3_scene.segment", fake):
            path = Path(tmp) / "rejected.jsonl"
            args = (10, self.rgb, self.prior, self.camera, self.k, self.nav, self.q.get)
            a, masks = self.s.detect(*args, write_map=False)
            self.assertFalse(path.exists())
            with patch.dict(os.environ, HV_SAM3_REJECT_LOG=str(path)):
                b, masks2 = self.s.detect(*args, write_map=False)
                self.s.detect(*args, point=("parcel", 1, 1))
            self.assertEqual(a, b)
            np.testing.assert_array_equal(masks, masks2)
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual({r["source"] for r in rows}, {"text", "box", "point"})
            self.assertTrue(all(r["step"] == 10 and r["score"] >= .2 for r in rows))
            self.assertEqual(rows[2]["pixels"], 4)
            self.assertEqual(rows[2]["px_box"], [0, 0, 1, 1])
            self.assertEqual([d["category"] for d in b], ["parcel"])

    def test_handle_partial_view_occlusion_release(self):
        self.close()
        moved = self.prior + [0, 0, 0.16]
        visible = self.mask.copy()
        visible[:, :12] = False
        self.assertGreater(np.linalg.norm(moved[:, 6:] - self.hand, axis=-1).min(), 0.06)
        detections, _ = self.detect(2, moved, [("parcel", 0.8, visible), ("@right", 0.9, visible)])
        self.assertEqual([d["source"] for d in detections], ["sam3_box"])
        self.assertIn("right", self.f.grasps)
        self.detect(3, moved, [])
        points = np.array([moved[-1, 0], moved[3, 8], moved[3, 8] + [0.3, 0, 0]])
        self.assertEqual(self.f.lidar_mask(points, self.q.get).tolist(), [True, True, False])
        self.action[22] = 1
        self.observe()
        self.assertFalse(self.s.templates)
        self.assertFalse(self.f.lidar_mask(points, self.q.get).any())

    def test_hand_alone_moves(self):
        self.close()
        detections, _ = self.detect(2, self.prior, [("@right", 0.99, self.mask)])
        self.assertFalse(detections)
        self.assertFalse(self.f.grasps)

    def test_forget_only_at_first_visual_confirmation(self):
        with patch.dict(os.environ, HV_PAYLOAD_ORIGIN="1"):
            self.nav = SlamMap(IDENTITY.copy(), 1)
        self.nav.tracking = True
        self.close()
        cell = tuple(self.nav.cells(self.prior[0, 0, :2]))
        self.assertGreater(self.nav.grid[cell], 0)
        self.detect(2, self.prior, [("@right", .99, self.mask)])
        self.assertGreater(self.nav.grid[cell], 0)
        moved = self.prior + [0, 0, .16]
        self.detect(3, moved, [("@right", .99, self.mask)])
        self.assertIn("right", self.f.grasps)
        self.assertEqual(self.nav.grid[cell], 0)
        self.nav.obstacles(self.prior)
        self.detect(4, moved, [("@right", .99, self.mask)])
        self.assertGreater(self.nav.grid[cell], 0)

    def test_payload_mask_keeps_holes_and_independent_obstacles(self):
        mask = np.array([[1., 0., .6], [1., .10, .6]])
        points = np.vstack((mask, [[1., .05, .6], [1., .10, .35]]))
        for enabled in ("0", "1"):
            with patch.dict(os.environ, HV_PAYLOAD_ORIGIN=enabled):
                nav = SlamMap(IDENTITY.copy(), 1)
            nav.obstacles(points)
            self.assertEqual(nav.forget_payload(mask), 0)  # SLAM is not tracking yet.
            nav.tracking = True
            self.assertEqual(nav.forget_payload(mask), int(enabled))
            self.assertEqual(nav.grid[tuple(nav.cells(points[0, :2]))], 0 if enabled == "1" else 3)
            self.assertTrue((nav.grid[tuple(nav.cells(points[1:, :2]).T)] > 0).all())
            self.assertEqual(nav.forget_payload(mask), 0)
            self.assertEqual(nav.forget_payload(np.empty((0, 3))), 0)

    def test_visible_geometry_is_retained_until_release(self):
        self.close()
        prior = self.prior.reshape(-1, 3) - (self.hand - [0, 0, 0.16])
        edge = prior[-1] + [0.04, 0, 0]
        self.f.attach("right", np.vstack((prior, edge)))
        self.f.attach("right", prior)
        points = np.array([self.hand + edge, self.hand + edge + [0.10, 0, 0]])
        self.assertEqual(self.f.lidar_mask(points, self.q.get).tolist(), [True, False])

    def test_env_reuses_frame_and_rejects_simulator_segmentation(self):
        from components.sim.behavior.env_server import BehaviorEnvFacade

        with tempfile.TemporaryDirectory() as tmp:
            env = BehaviorEnvFacade.__new__(BehaviorEnvFacade)
            env._sam3_address, env._sam3, env._nav, env._returns = "test", self.s, self.nav, self.f
            env._sim_dir = Path(tmp)
            env._trace_dir = env._sim_dir / "trace"
            env._trace_dir.mkdir()
            env._steps, env._recorded_step, env._rollout, env._prompt_version = 1, -1, 1, 0
            env._camera_key = lambda _: "head"
            env._camera_in_base = lambda _: self.camera
            env._intrinsics = lambda *_: self.k
            env._proprio = self.q.get
            env._depth = lambda _: np.ones((10, 10))
            env.world_map = lambda _: self.prior
            env.render_camera = lambda _: self.rgb
            sensor = SimpleNamespace()
            sensor.detach = sensor.cpu = lambda: sensor
            sensor.numpy = lambda: self.rgb
            env._slot = SimpleNamespace(obs={"head::rgb": sensor})
            env._detections = []
            with patch("components.sim.behavior.sam3_scene.segment", return_value=[("parcel", 0.91, self.mask)]) as rpc:
                first = env._detect()
                self.assertEqual(first, env.scene_observation()["detections"])
                rpc.assert_called_once()
                self.assertFalse({"name", "fixed", "id", "room"} & first[0].keys())
                with np.load(env._sim_dir / first[0]["mask_file"]) as file:
                    self.assertEqual(set(file), {"depth", "masks"})
                    self.assertEqual(np.unpackbits(file["masks"]).sum(), first[0]["pixels"])
                grid = self.nav.grid.copy()
                prompt = ["parcel", 2, 3]
                click = env.scene_observation(point=prompt)["detections"][-1]
                self.assertEqual(click["source"], "sam3_point")
                self.assertEqual(rpc.call_args.args[3], [dict(label="parcel", points=[[4.5, 6.5]], labels=[1])])
                env.scene_observation(point=prompt)
                self.assertEqual(rpc.call_count, 2)
                np.testing.assert_array_equal(grid, self.nav.grid)
                # A clicked region below min_pixels: dropped as today, reported only with HV_FAR_CANDIDATE=1.
                tiny = np.zeros((20, 20), bool)
                tiny[8:12, 8:12] = True
                shown = list(env._scene_view["detections"])
                with patch("components.sim.behavior.sam3_scene.segment", return_value=[("parcel", .857, tiny)]):
                    self.assertIs(env.scene_observation(point=["parcel", 4, 4]), env._scene_view)
                    with patch.dict(os.environ, HV_FAR_CANDIDATE="1"):
                        view = env.scene_observation(point=["parcel", 4, 4])
                self.assertEqual(view.pop("far_candidate"), dict(label="parcel", score=.857, pixels=4))
                self.assertEqual((view, env._scene_view["detections"]), (env._scene_view, shown))
                self.assertIs(env.scene_observation(), env._scene_view)
                self.assertNotIn("far_candidate", env._scene_view)
                env._slot.obs["head::seg_instance_id"] = object()
                with self.assertRaisesRegex(RuntimeError, "without simulator segmentation"):
                    env._detect()
                self.assertEqual(rpc.call_count, 2)

    def test_occlusion_contradictions_and_recovery(self):
        self.close()
        moved = self.prior + [0, 0, 0.16]
        self.detect(2, moved, [("@right", 0.9, self.mask)])
        self.detect(3, moved, [])
        self.detect(4, self.prior, [("@right", 0.9, self.mask)])
        self.detect(5, self.prior, [("@right", 0.9, self.mask)])
        self.assertEqual(self.s.unconfirmed, {"right": 3})
        self.assertEqual(self.s.templates["right"].source, 1)
        self.assertTrue(self.f.lidar_mask(moved[-1], self.q.get).all())
        state = self.s.hand_state({"right": .02})["right"]
        self.assertEqual((state["grasped"], state["binding"], state["unconfirmed_since"]), (True, "unconfirmed", 3))
        self.detect(6, moved, [("@right", 0.9, self.mask)])
        self.assertEqual(self.s.hand_state({"right": .02})["right"]["binding"], "confirmed")
        self.detect(7, moved, [])
        self.q["gripper_right_qpos"][:] = .001
        self.observe()
        self.assertFalse(self.f.grasps or self.s.templates or self.s.unconfirmed)
        with self.assertRaises(ValueError):
            self.s.declare("right", "held", 7, self.nav.pose)

    def test_declare_empty_then_held_needs_fresh_motion(self):
        self.close()
        moved = self.prior + [0, 0, 0.16]
        self.detect(2, moved, [("@right", 0.9, self.mask)])
        self.s.declare("right", "empty", 2, self.nav.pose)
        self.s.prepare_inspection(2, self.nav.pose)
        self.observe()
        self.assertFalse(self.f.grasps or self.s.templates or self.s.seeking)
        self.assertFalse(self.f.lidar_mask(moved[-1], self.q.get).any())
        self.detect(3, moved, [])
        self.s.declare("right", "held", 3, self.nav.pose)
        self.detect(4, moved, [("@right", 0.9, self.mask)])
        self.assertFalse(self.f.grasps)  # Old lift cannot count towards a new declaration.
        self.hand[0] += .11
        self.observe()
        self.detect(5, moved, [("@right", 0.9, self.mask)])
        self.assertFalse(self.f.grasps)
        self.detect(6, moved + [.11, 0, 0], [("@right", 0.9, self.mask)])
        self.assertIn("right", self.f.grasps)
        self.assertFalse(self.s.seeking)
        self.assertEqual(self.s.templates["right"].source, 6)
        np.testing.assert_allclose(self.s.templates["right"].world, (moved + [.11, 0, 0]).reshape(-1, 3))

    def test_no_prior_waits_for_contact_and_a_second_view(self):
        self.action[22] = -1
        self.observe()
        self.s.declare("right", "held", 0, self.nav.pose)
        self.detect(3, self.prior, [])
        self.assertFalse(self.s.templates or self.f.grasps)
        self.detect(4, self.prior, [("parcel", .9, self.mask)])
        self.assertEqual(self.s.templates["right"].source, 4)
        self.assertFalse(self.f.grasps)
        self.hand[2] += .13
        self.observe()
        self.detect(5, self.prior + [0, 0, .13], [("@right", .9, self.mask)])
        self.assertIn("right", self.f.grasps)
        self.s.declare("right", "empty", 5, self.nav.pose)
        self.assertIn("right", self.s.empty)
        self.action[22] = 1
        self.observe()
        self.assertFalse(self.s.empty or self.s.templates or self.f.grasps)

    def test_unbound_inspection_and_rebuild_while_bound(self):
        self.action[22] = -1
        self.observe()
        self.detect(1, self.prior, [("parcel", .9, self.mask)])
        self.s.prepare_inspection(1, self.nav.pose)
        self.hand[2] += .16
        self.observe()
        self.detect(2, self.prior + [0, 0, .16], [("@right", .9, self.mask)])
        self.s.declare("right", "held", 2, self.nav.pose)
        self.detect(3, self.prior, [])
        self.assertIn("right", self.f.grasps)
        self.assertIn("right", self.s.seeking)
        self.hand[2] += .10
        self.observe()
        self.detect(4, self.prior + [0, 0, .26], [("@right", .9, self.mask)])
        self.assertFalse(self.s.seeking or self.s.unconfirmed)
        self.assertEqual(self.s.templates["right"].source, 4)

    def test_inspection_holds_orientation_along_both_paths(self):
        from components.sim.behavior.inspection import inspection_plan

        def grippers():
            return {name.split("_")[0]: (pos + rot.apply([0, 0, -.06]), rot)
                    for name, pos, rot, _ in self.f._frames(self.q.get) if name.endswith("_gripper_link")}

        initial = grippers()
        for arm, (pos, _) in initial.items():
            self.q[f"eef_{arm}_pos"] = pos
        plan = inspection_plan(self.f, self.q.get)
        self.assertGreater(len(plan["trajectory"]), 1)
        for row in plan["trajectory"]:
            self.q["arm_left_qpos"], self.q["arm_right_qpos"] = row[:7], row[7:]
            for arm, (pos, rot) in grippers().items():
                self.assertLess((rot * initial[arm][1].inv()).magnitude(), .001)
        for arm, (pos, _) in grippers().items():
            self.assertLess(np.linalg.norm(pos - plan["targets"][arm]), .012)
        self.assertAlmostEqual(grippers()["left"][0][1] - grippers()["right"][0][1], .5, places=2)

        # A second inspection starts at the fixed goal. Only the hand seeking a template
        # needs another baseline. The confirmed hand should stay at its observation position.
        initial = grippers()
        for arm, (pos, _) in initial.items():
            self.q[f"eef_{arm}_pos"] = pos
        retry = inspection_plan(self.f, self.q.get, {"right"})
        outward = []
        for row in retry["trajectory"]:
            self.q["arm_left_qpos"], self.q["arm_right_qpos"] = row[:7], row[7:]
            wrists = grippers()
            outward.append(initial["right"][0][1] - wrists["right"][0][1])
            self.assertLess(np.linalg.norm(wrists["left"][0] - initial["left"][0]), .005)
            self.assertLess((wrists["right"][1] * initial["right"][1].inv()).magnitude(), .001)
        self.assertGreater(max(outward), .05)
        self.assertLess(np.linalg.norm(grippers()["right"][0] - plan["targets"]["right"]), .012)

    def test_depth_alignment_and_projection(self):
        values = np.arange(16).reshape(4, 4)
        np.testing.assert_array_equal(sample_grid(values, (2, 2)), [[5, 7], [13, 15]])
        points = np.vstack((self.prior.reshape(-1, 3), [[0.8, -0.22, -2]]))
        self.assertEqual(foreground(points).tolist(), [True] * 100 + [False])
        self.assertIsNone(project_box(points + [0, 0, 4], self.camera, self.k, (20, 20)))

    def test_far_mask_connects_at_its_pixel_spacing(self):
        """HV_FG_RANGE=1: a far surface no longer falls apart into single voxels; a near one is unchanged."""
        rows, cols = np.indices((20, 20))
        rays = np.stack(((cols - 9.5) / 20, (rows - 9.5) / 20, -np.ones((20, 20))), -1)  # self.k: 20 px focal
        for depth, expected in ((2.0, {"0": 0, "1": 400}), (0.6, {"0": 400, "1": 400})):
            kept = {}
            for switch in expected:
                with patch.dict(os.environ, HV_FG_RANGE=switch):
                    _, masks = self.detect(1, self.camera[:3] + depth * rays, [("parcel", .9, self.mask)])
                kept[switch] = int(masks[0].sum()) if masks else 0  # pixels 10 cm (far) or 3 cm (near) apart
            self.assertEqual(kept, expected, depth)

    def test_wrist_calibration_follows_its_arm(self):
        left = self.f.wrist_pose("left", self.q.get)
        right = self.f.wrist_pose("right", self.q.get)
        self.q["arm_left_qpos"][0] = -1.0
        self.assertFalse(np.allclose(left, self.f.wrist_pose("left", self.q.get)))
        np.testing.assert_allclose(right, self.f.wrist_pose("right", self.q.get))
        self.assertAlmostEqual(np.linalg.norm(right[3:]), 1)

    def test_graph_reuses_mask_without_instance_fields(self):
        dets, masks = self.detect(1, self.prior, [("chair", 0.87, self.mask)])
        dets[0]["mask_file"] = "trace/frame.npz"
        image = io.BytesIO()
        Image.fromarray(self.rgb).save(image, format="PNG")
        items, _ = numbered_view({"detections": dets}, ["parcel"], image.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            graph = UnifiedScene(Path(tmp), ["parcel"])
            frame = dict(step=1, record=0, camera=self.camera.tolist(), items=items)
            graph.commit(frame, [{"obs": 0, "node": "new"}], [], [], None)
            evidence = graph.evidence["chair_1"]
            self.assertEqual(evidence["source"], "sam3_text")
            self.assertEqual(evidence["mask_file"], "trace/frame.npz")
            self.assertEqual(masks[evidence["mask_index"]].sum(), dets[0]["pixels"])


if __name__ == "__main__":
    unittest.main()
