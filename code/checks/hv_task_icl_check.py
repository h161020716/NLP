"""CPU tests for the training-only ICL compiler. Run with PYTHONPATH=rpent."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hv_icl_replay import query_state, transition_index
from hv_task_icl import build, category, changed_tasks, compile_task, describe_episode, intro, lookup
from hv_task_icl_eval import validate
from robots.behavior.gripper import GRIPPER_EMPTY_M, grasped
from robots.behavior.task_icl import lookup_poses, task_book


def skill(verb, span, *objects):
    return dict(skill_description=[verb], frame_duration=span, object_id=[list(objects)])


class TaskIclTest(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((9, 61))
        self.state[:, 53:57] = [1.025, -1.45, -0.47, 0]
        self.state[:, [24, 49]] = 0.04
        self.action = np.zeros((9, 23))
        self.action[:, [14, 22]] = 1
        self.action[3:7, 14] = -1
        self.action[4:7, 22] = -1
        self.annotations = [
            skill("move to", [[0, 0], [1, 1]], "pot_23"),
            skill("pick up from", [2, 5], "pot_23", "table"),
            skill("place on", [6, 9], "pot_23", "floor"),
        ]

    def describe(self):
        return describe_episode(self.annotations, self.state, self.action, fps=10)

    def test_bimanual_edges_and_exclusive_end(self):
        pick, place = self.describe()
        self.assertEqual(pick["start"]["hands"], "empty")
        self.assertEqual(set(pick["edges"]), {"L_close", "R_close"})
        self.assertEqual(place["held_hint"], "L=pot,R=pot")
        self.assertEqual(place["hi"], 8)
        self.assertEqual(place["end"]["hands"], "empty")
        self.assertNotIn("arrival", place)

    def test_arrival_and_start_are_different_frames(self):
        self.state[:, 0] = 1
        self.state[3:, 17] = 0.5
        edge = self.describe()[0]["edges"]["L_close"]
        np.testing.assert_allclose(edge["start"], [0.6, 0, 0])
        np.testing.assert_allclose(edge["arrival"], [0.7, 0, 0])
        self.state[3, 2] = 5 * np.pi
        np.testing.assert_allclose(self.describe()[0]["edges"]["L_close"]["start"], [0, 0.6, 0], atol=1e-8)

    def test_bad_span_or_nan(self):
        self.annotations[-1]["frame_duration"] = [1, 4]
        with self.assertRaises(ValueError):
            self.describe()
        self.state[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.describe()

    def test_gripper_command_is_not_a_grasp(self):
        self.state[6, 24] = 0
        p = self.describe()[1]["start"]
        self.assertEqual((p["closed"], p["hands"]), ("LR", "unknown"))

    def test_grip_floor_does_not_change_commands(self):
        thin = os.getenv("HV_THIN_GRIP") == "1"
        self.assertEqual(GRIPPER_EMPTY_M, .003 if thin else .005)
        for width in (.0005, .003, .09, .1):
            self.assertFalse(grasped(-1, width))
        self.assertFalse(grasped(1, .00498))
        self.assertEqual(grasped(-1, .00498), thin)
        self.state[6, 24] = .00498
        self.assertEqual(self.describe()[1]["start"]["hands"], "LR" if thin else "unknown")

    def test_wrong_payload_never_returns_stance(self):
        book = compile_task("test_task", {i: self.describe() for i in range(6)}, {})
        self.assertEqual(lookup(book, 2, "LR", payload="L=pot,R=pot")["status"], "reference")
        miss = lookup(book, 2, "LR", payload="L=glass,R=glass")
        self.assertEqual(miss["status"], "check_payload")
        self.assertNotIn("start", miss)

    def test_query_counts_and_mismatch(self):
        book = compile_task("test_task", {i: self.describe() for i in range(7)}, {})
        self.assertIn("7/7", intro(book))
        hit = lookup(book, 1, "empty")
        self.assertEqual(hit["after"], {"LR": 7})
        self.assertEqual(hit["next"], [("direct place pot on floor", 7)])
        self.assertEqual(hit["arrival"]["edge_xy_m"]["R_close"]["n"], 7)
        self.assertNotIn("arms_rad", str(hit))
        for hand in ("R", "unknown"):
            miss = lookup(book, 2, hand)
            self.assertEqual(miss["status"], "check_hands")
            self.assertNotIn("start", miss)

    def test_new_object_and_rare_branch(self):
        first = self.describe()
        self.annotations[1]["object_id"] = [["kettle_15", "table"]]
        book = compile_task("unseen_task", {0: first, 2: self.describe()}, {})
        self.assertEqual(lookup(book, 1, "empty")["status"], "choose_skill")
        self.assertEqual(lookup(book, 1, "empty", "pick up kettle from table")["status"], "example_only")
        self.assertEqual(lookup(book, 3, "empty")["status"], "unknown_phase")
        self.assertEqual(category("wicker_basket_178"), "wicker_basket")

    def test_state_lookup_distinguishes_empty_before_and_after_placement(self):
        pick, place = self.describe()
        book = compile_task("test", {1: [pick, place, pick], 2: [pick, place]}, {})
        index = transition_index(book)
        self.assertEqual(query_state(index, 0, "empty", None)["n"], 2)
        self.assertEqual(query_state(index, 1, "empty", None)["candidates"][0]["phase"], 3)
        self.assertEqual(query_state(index, 0, "LR", "L=pot,R=pot")["candidates"][0]["after"], {"empty": 2})
        self.assertEqual(query_state(index, 0, "LR", "L=glass,R=glass")["status"], "no_match")
        self.assertEqual(query_state(index, 0, "LR", None)["status"], "check_state")

    def test_pose_selection_preserves_real_starts_and_event_side(self):
        episodes = {}
        for i in range(5):
            self.state[2, [3, 28]] = [i, -i]
            self.state[3, 17:19] = [i / 10, .2]
            episodes[i] = self.describe()
        book = compile_task("test", episodes, {})
        typical = lookup_poses(book, 1, "empty")["candidates"]
        self.assertEqual([p["episode"] for p in typical], [2, 1, 3])
        near = lookup_poses(book, 1, "empty", edge="L_close", xy_m=[.4, .2])
        first = near["candidates"][0]
        self.assertEqual((first["episode"], first["frame"], first["distance_m"]), (4, 2, 0))
        self.assertEqual((first["left_rad"][0], first["right_rad"][0]), (4, -4))
        self.assertEqual(lookup_poses(book, 1, "empty", edge="R_open")["status"], "no_matches")
        self.assertEqual(lookup_poses(book, 1, "R")["status"], "check_hands")
        self.assertEqual(lookup_poses(book, 1, "empty", xy_m=[.4, .2])["status"], "invalid_query")
        self.assertEqual(len(lookup_poses(book, 1, "empty", offset=3)["candidates"]), 2)
        for ep in (0, 1):
            del episodes[ep][0]["edges"]["L_close"]
        episodes[0][1]["held_hint"] = "L=other,R=pot"
        book = compile_task("test", episodes, {})
        self.assertEqual(lookup_poses(book, 1, "empty", edge="L_close")["candidates"][0]["episode"], 3)
        self.assertEqual(lookup_poses(book, 2, "LR", payload="L=other,R=pot")["matches"], 1)
        del book["phases"]["1"]["pick up pot from table"]["empty"]["poses"]
        self.assertEqual(lookup_poses(book, 1, "empty")["status"], "rebuild_pose_index")

    def test_validation_holds_out_entire_episodes(self):
        episodes = {i: self.describe() for i in range(10)}
        counts, errors = validate("test", episodes)
        self.assertEqual((counts["total"], counts["common"], counts["group_move"]), (20, 20, 10))
        self.assertEqual(len(errors["one"]), 40)
        for i in range(5):
            episodes[i][0]["skill"] = "rare pickup"
        # Each training fold has four examples per branch. Neither reaches the five-demo minimum.
        counts, _ = validate("test", episodes)
        self.assertEqual(counts["supported"], 10)

    def test_new_task_sync_and_directory_routing(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "books"
            metadata = root / "meta/episodes/chunk-000/file-000.parquet"
            metadata.parent.mkdir(parents=True)
            (root / "meta/info.json").write_text(json.dumps(dict(fps=10)))
            (root / "meta/tasks.jsonl").write_text(json.dumps(dict(task_index=42, task_name="new_task")))
            (root / "ann.json").write_text(json.dumps(dict(skill_annotation=self.annotations)))
            data = root / "data/chunk-000/file-000.parquet"
            data.parent.mkdir(parents=True)

            def dataset(n):
                pq.write_table(pa.table({"task_index": [42] * n, "episode_index": list(range(n)),
                                         "data/chunk_index": [0] * n, "data/file_index": [0] * n,
                                         "annotation_path": ["ann.json"] * n, "length": [9] * n}), metadata)
                pq.write_table(pa.table({"episode_index": np.repeat(np.arange(n), 9), "frame_index": list(range(9)) * n,
                                         "observation.state": self.state.tolist() * n,
                                         "action": self.action.tolist() * n}), data)

            dataset(1)
            self.assertEqual(changed_tasks(root, out), [42])
            build(root, None, out)
            self.assertEqual(changed_tasks(root, out), [])
            card = out / "task-0042.json"
            saved = json.loads(card.read_text())
            card.write_text(json.dumps(dict(saved, grip_min_m=.005 if GRIPPER_EMPTY_M == .003 else .003)))
            self.assertEqual(changed_tasks(root, out), [42])
            card.write_text(json.dumps(saved))
            dataset(2)
            self.assertEqual(changed_tasks(root, out), [42])
            build(root, None, out)
            with patch.dict(os.environ, HV_TASK_ICL=str(out)):
                self.assertEqual(task_book("new_task")["episodes"], 2)
                with self.assertRaisesRegex(ValueError, "Missing training reference"):
                    task_book("other")


if __name__ == "__main__":
    unittest.main()
