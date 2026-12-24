"""CPU contract tests for the opt-in grip path and causal phase retrieval."""

import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from hv_task_icl import describe_episode
from robots.behavior.gripper import GripTracker, classify, grasped
from robots.behavior.operation_memory import EXPERIENCE, review_memory, reviewed_experience
from robots.behavior.phase_state import PhaseIndex, ReleaseHistory, evidence, signature


def sample_book():
    episodes = range(10)

    def group(enter, exit_):
        return {enter: {"poses": [dict(episode=i, payload="empty" if enter == "empty" else "R=trash_can",
                                      after=exit_) for i in episodes]}}

    return dict(phases={
        "1": {"pick up trash_can from floors": group("empty", "R")},
        "2": {"place trash_can on floors": group("R", "empty")},
        "3": {"pick up water_glass from countertop": group("empty", "L")},
    })


def hands(right):
    return {"left": evidence(1, .1, 20), "right": right}


class GripTest(unittest.TestCase):
    def test_boundaries_and_reset(self):
        tracker = GripTracker()
        for t in range(1, 16):
            self.assertEqual(tracker.update(-1, .006), "held" if t == 15 else "uncertain")
        self.assertEqual(tracker.update(-1, .008), "uncertain")
        self.assertEqual(tracker.stable, 1)
        self.assertEqual(tracker.update(1, .006), "empty")
        self.assertEqual(tracker.update(-1, .006), "uncertain")
        self.assertEqual(tracker.age, 1)
        for width, expected in ((.5, "empty"), (1, "uncertain"), (2, "uncertain"), (3, "uncertain"),
                                (4.97, "held"), (6, "held"), (95, "held"), (97, "uncertain"), (100, "uncertain")):
            self.assertEqual(classify(-1, 15, [width / 1000] * 5), expected)
        self.assertEqual(classify(-1, 15, [.005] * 4 + [.006]), "held")
        self.assertEqual(classify(-1, 15, [.005] * 4 + [.0061]), "uncertain")
        self.assertEqual(classify(-1, 15, [.005] * 4 + [float("nan")]), "uncertain")

    @patch.dict(os.environ, HV_GRIP_TRISTATE="1")
    def test_grasped_and_uncertain_hint(self):
        self.assertIsNone(grasped(-1, .095))
        self.assertTrue(grasped(-1, .095, age=15, recent=[.095] * 5))
        self.assertFalse(grasped(1, .095))
        tracker = GripTracker()
        for _ in range(20):
            tracker.update(-1, .1)
        panel = hands(evidence(-1, .1, 20, "easter egg", "confirmed", tracker=tracker))
        sig = signature(panel, 0)
        self.assertEqual(sig["hands"], "unknown")
        self.assertEqual(sig["hints"]["R"], "easter_egg")
        self.assertEqual(sig["known"], {"L": False})

    @patch.dict(os.environ, HV_GRIP_TRISTATE="1")
    def test_icl_matches_live_and_no_future(self):
        state = np.zeros((25, 61))
        state[:, 53:57] = [1.025, -1.45, -.47, 0.]
        action = np.ones((25, 23))
        action[:20, 22] = -1
        for w in (.0005, .002, .00497, .095, .098):
            state[:, 49] = w
            tracker = GripTracker()
            segments = [dict(skill_description=["pick up from"], frame_duration=[i, i], object_id=[["can"]])
                        for i in range(25)]
            for i, r in enumerate(describe_episode(segments, state, action, 30)):
                if i:
                    tracker.update(action[i-1, 22], w)
                self.assertEqual(r["start"]["hands"], {"empty": "empty", "uncertain": "unknown",
                                                        "held": "R"}[tracker.grip])

    def test_release_proxy(self):
        history = ReleaseHistory()
        panel = hands(evidence(-1, .02, 16, "trash can", "confirmed"))
        self.assertEqual(history.update(panel)["placed"], 0)
        self.assertEqual(history.update(hands(evidence(-1, .002, 20)))["placed"], 0)
        for _ in range(2):
            self.assertEqual(history.update(hands(evidence(1, .09, 1)))["placed"], 1)


class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.index = PhaseIndex(sample_book())
        self.holding = hands(evidence(-1, .02, 21, "trash can", "confirmed"))
        self.uncertain = hands(evidence(-1, .002, 17))
        self.empty = hands(evidence(1, .1, 16))

    def test_number_and_automatic_state(self):
        result = self.index.query(2, "R", None, None, signature(self.holding, 0))
        self.assertEqual(result["status"], "reference")
        self.assertIn("both hands empty", result["requested"]["done_if"])
        result = self.index.query(3, "empty", None, None, signature(self.holding, 0))
        self.assertEqual(result["status"], "phase_state_mismatch")
        self.assertEqual((result["requested"]["phase"], result["state_candidates"][0]["phase"]), (3, 2))
        self.assertIn("trash_can on floors", result["requested"]["previous"])
        self.assertLess(len(json.dumps(result)), 1400)
        for panel in (self.uncertain, hands(evidence(-1, .02, 17, "trash can", "unconfirmed"))):
            ref = self.index.query(2, "unknown", None, None, signature(panel, 0))
            self.assertEqual(len(ref["state_candidates"]), 2)
        self.assertNotIn("drop_xy", result["requested"])
        self.assertNotIn("max_chunks", result["requested"])

    def test_compare_exit_only(self):
        sig = signature(self.holding, 0)
        info = self.index.assess("trash_can_1", sig)
        for panel, match in ((self.holding, False), (self.uncertain, None), (self.empty, True)):
            exit_ = self.index.exit_check(info, sig, panel)
            self.assertIs(exit_["right"]["match"], match)
            self.assertTrue(exit_["left"]["match"])
            self.assertEqual(exit_["placement"], "verify visually")
        self.assertEqual(sig["placed"], 0)

    def test_entry_warning(self):
        for panel, value in ((self.empty, False), (self.holding, True), (self.uncertain, False)):
            self.assertIs(self.index.assess("water_glass_1", signature(panel, 1))["warn"], value)
        unclear = hands(evidence(-1, .02, 20, "trash can", "unconfirmed"))
        self.assertFalse(self.index.assess("water_glass", signature(unclear, 1))["warn"])
        self.assertEqual(self.index.assess(None, signature(self.empty, 0))["status"], "unknown")
        book = sample_book()
        pose = book["phases"]["3"]["pick up water_glass from countertop"]["empty"]["poses"]
        alt = book["phases"]["3"]["pick up water_glass from countertop"]["R"] = {"poses": []}
        for n in (1, 2):
            alt["poses"].append(dict(pose.pop(), payload="R=trash_can"))
            self.assertIs(PhaseIndex(book).assess("water_glass", signature(self.holding, 1))["warn"], n == 1)

    def test_memory_conflict_is_conditional(self):
        name = "dispose_of_glass"
        old = EXPERIENCE[name]
        for after, kept in (({"empty": 99}, False), ({"R": 1, "empty": 98}, True), ({"unknown": 99}, True)):
            phases = {"2": {"place trash_can on floors": {"LR": {"after": after}}}}
            self.assertEqual(len(review_memory(name, phases)), len(old.splitlines()))
            self.assertEqual("right held the bin" in reviewed_experience(dict(task=name, phases=phases)), kept)
            self.assertEqual(old, EXPERIENCE[name])


if __name__ == "__main__":
    unittest.main()
