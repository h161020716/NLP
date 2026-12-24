"""CPU checks for the GPU scheduler. No workers or services are started."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import hv_eval_batch as batch


class SlotsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        setup = patch.multiple(batch, BASE=Path(temp.name), healthy=lambda _: True, process=lambda *_: 1)
        setup.start()
        self.addCleanup(setup.stop)
        self.data = {"gpu": {0: (47243, 20), 1: (43976, 10), 2: (39759, 8), 3: (39996, 20), 4: (85000, 0)}}

    def test_move_extra_jobs_to_cards_with_room(self):
        busy = {0, 1, 2, 3}
        self.assertEqual(batch.SLOTS[:6], (0, 1, 2, 3, 2, 3))
        for gpu in (0, 1):
            slot = batch.select_slot(self.data, busy)
            self.assertNotIn(slot, busy)
            self.assertEqual(batch.SLOTS[slot], gpu)
            busy.add(slot)
        self.data["gpu"][2] = (80000, 0)
        self.assertIsNone(batch.select_slot(self.data, busy))

    def test_empty_card_first(self):
        self.assertEqual(batch.select_slot(self.data, {0}), 1)

    def test_limit_and_isolation(self):
        self.data["gpu"].update({2: (48000, 0), 3: (49000, 0)})
        for limit in (6, 7, 8):
            (batch.BASE / "max_active").write_text(str(limit))
            busy = set()
            for _ in range(limit):
                slot = batch.select_slot(self.data, busy)
                self.assertIsNotNone(slot)
                self.assertNotIn(slot, busy)
                busy.add(slot)
            used = [batch.SLOTS[s] for s in busy]
            self.assertEqual(set(used), set(range(4)))
            self.assertLessEqual(max(used.count(g) for g in used), 2)
            self.assertIsNone(batch.select_slot(self.data, busy))

    def test_headroom_and_load(self):
        with patch.object(batch, "healthy", return_value=False):
            self.assertIsNone(batch.select_slot(self.data, set()))
        with patch.object(batch, "process", return_value=None):
            self.assertIsNone(batch.select_slot(self.data, set()))
        self.data["gpu"].update({0: (47243, 45), 1: (42499, 0)})
        self.assertIsNone(batch.select_slot(self.data, set()))

    def test_seven_before_eight(self):
        jobs = [f"job{i}" for i in range(7)]
        (batch.BASE / "max_active").write_text("7")
        with patch.object(batch, "work", side_effect=lambda name: batch.BASE / name):
            assert batch.ramp(jobs, self.data, None) is None
            (batch.BASE / "allow_eight").touch()
            files = [batch.work(name) / "run/sessions/session_001/scene/commits.jsonl" for name in jobs]
            for f in files:
                f.parent.mkdir(parents=True)
                f.write_text("1")
            t = batch.ramp(jobs, self.data, None)
            self.assertIsNone(batch.ramp(jobs[:-1], self.data, t))
            with patch.object(batch, "healthy", return_value=False):
                self.assertIsNone(batch.ramp(jobs, self.data, t))
            for f in files[:-1]:
                f.write_text("12")
            delayed = t[0] - 181, t[1]
            self.assertEqual(batch.ramp(jobs, self.data, delayed), delayed)
            files[-1].write_text("12")
            self.assertEqual(batch.ramp(jobs, self.data, t), t)
            self.assertEqual(batch.capacity(), 7)
            batch.ramp(jobs, self.data, delayed)
            self.assertEqual(batch.capacity(), 8)
            self.assertFalse((batch.BASE / "allow_eight").exists())

    def test_only_recycle_after_last_client(self):
        with patch.object(batch.os, "kill") as kill, patch.object(batch, "process", side_effect=[42, None]):
            blocked = {3}
            self.assertFalse(batch.recycle_idle(3, {5}, blocked))
            self.assertFalse(batch.recycle_idle(3, {3}, blocked))
            self.assertFalse(batch.recycle_idle(1, set(), blocked))
            kill.assert_not_called()
            self.assertTrue(batch.recycle_idle(3, {0, 4}, blocked))
            kill.assert_called_once_with(42, batch.signal.SIGTERM)
            self.assertFalse(blocked)

    def test_new_sam_waits_for_socket_without_requiring_immediate_proc_visibility(self):
        from unittest.mock import Mock

        child = Mock()
        child.poll.return_value = None
        with (patch.dict(batch.CHILDREN, {"sam1": child}), patch.object(batch, "process", return_value=None),
              patch.object(batch, "launch") as launch, patch.object(Path, "is_socket", side_effect=[False, True])):
            self.assertEqual(batch.service(1), batch.address(1))
            launch.assert_called_once()
            child.poll.assert_called_once()


if __name__ == "__main__":
    unittest.main()
