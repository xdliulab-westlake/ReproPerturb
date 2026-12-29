"""Offline checks for the decision loop using synthetic scores only."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class ThresholdLoopTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        for name in ("audits", "decisions", "logs"):
            Path(name).mkdir()
        self.items = {
            "a": [[2, 0, "+"], [1, 2, "+"], [1, 2, "+"]],
            "b": [[0, 0, "-"], [0, 0, "-"], [0, 2, "-"]],
        }
        self.decision = dict(scale="max", aggregate="mean", threshold=1, k=1,
                             selected={"a": "+"}, confidence=0.8, review=True,
                             rule="Synthetic cutoff", uncertainty="Split votes")
        run.save("inputs.json", {"demo": {"items": self.items}})
        run.save("config.json", {"instruction": "Synthetic example"})

    @patch("run.call")
    def test_review_and_stable_exit(self, call):
        call.side_effect = [(json.dumps(self.decision), {"response_id": str(i)}) for i in (1, 2)]
        self.assertEqual(run.trial("demo"), {"rounds": 2, "exit": "stable"})
        self.assertEqual(call.call_count, 2)
        followup = json.loads(call.call_args.args[1].split("\n", 1)[1])
        self.assertEqual(followup["decision_history"], [self.decision])
        report = followup["previous_audit"]
        self.assertEqual(report, run.read("audits/demo_r1.json")["summary"])
        self.assertEqual(report["selected_against_either_majority"], ["a"])
        self.assertEqual(report["leave_one_seed_out_flip"], ["b"])
        self.assertEqual(report["threshold_exceptions"], [])

    def test_changed_sign_is_not_stable(self):
        revised = dict(self.decision, selected={"a": "-"})
        report = run.audit(self.items, revised, [self.decision])
        self.assertEqual(report["changed_since_last"], ["a"])
        self.assertEqual(run.stop(revised, [self.decision], report, None), "continue")
        self.assertEqual(run.stop(self.decision, [self.decision, revised], report, None), "cycle")

    def test_invalid_count_and_threshold_exception(self):
        with self.assertRaises(ValueError):
            run.validate(dict(self.decision, k=2), set(self.items))
        report = run.audit(self.items, dict(self.decision, threshold=3), [])
        self.assertEqual(report["threshold_exceptions"], ["a"])


if __name__ == "__main__":
    unittest.main()
