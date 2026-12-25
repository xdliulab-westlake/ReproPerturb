"""Exercise the real planner loop and final reader with eight synthetic candidates."""
import unittest

from agent import play
from replay import SEEDS, Session
from test_agent import Stub


class ToyCache:
    ids = {(f"f{i}",): i for i in range(8)}

    def lookup(self, index):
        return {s: {"proportion": index / 10, "cosine": index / 9} for s in SEEDS}


class SmokeTest(unittest.TestCase):
    def test_two_batches(self):
        profile = {"toy": {"flow": "+++", "+": {"mean": 1, "factors": [
            f"f{i}" for i in range(8)
        ]}, "-": {"mean": 0, "factors": []}}}
        cache = ToyCache()
        trace = play(cache, Stub(), "adaptive", 0, 8, profile)
        first, second = trace["rounds"]
        self.assertEqual(first["visible_before"], {})
        self.assertEqual(set(second["visible_before"]["per_id"]), set(first["decision"]["ids"]))
        self.assertEqual(second["result"]["seed_evals"], 24)
        winner = second["result"]["recommendation"]
        self.assertEqual(Session(cache, 8, 0).catalog[winner], ("f7",))

    def test_rejected_batch_preserves_budget(self):
        session = Session(ToyCache(), 4, 0)
        with self.assertRaises(ValueError):
            session.query(["q000", "q000"], "duplicate")
        self.assertEqual(session.left, 4)
        self.assertFalse(session.seen)


if __name__ == "__main__":
    unittest.main()
