import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

from rps1_capture import consensus_frame, spatial_matches
from rps1_strategy import OpponentModel, bounded_response, sample_opening


class StrategyTests(unittest.TestCase):
    def test_opening_never_repeats_a_shape_and_all_orders_are_available(self):
        rng = np.random.default_rng(3350)
        observations = {sample_opening(rng) for _ in range(90)}
        self.assertEqual(observations, {(a, b) for a, b in product("RPS", repeat=2) if a != b})

    def test_bounded_response_uses_exact_limit(self):
        matrix = np.array([[0, 1], [1, -1]])
        nash = np.array([2 / 3, 1 / 3])
        policy = bounded_response(matrix, nash, [0.8, 0.2], budget=0.05)
        self.assertTrue(np.allclose(policy, [2 / 3 - 0.025, 1 / 3 + 0.025]))
        self.assertAlmostEqual((policy @ matrix).min(), 1 / 3 - 0.05)
        self.assertTrue(np.allclose(bounded_response(matrix, nash, [0.8, 0.2], 0), nash))

    def test_learns_only_after_observations_and_keeps_the_guardrail(self):
        matrix = np.array([[0, 1], [1, -1]])
        nash = np.array([2 / 3, 1 / 3])
        model = OpponentModel()
        initial, name = model.choose(matrix, nash)
        self.assertEqual(name, "Nash")
        np.testing.assert_allclose(initial, nash)
        for _ in range(30):
            model.observe(matrix, nash, 0)
        updated, name = model.choose(matrix, nash)
        self.assertEqual(name, "Bounded opponent model")
        self.assertGreater(updated[1], nash[1])
        self.assertGreaterEqual((updated @ matrix).min(), 1 / 3 - 0.05 - 1e-10)
        for _ in range(6):
            model.observe(matrix, nash, 1)
        self.assertEqual(model.choose(matrix, nash)[1], "Nash")


class CaptureTests(unittest.TestCase):
    @staticmethod
    def frame(gesture="P", usable=True, offset=0):
        hands = [SimpleNamespace(shape=shape, center_norm=(x + offset, y))
                 for shape, x, y in [(gesture, 0.25, 0.75), ("S", 0.75, 0.75),
                                     ("R", 0.25, 0.25), ("P", 0.75, 0.25)]]
        return SimpleNamespace(self_hands=hands[:2], opp_hands=hands[2:], usable=usable)

    @staticmethod
    def issues(frame):
        return [] if frame.usable else ["unreadable frame"]

    def test_recovers_a_single_bad_frame(self):
        good = self.frame()
        bad = self.frame(usable=False)
        selected, votes, reason = consensus_frame([good, bad, good, good, good], self.issues)
        self.assertIs(selected, good)
        self.assertEqual((votes, reason), (4, ""))

    def test_rejects_a_gesture_change_and_missing_tail(self):
        good, changed = self.frame(), self.frame(gesture="R")
        bad = self.frame(usable=False)
        self.assertIsNone(consensus_frame([good] * 7 + [changed] * 2, self.issues)[0])
        self.assertIsNone(consensus_frame([good] * 7 + [bad] * 2, self.issues)[0])
        self.assertIsNone(consensus_frame([good] * 7 + [self.frame(offset=0.2)] * 2, self.issues)[0])
        self.assertIsNone(consensus_frame([], self.issues)[0])

    def test_matching_chooses_valid_pairs_before_distance(self):
        detections = [(0.2, 0.2), (0.2, 0.33)]
        centres = [(0.2, 0.2), (0.32, 0.2)]
        self.assertCountEqual(spatial_matches(detections, centres, (1, 1), 0.10), [(0, 1), (1, 0)])
        self.assertEqual(spatial_matches([(0.8, 0.8)], [(0.2, 0.2)], (1, 1), 0.10), [])


if __name__ == "__main__":
    unittest.main()
