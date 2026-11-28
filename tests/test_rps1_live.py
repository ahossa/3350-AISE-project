from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from rps1_capture import BurstResult
from rps1_live import LiveSession, draw_preview


class LiveRoundTests(unittest.TestCase):
    def setUp(self):
        self.preview = np.zeros((80, 120, 3), dtype=np.uint8)
        self.recommendation = SimpleNamespace(
            keep_index=0, keep_label="LEFT", self_shapes=("P", "S"),
            hand_labels=("LEFT", "RIGHT"), hand_probs=(2/3, 1/3),
        )
        self.worker = Mock(side_effect=lambda *args: Future())

    def finish_capture(self, session, start=10):
        session.handle_key(ord(" "), start)
        session.advance(self.preview, start + .49)
        start += .5
        for offset in (0, .08, .16, .24):
            session.advance(self.preview, start + offset)
        session.advance(self.preview, start + .32)
        self.assertEqual(session.phase, "analysis")
        self.assertEqual(len(self.worker.call_args.args[0]), 3)
        return session.future

    def new_session(self, private=True, **kwargs):
        return LiveSession(self.worker, private, countdown=.5, duration=.31, sample_count=3, **kwargs)

    def test_private_reveal_and_feedback_then_start_next_round(self):
        feedback = Mock()
        session = self.new_session(record_opponent=feedback)
        future = self.finish_capture(session)
        session.handle_key(ord(" "), 11)
        self.assertEqual(session.round_number, 1)
        future.set_result(BurstResult(recommendation=self.recommendation))
        session.advance(self.preview, 11)
        self.assertEqual(session.display(11)[0], "Recommendation hidden")
        self.assertNotIn("Paper", " ".join(session.display(11)[:3]))
        session.handle_key(ord("1"), 11)
        feedback.assert_not_called()
        session.handle_key(13, 11)
        self.assertEqual(session.display(11)[0], "Keep your left hand - Paper")
        session.handle_key(ord("2"), 11)
        session.handle_key(ord("1"), 11)
        feedback.assert_called_once_with(self.recommendation, "RIGHT")
        self.finish_capture(session, 12)
        self.assertEqual(session.round_number, 2)
        self.assertIsNone(session.result)
        self.assertFalse(session.revealed)

    def test_stalled_capture_rejects_partial_frames(self):
        session = self.new_session()
        session.handle_key(ord(" "), 10)
        session.advance(self.preview, 10.5)
        session.advance(self.preview, 10.82)
        self.worker.assert_not_called()
        self.assertEqual(session.display(11)[0], "Retake this round")

    def test_refuses_to_show_a_rejected_round_or_load_stale_feedback(self):
        session = self.new_session(private=False)
        future = self.finish_capture(session)
        future.set_result(BurstResult(reason="Hands moved."))
        session.advance(self.preview, 11)
        self.assertEqual(session.display(11)[:2], ("Retake this round", "Hands moved."))
        self.finish_capture(session, 12).set_result(BurstResult(recommendation=self.recommendation))
        session.advance(self.preview, 13)
        self.assertEqual(session.display(13)[0], "Keep your left hand - Paper")
        self.assertFalse(session.handle_key(27, 13))

    def test_opening_suggestion_only_on_player_screen(self):
        opening = Mock(return_value=("R", "P"))
        private = self.new_session(choose_opening=opening)
        private.handle_key(ord("o"), 10)
        opening.assert_not_called()
        player = self.new_session(private=False, choose_opening=opening)
        player.handle_key(ord("O"), 10)
        self.assertIn("left Rock / right Paper", player.display(10)[1])
        opening.assert_called_once_with()

    def test_draws_preview_without_changing_camera_frame(self):
        session = self.new_session()
        frame = np.full_like(self.preview, 55)
        rendered = draw_preview(frame, session, 10, "bottom")
        self.assertEqual(rendered.shape, (716, 960, 3))
        self.assertTrue((frame == 55).all())


if __name__ == "__main__":
    unittest.main()
