import unittest

import numpy as np

from rps1_detector import Hand, crop_with_padding, merge_views, points_from_view, same_hand


class RecoveryGeometryTests(unittest.TestCase):
    def test_rotated_non_square_views_round_trip_with_padding(self):
        points = np.array([[.15, .67, .20], [.86, .35, -.08]])
        region = (-12, 30, 208, 210)
        view_width, view_height = 220, 180
        original_size = (400, 270)
        x, y = points[:, 0], points[:, 1]
        rotated_coords = {0: (x, y), 90: (1-y, x), 180: (1-x, 1-y), 270: (y, 1-x)}
        for turn, (rx, ry) in rotated_coords.items():
            rotated_width = view_height if turn in (90, 270) else view_width
            raw_depth = points[:, 2] * view_width / rotated_width
            rotated = np.column_stack((rx, ry, raw_depth))
            result = points_from_view(rotated, region, turn, original_size)
            expected = np.column_stack(((view_width*x-12)/400, (view_height*y+30)/270, points[:, 2]*220/400))
            np.testing.assert_allclose(result, expected)

    def test_edge_padding_preserves_source_pixels(self):
        image = np.arange(15, dtype=np.uint8).reshape(3, 5)
        result = crop_with_padding(image, (-2, -1, 7, 5))
        self.assertEqual(result.shape, (6, 9))
        np.testing.assert_array_equal(result[1:4, 2:7], image)
        self.assertEqual(result[0, 0], image[0, 0])
        self.assertEqual(result[-1, -1], image[-1, -1])

    def test_merge_keeps_the_first_view_when_it_detects_the_same_wrist(self):
        rng = np.random.default_rng(7)
        coords = np.zeros((21, 3))
        coords[:, :2] = rng.uniform([.38, .38], [.6, .53], size=(21, 2))
        coords[0, :2] = [.48, .64]
        hand = Hand(coords, (320, 200))
        duplicate = Hand(coords + [.006, -.006, 0], (320, 200), gesture_label="S")
        other_coords = coords.copy()
        other_coords[0, :2] = [.68, .39]
        other = Hand(other_coords, (320, 200))
        self.assertTrue(same_hand(hand, duplicate))
        self.assertFalse(same_hand(hand, other))
        self.assertEqual(merge_views([hand], [duplicate, other]), [hand, other])
        self.assertEqual(hand.gesture_label, "S")


if __name__ == "__main__":
    unittest.main()
