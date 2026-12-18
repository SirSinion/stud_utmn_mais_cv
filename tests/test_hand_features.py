import unittest
from dataclasses import replace

from features.hand_features import HandFeatures, HandMotion, HandOrientation


class HandFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.features = HandFeatures(
            track_id=7,
            fingers=(0, 0.6, 1, None, 0.2),
            distances={"TI": 0.0, "TP": 1.2},
            orientation=HandOrientation(None, None),
            wrist_position=(0.2, 0.5),
        )

    def test_missing_and_zero_are_distinct(self):
        self.assertIsNone(self.features.motion)
        self.assertEqual(self.features.distances["TI"], 0)
        self.assertNotIn("IM", self.features.distances)

    def test_distances_are_a_snapshot(self):
        distances = {"IM": 0.4}
        hand = replace(self.features, distances=distances)
        distances.clear()
        self.assertEqual(hand.distances["IM"], 0.4)

    def test_invalid_features(self):
        for fingers in [(1,) * 4, (1.1,) * 5, (-1,) * 5]:
            with self.assertRaises(ValueError):
                replace(self.features, fingers=fingers)
        for distances in [{"TT": 1}, {"TI": -1}, {"TI": float("nan")}]:
            with self.assertRaises(ValueError):
                replace(self.features, distances=distances)
        with self.assertRaises(ValueError):
            HandMotion((0, 0), 0)
