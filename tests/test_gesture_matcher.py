import unittest

from features.hand_features import HandFeatures, HandOrientation
from fomt.runtime.gesture_matcher import RecognitionProfile, finger_mask


def hand(*fingers):
    return HandFeatures(1, fingers, {}, HandOrientation(None, None), (0.5, 0.5))


class FingerMaskTests(unittest.TestCase):
    def test_boundaries_and_missing_value(self):
        self.assertEqual(finger_mask(hand(0.30, 0.301, 0.699, 0.70, None)), "0~~1?")

    def test_profile_changes_interpretation_only(self):
        features = hand(0.35, 0.65, 0.5, 0.0, 1.0)
        self.assertEqual(finger_mask(features, RecognitionProfile(0.4, 0.6)), "01~01")
        self.assertEqual(finger_mask(features), "~~~01")

    def test_invalid_thresholds(self):
        for low, high in [(-0.1, 0.5), (0.2, 1.1), (0.5, 0.5), (0.7, 0.3)]:
            with self.assertRaises(ValueError):
                RecognitionProfile(low, high)
