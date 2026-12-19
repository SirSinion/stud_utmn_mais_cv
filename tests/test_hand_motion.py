import unittest
from math import cos, radians, sin

from detector.hand_observation import (
    Handedness,
    HandObservation,
    HandSide,
    ImageLandmark,
)
from features.extractor import FeatureExtractor
from fomt.runtime.gesture_matcher import (
    matches_motion,
    motion_labels,
    RecognitionProfile,
)
from tracking.tracked_hand import TrackedHand, TrackingStatus

ASPECT = 4 / 3


def hand(track_id=1, x=0.5, y=0.5, angle=0, size=0.15, status=TrackingStatus.TRACKED):
    """Поза в зеркальном предпросмотре, угол в градусах."""
    c, s = cos(radians(angle)), sin(radians(angle))

    def point(u, v):
        return ImageLandmark(
            1 - x - size * (u * c - v * s) / ASPECT, 1 - y - size * (u * s + v * c), 0
        )

    points = [point(0, 0)] * 21
    points[5], points[9], points[17] = point(0.9, 0.35), point(1, 0), point(0.9, -0.35)
    observation = HandObservation(Handedness(HandSide.RIGHT, 0.95), tuple(points))
    return TrackedHand(track_id, observation, status)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.extractor = FeatureExtractor()

    def frame(self, t, *hands):
        return [
            f.motion
            for f in self.extractor.extract_frame(t, list(hands), aspect_ratio=ASPECT)
        ]

    def test_diagonal_and_turn(self):
        self.frame(0, hand())
        (motion,) = self.frame(100, hand(x=0.55, y=0.47, angle=10))
        self.assertEqual(motion_labels(motion), ("+X", "-Y", "CCW"))
        for pattern in ("+X", "-Y", "X", "Y", "XY", "XYZ", "CCW", "*"):
            self.assertTrue(matches_motion(motion, pattern), pattern)
        for pattern in ("-X", "+Y", "Z", "CW", "-"):
            self.assertFalse(matches_motion(motion, pattern), pattern)

    def test_rotation_across_pi(self):
        self.frame(0, hand(angle=175))
        (ccw,) = self.frame(5, hand(angle=-175))
        (returned,) = self.frame(10, hand(angle=175))
        self.assertEqual(motion_labels(returned), ("-",))
        (cw,) = self.frame(15, hand(angle=170))
        self.assertAlmostEqual(ccw.rotation_rad, radians(10))
        self.assertEqual(motion_labels(ccw), ("CCW",))
        self.assertEqual(motion_labels(cw), ("CW",))
        self.assertFalse(matches_motion(cw, "XYZ"))

    def test_depth(self):
        self.frame(0, hand())
        (toward,) = self.frame(5, hand(size=0.18))
        (returned,) = self.frame(10, hand())
        self.assertEqual(motion_labels(returned), ("-",))
        (away,) = self.frame(15, hand())
        self.assertEqual(motion_labels(toward), ("+Z",))
        self.assertEqual(motion_labels(away), ("-Z",))
        self.assertTrue(matches_motion(away, "Z"))
        self.assertTrue(matches_motion(away, "XYZ"))
        self.assertFalse(matches_motion(away, "XY"))

    def test_tracks_are_independent_of_detection_order(self):
        self.frame(0, hand(1, 0.2), hand(2, 0.8))
        second, first = self.frame(50, hand(2, 0.75), hand(1, 0.2, 0.55))
        self.assertEqual(motion_labels(second), ("-X",))
        self.assertEqual(motion_labels(first), ("+Y",))

    def test_no_jump_on_reset(self):
        self.assertTrue(matches_motion(None, "*"))
        self.assertFalse(matches_motion(None, "-"))
        self.assertEqual(self.frame(0, hand()), [None])
        self.assertEqual(self.frame(0, hand(x=0.8)), [None])
        for i, status in enumerate((TrackingStatus.NEW, TrackingStatus.RECOVERED), 1):
            self.assertEqual(self.frame(i * 50, hand(x=0.2 * i, status=status)), [None])
        self.frame(150)
        self.assertEqual(self.frame(200, hand()), [None])
        self.assertEqual(self.frame(250, hand(x=0.501))[0].displacement[1], 0)
        self.assertIsNone(
            self.extractor.extract_frame(300, [hand()], aspect_ratio=1)[0].motion
        )

    def test_window_shorter_than_frame_interval(self):
        self.frame(0, hand())
        self.frame(33, hand(x=0.53))
        (motion,) = self.frame(66, hand())
        self.assertAlmostEqual(motion.rates.x, -0.03 / 0.033)
        self.assertEqual(motion_labels(motion), ("-X",))

    def test_window_does_not_accumulate_displacement(self):
        self.frame(0, hand())
        for t in (25, 50, 100):
            (motion,) = self.frame(t, hand(x=0.5 + t * 0.0002))
            self.assertAlmostEqual(motion.rates.x, 0.2)
        self.assertAlmostEqual(motion.displacement[0], 0.01)
        self.assertEqual(motion.delta_time_ms, 50)
        (stopped,) = self.frame(200, hand(x=0.521))
        self.assertTrue(matches_motion(stopped, "-"))
        (reversed_motion,) = self.frame(300, hand(x=0.49))
        self.assertTrue(matches_motion(reversed_motion, "-X"))

    def test_thresholds(self):
        with self.assertRaises(ValueError):
            RecognitionProfile(angular_speed=0)
        self.frame(0, hand())
        (motion,) = self.frame(100, hand(x=0.51))
        self.assertTrue(matches_motion(motion, "-"))
        self.assertTrue(
            matches_motion(motion, "+X", RecognitionProfile(motion_speed=0.05))
        )

    def test_small_frame_to_frame_changes_count_as_rest(self):
        self.frame(0, hand())
        (jitter,) = self.frame(33, hand(x=0.506, y=0.495, angle=2, size=0.155))
        self.assertEqual(motion_labels(jitter), ("-",))
        (moving,) = self.frame(66, hand(x=0.52, y=0.48, angle=6, size=0.165))
        self.assertEqual(motion_labels(moving), ("+X", "-Y", "+Z", "CCW"))
