import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import Mock, patch

import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import Category, Landmark, NormalizedLandmark

from detector.hand_detector import HandDetector, observations_from_result
from detector.hand_observation import (
    Handedness, HandObservation, HandSide, ImageLandmark, LandmarkID, WorldLandmark,
)


def image_points(x):
    return [NormalizedLandmark(x=x, y=i / 25, z=-0.1) for i in range(21)]


class HandObservationTests(unittest.TestCase):
    def test_empty_frame(self):
        result = vision.HandLandmarkerResult([], [], [])
        self.assertEqual(observations_from_result(result), [])

    def test_missing_optional_data(self):
        result = vision.HandLandmarkerResult([], [image_points(0.5)], [])
        hand, = observations_from_result(result)
        self.assertEqual(hand.handedness, Handedness(HandSide.UNKNOWN))
        self.assertIsNone(hand.world_landmarks)
        self.assertEqual(hand.image_landmarks[LandmarkID.INDEX_TIP], ImageLandmark(0.5, 0.32, -0.1))

    def test_two_hands_share_timestamp_and_keep_correspondence(self):
        result = vision.HandLandmarkerResult(
            handedness=[[Category(category_name="Left", score=0.9)],
                        [Category(category_name="Right", score=0.8)]],
            hand_landmarks=[image_points(0.1), image_points(0.7)],
            hand_world_landmarks=[[], [Landmark(x=0.01, y=0.02, z=0.03) for _ in range(21)]],
        )
        with patch.object(vision.HandLandmarker, "create_from_options") as create:
            create.return_value.detect_for_video.return_value = result
            with HandDetector() as detector, patch("detector.hand_detector.monotonic_ns", return_value=42_000_000):
                timestamp, (left, right) = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual(timestamp, 42)
        self.assertEqual(left.handedness, Handedness(HandSide.LEFT, 0.9))
        self.assertEqual(right.handedness, Handedness(HandSide.RIGHT, 0.8))
        self.assertIsNone(left.world_landmarks)
        self.assertEqual(right.world_landmarks[0], WorldLandmark(0.01, 0.02, 0.03))
        result.hand_landmarks[1][0].x = 0.3
        self.assertEqual(right.image_landmarks[0].x, 0.7)
        with self.assertRaises(FrozenInstanceError):
            left.image_landmarks[0].x = 0.2

    def test_invalid_point_counts(self):
        side = Handedness(HandSide.UNKNOWN)
        with self.assertRaises(ValueError):
            HandObservation(side, ())
        with self.assertRaises(ValueError):
            HandObservation(side, (ImageLandmark(0, 0, 0),) * 21, (WorldLandmark(0, 0, 0),) * 20)

    def test_invalid_confidence(self):
        with self.assertRaises(ValueError):
            Handedness(HandSide.LEFT, 1.1)

    def test_preview_draws_without_world_points(self):
        from framer.preview import Preview
        from features.extractor import FeatureExtractor
        from tracking.hand_tracker import HandTracker

        hands = observations_from_result(vision.HandLandmarkerResult([], [image_points(0.5)], []))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("framer.preview.tk.Tk"), patch("framer.preview.tk.Label"), \
                patch("framer.preview.ImageTk.PhotoImage") as photo:
            tracked = HandTracker().update(0, hands)
            features = [FeatureExtractor().extract(h) for h in tracked]
            Preview(Mock()).show(frame, tracked, features, timestamp_ms=0)
            self.assertIsNotNone(photo.call_args.args[0].getbbox())
        self.assertFalse(frame.any())
