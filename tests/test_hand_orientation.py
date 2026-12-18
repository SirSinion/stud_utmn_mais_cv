import unittest
from math import hypot, nan

from detector.hand_observation import (
    Handedness,
    HandObservation,
    HandSide,
    ImageLandmark,
    WorldLandmark,
)
from features.extractor import FeatureExtractor
from features.hand_features import HandOrientation
from features.hand_orientation import hand_orientation
from fomt.runtime.gesture_matcher import matches_orientation, orientation_labels
from tracking.tracked_hand import TrackedHand, TrackingStatus


def palm_points(side=HandSide.RIGHT, transform=lambda x, y, z: (x, y, z)):
    # Координаты детектора до зеркального отображения кадра.
    sign = 1 if side is HandSide.RIGHT else -1
    points = [(0, 0, 0)] * 21
    points[5] = (sign * 0.03, -0.08, 0)
    points[9] = (0, -0.09, 0)
    points[17] = (-sign * 0.03, -0.08, 0)
    return tuple(WorldLandmark(*transform(*point)) for point in points)


class HandOrientationTests(unittest.TestCase):
    def test_projected_palm_corrects_overestimated_depth(self):
        # Метки со снимков 007 в зеркальном окне. Глубина синтетическая.
        cases = [
            ([(471, 275), (428, 327), (449, 333), (477, 336)], "DOWN"),
            ([(486, 397), (410, 332), (404, 362), (402, 412)], "LEFT"),
        ]
        for coords, expected in cases:
            for mirror in (False, True):
                side = HandSide.LEFT if mirror else HandSide.RIGHT
                image = [ImageLandmark(0, 0, 0)] * 21
                for joint, (x, y) in zip((0, 5, 9, 17), coords):
                    image[joint] = ImageLandmark(
                        x / 640 if mirror else 1 - x / 640, y / 480, 0
                    )
                if expected == "DOWN":
                    points = palm_points(side, lambda x, y, z: (-x, z, y))
                    original = ("UP", "FRONT")
                else:
                    coords3d = list(palm_points(side, lambda x, y, z: (-x, y, z)))
                    coords3d[9] = WorldLandmark(-0.04 if mirror else 0.04, -0.02, -0.06)
                    points = tuple(coords3d)
                    original = ("BACK", "FRONT")
                self.assertEqual(
                    orientation_labels(hand_orientation(points, side)), original
                )
                observation = HandObservation(Handedness(side), tuple(image), points)
                result = FeatureExtractor().extract(
                    TrackedHand(1, observation, TrackingStatus.TRACKED),
                    aspect_ratio=640 / 480,
                )
                label = "RIGHT" if mirror and expected == "LEFT" else expected
                self.assertEqual(
                    orientation_labels(result.orientation), ("BACK", label)
                )

    def test_foreshortened_palm_preserves_depth_and_edge_on_normal(self):
        for transform, expected in [
            (lambda x, y, z: (x, -z, y), ("DOWN", "FRONT")),
            (lambda x, y, z: (x, z, -y), ("UP", "BACK")),
            (lambda x, y, z: (z, y, -x), ("RIGHT", "UP")),
        ]:
            points = palm_points(transform=transform)
            image = tuple(ImageLandmark(0.5 + p.x, 0.5 + p.y, 0) for p in points)
            observation = HandObservation(Handedness(HandSide.RIGHT), image, points)
            result = FeatureExtractor().extract(
                TrackedHand(1, observation, TrackingStatus.NEW)
            )
            self.assertEqual(orientation_labels(result.orientation), expected)

    def test_both_hands_under_rotations(self):
        rotations = [
            (lambda x, y, z: (x, y, z), ("FRONT", "UP")),
            (lambda x, y, z: (-x, y, -z), ("BACK", "UP")),
            (lambda x, y, z: (y, -x, z), ("FRONT", "RIGHT")),
            (lambda x, y, z: (-y, x, z), ("FRONT", "LEFT")),
            (lambda x, y, z: (-x, -y, z), ("FRONT", "DOWN")),
            (lambda x, y, z: (x, z, -y), ("UP", "BACK")),
            (lambda x, y, z: (x, -z, y), ("DOWN", "FRONT")),
            (lambda x, y, z: (z, y, -x), ("RIGHT", "UP")),
            (lambda x, y, z: (-z, y, x), ("LEFT", "UP")),
        ]
        for side in (HandSide.LEFT, HandSide.RIGHT):
            for transform, expected in rotations:
                with self.subTest(side=side, expected=expected):
                    actual = hand_orientation(palm_points(side, transform), side)
                    self.assertEqual(orientation_labels(actual), expected)
                    self.assertTrue(matches_orientation(actual, ":".join(expected)))

    def test_extractor_normalizes_and_ignores_translation(self):
        points = palm_points(
            transform=lambda x, y, z: (2 * x + 1, 2 * y - 3, 2 * z + 4)
        )
        observation = HandObservation(
            Handedness(HandSide.RIGHT), (ImageLandmark(0, 0, 0),) * 21, points
        )
        hand = TrackedHand(42, observation, TrackingStatus.NEW)
        result = FeatureExtractor().extract(hand).orientation
        self.assertAlmostEqual(hypot(*result.palm_normal), 1)
        self.assertAlmostEqual(hypot(*result.hand_direction), 1)
        self.assertEqual(orientation_labels(result), ("FRONT", "UP"))

    def test_unknown_side_still_allows_hand_direction(self):
        actual = hand_orientation(palm_points(), HandSide.UNKNOWN)
        self.assertEqual(orientation_labels(actual), (None, "UP"))
        self.assertTrue(matches_orientation(actual, "*:UP"))
        self.assertFalse(matches_orientation(actual, "FRONT"))

    def test_degenerate_or_missing_measurements(self):
        self.assertEqual(
            hand_orientation(None, HandSide.RIGHT), HandOrientation(None, None)
        )
        points = list(palm_points())
        points[5] = points[17]
        self.assertEqual(
            orientation_labels(hand_orientation(tuple(points), HandSide.RIGHT)),
            (None, "UP"),
        )
        points = list(palm_points())
        points[9] = WorldLandmark(nan, 0, 0)
        actual = hand_orientation(tuple(points), HandSide.RIGHT)
        self.assertEqual(orientation_labels(actual), ("FRONT", None))
        self.assertTrue(matches_orientation(actual, "FRONT"))
        self.assertTrue(matches_orientation(actual, "FRONT:*"))
        self.assertFalse(matches_orientation(actual, "FRONT:UP"))

    def test_diagonal_and_wildcards(self):
        actual = HandOrientation((0.6, 0, 0.8), (1, 1, 0))
        self.assertEqual(orientation_labels(actual), ("FRONT", None))
        self.assertTrue(matches_orientation(HandOrientation(None, None), "*"))
        for invalid in ("", "UP:", "BACK:*:UP", "FORWARD"):
            with self.assertRaises(ValueError):
                matches_orientation(actual, invalid)
