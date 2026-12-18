import unittest
from math import sqrt

from detector.hand_observation import (
    Handedness,
    HandObservation,
    HandSide,
    ImageLandmark,
    WorldLandmark,
)
from features.extractor import FeatureExtractor
from features.finger_extension import finger_extensions
from tracking.tracked_hand import TrackedHand, TrackingStatus


def open_hand():
    points = [WorldLandmark(0, 0, 0)]
    points.extend(WorldLandmark(0.03 + i * 0.02, 0.03, 0) for i in range(4))
    for x in (0.03, 0.01, -0.01, -0.03):
        points.extend(WorldLandmark(x, 0.08 + i * 0.02, 0) for i in range(4))
    return points


class FingerExtensionTests(unittest.TestCase):
    def test_thumb_bent_toward_index_knuckle(self):
        from fomt.runtime.gesture_matcher import finger_mask

        # Снимок 004: координаты экрана и синтетическая 3D-оценка T = 0.65.
        xy = [
            (497, 318),
            (482, 284),
            (458, 256),
            (430, 246),
            (408, 250),
            (430, 264),
            (389, 263),
            (361, 265),
            (342, 266),
            (427, 286),
            (420, 298),
            (403, 300),
            (389, 294),
            (426, 308),
            (420, 317),
            (403, 319),
            (389, 316),
            (426, 332),
            (419, 333),
            (407, 336),
            (397, 335),
        ]
        points = open_hand()
        points[4] = WorldLandmark(0.083, 0.03, 0.02 * sqrt(1 - 0.65**2))
        for base in (9, 13, 17):
            for i in range(1, 4):
                points[base + i] = WorldLandmark(points[base].x, 0.08 - i * 0.02, 0)
        self.assertAlmostEqual(finger_extensions(tuple(points))[0], 0.65)
        for sign in (-1, 1):
            image = tuple(
                ImageLandmark(0.5 + sign * (x - 350) / 640, (y - 24) / 480, 0)
                for x, y in xy
            )
            hand = HandObservation(Handedness(HandSide.UNKNOWN), image, tuple(points))
            tracked = TrackedHand(1, hand, TrackingStatus.TRACKED)
            features = FeatureExtractor().extract(tracked, aspect_ratio=640 / 480)
            self.assertEqual(finger_mask(features), "01000")

    def test_index_visible_across_tilted_palm(self):
        from fomt.runtime.gesture_matcher import finger_mask

        # Приблизительные 2D-точки кадра 003. Глубина на снимке недоступна.
        xy = [
            (600, 310),
            (566, 239),
            (540, 220),
            (522, 232),
            (514, 240),
            (555, 243),
            (509, 242),
            (482, 244),
            (459, 246),
            (556, 268),
            (528, 279),
            (504, 283),
            (490, 280),
            (555, 295),
            (533, 302),
            (511, 305),
            (497, 303),
            (552, 319),
            (533, 323),
            (521, 325),
            (509, 325),
        ]
        # Синтетическая кисть с ошибкой глубины у указательного пальца.
        points = open_hand()
        points[4] = WorldLandmark(0.082, 0.03, 0.016)
        for base, projection in [(5, 0.127), (9, 0), (13, 0), (17, 0)]:
            for i in range(1, 4):
                points[base + i] = WorldLandmark(
                    points[base].x,
                    0.08 + i * 0.02 * projection,
                    i * 0.02 * sqrt(1 - projection**2),
                )
        for sign in (-1, 1):
            image = tuple(
                ImageLandmark(0.5 + sign * (x - 400) / 640, (y - 26) / 480, 0)
                for x, y in xy
            )
            hand = HandObservation(Handedness(HandSide.UNKNOWN), image, tuple(points))
            tracked = TrackedHand(1, hand, TrackingStatus.TRACKED)
            features = FeatureExtractor().extract(tracked, aspect_ratio=640 / 480)
            self.assertEqual(finger_mask(features), "~1000")

    def test_open_hand(self):
        self.assertEqual(finger_extensions(tuple(open_hand())), (1.0,) * 5)

    def test_thumb_folded_across_palm(self):
        points = open_hand()
        points[2:5] = [
            WorldLandmark(0.03, 0.06, 0),
            WorldLandmark(0.02, 0.08, 0),
            WorldLandmark(0.00, 0.08, 0),
        ]
        for sign in (-1, 1):
            hand = tuple(WorldLandmark(sign * p.x, p.y, p.z) for p in points)
            self.assertEqual(finger_extensions(hand), (0, 1, 1, 1, 1))

    def test_thumb_bends_at_tip(self):
        points = open_hand()
        for cosine in (1.0, 0.75, 0.5, 0.25, 0.0):
            points[4] = WorldLandmark(
                0.07 + 0.02 * cosine, 0.03, 0.02 * sqrt(1 - cosine**2)
            )
            self.assertAlmostEqual(finger_extensions(tuple(points))[0], cosine)

    def test_straight_thumb_along_palm(self):
        points = open_hand()
        points[1:5] = [WorldLandmark(0.03, 0.03 + i * 0.02, 0) for i in range(4)]
        self.assertAlmostEqual(finger_extensions(tuple(points))[0], 1.0)
        image = tuple(ImageLandmark(p.x, p.y, 0) for p in points)
        self.assertAlmostEqual(finger_extensions(tuple(points), image)[0], 1.0)

    def test_straight_index_perpendicular_to_palm(self):
        points = open_hand()
        for i in range(1, 4):
            points[5 + i] = WorldLandmark(0.03, 0.08, i * 0.02)
        self.assertEqual(finger_extensions(tuple(points)), (1, 0, 1, 1, 1))

    def test_independent_continuous_measurements(self):
        points = open_hand()
        for i in range(1, 4):
            points[1 + i] = WorldLandmark(0.03 - 0.02 * i, 0.03, 0)
            points[9 + i] = WorldLandmark(0.01, 0.08 + i * 0.01, i * sqrt(3) * 0.01)
            points[17 + i] = WorldLandmark(-0.03, 0.08 - i * 0.02, 0)
        thumb, index, middle, ring, pinky = finger_extensions(tuple(points))
        self.assertAlmostEqual(middle, 0.5)
        self.assertEqual((thumb, index, ring, pinky), (0, 1, 1, 0))

    def test_curled_index_and_transformed_hand(self):
        points = open_hand()
        points[7] = WorldLandmark(0.03, 0.10, 0.02)
        points[8] = WorldLandmark(0.03, 0.08, 0.02)
        # Поворот, отражение, масштаб и перенос кисти.
        transformed = tuple(
            WorldLandmark(1 - 2 * p.x, 3 + 2 * p.z, 4 - 2 * p.y) for p in points
        )
        self.assertEqual(finger_extensions(transformed), (1, 0, 1, 1, 1))

    def test_missing_world_or_degenerate_palm(self):
        self.assertEqual(finger_extensions(None), (None,) * 5)
        points = open_hand()
        points[17] = points[5]
        self.assertEqual(finger_extensions(tuple(points)), (None,) * 5)

    def test_invalid_finger_does_not_invalidate_neighbors(self):
        points = open_hand()
        points[8] = points[7]
        points[15] = WorldLandmark(float("nan"), 0, 0)
        self.assertEqual(finger_extensions(tuple(points)), (1, None, 1, None, 1))

    def test_visible_straight_fingers_with_overestimated_depth(self):
        from fomt.runtime.gesture_matcher import finger_mask

        points = open_hand()
        image = tuple(ImageLandmark(0.5 + p.x / 2, 0.6 - p.y, 0) for p in points)
        for base in (5, 9, 13, 17):
            for i in range(1, 4):
                p = points[base + i]
                points[base + i] = WorldLandmark(p.x, p.y, 0.032 * i)
        self.assertLess(finger_extensions(tuple(points))[1], 0.7)
        for folded, expected in [((), "11111"), ((9, 13), "11001")]:
            for base in folded:
                p = points[base]
                for i in range(1, 4):
                    points[base + i] = WorldLandmark(p.x, p.y - 0.01 * i, 0.02 * i)
            hand = HandObservation(Handedness(HandSide.UNKNOWN), image, tuple(points))
            tracked = TrackedHand(1, hand, TrackingStatus.TRACKED)
            features = FeatureExtractor().extract(tracked, aspect_ratio=2)
            self.assertEqual(finger_mask(features), expected)
            self.assertEqual(features.fingers[0], 1)

    def test_features_for_tracked_hand(self):
        observation = HandObservation(
            Handedness(HandSide.UNKNOWN),
            (ImageLandmark(0.25, 0.75, 0.0),) * 21,
            tuple(open_hand()),
        )
        hand = TrackedHand(7, observation, TrackingStatus.RECOVERED)
        features = FeatureExtractor().extract(hand)
        self.assertEqual(features.track_id, 7)
        self.assertEqual(features.fingers, (1,) * 5)
        self.assertEqual(features.wrist_position, (0.75, 0.25))
        self.assertIsNone(features.motion)
