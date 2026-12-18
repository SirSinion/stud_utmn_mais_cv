import unittest
from dataclasses import replace
from math import nan

from detector.hand_observation import (
    Handedness,
    HandObservation,
    HandSide,
    ImageLandmark,
    LandmarkID,
    WorldLandmark,
)
from features.extractor import FeatureExtractor
from features.finger_distances import finger_distances
from fomt.runtime.gesture_matcher import RecognitionProfile, is_touching
from tracking.tracked_hand import TrackedHand, TrackingStatus


def measurements():
    points = [WorldLandmark(0, 0, 0)] * 21
    points[LandmarkID.INDEX_MCP] = WorldLandmark(0.08, 0, 0)
    for i, index in enumerate((4, 8, 12, 16, 20)):
        points[index] = WorldLandmark(0, 0, i * 0.04)
    return tuple(points)


def extract(points):
    observation = HandObservation(
        Handedness(HandSide.UNKNOWN), (ImageLandmark(0, 0, 0),) * 21, points
    )
    return FeatureExtractor().extract(
        TrackedHand(7, observation, TrackingStatus.TRACKED)
    )


class FingerDistancesTests(unittest.TestCase):
    def test_all_ten_pairs_use_depth_and_palm_width(self):
        actual = extract(measurements()).distances
        expected = {
            "TI": 0.5,
            "TM": 1,
            "TR": 1.5,
            "TP": 2,
            "IM": 0.5,
            "IR": 1,
            "IP": 1.5,
            "MR": 0.5,
            "MP": 1,
            "RP": 0.5,
        }
        self.assertEqual(actual.keys(), expected.keys())
        for pair, value in expected.items():
            self.assertAlmostEqual(actual[pair], value)

    def test_scale_rotation_translation(self):
        points = measurements()
        moved = tuple(WorldLandmark(3 * p.z + 1, 3 * p.x - 1, 3 * p.y) for p in points)
        for pair, value in finger_distances(points).items():
            self.assertAlmostEqual(finger_distances(moved)[pair], value)

    def test_missing_world_or_invalid_palm(self):
        for world in [None, (WorldLandmark(0, 0, 0),) * 21]:
            hand = extract(world)
            self.assertEqual(hand.distances, {})
            self.assertIsNone(is_touching(hand, "TI"))

    def test_invalid_tip_only_disables_its_pairs(self):
        points = list(measurements())
        points[LandmarkID.THUMB_TIP] = WorldLandmark(nan, 0, 0)
        hand = extract(tuple(points))
        self.assertEqual(len(hand.distances), 6)
        self.assertIsNone(is_touching(hand, "TI"))
        self.assertIs(is_touching(hand, "IM"), False)

    def test_simultaneous_contacts_and_reversed_pair(self):
        points = list(measurements())
        points[4] = points[8] = points[12]
        hand = extract(tuple(points))
        for pair in ("TI", "IT", "TM", "IM"):
            self.assertIs(is_touching(hand, pair), True)
        self.assertIs(is_touching(hand, "TP"), False)

    def test_ok_gesture_only_widens_thumb_index_threshold(self):
        hand = replace(extract(None), distances={"TI": 0.24, "TM": 0.24, "IM": 0.24})
        self.assertIs(is_touching(hand, "IT"), True)
        self.assertIs(is_touching(hand, "TM"), False)
        self.assertIs(is_touching(hand, "IM"), False)
        self.assertEqual(hand.distances["TI"], 0.24)
        strict = RecognitionProfile(thumb_index_threshold=0.15)
        self.assertIs(is_touching(hand, "TI", strict), False)

    def test_thumb_index_boundary(self):
        hand = extract(None)
        self.assertTrue(is_touching(replace(hand, distances={"TI": 0.25}), "TI"))
        self.assertFalse(is_touching(replace(hand, distances={"TI": 0.2501}), "TI"))

    def test_inclusive_threshold_before_rounding(self):
        hand = replace(extract(None), distances={"TI": 0.15, "IM": 0.1501})
        self.assertIs(is_touching(hand, "TI"), True)
        self.assertIs(is_touching(hand, "IM"), False)
        self.assertIs(
            is_touching(hand, "MI", RecognitionProfile(contact_threshold=0.16)), True
        )

    def test_invalid_pair_and_threshold(self):
        for pair in ("TT", "IX", "T", "TIM"):
            with self.assertRaises(ValueError):
                is_touching(extract(None), pair)
        for threshold in (-1, nan, float("inf")):
            with self.assertRaises(ValueError):
                RecognitionProfile(contact_threshold=threshold)
            with self.assertRaises(ValueError):
                RecognitionProfile(thumb_index_threshold=threshold)


def pinch_frame(pair, distance, *, shift=0, reverse=False, mirror=False):
    # Приближённые координаты меток на снимках 006 и синтетическая глубина.
    if pair == "TI":
        index, pinky = (475, 288), (540, 280)
        thumb = [(451, 328), (439, 311)]
        finger = [(439, 279), (436, 296)]
        tip = 8
    else:
        index, pinky = (444, 273), (502, 269)
        thumb = [(418, 308), (409, 287)]
        finger = [(422, 253), (411, 273)]
        tip = 12
    xy = [(0, 0)] * 21
    xy[5], xy[17] = index, pinky
    xy[3:5] = thumb
    xy[tip - 1 : tip + 1] = [(x, y - shift) for x, y in finger]
    if reverse:
        xy[tip - 1] = (xy[tip][0], xy[tip][1] + 20)
    image = tuple(
        ImageLandmark(1 - x / 640 if mirror else x / 640, y / 480, 0) for x, y in xy
    )
    world = list(measurements())
    world[tip] = WorldLandmark(0, 0, distance * 0.08)
    obs = HandObservation(Handedness(HandSide.UNKNOWN), image, tuple(world))
    return FeatureExtractor().extract(
        TrackedHand(1, obs, TrackingStatus.TRACKED), aspect_ratio=640 / 480
    )


class PinchTests(unittest.TestCase):
    def test_screenshot_gestures_keep_original_distances(self):
        for pair, distance in (("TI", 0.36), ("TM", 0.61)):
            for mirror in (True, False):
                hand = pinch_frame(pair, distance, mirror=mirror)
                self.assertAlmostEqual(hand.distances[pair], distance)
                self.assertTrue(is_touching(hand, pair))
                self.assertTrue(is_touching(hand, pair[::-1]))
                self.assertFalse(is_touching(replace(hand, pinch_geometry={}), pair))
                self.assertIsNone(is_touching(replace(hand, distances={}), pair))

    def test_nearby_tips_must_face_each_other(self):
        self.assertFalse(is_touching(pinch_frame("TM", 0.61, reverse=True), "TM"))

    def test_large_gap_or_large_depth_does_not_trigger_contact(self):
        self.assertFalse(is_touching(pinch_frame("TI", 0.36, shift=12), "TI"))
        self.assertFalse(is_touching(pinch_frame("TM", 0.70), "TM"))

    def test_invalid_pinch_parameters(self):
        for params in (
            {"pinch_max_distance": nan},
            {"pinch_max_gap": -1},
            {"pinch_min_alignment": 1.1},
        ):
            with self.assertRaises(ValueError):
                RecognitionProfile(**params)
