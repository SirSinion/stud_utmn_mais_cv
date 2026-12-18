import unittest

from detector.hand_observation import (
    Handedness,
    HandObservation,
    HandSide,
    ImageLandmark,
)
from tracking.hand_tracker import HandTracker
from tracking.tracked_hand import TrackingStatus


def observation(x, side=HandSide.UNKNOWN):
    confidence = None if side == HandSide.UNKNOWN else 0.95
    return HandObservation(
        Handedness(side, confidence),
        (ImageLandmark(x, 0.5, 0.0),) * 21,
    )


class HandTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = HandTracker()
        self.left = observation(0.3, HandSide.LEFT)
        self.right = observation(0.7, HandSide.RIGHT)

    def test_order_and_recovery_with_other_hand_present(self):
        first, second = self.tracker.update(0, [self.left, self.right])
        self.assertEqual(first.tracking_status, TrackingStatus.NEW)
        self.assertNotEqual(first.track_id, second.track_id)
        hands = self.tracker.update(33, [self.right, self.left])
        self.assertEqual([h.track_id for h in hands], [second.track_id, first.track_id])
        (only,) = self.tracker.update(66, [self.right])
        self.assertEqual(only.track_id, second.track_id)
        visible, recovered = self.tracker.update(99, [self.right, self.left])
        self.assertEqual(visible.tracking_status, TrackingStatus.TRACKED)
        self.assertEqual(recovered.track_id, first.track_id)
        self.assertEqual(recovered.tracking_status, TrackingStatus.RECOVERED)
        (hand,) = self.tracker.update(132, [self.left])
        self.assertEqual(hand.tracking_status, TrackingStatus.TRACKED)

    def test_timeout_from_first_missing_frame(self):
        for elapsed, expected in [
            (299, TrackingStatus.RECOVERED),
            (300, TrackingStatus.NEW),
        ]:
            tracker = HandTracker()
            (old,) = tracker.update(0, [self.left])
            self.assertEqual(tracker.update(10, []), [])
            tracker.update(200, [])
            (hand,) = tracker.update(10 + elapsed, [self.left])
            self.assertEqual(hand.tracking_status, expected)
            self.assertEqual(hand.track_id == old.track_id, elapsed < 300)

    def test_global_match_instead_of_greedy_assignment(self):
        a, b = self.tracker.update(0, [observation(0.2), observation(0.4)])
        near_b, near_a = self.tracker.update(33, [observation(0.28), observation(0.19)])
        self.assertEqual((near_a.track_id, near_b.track_id), (a.track_id, b.track_id))

    def test_side_is_a_hint(self):
        (old,) = self.tracker.update(0, [self.left])
        (changed,) = self.tracker.update(30, [observation(0.31, HandSide.RIGHT)])
        self.assertEqual(changed.track_id, old.track_id)

    def test_side_disambiguates_close_hands(self):
        a, b = self.tracker.update(
            0, [observation(0.48, HandSide.LEFT), observation(0.52, HandSide.RIGHT)]
        )
        right, left = self.tracker.update(
            33, [observation(0.47, HandSide.RIGHT), observation(0.53, HandSide.LEFT)]
        )
        self.assertEqual((left.track_id, right.track_id), (a.track_id, b.track_id))

    def test_no_recovery_for_incompatible_side_or_distant_position(self):
        (old,) = self.tracker.update(0, [self.left])
        self.tracker.update(20, [])
        hands = self.tracker.update(
            50, [observation(0.3, HandSide.RIGHT), observation(0.9, HandSide.LEFT)]
        )
        self.assertTrue(all(h.track_id != old.track_id for h in hands))

    def test_ambiguous_match_does_not_inherit_id(self):
        a, b = self.tracker.update(0, [observation(0.5), observation(0.5)])
        (hand,) = self.tracker.update(20, [observation(0.5)])
        self.assertNotIn(hand.track_id, [a.track_id, b.track_id])

    def test_stalled_stream_and_invalid_inputs(self):
        (first,) = self.tracker.update(20, [self.left])
        with self.assertRaises(ValueError):
            self.tracker.update(0, [])
        with self.assertRaises(ValueError):
            self.tracker.update(30, [self.left] * 3)
        (new,) = self.tracker.update(500, [self.left])
        self.assertGreater(new.track_id, first.track_id)
