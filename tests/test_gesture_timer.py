import unittest
from dataclasses import replace

from features.hand_features import HandFeatures, HandMotion, HandOrientation
from fomt.runtime.gesture_timer import GestureTimer, TimeCondition
from framer.gesture_duration import GestureDurations


class GestureTimerTests(unittest.TestCase):
    def test_units(self):
        for value in ("500ms", "0.5s", "0.500s"):
            self.assertEqual(TimeCondition.parse(value), TimeCondition(500))
        self.assertEqual(TimeCondition.parse("1s"), TimeCondition(1000))
        self.assertEqual(TimeCondition.parse("0.001s..1s"), TimeCondition(1, 1000))

    def test_bad_conditions(self):
        for value in ("", "1", "5m", "-10ms", "<0ms", "2s..1s", "0.0001s", "200ms.."):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TimeCondition.parse(value)

    def test_once_per_match(self):
        timer = GestureTimer(TimeCondition.parse("*"))
        self.assertTrue(timer.update(0, True))
        self.assertFalse(timer.update(50, True))
        self.assertFalse(timer.update(100, False))
        self.assertTrue(timer.update(150, True))

    def test_delay_requires_continuous_match(self):
        timer = GestureTimer(TimeCondition.parse("200ms"))
        self.assertFalse(timer.update(0, True))
        self.assertFalse(timer.update(200, False))
        self.assertFalse(timer.update(210, True))
        self.assertFalse(timer.update(409, True))
        self.assertTrue(timer.update(410, True))
        self.assertFalse(timer.update(500, True))
        self.assertEqual(timer.elapsed_ms, 290)

    def test_release_bounds(self):
        for pattern, t, expected in (
            ("<300ms", 299, True),
            ("<300ms", 300, False),
            ("200ms..500ms", 199, False),
            ("200ms..500ms", 200, True),
            ("200ms..500ms", 500, True),
            ("200ms..500ms", 501, False),
        ):
            with self.subTest(pattern=pattern, t=t):
                timer = GestureTimer(TimeCondition.parse(pattern))
                self.assertFalse(timer.update(0, True))
                self.assertFalse(timer.update(t - 1, True))
                self.assertEqual(timer.update(t, False), expected)
                self.assertFalse(timer.update(t + 1, False))

    def test_missing_is_not_release(self):
        timer = GestureTimer(TimeCondition.parse("<300ms"))
        timer.update(10, True)
        self.assertFalse(timer.update(20, None))
        self.assertFalse(timer.update(50, False))
        self.assertFalse(timer.running)

    def test_pause_resume_and_timeout(self):
        timer = GestureTimer(TimeCondition.parse("200ms"))
        timer.update(0, True)
        timer.update(100, True)
        timer.update(130, None)
        self.assertFalse(timer.update(400, True))
        self.assertEqual(timer.elapsed_ms, 100)
        self.assertTrue(timer.update(500, True))
        timer.update(520, None)
        self.assertFalse(timer.update(550, True))
        timer.update(600, None)
        timer.update(800, None)
        self.assertFalse(timer.update(900, True))
        self.assertEqual(timer.elapsed_ms, 0)

    def test_time_cannot_go_back(self):
        timer = GestureTimer(TimeCondition())
        timer.update(30, True)
        with self.assertRaises(ValueError):
            timer.update(20, True)


class PreviewDurationTests(unittest.TestCase):
    def setUp(self):
        self.hand = HandFeatures(
            1,
            (1,) * 5,
            {"TI": 0.7},
            HandOrientation((0, 0, 1), (0, 1, 0)),
            (0.5, 0.5),
            HandMotion((0, 0), 50),
        )
        self.durations = GestureDurations()

    def test_discrete_changes_restart_timer(self):
        hand = self.hand
        self.durations.update(0, [hand])
        self.assertEqual(
            self.durations.update(40, [replace(hand, distances={"TI": 0.6})]), {1: 40}
        )
        for i, change in enumerate(
            (
                dict(distances={"TI": 0.1}),
                dict(fingers=(0,) * 5),
                dict(orientation=HandOrientation((0, 0, -1), (0, 1, 0))),
                dict(motion=HandMotion((0.1, 0), 50)),
            ),
            1,
        ):
            hand = replace(hand, **change)
            self.assertEqual(self.durations.update(100 * i, [hand]), {1: 0})

    def test_independent_hands_and_unknown_movement(self):
        a, b = self.hand, replace(self.hand, track_id=2)
        update = self.durations.update
        update(0, [a])
        self.assertEqual(update(50, [b, a]), {1: 50, 2: 0})
        self.assertEqual(update(100, [b]), {2: 50})
        self.assertEqual(update(150, [replace(a, motion=None), b]), {2: 100})
        self.assertEqual(update(200, [a, b]), {1: 50, 2: 150})
        update(250, [])
        update(550, [])
        self.assertEqual(update(600, [a]), {1: 0})
