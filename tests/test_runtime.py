import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from features.hand_features import HandFeatures, HandMotion, HandOrientation
from fomt.compiler import compile_fomt
from fomt.runtime.machine import Runtime
from framer.runtime_session import RuntimeSession

FRONT = HandOrientation((0, 0, 1), (0, 1, 0))
STILL = HandMotion((0, 0), 50)
MOVE = HandMotion((0.04, 0), 50)


def hand(mask="11111", track=1, ti=0.5, motion=STILL):
    return HandFeatures(
        track, tuple(map(int, mask)), {"TI": ti, "IM": 0.6}, FRONT, (0.5, 0.5), motion
    )


def machine(rules, extra=""):
    text = (
        """context inactive {
    [11111,*,*,*] => ACTIVATE
}
context default {
"""
        + rules
        + "\n}\n"
        + extra
    )
    result = compile_fomt(text)
    if result.program is None:
        raise AssertionError(result.diagnostics)
    runtime = Runtime(result.program)
    runtime.update(0, [hand()])
    return runtime


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "fixtures/valid.fomt"
        self.runtime = Runtime(compile_fomt(path.read_text()).program)

    def test_activation_tie_and_ownership(self):
        r = self.runtime
        a, b = hand(), hand(track=2)
        for t in range(0, 1100, 100):
            r.update(t, [a, b])
        self.assertEqual(r.state, "INACTIVE")
        r.update(1100, [a, hand("00000", 2)])
        r.update(1200, [a, b])
        r.update(2200, [a, b])
        self.assertIsNone(r.track_id)
        r.update(2250, [hand("00000"), hand("00000", 2)])
        r.update(2300, [b])
        r.update(3300, [a, b])
        self.assertEqual(r.track_id, 2)
        r.update(3350, [a])
        self.assertEqual(r.state, "SUSPENDED")
        r.update(3650, [a])
        self.assertEqual(r.state, "INACTIVE")
        self.assertIsNone(r.track_id)

    def test_activation_times_are_not_combined(self):
        r = self.runtime
        r.update(0, [hand()])
        r.update(500, [hand(track=2)])
        r.update(1000, [hand(track=2)])
        self.assertIsNone(r.track_id)
        r.update(1500, [hand(track=2)])
        self.assertEqual(r.track_id, 2)

    def test_mouse_drag_recovery_and_release(self):
        r = self.runtime
        r.update(0, [hand()])
        r.update(1000, [hand()])
        r.update(1010, [hand("10001")])
        r.update(1510, [hand("10001")])
        self.assertEqual(r.context, "mouse")
        drag = hand("00000", ti=0.1, motion=MOVE)
        r.update(1550, [drag])
        (move,) = r.update(1600, [drag])
        update, button = r.update(1650, [drag])
        self.assertEqual((move.action, move.phase), ("mouse.move", "START"))
        self.assertEqual(update.execution_id, move.execution_id)
        self.assertEqual(update.motion, MOVE)
        self.assertEqual((button.arguments, button.phase), (("left",), "START"))
        self.assertEqual(r.update(1700, []), ())
        events = r.update(1900, [drag])
        self.assertFalse(any(e.action == "mouse.button" for e in events))
        (release,) = r.update(1950, [hand("00000", ti=0.7)])
        self.assertEqual(
            (release.execution_id, release.phase), (button.execution_id, "END")
        )
        self.assertEqual(r.stop(2000), ())

    def test_deactivate_and_no_takeover(self):
        r = machine("[00000,*,*,*] => DEACTIVATE")
        r.update(10, [hand("00000", 2), hand("11111")])
        self.assertEqual(r.track_id, 1)
        r.update(20, [hand("00000"), hand(track=2)])
        self.assertEqual((r.state, r.context), ("INACTIVE", "inactive"))

    def test_timeout_and_shutdown_release_once(self):
        for reason in ("timeout", "stop", "stall"):
            r = machine("[00000,*,*,*] => HOLD mouse.button(left)")
            (start,) = r.update(10, [hand("00000")])
            if reason == "timeout":
                r.update(30, [])
                self.assertEqual(r.tick(329), ())
                events = r.update(330, [hand("00000")])
            elif reason == "stop":
                events = r.stop(20)
            else:
                self.assertEqual(r.tick(309), ())
                events = r.tick(310)
            (end,) = events
            self.assertEqual(
                (end.phase, end.execution_id, end.arguments),
                ("END", start.execution_id, ("left",)),
            )
            self.assertEqual(r.stop(400), ())
            self.assertEqual(r.state, "INACTIVE")

    def test_dynamic_delta_resets_on_missing_data_and_recovery(self):
        r = machine("[**000,*,*,*] => DYNAMIC audio.volume.change(delta(@TI) * 100)")
        h = hand("00000", ti=0.2)
        self.assertEqual(r.update(10, [h])[0].arguments, (0,))
        self.assertAlmostEqual(
            r.update(20, [hand("00000", ti=0.25)])[0].arguments[0], 5
        )
        self.assertEqual(r.update(30, [replace(h, distances={})]), ())
        self.assertEqual(r.update(40, [h])[0].arguments, (0,))
        r.update(50, [])
        (update,) = r.update(200, [hand("00000", ti=0.8, motion=MOVE)])
        self.assertEqual(update.arguments, (0,))
        self.assertIsNone(update.motion)
        self.assertEqual(r.update(210, [hand()])[0].phase, "END")
        self.assertEqual(r.update(220, [h])[0].arguments, (0,))

    def test_repeat_without_catch_up(self):
        r = machine("[00000,*,*,*] => REPEAT(100ms) audio.volume_up()")
        h = hand("00000")
        self.assertEqual(r.update(10, [h])[0].phase, "START")
        r.update(50, [])
        self.assertEqual(r.update(250, [h]), ())
        self.assertEqual(r.update(309, [h]), ())
        self.assertEqual(r.update(310, [h])[0].phase, "UPDATE")
        self.assertEqual(len(r.update(550, [h])), 1)
        self.assertEqual(r.update(551, [h]), ())

    def test_nested_transition_requires_release(self):
        r = machine(
            "[00000,*,*,*] => ENTER a",
            """context a {
[00000,*,*,*] => ENTER b
}
context b {
[00000,*,*,*] => EXIT
}""",
        )
        for t, mask, context in (
            (10, "00000", "a"),
            (20, "00000", "a"),
            (30, "11111", "a"),
            (40, "00000", "b"),
            (50, "11111", "b"),
            (60, "00000", "a"),
        ):
            r.update(t, [hand(mask)])
            self.assertEqual(r.context, context)

    def test_once_parallel_actions(self):
        r = machine(
            "[01001,*,*,*] => ENTER a",
            """context a(once) {
[**000,*,*,*] => DYNAMIC mouse.move()
[**000{T+I},*,*,*] => HOLD mouse.button(left)
}""",
        )
        r.update(10, [hand("01001")])
        r.update(20, [hand()])
        self.assertEqual(r.context, "a")
        self.assertEqual(len(r.update(30, [hand("00000", ti=0.1)])), 2)
        r.update(40, [hand("00000", ti=0.8)])
        self.assertEqual(r.context, "a")
        r.update(50, [hand()])
        self.assertEqual(r.context, "default")

    def test_once_discrete(self):
        r = machine(
            "[01001,*,*,*] => ENTER a",
            """context a(once) {
[00000,*,*,*] => DISCRETE media.next()
}""",
        )
        r.update(10, [hand("01001")])
        events = r.update(20, [hand("00000")])
        self.assertEqual([e.phase for e in events], ["START", "END"])
        self.assertEqual(r.context, "default")

    def test_idle_timeout_resets_after_hold_and_excludes_pause(self):
        r = machine(
            "[01001,*,*,*] => ENTER a",
            """context a(timeout=100ms) {
[00000,*,*,*] => HOLD mouse.button(left)
}""",
        )
        r.update(10, [hand("01001")])
        r.update(20, [hand("00000")])
        r.update(150, [hand("00000")])
        r.update(160, [hand()])
        r.update(180, [])
        r.update(330, [hand()])
        r.update(409, [hand()])
        self.assertEqual(r.context, "a")
        r.update(410, [hand()])
        self.assertEqual(r.context, "default")

    def test_exit_ends_active_command(self):
        r = machine(
            "[01001,*,*,*] => ENTER a",
            """context a {
[00000,*,*,*] => HOLD mouse.button(left)
[11111,*,*,*] => EXIT
}""",
        )
        r.update(10, [hand("01001")])
        r.update(20, [hand("00000")])
        self.assertEqual(r.update(30, [hand()])[0].phase, "END")
        self.assertEqual(r.context, "default")

    def test_invalid_frame(self):
        self.runtime.update(10, [])
        with self.assertRaises(ValueError):
            self.runtime.update(9, [])
        with self.assertRaises(ValueError):
            self.runtime.update(20, [hand(), hand()])

    def test_camera_session_status(self):
        session = RuntimeSession(Path(__file__).parent / "fixtures/valid.fomt")
        with patch("builtins.print"):
            for t in range(0, 1001, 100):
                session.update(t, [hand()])
            for t in range(1100, 1601, 100):
                session.update(t, [hand("01001")])
            session.update(1700, [hand("00000")])
            status, event = session.update(1800, [hand("00000")])
            self.assertIn("ACTIVE  multimedia  #1", status)
            self.assertIn("START audio.volume.change", event)

    def test_wait_for_first_distance(self):
        r = machine("[**000,*,*,*] => DYNAMIC audio.volume.change(delta(@TI))")
        pinch = hand("00000")
        self.assertEqual(r.update(10, [replace(pinch, distances={})]), ())
        (start,) = r.update(20, [pinch])
        self.assertEqual((start.phase, start.arguments), ("START", (0,)))

    def test_deactivation_requires_release_before_reactivation(self):
        r = machine("[11111,*,*,*] => DEACTIVATE")
        r.update(10, [hand()])
        self.assertEqual(r.state, "ACTIVE")
        r.update(20, [hand("00000")])
        r.update(30, [hand()])
        r.update(40, [hand()])
        self.assertEqual(r.state, "INACTIVE")
        r.update(50, [hand("00000")])
        r.update(60, [hand()])
        self.assertEqual(r.state, "ACTIVE")

    def test_hold_survives_pause_until_observed_release(self):
        r = machine("[00000,*,*,*] => HOLD mouse.button(left)")
        (start,) = r.update(10, [hand("00000")])
        r.update(20, [])
        (end,) = r.update(210, [hand()])
        self.assertEqual((end.phase, end.execution_id), ("END", start.execution_id))

    def test_short_gesture_not_confirmed_on_loss(self):
        r = machine("[00000,*,*,<300ms] => DISCRETE mouse.click(left)")
        r.update(10, [hand("00000")])
        self.assertEqual(r.update(20, []), ())
        self.assertEqual(r.update(50, [hand()]), ())
        r.update(60, [hand("00000")])
        self.assertEqual([e.phase for e in r.update(90, [hand()])], ["START", "END"])
