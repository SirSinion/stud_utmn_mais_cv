import subprocess
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import Mock, call, patch

from features.hand_features import HandMotion
from fomt.executor import CommandExecutor
from fomt.executor.linux import LinuxDesktop
from fomt.runtime.execution import CommandEvent
from framer.runtime_session import RuntimeSession
from settings import DEFAULTS
from test_runtime import hand, machine

FIXTURE = Path(__file__).parent / "fixtures/valid.fomt"


def event(name, kind="DISCRETE", args=(), key=1):
    return CommandEvent(50, key, 10, name, kind, "START", args)


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.desktop = Mock(size=(1000, 500))
        self.executor = CommandExecutor(self.desktop, cursor_sensitivity=1.0)
        self.send = self.executor.execute

    def test_drag_and_drop(self):
        move = event("mouse.move", "DYNAMIC")
        press = event("mouse.button", "HOLD", ("left",), 2)
        self.send(move)
        self.send(press)
        self.send(press)
        self.send(replace(move, phase="UPDATE", motion=HandMotion((0.1, 0.1), 50)))
        self.send(replace(move, phase="END"))
        self.send(replace(press, phase="END", arguments=()))
        self.send(replace(press, phase="END"))
        self.assertEqual(
            self.desktop.method_calls,
            [
                call.button("left", True),
                call.move(100, -50),
                call.button("left", False),
            ],
        )

    def test_click_once_and_repeat(self):
        click = event("mouse.click", args=("right",))
        self.send(click)
        self.send(replace(click, phase="END"))
        self.assertEqual(
            self.desktop.button.call_args_list,
            [call("right", True), call("right", False)],
        )
        repeat = event("audio.volume_up", "REPEAT", key=2)
        for phase in ("START", "UPDATE", "END", "UPDATE"):
            self.send(replace(repeat, phase=phase))
        self.assertEqual(
            self.desktop.volume.call_args_list, [call(5, relative=True)] * 2
        )

    def test_release_failure_does_not_forget_button(self):
        h = event("mouse.button", "HOLD", ("left",))
        self.send(h)
        self.desktop.button.side_effect = [OSError("sway"), None]
        with self.assertRaises(OSError):
            self.send(replace(h, phase="END"))
        self.executor.retry_releases()
        self.executor.close()
        self.assertEqual(
            self.desktop.button.call_args_list,
            [call("left", True), call("left", False), call("left", False)],
        )

    def test_press_timeout_is_followed_by_release(self):
        self.desktop.button.side_effect = [OSError("timeout"), None]
        with self.assertRaises(OSError):
            self.send(event("mouse.button", "HOLD", ("left",)))
        self.assertEqual(
            self.desktop.button.call_args_list,
            [call("left", True), call("left", False)],
        )

    def test_close_releases_all_even_after_error(self):
        self.send(event("mouse.button", "HOLD", ("left",)))
        self.send(event("mouse.button", "HOLD", ("right",), 2))
        self.desktop.button.side_effect = [OSError("sway"), None, None]
        with self.assertRaises(OSError):
            self.executor.close()
        self.desktop.button.assert_has_calls(
            [call("left", False), call("right", False)], any_order=True
        )
        self.executor.close()
        self.assertEqual(self.desktop.button.call_count, 5)

    def test_scroll_accumulates_and_resets(self):
        scroll = event("mouse.scroll", "DYNAMIC", (1.5,))
        self.send(scroll)
        update = replace(scroll, phase="UPDATE", motion=HandMotion((0, 0.01), 50))
        self.send(update)
        self.desktop.scroll.assert_not_called()
        self.send(update)
        self.send(replace(update, motion=None))
        self.send(replace(update, motion=HandMotion((0, -0.1), 50)))
        self.assertEqual(self.desktop.scroll.call_args_list, [call(1), call(-3)])

    def test_levels(self):
        self.send(event("audio.volume.set", args=(120,)))
        self.send(event("audio.volume.set", args=(-5,), key=2))
        change = event("audio.volume.change", "DYNAMIC", (0,), 3)
        self.send(change)
        self.send(replace(change, phase="UPDATE", arguments=(-0.25,)))
        self.send(replace(change, phase="END", arguments=(-0.25,)))
        self.assertEqual(
            self.desktop.volume.call_args_list,
            [
                call(100, relative=False),
                call(0, relative=False),
                call(-0.25, relative=True),
            ],
        )
        brightness = event("screen.brightness.change", "DYNAMIC", (0,), 4)
        self.send(brightness)
        for delta in (0.3, 0.3, 0.4, -1):
            self.send(replace(brightness, phase="UPDATE", arguments=(delta,)))
        self.assertEqual(self.desktop.brightness.call_args_list, [call(1), call(-1)])

    def test_media(self):
        for i, name in enumerate(("media.next", "media.previous", "media.play_pause")):
            self.send(event(name, key=i))
            self.desktop.media.assert_called_with(name)


@patch("fomt.executor.linux._run")
class AdapterTests(unittest.TestCase):
    def test_sway(self, run):
        desktop = LinuxDesktop()
        run.return_value = '[{"active":true,"rect":{"width":1920,"height":1080}}]'
        self.assertEqual(desktop.size, (1920, 1080))
        desktop.move(5, -7)
        desktop.button("middle", True)
        desktop.button("middle", False)
        desktop.scroll(-2)
        self.assertEqual(
            run.call_args_list[1:],
            [
                call("swaymsg", "-q", "seat - cursor move 5 -7"),
                call("swaymsg", "-q", "seat - cursor press button2"),
                call("swaymsg", "-q", "seat - cursor release button2"),
                call(
                    "swaymsg",
                    "-q",
                    "seat - cursor press button5; seat - cursor press button5",
                ),
            ],
        )

    def test_levels(self, run):
        desktop = LinuxDesktop()
        desktop.volume(-3.5, relative=True)
        desktop.volume(50, relative=False)
        desktop.volume(2, relative=True)
        desktop.brightness(5)
        desktop.brightness(-3)
        self.assertEqual(
            [c.args[-1] for c in run.call_args_list],
            ["3.5000%-", "50.0000%", "2.0000%+", "+5%", "3%-"],
        )

    def test_mpris_chooses_playing(self, run):
        run.side_effect = [
            "org.mpris.MediaPlayer2.a 1\norg.mpris.MediaPlayer2.b 2",
            's "Paused"',
            's "Playing"',
            "",
        ]
        LinuxDesktop().media("media.next")
        run.assert_called_with(
            "busctl",
            "--user",
            "call",
            "org.mpris.MediaPlayer2.b",
            "/org/mpris/MediaPlayer2",
            "org.mpris.MediaPlayer2.Player",
            "Next",
        )

    def test_no_player(self, run):
        run.return_value = ""
        with self.assertRaises(OSError):
            LinuxDesktop().media("media.previous")


@patch("builtins.print")
class IntegrationTests(unittest.TestCase):
    @patch("fomt.executor.linux._run")
    def test_preview_and_live(self, run, _):
        for live in (False, True):
            session = RuntimeSession(FIXTURE, execute=live)
            session.runtime = machine("[00000,*,*,*] => HOLD mouse.button(left)")
            status, _ = session.update(50, [hand("00000")])
            self.assertIn("LIVE" if live else "PREVIEW", status)
            session.update(100, [])
            session.update(400, [])
            if not live:
                run.assert_not_called()
        self.assertEqual(
            run.call_args_list,
            [
                call("swaymsg", "-q", "seat - cursor press button1"),
                call("swaymsg", "-q", "seat - cursor release button1"),
            ],
        )

    @patch(
        "fomt.executor.linux.subprocess.run",
        side_effect=subprocess.TimeoutExpired("wpctl", 0.2),
    )
    def test_os_error_visible_and_session_survives(self, run, _):
        session = RuntimeSession(FIXTURE, execute=True)
        session.runtime = machine(
            "[00000,*,*,*] => DYNAMIC audio.volume.change(delta(@TI)*100)"
        )
        session.update(50, [hand("00000", ti=0.2)])
        status, error = session.update(100, [hand("00000", ti=0.25)])
        self.assertIn("ERROR audio.volume.change", error)
        self.assertIn("ACTIVE", status)
        session.update(150, [hand("00000", ti=0.3)])
        self.assertEqual(run.call_count, 1)

    @patch("fomt.executor.linux._run")
    def test_compiled_pinch_to_volume(self, run, _):
        session = RuntimeSession(FIXTURE, execute=True)
        for t in range(0, 1001, 100):
            session.update(t, [hand()])
        for t in range(1100, 1601, 100):
            session.update(t, [hand("01001")])
        for t, ti in ((1700, 0.2), (1800, 0.2), (1850, 0.25)):
            session.update(t, [hand("00000", ti=ti)])
        session.update(1900, [hand()])
        run.assert_called_once_with(
            "wpctl", "set-volume", "--limit", "1.0", "@DEFAULT_AUDIO_SINK@", "5.0000%+"
        )

    @patch("fomt.executor.linux._run")
    def test_session_exception_releases_held_mouse(self, run, _):
        with self.assertRaises(RuntimeError):
            with RuntimeSession(FIXTURE, execute=True) as session:
                session.runtime = machine("[00000,*,*,*] => HOLD mouse.button(left)")
                session.update(10, [hand("00000")])
                raise RuntimeError("camera")
        self.assertEqual(
            run.call_args_list,
            [
                call("swaymsg", "-q", "seat - cursor press button1"),
                call("swaymsg", "-q", "seat - cursor release button1"),
            ],
        )

    @patch("fomt.executor.linux._run")
    def test_drag_moves_between_button_press_and_release(self, run, _):
        run.return_value = '[{"active":true,"rect":{"width":1000,"height":500}}]'
        session = RuntimeSession(
            FIXTURE, execute=True, settings=replace(DEFAULTS, cursor_sensitivity=2.0)
        )
        session.runtime = machine(
            "[*1000,*,XY,50ms] => DYNAMIC mouse.move()\n"
            "[**000{T+I},*,*,100ms] => HOLD mouse.button(left)"
        )
        pinch = hand("11000", ti=0.1, motion=HandMotion((0.02, 0), 50))
        for t in (10, 60, 110, 160):
            session.update(t, [pinch])
        self.assertCountEqual(
            session.runtime.active_actions, ["mouse.move", "mouse.button"]
        )
        session.update(210, [replace(pinch, fingers=(1, 0.5, 0, 0, 0))])
        self.assertEqual(session.runtime.active_actions, ("mouse.button",))
        session.update(260, [hand("00000", ti=0.8)])
        self.assertEqual(
            [c.args[-1] for c in run.call_args_list[-3:]],
            [
                "seat - cursor press button1",
                "seat - cursor move 40 0",
                "seat - cursor release button1",
            ],
        )
