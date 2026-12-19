import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from features.extractor import FeatureExtractor
from features.hand_features import HandMotion
from fomt.runtime.gesture_matcher import motion_labels
from framer.gesture_duration import GestureDurations
from framer.runtime_session import RuntimeSession
from settings import Settings
from test_hand_motion import hand as tracked
from test_runtime import hand


CONFIG = """window_ms = 80
motion_speed = 0.6
scale_speed = 3.0
angular_speed = 2.5
cursor_sensitivity = 1.5
"""


class SettingsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "config.toml"
        self.path.write_text(CONFIG)

    def test_bad_settings(self):
        for old, new in (
            ("80", "0"),
            ("80", "2.5"),
            ("0.6", "-0.1"),
            ("3.0", "inf"),
            ("2.5", "false"),
            ("1.5", "nan"),
            ("motion_speed", "typo"),
            ("window_ms = 80", ""),
            ("1.5", "["),
        ):
            with self.subTest(value=new):
                self.path.write_text(CONFIG.replace(old, new))
                with self.assertRaisesRegex(ValueError, "config.toml"):
                    Settings.load(self.path)

    def test_window(self):
        extractor = FeatureExtractor(window_ms=Settings.load(self.path).window_ms)
        extractor.extract_frame(0, [tracked()])
        extractor.extract_frame(33, [tracked(x=0.53)])
        (features,) = extractor.extract_frame(66, [tracked()])
        self.assertAlmostEqual(features.motion.rates.x, 0)
        self.assertAlmostEqual(features.motion.displacement[0], -0.03)

    @patch("builtins.print")
    @patch("fomt.executor.linux._run")
    def test_runtime_preview_and_cursor(self, run, _):
        run.return_value = '[{"active":true,"rect":{"width":1000,"height":500}}]'
        rules = self.path.with_suffix(".fomt")
        rules.write_text("""context inactive {
[11111,*,*,*] => ACTIVATE
}
context default {
[00000,*,XY,*] => DYNAMIC mouse.move()
}
""")
        session = RuntimeSession(rules, execute=True, settings=Settings.load(self.path))
        profile = session.runtime.program.profile
        durations = GestureDurations(profile=session.profile)
        slow = hand("00000", motion=HandMotion((0.02, 0), 50, 0.1, 0.1))
        self.assertEqual(motion_labels(slow.motion, profile), ("-",))
        durations.update(0, [hand("00000")])
        self.assertEqual(durations.update(50, [slow]), {1: 50})
        session.update(0, [hand()])
        session.update(50, [slow])
        self.assertFalse(session.runtime.active_actions)
        fast = hand("00000", motion=HandMotion((0.04, 0.02), 50))
        session.update(100, [fast])
        session.update(150, [fast])
        run.assert_called_with("swaymsg", "-q", "seat - cursor move 60 -15")
