import unittest
from dataclasses import replace

from features.hand_features import HandFeatures, HandMotion, HandOrientation
from fomt.compiler import compile_fomt
from fomt.runtime.context_matcher import ContextMatcher

BACK = "[11000{T!I}, BACK:LEFT, -, 500ms] => EXIT"
PINCH = "[**000, *, *, 100ms] => DYNAMIC audio.volume.change(delta(@TI))"
HAND = HandFeatures(
    1,
    (1, 1, 0, 0, 0),
    {"TI": 0.8},
    HandOrientation((0, 0, -1), (-1, 0, 0)),
    (0.5, 0.5),
    HandMotion((0, 0), 40),
)


def matcher(*rules):
    text = (
        """context inactive {
    [11111,*,*,*] => ACTIVATE
}
context default {
    [01001,*,*,*] => ENTER media
}
context media {
"""
        + "\n".join(rules)
        + "\n}"
    )
    result = compile_fomt(text)
    if result.program is None:
        raise AssertionError(result.diagnostics)
    return ContextMatcher(result.program, "media")


class PriorityTests(unittest.TestCase):
    def test_specific_blocks_until_confirmed_in_either_order(self):
        for rules in ((PINCH, BACK), (BACK, PINCH)):
            m = matcher(*rules)
            for t in (0, 100, 300, 499):
                self.assertEqual(m.update(t, HAND), ())
            self.assertEqual(m.update(500, HAND)[0].operation.kind, "EXIT")
            self.assertEqual(m.update(550, HAND), ())

    def test_aborted_exit_restarts_general_timer(self):
        m = matcher(PINCH, BACK)
        pinch = replace(HAND, distances={"TI": 0.1})
        for t, hand in (
            (0, pinch),
            (90, HAND),
            (200, HAND),
            (250, pinch),
            (349, pinch),
        ):
            self.assertEqual(m.update(t, hand), ())
        self.assertEqual(m.update(350, pinch)[0].operation.kind, "DYNAMIC")

    def test_independent_actions_continue_together(self):
        m = matcher(
            "[**000,*,*,*] => DYNAMIC mouse.move()",
            "[11000{T!I},*,*,*] => HOLD mouse.button(left)",
        )
        self.assertEqual(
            {r.operation.kind for r in m.update(0, HAND)}, {"DYNAMIC", "HOLD"}
        )

    def test_distance_order_and_three_levels(self):
        m = matcher(
            "[*****,*,*,*] => DISCRETE audio.volume.set(0)",
            "[*****{TI<1},*,*,*] => DISCRETE audio.volume.set(1)",
            "[*****{IT=0.7..0.9},*,*,*] => DISCRETE audio.volume.set(2)",
        )
        for i, distance in enumerate((0.8, 0.99, 1)):
            (rule,) = m.update(i, replace(HAND, distances={"TI": distance}))
            self.assertEqual(rule.operation.arguments, (2 - i,))

    def test_signed_direction_is_more_specific_than_plane(self):
        m = matcher("[*****,*,XY,*] => EXIT", "[*****,*,+Y,*] => DYNAMIC mouse.move()")
        hand = replace(HAND, motion=HandMotion((0, 0.1), 50))
        self.assertEqual(m.update(0, hand)[0].operation.kind, "DYNAMIC")

    def test_suppression_does_not_count_as_release(self):
        m = matcher("[**000,*,*,<300ms] => DISCRETE mouse.click(left)", BACK)
        m.update(0, replace(HAND, distances={"TI": 0.1}))
        self.assertEqual(m.update(100, HAND), ())

    def test_specific_release_blocks_immediate_general_start(self):
        m = matcher("[**000,*,*,*] => DEACTIVATE", BACK.replace("500ms", "<500ms"))
        self.assertEqual(m.update(0, HAND), ())
        pinch = replace(HAND, distances={"TI": 0.1})
        (rule,) = m.update(100, pinch)
        self.assertEqual(rule.operation.kind, "EXIT")

    def test_timer_does_not_transfer_to_another_hand(self):
        m = matcher(BACK, PINCH)
        m.update(0, HAND)
        m.update(200, HAND)
        self.assertEqual(m.update(400, replace(HAND, track_id=2)), ())
        self.assertEqual(m.update(500, replace(HAND, track_id=2)), ())
