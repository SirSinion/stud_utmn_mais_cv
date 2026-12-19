import unittest
from pathlib import Path

from fomt.compiler import ActionDescriptor, compile_fomt
from fomt.compiler.diagnostics import format_diagnostic
from fomt.compiler.model import Measurement, Predicate
from fomt.runtime.gesture_matcher import RecognitionProfile

EXAMPLE = (Path(__file__).parent / "fixtures/valid.fomt").read_text(encoding="utf-8")


def program(*rules, lets=""):
    return (
        lets
        + """context inactive {
    [11111, FRONT, -, 1s] => ACTIVATE
}
context default {
"""
        + "\n".join(rules)
        + "\n}\n"
    )


class CompilerTests(unittest.TestCase):
    def valid(self, text, **kwargs):
        result = compile_fomt(text, **kwargs)
        self.assertIsNotNone(result.program, result.diagnostics)
        return result.program.contexts

    def error(self, text, code, **kwargs):
        result = compile_fomt(text, "test.fomt", **kwargs)
        self.assertIsNone(result.program)
        self.assertIn(code, [d.code for d in result.diagnostics])
        return next(d for d in result.diagnostics if d.code == code)

    def test_example(self):
        contexts = self.valid(EXAMPLE)
        self.assertEqual(len(contexts), 5)
        self.assertEqual(sum(len(c.rules) for c in contexts.values()), 15)
        self.assertEqual(contexts["multimedia"].timeout_ms, 5000)
        self.assertEqual(contexts["display"].mode, "once")
        self.assertEqual(
            contexts["inactive"].rules[0].gesture.orientation, ("FRONT", "*")
        )
        media = contexts["default"].rules[2]
        self.assertEqual(media.gesture.fingers.mask, "01001")
        self.assertEqual(len(media.definitions), 2)
        pinch = contexts["multimedia"].rules[0]
        self.assertEqual(pinch.gesture, contexts["display"].rules[0].gesture)
        self.assertEqual(pinch.operation.arguments, (Measurement("TI", True, 100),))
        move, hold, _ = contexts["mouse"].rules
        self.assertEqual(move.operation.resources, {"mouse.position"})
        self.assertEqual(hold.operation.resources, {"mouse.button.left"})
        with self.assertRaises(TypeError):
            contexts["new"] = contexts["default"]

    def test_pair_precedence(self):
        rule = "[01~0*{I+T | (R!M | P!R) & IT=0.2..0.6}, *:UP, +Y, 0.5s] => DEACTIVATE # ok"
        gesture = self.valid(program(rule))["default"].rules[0].gesture
        self.assertEqual(gesture.time.minimum_ms, 500)
        self.assertEqual(gesture.orientation, ("*", "UP"))
        groups = gesture.fingers.conditions
        self.assertEqual(len(groups), 3)
        self.assertIn(frozenset({Predicate("TI", "+")}), groups)
        self.assertIn(
            frozenset(
                {
                    Predicate("MR", "!"),
                    Predicate("TI", ">=", 0.2),
                    Predicate("TI", "<=", 0.6),
                }
            ),
            groups,
        )

    def test_action_arguments(self):
        contexts = self.valid(
            program(
                "[11111, *, *, *] => DYNAMIC mouse.scroll(sensitivity=1.5)",
                "[10000, *, *, *] => REPEAT(0.25s) audio.volume.change(-5)",
                "[00000, *, *, *] => DISCRETE audio.volume.set(@IT * 100)",
            )
        )
        a, b, c = (r.operation for r in contexts["default"].rules)
        self.assertEqual(a.arguments, (1.5,))
        self.assertEqual(b.repeat_ms, 250)
        self.assertEqual(b.arguments, (-5,))
        self.assertEqual(c.arguments, (Measurement("TI", False, 100),))

    def test_registry(self):
        actions = {"demo": ActionDescriptor(("DISCRETE",), ("test",))}
        self.valid(program("[00000,*,*,*] => DISCRETE demo()"), actions=actions)

    def test_diagnostics(self):
        result = compile_fomt(program("    ?", "    UNKNOWN => DEACTIVATE"), "x")
        self.assertIsNone(result.program)
        self.assertEqual(
            [(d.code, d.span.line, d.span.column) for d in result.diagnostics],
            [("E101", 5, 5), ("E301", 6, 5)],
        )

    def test_let(self):
        self.error(program("A => DEACTIVATE", lets="let A = 11111\n"), "E403")
        self.error(program(lets="let A = [B, *, *, *]\nlet B = 11111\n"), "E301")
        self.error(program(lets="let A = 11111\nlet A = 00000\n"), "E303")
        self.error(
            program("[A,*,*,*] => DEACTIVATE", lets="let A = [00000,*,*,*]\n"), "E403"
        )

    def test_contexts(self):
        self.error("", "E701")
        self.error(program().replace("ACTIVATE", "DEACTIVATE"), "E704")
        self.error(program().replace("default", "default(once)"), "E702")
        self.error(program() + "context default {\n}", "E303")
        self.error(program() + "context child(timeout=0s) {\n}", "E402")
        self.error(program().rstrip()[:-1], "E203")
        for op, code in (
            ("EXIT", "E705"),
            ("ENTER inactive", "E706"),
            ("ENTER bad", "E304"),
            ("ACTIVATE", "E704"),
        ):
            with self.subTest(op=op):
                self.error(program("[00000,*,*,*] => " + op), code)

    def test_invalid_gestures(self):
        for gesture, code in (
            ("0000,*,*,*", "E505"),
            ("11111{T+T},*,*,*", "E502"),
            ("11111{IM=2..1},*,*,*", "E503"),
            ("11111,ANY,*,*", "E506"),
            ("11111,*,-XY,*", "E507"),
            ("11111,*,*,2s..1s", "E501"),
            ("11111,*,*,<0ms", "E501"),
            ("11111,*,*,1", "E201"),
        ):
            with self.subTest(gesture=gesture):
                self.error(program(f"[{gesture}] => DEACTIVATE"), code)

    def test_bad_arguments(self):
        for call, code in (
            ("HOLD mouse.button()", "E404"),
            ("HOLD mouse.button(up)", "E404"),
            ("HOLD mouse.button(left,right)", "E404"),
            ("HOLD mouse.move()", "E404"),
            ("DYNAMIC mouse.scroll(speed=1)", "E404"),
            ("DISCRETE audio.volume.set(delta(@TI))", "E404"),
            ("DISCRETE media.bad()", "E302"),
            ("REPEAT(0s) audio.volume_up()", "E402"),
        ):
            with self.subTest(call=call):
                self.error(program("[11111,*,*,*] => " + call), code)
        self.error(program("[11111,*,*,<1s] => HOLD mouse.button(left)"), "E405")

    def test_impossible_conditions(self):
        for cond in (
            "I+T & T!I",
            "IM<0.2 & MI>=0.2",
            "T+I & TI>0.65",
            "M+I & IM>0.15",
            "TI<0",
        ):
            with self.subTest(cond=cond):
                self.error(program(lets=f"let F = *****{{{cond}}}\n"), "E508")
        self.valid(program(lets="let F = *****{T+I & TI>0.25}\n"))
        self.valid(
            program(lets="let F = *****{M+I & IM>0.15}\n"),
            profile=RecognitionProfile(contact_threshold=0.2),
        )

    def test_equivalent_gestures_even_with_independent_resources(self):
        issue = self.error(
            program(
                "A => HOLD mouse.button(left)",
                "[**000{I+T}, FRONT:*, -, 0.5s] => DYNAMIC mouse.move()",
                lets="let A = [**000{T+I}, FRONT, -, 500ms]\n",
            ),
            "E601",
        )
        self.assertEqual(issue.span.source, "test.fomt")
        self.assertEqual(issue.related[0].line, issue.span.line - 1)

    def test_exclusive_and_overlapping_rules(self):
        for a, b in (("TI<0.2", "IT>=0.2"), ("T+I", "I!T")):
            self.valid(
                program(
                    f"[*****{{{a}}},*,*,*] => DEACTIVATE",
                    f"[*****{{{b}}},*,*,*] => DEACTIVATE",
                )
            )
        self.valid(
            program("[*****,*,CW,*] => DEACTIVATE", "[*****,*,CCW,*] => DEACTIVATE")
        )
        self.error(
            program(
                "[*****,*,+X,*] => DEACTIVATE", "[*****,*,+Y,*] => DYNAMIC mouse.move()"
            ),
            "E602",
        )
        self.error(
            program(
                "[*****,FRONT,XY,100ms] => DEACTIVATE",
                "[*****,*,+Y,200ms] => DYNAMIC mouse.move()",
            ),
            "E603",
        )

    def test_resources_and_time(self):
        click = "[**000,*,*,<500ms] => DISCRETE mouse.click(left)"
        hold = "[**000,*,*,500ms] => HOLD mouse.button(left)"
        self.valid(program(click, hold))
        self.valid(
            program(hold, click.replace("<500ms", "100ms").replace("left", "right"))
        )
        for time in ("100ms", "0ms..500ms"):
            other = click.replace("<500ms", time)
            for rules in ((other, hold), (hold, other)):
                self.assertIn(
                    "mouse.button.left", self.error(program(*rules), "E602").message
                )

    def test_release_and_immediate_start_can_share_a_frame(self):
        click = "[00000,*,*,<300ms] => DISCRETE mouse.click(left)"
        hold = "[11111,*,*,*] => HOLD mouse.button(left)"
        self.error(program(click, hold), "E603")
        self.valid(program(click, hold.replace(",*]", ",100ms]")))

    def test_unreachable_context_warns_without_blocking_program(self):
        result = compile_fomt(program() + "context unused {\n}\n")
        self.assertIsNotNone(result.program)
        self.assertEqual([d.code for d in result.diagnostics], ["W701"])

    def test_conflict_shows_both_rules_and_definitions(self):
        text = program(
            "    PINCH => DYNAMIC audio.volume.change(delta(@TI))",
            "    BACK => DEACTIVATE",
            lets="let PINCH = [**000, *, *, 100ms]\nlet BACK = [1100*{T!I}, BACK:LEFT, -, 500ms]\n",
        )
        issue = self.error(text, "E603")
        output = format_diagnostic(issue, text.splitlines())
        self.assertIn("test.fomt:8:5 E603", output)
        self.assertIn("test.fomt:7:5 Конфликтующее правило", output)
        for line in (1, 2, 7, 8):
            self.assertIn(text.splitlines()[line - 1], output)
        self.assertIn("  |     ^^^^", output)

    def test_diagnostic_marks_invalid_character_after_tab(self):
        text = program("\t?")
        issue = self.error(text, "E101")
        self.assertIn(
            "  |         ?\n  |         ^", format_diagnostic(issue, text.splitlines())
        )
