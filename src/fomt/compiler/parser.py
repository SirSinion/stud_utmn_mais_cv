"""Рекурсивный спуск для одной строки FOMT с раскрытием уже известных let."""

import re
from math import isfinite

from features.hand_features import FINGER_PAIRS
from fomt.runtime.gesture_matcher import DIRECTIONS, MOTION_PATTERNS
from fomt.runtime.gesture_timer import TimeCondition

from .lexer import NAME, NUMBER, CompileError
from .model import Fingers, Gesture, Measurement, Predicate, Rule, Transition


class Parser:
    def __init__(self, tokens, names, actions):
        self.tokens = tokens
        self.names = names
        self.actions = actions
        self.index = 0
        self.definitions = []
        self.span = tokens[0].span._replace(end_column=tokens[-1].span.column)

    @property
    def current(self):
        return self.tokens[self.index]

    def error(self, message, code="E201", token=None):
        raise CompileError(code, message, (token or self.current).span)

    def take(self, *expected):
        token = self.current
        if not token.text or expected and token.text not in expected:
            self.error("Ожидается " + (" или ".join(expected) or "значение"))
        self.index += 1
        return token.text

    def accept(self, text):
        if self.current.text != text:
            return False
        self.index += 1
        return True

    def finish(self):
        if self.current.text:
            self.error(f"Лишний текст начиная с {self.current.text!r}")

    def name(self):
        if not NAME.fullmatch(self.current.text):
            self.error("Ожидается имя")
        return self.take()

    def number(self):
        if not NUMBER.fullmatch(self.current.text) or not isfinite(
            float(self.current.text)
        ):
            self.error("Ожидается конечное число")
        return float(self.take())

    def duration(self):
        start = self.current
        self.number()
        unit = self.take("ms", "s")
        try:
            return TimeCondition.parse(start.text + unit).minimum_ms
        except ValueError:
            self.error(
                "Ожидается длительность с точностью до миллисекунд", "E401", start
            )

    def interval(self):
        start = self.current
        value = self.duration()
        if not value:
            self.error("Интервал должен быть положительным", "E402", start)
        return value

    def time(self):
        start = self.current
        if self.accept("*"):
            return TimeCondition()
        try:
            if self.accept("<"):
                return TimeCondition(0, self.duration(), False)
            lower = self.duration()
            return TimeCondition(lower, self.duration() if self.accept("..") else None)
        except ValueError as exc:
            self.error(str(exc), "E501", start)

    def pair(self, contact=False):
        token = self.current
        pair = self.take()
        if contact:
            self.take("+", "!")
        if contact or len(pair) == 1:
            pair += self.take()
        if pair in FINGER_PAIRS:
            return pair
        if pair[::-1] in FINGER_PAIRS:
            return pair[::-1]
        self.error("Нужна пара разных пальцев TIMRP", "E502", token)

    def atom(self):
        if self.accept("("):
            result = self.expression()
            self.take(")")
            return result
        op = self.tokens[self.index + 1].text if self.current.text else ""
        if op in ("+", "!"):
            pair = self.pair(contact=True)
            predicates = [Predicate(pair, op)]
        else:
            pair = self.pair()
            op = self.take("<", ">", "<=", ">=", "=")
            low = self.number()
            if op == "=":
                self.take("..")
                high = self.number()
                if low > high:
                    self.error("Границы расстояния перепутаны", "E503")
                predicates = [Predicate(pair, ">=", low), Predicate(pair, "<=", high)]
            else:
                predicates = [Predicate(pair, op, low)]
        return frozenset({frozenset(predicates)})

    def expression(self):
        # Сохраняем группы И в дизъюнктивной нормальной форме.
        groups = frozenset()
        while True:
            term = self.atom()
            while self.accept("&"):
                other = self.atom()
                if len(term) * len(other) > 256:
                    self.error("Слишком много сочетаний условий F", "E504")
                term = frozenset(a | b for a in term for b in other)
            groups |= term
            if len(groups) > 256:
                self.error("Слишком много сочетаний условий F", "E504")
            if not self.accept("|"):
                return groups

    def reference(self, expected):
        token = self.current
        name = self.name()
        if name not in self.names:
            self.error(f"Имя {name} ещё не объявлено", "E301", token)
        value, spans = self.names[name]
        if not isinstance(value, expected):
            self.error(
                f"{name} нельзя использовать как {expected.__name__}", "E403", token
            )
        self.definitions.extend(spans)
        return value

    def fingers(self):
        start = self.current
        mask = ""
        while re.fullmatch("[01~*]+", self.current.text):
            mask += self.take()
        if len(mask) != 5:
            self.error("В маске нужны пять символов 0, 1, ~ или *", "E505", start)
        if not self.accept("{"):
            return Fingers(mask)
        conditions = self.expression()
        self.take("}")
        return Fingers(mask, conditions)

    def direction(self):
        if self.current.text != "*" and self.current.text not in DIRECTIONS:
            self.error("Неизвестное направление O", "E506")
        return self.take()

    def gesture(self):
        self.take("[")
        fingers = (
            self.reference(Fingers)
            if NAME.fullmatch(self.current.text)
            else self.fingers()
        )
        self.take(",")
        palm = self.direction()
        hand = self.direction() if self.accept(":") else "*"
        self.take(",")
        token = self.current
        motion = self.take()
        if motion in ("+", "-") and self.current.text != ",":
            motion += self.take()
        if motion not in MOTION_PATTERNS:
            self.error(f"Неизвестное движение {motion}", "E507", token)
        self.take(",")
        time = self.time()
        self.take("]")
        return Gesture(fingers, (palm, hand), motion, time)

    def argument(self):
        key = None
        if self.current.text and self.tokens[self.index + 1].text == "=":
            key = self.name()
            self.take("=")
        if self.current.text == "@" or (
            self.current.text == "delta" and self.tokens[self.index + 1].text == "("
        ):
            delta = self.accept("delta")
            if delta:
                self.take("(")
            self.take("@")
            pair = self.pair()
            if delta:
                self.take(")")
            value = Measurement(pair, delta, self.number() if self.accept("*") else 1)
        elif NAME.fullmatch(self.current.text):
            value = self.name()
        else:
            value = -self.number() if self.accept("-") else self.number()
        return key, value

    def operation(self):
        kind = self.take(
            "ACTIVATE",
            "DEACTIVATE",
            "EXIT",
            "ENTER",
            "DISCRETE",
            "DYNAMIC",
            "HOLD",
            "REPEAT",
        )
        if kind in ("ACTIVATE", "DEACTIVATE", "EXIT", "ENTER"):
            return Transition(kind, self.name() if kind == "ENTER" else None)
        repeat = None
        if kind == "REPEAT":
            self.take("(")
            repeat = self.interval()
            self.take(")")
        token = self.current
        name = self.name()
        while self.accept("."):
            name += "." + self.name()
        self.take("(")
        arguments = []
        if not self.accept(")"):
            arguments.append(self.argument())
            while self.accept(","):
                arguments.append(self.argument())
            self.take(")")
        if name not in self.actions:
            self.error(f"Неизвестное действие {name}", "E302", token)
        try:
            return self.actions[name].bind(name, kind, arguments, repeat)
        except ValueError as exc:
            self.error(str(exc), "E404", token)

    def rule(self):
        gesture = (
            self.gesture() if self.current.text == "[" else self.reference(Gesture)
        )
        self.take("=>")
        operation = self.operation()
        self.finish()
        if gesture.time.maximum_ms is not None and operation.kind in (
            "DYNAMIC",
            "HOLD",
            "REPEAT",
        ):
            self.error(
                "Верхняя граница T допустима только для DISCRETE и переходов",
                "E405",
                self.tokens[0],
            )
        return Rule(gesture, operation, self.span, tuple(self.definitions))

    def context(self):
        self.take("context")
        name = self.name()
        mode, timeout = "persistent", None
        if self.accept("("):
            mode = self.take("persistent", "once", "timeout")
            if mode == "timeout":
                self.take("=")
                timeout = self.interval()
            self.take(")")
        self.take("{")
        self.finish()
        return name, mode, timeout
