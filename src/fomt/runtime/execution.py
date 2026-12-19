"""Жизненный цикл одного запуска команды и вычисление её аргументов."""

from dataclasses import dataclass
from math import isfinite

from features.hand_features import HandFeatures, HandMotion
from fomt.compiler.model import Measurement, Rule


@dataclass(frozen=True, slots=True)
class CommandEvent:
    timestamp_ms: int
    execution_id: int
    rule_line: int
    action: str
    kind: str
    phase: str
    arguments: tuple[str | float, ...]
    motion: HandMotion | None = None


class Execution:
    def __init__(self, rule: Rule, execution_id: int):
        self.rule = rule
        self.id = execution_id
        self._previous = {}
        self._arguments = ()
        self._repeat_at = None

    def _evaluate(self, hand: HandFeatures):
        values = []
        for arg in self.rule.operation.arguments:
            if not isinstance(arg, Measurement):
                values.append(arg)
                continue
            value = hand.distances.get(arg.pair)
            if value is None:
                return None
            if arg.delta:
                value -= self._previous.get(arg.pair, value)
            scaled = value * arg.factor
            if not isfinite(scaled):
                return None
            values.append(scaled)
        self._previous = hand.distances
        return tuple(values)

    def event(
        self, now: int, phase: str, hand: HandFeatures | None = None
    ) -> CommandEvent | None:
        command = self.rule.operation
        motion = None
        if phase != "END":
            if phase == "UPDATE" and (
                command.kind == "HOLD"
                or self._repeat_at is not None
                and now < self._repeat_at
            ):
                return None
            values = self._evaluate(hand)
            if values is None:
                self._previous = {}
                return None
            self._arguments = values
            if command.repeat_ms:
                self._repeat_at = now + command.repeat_ms
            if command.kind == "DYNAMIC":
                motion = hand.motion
        return CommandEvent(
            now,
            self.id,
            self.rule.span.line,
            command.action,
            command.kind,
            phase,
            self._arguments,
            motion,
        )

    def resume(self, pause_ms: int):
        self._previous = {}
        if self._repeat_at is not None:
            self._repeat_at += pause_ms
