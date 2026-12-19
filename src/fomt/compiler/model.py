"""Неизменяемые данные программы FOMT 0.2."""

from dataclasses import dataclass
from typing import Mapping, NamedTuple

from fomt.runtime.gesture_matcher import RecognitionProfile
from fomt.runtime.gesture_timer import TimeCondition


class SourceSpan(NamedTuple):
    source: str
    line: int
    column: int
    end_column: int


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    span: SourceSpan
    related: tuple[SourceSpan, ...] = ()
    definitions: tuple[SourceSpan, ...] = ()

    @property
    def level(self) -> str:
        return "WARNING" if self.code.startswith("W") else "ERROR"


class Predicate(NamedTuple):
    pair: str
    operator: str
    value: float = 0


# Внутри группы действует И, между группами — ИЛИ.
Conditions = frozenset[frozenset[Predicate]]


@dataclass(frozen=True)
class Fingers:
    mask: str
    conditions: Conditions = frozenset({frozenset()})


@dataclass(frozen=True)
class Gesture:
    fingers: Fingers
    orientation: tuple[str, str]
    motion: str
    time: TimeCondition


class Measurement(NamedTuple):
    pair: str
    delta: bool
    factor: float


@dataclass(frozen=True)
class Command:
    kind: str
    action: str
    arguments: tuple[str | float | Measurement, ...]
    resources: frozenset[str]
    repeat_ms: int | None = None


@dataclass(frozen=True)
class Transition:
    kind: str
    target: str | None = None


@dataclass(frozen=True)
class Rule:
    gesture: Gesture
    operation: Command | Transition
    span: SourceSpan
    definitions: tuple[SourceSpan, ...] = ()


@dataclass(frozen=True)
class Context:
    name: str
    mode: str
    timeout_ms: int | None
    rules: tuple[Rule, ...]
    span: SourceSpan
    # Индексы правил в порядке (более точное, общее).
    priorities: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class FOMTProgram:
    contexts: Mapping[str, Context]
    profile: RecognitionProfile
    version: str = "0.2"


@dataclass(frozen=True)
class CompilationResult:
    program: FOMTProgram | None
    diagnostics: tuple[Diagnostic, ...]
