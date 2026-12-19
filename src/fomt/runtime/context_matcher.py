"""Совпадения и подтверждения правил одного контекста для одной руки."""

from graphlib import TopologicalSorter
from operator import ge, gt, le, lt

from features.hand_features import HandFeatures
from fomt.compiler.model import FOMTProgram, Gesture, Rule

from .gesture_matcher import (
    finger_mask,
    is_touching,
    matches_motion,
    matches_orientation,
)
from .gesture_timer import GestureTimer


_COMPARE = {"<": lt, "<=": le, ">": gt, ">=": ge}


def _test(predicate, hand, profile):
    pair, operator, value = predicate
    if operator in ("+", "!"):
        return is_touching(hand, pair, profile) == (operator == "+")
    distance = hand.distances.get(pair)
    return distance is not None and _COMPARE[operator](distance, value)


def _matches(gesture, hand, mask, profile):
    return (
        all(
            expected == "*" or expected == actual
            for expected, actual in zip(gesture.fingers.mask, mask)
        )
        and matches_orientation(hand.orientation, ":".join(gesture.orientation))
        and matches_motion(hand.motion, gesture.motion, profile)
        and any(
            all(_test(p, hand, profile) for p in group)
            for group in gesture.fingers.conditions
        )
    )


class ContextMatcher:
    """Возвращает только новые срабатывания. Подавление сбрасывает таймер без отпускания."""

    def __init__(
        self, program: FOMTProgram, context: str, *, blocked: tuple[Gesture, ...] = ()
    ):
        self.profile = program.profile
        current = program.contexts[context]
        self.rules = current.rules
        self.timers = tuple(GestureTimer(r.gesture.time) for r in self.rules)
        self._blockers = {i: set() for i in range(len(self.rules))}
        for specific, general in current.priorities:
            self._blockers[general].add(specific)
        self._order = tuple(TopologicalSorter(self._blockers).static_order())
        self._track = None
        self.matching: frozenset[Rule] = frozenset()
        self._blocked = {
            r
            for r in self.rules
            if any(
                (r.gesture.fingers, r.gesture.orientation, r.gesture.motion)
                == (g.fingers, g.orientation, g.motion)
                for g in blocked
            )
        }

    def update(self, timestamp_ms: int, hand: HandFeatures | None) -> tuple[Rule, ...]:
        if hand is None:
            for timer in self.timers:
                timer.update(timestamp_ms, None)
            return ()
        if self._track != hand.track_id:
            for timer in self.timers:
                timer.reset()
            self._track = hand.track_id

        mask = finger_mask(hand, self.profile)
        matching = set()
        selected = set()
        starts = []
        for i in self._order:
            timer = self.timers[i]
            rule = self.rules[i]
            matches = _matches(rule.gesture, hand, mask, self.profile)
            if rule in self._blocked:
                if matches:
                    selected.add(i)
                    continue
                self._blocked.remove(rule)
            if not self._blockers[i].isdisjoint(selected):
                timer.reset()
                continue
            if matches:
                matching.add(rule)
            fired = timer.update(timestamp_ms, matches)
            # Правило с верхней границей T может сработать в кадре отпускания.
            if matches or fired:
                selected.add(i)
            if fired:
                starts.append(rule)
        self.matching = frozenset(matching)
        return tuple(starts)
