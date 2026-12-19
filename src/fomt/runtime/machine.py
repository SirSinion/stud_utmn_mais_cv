"""Runtime FOMT. Один вызов update обрабатывает один кадр обеих рук."""

from dataclasses import replace
from itertools import count

from features.hand_features import HandFeatures
from fomt.compiler.model import FOMTProgram, Rule, Transition
from tracking.hand_tracker import DEFAULT_RECOVERY_MS

from .context_matcher import ContextMatcher
from .execution import CommandEvent, Execution


class Runtime:
    def __init__(self, program: FOMTProgram):
        self.program = program
        self._ids = count(1)
        self._last_ms = None
        self._active: dict[Rule, Execution] = {}
        self._waiting: dict[Rule, Execution] = {}
        self._candidates: dict[int, ContextMatcher] = {}
        self._tie = False
        self._stack = []
        self._missing = None
        self._matcher = None
        self._idle_since = None
        self.track_id = None

    @property
    def state(self) -> str:
        if self.track_id is None:
            return "INACTIVE"
        return "SUSPENDED" if self._missing is not None else "ACTIVE"

    @property
    def context(self) -> str:
        return self._stack[-1] if self._stack else "inactive"

    @property
    def active_actions(self) -> tuple[str, ...]:
        return tuple(rule.operation.action for rule in self._active)

    def _enter(self, now, blocked=()):
        self._waiting.clear()
        self._matcher = ContextMatcher(self.program, self.context, blocked=blocked)
        self._idle_since = now

    def _activate(self, now, hands):
        confirmed = []
        for track, hand in hands.items():
            if track not in self._candidates:
                self._candidates[track] = ContextMatcher(self.program, "inactive")
            starts = self._candidates[track].update(now, hand)
            if starts:
                confirmed.append((track, starts[0]))
        for track in self._candidates.keys() - hands.keys():
            matcher = self._candidates[track]
            matcher.update(now, None)
            if not any(t.running for t in matcher.timers):
                del self._candidates[track]
        if self._tie or len(confirmed) > 1:
            self._tie = any(m.matching for m in self._candidates.values())
            return
        if confirmed:
            self.track_id, rule = confirmed[0]
            self._candidates.clear()
            self._stack.append("default")
            self._enter(now, (rule.gesture,))

    def _end_all(self, now):
        events = tuple(action.event(now, "END") for action in self._active.values())
        self._active.clear()
        self._waiting.clear()
        return events

    def stop(self, timestamp_ms: int) -> tuple[CommandEvent, ...]:
        events = self._end_all(timestamp_ms)
        self.track_id = self._missing = self._matcher = self._idle_since = None
        self._stack.clear()
        self._candidates.clear()
        self._tie = False
        self._last_ms = None
        return events

    def tick(self, timestamp_ms: int) -> tuple[CommandEvent, ...]:
        """Проверить срок потери руки или остановки потока без нового наблюдения."""
        since = self._missing if self._missing is not None else self._last_ms
        if since is not None and timestamp_ms - since >= DEFAULT_RECOVERY_MS:
            return self.stop(timestamp_ms)
        return ()

    def _transition(self, now, rule):
        op = rule.operation
        if op.kind == "DEACTIVATE":
            track = self.track_id
            events = self.stop(now)
            self._candidates[track] = ContextMatcher(
                self.program, "inactive", blocked=(rule.gesture,)
            )
            return events
        events = self._end_all(now)
        if op.kind == "ENTER":
            self._stack.append(op.target)
        else:
            self._stack.pop()
        self._enter(now, (rule.gesture,))
        return events

    def _commands(self, now, hand, starts):
        events = []
        for rule in tuple(self._active):
            if rule not in self._matcher.matching:
                events.append(self._active.pop(rule).event(now, "END"))
        for action in self._active.values():
            event = action.event(now, "UPDATE", hand)
            if event:
                events.append(event)
        # Дождаться первого измерения для аргументов только пока жест сохраняется.
        for rule in self._waiting.keys() - self._matcher.matching:
            del self._waiting[rule]
        for rule in starts:
            self._waiting[rule] = Execution(rule, next(self._ids))
        for rule, action in tuple(self._waiting.items()):
            start = action.event(now, "START", hand)
            if start is None and rule in self._matcher.matching:
                continue
            del self._waiting[rule]
            if start is None:
                continue
            events.append(start)
            if rule.operation.kind == "DISCRETE":
                events.append(action.event(now, "END"))
            else:
                self._active[rule] = action
        return tuple(events)

    def update(
        self, timestamp_ms: int, features: list[HandFeatures]
    ) -> tuple[CommandEvent, ...]:
        now = timestamp_ms
        if self._last_ms is not None and now < self._last_ms:
            raise ValueError("Метки времени должны быть неубывающими")
        hands = {h.track_id: h for h in features}
        if len(hands) != len(features) or len(hands) > 2:
            raise ValueError("Ожидается до двух рук с разными ID")
        self._last_ms = now
        if self.track_id is None:
            self._activate(now, hands)
            return ()
        if self._missing is not None and now - self._missing >= DEFAULT_RECOVERY_MS:
            return self.stop(now)
        hand = hands.get(self.track_id)
        if hand is None:
            if self._missing is None:
                self._missing = now
                self._matcher.update(now, None)
            return ()
        if self._missing is not None:
            pause = now - self._missing
            self._idle_since += pause
            for action in self._active.values():
                action.resume(pause)
            self._missing = None
            hand = replace(hand, motion=None)

        context = self.program.contexts[self.context]
        if (
            context.timeout_ms
            and not self._active
            and now - self._idle_since >= context.timeout_ms
        ):
            self._stack.pop()
            self._enter(now, tuple(r.gesture for r in self._matcher.matching))
            return ()

        starts = self._matcher.update(now, hand)
        for rule in starts:
            if isinstance(rule.operation, Transition):
                return self._transition(now, rule)
        events = self._commands(now, hand, starts)
        if events:
            self._idle_since = now
            if context.mode == "once" and not self._active:
                self._stack.pop()
                self._enter(now, tuple(r.gesture for r in self._matcher.matching))
        return events
