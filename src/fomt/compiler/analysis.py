"""Проверка выполнимости F и попарной совместимости правил контекста."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from math import inf, nextafter

from .model import Diagnostic, Transition


def _bounds(group, profile):
    """Пересечение ограничений над измеримыми расстояниями float."""
    pairs = defaultdict(list)
    for predicate in group:
        pairs[predicate.pair].append(predicate)
    result = set()
    for pair, predicates in pairs.items():
        low, high = 0, inf
        touch = None
        threshold = (
            profile.thumb_index_threshold if pair == "TI" else profile.contact_threshold
        )
        for _, op, value in predicates:
            if op in ("+", "!"):
                if touch and touch != op:
                    return None
                touch = op
            elif op in (">", ">="):
                low = max(low, nextafter(value, inf) if op == ">" else value)
            else:
                high = min(high, nextafter(value, -inf) if op == "<" else value)
        if touch == "+":
            limit = (
                max(threshold, profile.pinch_max_distance)
                if pair.startswith("T")
                else threshold
            )
            high = min(high, limit)
        elif touch == "!":
            low = max(low, nextafter(threshold, inf))
        if low > high or low == inf:
            return None
        # В зоне возможного щипка одного расстояния недостаточно.
        if (
            not pair.startswith("T")
            or high <= threshold
            or low > profile.pinch_max_distance
        ):
            touch = None
        result.add((pair, low, high, touch))
    return frozenset(result)


def alternatives(fingers, profile):
    return frozenset(
        bounds
        for group in fingers.conditions
        if (bounds := _bounds(group, profile)) is not None
    )


def _motions_overlap(a, b):
    if a == b or "*" in (a, b):
        return True
    if "-" in (a, b) or {a, b} == {"CW", "CCW"}:
        return False
    return not (a[0] in "+-" and b[0] in "+-" and a[1] == b[1])


def _overlap(a, b, profile):
    for left, right in (
        (a.fingers.mask, b.fingers.mask),
        (a.orientation, b.orientation),
    ):
        if any(x != y and "*" not in (x, y) for x, y in zip(left, right)):
            return False
    return _motions_overlap(a.motion, b.motion) and any(
        _bounds(x | y, profile) is not None
        for x in a.fingers.conditions
        for y in b.fingers.conditions
    )


def _motion_implies(narrow, broad):
    if broad == "*" or narrow == broad:
        return True
    if broad not in ("X", "Y", "Z", "XY", "XYZ"):
        return False
    axes = narrow.lstrip("+-")
    return bool(axes) and set(axes) <= set(broad)


def _implies(narrow, broad, profile):
    """Каждая допустимая ветвь узкого FOM покрыта одной ветвью общего."""
    constraints = zip(
        (*narrow.fingers.mask, *narrow.orientation),
        (*broad.fingers.mask, *broad.orientation),
    )
    if any(y != "*" and x != y for x, y in constraints):
        return False
    if not _motion_implies(narrow.motion, broad.motion):
        return False
    uncertain = False
    for group in narrow.fingers.conditions:
        bounds = _bounds(group, profile)
        if bounds is None:
            continue
        intersections = {
            _bounds(group | other, profile) for other in broad.fingers.conditions
        } - {None}
        if bounds in intersections:
            continue
        # Несколько ветвей могут покрыть интервал совместно.
        if len(intersections) < 2:
            return False
        uncertain = True
    return None if uncertain else True


def _conflict(first, second, profile, same):
    a, b = first.gesture, second.gesture
    if same:
        if a.time == b.time:
            return "E601", "Эквивалентные жесты"
        if a.time.expired(b.time.minimum_ms) or b.time.expired(a.time.minimum_ms):
            return
    elif not _overlap(a, b, profile):
        # На одном кадре возможны отпускание первого жеста и старт второго.
        if not any(
            old.maximum_ms is not None
            and new.maximum_ms is None
            and new.minimum_ms == 0
            for old, new in ((a.time, b.time), (b.time, a.time))
        ):
            return
    left, right = first.operation, second.operation
    if isinstance(left, Transition) or isinstance(right, Transition):
        reason = "Возможны конкурирующие переходы или запуск действия при переходе"
    else:
        shared = left.resources & right.resources
        if not shared:
            return
        reason = "Общий ресурс " + ", ".join(sorted(shared))
    if not same and a.time != b.time:
        return "E603", "Не удалось доказать совместимость по времени. " + reason
    return "E602", reason


def analyze(contexts, profile, source):
    for name in ("inactive", "default"):
        if name not in contexts:
            yield Diagnostic("E701", f"Отсутствует контекст {name}", source)
    for name, context in contexts.items():
        if name in ("inactive", "default") and context.mode != "persistent":
            yield Diagnostic(
                "E702", f"Контекст {name} должен быть постоянным", context.span
            )
        if name == "inactive" and not any(
            r.operation.kind == "ACTIVATE" for r in context.rules
        ):
            yield Diagnostic("E703", "Нет правила ACTIVATE", context.span)
        for rule in context.rules:
            op = rule.operation
            if (name == "inactive") != (op.kind == "ACTIVATE"):
                yield Diagnostic(
                    "E704",
                    "В inactive допустим только ACTIVATE"
                    if name == "inactive"
                    else "ACTIVATE разрешён только в inactive",
                    rule.span,
                )
            elif op.kind == "EXIT" and name == "default":
                yield Diagnostic("E705", "EXIT из default запрещён", rule.span)
            elif op.kind == "ENTER":
                if op.target == "inactive":
                    yield Diagnostic("E706", "ENTER в inactive запрещён", rule.span)
                elif op.target not in contexts:
                    yield Diagnostic(
                        "E304", f"Неизвестный контекст {op.target}", rule.span
                    )
        priorities = []
        for i, j in combinations(range(len(context.rules)), 2):
            first, second = context.rules[i], context.rules[j]
            a, b = first.gesture, second.gesture
            ab, ba = _implies(a, b, profile), _implies(b, a, profile)
            issue = _conflict(first, second, profile, ab and ba)
            if issue:
                if ab and ba is False:
                    priorities.append((i, j))
                    continue
                if ba and ab is False:
                    priorities.append((j, i))
                    continue
                code, message = issue
                definitions = tuple(
                    dict.fromkeys(second.definitions + first.definitions)
                )
                yield Diagnostic(
                    code, f"{name}. {message}", second.span, (first.span,), definitions
                )

        contexts[name] = replace(context, priorities=tuple(priorities))

    reachable = {"inactive", "default"}
    pending = ["default"]
    while pending:
        name = pending.pop()
        if name not in contexts:
            continue
        for rule in contexts[name].rules:
            if (
                rule.operation.kind == "ENTER"
                and rule.operation.target not in reachable
            ):
                reachable.add(rule.operation.target)
                pending.append(rule.operation.target)
    for name in sorted(contexts.keys() - reachable):
        yield Diagnostic(
            "W701", f"Контекст {name} недостижим из default", contexts[name].span
        )
