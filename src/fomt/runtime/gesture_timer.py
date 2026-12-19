"""Длительность непрерывного совпадения FOM одного правила."""

import re
from dataclasses import dataclass

from tracking.hand_tracker import DEFAULT_RECOVERY_MS


def _milliseconds(value: str) -> int:
    match = re.fullmatch(r"([0-9]+)(ms|s)", value)
    if match:
        return int(match[1]) * (1000 if match[2] == "s" else 1)
    match = re.fullmatch(r"([0-9]+)\.([0-9]{1,3})s", value)
    if match:
        return int(match[1]) * 1000 + int(match[2].ljust(3, "0"))
    raise ValueError(f"Недопустимая длительность FOMT: {value}")


@dataclass(frozen=True, slots=True)
class TimeCondition:
    minimum_ms: int = 0
    maximum_ms: int | None = None
    inclusive: bool = True

    def __post_init__(self):
        if self.minimum_ms < 0 or self.expired(self.minimum_ms):
            raise ValueError("Недопустимые границы длительности")

    @classmethod
    def parse(cls, pattern: str) -> "TimeCondition":
        if pattern == "*":
            return cls()
        if pattern.startswith("<"):
            return cls(0, _milliseconds(pattern[1:]), inclusive=False)
        lower, separator, upper = pattern.partition("..")
        return cls(_milliseconds(lower), _milliseconds(upper) if separator else None)

    def expired(self, elapsed_ms: int) -> bool:
        if self.maximum_ms is None:
            return False
        return (
            elapsed_ms > self.maximum_ms
            if self.inclusive
            else elapsed_ms >= self.maximum_ms
        )


class GestureTimer:
    """Возвращает True один раз при подтверждении T. None вместо совпадения ставит отсчёт на паузу."""

    def __init__(
        self, condition: TimeCondition, recovery_ms: int = DEFAULT_RECOVERY_MS
    ):
        if recovery_ms <= 0:
            raise ValueError("Срок восстановления должен быть положительным")
        self.condition = condition
        self.recovery_ms = recovery_ms
        self.reset()

    def reset(self):
        self.elapsed_ms = 0
        self._last_ms: int | None = None
        self.running = False
        self._missing_since: int | None = None
        self._confirmed = False

    def update(self, timestamp_ms: int, matched: bool | None) -> bool:
        if self._last_ms is not None and timestamp_ms < self._last_ms:
            raise ValueError("Метки времени должны быть неубывающими")
        if (
            self._missing_since is not None
            and timestamp_ms - self._missing_since >= self.recovery_ms
        ):
            self.reset()
        previous = self._last_ms
        self._last_ms = timestamp_ms
        if matched is None:
            if self.running and self._missing_since is None:
                self._missing_since = timestamp_ms
            return False

        continuing = self.running and self._missing_since is None
        if continuing and previous is not None:
            self.elapsed_ms += timestamp_ms - previous
        condition = self.condition
        if not matched:
            # После пропуска момент отпускания неизвестен.
            fire = (
                continuing
                and condition.maximum_ms is not None
                and self.elapsed_ms >= condition.minimum_ms
                and not condition.expired(self.elapsed_ms)
            )
            self.reset()
            return fire

        self._missing_since = None
        self.running = True
        if (
            condition.maximum_ms is None
            and not self._confirmed
            and self.elapsed_ms >= condition.minimum_ms
        ):
            self._confirmed = True
            return True
        return False
