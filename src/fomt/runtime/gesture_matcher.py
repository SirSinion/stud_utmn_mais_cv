"""Классификация признаков и проверка условий F, O и M."""

from dataclasses import dataclass
from math import isfinite

from features.hand_features import (
    FINGER_PAIRS,
    HandFeatures,
    HandMotion,
    HandOrientation,
    MotionRates,
    Vector3,
)
from settings import DEFAULTS, Settings


@dataclass(frozen=True, slots=True)
class RecognitionProfile:
    bent_max: float = 0.30
    extended_min: float = 0.70
    contact_threshold: float = 0.15
    thumb_index_threshold: float = 0.25
    pinch_max_distance: float = 0.65
    pinch_max_gap: float = 0.27
    pinch_min_alignment: float = 0.25
    motion_speed: float = DEFAULTS.motion_speed
    scale_speed: float = DEFAULTS.scale_speed
    angular_speed: float = DEFAULTS.angular_speed

    @classmethod
    def from_settings(cls, settings: Settings) -> "RecognitionProfile":
        return cls(
            motion_speed=settings.motion_speed,
            scale_speed=settings.scale_speed,
            angular_speed=settings.angular_speed,
        )

    def __post_init__(self):
        for speed in (self.motion_speed, self.scale_speed, self.angular_speed):
            if not isfinite(speed) or speed <= 0:
                raise ValueError("Порог скорости должен быть конечным и положительным")
        if not 0 <= self.bent_max < self.extended_min <= 1:
            raise ValueError("Ожидается 0 ≤ bent_max < extended_min ≤ 1")
        if not 0 <= self.pinch_min_alignment <= 1:
            raise ValueError("Косинус направления щипка должен быть в диапазоне [0, 1]")
        for threshold in (
            self.contact_threshold,
            self.thumb_index_threshold,
            self.pinch_max_distance,
            self.pinch_max_gap,
        ):
            if not isfinite(threshold) or threshold < 0:
                raise ValueError("Порог касания должен быть конечным и неотрицательным")


def finger_mask(
    hand: HandFeatures, profile: RecognitionProfile = RecognitionProfile()
) -> str:
    """Наблюдаемая маска TIMRP. Знак ? означает недоступное измерение."""
    states = []
    for value in hand.fingers:
        if value is None:
            states.append("?")
        elif value <= profile.bent_max:
            states.append("0")
        elif value >= profile.extended_min:
            states.append("1")
        else:
            states.append("~")
    return "".join(states)


def is_touching(
    hand: HandFeatures, pair: str, profile: RecognitionProfile = RecognitionProfile()
) -> bool | None:
    """True для A+B, False для A!B. При None оба условия не подтверждены."""
    if pair not in FINGER_PAIRS:
        pair = pair[::-1]
        if pair not in FINGER_PAIRS:
            raise ValueError("Ожидается пара разных пальцев из TIMRP")
    distance = hand.distances.get(pair)
    if distance is None:
        return None
    threshold = (
        profile.thumb_index_threshold if pair == "TI" else profile.contact_threshold
    )
    if distance <= threshold:
        return True
    geometry = hand.pinch_geometry.get(pair)
    return (
        geometry is not None
        and distance <= profile.pinch_max_distance
        and geometry.gap <= profile.pinch_max_gap
        and geometry.alignment >= profile.pinch_min_alignment
    )


_AXES = (("LEFT", "RIGHT"), ("DOWN", "UP"), ("BACK", "FRONT"))
DIRECTIONS = frozenset(label for axis in _AXES for label in axis)


def _direction(vector: Vector3 | None) -> str | None:
    if vector is None or not all(isfinite(x) for x in vector):
        return None
    magnitudes = tuple(map(abs, vector))
    largest = max(magnitudes)
    if magnitudes.count(largest) != 1:
        return None
    axis = magnitudes.index(largest)
    return _AXES[axis][1 if vector[axis] > 0 else 0]


def orientation_labels(orientation: HandOrientation) -> tuple[str | None, str | None]:
    """Ближайшие направления для ладони и кисти в порядке поля O."""
    return _direction(orientation.palm_normal), _direction(orientation.hand_direction)


def matches_orientation(orientation: HandOrientation, pattern: str) -> bool:
    """Проверить поле O, включая сокращённую запись FRONT и шаблон *:UP."""
    palm, separator, hand = pattern.partition(":")
    if not separator:
        hand = "*"
    expected = (palm, hand)
    if any(label != "*" and label not in DIRECTIONS for label in expected):
        raise ValueError(f"Недопустимая ориентация FOMT: {pattern}")
    return all(
        target == "*" or target == observed
        for target, observed in zip(expected, orientation_labels(orientation))
    )


def motion_labels(
    motion: HandMotion | None, profile: RecognitionProfile = RecognitionProfile()
) -> tuple[str, ...]:
    """Одновременно возможны движение по нескольким осям и поворот."""
    if motion is None:
        return ()
    rates = motion.rates
    if rates is None:
        seconds = motion.delta_time_ms / 1000
        rates = MotionRates(
            motion.displacement[0] / seconds,
            motion.displacement[1] / seconds,
            motion.scale_change / seconds if motion.scale_change is not None else None,
            motion.rotation_rad / seconds if motion.rotation_rad is not None else None,
        )

    labels = []
    for axis, value, threshold in (
        ("X", rates.x, profile.motion_speed),
        ("Y", rates.y, profile.motion_speed),
        ("Z", rates.z, profile.scale_speed),
    ):
        if value is not None and abs(value) >= threshold:
            labels.append(("+" if value > 0 else "-") + axis)
    if rates.angular is not None and abs(rates.angular) >= profile.angular_speed:
        labels.append("CCW" if rates.angular > 0 else "CW")
    return tuple(labels) or ("-",)


MOTION_PATTERNS = frozenset("* - X Y Z XY XYZ +X -X +Y -Y +Z -Z CW CCW".split())


def matches_motion(
    motion: HandMotion | None,
    pattern: str,
    profile: RecognitionProfile = RecognitionProfile(),
) -> bool:
    if pattern == "*":
        return True
    labels = motion_labels(motion, profile)
    if pattern in ("X", "Y", "Z", "XY", "XYZ"):
        return any("+" + axis in labels or "-" + axis in labels for axis in pattern)
    if pattern not in MOTION_PATTERNS:
        raise ValueError(f"Недопустимое движение FOMT: {pattern}")
    return pattern in labels
