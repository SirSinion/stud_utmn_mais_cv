"""Классификация измерений пальцев для поля F."""

from dataclasses import dataclass
from math import isfinite

from features.hand_features import FINGER_PAIRS, HandFeatures


@dataclass(frozen=True, slots=True)
class RecognitionProfile:
    bent_max: float = 0.30
    extended_min: float = 0.70
    contact_threshold: float = 0.15
    thumb_index_threshold: float = 0.25
    pinch_max_distance: float = 0.65
    pinch_max_gap: float = 0.27
    pinch_min_alignment: float = 0.25

    def __post_init__(self):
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
