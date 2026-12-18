"""Классификация измерений пальцев для поля F."""

from dataclasses import dataclass

from features.hand_features import HandFeatures


@dataclass(frozen=True, slots=True)
class RecognitionProfile:
    bent_max: float = 0.30
    extended_min: float = 0.70

    def __post_init__(self):
        if not 0 <= self.bent_max < self.extended_min <= 1:
            raise ValueError("Ожидается 0 ≤ bent_max < extended_min ≤ 1")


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
