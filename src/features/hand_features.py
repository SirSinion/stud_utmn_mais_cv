"""Измерения одной руки до классификации жестов FOMT."""

from dataclasses import dataclass, field
from itertools import combinations
from math import isfinite
from types import MappingProxyType
from typing import Mapping, NamedTuple


FINGER_PAIRS = tuple(a + b for a, b in combinations("TIMRP", 2))
Vector3 = tuple[float, float, float]


class MotionRates(NamedTuple):
    x: float  # ширин кадра в секунду
    y: float  # высот кадра в секунду
    z: float | None  # изменение логарифма масштаба в секунду
    angular: float | None  # рад/с, положительное значение против часовой стрелки


class PinchGeometry(NamedTuple):
    gap: float  # Расстояние на изображении в долях видимой ширины ладони
    alignment: (
        float  # Меньший из косинусов направлений фаланг к противоположному кончику
    )


class HandOrientation(NamedTuple):
    palm_normal: Vector3 | None
    hand_direction: Vector3 | None


@dataclass(frozen=True, slots=True)
class HandMotion:
    displacement: tuple[float, float]
    delta_time_ms: int
    rotation_rad: float | None = None
    scale_change: float | None = None
    rates: MotionRates | None = None

    def __post_init__(self):
        if self.delta_time_ms <= 0:
            raise ValueError("Интервал измерения движения должен быть положительным")


@dataclass(frozen=True, slots=True)
class HandFeatures:
    track_id: int
    fingers: tuple[float | None, ...]  # T, I, M, R, P
    distances: Mapping[str, float]  # В единицах ширины ладони
    orientation: HandOrientation
    wrist_position: tuple[float, float]
    motion: HandMotion | None = None
    pinch_geometry: Mapping[str, PinchGeometry] = field(default_factory=dict)

    def __post_init__(self):
        fingers = tuple(self.fingers)
        if len(fingers) != 5 or any(v is not None and not 0 <= v <= 1 for v in fingers):
            raise ValueError("Нужны пять значений распрямления от 0 до 1 или None")
        distances = dict(self.distances)
        for pair, value in distances.items():
            if pair not in FINGER_PAIRS or not isfinite(value) or value < 0:
                raise ValueError(f"Некорректное расстояние {pair}: {value}")
        object.__setattr__(self, "fingers", fingers)
        object.__setattr__(self, "distances", MappingProxyType(distances))
        object.__setattr__(
            self, "pinch_geometry", MappingProxyType(dict(self.pinch_geometry))
        )
