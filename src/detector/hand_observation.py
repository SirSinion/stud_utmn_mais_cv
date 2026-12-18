"""Неизменяемое наблюдение одной руки в координатах исходного кадра."""

from dataclasses import dataclass
from enum import Enum, IntEnum


class HandSide(Enum):
    LEFT = "Left"
    RIGHT = "Right"
    UNKNOWN = "Unknown"


@dataclass(frozen=True, slots=True)
class Handedness:
    side: HandSide
    confidence: float | None = None

    def __post_init__(self):
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("Уверенность классификации должна быть в диапазоне [0, 1]")


class LandmarkID(IntEnum):
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


@dataclass(frozen=True, slots=True)
class ImageLandmark:
    """X и Y в долях кадра, глубина Z относительно запястья."""

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class WorldLandmark:
    """Координаты в метрах относительно центра кисти."""

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class HandObservation:
    handedness: Handedness
    image_landmarks: tuple[ImageLandmark, ...]
    world_landmarks: tuple[WorldLandmark, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.image_landmarks, tuple) or len(self.image_landmarks) != len(LandmarkID):
            raise ValueError("image_landmarks должен быть кортежем из 21 точки")
        if self.world_landmarks is not None and (
            not isinstance(self.world_landmarks, tuple) or len(self.world_landmarks) != len(LandmarkID)
        ):
            raise ValueError("world_landmarks должен быть кортежем из 21 точки или None")
