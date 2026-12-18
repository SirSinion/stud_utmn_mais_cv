from dataclasses import dataclass
from enum import Enum

from detector.hand_observation import HandObservation


class TrackingStatus(Enum):
    NEW = "NEW"
    TRACKED = "TRACKED"
    RECOVERED = "RECOVERED"


@dataclass(frozen=True, slots=True)
class TrackedHand:
    track_id: int
    observation: HandObservation
    tracking_status: TrackingStatus
