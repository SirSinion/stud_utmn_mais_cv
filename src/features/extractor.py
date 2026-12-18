from detector.hand_observation import LandmarkID
from tracking.tracked_hand import TrackedHand

from .finger_distances import finger_distances, pinch_geometry
from .finger_extension import finger_extensions
from .hand_features import HandFeatures
from .hand_orientation import hand_orientation


class FeatureExtractor:
    def extract(self, hand: TrackedHand, *, aspect_ratio: float = 1.0) -> HandFeatures:
        observation = hand.observation
        wrist = observation.image_landmarks[LandmarkID.WRIST]
        return HandFeatures(
            track_id=hand.track_id,
            fingers=finger_extensions(
                observation.world_landmarks, observation.image_landmarks, aspect_ratio
            ),
            distances=finger_distances(observation.world_landmarks),
            pinch_geometry=pinch_geometry(observation.image_landmarks, aspect_ratio),
            orientation=hand_orientation(
                observation.world_landmarks,
                observation.handedness.side,
                observation.image_landmarks,
                aspect_ratio,
            ),
            wrist_position=(1.0 - wrist.x, 1.0 - wrist.y),
        )
