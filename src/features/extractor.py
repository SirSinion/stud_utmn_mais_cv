from detector.hand_observation import LandmarkID
from settings import DEFAULTS
from tracking.tracked_hand import TrackedHand

from .finger_distances import finger_distances, pinch_geometry
from .finger_extension import finger_extensions
from .hand_features import HandFeatures, HandMotion
from .hand_motion import MotionTracker
from .hand_orientation import hand_orientation


class FeatureExtractor:
    def __init__(self, *, window_ms: int = DEFAULTS.window_ms):
        self._motion = MotionTracker(window_ms)

    def extract_frame(
        self, timestamp_ms: int, hands: list[TrackedHand], *, aspect_ratio: float = 1.0
    ) -> list[HandFeatures]:
        motions = self._motion.update(timestamp_ms, hands, aspect_ratio)
        return [
            self.extract(
                hand, aspect_ratio=aspect_ratio, motion=motions.get(hand.track_id)
            )
            for hand in hands
        ]

    def extract(
        self,
        hand: TrackedHand,
        *,
        aspect_ratio: float = 1.0,
        motion: HandMotion | None = None,
    ) -> HandFeatures:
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
            motion=motion,
        )
