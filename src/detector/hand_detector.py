from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from .hand_observation import Handedness, HandObservation, HandSide, ImageLandmark, WorldLandmark


class HandDetector:
    def __enter__(self):
        model = Path(__file__).with_name("hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = -1
        return self

    def detect(self, frame: cv2.typing.MatLike) -> tuple[int, list[HandObservation]]:
        timestamp_ms = monotonic_ns() // 1_000_000
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # MediaPipe требует строго возрастающих меток даже в пределах одной мс.
        self._timestamp_ms = max(timestamp_ms, self._timestamp_ms + 1)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)
        return timestamp_ms, observations_from_result(result)

    def __exit__(self, exc_type, exc_value, traceback):
        self._landmarker.close()


def observations_from_result(result: vision.HandLandmarkerResult) -> list[HandObservation]:
    observations = []
    for index, landmarks in enumerate(result.hand_landmarks):
        handedness = Handedness(HandSide.UNKNOWN)
        if index < len(result.handedness) and result.handedness[index]:
            category = result.handedness[index][0]
            if category.category_name in ("Left", "Right"):
                handedness = Handedness(HandSide(category.category_name), category.score)

        world = None
        if index < len(result.hand_world_landmarks) and result.hand_world_landmarks[index]:
            world = tuple(
                WorldLandmark(p.x, p.y, p.z) for p in result.hand_world_landmarks[index]
            )

        observations.append(HandObservation(
            handedness=handedness,
            image_landmarks=tuple(ImageLandmark(p.x, p.y, p.z) for p in landmarks),
            world_landmarks=world,
        ))
    return observations
