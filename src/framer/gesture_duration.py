"""Диагностический таймер точного совпадения наблюдаемых F, O и M."""

from features.hand_features import FINGER_PAIRS, HandFeatures
from fomt.runtime.gesture_matcher import (
    RecognitionProfile,
    finger_mask,
    is_touching,
    motion_labels,
    orientation_labels,
)
from fomt.runtime.gesture_timer import GestureTimer, TimeCondition
from tracking.hand_tracker import DEFAULT_RECOVERY_MS


class GestureDurations:
    def __init__(
        self,
        recovery_ms: int = DEFAULT_RECOVERY_MS,
        *,
        profile: RecognitionProfile = RecognitionProfile(),
    ):
        self._profile = profile
        self._recovery_ms = recovery_ms
        self._tracks: dict[int, tuple[tuple, GestureTimer]] = {}

    def update(self, timestamp_ms: int, features: list[HandFeatures]) -> dict[int, int]:
        durations = {}
        for hand in features:
            movement = motion_labels(hand.motion, self._profile)
            if not movement:
                continue
            key = (
                finger_mask(hand),
                tuple(is_touching(hand, pair) for pair in FINGER_PAIRS),
                orientation_labels(hand.orientation),
                movement,
            )
            previous = self._tracks.get(hand.track_id)
            if previous is None or previous[0] != key:
                timer = GestureTimer(TimeCondition(), self._recovery_ms)
                self._tracks[hand.track_id] = (key, timer)
            else:
                timer = previous[1]
            timer.update(timestamp_ms, True)
            durations[hand.track_id] = timer.elapsed_ms

        for track_id, (_, timer) in list(self._tracks.items()):
            if track_id not in durations:
                timer.update(timestamp_ms, None)
                if not timer.running:
                    del self._tracks[track_id]
        return durations
