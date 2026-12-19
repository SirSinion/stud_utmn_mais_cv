"""Движение одной руки в зеркальной системе координат предпросмотра."""

from collections import deque
from dataclasses import dataclass
from math import atan2, hypot, isfinite, log, remainder, tau

from detector.hand_observation import LandmarkID
from tracking.tracked_hand import TrackedHand, TrackingStatus

from .hand_features import HandMotion, MotionRates


@dataclass(frozen=True, slots=True)
class _Sample:
    time_ms: int
    x: float
    y: float
    angle: float | None
    log_size: float | None


def _sample(hand: TrackedHand, time_ms: int, aspect: float) -> _Sample:
    points = hand.observation.image_landmarks
    wrist = points[LandmarkID.WRIST]
    middle = points[LandmarkID.MIDDLE_MCP]
    index = points[LandmarkID.INDEX_MCP]
    pinky = points[LandmarkID.PINKY_MCP]
    # Для углов и масштаба обе оси выражены в долях высоты кадра.
    dx, dy = (wrist.x - middle.x) * aspect, wrist.y - middle.y
    sx, sy = (pinky.x - index.x) * aspect, pinky.y - index.y
    length, width = hypot(dx, dy), hypot(sx, sy)
    angle = None
    if isfinite(length) and length > max(1e-6, 0.25 * width):
        angle = atan2(dy, dx)

    # Берём более длинную ось ладони. Сгибание кончиков не влияет на масштаб.
    size = max(length, width)
    valid = isfinite(length) and isfinite(width) and size > 1e-6
    return _Sample(
        time_ms, 1 - wrist.x, 1 - wrist.y, angle, log(size) if valid else None
    )


def _rotation(start: _Sample, end: _Sample) -> float | None:
    if start.angle is None or end.angle is None:
        return None
    return remainder(end.angle - start.angle, tau)


def _scale_change(start: _Sample, end: _Sample) -> float | None:
    if start.log_size is None or end.log_size is None:
        return None
    return end.log_size - start.log_size


class MotionTracker:
    """Смещение за кадр для действий, скорость за короткое окно для поля M."""

    def __init__(self, window_ms: int):
        self._window_ms = window_ms
        self._history: dict[int, deque[_Sample]] = {}
        self._aspect: float | None = None

    def update(
        self, timestamp_ms: int, hands: list[TrackedHand], aspect_ratio: float
    ) -> dict[int, HandMotion]:
        if aspect_ratio != self._aspect:
            self._history.clear()
            self._aspect = aspect_ratio

        previous = self._history
        self._history = {}
        result = {}
        for hand in hands:
            current = _sample(hand, timestamp_ms, aspect_ratio)
            if not (isfinite(current.x) and isfinite(current.y)):
                continue
            history = previous.get(hand.track_id)
            if (
                hand.tracking_status != TrackingStatus.TRACKED
                or not history
                or timestamp_ms <= history[-1].time_ms
            ):
                self._history[hand.track_id] = deque([current])
                continue

            last = history[-1]
            # При низком FPS сохраняем хотя бы один предшествующий кадр.
            while (
                len(history) > 1 and timestamp_ms - history[0].time_ms > self._window_ms
            ):
                history.popleft()
            start = history[0]
            seconds = (timestamp_ms - start.time_ms) / 1000
            rotation = _rotation(start, current)
            scale = _scale_change(start, current)
            result[hand.track_id] = HandMotion(
                displacement=(current.x - last.x, current.y - last.y),
                delta_time_ms=timestamp_ms - last.time_ms,
                rotation_rad=_rotation(last, current),
                scale_change=_scale_change(last, current),
                rates=MotionRates(
                    (current.x - start.x) / seconds,
                    (current.y - start.y) / seconds,
                    scale / seconds if scale is not None else None,
                    rotation / seconds if rotation is not None else None,
                ),
            )
            history.append(current)
            self._history[hand.track_id] = history
        return result
