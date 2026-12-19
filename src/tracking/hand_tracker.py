"""Сопоставление до двух наблюдений с недавними положениями ладоней."""

from dataclasses import dataclass
from itertools import product
from math import dist, isfinite

from detector.hand_observation import Handedness, HandObservation, HandSide, LandmarkID
from .tracked_hand import TrackedHand, TrackingStatus


DEFAULT_RECOVERY_MS = 300

_PALM = (
    LandmarkID.WRIST,
    LandmarkID.INDEX_MCP,
    LandmarkID.MIDDLE_MCP,
    LandmarkID.RING_MCP,
    LandmarkID.PINKY_MCP,
)


def _center(hand: HandObservation) -> tuple[float, float]:
    points = hand.image_landmarks
    return (
        sum(points[i].x for i in _PALM) / len(_PALM),
        sum(points[i].y for i in _PALM) / len(_PALM),
    )


@dataclass(slots=True)
class _Track:
    center: tuple[float, float]
    handedness: Handedness
    missing_since_ms: int | None = None


class HandTracker:
    def __init__(
        self, recovery_ms: int = DEFAULT_RECOVERY_MS, max_distance: float = 0.25
    ):
        if recovery_ms <= 0 or not isfinite(max_distance) or max_distance <= 0:
            raise ValueError(
                "Срок восстановления и предел смещения должны быть положительными"
            )
        self.recovery_ms = recovery_ms
        self.max_distance = max_distance
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._last_ms: int | None = None

    def _cost(
        self, track: _Track, center: tuple[float, float], side: Handedness
    ) -> float:
        distance = dist(track.center, center)
        if not isfinite(distance) or distance > self.max_distance:
            return float("inf")

        previous = track.handedness
        if previous.side != side.side and HandSide.UNKNOWN not in (
            previous.side,
            side.side,
        ):
            confidence = min(previous.confidence or 0, side.confidence or 0)
            # После пропуска не восстанавливаем ID по одному лишь близкому положению.
            if track.missing_since_ms is not None and confidence >= 0.8:
                return float("inf")
            distance += self.max_distance * 0.5 * confidence
        return distance

    def _match(
        self, observations: list[HandObservation], centers: list[tuple[float, float]]
    ) -> tuple[int | None, ...]:
        # Перебираем назначения целиком, чтобы первая рука не забрала ID второй.
        options = []
        for hand, center in zip(observations, centers):
            costs: dict[int | None, float] = {None: self.max_distance}
            for track_id, track in self._tracks.items():
                cost = self._cost(track, center, hand.handedness)
                if cost < self.max_distance:
                    costs[track_id] = cost
            options.append(costs)

        best: tuple[int | None, ...] = (None,) * len(observations)
        best_cost = float("inf")
        for ids in product(*options):
            if len(ids) == 2 and ids[0] is not None and ids[0] == ids[1]:
                continue
            cost = sum(costs[i] for costs, i in zip(options, ids))
            if cost < best_cost:
                best, best_cost = ids, cost
            elif cost == best_cost:
                # При равных вариантах не передаём спорные ID по порядку выдачи.
                best = tuple(a if a == b else None for a, b in zip(best, ids))
        return best

    def update(
        self, timestamp_ms: int, observations: list[HandObservation]
    ) -> list[TrackedHand]:
        """Принимать каждый кадр, включая пустые. Порядок наблюдений сохраняется."""
        if len(observations) > 2:
            raise ValueError("Ожидается не более двух рук")
        if self._last_ms is not None:
            if timestamp_ms < self._last_ms:
                raise ValueError("Метки времени должны быть неубывающими")
            if timestamp_ms - self._last_ms >= self.recovery_ms:
                self._tracks.clear()
        self._last_ms = timestamp_ms

        for track_id, track in list(self._tracks.items()):
            if (
                track.missing_since_ms is not None
                and timestamp_ms - track.missing_since_ms >= self.recovery_ms
            ):
                del self._tracks[track_id]

        centers = [_center(hand) for hand in observations]
        ids = self._match(observations, centers)
        for track_id, track in self._tracks.items():
            if track_id not in ids and track.missing_since_ms is None:
                track.missing_since_ms = timestamp_ms

        hands = []
        for track_id, hand, center in zip(ids, observations, centers):
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                status = TrackingStatus.NEW
            elif self._tracks[track_id].missing_since_ms is not None:
                status = TrackingStatus.RECOVERED
            else:
                status = TrackingStatus.TRACKED
            self._tracks[track_id] = _Track(center, hand.handedness)
            hands.append(TrackedHand(track_id, hand, status))
        return hands
