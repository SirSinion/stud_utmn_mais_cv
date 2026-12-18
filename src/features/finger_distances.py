"""Расстояния между кончиками пальцев одной руки в единицах ширины ладони."""

from math import dist, isfinite

from detector.hand_observation import ImageLandmark, LandmarkID, WorldLandmark

from .hand_features import FINGER_PAIRS, PinchGeometry


_TIPS = {
    "T": LandmarkID.THUMB_TIP,
    "I": LandmarkID.INDEX_TIP,
    "M": LandmarkID.MIDDLE_TIP,
    "R": LandmarkID.RING_TIP,
    "P": LandmarkID.PINKY_TIP,
}


def _distance(a: WorldLandmark, b: WorldLandmark) -> float:
    return dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def finger_distances(points: tuple[WorldLandmark, ...] | None) -> dict[str, float]:
    if points is None:
        return {}

    width = _distance(points[LandmarkID.INDEX_MCP], points[LandmarkID.PINKY_MCP])
    if not isfinite(width) or width < 1e-8:
        return {}

    distances = {}
    for pair in FINGER_PAIRS:
        a, b = pair
        value = _distance(points[_TIPS[a]], points[_TIPS[b]]) / width
        if isfinite(value):
            distances[pair] = value
    return distances


def pinch_geometry(
    points: tuple[ImageLandmark, ...], aspect_ratio: float
) -> dict[str, PinchGeometry]:
    """Измерения в кадре для щипка. Пороги применяет Matcher."""
    xy = [(p.x * aspect_ratio, p.y) for p in points]
    width = dist(xy[LandmarkID.INDEX_MCP], xy[LandmarkID.PINKY_MCP])
    if not isfinite(width) or width < 1e-8:
        return {}

    def toward(tip: LandmarkID, other: LandmarkID, gap: float) -> float | None:
        # В нумерации MediaPipe сустав перед кончиком имеет индекс tip - 1.
        joint = xy[tip - 1]
        length = dist(xy[tip], joint)
        if not isfinite(length) or length < 1e-8:
            return None
        x, y = xy[tip]
        dx, dy = xy[other][0] - x, xy[other][1] - y
        return ((x - joint[0]) * dx + (y - joint[1]) * dy) / (length * gap)

    result = {}
    thumb = _TIPS["T"]
    for name in "IMRP":
        other = _TIPS[name]
        gap = dist(xy[thumb], xy[other])
        # При наложении проекций направление зазора неопределённо.
        if not isfinite(gap) or gap < 1e-8:
            continue
        a = toward(thumb, other, gap)
        b = toward(other, thumb, gap)
        if a is not None and b is not None:
            result["T" + name] = PinchGeometry(gap / width, min(a, b))
    return result
