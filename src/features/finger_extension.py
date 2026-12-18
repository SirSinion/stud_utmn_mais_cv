"""Степень распрямления пальцев относительно ладони в порядке T I M R P."""

from math import dist, hypot, isfinite

from detector.hand_observation import ImageLandmark, LandmarkID, WorldLandmark
from .hand_features import Vector3


_BASES = (
    LandmarkID.THUMB_CMC,
    LandmarkID.INDEX_MCP,
    LandmarkID.MIDDLE_MCP,
    LandmarkID.RING_MCP,
    LandmarkID.PINKY_MCP,
)
_EPS = 1e-8  # метры


def _vector(a: WorldLandmark, b: WorldLandmark) -> Vector3:
    return b.x - a.x, b.y - a.y, b.z - a.z


def _unit(v: Vector3) -> Vector3 | None:
    length = hypot(*v)
    if not isfinite(length) or length < _EPS:
        return None
    return v[0] / length, v[1] / length, v[2] / length


def _dot(a: Vector3, b: Vector3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _thumb_limit(xy: list[tuple[float, float]]) -> float:
    """Ограничение для большого пальца, согнутого к основанию указательного."""
    cmc, mcp, ip, tip = xy[LandmarkID.THUMB_CMC : LandmarkID.THUMB_TIP + 1]
    index = xy[LandmarkID.INDEX_MCP]
    base_distance = dist(cmc, index)
    first, last = dist(cmc, mcp), dist(ip, tip)
    if min(base_distance, first, last) < _EPS:
        return 1.0

    # Одна только близость на изображении не доказывает сгибание.
    alignment = (
        (mcp[0] - cmc[0]) * (tip[0] - ip[0]) + (mcp[1] - cmc[1]) * (tip[1] - ip[1])
    ) / (first * last)
    relative_distance = dist(tip, index) / base_distance
    # Экспериментальная плавная поправка. Для прямого пальца предел равен 1.
    # При отношении от 0.45 до 0.90 плавно снимаем ограничение.
    proximity_limit = min(1.0, max(0.0, (relative_distance - 0.45) / 0.45))
    return max(proximity_limit, max(0.0, alignment) ** 4)


def finger_extensions(
    points: tuple[WorldLandmark, ...] | None,
    image_points: tuple[ImageLandmark, ...] | None = None,
    aspect_ratio: float = 1.0,
) -> tuple[float | None, ...]:
    """Доля длины пальца, направленная от ладони. None — нет измерения."""
    missing = (None,) * 5
    if points is None:
        return missing

    # Ось поперёк ладони указывает в сторону большого пальца на обеих руках.
    index = points[LandmarkID.INDEX_MCP]
    side = _unit(_vector(points[LandmarkID.PINKY_MCP], index))
    if side is None:
        return missing

    # Убираем поперечную составляющую, чтобы получить продольную ось ладони.
    palm = _vector(points[LandmarkID.WRIST], index)
    offset = _dot(palm, side)
    forward = _unit(
        (
            palm[0] - offset * side[0],
            palm[1] - offset * side[1],
            palm[2] - offset * side[2],
        )
    )
    if forward is None:
        return missing

    # Приводим X и Y к одной единице (высоте кадра).
    if image_points is not None:
        xy = [(p.x * aspect_ratio, p.y) for p in image_points]
        # Направление от запястья поперёк линии оснований указательного и мизинца.
        ix, iy = xy[LandmarkID.INDEX_MCP]
        px, py = xy[LandmarkID.PINKY_MCP]
        nx, ny = iy - py, px - ix
        width = hypot(nx, ny)
        depth = nx * (ix - xy[0][0]) + ny * (iy - xy[0][1])
        if depth < 0:
            nx, ny = -nx, -ny
        palm_size = 0.5 * (
            width + dist(xy[LandmarkID.WRIST], xy[LandmarkID.MIDDLE_MCP])
        )

    values = []
    for base in _BASES:
        finger = points[base : base + 4]
        lengths = [hypot(*_vector(a, b)) for a, b in zip(finger, finger[1:])]
        if any(not isfinite(length) or length < _EPS for length in lengths):
            values.append(None)
            continue

        length = sum(lengths)
        reach = _vector(finger[0], finger[-1])
        extension = max(0.0, _dot(reach, forward)) / length
        if base == LandmarkID.THUMB_CMC:
            extension = hypot(extension, max(0.0, _dot(reach, side)) / length)
            # Даже согнутый палец может далеко выступать вдоль ладони.
            # Косинус между CMC→MCP и IP→TIP ограничивает эту оценку.
            first = _vector(finger[0], finger[1])
            last = _vector(finger[2], finger[3])
            alignment = _dot(first, last) / (lengths[0] * lengths[2])
            extension = min(extension, max(0.0, alignment))
            if image_points is not None:
                extension = min(extension, _thumb_limit(xy))
        elif image_points is not None and extension > 0:
            # Продольная ось всей ладони занижает оценку разведённых пальцев.
            # В кадре проверяем направление каждого пальца отдельно.
            chain = xy[base : base + 4]
            x, y = chain[0]
            dx, dy = x - xy[0][0], y - xy[0][1]
            axis = hypot(dx, dy)
            span = max(palm_size, sum(dist(a, b) for a, b in zip(chain, chain[1:])))
            if axis > _EPS and span > _EPS:
                projected = ((chain[-1][0] - x) * dx + (chain[-1][1] - y) * dy) / axis
                # При сильном сгибании в 3D плавно отключаем поправку.
                support = min(1.0, extension / 0.25)
                radial = support * projected / span
                # При сильном наклоне кисти запястье смещается к краю ладони.
                # Для длинного пальца дополнительно учитываем выход за линию MCP.
                if width > _EPS and abs(depth) > _EPS:
                    outward = (
                        (chain[-1][0] - x) * nx + (chain[-1][1] - y) * ny
                    ) / width
                    support = min(1.0, extension / 0.15)
                    extension = max(extension, support * outward / max(width, span))
                extension = max(extension, radial)
        values.append(min(1.0, extension))
    return tuple(values)
