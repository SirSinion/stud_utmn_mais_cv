"""Оси FOMT в зеркальном предпросмотре: X вправо, Y вверх, Z к камере."""

from math import hypot, isfinite

from detector.hand_observation import HandSide, ImageLandmark, LandmarkID, WorldLandmark

from .hand_features import HandOrientation, Vector3


def _unit(v: Vector3) -> Vector3 | None:
    length = hypot(*v)
    if not isfinite(length) or length < 1e-8:
        return None
    return v[0] / length, v[1] / length, v[2] / length


def hand_orientation(
    points: tuple[WorldLandmark, ...] | None,
    side: HandSide,
    image_points: tuple[ImageLandmark, ...] | None = None,
    aspect_ratio: float = 1.0,
) -> HandOrientation:
    if points is None:
        return HandOrientation(None, None)

    wrist = points[LandmarkID.WRIST]

    def direction_to(joint: LandmarkID) -> Vector3 | None:
        # Детектор получает исходный кадр. Инвертируем X для зеркала,
        # Y для направления вверх и Z для направления к камере.
        p = points[joint]
        return _unit((wrist.x - p.x, wrist.y - p.y, wrist.z - p.z))

    direction = direction_to(LandmarkID.MIDDLE_MCP)
    index = direction_to(LandmarkID.INDEX_MCP)
    pinky = direction_to(LandmarkID.PINKY_MCP)
    if side is HandSide.UNKNOWN or index is None or pinky is None:
        return HandOrientation(None, direction)

    # Сторона — исходная метка MediaPipe. Учитываем отражение системы осей.
    a, b = (pinky, index) if side is HandSide.RIGHT else (index, pinky)
    normal = _unit(
        (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
    )
    if image_points is not None and normal is not None and direction is not None:
        return _correct_depth(normal, direction, image_points, side, aspect_ratio)
    return HandOrientation(normal, direction)


def _correct_depth(
    normal: Vector3,
    direction: Vector3,
    image: tuple[ImageLandmark, ...],
    side: HandSide,
    aspect_ratio: float,
) -> HandOrientation:
    """Уточнить ориентацию при широкой видимой проекции ладони."""
    wrist = image[LandmarkID.WRIST]

    def projected(joint: LandmarkID) -> tuple[float, float]:
        point = image[joint]
        return (wrist.x - point.x) * aspect_ratio, wrist.y - point.y

    ix, iy = projected(LandmarkID.INDEX_MCP)
    px, py = projected(LandmarkID.PINKY_MCP)
    dx, dy = projected(LandmarkID.MIDDLE_MCP)
    length = hypot(dx, dy)
    width = hypot(ix - px, iy - py)
    area = ix * py - iy * px
    if not all(map(isfinite, (length, width, area))) or min(length, width) < 1e-8:
        return HandOrientation(normal, direction)

    # У ребра ладони и при направлении кисти вдоль Z площадь мала.
    # Плавно усиливаем вклад изображения, когда видны обе оси ладони.
    ratio = abs(area) / max(length, width) ** 2
    weight = min(1.0, max(0.0, (ratio - 0.55) / 0.20))
    if weight == 0:
        return HandOrientation(normal, direction)

    nz = 1.0 if (area > 0) == (side is HandSide.LEFT) else -1.0
    keep = 1.0 - weight
    return HandOrientation(
        _unit((keep * normal[0], keep * normal[1], keep * normal[2] + weight * nz)),
        _unit(
            (
                keep * direction[0] + weight * dx / length,
                keep * direction[1] + weight * dy / length,
                keep * direction[2],
            )
        ),
    )
