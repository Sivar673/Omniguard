"""Small geometry helpers (no shapely dependency)."""

from __future__ import annotations

from collections.abc import Sequence

from .types import Box


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap_fraction(inner: Box, outer: Box) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a = area(inner)
    return inter / a if a > 0 else 0.0


def box_gap(a: Box, b: Box) -> float:
    """Euclidean gap between two boxes (0 when they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def point_in_polygon(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting test. `poly` and `pt` must use the same coordinate space."""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def sub_box(b: Box, top: float, bottom: float) -> Box:
    """Horizontal band of a box, `top`/`bottom` as fractions of its height."""
    h = b[3] - b[1]
    return (b[0], b[1] + top * h, b[2], b[1] + bottom * h)


def pad_box(b: Box, pad: float, width: int, height: int) -> tuple[int, int, int, int]:
    w, h = b[2] - b[0], b[3] - b[1]
    x1 = int(max(0, b[0] - pad * w))
    y1 = int(max(0, b[1] - pad * h))
    x2 = int(min(width, b[2] + pad * w))
    y2 = int(min(height, b[3] + pad * h))
    return x1, y1, x2, y2
