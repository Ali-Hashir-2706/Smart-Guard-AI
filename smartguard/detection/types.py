"""Shared data types. Boxes are (x1, y1, x2, y2) normalised to 0..1."""
from dataclasses import dataclass, asdict

CATEGORIES = ("fire", "smoke")
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    category: str
    confidence: float
    box: Box

    def to_dict(self) -> dict:
        return asdict(self)


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
