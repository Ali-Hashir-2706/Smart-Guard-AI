"""Camera-specific adaptation.

1. Ignore zones  - operator-drawn rectangles (e.g. a tandoor or a welding bay).
2. Thresholds    - per-camera, per-category confidence thresholds.
3. Calibration   - during a period the operator declares SAFE, remember where
                   the model fires falsely; later suppress weak look-alikes in
                   the same place. Detections above `ceiling` are never
                   suppressed by calibration.
"""
from dataclasses import dataclass, field, asdict

from .types import Box, Detection, iou


@dataclass
class AdaptiveConfig:
    fire_threshold: float = 0.35
    smoke_threshold: float = 0.35
    ignore_zones: list = field(default_factory=list)     # [[x1,y1,x2,y2], ...]
    learned_regions: list = field(default_factory=list)  # [{category, box, max_conf, count}]
    margin: float = 0.10
    ceiling: float = 0.75
    match_iou: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "AdaptiveConfig":
        data = data or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _centre_inside(box: Box, zone) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


class AdaptiveFilter:
    def __init__(self, config: AdaptiveConfig | None = None):
        self.config = config or AdaptiveConfig()

    def apply(self, detections: list[Detection]) -> tuple[list[Detection], list[tuple[Detection, str]]]:
        kept, suppressed = [], []
        cfg = self.config
        for d in detections:
            threshold = cfg.fire_threshold if d.category == "fire" else cfg.smoke_threshold
            if d.confidence < threshold:
                suppressed.append((d, "below_threshold"))
            elif any(_centre_inside(d.box, z) for z in cfg.ignore_zones):
                suppressed.append((d, "ignore_zone"))
            elif any(r["category"] == d.category and iou(r["box"], d.box) >= cfg.match_iou
                     and d.confidence <= min(r["max_conf"] + cfg.margin, cfg.ceiling)
                     for r in cfg.learned_regions):
                suppressed.append((d, "learned_background"))
            else:
                kept.append(d)
        return kept, suppressed


class Calibrator:
    """Collects raw detections from known-safe footage."""

    def __init__(self, min_count: int = 3):
        self.regions: list[dict] = []
        self.min_count = min_count

    def add(self, detections: list[Detection]) -> None:
        for d in detections:
            for r in self.regions:
                if r["category"] == d.category and iou(r["box"], d.box) >= 0.5:
                    r["count"] += 1
                    r["max_conf"] = max(r["max_conf"], d.confidence)
                    break
            else:
                self.regions.append({"category": d.category, "box": list(d.box),
                                     "max_conf": d.confidence, "count": 1})

    def result(self) -> list[dict]:
        return [r for r in self.regions if r["count"] >= self.min_count]
