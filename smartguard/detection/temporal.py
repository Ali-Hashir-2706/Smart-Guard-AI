"""Consecutive-frame (K-of-M) verification with spatial consistency.

A track is a detection that stays in roughly the same place. It is confirmed
when it is seen in at least `min_hits` of the last `window` processed frames.
"""
from collections import deque
from dataclasses import dataclass

from .types import Detection, iou


@dataclass
class TemporalConfig:
    window: int = 10
    min_hits: int = 6
    iou_threshold: float = 0.2
    cooldown_s: float = 30.0  # minimum gap between alerts of the same category

    def __post_init__(self):
        if not 1 <= self.min_hits <= self.window:
            raise ValueError("min_hits must be between 1 and window")


@dataclass
class Event:
    category: str
    confidence: float      # mean confidence over the hits in the window
    box: tuple
    frames_hit: int
    first_seen: float
    confirmed_at: float

    @property
    def latency_s(self) -> float:
        return self.confirmed_at - self.first_seen


class _Track:
    def __init__(self, det: Detection, t: float, window: int):
        self.category, self.box, self.first_seen = det.category, det.box, t
        self.history: deque = deque(maxlen=window)  # confidence, or None for a miss
        self.alerted = False


class TemporalVerifier:
    def __init__(self, config: TemporalConfig | None = None):
        self.config = config or TemporalConfig()
        self.tracks: list[_Track] = []
        self._last_alert: dict[str, float] = {}

    def update(self, detections: list[Detection], t: float) -> list[Event]:
        cfg = self.config
        unmatched = list(self.tracks)
        hits: dict[_Track, float] = {}
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            same = [tr for tr in self.tracks if tr.category == det.category]
            best = max(same, key=lambda tr: iou(tr.box, det.box), default=None)
            if best is not None and iou(best.box, det.box) >= cfg.iou_threshold:
                if best not in hits:
                    best.box = det.box
                    hits[best] = det.confidence
                    if best in unmatched:
                        unmatched.remove(best)
                continue
            track = _Track(det, t, cfg.window)
            self.tracks.append(track)
            hits[track] = det.confidence

        events = []
        for track in list(self.tracks):
            track.history.append(hits.get(track))
            scores = [s for s in track.history if s is not None]
            if not scores:
                self.tracks.remove(track)
                continue
            if track.alerted or len(scores) < cfg.min_hits:
                continue
            last = self._last_alert.get(track.category)
            if last is not None and t - last < cfg.cooldown_s:
                continue  # stays unalerted, so it can fire after the cooldown
            track.alerted = True
            self._last_alert[track.category] = t
            events.append(Event(track.category, round(sum(scores) / len(scores), 3), track.box,
                                len(scores), track.first_seen, t))
        return events
