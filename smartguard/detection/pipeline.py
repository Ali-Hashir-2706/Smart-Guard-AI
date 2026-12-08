"""frame -> detector -> adaptive filter -> temporal verifier. Used by both the
live product and the research evaluation, so results describe the shipped code."""
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .adaptive import AdaptiveConfig, AdaptiveFilter, Calibrator
from .temporal import Event, TemporalConfig, TemporalVerifier
from .types import Detection

COLOURS = {"fire": (30, 60, 235), "smoke": (0, 190, 255)}  # BGR


@dataclass
class FrameResult:
    detections: list[Detection]
    suppressed: list
    events: list[Event]
    inference_ms: float


class DetectionPipeline:
    def __init__(self, detector, temporal: TemporalConfig | None = None, adaptive: AdaptiveConfig | None = None):
        self.detector = detector.new_session()
        self.filter = AdaptiveFilter(adaptive)
        self.verifier = TemporalVerifier(temporal)
        self.calibrator: Calibrator | None = None

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        start = time.perf_counter()
        floor = min(0.25, self.filter.config.fire_threshold, self.filter.config.smoke_threshold)
        raw = self.detector.detect(frame, floor)
        elapsed = (time.perf_counter() - start) * 1000
        if self.calibrator is not None:
            self.calibrator.add(raw)
        kept, suppressed = self.filter.apply(raw)
        # No alerts while calibrating: the operator has declared the scene safe,
        # and the dashboard shows the camera as "calibrating".
        events = [] if self.calibrator is not None else self.verifier.update(kept, t)
        return FrameResult(kept, suppressed, events, elapsed)


def annotate(frame: np.ndarray, detections: list[Detection], zones=()) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.5, w / 1200)
    for z in zones:
        cv2.rectangle(out, (int(z[0] * w), int(z[1] * h)), (int(z[2] * w), int(z[3] * h)), (150, 150, 150), 1)
    for d in detections:
        x1, y1, x2, y2 = (int(v * s) for v, s in zip(d.box, (w, h, w, h)))
        colour = COLOURS[d.category]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, max(2, int(2 * scale)))
        cv2.putText(out, f"{d.category} {d.confidence:.2f}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, colour, max(1, int(2 * scale)), cv2.LINE_AA)
    return out
