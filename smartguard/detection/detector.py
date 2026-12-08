"""Detector implementations and factory.

YoloDetector  - real model: any Ultralytics YOLO weights with fire/smoke classes.
DemoDetector  - colour/motion heuristic so the product runs before a model is
                trained. It is NOT a fire detector and must never be reported
                in research results.
"""
import threading
from pathlib import Path

import cv2
import numpy as np

from .types import Detection


class YoloDetector:
    mode = "yolo"

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640, device: str | None = None):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Model weights not found: {path}")
        from ultralytics import YOLO  # optional dependency: requirements-ml.txt

        # .pt files are Python pickles: only load weights you trained or trust.
        self.model = YOLO(str(path))
        self.class_map = {}
        for idx, name in self.model.names.items():
            if str(name).strip().lower() in ("fire", "flame"):
                self.class_map[int(idx)] = "fire"
            elif str(name).strip().lower() == "smoke":
                self.class_map[int(idx)] = "smoke"
        if not self.class_map:
            raise ValueError(
                f"{path.name} has no 'fire' or 'smoke' class (classes: {list(self.model.names.values())[:8]}...). "
                "Train a fire/smoke model first (research/train.py)."
            )
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.name = path.name
        self.size_mb = round(path.stat().st_size / 1e6, 2)
        self._lock = threading.Lock()  # one model shared by all camera threads

    def new_session(self) -> "YoloDetector":
        return self  # stateless per frame

    def detect(self, frame: np.ndarray, conf: float | None = None) -> list[Detection]:
        with self._lock:
            result = self.model.predict(
                frame, conf=conf or self.conf, imgsz=self.imgsz, device=self.device, verbose=False
            )[0]
        out = []
        for cls, score, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxyn.tolist()):
            category = self.class_map.get(int(cls))
            if category:
                out.append(Detection(category, round(float(score), 3), tuple(float(v) for v in box)))
        return out


class DemoDetector:
    mode = "demo"
    name = "demo-heuristic (not a trained model)"
    size_mb = 0.0
    device = "cpu"

    def __init__(self):
        self._background = None

    def new_session(self) -> "DemoDetector":
        return DemoDetector()  # background model is per camera

    def detect(self, frame: np.ndarray, conf: float | None = None) -> list[Detection]:
        small = cv2.resize(frame, (320, 240))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        fire = cv2.inRange(hsv, (0, 120, 200), (35, 255, 255))
        out = self._boxes(fire, "fire")

        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
        if self._background is None:
            self._background = gray
            return out
        moved = (np.abs(gray - self._background) > 18).astype(np.uint8) * 255
        greyish = cv2.inRange(hsv, (0, 0, 80), (180, 60, 235))
        out += self._boxes(cv2.bitwise_and(moved, greyish), "smoke")
        cv2.accumulateWeighted(gray, self._background, 0.02)
        return [d for d in out if d.confidence >= (conf or 0.25)]

    @staticmethod
    def _boxes(mask: np.ndarray, category: str) -> list[Detection]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = mask.shape
        found = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            area = cv2.contourArea(c)
            if area < 0.006 * w * h:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            score = min(0.95, 0.4 + 0.5 * area / (bw * bh))
            found.append(Detection(category, round(score, 3), (x / w, y / h, (x + bw) / w, (y + bh) / h)))
        return found


def create_detector(weights: str | None, conf: float = 0.25, imgsz: int = 640, device: str | None = None):
    """Real model when weights are configured; the demo heuristic otherwise.
    A configured but broken weights path raises instead of silently degrading."""
    if weights:
        return YoloDetector(weights, conf, imgsz, device)
    return DemoDetector()
