"""One thread per camera: read frames, sample, detect, publish."""
import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from ..detection.adaptive import Calibrator
from ..detection.pipeline import DetectionPipeline, annotate
from .sources import open_capture

log = logging.getLogger("smartguard.video")


class CameraWorker(threading.Thread):
    def __init__(self, camera: dict, pipeline: DetectionPipeline, upload_dir: Path,
                 process_fps: float, on_event, on_calibrated):
        super().__init__(daemon=True, name=f"camera-{camera['id']}")
        self.camera, self.pipeline, self.upload_dir = camera, pipeline, upload_dir
        self.process_fps = process_fps
        self.on_event, self.on_calibrated = on_event, on_calibrated
        self.state = "starting"
        self.error = ""
        self.processed = self.suppressed = 0
        self.last_frame_at: float | None = None
        self._jpeg: bytes | None = None
        self._times: deque = deque(maxlen=30)
        self._inference: deque = deque(maxlen=30)
        self._stop_event = threading.Event()
        self._calibration_s: float | None = None
        self._calibration_end: float | None = None

    # ---- control (called from API threads) ----
    def stop(self):
        self._stop_event.set()

    def start_calibration(self, seconds: float):
        self._calibration_s = seconds

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    def status(self) -> dict:
        times = list(self._times)
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
        inference = list(self._inference)
        return {
            "state": self.state, "error": self.error, "processed_frames": self.processed,
            "suppressed_detections": self.suppressed, "fps": round(fps, 1),
            "inference_ms": round(sum(inference) / len(inference), 1) if inference else None,
            "last_frame_at": self.last_frame_at,
        }

    # ---- thread ----
    def run(self):
        backoff = 1.0
        is_file = self.camera["kind"] == "file"
        try:
            while not self._stop_event.is_set():
                cap = open_capture(self.camera["kind"], self.camera["source"], self.upload_dir)
                if cap.isOpened():
                    self.error = ""
                    if self._consume(cap, is_file):
                        backoff = 1.0
                cap.release()
                if self._stop_event.is_set():
                    break
                if is_file:
                    self.state = "finished" if self.processed else "error"
                    self.error = "" if self.processed else "Could not read the video file"
                    return
                self.state, self.error = "reconnecting", "No video from source"
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2, 30.0)
            self.state = "offline"
        except Exception as exc:  # surface failures on the dashboard
            log.exception("Camera %s failed", self.camera["id"])
            self.state, self.error = "error", f"{type(exc).__name__} while processing video"

    def _consume(self, cap, is_file: bool) -> bool:
        """Process until the source ends. Files are paced at their own frame rate
        and use video time; live sources use wall-clock time and drop frames."""
        interval = 1.0 / self.process_fps
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1 <= video_fps <= 240:
            video_fps = 25.0
        started, next_due, index, got = time.monotonic(), 0.0, 0, False
        while not self._stop_event.is_set():
            if not cap.grab():
                return got
            now = index / video_fps if is_file else time.monotonic()
            index += 1
            if now < next_due:
                continue
            # Fixed schedule keeps the average rate right; reset if we fall behind.
            next_due = next_due + interval if now - next_due < interval else now + interval
            if is_file:
                delay = started + now - time.monotonic()
                if delay > 0 and self._stop_event.wait(delay):
                    break
            ok, frame = cap.retrieve()
            if not ok:
                return got
            got = True
            self._process(frame, now, now if is_file else None)
        return got

    def _process(self, frame, t: float, video_time: float | None):
        if self._calibration_s is not None:
            self.pipeline.calibrator = Calibrator()
            self._calibration_end = time.monotonic() + self._calibration_s
            self._calibration_s = None
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
        result = self.pipeline.process(frame, t)
        self.processed += 1
        self.suppressed += len(result.suppressed)
        self.last_frame_at = time.time()
        self._times.append(time.monotonic())
        self._inference.append(result.inference_ms)
        image = annotate(frame, result.detections, self.pipeline.filter.config.ignore_zones)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self._jpeg = encoded.tobytes()
        for event in result.events:
            snapshot = annotate(frame, result.detections)
            self.on_event(self.camera, event, snapshot, video_time)
        if self.pipeline.calibrator is not None:
            self.state = "calibrating"
            if time.monotonic() >= self._calibration_end:
                regions = self.pipeline.calibrator.result()
                self.pipeline.filter.config.learned_regions = regions
                self.pipeline.calibrator = None
                self.on_calibrated(self.camera["id"], regions)
        else:
            self.state = "online"
