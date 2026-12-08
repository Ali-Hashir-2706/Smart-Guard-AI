"""Starts and stops camera workers."""
import threading
from pathlib import Path

from ..detection.adaptive import AdaptiveConfig
from ..detection.pipeline import DetectionPipeline
from ..detection.temporal import TemporalConfig
from .worker import CameraWorker


class CameraManager:
    def __init__(self, detector, temporal: TemporalConfig, upload_dir: Path,
                 process_fps: float, on_event, on_calibrated, max_active: int = 8):
        self.detector, self.temporal, self.upload_dir = detector, temporal, upload_dir
        self.process_fps, self.max_active = process_fps, max_active
        self.on_event, self.on_calibrated = on_event, on_calibrated
        self.workers: dict[int, CameraWorker] = {}
        self._lock = threading.RLock()

    def start(self, camera: dict) -> None:
        with self._lock:
            self.stop(camera["id"])
            if sum(w.is_alive() for w in self.workers.values()) >= self.max_active:
                raise RuntimeError(f"At most {self.max_active} cameras can run at once")
            pipeline = DetectionPipeline(self.detector, self.temporal,
                                         AdaptiveConfig.from_dict(camera.get("adaptive")))
            worker = CameraWorker(camera, pipeline, self.upload_dir, self.process_fps,
                                  self.on_event, self.on_calibrated)
            self.workers[camera["id"]] = worker
            worker.start()

    def stop(self, camera_id: int) -> None:
        with self._lock:
            worker = self.workers.pop(camera_id, None)
        if worker:
            worker.stop()
            worker.join(timeout=8)

    def stop_all(self) -> None:
        for camera_id in list(self.workers):
            self.stop(camera_id)

    def get(self, camera_id: int) -> CameraWorker | None:
        return self.workers.get(camera_id)
