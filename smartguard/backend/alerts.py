"""Persist confirmed events with a snapshot. The dashboard polls for 'new' ones.

To add SMS / e-mail / siren output, register a function in `listeners`.
"""
import logging
import secrets
from pathlib import Path

import cv2

from .db import Database

log = logging.getLogger("smartguard.alerts")


class AlertService:
    def __init__(self, db: Database, snapshot_dir: Path, detector_name: str):
        self.db, self.snapshot_dir, self.detector_name = db, snapshot_dir, detector_name
        self.listeners: list = []

    def record(self, camera: dict, event, frame, video_time: float | None) -> int:
        name = f"{secrets.token_hex(12)}.jpg"
        if not cv2.imwrite(str(self.snapshot_dir / name), frame):
            log.error("Could not save snapshot")
            name = None
        event_id = self.db.add_event(
            camera_id=camera["id"], camera_name=camera["name"], category=event.category,
            confidence=event.confidence, video_time=video_time, frames_hit=event.frames_hit,
            latency_s=round(event.latency_s, 3), snapshot=name, detector=self.detector_name)
        log.warning("ALERT #%s %s on %s (%.2f)", event_id, event.category, camera["name"], event.confidence)
        for listener in self.listeners:
            try:
                listener(event_id, camera, event)
            except Exception:
                log.exception("Alert listener failed")
        return event_id
