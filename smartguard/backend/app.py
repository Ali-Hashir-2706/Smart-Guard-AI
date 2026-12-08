"""FastAPI application."""
import asyncio
import base64
import csv
import io
import json
import logging
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ..detection.adaptive import AdaptiveConfig, AdaptiveFilter
from ..detection.detector import create_detector
from ..detection.pipeline import annotate
from ..detection.temporal import TemporalConfig
from ..video.manager import CameraManager
from ..video.sources import VIDEO_EXTENSIONS, mask_source, validate_source
from . import auth
from .alerts import AlertService
from .config import Settings
from .db import REVIEW_STATUSES, Database

COOKIE = "smartguard_session"
log = logging.getLogger("smartguard")


class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class PasswordChange(BaseModel):
    current: str = Field(max_length=256)
    new: str = Field(max_length=256)


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    kind: str
    source: str = Field(min_length=1, max_length=500)


class AdaptiveIn(BaseModel):
    fire_threshold: float = Field(ge=0.05, le=0.95)
    smoke_threshold: float = Field(ge=0.05, le=0.95)
    ignore_zones: list[list[float]] = Field(max_length=20)
    clear_learned: bool = False

    @field_validator("ignore_zones")
    @classmethod
    def zones(cls, value):
        for z in value:
            if len(z) != 4 or not (0 <= z[0] < z[2] <= 1 and 0 <= z[1] < z[3] <= 1):
                raise ValueError("Each zone must be [x1, y1, x2, y2] within 0..1")
        return value


class Calibrate(BaseModel):
    seconds: float = Field(ge=5, le=600)


class Review(BaseModel):
    status: str


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    uploads = settings.data_dir / "uploads"
    snapshots = settings.data_dir / "snapshots"
    for d in (uploads, snapshots):
        d.mkdir(parents=True, exist_ok=True)

    db = Database(settings.data_dir / "smartguard.db")
    if not db.query("SELECT 1 FROM users LIMIT 1"):
        password = settings.admin_password or secrets.token_urlsafe(12)
        auth.set_password(db, "admin", password)
        if not settings.admin_password:
            print(f"\n  First run: sign in as  admin  with password  {password}\n"
                  "  It is shown only once. Change it on the System page.\n", flush=True)

    detector = create_detector(settings.weights or None, imgsz=settings.imgsz, device=settings.device or None)
    temporal = TemporalConfig(settings.window, settings.min_hits, cooldown_s=settings.cooldown_s)
    alerts = AlertService(db, snapshots, detector.name)

    def on_calibrated(camera_id: int, regions: list):
        camera = db.camera(camera_id)
        if camera:
            camera["adaptive"]["learned_regions"] = regions
            db.execute("UPDATE cameras SET adaptive=? WHERE id=?", (json.dumps(camera["adaptive"]), camera_id))

    manager = CameraManager(detector, temporal, uploads, settings.process_fps, alerts.record, on_calibrated)
    started_at = time.time()
    failures: dict[str, deque] = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(_app):
        for camera in db.cameras():
            # Live cameras resume after a restart; files are not replayed.
            if camera["enabled"] and camera["kind"] != "file":
                try:
                    manager.start(camera)
                except RuntimeError as exc:
                    log.warning("%s", exc)
        yield
        manager.stop_all()
        db.close()

    app = FastAPI(title="SmartGuard AI", version="2.0.0", lifespan=lifespan)
    app.state.db, app.state.manager, app.state.alerts = db, manager, alerts

    def current_user(request: Request) -> str:
        user = auth.user_for(db, request.cookies.get(COOKIE))
        if not user:
            raise HTTPException(401, "Sign in required")
        return user

    public = APIRouter(prefix="/api")
    api = APIRouter(prefix="/api", dependencies=[Depends(current_user)])

    # ---------- auth ----------
    @public.post("/login")
    def login(body: Login, request: Request, response: Response):
        ip = request.client.host if request.client else "?"
        recent = failures[ip]
        while recent and time.time() - recent[0] > 300:
            recent.popleft()
        if len(recent) >= 10:
            raise HTTPException(429, "Too many attempts. Wait five minutes.")
        token = auth.login(db, body.username, body.password)
        if not token:
            recent.append(time.time())
            raise HTTPException(401, "Wrong username or password")
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict",
                            secure=settings.secure_cookie, max_age=auth.SESSION_SECONDS)
        return {"username": body.username}

    @api.post("/logout")
    def logout(request: Request, response: Response):
        auth.logout(db, request.cookies[COOKIE])
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @api.get("/me")
    def me(user: str = Depends(current_user)):
        return {"username": user, "demo_mode": detector.mode == "demo"}

    @api.post("/password")
    def password(body: PasswordChange, user: str = Depends(current_user)):
        if not auth.login(db, user, body.current):
            raise HTTPException(400, "Current password is wrong")
        try:
            auth.set_password(db, user, body.new)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True}

    # ---------- uploads and cameras ----------
    @api.post("/uploads")
    def upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            raise HTTPException(400, f"Supported video types: {', '.join(sorted(VIDEO_EXTENSIONS))}")
        name = secrets.token_hex(12) + suffix
        target, size = uploads / name, 0
        with target.open("wb") as out:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > settings.max_upload_mb * 1_000_000:
                    out.close()
                    target.unlink()
                    raise HTTPException(413, f"Video is larger than {settings.max_upload_mb} MB")
                out.write(chunk)
        cap = cv2.VideoCapture(str(target))
        readable = cap.isOpened() and cap.read()[0]
        cap.release()
        if not readable:
            target.unlink()
            raise HTTPException(400, "That file could not be read as a video")
        return {"source": name}

    def view(camera: dict) -> dict:
        worker = manager.get(camera["id"])
        status = worker.status() if worker else {"state": "offline", "error": ""}
        return {**camera, "source": mask_source(camera["source"]), "status": status}

    def require_camera(camera_id: int) -> dict:
        camera = db.camera(camera_id)
        if not camera:
            raise HTTPException(404, "Camera not found")
        return camera

    @api.get("/cameras")
    def cameras():
        return [view(c) for c in db.cameras()]

    @api.post("/cameras", status_code=201)
    def add_camera(body: CameraIn):
        try:
            source = validate_source(body.kind, body.source.strip(), uploads)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        camera_id, _ = db.execute("INSERT INTO cameras (name, kind, source) VALUES (?,?,?)",
                                  (body.name.strip(), body.kind, source))
        return view(db.camera(camera_id))

    @api.delete("/cameras/{camera_id}")
    def delete_camera(camera_id: int):
        camera = require_camera(camera_id)
        manager.stop(camera_id)
        db.execute("DELETE FROM cameras WHERE id=?", (camera_id,))
        if camera["kind"] == "file" and not db.query("SELECT 1 FROM cameras WHERE source=?", (camera["source"],)):
            (uploads / camera["source"]).unlink(missing_ok=True)
        return {"ok": True}  # event history is kept

    @api.post("/cameras/{camera_id}/start")
    def start_camera(camera_id: int):
        camera = require_camera(camera_id)
        try:
            manager.start(camera)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        db.execute("UPDATE cameras SET enabled=1 WHERE id=?", (camera_id,))
        return view(db.camera(camera_id))

    @api.post("/cameras/{camera_id}/stop")
    def stop_camera(camera_id: int):
        require_camera(camera_id)
        manager.stop(camera_id)
        db.execute("UPDATE cameras SET enabled=0 WHERE id=?", (camera_id,))
        return view(db.camera(camera_id))

    @api.put("/cameras/{camera_id}/adaptive")
    def set_adaptive(camera_id: int, body: AdaptiveIn):
        camera = require_camera(camera_id)
        config = AdaptiveConfig.from_dict(camera["adaptive"])
        config.fire_threshold, config.smoke_threshold = body.fire_threshold, body.smoke_threshold
        config.ignore_zones = body.ignore_zones
        if body.clear_learned:
            config.learned_regions = []
        db.execute("UPDATE cameras SET adaptive=? WHERE id=?", (json.dumps(config.to_dict()), camera_id))
        worker = manager.get(camera_id)
        if worker:
            worker.pipeline.filter.config = config
        return view(db.camera(camera_id))

    @api.post("/cameras/{camera_id}/calibrate")
    def calibrate(camera_id: int, body: Calibrate):
        require_camera(camera_id)
        worker = manager.get(camera_id)
        if not worker or not worker.is_alive():
            raise HTTPException(409, "Start the camera before calibrating")
        worker.start_calibration(body.seconds)
        return {"ok": True}

    @api.get("/cameras/{camera_id}/frame")
    def frame(camera_id: int):
        worker = manager.get(camera_id)
        jpeg = worker.latest_jpeg() if worker else None
        if not jpeg:
            raise HTTPException(404, "No frame available")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.get("/cameras/{camera_id}/stream")
    async def stream(camera_id: int, request: Request):
        """MJPEG stream, for viewing one camera outside the dashboard."""
        require_camera(camera_id)
        token = request.cookies.get(COOKIE)

        async def frames():
            last = None
            while not await request.is_disconnected() and auth.user_for(db, token):
                worker = manager.get(camera_id)
                if not worker:
                    break
                jpeg = worker.latest_jpeg()
                if jpeg and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                if not worker.is_alive():
                    break
                await asyncio.sleep(0.1)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @api.post("/analyze/image")
    def analyze_image(file: UploadFile):
        data = file.file.read(20_000_001)
        if len(data) > 20_000_000:
            raise HTTPException(413, "Image is larger than 20 MB")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise HTTPException(400, "That file could not be read as an image")
        found, _ = AdaptiveFilter().apply(detector.new_session().detect(image))
        _, encoded = cv2.imencode(".jpg", annotate(image, found))
        return {"detections": [d.to_dict() for d in found], "detector": detector.name,
                "image": "data:image/jpeg;base64," + base64.b64encode(encoded).decode()}

    # ---------- events ----------
    @api.get("/events")
    def events(camera_id: int | None = None, category: str | None = None, status: str | None = None,
               since: float | None = None, until: float | None = None, limit: int = 50, offset: int = 0):
        rows, total = db.events(camera_id, category, status, since, until,
                                max(1, min(limit, 500)), max(0, offset))
        return {"events": rows, "total": total}

    @api.get("/events/export.csv")
    def export(camera_id: int | None = None, category: str | None = None, status: str | None = None,
               since: float | None = None, until: float | None = None):
        rows, _ = db.events(camera_id, category, status, since, until, limit=100_000)
        columns = ["id", "time_utc", "camera_id", "camera_name", "category", "confidence", "frames_hit",
                   "latency_s", "video_time", "status", "reviewed_by", "detector"]
        out = io.StringIO()
        writer = csv.DictWriter(out, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row["time_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(row["detected_at"]))
            for key in ("camera_name", "reviewed_by", "detector"):  # spreadsheet formula injection
                if str(row.get(key) or "").startswith(("=", "+", "-", "@", "\t", "\r")):
                    row[key] = "'" + row[key]
            writer.writerow(row)
        return Response(out.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=smartguard-events.csv"})

    @api.patch("/events/{event_id}")
    def review(event_id: int, body: Review, user: str = Depends(current_user)):
        if body.status not in REVIEW_STATUSES:
            raise HTTPException(400, f"Status must be one of {REVIEW_STATUSES}")
        _, changed = db.execute("UPDATE events SET status=?, reviewed_by=? WHERE id=?", (body.status, user, event_id))
        if not changed:
            raise HTTPException(404, "Event not found")
        return {"ok": True}

    @api.get("/events/{event_id}/snapshot")
    def snapshot(event_id: int):
        rows = db.query("SELECT snapshot FROM events WHERE id=?", (event_id,))
        path = snapshots / rows[0]["snapshot"] if rows and rows[0]["snapshot"] else None
        if not path or not path.is_file():
            raise HTTPException(404, "No snapshot")
        return FileResponse(path, media_type="image/jpeg")

    # ---------- system ----------
    @api.get("/system")
    def system():
        results = []
        if settings.results_dir.is_dir():
            for path in sorted(settings.results_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text())
                    if data.get("type") == "detection_eval":
                        results.append(data)
                except (OSError, ValueError, AttributeError):
                    log.warning("Skipping unreadable result file %s", path.name)
        counts = db.query("SELECT status, COUNT(*) AS n FROM events GROUP BY status")
        return {
            "detector": {"name": detector.name, "mode": detector.mode, "size_mb": detector.size_mb,
                         "device": getattr(detector, "device", None) or "auto"},
            "uptime_s": round(time.time() - started_at),
            "settings": {"process_fps": settings.process_fps, "window": temporal.window,
                         "min_hits": temporal.min_hits, "cooldown_s": temporal.cooldown_s},
            "active_cameras": sum(w.is_alive() for w in manager.workers.values()),
            "events_by_status": {r["status"]: r["n"] for r in counts},
            "evaluations": results,
        }

    app.include_router(public)
    app.include_router(api)
    if settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app
