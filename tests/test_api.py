import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from research.make_demo_video import make
from smartguard.backend.app import create_app
from smartguard.backend.config import Settings
from smartguard.video.sources import mask_source, validate_source

PASSWORD = "test-password-123"


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", weights="", admin_password=PASSWORD, process_fps=10,
                    window=5, min_hits=3, results_dir=tmp_path / "results")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def sign_in(client, password=PASSWORD):
    return client.post("/api/login", json={"username": "admin", "password": password})


@pytest.mark.parametrize("path", ["/api/me", "/api/cameras", "/api/events", "/api/system",
                                  "/api/events/export.csv", "/api/events/1/snapshot", "/api/cameras/1/frame"])
def test_requires_sign_in(client, path):
    assert client.get(path).status_code == 401


def test_login_logout_and_rate_limit(client):
    assert sign_in(client, "wrong").status_code == 401
    assert sign_in(client).status_code == 200
    assert client.get("/api/me").json()["demo_mode"] is True
    client.post("/api/logout")
    assert client.get("/api/me").status_code == 401
    codes = [sign_in(client, "wrong").status_code for _ in range(10)]
    assert codes[-1] == 429


def test_source_validation(tmp_path):
    for kind, source in [("file", "../../etc/passwd"), ("stream", "/etc/passwd"),
                         ("stream", "file:///etc/passwd"), ("webcam", "x"), ("other", "1")]:
        with pytest.raises(ValueError):
            validate_source(kind, source, tmp_path)
    masked = mask_source("rtsp://user:secret@10.0.0.2:554/a?token=abc")
    assert "secret" not in masked and "abc" not in masked


def test_bad_uploads(client):
    sign_in(client)
    assert client.post("/api/uploads", files={"file": ("a.exe", b"x")}).status_code == 400
    assert client.post("/api/uploads", files={"file": ("a.mp4", b"not video")}).status_code == 400
    assert client.post("/api/analyze/image", files={"file": ("a.jpg", b"")}).status_code == 400


def test_image_analysis(client):
    sign_in(client)
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[100:300, 200:400] = (0, 120, 255)
    data = cv2.imencode(".png", frame)[1].tobytes()
    body = client.post("/api/analyze/image", files={"file": ("a.png", data)}).json()
    assert body["detections"][0]["category"] == "fire" and body["image"].startswith("data:image/jpeg")


def test_video_to_alert_to_report(client, tmp_path):
    sign_in(client)
    video = tmp_path / "clip.mp4"
    make(str(video), seconds=4, onset=1.0)
    source = client.post("/api/uploads", files={"file": ("clip.mp4", video.read_bytes())}).json()["source"]
    camera = client.post("/api/cameras", json={"name": "=Gate", "kind": "file", "source": source}).json()
    assert client.post(f"/api/cameras/{camera['id']}/start").status_code == 200
    deadline = time.time() + 20
    while time.time() < deadline:
        state = client.get("/api/cameras").json()[0]["status"]["state"]
        if state in ("finished", "error"):
            break
        time.sleep(0.2)
    assert state == "finished"
    events = client.get("/api/events").json()["events"]
    fires = [e for e in events if e["category"] == "fire"]
    assert len(fires) == 1 and 1.0 <= fires[0]["video_time"] < 2.5
    assert client.get(f"/api/events/{fires[0]['id']}/snapshot").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/cameras/{camera['id']}/frame").status_code == 200
    assert client.patch(f"/api/events/{fires[0]['id']}", json={"status": "false_alarm"}).status_code == 200
    assert client.patch(f"/api/events/{fires[0]['id']}", json={"status": "nope"}).status_code == 400
    report = client.get("/api/events/export.csv?status=false_alarm").text
    assert "false_alarm" in report and "'=Gate" in report
    zones = {"fire_threshold": 0.5, "smoke_threshold": 0.5, "ignore_zones": [[0, 0, 1, 1]]}
    assert client.put(f"/api/cameras/{camera['id']}/adaptive", json=zones).status_code == 200
    zones["ignore_zones"] = [[1, 1, 0, 0]]
    assert client.put(f"/api/cameras/{camera['id']}/adaptive", json=zones).status_code == 422
    client.delete(f"/api/cameras/{camera['id']}")
    assert client.get("/api/events").json()["total"] == len(events)  # history kept
