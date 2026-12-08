"""Camera source validation and opening."""
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2

KINDS = ("file", "stream", "webcam")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def validate_source(kind: str, source: str, upload_dir: Path) -> str:
    """Return the canonical source string, or raise ValueError."""
    if kind == "webcam":
        if not source.isdigit() or int(source) > 16:
            raise ValueError("Webcam source must be a device number such as 0")
        return source
    if kind == "stream":
        parts = urlsplit(source)
        if parts.scheme not in ("rtsp", "rtsps", "http", "https") or not parts.hostname:
            raise ValueError("Stream source must be an rtsp:// or http(s):// URL")
        return source
    if kind == "file":
        # Only files uploaded through the app; never arbitrary server paths.
        if source != Path(source).name or not (upload_dir / source).is_file():
            raise ValueError("Upload the video first")
        return source
    raise ValueError(f"Unknown source type: {kind}")


def mask_source(source: str) -> str:
    """Hide credentials in stream URLs before showing or logging them."""
    if "://" not in source:
        return source
    parts = urlsplit(source)
    netloc = parts.netloc.rsplit("@", 1)
    if len(netloc) == 2:
        parts = parts._replace(netloc="***@" + netloc[1])
    query = re.sub(r"(?i)(pass(word)?|pwd|token|key|auth)=[^&]*", r"\1=***", parts.query)
    return urlunsplit(parts._replace(query=query))


def open_capture(kind: str, source: str, upload_dir: Path) -> cv2.VideoCapture:
    if kind == "webcam":
        return cv2.VideoCapture(int(source))
    if kind == "file":
        return cv2.VideoCapture(str(upload_dir / source))
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
