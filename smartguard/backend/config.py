"""Settings, all overridable with SMARTGUARD_* environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"SMARTGUARD_{name}", default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    weights: str = field(default_factory=lambda: _env("WEIGHTS", ""))
    device: str = field(default_factory=lambda: _env("DEVICE", ""))
    imgsz: int = field(default_factory=lambda: int(_env("IMGSZ", "640")))
    process_fps: float = field(default_factory=lambda: float(_env("PROCESS_FPS", "5")))
    window: int = field(default_factory=lambda: int(_env("WINDOW", "10")))
    min_hits: int = field(default_factory=lambda: int(_env("MIN_HITS", "6")))
    cooldown_s: float = field(default_factory=lambda: float(_env("COOLDOWN_S", "30")))
    admin_password: str = field(default_factory=lambda: _env("ADMIN_PASSWORD", ""))
    secure_cookie: bool = field(default_factory=lambda: _env("SECURE_COOKIE", "0") == "1")
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "300")))
    results_dir: Path = field(default_factory=lambda: Path(_env("RESULTS_DIR", str(ROOT / "research" / "results"))))
    frontend_dir: Path = ROOT / "frontend" / "dist"
