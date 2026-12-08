"""Compare per-frame alerts, temporal verification, and temporal + calibration
on labelled videos, using the same pipeline as the product.

    python research/evaluate_video.py research/videos.csv --weights best.pt

CSV columns: camera, video, label (hazard|safe), onset_s (hazard only: second
at which fire/smoke first becomes visible), calibration_video (optional, a
different SAFE recording from the same camera). Paths are relative to the CSV.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from smartguard.detection.adaptive import AdaptiveConfig, Calibrator
from smartguard.detection.detector import create_detector
from smartguard.detection.pipeline import DetectionPipeline
from smartguard.detection.temporal import TemporalConfig


def frames(path: Path, process_fps: float):
    """Yield (video time, frame) at about process_fps, then ('end', duration)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    index, next_due = 0, 0.0
    while cap.grab():
        t = index / fps
        index += 1
        if t + 1e-9 >= next_due:
            next_due += 1 / process_fps
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame
    cap.release()
    if not index:
        raise SystemExit(f"No frames in {path}")
    yield "end", index / fps


def calibrate(detector, path: Path, fps: float, conf: float) -> list:
    session, calibrator = detector.new_session(), Calibrator()
    for t, frame in frames(path, fps):
        if t != "end":
            calibrator.add(session.detect(frame, min(conf, 0.25)))
    return calibrator.result()


def run(detector, rows, base: Path, a) -> dict:
    variants = {
        "per_frame": (TemporalConfig(1, 1, cooldown_s=a.cooldown), False),
        "temporal": (TemporalConfig(a.window, a.min_hits, cooldown_s=a.cooldown), False),
        "temporal_adaptive": (TemporalConfig(a.window, a.min_hits, cooldown_s=a.cooldown), True),
    }
    cache, report = {}, {}
    for variant, (temporal, adaptive) in variants.items():
        hazards = detected = false_alarms = 0
        safe_seconds, delays, details = 0.0, [], []
        for row in rows:
            config = AdaptiveConfig(fire_threshold=a.conf, smoke_threshold=a.conf)
            calibration = (row.get("calibration_video") or "").strip()
            if adaptive and calibration:
                if (base / calibration).resolve() == (base / row["video"]).resolve():
                    raise SystemExit("calibration_video must differ from the test video")
                if calibration not in cache:
                    cache[calibration] = calibrate(detector, base / calibration, a.fps, a.conf)
                config.learned_regions = cache[calibration]
            pipeline = DetectionPipeline(detector, temporal, config)
            alerts, duration = [], 0.0
            for t, frame in frames(base / row["video"], a.fps):
                if t == "end":
                    duration = frame
                else:
                    alerts += [e.confirmed_at for e in pipeline.process(frame, t).events]
            if row["label"] == "hazard":
                onset = float(row["onset_s"])
                hazards += 1
                # An alert before onset is false. Cooldown can mask a later true alert.
                true = [x for x in alerts if x >= onset]
                false_alarms += len(alerts) - len(true)
                safe_seconds += onset
                if true:
                    detected += 1
                    delays.append(min(true) - onset)
            elif row["label"] == "safe":
                false_alarms += len(alerts)
                safe_seconds += duration
            else:
                raise SystemExit(f"label must be hazard or safe, got {row['label']!r}")
            details.append({"video": row["video"], "label": row["label"], "alert_times_s": alerts})
        report[variant] = {
            "hazard_videos": hazards, "detected": detected,
            "event_recall": detected / hazards if hazards else None,
            "false_alarms": false_alarms, "safe_hours": safe_seconds / 3600,
            "false_alarms_per_hour": false_alarms / (safe_seconds / 3600) if safe_seconds else None,
            "mean_delay_s": sum(delays) / len(delays) if delays else None,
            "max_delay_s": max(delays) if delays else None,
            "videos": details,
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--weights", help="omit to smoke-test the script with the demo heuristic")
    p.add_argument("--fps", type=float, default=5)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--min-hits", type=int, default=6)
    p.add_argument("--cooldown", type=float, default=30)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "video_eval.json")
    a = p.parse_args()
    with a.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    detector = create_detector(a.weights, conf=a.conf)
    report = {"type": "video_eval", "detector": detector.name, "settings": {
        "fps": a.fps, "window": a.window, "min_hits": a.min_hits, "cooldown_s": a.cooldown, "conf": a.conf},
        "variants": run(detector, rows, a.csv.parent, a)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    for name, r in report["variants"].items():
        print(f"{name:18s} detected {r['detected']}/{r['hazard_videos']}  false alarms {r['false_alarms']}  "
              f"mean delay {r['mean_delay_s']}")
    if detector.mode == "demo":
        print("DEMO DETECTOR: these numbers are not research results.")
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
