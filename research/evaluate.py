"""Image-level evaluation of one model on one test set.

    python research/evaluate.py --weights runs/smartguard/baseline/weights/best.pt \
        --data datasets/prepared/data.yaml --dataset public-test \
        --negatives datasets/prepared/negatives/test

Writes research/results/<model>__<dataset>.json, shown on the System page.
Run every compared model on the same hardware.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from smartguard.detection.detector import YoloDetector

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--dataset", required=True, help="label for this test set")
    p.add_argument("--negatives", type=Path, help="folder of images with no fire or smoke")
    p.add_argument("--model-name")
    p.add_argument("--conf", type=float, default=0.35, help="operating threshold for FPR and speed")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    from ultralytics import YOLO

    detector = YoloDetector(a.weights, a.conf, a.imgsz, a.device)
    metrics = YOLO(a.weights).val(data=a.data, split="test", imgsz=a.imgsz, device=a.device, verbose=False)
    precision, recall = float(metrics.box.mp), float(metrics.box.mr)
    weights = Path(a.weights).resolve()
    # Ultralytics saves every run as <run>/weights/best.pt, so name results after the run.
    name = a.model_name or (weights.parents[1].name if weights.parent.name == "weights" else weights.stem)
    result = {
        "type": "detection_eval", "model": name, "dataset": a.dataset,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "per_class_map50_95": {metrics.names[int(c)]: float(v) for c, v in zip(metrics.box.ap_class_index, metrics.box.ap)},
        "size_mb": detector.size_mb, "conf": a.conf, "imgsz": a.imgsz,
        "hardware": f"{platform.platform()} device={a.device or 'auto'}",
        "false_positive_rate": None, "latency_ms": None, "fps": None,
    }
    if a.negatives:
        images = sorted(x for x in a.negatives.rglob("*") if x.suffix.lower() in EXTENSIONS)
        if not images:
            raise SystemExit(f"No images in {a.negatives}")
        detector.detect(cv2.imread(str(images[0])))  # warm-up
        flagged, times = 0, []
        for path in images:
            frame = cv2.imread(str(path))
            if frame is None:
                raise SystemExit(f"Unreadable image: {path}")
            start = time.perf_counter()
            flagged += bool(detector.detect(frame))
            times.append((time.perf_counter() - start) * 1000)
        latency = sum(times) / len(times)
        result.update(false_positive_rate=flagged / len(images), negative_images=len(images),
                      latency_ms=latency, fps=1000 / latency)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{name}__{a.dataset}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), f"\nSaved {path}")


if __name__ == "__main__":
    main()
