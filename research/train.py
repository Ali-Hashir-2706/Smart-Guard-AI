"""Train or fine-tune a detector. Run on a GPU (for example Google Colab).

    python research/train.py --data datasets/prepared/data.yaml --model yolov8s.pt --name baseline
    python research/train.py --data datasets/prepared/data.yaml --model yolov8n.pt --name light
    python research/train.py --data datasets/prepared/data.yaml --model research/yolov8-mobilenetv3.yaml --name mobilenet
"""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from ultralytics import YOLO

    YOLO(a.model).train(data=a.data, epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
                        device=a.device, seed=a.seed, project=str(Path("runs/smartguard").resolve()), name=a.name)


if __name__ == "__main__":
    main()
