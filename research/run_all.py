"""One command: download, prepare and train.

    python research/run_all.py --name indoor            (needs requirements-ml.txt and a GPU)
    python research/run_all.py --name indoor --model yolov8n.pt --epochs 50
Extra flags for get_data.py: --commercial-only, --force
"""
import argparse
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="indoor")
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--epochs", default="100")
    p.add_argument("--device", default=None)
    p.add_argument("--commercial-only", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    get = [sys.executable, str(here / "get_data.py")] + (["--commercial-only"] if a.commercial_only else []) + (["--force"] if a.force else [])
    subprocess.run(get, check=True)
    data = (here / ".." / "datasets" / "prepared" / "data.yaml").resolve()
    train = [sys.executable, str(here / "train.py"), "--data", str(data), "--model", a.model, "--name", a.name, "--epochs", a.epochs]
    subprocess.run(train + (["--device", a.device] if a.device else []), check=True)
    print(f"\nWeights: runs/smartguard/{a.name}/weights/best.pt")


if __name__ == "__main__":
    main()
