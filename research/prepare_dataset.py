"""Merge YOLO-format datasets: remap classes, remove near-duplicates, split
without leakage, and keep held-out environments completely separate.

    python research/prepare_dataset.py research/sources.yaml
"""
import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASSES = ["fire", "smoke"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash(image: np.ndarray) -> int:
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


class DuplicateIndex:
    """Finds hashes within `distance` bits. With distance+1 bands, two such
    hashes must agree exactly on at least one band."""

    def __init__(self, distance: int):
        self.distance = distance
        self.buckets = defaultdict(list)
        n = distance + 1
        self.bands = [(64 * i // n, 64 * (i + 1) // n) for i in range(n)]

    def check_and_add(self, h: int, name: str):
        keys = [(i, (h >> lo) & ((1 << (hi - lo)) - 1)) for i, (lo, hi) in enumerate(self.bands)]
        for key in keys:
            for other, other_name in self.buckets.get(key, ()):
                if bin(h ^ other).count("1") <= self.distance:
                    return other_name
        for key in keys:
            self.buckets[key].append((h, name))
        return None


def remap(label_text: str, mapping: dict, where: str) -> list[str]:
    lines = []
    for line in label_text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{where}: expected 'class cx cy w h', got: {line}")
        cls = int(float(parts[0]))
        if cls not in mapping:
            raise ValueError(f"{where}: class id {cls} is not in the map (use 'ignore' to drop it)")
        values = [float(v) for v in parts[1:]]
        if not all(0 <= v <= 1 for v in values) or values[2] <= 0 or values[3] <= 0:
            raise ValueError(f"{where}: box outside 0..1 or empty: {line}")
        if mapping[cls] != "ignore":
            lines.append(" ".join([str(CLASSES.index(mapping[cls])), *parts[1:]]))
    return lines


def split_for(group: str, val: float, test: float) -> str:
    x = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < test else "val" if x < test + val else "train"


def prepare(config_path: Path, distance: int = 4) -> dict:
    config = yaml.safe_load(config_path.read_text())
    base = config_path.parent
    out = (base / config["output"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output folder is not empty: {out}")
    index, stats = DuplicateIndex(distance), Counter()
    holdouts = []
    # Held-out sources first, so a duplicate is removed from training, not from the test.
    for source in sorted(config["sources"], key=lambda s: not s.get("holdout", False)):
        name, images = source["name"], base / source["images"]
        if not images.is_dir():
            raise SystemExit(f"{name}: image folder not found: {images}")
        holdout = source.get("holdout", False)
        if holdout:
            holdouts.append(name)
        for path in sorted(p for p in images.rglob("*") if p.suffix.lower() in EXTENSIONS):
            relative = path.relative_to(images)
            if source.get("negatives"):
                lines = []
            else:
                label = (base / source["labels"] / relative).with_suffix(".txt")
                if not label.is_file():
                    stats[f"{name}: skipped, no label file"] += 1
                    continue
                lines = remap(label.read_text(), source.get("map", {}), str(label))
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                stats[f"{name}: skipped, unreadable"] += 1
                continue
            if index.check_and_add(dhash(image), str(path)):
                stats[f"{name}: skipped, near-duplicate"] += 1
                continue
            if holdout:
                split = f"holdout_{name}"
            else:
                match = re.search(source["group_regex"], path.stem) if source.get("group_regex") else None
                group = match.group(1) if match else relative.as_posix()
                split = split_for(f"{name}/{group}", config.get("val_fraction", 0.1), config.get("test_fraction", 0.1))
            stem = f"{name}_{hashlib.sha256(relative.as_posix().encode()).hexdigest()[:8]}_{path.stem}"
            image_dir, label_dir = out / "images" / split, out / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, image_dir / (stem + path.suffix.lower()))
            (label_dir / (stem + ".txt")).write_text("".join(f"{x}\n" for x in lines))
            if not lines and (split == "test" or holdout):
                negative_dir = out / "negatives" / split
                negative_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, negative_dir / (stem + path.suffix.lower()))
            stats[f"{name}: {split}"] += 1

    def data_yaml(file: str, test_split: str):
        (out / file).write_text(yaml.safe_dump({
            "path": str(out), "train": "images/train", "val": "images/val",
            "test": f"images/{test_split}", "names": dict(enumerate(CLASSES))}, sort_keys=False))

    out.mkdir(parents=True, exist_ok=True)
    data_yaml("data.yaml", "test")
    for name in holdouts:
        data_yaml(f"data_{name}.yaml", f"holdout_{name}")
    (out / "summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True))
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--distance", type=int, default=4, help="max differing hash bits for a duplicate")
    args = parser.parse_args()
    for key, count in sorted(prepare(args.config, args.distance).items()):
        print(f"{count:7d}  {key}")
