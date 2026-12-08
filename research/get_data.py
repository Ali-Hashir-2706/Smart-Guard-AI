"""Download indoor fire/smoke datasets, check their labels and prepare them for training.

    python research/get_data.py                       download + prepare everything in datasets.yaml
    python research/get_data.py --preview indoor_zenodo   crop sheets to see what each class id is
    python research/get_data.py --commercial-only     leave out non-commercial sources
    python research/get_data.py --force               rebuild datasets/prepared

Accepts YOLO .txt labels (boxes or polygons) and Pascal VOC .xml labels.
"""
import argparse
import hashlib
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import CLASSES, prepare  # noqa: E402

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEEP = IMAGES | {".txt", ".xml", ".yaml", ".yml", ".names"}
NAME_FILES = {"data.yaml", "data.yml", "dataset.yaml", "classes.txt", "obj.names", "labels.txt"}
MAX_FILES, MAX_UNPACKED = 200_000, 20 * 1024**3


class NeedMap(Exception):
    pass


# ---------------- download ----------------
def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, max_bytes: int, checks: dict) -> None:
    def verified() -> bool:
        return all(digest(target, a) == v.lower() for a, v in checks.items())

    if target.is_file() and verified():
        print(f"  have {target.name}")
        return
    if target.is_file():
        print(f"  {target.name} failed its checksum; downloading again")
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "SmartGuard-AI/2.0"})
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                if total > max_bytes:
                    raise SystemExit(f"{url} is {total / 1e9:.1f} GB, above the limit of {max_bytes / 1e9:.1f} GB. "
                                     "Check the link, or raise max_download_gb in datasets.yaml.")
                done, shown = 0, 0.0
                while chunk := response.read(1 << 20):
                    done += len(chunk)
                    if done > max_bytes:
                        raise SystemExit(f"Download of {url} passed the size limit; stopped.")
                    out.write(chunk)
                    if time.time() - shown > 3:
                        shown = time.time()
                        print(f"  {target.name}: {done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""), flush=True)
            part.replace(target)
            if not verified():
                target.unlink()
                raise SystemExit(f"{target.name} does not match its expected checksum. The file on the host may "
                                 f"have changed; check {url} in a browser.")
            print(f"  downloaded {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
            return
        except SystemExit:
            part.unlink(missing_ok=True)
            raise
        except Exception as exc:  # network errors: retry
            part.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"could not download {url}: {exc}") from exc
            print(f"  attempt {attempt} failed ({exc}); retrying")
            time.sleep(3 * attempt)


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract only images, labels and class-name files; refuse unsafe paths."""
    if (dest / ".done").is_file():
        return
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    root, unpacked, count = dest.resolve(), 0, 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or Path(info.filename).suffix.lower() not in KEEP:
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                continue  # symlink
            path = (dest / info.filename).resolve()
            if root not in path.parents:
                raise ValueError(f"{archive.name} contains an unsafe path: {info.filename}")
            count += 1
            unpacked += info.file_size
            if count > MAX_FILES or unpacked > MAX_UNPACKED:
                raise ValueError(f"{archive.name} is unreasonably large when unpacked")
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, path.open("wb") as out:
                shutil.copyfileobj(src, out)
    (dest / ".done").write_text("ok")


# ---------------- find and read labels ----------------
def read_names(folder: Path) -> dict | None:
    for path in sorted(folder.rglob("*")):
        if path.name.lower() not in NAME_FILES:
            continue
        try:
            if path.suffix in (".yaml", ".yml"):
                names = (yaml.safe_load(path.read_text()) or {}).get("names")
                if isinstance(names, list):
                    return dict(enumerate(map(str, names)))
                if isinstance(names, dict):
                    return {int(k): str(v) for k, v in names.items()}
            else:
                return dict(enumerate(l.strip() for l in path.read_text().splitlines() if l.strip()))
        except (OSError, ValueError, yaml.YAMLError, AttributeError):
            continue
    return None


def find_label(image: Path, by_stem: dict) -> Path | None:
    for ext in (".txt", ".xml"):
        if image.with_suffix(ext).is_file():
            return image.with_suffix(ext)
    parts = list(image.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() in ("images", "image", "imgs", "jpegimages"):
            for label_dir in ("labels", "label", "annotations", "annotation"):
                for ext in (".txt", ".xml"):
                    candidate = Path(*parts[:i], label_dir, *parts[i + 1:-1], image.stem + ext)
                    if candidate.is_file():
                        return candidate
            break
    return by_stem.get(image.stem)


def read_boxes(path: Path) -> list[tuple]:
    """Return [(class key, cx, cy, w, h)] with normalised coordinates."""
    if path.suffix == ".xml":
        import xml.etree.ElementTree as ET

        root = ET.parse(path).getroot()
        W, H = (float(root.findtext(f"size/{k}") or 0) for k in ("width", "height"))
        if not W or not H:
            raise ValueError(f"{path.name}: no image size in the XML")
        boxes = []
        for obj in root.iter("object"):
            b = [float(obj.findtext(f"bndbox/{k}") or "nan") for k in ("xmin", "ymin", "xmax", "ymax")]
            boxes.append(((obj.findtext("name") or "").strip().lower(),
                          (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H))
        return boxes
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        values = [float(v) for v in parts[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
        elif len(values) >= 6 and len(values) % 2 == 0:  # segmentation polygon
            xs, ys = values[0::2], values[1::2]
            cx, cy, w, h = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
        else:
            raise ValueError(f"{path.name}: cannot read label line: {line}")
        boxes.append((int(float(parts[0])), cx, cy, w, h))
    return boxes


def category_of(key, source_map: dict, names: dict | None) -> str:
    if key in source_map:
        return source_map[key]
    if str(key) in source_map:
        return source_map[str(key)]
    name = names.get(key) if isinstance(key, int) and names else key if isinstance(key, str) else None
    if name:
        low = str(name).lower()
        if "smoke" in low:
            return "smoke"
        if "fire" in low or "flame" in low:
            return "fire"
    raise NeedMap(f"class {key!r}")


# ---------------- per source ----------------
def stage_source(source: dict, downloads: Path, raw: Path, stage: Path, max_bytes: int) -> dict:
    name = source["name"]
    source_map = {k: v for k, v in (source.get("map") or {}).items()}
    for v in source_map.values():
        if v not in (*CLASSES, "ignore"):
            raise SystemExit(f"{name}: map values must be fire, smoke or ignore, got {v!r}")
    stats = Counter()
    images_out, labels_out = stage / "images", stage / "labels"
    images_out.mkdir(parents=True)
    labels_out.mkdir()
    for number, archive in enumerate(source["archives"]):
        url, checks = (archive, {}) if isinstance(archive, str) else (archive["url"], {k: archive[k] for k in ("md5", "sha256") if k in archive})
        filename = f"{number}_{Path(url.split('?')[0]).name}"
        target = downloads / name / filename
        download(url, target, max_bytes, checks)
        folder = raw / name / filename
        safe_extract(target, folder)
        names = read_names(folder)
        labels = {p.stem: p for p in folder.rglob("*") if p.suffix in (".txt", ".xml") and p.name.lower() not in NAME_FILES}
        for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGES):
            label = find_label(image, labels)
            if label is None:
                stats["images without a label file (skipped)"] += 1
                continue
            lines = []
            for key, cx, cy, w, h in read_boxes(label):
                category = category_of(key, source_map, names)
                if category == "ignore":
                    continue
                values = [min(1.0, max(0.0, v)) for v in (cx, cy, w, h)]
                if values[2] <= 0 or values[3] <= 0:
                    stats["empty boxes dropped"] += 1
                    continue
                lines.append(f"{CLASSES.index(category)} " + " ".join(f"{v:.6f}" for v in values))
                stats[f"{category} boxes"] += 1
            stem = f"{number}_{image.stem}"
            shutil.copy2(image, images_out / (stem + image.suffix.lower()))
            (labels_out / (stem + ".txt")).write_text("".join(l + "\n" for l in lines))
            stats["images"] += 1
            stats["images with no fire or smoke"] += not lines
    return dict(stats)


def preview(source: dict, downloads: Path, raw: Path, out_dir: Path, max_bytes: int) -> None:
    """Crop sheets per class id so a person can see what each id means."""
    name = source["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    for number, archive in enumerate(source["archives"]):
        url = archive if isinstance(archive, str) else archive["url"]
        checks = {} if isinstance(archive, str) else {k: archive[k] for k in ("md5", "sha256") if k in archive}
        filename = f"{number}_{Path(url.split('?')[0]).name}"
        download(url, downloads / name / filename, max_bytes, checks)
        folder = raw / name / filename
        safe_extract(downloads / name / filename, folder)
        print(f"{name}: class-name file says: {read_names(folder) or 'none found'}")
        labels = {p.stem: p for p in folder.rglob("*") if p.suffix in (".txt", ".xml") and p.name.lower() not in NAME_FILES}
        for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGES):
            label = find_label(image, labels)
            for key, cx, cy, w, h in (read_boxes(label) if label else []):
                if len(seen.setdefault(key, [])) < 24 and w * h > 0.01:
                    seen[key].append((image, cx, cy, w, h))
    for key, items in seen.items():
        tiles = []
        for image, cx, cy, w, h in items:
            im = cv2.imdecode(np.fromfile(str(image), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            H, W = im.shape[:2]
            crop = im[max(0, int((cy - h / 2) * H)):int((cy + h / 2) * H), max(0, int((cx - w / 2) * W)):int((cx + w / 2) * W)]
            if crop.size:
                tiles.append(cv2.resize(crop, (160, 160)))
        while tiles and len(tiles) % 6:
            tiles.append(np.zeros((160, 160, 3), np.uint8))
        if tiles:
            sheet = out_dir / f"{name}_class_{re.sub(r'[^A-Za-z0-9_-]', '_', str(key))}.jpg"
            cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
            print(f"  class {key!r}: look at {sheet}")
    print(f'Then set  map: {{<id>: fire, <id>: smoke}}  for "{name}" in research/datasets.yaml.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "datasets.yaml")
    p.add_argument("--preview", metavar="SOURCE", help="make class crop sheets for one source and stop")
    p.add_argument("--only", nargs="+", metavar="SOURCE", help="use only these sources")
    p.add_argument("--commercial-only", action="store_true", help="skip sources marked noncommercial")
    p.add_argument("--force", action="store_true", help="delete and rebuild the prepared dataset")
    a = p.parse_args()
    config = yaml.safe_load(a.config.read_text())
    base = a.config.parent
    datasets = (base / config["output"]).resolve().parent
    downloads, raw, staging = datasets / "_downloads", datasets / "_raw", datasets / "_staged"
    max_bytes = int(float(config.get("max_download_gb", 3)) * 1e9)
    sources = {s["name"]: s for s in config["sources"]}

    if a.preview:
        if a.preview not in sources:
            raise SystemExit(f"Unknown source {a.preview}. Choose from: {', '.join(sources)}")
        preview(sources[a.preview], downloads, raw, datasets / "_preview", max_bytes)
        return

    chosen = [s for s in config["sources"] if (not a.only or s["name"] in a.only)
              and not (a.commercial_only and s.get("noncommercial"))]
    prepared = (base / config["output"]).resolve()
    if prepared.exists() and any(prepared.iterdir()):
        if not a.force:
            raise SystemExit(f"{prepared} already exists. Add --force to rebuild it.")
        shutil.rmtree(prepared)
    shutil.rmtree(staging, ignore_errors=True)

    used, skipped, notes = [], {}, {}
    for source in chosen:
        print(f"\n{source['name']}: {source.get('description', '')}")
        try:
            notes[source["name"]] = stage_source(source, downloads, raw, staging / source["name"], max_bytes)
            used.append(source)
        except NeedMap as exc:
            reason = (f"{exc} has no known meaning. Run  python research/get_data.py --preview {source['name']}  "
                      "and set `map:` in research/datasets.yaml")
            skipped[source["name"]] = reason
        except (RuntimeError, ValueError, zipfile.BadZipFile) as exc:
            skipped[source["name"]] = str(exc)
        if source["name"] in skipped:
            if not source.get("optional"):
                raise SystemExit(f"\nRequired source {source['name']} failed: {skipped[source['name']]}")
            print(f"  SKIPPED (optional): {skipped[source['name']]}")
            shutil.rmtree(staging / source["name"], ignore_errors=True)
    if not any(not s.get("holdout") for s in used):
        raise SystemExit("No training data is available. See the messages above.")

    sources_yaml = staging / "sources.yaml"
    sources_yaml.write_text(yaml.safe_dump({
        "output": str(prepared), "val_fraction": config.get("val_fraction", 0.1),
        "test_fraction": config.get("test_fraction", 0.1),
        "sources": [{"name": s["name"], "images": str(staging / s["name"] / "images"),
                     "labels": str(staging / s["name"] / "labels"), "map": {0: "fire", 1: "smoke"},
                     **({"holdout": True} if s.get("holdout") else {})} for s in used]}))
    print("\nPreparing: removing near-duplicates and splitting...")
    for key, count in sorted(prepare(sources_yaml).items()):
        print(f"{count:7d}  {key}")
    notice = ["# Dataset attribution and licences", "",
              "Keep this file with any model trained on these datasets.", ""]
    for s in used:
        notice += [f"## {s['name']}", s.get("description", ""), f"- Licence: {s.get('license', 'not stated')}",
                   f"- Please cite: {s.get('citation', 'see the dataset page')}", ""]
    (datasets / "ATTRIBUTION.md").write_text("\n".join(notice))
    shutil.rmtree(staging, ignore_errors=True)
    print("\nPer-source label summary:")
    for name, stats in notes.items():
        print(f"  {name}: " + ", ".join(f"{v} {k}" for k, v in stats.items()))
    for name, reason in skipped.items():
        print(f"  {name}: SKIPPED. {reason}")
    if any(s.get("noncommercial") for s in used):
        print("\nNOTE: a non-commercial dataset was used. Models trained on it must not be sold. "
              "Use --commercial-only to leave it out.")
    print(f"\nTrain with:  python research/train.py --data {prepared / 'data.yaml'} --model yolov8s.pt --name indoor")


if __name__ == "__main__":
    main()
