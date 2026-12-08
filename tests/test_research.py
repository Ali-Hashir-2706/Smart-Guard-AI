import argparse

import cv2
import numpy as np
import pytest
import yaml

from research.evaluate_video import run
from research.make_demo_video import make
from research.prepare_dataset import prepare, remap
from smartguard.detection.detector import DemoDetector


def test_remap():
    assert remap("0 .5 .5 .1 .1\n2 .5 .5 .1 .1", {0: "smoke", 2: "ignore"}, "x") == ["1 .5 .5 .1 .1"]
    with pytest.raises(ValueError):
        remap("3 .5 .5 .1 .1", {0: "fire"}, "x")


def test_prepare_removes_duplicates_from_training_not_holdout(tmp_path):
    rng = np.random.default_rng(1)
    shared = rng.integers(0, 255, (64, 64), np.uint8)
    for name, images in {"public": [shared] + [rng.integers(0, 255, (64, 64), np.uint8) for _ in range(20)],
                         "local": [shared]}.items():
        (tmp_path / name / "images").mkdir(parents=True)
        (tmp_path / name / "labels").mkdir()
        for i, image in enumerate(images):
            cv2.imwrite(str(tmp_path / name / "images" / f"{i}.png"), image)
            (tmp_path / name / "labels" / f"{i}.txt").write_text("0 .5 .5 .2 .2\n")
    sources = [{"name": n, "images": f"{n}/images", "labels": f"{n}/labels", "map": {0: "fire"},
                "holdout": n == "local"} for n in ("public", "local")]
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"output": "out", "sources": sources}))
    stats = prepare(tmp_path / "s.yaml")
    assert stats["local: holdout_local"] == 1 and stats["public: skipped, near-duplicate"] == 1
    assert (tmp_path / "out" / "data_local.yaml").is_file()


def test_video_evaluation(tmp_path):
    make(str(tmp_path / "fire.mp4"), seconds=4, onset=1.0)
    make(str(tmp_path / "safe.mp4"), seconds=3, onset=99)
    rows = [{"video": "fire.mp4", "label": "hazard", "onset_s": "1.0"},
            {"video": "safe.mp4", "label": "safe", "onset_s": ""}]
    args = argparse.Namespace(fps=5, window=5, min_hits=3, cooldown=30, conf=0.35)
    report = run(DemoDetector(), rows, tmp_path, args)
    assert report["temporal"]["detected"] == 1
    assert report["temporal"]["mean_delay_s"] >= report["per_frame"]["mean_delay_s"]
