import hashlib
import io
import sys
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from research import get_data


def jpg(seed):
    rng = np.random.default_rng(seed)
    return cv2.imencode(".jpg", cv2.resize(rng.integers(0, 255, (8, 8, 3), np.uint8), (96, 96), interpolation=0))[1].tobytes()


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def run(tmp_path, monkeypatch, sources, *args):
    cfg = tmp_path / "research" / "datasets.yaml"
    cfg.parent.mkdir(exist_ok=True)
    cfg.write_text(yaml.safe_dump({"output": "../datasets/prepared", "sources": sources}))
    monkeypatch.setattr(sys, "argv", ["get_data", "--config", str(cfg), *args])
    get_data.main()
    return tmp_path / "datasets"


def source(name, zip_path, **extra):
    return {"name": name, "archives": [zip_path.as_uri()], **extra}


def yolo_zip(path, n=12, seed=0, names=None):
    files = {}
    for i in range(n):
        files[f"images/a{i}.jpg"] = jpg(seed * 100 + i)
        files[f"labels/a{i}.txt"] = "" if i == 0 else f"{i % 2} .5 .5 .3 .3\n"
    if names:
        files["data.yaml"] = yaml.safe_dump({"names": names})
    return make_zip(path, files)


def test_map_in_config_and_holdout(tmp_path, monkeypatch):
    train = yolo_zip(tmp_path / "t.zip", seed=1)
    # holdout source whose class 0 means smoke and class 1 means fire: must be swapped to 1 and 0
    files = {f"images/h{i}.jpg": jpg(200 + i) for i in range(6)}
    files.update({f"labels/h{i}.txt": "0 .5 .5 .3 .3\n" for i in range(6)})
    hold = make_zip(tmp_path / "h.zip", files)
    out = run(tmp_path, monkeypatch, [source("a", train, map={0: "fire", 1: "smoke"}, license="CC0"),
                                      source("b", hold, map={0: "smoke", 1: "fire"}, holdout=True)])
    assert (out / "prepared" / "data_b.yaml").is_file()
    assert "CC0" in (out / "ATTRIBUTION.md").read_text()
    firsts = {p.read_text().split()[0] for p in (out / "prepared" / "labels" / "holdout_b").glob("*.txt") if p.read_text().strip()}
    assert firsts == {"1"}


def test_class_names_file_maps_automatically(tmp_path, monkeypatch):
    z = yolo_zip(tmp_path / "t.zip", names=["Smoke", "Fire"])
    out = run(tmp_path, monkeypatch, [source("a", z)])
    assert (out / "prepared" / "data.yaml").is_file()


def test_unknown_classes_skip_optional_source_but_fail_required(tmp_path, monkeypatch, capsys):
    good = yolo_zip(tmp_path / "g.zip", seed=3)
    unknown = yolo_zip(tmp_path / "u.zip", seed=4)
    run(tmp_path, monkeypatch, [source("good", good, map={0: "fire", 1: "smoke"}), source("u", unknown, optional=True)])
    assert "--preview u" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, [source("u", unknown)], "--force")


def test_voc_xml_labels(tmp_path):
    xml = ("<annotation><size><width>96</width><height>96</height></size>"
           "<object><name>Fire</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object></annotation>")
    z = make_zip(tmp_path / "v.zip", {"JPEGImages/x.jpg": jpg(5), "Annotations/x.xml": xml})
    stats = get_data.stage_source({"name": "v", "archives": [z.as_uri()]}, tmp_path / "d", tmp_path / "r", tmp_path / "s", 10**9)
    assert stats["fire boxes"] == 1 and stats["images"] == 1


def test_polygon_labels_become_boxes(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n")
    (cx, cy, w, h) = get_data.read_boxes(f)[0][1:]
    assert (round(cx, 2), round(cy, 2), round(w, 2), round(h, 2)) == (0.4, 0.5, 0.4, 0.6)


def test_unsafe_zip_checksum_and_size_limit(tmp_path):
    evil = make_zip(tmp_path / "e.zip", {"../escape.jpg": b"x"})
    with pytest.raises(ValueError):
        get_data.safe_extract(evil, tmp_path / "out")
    assert not (tmp_path / "escape.jpg").exists()
    good = yolo_zip(tmp_path / "g.zip", n=2)
    with pytest.raises(SystemExit, match="checksum"):
        get_data.download(good.as_uri(), tmp_path / "dl" / "g.zip", 10**9, {"md5": "0" * 32})
    md5 = hashlib.md5(good.read_bytes()).hexdigest()
    get_data.download(good.as_uri(), tmp_path / "dl" / "g.zip", 10**9, {"md5": md5})
    with pytest.raises(SystemExit, match="limit"):
        get_data.download(good.as_uri(), tmp_path / "dl2" / "g.zip", 100, {})


def test_second_run_needs_force(tmp_path, monkeypatch):
    z = yolo_zip(tmp_path / "t.zip", seed=6)
    srcs = [source("a", z, map={0: "fire", 1: "smoke"})]
    run(tmp_path, monkeypatch, srcs)
    with pytest.raises(SystemExit, match="--force"):
        run(tmp_path, monkeypatch, srcs)
    run(tmp_path, monkeypatch, srcs, "--force")


def test_commercial_only_skips_noncommercial(tmp_path, monkeypatch):
    nc = yolo_zip(tmp_path / "n.zip", seed=7)
    ok = yolo_zip(tmp_path / "o.zip", seed=8)
    out = run(tmp_path, monkeypatch, [source("nc", nc, map={0: "fire", 1: "smoke"}, noncommercial=True),
                                      source("ok", ok, map={0: "fire", 1: "smoke"})], "--commercial-only")
    assert "## nc" not in (out / "ATTRIBUTION.md").read_text()
