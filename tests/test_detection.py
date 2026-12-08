import numpy as np
import pytest

from smartguard.detection.adaptive import AdaptiveConfig, AdaptiveFilter, Calibrator
from smartguard.detection.detector import DemoDetector, create_detector
from smartguard.detection.temporal import TemporalConfig, TemporalVerifier
from smartguard.detection.types import Detection, iou

BOX = (0.4, 0.4, 0.6, 0.6)
FAR = (0.0, 0.0, 0.1, 0.1)


def fire(box=BOX, conf=0.8):
    return Detection("fire", conf, box)


def feed(verifier, sequence):
    return [e for t, dets in enumerate(sequence) for e in verifier.update(dets, float(t))]


def test_iou():
    assert iou(BOX, BOX) == pytest.approx(1)
    assert iou(BOX, FAR) == 0


def test_persistent_detection_alerts_once_with_latency():
    events = feed(TemporalVerifier(TemporalConfig(5, 3)), [[fire()]] * 20)
    assert len(events) == 1
    assert events[0].frames_hit == 3 and events[0].latency_s == 2


def test_flicker_and_jumping_boxes_do_not_alert():
    verifier = TemporalVerifier(TemporalConfig(5, 3))
    assert feed(verifier, [[fire()], [], [], [], [], []] * 4) == []
    jumping = [[fire((x / 10, 0, x / 10 + 0.05, 0.05))] for x in range(9)]
    assert feed(TemporalVerifier(TemporalConfig(5, 3)), jumping) == []


def test_gaps_within_window_are_tolerated():
    assert len(feed(TemporalVerifier(TemporalConfig(5, 3)), [[fire()], [], [fire()], [], [fire()]])) == 1


def test_cooldown_delays_second_alert():
    verifier = TemporalVerifier(TemporalConfig(1, 1, cooldown_s=5))
    events = feed(verifier, [[fire()]] + [[fire(FAR)]] * 8)
    assert [e.confirmed_at for e in events] == [0, 5]


def test_invalid_temporal_config():
    with pytest.raises(ValueError):
        TemporalConfig(3, 4)


def test_thresholds_and_zones():
    f = AdaptiveFilter(AdaptiveConfig(fire_threshold=0.5, ignore_zones=[[0.3, 0.3, 0.7, 0.7]]))
    kept, suppressed = f.apply([fire(conf=0.4), fire(), fire((0.8, 0.8, 0.9, 0.9))])
    assert len(kept) == 1
    assert [reason for _, reason in suppressed] == ["below_threshold", "ignore_zone"]


def test_calibration_suppresses_look_alikes_but_not_strong_or_elsewhere():
    calibrator = Calibrator(min_count=3)
    for _ in range(3):
        calibrator.add([fire(conf=0.5)])
    calibrator.add([fire(FAR, 0.9)])  # seen once: not learned
    regions = calibrator.result()
    assert len(regions) == 1
    f = AdaptiveFilter(AdaptiveConfig(learned_regions=regions))
    kept, suppressed = f.apply([fire(conf=0.55), fire(conf=0.9), fire(FAR, 0.55)])
    assert [d.confidence for d in kept] == [0.9, 0.55] and len(suppressed) == 1


def test_demo_detector_and_broken_weights():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert DemoDetector().detect(frame) == []
    frame[100:300, 200:400] = (0, 120, 255)
    assert DemoDetector().detect(frame)[0].category == "fire"
    with pytest.raises(FileNotFoundError):
        create_detector("missing.pt")
