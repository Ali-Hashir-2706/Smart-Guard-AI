"""Create a synthetic cartoon 'flame' clip to try the product in demo mode.

    python research/make_demo_video.py demo_fire.mp4
"""
import sys

import cv2
import numpy as np


def make(path: str, seconds: int = 30, fps: int = 20, onset: float = 8.0):
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    if not writer.isOpened():
        raise SystemExit("Could not create the video file")
    for i in range(seconds * fps):
        frame = np.full((480, 640, 3), 55, np.uint8)
        cv2.rectangle(frame, (0, 340), (640, 480), (70, 70, 70), -1)
        for x in (40, 480):
            cv2.rectangle(frame, (x, 150), (x + 120, 340), (60, 80, 100), -1)
        cv2.putText(frame, "SYNTHETIC DEMO CLIP", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        t = i / fps
        if t >= onset:
            grow = min(1.0, 0.4 + (t - onset) / 10)
            for colour, size in (((0, 90, 255), 1.0), ((0, 210, 255), 0.5)):
                points = np.array([[320 - 70 * grow * size, 360], [320 - 25 * grow * size, 360 - rng.uniform(70, 110) * grow * size],
                                   [320, 360 - rng.uniform(120, 180) * grow * size],
                                   [320 + 30 * grow * size, 360 - rng.uniform(60, 120) * grow * size], [320 + 70 * grow * size, 360]])
                cv2.fillPoly(frame, [points.astype(np.int32)], colour)
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_fire.mp4"
    make(out)
    print(f"Wrote {out} (flame appears at 8 s)")
