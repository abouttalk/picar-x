"""Repeat the four 40-frame bench trials without GPIO, camera or model weights."""

from inspect import signature

import numpy as np

import camera_bench as bench


def replay(case):
    # These are fabricated detections, not a model evaluation or a video.
    image = np.full((480, 640, 3), 116, dtype=np.uint8)
    if case != "flat":
        image[140:230, 195:214] = 239
    kwargs = {"image": image} if "image" in signature(bench.decode).parameters else {}
    tracker = bench.Tracker()
    count = 0
    for i in range(40):
        width, height, score = 80, 127, 0.72
        if case == "wide":
            width, height, score = 154, 154, 0.73
        if case == "dips":
            score = (0.652, 0.40, 0.38, 0.754, 0.27, 0.50)[i % 6]
        coords = (0.25, 0.25, 0.25 + width / 640, 0.25 + height / 480)
        outputs = [[[coords]], [[score]], [[0]], [[1]]]
        boxes, _, _ = bench.decode(outputs, (320, 320), **kwargs)
        tracker.step(boxes, i / 20)
        count += int(tracker.trusted)
    return count


if __name__ == "__main__":
    print(bench.__doc__.splitlines()[0])
    for name in ("wide", "flat", "dips", "steady"):
        print(f"{name:>8}  {replay(name):2d}/40")
