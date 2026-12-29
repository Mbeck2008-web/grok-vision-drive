#!/usr/bin/env python3
"""Side-camera lane lines still complete the lane pair that carries a stop sign.

The sweep injects a stop sign 4 m ahead. When side lines changed, the planner
built no route and the stop-sign brake disappeared, although the forward
camera lines were identical.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception.detect import Detection  # noqa: E402
from python.perception.pipeline import ModularPerception  # noqa: E402


class _D:
    name = "seq"

    def detect(self, _b):
        return [Detection("stop_sign", 0.9, (100, 100, 140, 140), x=1.5, y=4.0)]


def _brake(frame: int) -> tuple[str, str]:
    path = ROOT / "tests" / "fixtures" / "gt_run9" / f"frame_{frame:06d}.jpg"
    img = cv2.imread(str(path))
    assert img is not None, path
    img = img.copy()
    img[:28, :420] = (30, 30, 32)
    main = cv2.resize(img[:, 504:664], (256, 192))
    perc = ModularPerception(allow_synthetic=False, detector_id="empty")
    perc.set_detector(_D(), [])
    for _ in range(3):
        t = perc.tick(main, stitch_bgr=img, ego_speed_mps=8.0, dt_s=0.1)
    return str(t.planner["aeb"]), str(t.planner["stop_reason"])


def test_stop_sign_brakes_on_gt_run9() -> None:
    bad = {}
    for frame in (13, 89, 277, 294):
        got = _brake(frame)
        if got != ("brake", "stop_sign"):
            bad[frame] = got
    assert not bad, bad


if __name__ == "__main__":
    test_stop_sign_brakes_on_gt_run9()
    print("test_lane_side_stop_sign: OK")
