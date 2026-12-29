#!/usr/bin/env python3
"""Recorded rain frames must keep a forward lane route and the stop-sign brake."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception.lanes import estimate_lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "lane_rain_fallback"


def test_rain_keeps_lane_route_and_stop_sign() -> None:
    # Frame 41: adaptive fit is empty. Frame 61: adaptive fit is non-empty
    # but does not give the planner a lane pair.
    bad = {}
    for frame in (41, 61):
        path = FIXTURES / f"rain_{frame:06d}.png"
        img = cv2.imread(str(path))
        assert img is not None, path
        lr = estimate_lanes(img)
        p = predict_path(
            lanes_bev=lr.lanes_bev,
            lane_conf=lr.conf,
            curvature=lr.curvature,
            tracks=[],
            signs=[{"cls": "stop_sign", "x": 1.5, "y": 4.0, "conf": 0.9}],
            ego_speed_mps=8.0,
        )
        got = (bool(p.path_ego), p.lane_source, p.aeb, p.stop_reason)
        if got != (True, "pair", "brake", "stop_sign"):
            bad[frame] = got
    assert not bad, bad


if __name__ == "__main__":
    test_rain_keeps_lane_route_and_stop_sign()
    print("test_lane_rain_fallback: OK")
