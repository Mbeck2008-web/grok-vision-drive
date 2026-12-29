#!/usr/bin/env python3
"""Unrouted adaptive lines must not report confidence that main does not.

Breaker's counterexample is one faint line: main returns conf 0, and the
previous head returned conf 0.4 with no route. At engage that positive
confidence drives a centered path. The returned fit must match main.

The 53 recorded frames are the held-out clip_000 frames and clip015 tune
frames where 4d2cdf1c had conf > 0 while main had conf 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.perception import lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402
from test_lane_fallback_identity import encoded, load_base  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "lane_unrouted" / "counterexample_unrouted.png"
CLIPS = {
    "clip_000": Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/raw/main/000"),
    "clip015": Path("/workspace/rv-preview-run/clips/clip015/raw/main/000"),
}
FRAMES = {
    "clip_000": [109, 114, 123, 124, 128, 204, 206],
    "clip015": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 157],
}


def _routed(res) -> bool:
    plan = predict_path(
        lanes_bev=res.lanes_bev,
        lane_conf=res.conf,
        curvature=res.curvature,
        tracks=[],
        ego_speed_mps=8.0,
    )
    return bool(plan.drivable and plan.path_ego)


def test_breaker_unrouted_repro_matches_main() -> None:
    base = load_base("python/perception/lanes.py")
    img = cv2.imread(str(FIXTURE))
    assert img is not None, FIXTURE
    got = lanes.estimate_lanes(img.copy())
    want = base.estimate_lanes(img.copy())
    print(f"repro: head conf={got.conf} lines={len(got.lanes_bev)} main conf={want.conf} lines={len(want.lanes_bev)}")
    assert want.conf == 0.0, want.conf
    assert got.conf == 0.0, got.conf
    assert encoded(got) == encoded(want), (encoded(got), encoded(want))
    assert not _routed(got)
    print("breaker unrouted repro matches main: OK")


def test_53_unrouted_frames_match_main() -> None:
    base = load_base("python/perception/lanes.py")
    n = 0
    failed = []
    for clip, frames in FRAMES.items():
        for f in frames:
            path = CLIPS[clip] / f"{f:06d}.png"
            img = cv2.imread(str(path))
            assert img is not None, path
            got = lanes.estimate_lanes(img.copy())
            want = base.estimate_lanes(img.copy())
            same = encoded(got) == encoded(want)
            conf_ok = float(got.conf) == float(want.conf)
            route_ok = _routed(got) == _routed(want)
            n += 1
            if not (same and conf_ok and route_ok):
                failed.append((clip, f, got.conf, want.conf, _routed(got), _routed(want)))
    assert n == 53, n
    assert not failed, failed
    print(f"unrouted frames match main conf/route and bytes: {n}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_breaker_unrouted_repro_matches_main()
    test_53_unrouted_frames_match_main()
    print("test_lane_unrouted_main: OK")
