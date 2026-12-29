#!/usr/bin/env python3
"""Uncorroborated gained adaptive routes must fail closed to the legacy fit.

When the adaptive paint mask produces a planner route on a frame where the
high-recall legacy fit has no route (a "gained route"), estimate_lanes must
fail closed and return the legacy fit marked "fallback" regardless of lateral
offset (no knife-edge cutoff). When both fits corroborate a route and the
adaptive route stays near center, the adaptive fit is kept.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.perception import lanes  # noqa: E402
from python.perception.lanes import LaneResult, estimate_lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402
from test_lane_fallback_identity import adaptive_road, encoded, load_base  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "lane_gained_offset"


def _x_pred(res: LaneResult) -> float:
    plan = predict_path(
        lanes_bev=res.lanes_bev,
        lane_conf=res.conf,
        curvature=res.curvature,
        tracks=[],
        ego_speed_mps=8.0,
    )
    if not plan.path_ego:
        return 0.0
    pt = min(plan.path_ego, key=lambda p: abs(float(p.get("y", 0.0)) - 10.0))
    return float(pt.get("x", 0.0))


def test_gained_offset_matches_main() -> None:
    base = json.loads((FIXTURES / "baseline.json").read_text())
    assert len(base) == 9, sorted(base)
    failed = []
    for name, want in sorted(base.items()):
        img = cv2.imread(str(FIXTURES / name))
        assert img is not None, name
        got = _x_pred(estimate_lanes(img))
        match_main = abs(got - float(want["main_x_pred_10m"])) <= 0.02
        near_gt = abs(got - float(want["x_gt_10m"])) <= 0.3
        ok = match_main or near_gt
        print(
            f"{name}: x10={got:.4f} main={want['main_x_pred_10m']} "
            f"gt={want['x_gt_10m']:.4f} head_before={want['head_x_pred_10m']} "
            f"{'OK' if ok else 'FAIL'}"
        )
        if not ok:
            failed.append(name)
    assert not failed, "gained offset still wrong: " + ", ".join(failed)
    print(f"gained offset matches main or GT: {len(base)} frames")


def test_gained_route_always_falls_back_regardless_of_offset() -> None:
    """Every gained adaptive route fails closed to fallback, even at small or zero offset.

    Recorded fixtures span 0.247 m (clip015_000152), 0.530 m (clip_000_000265),
    and 0.542 m (clip015_000095). Plus a synthetic centered (0.0 m) gained route.
    """
    recorded = (
        "clip015_000152.png",
        "clip_000_000265.png",
        "clip015_000095.png",
    )
    for name in recorded:
        img = cv2.imread(str(FIXTURES / name))
        assert img is not None, name
        adaptive = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=False)
        legacy = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=True)
        assert lanes._has_lane_route(adaptive), name
        assert not lanes._has_lane_route(legacy), name
        out = lanes.estimate_lanes(img)
        src = lanes.lane_fit_path(out)
        print(f"{name}: adaptive_x={lanes._route_x_at(adaptive):.4f} src={src}")
        assert src == "fallback", (name, src)
        assert encoded(out) == encoded(legacy), (name, "not identical to legacy fit")

    # Synthetic centered (x = 0.0 m) gained route: adaptive has a clean 3.4 m lane
    # straddling ego, legacy has no route. Must still fail closed to fallback.
    centered_adaptive = LaneResult(
        conf=0.95,
        lanes_bev=[
            [{"x": -1.7, "y": 4.0}, {"x": -1.7, "y": 20.0}],
            [{"x": 1.7, "y": 4.0}, {"x": 1.7, "y": 20.0}],
        ],
        curvature=0.0,
    )
    empty_legacy = LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)
    assert lanes._has_lane_route(centered_adaptive)
    rx = lanes._route_x_at(centered_adaptive)
    assert rx is not None and abs(rx) <= 1e-6
    assert not lanes._has_lane_route(empty_legacy)

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    with mock.patch.object(
        lanes,
        "_fit_forward_lanes",
        side_effect=lambda _bgr, _far, _roi, *, legacy: empty_legacy if legacy else centered_adaptive,
    ):
        out = lanes.estimate_lanes(dummy)
    assert out is empty_legacy
    assert lanes.lane_fit_path(out) == "none", lanes.lane_fit_path(out)

    unrouted_legacy = LaneResult(
        conf=0.4,
        lanes_bev=[[{"x": -1.7, "y": 4.0}, {"x": -1.7, "y": 20.0}]],
        curvature=0.0,
    )
    assert not lanes._has_lane_route(unrouted_legacy)
    with mock.patch.object(
        lanes,
        "_fit_forward_lanes",
        side_effect=lambda _bgr, _far, _roi, *, legacy: unrouted_legacy if legacy else centered_adaptive,
    ):
        out2 = lanes.estimate_lanes(dummy)
    assert out2 is unrouted_legacy
    assert lanes.lane_fit_path(out2) == "fallback", lanes.lane_fit_path(out2)
    print("gained route always falls back (0.0 m, 0.247 m, 0.530 m, 0.542 m): OK")


def test_gained_route_fallback_is_byte_identical_to_main() -> None:
    """Dropped gained routes must be byte-identical to main 20ba050."""
    base = load_base("python/perception/lanes.py")
    for name in ("clip015_000152.png", "clip_000_000265.png", "clip015_000095.png"):
        img = cv2.imread(str(FIXTURES / name))
        assert img is not None, name
        got = lanes.estimate_lanes(img.copy())
        want = base.estimate_lanes(img.copy())
        assert encoded(got) == encoded(want), (name, encoded(got), encoded(want))
    print("gained route fallback byte-identical to 20ba050: OK")


def test_corroborated_adaptive_route_is_kept() -> None:
    """When both adaptive and legacy have a route and adaptive stays centered, keep adaptive."""
    img = adaptive_road()
    ad = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=False)
    lg = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=True)
    assert lanes._has_lane_route(ad) and lanes._has_lane_route(lg)
    out = lanes.estimate_lanes(img)
    assert lanes.lane_fit_path(out) == "adaptive", lanes.lane_fit_path(out)
    assert encoded(out) == encoded(ad)
    print("corroborated adaptive route kept: OK")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_gained_offset_matches_main()
    test_gained_route_always_falls_back_regardless_of_offset()
    test_gained_route_fallback_is_byte_identical_to_main()
    test_corroborated_adaptive_route_is_kept()
    print("test_lane_gained_offset: OK")
