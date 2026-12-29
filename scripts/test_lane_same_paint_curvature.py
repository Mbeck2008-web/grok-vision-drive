#!/usr/bin/env python3
"""Pin the legacy fallback when matching paint masks give the adaptive route more curvature."""
from __future__ import annotations

import sys
import traceback
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.perception import lanes  # noqa: E402
from python.planning import path_predictor  # noqa: E402


def _fit(conf: float) -> lanes.LaneResult:
    return lanes.LaneResult(
        conf=conf,
        lanes_bev=[
            [{"x": x, "y": y} for y in (4.0, 8.0, 10.0, 20.0)]
            for x in (-1.7, 1.7)
        ],
        curvature=0.0,
    )


def _check(name, want, *, shared=50, adaptive_curv=0.02, legacy_curv=0.01,
           adaptive_route=True, legacy_route=True):
    """Run estimate_lanes with exactly 100 union pixels inside the ROI."""
    img = np.zeros((10, 200, 3), dtype=np.uint8)
    roi = lanes.lane_roi_mask(10, 200, 0.40)
    inside = list(zip(*np.nonzero(roi)))
    outside = list(zip(*np.nonzero(roi == 0)))
    assert len(inside) >= 100 and len(outside) >= 20
    inside = inside[:100]
    a = np.zeros((10, 200), dtype=np.uint8)
    b = np.zeros((10, 200), dtype=np.uint8)
    for i, (y, x) in enumerate(inside):
        if i < shared or i % 2 == 0:
            a[y, x] = 255
        if i < shared or i % 2 == 1:
            b[y, x] = 255
    # Paint outside the ROI must not change the overlap ratio.
    for y, x in outside[:20]:
        a[y, x] = 255
        b[y, x] = 255
    union = np.count_nonzero((a | b) & roi)
    overlap = np.count_nonzero((a & b) & roi)
    assert union == 100 and overlap == shared, (name, union, overlap)
    assert overlap / union == shared / 100.0

    adaptive = _fit(0.91 if adaptive_route else 0.41)
    legacy = _fit(0.82 if legacy_route else 0.32)
    # The rule must use planner curvature, not the image-slope hint.
    adaptive.curvature = -100.0
    legacy.curvature = 100.0

    def fit(_bgr, _far, _roi, *, legacy: bool):
        return legacy_result if legacy else adaptive

    legacy_result = legacy

    def predict(*, lanes_bev, lane_conf, curvature, tracks, ego_speed_mps):
        assert ego_speed_mps == 8.0
        if lanes_bev is adaptive.lanes_bev:
            routed, curv = adaptive_route, adaptive_curv
        else:
            assert lanes_bev is legacy.lanes_bev
            routed, curv = legacy_route, legacy_curv
        return SimpleNamespace(
            curvature=curv,
            drivable=routed,
            path_ego=[{"x": 0.0, "y": float(y)} for y in (4, 8, 10, 12, 20)] if routed else [],
        )

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(lanes, "_fit_forward_lanes", side_effect=fit))
        stack.enter_context(mock.patch.object(lanes, "lane_paint_mask", side_effect=lambda _b: a.copy()))
        stack.enter_context(mock.patch.object(lanes, "_side_rear_paint_mask", side_effect=lambda _b: b.copy()))
        stack.enter_context(mock.patch.object(path_predictor, "predict_path", side_effect=predict))
        assert lanes._has_lane_route(adaptive) is adaptive_route
        assert lanes._has_lane_route(legacy) is legacy_route
        got = lanes.estimate_lanes(img)

    expected = adaptive if want == "adaptive" else legacy
    tag = "adaptive" if want == "adaptive" else "fallback"
    assert got is expected and lanes.lane_fit_path(got) == tag, (
        name, "want", want,
        "got", "adaptive" if got is adaptive else "legacy" if got is legacy else "other",
        "tag", lanes.lane_fit_path(got),
    )


def test_overlap_boundary() -> None:
    _check("overlap 0.49", "adaptive", shared=49)
    assert 50 / 100 == 0.5
    _check("overlap 0.50", "legacy", shared=50)
    _check("overlap 0.51", "legacy", shared=51)


def test_low_overlap_keeps_adaptive() -> None:
    _check("low overlap", "adaptive", shared=10)
    _check("zero overlap", "adaptive", shared=0)


def test_adaptive_curvature_not_greater_keeps_adaptive() -> None:
    _check("adaptive straighter", "adaptive", adaptive_curv=0.01, legacy_curv=0.02)
    _check("adaptive straight", "adaptive", adaptive_curv=0.0, legacy_curv=0.0)


def test_equal_curvature_magnitude_keeps_adaptive() -> None:
    for ac, lc in ((0.02, 0.02), (-0.02, -0.02), (-0.02, 0.02), (0.02, -0.02)):
        _check(f"equal magnitude {ac} {lc}", "adaptive", adaptive_curv=ac, legacy_curv=lc)


def test_negative_curvature_uses_magnitude() -> None:
    _check("negative adaptive bends more", "legacy", adaptive_curv=-0.02, legacy_curv=0.01)
    _check("negative legacy bends more", "adaptive", adaptive_curv=0.01, legacy_curv=-0.02)
    _check("both negative adaptive bends more", "legacy", adaptive_curv=-0.02, legacy_curv=-0.01)
    _check("both negative legacy bends more", "adaptive", adaptive_curv=-0.01, legacy_curv=-0.02)
    _check("positive adaptive bends more", "legacy", adaptive_curv=0.02, legacy_curv=0.01)


def test_unrouted_fit_fails_closed() -> None:
    # An unrouted fit skips this rule, but the earlier fail-closed gates still
    # return the legacy fit. They must never keep an uncorroborated adaptive route.
    for name, ar, lr in (
        ("adaptive unrouted", False, True),
        ("legacy unrouted", True, False),
        ("neither routed", False, False),
    ):
        for shared in (10, 50):
            for ac in (0.02, 0.0):
                with mock.patch.object(
                    lanes, "_same_paint_but_adaptive_bends_more",
                    wraps=lanes._same_paint_but_adaptive_bends_more,
                ) as rule:
                    _check(f"{name} overlap={shared / 100:.2f} curvature={ac}", "legacy",
                           shared=shared, adaptive_curv=ac,
                           adaptive_route=ar, legacy_route=lr)
                    assert rule.call_count == 0, (name, "new rule evaluated without both routes")


if __name__ == "__main__":
    tests = [
        test_overlap_boundary,
        test_low_overlap_keeps_adaptive,
        test_adaptive_curvature_not_greater_keeps_adaptive,
        test_equal_curvature_magnitude_keeps_adaptive,
        test_negative_curvature_uses_magnitude,
        test_unrouted_fit_fails_closed,
    ]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception:
            failed += 1
            print(f"{test.__name__}: FAIL")
            traceback.print_exc(file=sys.stdout)
        else:
            print(f"{test.__name__}: OK")
    if failed:
        print(f"test_lane_same_paint_curvature: {failed} failed")
        sys.exit(1)
    print("test_lane_same_paint_curvature: OK")
