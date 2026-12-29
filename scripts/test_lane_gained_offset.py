#!/usr/bin/env python3
"""A gained adaptive route with a large lateral offset must fall back to main.

On these nine clip015 frames, main (20ba050) predicts x=0 at 10 m and the
adaptive fit, which the previous fit cannot route, predicts a 0.5-1.6 m offset
that is more than 0.8 m from the ego-future path. The returned prediction must
match main, or be within 0.3 m of that ego-future path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception.lanes import estimate_lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "lane_gained_offset"


def _x_pred(lanes) -> float:
    plan = predict_path(
        lanes_bev=lanes.lanes_bev,
        lane_conf=lanes.conf,
        curvature=lanes.curvature,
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




def test_offset_threshold_boundary() -> None:
    """Pin the 0.54 m cutoff and the rejection direction.

    clip015 95 is a gained adaptive route at 0.5418 m and must fall back to main.
    clip_000 265 is a gained adaptive route at 0.5295 m and must stay adaptive.
    clip015 152 is a gained adaptive route at 0.247 m and must stay adaptive.
    Raising the cutoff above 0.5418 m, lowering it to 0.5295 m or below, or
    reversing the comparison, fails one of these checks.
    """
    from python.perception import lanes

    cases = {
        "clip015_000095.png": ("fallback", 0.5417875),
        "clip_000_000265.png": ("adaptive", 0.5295039799999999),
        "clip015_000152.png": ("adaptive", 0.24741659),
    }
    for name, (want_src, want_x) in cases.items():
        img = cv2.imread(str(FIXTURES / name))
        assert img is not None, name
        adaptive = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=False)
        legacy = lanes._fit_forward_lanes(img, lanes._MAIN_FAR_M, 0.40, legacy=True)
        assert lanes._has_lane_route(adaptive), name
        assert not lanes._has_lane_route(legacy), name
        got_x = lanes._route_x_at(adaptive)
        assert got_x is not None and abs(abs(got_x) - abs(want_x)) <= 0.002, (name, got_x, want_x)
        out = lanes.estimate_lanes(img)
        src = lanes.lane_fit_path(out)
        print(f"{name}: adaptive_x={got_x:.4f} src={src} want={want_src}")
        assert src == want_src, (name, src, want_src)
    print("offset threshold boundary: OK")

if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_gained_offset_matches_main()
    test_offset_threshold_boundary()
    print("test_lane_gained_offset: OK")
