#!/usr/bin/env python3
"""The forward lane estimator must not lose rain routes that main (20ba050) had."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception.lanes import estimate_lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "lane_rain_fallback"
CLIP = Path(os.environ.get(
    "GVD_RAIN_CLIP",
    "/workspace/rv-preview/drift_eval/clip_005_rain_italy/clip005/raw/main/000",
))
# Measured on 20ba050 across all 314 frames of clip_005_rain_italy.
BASE_FRAMES = 314
BASE_NO_ROUTE = 273
# Every rain frame on which 20ba050 produced a planner route.
BASE_ROUTED = (
    41, 42, 44, 51, 53, 60, 61, 64, 66, 67, 70, 75, 76, 86, 87, 92, 101,
    114, 121, 130, 132, 133, 134, 136, 145, 147, 151, 153, 218, 220, 221,
    222, 242, 247, 252, 257, 280, 283, 284, 286, 294,
)


def _routed(path: Path) -> bool:
    img = cv2.imread(str(path))
    assert img is not None, path
    lr = estimate_lanes(img)
    plan = predict_path(
        lanes_bev=lr.lanes_bev,
        lane_conf=lr.conf,
        curvature=lr.curvature,
        tracks=[],
        ego_speed_mps=10.0,
    )
    return bool(plan.drivable and len(plan.path_ego or []) >= 2)


def _check(label: str, results: dict[int, bool], base_routed: set[int], base_no_route: int) -> None:
    no_route = sum(not ok for ok in results.values())
    lost = sorted(i for i in base_routed if not results[i])
    print(
        f"{label}: frames={len(results)} no_route={no_route} "
        f"base_20ba050_no_route={base_no_route} lost_base_routes={len(lost)} {lost}",
        flush=True,
    )
    assert no_route <= base_no_route, (
        f"{label}: {no_route} frames without a route, more than 20ba050 ({base_no_route})"
    )
    assert not lost, f"{label}: lost routes from 20ba050 on frames {lost}"


def test_rain_fixture_routes() -> None:
    files = sorted(FIXTURES.glob("rain_*.png"))
    results = {int(p.stem.split("_")[-1]): _routed(p) for p in files}
    base = json.loads((FIXTURES / "baseline_20ba050.json").read_text())
    assert sorted(results) == sorted(int(k) for k in base), (sorted(results), sorted(base))
    routed = {int(k) for k, ok in base.items() if ok}
    _check("committed rain fixture", results, routed, len(base) - len(routed))


def test_rain_full_clip_routes() -> None:
    files = sorted(CLIP.glob("*.png"))
    if not files:
        print(f"full rain clip unavailable: {CLIP}; committed fixture test still runs", flush=True)
        return
    results = {int(p.stem): _routed(p) for p in files}
    assert len(results) == BASE_FRAMES, len(results)
    _check("full rain clip", results, set(BASE_ROUTED), BASE_NO_ROUTE)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    failures = []
    for test in (test_rain_fixture_routes, test_rain_full_clip_routes):
        try:
            test()
        except AssertionError as exc:
            failures.append(f"{test.__name__}: {exc}")
    if failures:
        print("FAIL\n" + "\n".join(failures))
        sys.exit(1)
    print("test_lane_rain_route_count: OK")
