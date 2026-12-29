#!/usr/bin/env python3
"""Adaptive forward routes that leave the lane center must not be worse than main.

These nine recorded frames are cases where main (20ba050) stayed on the road
ahead and the adaptive fit, which still built a lane pair, steered away from it.
The returned route at 10 m must match main.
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

from python.perception.lanes import estimate_lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "lane_adaptive_center"
TOL_M = 0.02


def _x_at(path, y: float) -> float | None:
    if not path:
        return None
    pts = sorted((float(p["y"]), float(p["x"])) for p in path)
    ys = np.array([p[0] for p in pts])
    xs = np.array([p[1] for p in pts])
    if y < ys[0] - 1e-6 or y > ys[-1] + 1e-6:
        return None
    return float(np.interp(y, ys, xs))


def test_adaptive_center_matches_main() -> None:
    base = json.loads((FIXTURES / "baseline_20ba050.json").read_text())
    assert len(base) == 9, sorted(base)
    failed = []
    for name, want in sorted(base.items()):
        img = cv2.imread(str(FIXTURES / name))
        assert img is not None, name
        lanes = estimate_lanes(img)
        plan = predict_path(
            lanes_bev=lanes.lanes_bev,
            lane_conf=lanes.conf,
            curvature=lanes.curvature,
            tracks=[],
            ego_speed_mps=8.0,
        )
        routed = bool(plan.drivable and plan.path_ego and len(plan.path_ego) >= 2)
        got = _x_at(plan.path_ego, 10.0) if routed else None
        ok = routed and got is not None and abs(got - float(want["main_x10m"])) <= TOL_M
        print(f"{name}: route={int(routed)} x10={got} main={want['main_x10m']} head_before={want['head_x10m']} {'OK' if ok else 'FAIL'}")
        if not ok:
            failed.append(name)
    assert not failed, "worse than main: " + ", ".join(failed)
    print(f"adaptive center matches main: {len(base)} frames")


def test_prefer_legacy_center_threshold() -> None:
    from types import SimpleNamespace

    from python.perception import lanes

    failures = []
    cases = ((0.34, False), (0.35, True), (0.40, True))
    for sign in (1.0, -1.0):
        for delta, want in cases:
            adaptive = SimpleNamespace(x=sign * delta)
            legacy = SimpleNamespace(x=0.0)
            assert abs(adaptive.x - legacy.x) == delta
            assert abs(adaptive.x) > abs(legacy.x)
            with mock.patch.object(lanes, "_route_x_at", side_effect=lambda res: res.x):
                got = lanes._prefer_legacy_center(adaptive, legacy)
            print(f"center delta={sign * delta:+.2f}: got={got} want={want}")
            if got is not want:
                failures.append((sign * delta, got, want))
    assert not failures, failures
    print("prefer legacy center threshold: OK")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_adaptive_center_matches_main()
    test_prefer_legacy_center_threshold()
    print("test_lane_adaptive_center: OK")
