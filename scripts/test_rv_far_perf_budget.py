#!/usr/bin/env python3
"""Per-frame cost budget for the far-path occluder fade (python/viz/rv_far_depth.occluder_alpha).

Stage profile of the far-on path on Tracer's real clips (notes/rv-far-perf/summary.md, 24 frames x 3 repeats, e1fc920 render_splats
applied): ``occluder_alpha`` is the largest stage of ``render_far`` (clip015 554 ms of ~1700 ms/frame, c017 595 ms of ~2200 ms).
It ran the whole distance / smoothstep chain (norm of an (N, 3) temporary, clip, divide, polynomial, where) over ALL ~840k points
for each of the 9 fade targets, although a point can only get alpha < 1 when it lies strictly between the camera and the target
and is at least FADE_MIN_HEIGHT_M high (about 0-15 % of the points per target).

F1 Bit-identical result: ``occluder_alpha`` equals ``_occluder_alpha_all_points`` (the pre-fix implementation, kept below as the
   reference) byte for byte on seeded scenes with points in the cones, on the ray, below the height cut, behind the target, and
   non-finite points; and on a scene with no point in any cone.
F2 Sanity: alpha is float32 in [FADE_ALPHA_FLOOR, 1], exactly 1 below the height cut, and < 1 for points on the ray.
F3 Cost budget, relative so box noise cancels: occluder_alpha must cost at most BUDGET_RATIO of the all-points reference on the same
   scene, each timed as the min of REPS interleaved runs (min filters other suites' load; interleaving gives both the same load),
   best of ATTEMPTS attempts. Pre-fix code IS the reference, so it measures ~1.0 (noise 0.9-1.1); the fix measures the ratios in
   notes/rv-far-perf/pass.log (real frames: 0.14-0.21). An absolute ms budget would flake under suite load.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import warnings  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN / inf points in the reference

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz.reality_view_c import chase_pose_preset  # noqa: E402

BUDGET_RATIO = 0.5  # occluder_alpha time / all-points reference time, must stay below this
REPS = 5
ATTEMPTS = 3


def _occluder_alpha_all_points(pts, chase, targets=D.FADE_TARGETS, *, half_angle_deg=D.FADE_HALF_ANGLE_DEG,
                               min_radius_m=D.FADE_MIN_RADIUS_M, max_radius_m=D.FADE_MAX_RADIUS_M, floor=D.FADE_ALPHA_FLOOR,
                               min_height_m=D.FADE_MIN_HEIGHT_M):
    """The pre-fix ``occluder_alpha`` (tracer 9444f4a): the full distance / smoothstep chain over every point for every target."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    a = np.ones(p.shape[0], np.float64)
    if p.shape[0] == 0:
        return a.astype(np.float32)
    c = np.asarray(chase.pos, np.float64)
    tan_a = math.tan(math.radians(float(half_angle_deg)))
    v = p - c[None, :]
    high = p[:, 2] >= float(min_height_m)
    for tgt in targets:
        dvec = np.asarray(tgt, np.float64) - c
        length = float(np.linalg.norm(dvec))
        if length < 1e-6:
            continue
        u = dvec / length
        t = v @ u
        perp = np.linalg.norm(v - t[:, None] * u[None, :], axis=1)
        rad = np.clip(t * tan_a, float(min_radius_m), float(max_radius_m))
        x = np.clip(perp / rad, 0.0, 1.0)
        at = float(floor) + (1.0 - float(floor)) * (x * x * (3.0 - 2.0 * x))
        a = np.minimum(a, np.where((t > 0.0) & (t < length) & high, at, 1.0))
    return a.astype(np.float32)


def _scene(n: int, seed: int, cone_share: float = 0.05):
    """Random far-chase scene (ego frame): terrain-like scatter plus a share of points near the camera -> target rays."""
    rng = np.random.default_rng(seed)
    chase = chase_pose_preset("far", 960, 540)
    c = np.asarray(chase.pos, np.float64)
    pts = np.stack([rng.uniform(-40, 40, n), rng.uniform(-14, 250, n), rng.uniform(-1.0, 14.0, n)], axis=1)
    k = int(n * cone_share)
    tg = np.asarray(D.FADE_TARGETS, np.float64)[rng.integers(0, len(D.FADE_TARGETS), k)]
    s = rng.uniform(-0.1, 1.2, k)  # along the ray; < 0 behind the camera, > 1 beyond the target
    pts[:k] = c + s[:, None] * (tg - c) + rng.normal(0.0, 1.5, (k, 3))
    pts[k:k + n // 100, 0] = np.nan  # non-finite points never fade
    pts[k + n // 100:k + n // 50, 1] = np.inf
    return pts, chase


def check_bit_identical_to_all_points_reference() -> None:
    for seed, n, share in ((1, 20000, 0.2), (2, 150000, 0.05), (3, 150000, 0.0)):
        pts, chase = _scene(n, seed, share)
        got = D.occluder_alpha(pts, chase)
        ref = _occluder_alpha_all_points(pts, chase)
        assert got.dtype == np.float32 and got.shape == ref.shape
        assert got.tobytes() == ref.tobytes(), (seed, int((got != ref).sum()))
        if share > 0:
            assert int((got < 1.0).sum()) > 100, "scene must put points inside the cones"
    far = np.array([[0.0, 50.0, 10.0], [5.0, 60.0, 10.0]])  # no point between the camera and any target
    chase = chase_pose_preset("far", 960, 540)
    assert D.occluder_alpha(far, chase).tobytes() == _occluder_alpha_all_points(far, chase).tobytes()
    assert D.occluder_alpha(np.empty((0, 3)), chase).shape == (0,)
    # custom targets / radii go through the same path
    pts, chase = _scene(30000, 4, 0.2)
    kw = dict(targets=((0.0, 10.0, 1.0), (4.0, 20.0, 3.0)), half_angle_deg=7.0, min_radius_m=0.8, max_radius_m=3.0, floor=0.05, min_height_m=1.0)
    assert D.occluder_alpha(pts, chase, **kw).tobytes() == _occluder_alpha_all_points(pts, chase, **kw).tobytes()


def check_alpha_sanity() -> None:
    chase = chase_pose_preset("far", 960, 540)
    c = np.asarray(chase.pos, np.float64)
    on_ray = c + 0.3 * (np.asarray(D.FADE_TARGETS[1], np.float64) - c)  # 30 % of the way to the road ahead: z = 7 - 0.3 * 6 = 5.2 m
    assert on_ray[2] >= D.FADE_MIN_HEIGHT_M
    low = on_ray.copy()
    low[2] = D.FADE_MIN_HEIGHT_M - 0.5  # same place, below the height cut
    pts = np.array([on_ray, low, [0.0, 400.0, 20.0]])
    a = D.occluder_alpha(pts, chase)
    assert a.dtype == np.float32 and a.min() >= np.float32(D.FADE_ALPHA_FLOOR) and a.max() <= 1.0
    assert a[0] < 0.1, a  # on the ray: faded almost to the floor
    assert a[1] == 1.0 and a[2] == 1.0, a  # below the height cut / behind every target
    pts, _ = _scene(50000, 5, 0.2)
    a = D.occluder_alpha(pts, chase)
    assert np.all(a[pts[:, 2] < D.FADE_MIN_HEIGHT_M] == 1.0)
    assert a.min() >= np.float32(D.FADE_ALPHA_FLOOR) and (a < 1.0).any()


def check_cost_ratio() -> float:
    pts, chase = _scene(800000, 7, 0.05)
    ratios = []
    for _ in range(ATTEMPTS):
        t_ref = t_new = float("inf")
        for _ in range(REPS):  # interleaved: reference and implementation see the same box load
            t0 = time.perf_counter()
            _occluder_alpha_all_points(pts, chase)
            t_ref = min(t_ref, time.perf_counter() - t0)
            t0 = time.perf_counter()
            D.occluder_alpha(pts, chase)
            t_new = min(t_new, time.perf_counter() - t0)
        ratios.append(t_new / t_ref)
        if ratios[-1] <= BUDGET_RATIO:
            return ratios[-1]
    raise AssertionError(f"occluder_alpha costs {min(ratios):.2f}x the all-points reference (budget {BUDGET_RATIO}x; "
                         f"ratios per attempt {[round(r, 2) for r in ratios]})")


def main() -> None:
    check_bit_identical_to_all_points_reference()
    check_alpha_sanity()
    ratio = check_cost_ratio()
    print(f"test_rv_far_perf_budget: occluder_alpha / all-points reference time = {ratio:.2f} (budget {BUDGET_RATIO})")
    print("test_rv_far_perf_budget: OK")


def test_bit_identical_to_all_points_reference() -> None:
    check_bit_identical_to_all_points_reference()


def test_alpha_sanity() -> None:
    check_alpha_sanity()


def test_cost_ratio() -> None:
    check_cost_ratio()


if __name__ == "__main__":
    main()
