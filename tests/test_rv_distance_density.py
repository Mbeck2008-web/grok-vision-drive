"""Unit + real-clip tests for ``python.viz.rv_distance_density``.

Run:  python tests/test_rv_distance_density.py [--require-real-clips]
      python -m pytest -W error -q tests/test_rv_distance_density.py

Real clips (skipped cleanly when absent, required with --require-real-clips):
- /workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa: 8 rig cams +
  chase, uint16-cm ``<cam>_depth`` PNGs under raw/.
- /workspace/rv-preview/v2src/clip015: 8 rig cams RGB only inside the clip dir;
  its GT depth (uint16-cm PNG, EVAL ONLY) lives beside it in
  /workspace/rv-preview/v2src/gt_eval_only/<cam>_depth.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.viz import rv_distance_density as D  # noqa: E402
from python.viz.rv_distance_density import (  # noqa: E402
    AccumulatorConfig,
    BandSpec,
    DensityConfig,
    DistanceAdaptiveSampler,
    DistanceDensityError,
    FarFieldAccumulator,
    compute_density_metrics,
    ego_pose_from_state,
    sample_distance_adaptive,
    validate_se3,
)

CLIP_000_DIR = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
CLIP_015_DIR = Path("/workspace/rv-preview/v2src/clip015")
CLIP_015_GT_DEPTH = Path("/workspace/rv-preview/v2src/gt_eval_only")


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except DistanceDensityError:
        return True
    except Exception as exc:  # wrong exception type
        raise AssertionError(f"expected DistanceDensityError, got {type(exc).__name__}: {exc}")
    raise AssertionError("expected DistanceDensityError, nothing raised")


def _rays(az_deg, el_deg, r):
    az = np.radians(np.asarray(az_deg, float))
    el = np.radians(np.asarray(el_deg, float))
    r = np.asarray(r, float)
    return np.stack([r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az), r * np.sin(el)], axis=-1)


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return t


def _pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    t = _rot_z(yaw)
    t[:3, 3] = [x, y, z]
    return t


# ------------------------------------------------------------------ validation


def test_points_validation() -> None:
    for bad in (None, True, "abc", [[1, 2]], [[1, 2, 3, 4]], [1, 2, 3], [["a", "b", "c"]],
                [[1, 2, float("nan")]], [[1, 2, float("inf")]], [[True, False, True]], np.ones((2, 3), dtype=bool)):
        _raises(sample_distance_adaptive, bad)
    out = sample_distance_adaptive([])
    assert len(out) == 0 and out.points.shape == (0, 3)
    out = sample_distance_adaptive(np.zeros((0, 3)))
    assert len(out) == 0
    _raises(sample_distance_adaptive, [[0, 5, 0]], ["main", "wide"])
    _raises(sample_distance_adaptive, [[0, 5, 0]], "main")
    for bad_cam in (" main", "main ", "", None, 3, b"main"):
        _raises(sample_distance_adaptive, [[0, 5, 0]], [bad_cam])
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, [float("nan")])
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, [-1.0])
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, [1.0, 1.0])
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, None, True)
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, None, 0)
    _raises(sample_distance_adaptive, [[0, 5, 0]], None, None, 2.0)


def test_config_validation() -> None:
    _raises(BandSpec, "a", 0.0, 0.0, 1.0, 1.0)
    _raises(BandSpec, "a", -1.0, 5.0, 1.0, 1.0)
    _raises(BandSpec, "a", 0.0, float("nan"), 1.0, 1.0)
    _raises(BandSpec, "a", 0.0, 5.0, 0.0, 1.0)
    _raises(BandSpec, "a", 0.0, 5.0, 181.0, 1.0)
    _raises(BandSpec, "a", 0.0, 5.0, 1.0, -1.0)
    _raises(BandSpec, "a", 0.0, 5.0, 1.0, 1.0, 0.0)
    _raises(BandSpec, "a", True, 5.0, 1.0, 1.0)
    _raises(BandSpec, " a", 0.0, 5.0, 1.0, 1.0)
    _raises(BandSpec, "a", 0.0, True, 1.0, 1.0)
    inf = math.inf
    ok = (BandSpec("n", 0.0, 10.0, 1.0, 1.0), BandSpec("f", 10.0, inf, 1.0, 1.0))
    assert len(DensityConfig(bands=ok).bands) == 2
    _raises(DensityConfig, bands=())
    _raises(DensityConfig, bands=(BandSpec("n", 1.0, inf, 1.0, 1.0),))
    _raises(DensityConfig, bands=(BandSpec("n", 0.0, 10.0, 1.0, 1.0), BandSpec("f", 11.0, inf, 1.0, 1.0)))
    _raises(DensityConfig, bands=(BandSpec("n", 0.0, 10.0, 1.0, 1.0), BandSpec("f", 10.0, 50.0, 1.0, 1.0)))
    _raises(DensityConfig, bands=(BandSpec("n", 0.0, 10.0, 1.0, 1.0), BandSpec("n", 10.0, inf, 1.0, 1.0)))
    _raises(lambda: DensityConfig(bands=(BandSpec("n", 0.0, inf, 1.0, 1.0), BandSpec("f", inf, inf, 1.0, 1.0))))
    _raises(DensityConfig, bands=["x"])
    _raises(DensityConfig, bands="x")
    _raises(DensityConfig, max_points=0)
    _raises(DensityConfig, max_points=True)
    _raises(DensityConfig, max_points=2.5)
    _raises(DensityConfig, narrow_cameras="narrow")
    _raises(DensityConfig, narrow_cameras=("narrow ",))
    _raises(DensityConfig, narrow_cameras=("narrow", "narrow"))
    _raises(DensityConfig, narrow_priority_min_dist_m=-1.0)
    _raises(DensityConfig, narrow_priority_min_dist_m=float("nan"))
    _raises(DensityConfig, narrow_priority=1)
    _raises(DensityConfig, camera_angular_resolution=[1])
    _raises(DensityConfig, camera_angular_resolution={"main": 0.0})
    _raises(DensityConfig, camera_angular_resolution={" main": 1.0})
    _raises(DensityConfig, camera_angular_resolution={"main": True})
    _raises(DistanceAdaptiveSampler, "cfg")
    # +inf max on last band ok, -inf rejected
    _raises(lambda: BandSpec("a", 0.0, -inf, 1.0, 1.0))


def test_se3_validation() -> None:
    eye = np.eye(4)
    assert np.array_equal(validate_se3(eye), eye)
    assert np.array_equal(validate_se3(_pose(1, 2, 3, 0.7)), _pose(1, 2, 3, 0.7))
    bad = []
    bad.append(np.eye(3))
    bad.append(np.eye(4) * 2)
    refl = np.eye(4)
    refl[0, 0] = -1.0
    bad.append(refl)
    br = np.eye(4)
    br[3, 0] = 0.1
    bad.append(br)
    br2 = np.eye(4)
    br2[3, 3] = 1.0001
    bad.append(br2)
    nan = np.eye(4)
    nan[0, 3] = float("nan")
    bad.append(nan)
    inf = np.eye(4)
    inf[1, 3] = float("inf")
    bad.append(inf)
    shear = np.eye(4)
    shear[0, 1] = 0.3
    bad.append(shear)
    sc = np.eye(4)
    sc[1, 1] = 1.5
    bad.append(sc)
    bad.append(np.eye(4, dtype=bool))
    bad.append([["a"] * 4] * 4)
    bad.append(None)
    for b in bad:
        _raises(validate_se3, b)
    # tiny numeric noise within tolerance is accepted
    noisy = _pose(0, 0, 0, 0.3)
    noisy[0, 0] += 1e-9
    validate_se3(noisy)
    # state pose: ego axes +X = dir x up, +Y = dir, +Z = up
    t = ego_pose_from_state([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    assert np.allclose(t, _pose(1, 2, 3))
    t = ego_pose_from_state([0, 0, 0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert np.allclose(t[:3, 1], [1, 0, 0]) and np.allclose(t[:3, 0], [0, -1, 0])
    _raises(ego_pose_from_state, [0, 0, 0], [0, 0, 0], [0, 0, 1])
    _raises(ego_pose_from_state, [0, 0, 0], [0, 1, 0], [0, 0, 0])
    _raises(ego_pose_from_state, [0, 0, 0], [0, 1, 0], [0, 2, 0])
    _raises(ego_pose_from_state, [0, 0], [0, 1, 0], [0, 0, 1])
    _raises(ego_pose_from_state, [0, 0, 0], [0, float("nan"), 0], [0, 0, 1])


def test_overflow_safe_ranges_and_angles() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pts = np.array([[1e308, 1e308, 0.0], [1e-320, 1e-320, 0.0], [-1e308, 0, 1e308], [0, 0, 0]])
        r = D._ranges(pts)
        assert abs(r[0] / 1e308 - math.sqrt(2)) < 1e-12
        assert r[1] > 0 and abs(r[1] / 1e-320 - math.sqrt(2)) < 1e-3  # 1e-320 is subnormal: ~1e-4 relative rounding
        assert r[3] == 0.0
        az, el = D._angles_deg(pts)
        assert np.all(np.isfinite(az)) and np.all(np.isfinite(el))
        assert abs(az[0] - 45.0) < 1e-9
        _raises(sample_distance_adaptive, pts)  # 1e308 / radial bin exceeds int64 bin keys
        _raises(compute_density_metrics, pts)
        big = pts / 1e290  # ~1e18: finite norms, binnable
        out = sample_distance_adaptive(big)
        assert np.all(np.isfinite(out.points))
        m = compute_density_metrics(big)
        json.dumps(m, allow_nan=False)
    # bin index overflow rejected cleanly
    _raises(sample_distance_adaptive, [[1e308, 0, 0]], None, None, None)


# ------------------------------------------------------------------ sampler semantics


def test_band_boundaries_half_open() -> None:
    pts = np.array([[0, 14.999, 0], [0, 15.0, 0], [0, 34.999, 0], [0, 35.0, 0], [0, 0, 0]])
    out = sample_distance_adaptive(pts)
    by_idx = dict(zip(out.indices.tolist(), out.bands))
    assert by_idx[0] == "near" and by_idx[4] == "near", by_idx
    assert by_idx[1] == "mid" and by_idx[2] == "mid", by_idx
    assert by_idx[3] == "far", by_idx
    assert out.band_input_counts == (2, 2, 1)
    # custom bands
    cfg = DensityConfig(bands=(BandSpec("a", 0, 5, 1, 1), BandSpec("b", 5, math.inf, 1, 1)))
    out = sample_distance_adaptive(np.array([[0, 4.9, 0], [0, 5.0, 0]]), config=cfg)
    assert out.band_names == ("a", "b") and out.band_input_counts == (1, 1)


def test_near_field_thinned_harder_than_far() -> None:
    # same angular patch sampled densely at near and far range
    az = np.linspace(-5, 5, 60)
    el = np.linspace(-3, 3, 30)
    A, E = np.meshgrid(az, el)
    near = _rays(A.ravel(), E.ravel(), np.full(A.size, 8.0))
    far = _rays(A.ravel(), E.ravel(), np.full(A.size, 60.0))
    pts = np.concatenate([near, far])
    out = sample_distance_adaptive(pts)
    n_near = out.band_output_counts[0]
    n_far = out.band_output_counts[2]
    assert out.band_input_counts[0] == A.size and out.band_input_counts[2] == A.size
    assert n_near < 0.25 * n_far, (n_near, n_far)
    assert n_far > 0.5 * A.size, n_far
    # representatives are original points (geometrically faithful)
    assert np.array_equal(out.points, pts[out.indices])


def test_radial_bins_separate_surfaces() -> None:
    # two surfaces on the same ray, different radial bins -> both kept
    pts = np.array([[0, 50.0, 0], [0, 60.0, 0], [0, 50.1, 0]])
    out = sample_distance_adaptive(pts)
    assert sorted(out.indices.tolist()) == [0, 1]
    # same radial bin: one representative, the one closest to the cell centre
    cfg = DensityConfig(bands=(BandSpec("all", 0, math.inf, 10.0, 100.0),))
    pts = np.array([[0, 50.0, 0], [0, 51.0, 0]])
    out = sample_distance_adaptive(pts, config=cfg)
    assert out.indices.tolist() == [0], out.indices  # 50.0 is bin centre (0.5), 51 is 0.51


def test_representative_priority_confidence_and_ties() -> None:
    # below the 25 m narrow-priority range, so all cameras compete on confidence/priority
    cfg = DensityConfig(bands=(BandSpec("all", 0, math.inf, 10.0, 100.0),))
    pts = np.array([[0, 20.0, 0], [0.01, 20.0, 0], [0.02, 20.0, 0]])
    # confidence wins first
    out = sample_distance_adaptive(pts, ["narrow", "wide", "main"], [0.1, 0.9, 0.5], config=cfg)
    assert out.indices.tolist() == [1]
    # then camera priority (narrow > main > wide)
    out = sample_distance_adaptive(pts, ["wide", "main", "narrow"], None, config=cfg)
    assert out.indices.tolist() == [2]
    out = sample_distance_adaptive(pts, ["wide", "main", "wide"], None, config=cfg)
    assert out.indices.tolist() == [1]
    # custom angular resolution overrides priority
    cfg2 = DensityConfig(bands=cfg.bands, camera_angular_resolution={"wide": 100.0})
    out = sample_distance_adaptive(pts, ["wide", "main", "narrow"], None, config=cfg2)
    assert out.indices.tolist() == [0]
    # exact tie -> lowest input index
    out = sample_distance_adaptive(np.array([[0, 50.0, 0], [0, 50.0, 0]]), ["main", "main"], None, config=cfg)
    assert out.indices.tolist() == [0]
    # narrow priority on: cameras compete inside a cell, narrow wins over a higher-confidence wide
    cfg3 = DensityConfig(bands=cfg.bands)
    far = pts * 2.5  # 50 m
    out = sample_distance_adaptive(far, ["narrow", "wide", "main"], [0.1, 0.9, 0.5], config=cfg3)
    assert out.indices.tolist() == [0] and out.suppressed_by_narrow == 2
    # unknown camera gets lowest priority
    out = sample_distance_adaptive(pts[:2], ["mystery", "wide"], None, config=cfg)
    assert out.indices.tolist() == [1]


def test_narrow_priority_suppression_and_no_holes() -> None:
    # narrow + wide in the same far cell -> wide dropped; wide alone elsewhere -> kept
    pts = np.array([
        [0.0, 60.0, 0.0],    # 0 narrow
        [0.001, 60.0, 0.0],  # 1 wide, same cell
        [30.0, 60.0, 0.0],   # 2 wide, different cell (no narrow) -> kept
        [0.0, 20.0, 0.0],    # 3 narrow mid but < 25 m
        [0.001, 20.0, 0.0],  # 4 wide same cell < 25 m -> competes, narrow wins
    ])
    cams = ["narrow", "wide", "wide", "narrow", "wide"]
    out = sample_distance_adaptive(pts, cams)
    assert 1 not in out.indices.tolist(), out.indices
    assert 2 in out.indices.tolist()
    assert out.suppressed_by_narrow == 1
    # threshold boundary: exactly 25 m is in the priority zone
    pts = np.array([[0.0, 25.0, 0.0], [0.001, 25.0, 0.0], [0.0, 24.999, 0.0], [0.001, 24.999, 0.0]])
    out = sample_distance_adaptive(pts, ["narrow", "wide", "narrow", "wide"])
    assert out.suppressed_by_narrow == 1
    assert 1 not in out.indices.tolist()
    # disabled: cameras are thinned independently, nothing suppressed
    cfg = DensityConfig(narrow_priority=False)
    pts = np.array([[0.0, 60.0, 0.0], [0.001, 60.0, 0.0]])
    out = sample_distance_adaptive(pts, ["narrow", "wide"], config=cfg)
    assert sorted(out.indices.tolist()) == [0, 1] and out.suppressed_by_narrow == 0
    # custom threshold and custom narrow set
    cfg = DensityConfig(narrow_priority_min_dist_m=10.0, narrow_cameras=("main",))
    pts = np.array([[0.0, 12.0, 0.0], [0.001, 12.0, 0.0], [0.002, 12.0, 0.0]])
    out = sample_distance_adaptive(pts, ["main", "narrow", "wide"], config=cfg)
    assert out.suppressed_by_narrow == 2 and out.indices.tolist() == [0]
    # no camera info -> no suppression
    out = sample_distance_adaptive(pts)
    assert out.suppressed_by_narrow == 0 and out.cameras is None


def test_budget_band_preserving_allocation() -> None:
    rng = np.random.default_rng(1)
    def cloud(n, lo, hi):
        az = rng.uniform(-40, 40, n)
        el = rng.uniform(-10, 5, n)
        r = rng.uniform(lo, hi, n)
        return _rays(az, el, r)
    pts = np.concatenate([cloud(20000, 2, 15), cloud(3000, 15, 35), cloud(3000, 35, 120)])
    out = sample_distance_adaptive(pts, max_points=3000)
    assert len(out) == 3000
    assert out.band_output_counts == (1000, 1000, 1000), out.band_output_counts
    # a small band keeps all of its points; surplus goes to the others
    pts = np.concatenate([cloud(20000, 2, 15), cloud(3000, 15, 35), cloud(50, 35, 120)])
    out = sample_distance_adaptive(pts, max_points=3000)
    assert len(out) == 3000
    assert out.band_output_counts[2] == out.band_input_counts[2] or out.band_output_counts[2] >= 40
    assert out.band_output_counts[0] > 1000 and out.band_output_counts[1] > 1000
    # config budget, overridden by call budget
    cfg = DensityConfig(max_points=900)
    out = sample_distance_adaptive(pts, config=cfg)
    assert len(out) == 900
    out = sample_distance_adaptive(pts, config=cfg, max_points=1200)
    assert len(out) == 1200
    # budget larger than input keeps everything
    out = sample_distance_adaptive(pts[:100], max_points=10**6)
    assert len(out) <= 100
    # weights shift allocation
    pts = np.concatenate([cloud(20000, 2, 15), cloud(3000, 15, 35), cloud(3000, 35, 120)])
    cfg = DensityConfig(bands=(BandSpec("near", 0, 15, 0.6, 1, 1.0), BandSpec("mid", 15, 35, 0.3, 2, 1.0),
                               BandSpec("far", 35, math.inf, 0.15, 4, 2.0)))
    out = sample_distance_adaptive(pts, config=cfg, max_points=4000)
    assert out.band_output_counts == (1000, 1000, 2000), out.band_output_counts
    # tiny budget smaller than band count
    out = sample_distance_adaptive(pts, max_points=2)
    assert len(out) == 2


def test_allocate_waterfill_exact() -> None:
    assert D._allocate([100, 100, 100], [1, 1, 1], 30) == [10, 10, 10]
    assert D._allocate([100, 100, 100], [1, 1, 1], 31) == [11, 10, 10]
    assert D._allocate([5, 100, 100], [1, 1, 1], 30) == [5, 13, 12]
    assert D._allocate([0, 100, 3], [1, 1, 1], 30) == [0, 27, 3]
    assert D._allocate([100, 100, 100], [1, 1, 2], 40) == [10, 10, 20]
    assert D._allocate([2, 2, 2], [1, 1, 1], 100) == [2, 2, 2]
    assert sum(D._allocate([10, 0, 1], [3, 1, 1], 1)) == 1
    assert D._allocate([10, 0, 1], [3, 1, 1], 1) == [1, 0, 0]


def test_budget_survivors_spread_in_angle() -> None:
    az = np.linspace(-30, 30, 400)
    pts = _rays(az, np.zeros_like(az), np.full(az.size, 60.0))
    out = sample_distance_adaptive(pts, max_points=20)
    assert len(out) == 20
    kept_az = np.sort(np.degrees(np.arctan2(out.points[:, 0], out.points[:, 1])))
    gaps = np.diff(kept_az)
    # spread: no large empty stretch (a prefix-by-angle pick would leave most of the span empty)
    assert gaps.max() < 8.0, gaps.max()
    assert kept_az.min() < -25 and kept_az.max() > 25


def test_determinism_and_output_order() -> None:
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(5000, 3)) * [20, 40, 3] + [0, 30, 0]
    cams = list(rng.choice(["narrow", "main", "wide", "rear"], 5000))
    a = sample_distance_adaptive(pts, cams, max_points=700)
    perm = rng.permutation(5000)
    b = sample_distance_adaptive(pts[perm], [cams[i] for i in perm], max_points=700)
    assert len(a) == 700
    sa = set(map(tuple, a.points.tolist()))
    sb = set(map(tuple, b.points.tolist()))
    assert sa == sb
    # output ordered by band
    order = {"near": 0, "mid": 1, "far": 2}
    bo = [order[x] for x in a.bands]
    assert bo == sorted(bo)
    # returned arrays are copies
    a.points[:] = 0
    c = sample_distance_adaptive(pts, cams, max_points=700)
    assert np.any(c.points != 0)
    d = c.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["output_count"] == 700


def test_sampler_camera_outputs() -> None:
    pts = np.array([[0, 5, 0], [3, 50, 0], [0, 25, 1]])
    cams = ["main", "narrow", "wide"]
    out = sample_distance_adaptive(pts, cams, [0.5, 0.6, 0.7])
    assert out.cameras == [cams[i] for i in out.indices.tolist()]
    assert np.allclose(out.confidence, np.array([0.5, 0.6, 0.7])[out.indices])
    assert np.allclose(out.ranges_m, np.linalg.norm(pts, axis=1)[out.indices])


# ------------------------------------------------------------------ accumulator


def test_accumulator_config_validation() -> None:
    AccumulatorConfig()
    for kw in (dict(accum_min_dist_m=-1), dict(accum_min_dist_m=True), dict(max_age_s=0), dict(max_age_s=float("inf")),
               dict(max_frames=0), dict(max_frames=True), dict(max_frames=1.5), dict(max_age_s=None, max_frames=None),
               dict(max_buffer_points=0), dict(max_memory_bytes=0), dict(max_memory_bytes=True),
               dict(support_voxel_m=0), dict(min_support_frames=0), dict(dynamic_pruning=1), dict(drop_unconfirmed="x"),
               dict(occlusion_cell_deg=0), dict(occlusion_cell_deg=200), dict(occlusion_margin_m=-0.1),
               dict(occlusion_rel_margin=float("nan")), dict(pose_convention="world"), dict(pose_convention=None)):
        _raises(AccumulatorConfig, **kw)
    AccumulatorConfig(max_age_s=None)
    AccumulatorConfig(max_frames=None)
    _raises(FarFieldAccumulator, AccumulatorConfig(), max_frames=3)
    _raises(FarFieldAccumulator, "cfg")
    _raises(FarFieldAccumulator, unknown_key=1)


def test_accumulator_pose_compensation_and_conventions() -> None:
    acc = FarFieldAccumulator(max_age_s=100, max_frames=10)
    world_pts = np.array([[0.0, 50.0, 0.0], [5.0, 80.0, 1.0], [-3.0, 40.0, 2.0]])
    # frame 0: ego at origin
    acc.ingest(world_pts, np.eye(4), 0.0)
    # frame 1: ego moved +10 m forward and yawed
    p1 = ego_pose_from_state([2.0, 10.0, 0.0], [math.sin(0.2), math.cos(0.2), 0.0], [0, 0, 1])
    w2e = D.invert_se3(p1)
    ego_pts = world_pts @ w2e[:3, :3].T + w2e[:3, 3]
    acc.ingest(ego_pts, p1, 1.0)
    q = acc.query_ego()
    # both frames' points land on the same ego-frame locations of frame 1
    expect = ego_pts
    for p in q.points:
        assert np.min(np.linalg.norm(expect - p, axis=1)) < 1e-9, p
    assert len(q) == 6
    assert np.all(q.support == 2)
    # query in frame-0 ego
    q0 = acc.query_ego(np.eye(4))
    for p in q0.points:
        assert np.min(np.linalg.norm(world_pts - p, axis=1)) < 1e-9
    # world_to_ego convention gives the same result
    acc2 = FarFieldAccumulator(max_age_s=100, pose_convention="world_to_ego")
    acc2.ingest(world_pts, np.eye(4), 0.0)
    acc2.ingest(ego_pts, w2e, 1.0)
    q2 = acc2.query_ego()
    assert np.allclose(np.sort(q2.points, axis=0), np.sort(q.points, axis=0))
    q3 = acc2.query_ego(w2e)
    assert np.allclose(np.sort(q3.points, axis=0), np.sort(q.points, axis=0))
    acc3 = FarFieldAccumulator(max_age_s=100)
    acc3.ingest(ego_pts, w2e, 1.0, pose_convention="world_to_ego")
    assert np.allclose(np.sort(acc3.query_ego(np.eye(4)).points, axis=0), np.sort(world_pts, axis=0))
    _raises(acc3.ingest, ego_pts, w2e, 2.0, None, None, "bad")


def test_accumulator_input_validation_and_atomicity() -> None:
    acc = FarFieldAccumulator()
    acc.ingest([[0, 30, 0]], np.eye(4), 5.0)
    before = acc.stats()
    _raises(acc.ingest, [[0, 30, 0]], np.eye(4), 4.0)  # non-monotonic
    _raises(acc.ingest, [[0, 30, 0]], np.eye(4), float("nan"))
    _raises(acc.ingest, [[0, 30, 0]], np.eye(4), True)
    _raises(acc.ingest, [[0, 30, 0]], np.eye(3), 6.0)
    _raises(acc.ingest, [[0, float("nan"), 0]], np.eye(4), 6.0)
    _raises(acc.ingest, [[0, 30, 0]], np.eye(4), 6.0, [" main"])
    _raises(acc.ingest, [[0, 30, 0]], np.eye(4), 6.0, ["main", "wide"])
    assert acc.stats() == before
    acc.ingest([[0, 30, 0]], np.eye(4), 5.0)  # equal timestamp allowed
    assert acc.stats()["frames"] == 2
    _raises(acc.query_ego, np.eye(4), 4.0)
    _raises(acc.query_ego, np.eye(2))
    # min distance filter uses >=
    acc = FarFieldAccumulator(accum_min_dist_m=20.0, max_age_s=100)
    acc.ingest([[0, 19.999, 0], [0, 20.0, 0], [0, 5, 0]], np.eye(4), 0.0)
    assert acc.stats()["buffered_points"] == 1
    q = acc.query_ego()
    assert len(q) == 1 and abs(q.points[0, 1] - 20.0) < 1e-12


def test_accumulator_ttl_and_max_frames() -> None:
    acc = FarFieldAccumulator(max_age_s=1.0, max_frames=None)
    for i, t in enumerate([0.0, 0.5, 1.0, 1.5, 2.0]):
        acc.ingest([[float(i), 30, 0]], np.eye(4), t)
    # age > 1.0 evicted; age == 1.0 kept
    assert acc.stats()["frames"] == 3, acc.stats()
    assert acc.stats()["oldest_timestamp"] == 1.0
    q = acc.query_ego()
    assert sorted(q.points[:, 0].tolist()) == [2.0, 3.0, 4.0]
    # query-time TTL: later query drops frames older than max_age_s
    q = acc.query_ego(timestamp=2.6)
    assert sorted(q.points[:, 0].tolist()) == [4.0], q.points
    q = acc.query_ego(timestamp=2.5)
    assert sorted(q.points[:, 0].tolist()) == [3.0, 4.0]
    acc = FarFieldAccumulator(max_age_s=None, max_frames=2)
    for i in range(5):
        acc.ingest([[float(i), 30, 0]], np.eye(4), float(i))
    assert acc.stats()["frames"] == 2
    assert sorted(acc.query_ego().points[:, 0].tolist()) == [3.0, 4.0]
    assert acc.stats()["evicted_frames_ttl"] == 3
    acc.reset()
    assert acc.stats()["frames"] == 0 and len(acc.query_ego()) == 0
    acc.ingest([[0, 30, 0]], np.eye(4), -100.0)  # reset clears timestamp history


def _nn_dist(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Distance from each src point to its nearest dst point (chunked, no scipy)."""
    out = np.empty(len(src))
    for i in range(0, len(src), 256):
        chunk = src[i: i + 256]
        d = np.sqrt(((chunk[:, None, :] - dst[None, :, :]) ** 2).sum(-1))
        out[i: i + 256] = d.min(axis=1)
    return out


def _wall(y, x0=-20, x1=20, step=0.5, z0=-1.0, z1=6.0, zstep=0.5):
    xs = np.arange(x0, x1, step)
    zs = np.arange(z0, z1, zstep)
    X, Z = np.meshgrid(xs, zs)
    return np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], axis=1)


def test_dynamic_ghost_pruning() -> None:
    # static wall at y=100; a moving object crossing at y=40 leaves ghosts.
    wall = _wall(100.0)
    cfg = dict(max_age_s=100, max_frames=10, accum_min_dist_m=20.0)
    acc = FarFieldAccumulator(**cfg)
    ghosts = []
    for i in range(4):
        car = np.array([[-6.0 + 3.0 * i + 0.1 * k, 40.0, 1.0] for k in range(10)])
        ghosts.append(car)
        acc.ingest(np.concatenate([wall, car]), np.eye(4), 0.2 * i)
    q = acc.query_ego()
    # last car position kept (current frame), earlier car positions removed
    old_ghost = np.concatenate(ghosts[:-1])
    assert np.all(_nn_dist(old_ghost, q.points) > 0.5), "ghost kept"
    assert np.all(_nn_dist(ghosts[-1], q.points) < 1e-9)
    # static wall fully kept
    assert np.all(_nn_dist(wall, q.points) < 1e-9)
    # pruning off keeps ghosts
    acc = FarFieldAccumulator(dynamic_pruning=False, **cfg)
    for i in range(4):
        acc.ingest(np.concatenate([wall, ghosts[i]]), np.eye(4), 0.2 * i)
    q = acc.query_ego()
    assert np.min(np.linalg.norm(q.points - ghosts[0][0], axis=1)) < 1e-9
    # old static points that are merely unobserved (latest frame sees nothing there) are kept
    acc = FarFieldAccumulator(**cfg)
    acc.ingest(wall, np.eye(4), 0.0)
    acc.ingest(np.zeros((0, 3)), np.eye(4), 0.1)
    q = acc.query_ego()
    assert len(q) == len(wall)
    # aggressive mode drops unconfirmed old points
    acc = FarFieldAccumulator(drop_unconfirmed=True, **cfg)
    acc.ingest(wall, np.eye(4), 0.0)
    acc.ingest(np.zeros((0, 3)), np.eye(4), 0.1)
    assert len(acc.query_ego()) == 0
    # occluded old static point (latest sees something in front) is kept
    acc = FarFieldAccumulator(**cfg)
    acc.ingest(wall, np.eye(4), 0.0)
    front = _wall(40.0)
    acc.ingest(front, np.eye(4), 0.1)
    q = acc.query_ego()
    assert len(q) == len(wall) + len(front)


def test_support_counts_distinct_frames() -> None:
    acc = FarFieldAccumulator(max_age_s=100, dynamic_pruning=False)
    p = np.array([[0.0, 50.0, 0.0]])
    acc.ingest(np.concatenate([p, p, p]), np.eye(4), 0.0)  # duplicates in one frame = support 1
    q = acc.query_ego()
    assert np.all(q.support == 1)
    acc.ingest(p, np.eye(4), 0.1)
    q = acc.query_ego()
    assert np.all(q.support == 2), q.support
    assert np.allclose(q.age_s, [0.1, 0.1, 0.1, 0.0])


def test_accumulator_caps_deterministic() -> None:
    rng = np.random.default_rng(5)
    frames = [np.concatenate([rng.uniform([-30, 25, -2], [30, 120, 5], size=(500, 3))]) for _ in range(6)]
    acc = FarFieldAccumulator(max_age_s=100, max_frames=10, max_buffer_points=1200)
    for i, f in enumerate(frames):
        acc.ingest(f, np.eye(4), float(i))
    st = acc.stats()
    assert st["buffered_points"] <= 1200, st
    assert st["evicted_frames_cap"] >= 3
    q_cap = acc.query_ego()
    assert len(q_cap) <= 1200
    # newest frame retained
    assert np.max(q_cap.frame_ids) == 5 and np.min(q_cap.frame_ids) >= 3
    # single huge frame trimmed to cap, highest priority kept
    pts = np.concatenate([_rays(np.linspace(-10, 10, 50), np.zeros(50), np.full(50, 60.0)),
                          np.zeros((0, 3))])
    cams = ["wide"] * 25 + ["narrow"] * 25
    acc = FarFieldAccumulator(max_age_s=100, max_buffer_points=25)
    acc.ingest(pts, np.eye(4), 0.0, cams)
    q = acc.query_ego()
    assert len(q) == 25 and set(q.cameras) == {"narrow"}, q.cameras
    # memory cap
    acc = FarFieldAccumulator(max_age_s=100, max_memory_bytes=40 * 300)
    for i, f in enumerate(frames):
        acc.ingest(f, np.eye(4), float(i))
    assert acc.stats()["memory_bytes"] <= 40 * 300, acc.stats()
    assert len(acc.query_ego()) * 40 <= 40 * 300
    # deterministic
    acc2 = FarFieldAccumulator(max_age_s=100, max_frames=10, max_buffer_points=1200)
    for i, f in enumerate(frames):
        acc2.ingest(f, np.eye(4), float(i))
    assert np.array_equal(acc2.query_ego().points, q_cap.points)


def test_accumulator_query_outputs_and_empty() -> None:
    acc = FarFieldAccumulator(max_age_s=100)
    assert len(acc.query_ego()) == 0
    assert len(acc.query_ego(np.eye(4), 1.0)) == 0
    acc.ingest([[0, 30, 0], [1, 40, 0]], np.eye(4), 2.0, ["narrow", "main"], [0.3, 0.4])
    q = acc.query_ego()
    assert q.cameras == ["narrow", "main"] or sorted(q.cameras) == ["main", "narrow"]
    assert sorted(q.confidence.tolist()) == [0.3, 0.4]
    assert np.allclose(np.sort(q.ranges_m), [30.0, math.hypot(1, 40)])
    s = acc.stats()
    json.dumps(s, allow_nan=False)
    assert s["latest_timestamp"] == 2.0 and s["ingested_frames"] == 1
    # cameras omitted -> None
    acc.ingest([[0, 30, 0]], np.eye(4), 3.0)
    assert acc.query_ego().cameras is None

# ------------------------------------------------------------------ metrics


def test_density_metrics() -> None:
    pts = np.array([[0, 5, 0], [1, 5, 0], [0, 20, 0], [0, 50, 0], [0.01, 50, 0]])
    cams = ["main", "wide", "main", "narrow", "wide"]
    m = compute_density_metrics(pts, cams)
    json.dumps(m, allow_nan=False)
    assert m["total_count"] == 5
    assert m["bands"]["near"]["count"] == 2
    assert m["bands"]["mid"]["count"] == 1
    assert m["bands"]["far"]["count"] == 2
    assert m["far_count"] == 2 and m["far_min_m"] == 35.0
    assert abs(m["far_narrow_share"] - 0.5) < 1e-12
    assert abs(m["bands"]["far"]["narrow_share"] - 0.5) < 1e-12
    assert m["bands"]["near"]["narrow_share"] == 0.0
    # two far points in one 1-deg angular cell -> density 2
    assert m["bands"]["far"]["angular_cells"] == 1
    assert abs(m["bands"]["far"]["angular_density_per_deg2"] - 2.0) < 1e-12
    assert abs(m["far_to_near_density_ratio"] - 2.0 / m["bands"]["near"]["angular_density_per_deg2"]) < 1e-12
    assert m["bands"]["near"]["bev_density_per_m2"] > 0
    assert m["bands"]["near"]["density_per_m3"] > 0
    # empty input -> zeros, finite
    m0 = compute_density_metrics(np.zeros((0, 3)))
    assert m0["total_count"] == 0 and m0["far_to_near_density_ratio"] == 0.0
    assert m0["band_density_cv"] == 0.0 and m0["max_to_min_band_ratio"] == 0.0
    json.dumps(m0, allow_nan=False)
    # no cameras -> narrow share 0
    assert compute_density_metrics(pts)["far_narrow_share"] == 0.0
    # far_min override
    assert compute_density_metrics(pts, cams, far_min_m=10.0)["far_count"] == 3
    for kw in (dict(bev_cell_m=0), dict(voxel_m=-1), dict(angular_cell_deg=True), dict(angular_cell_deg=181),
               dict(narrow_cameras="narrow"), dict(far_min_m=-1), dict(bands=())):
        _raises(compute_density_metrics, pts, cams, **kw)
    _raises(compute_density_metrics, pts, ["main"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_density_metrics(np.array([[1e17, 1e17, 0], [0, 1e-200, 0]]))
    _raises(compute_density_metrics, np.array([[1e200, 1e200, 0]]))


def _png16(arr: np.ndarray, filters) -> bytes:
    import struct
    import zlib

    def chunk(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xFFFFFFFF)

    h, w = arr.shape
    raw = bytearray()
    prev = np.zeros(w * 2, dtype=np.int64)
    data = arr.astype(">u2").view(np.uint8).reshape(h, w * 2).astype(np.int64)
    for y in range(h):
        ft = filters[y % len(filters)]
        line = data[y]
        enc = np.zeros_like(line)
        for i in range(w * 2):
            a = line[i - 2] if i >= 2 else 0
            b = prev[i]
            c = prev[i - 2] if i >= 2 else 0
            if ft == 0:
                pr = 0
            elif ft == 1:
                pr = a
            elif ft == 2:
                pr = b
            elif ft == 3:
                pr = (a + b) >> 1
            else:
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            enc[i] = (line[i] - pr) & 255
        raw += bytes([ft]) + enc.astype(np.uint8).tobytes()
        prev = line
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)
    sig = bytes([137, 80, 78, 71, 13, 10, 26, 10])
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def test_png_reader_and_unprojection() -> None:
    import tempfile

    arr = (np.arange(12 * 7).reshape(7, 12) * 997 % 65536).astype(np.uint16)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d.png"
        p.write_bytes(_png16(arr, [0, 1, 2, 3, 4]))
        got = D.read_png_gray(p)
        assert got.dtype == np.uint16 and np.array_equal(got, arr)
        bad = Path(td) / "b.png"
        bad.write_bytes(b"not png")
        _raises(D.read_png_gray, bad)
    cam = {"intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 2.0, "cy": 2.0}, "far_m": 300.0,
           "pos_m": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}
    depth = np.full((4, 4), 1000, dtype=np.uint16)  # 10 m
    depth[0, 0] = 0
    depth[0, 1] = 65535
    depth[0, 2] = 30005
    pts = D.unproject_depth_to_ego(depth, cam)
    assert pts.shape == (13, 3)
    # pixel (2, 2) centre (2.5, 2.5) vs cx=cy=2 -> offset +0.05 right, -0.05 down
    assert np.min(np.linalg.norm(pts - [0.05, 10, -0.05], axis=1)) < 1e-9
    # pixel (3, 2): x = (3.5 - 2)/100 * 10 = 0.15 right
    assert np.min(np.linalg.norm(pts - [0.15, 10, -0.05], axis=1)) < 1e-9
    # pixel (2, 3): image y down -> ego z = -(3.5-2)/100*10 = -0.15
    assert np.min(np.linalg.norm(pts - [0.05, 10, -0.15], axis=1)) < 1e-9
    assert D.unproject_depth_to_ego(depth, cam, max_range_m=5.0).shape[0] == 0
    _raises(D.unproject_depth_to_ego, depth, cam, 0)
    _raises(D.unproject_depth_to_ego, depth, cam, True)
    _raises(D.unproject_depth_to_ego, depth[0], cam)
    _raises(D.unproject_depth_to_ego, depth, {})
    _raises(D.unproject_depth_to_ego, depth, dict(cam, far_m=0))


def test_zero_heavy_imports() -> None:
    code = (
        "import sys; import python.viz.rv_distance_density; "
        "bad=[m for m in ('torch','cv2','beamngpy','scipy') if m in sys.modules]; "
        "print(','.join(bad))"
    )
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "", res.stdout


# ------------------------------------------------------------------ real clips

REAL_STRIDE = 8
REAL_BUDGET = 40000
REAL_WINDOW_S = 2.0
REAL_MAX_FRAMES = 10
REAL_QUERIES = 3


def _read_depth_png(path: Path) -> np.ndarray:
    """Depth PNG -> uint16. Pillow (optional, fast) if installed, else the stdlib reader."""
    try:
        from PIL import Image
    except ImportError:
        return D.read_png_gray(path)
    arr = np.array(Image.open(path))
    if arr.dtype != np.uint16:
        return D.read_png_gray(path)
    return arr


def _clip_frames(clip: Path, depth_root: Path, stride: int, keep=None):
    cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text(encoding="utf-8"))["cameras"]}
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cache: dict[str, np.ndarray] = {}
    frames = []
    for fi, s in enumerate(rows):
        if keep is not None and fi not in keep:
            frames.append(None)
            continue
        pts, cs = [], []
        for cid in D.RIG_CAMERAS:
            k = cid + "_depth"
            if k not in s["cams"]:
                continue
            f = depth_root / (cid + "_depth") / "000" / os.path.basename(s["cams"][k]["file"])
            if not f.is_file():
                continue
            key = str(f)
            if key not in cache:
                cache[key] = D.unproject_depth_to_ego(_read_depth_png(f), cams[cid], stride=stride, max_range_m=250.0)
            pts.append(cache[key])
            cs.extend([cid] * len(cache[key]))
        e = s["ego"]
        pose = ego_pose_from_state(e["pos"], e["dir"], e["up"])
        frames.append((float(s["t"]), pose, np.concatenate(pts) if pts else np.zeros((0, 3)), cs))
    return frames


def _far_cells(points: np.ndarray, far_min: float = 35.0, cell_deg: float = 1.0) -> int:
    r = D._ranges(points)
    m = r >= far_min
    if not np.any(m):
        return 0
    az, el = D._angles_deg(points[m])
    return int(np.unique(np.stack([np.floor(az / cell_deg), np.floor(el / cell_deg)], 1), axis=0).shape[0])


def evaluate_real_clip(name: str, clip: Path, depth_root: Path) -> dict:
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ts = np.array([float(rw["t"]) for rw in rows]) - float(rows[0]["t"])
    cand = [i for i in range(len(rows)) if ts[i] >= REAL_WINDOW_S]
    pick = np.linspace(0, len(cand) - 1, REAL_QUERIES).round().astype(int)
    queries = sorted(set(cand[k] for k in pick.tolist()))
    keep = set()
    for qi in queries:
        keep.update(j for j in range(qi + 1) if ts[qi] - ts[j] <= REAL_WINDOW_S)
    frames = _clip_frames(clip, depth_root, REAL_STRIDE, keep)
    n_frames = len(rows)
    sampler = DistanceAdaptiveSampler(DensityConfig(max_points=REAL_BUDGET))
    per_query = []
    for qi in queries:
        t, pose, pts, cs = frames[qi]
        if pts.shape[0] == 0:
            continue
        raw = compute_density_metrics(pts, cs)
        single = sampler.sample(pts, cs)
        ms = compute_density_metrics(single.points, single.cameras)
        acc = FarFieldAccumulator(max_age_s=REAL_WINDOW_S, max_frames=REAL_MAX_FRAMES, accum_min_dist_m=20.0)
        for j in range(qi + 1):
            if j not in keep:
                continue
            tj, pj, ptsj, csj = frames[j]
            if t - tj > REAL_WINDOW_S:
                continue
            acc.ingest(ptsj, pj, tj, csj)
        q = acc.query_ego()
        # The accumulator only holds range >= accum_min_dist_m (20 m); the near
        # field (< 20 m) comes from the current frame unchanged, then the
        # combined cloud goes through the same budgeted sampler.
        cur_near = D._ranges(pts) < 20.0
        comb_pts = np.concatenate([pts[cur_near], q.points])
        comb_cams = [c for c, k in zip(cs, cur_near.tolist()) if k] + list(q.cameras or [])
        out = sampler.sample(comb_pts, comb_cams)
        mo = compute_density_metrics(out.points, out.cameras)
        st = acc.stats()
        row = {
            "frame": qi,
            "t_rel_s": round(t - float(rows[0]["t"]), 3),
            "acc_frames": st["frames"],
            "raw_total": raw["total_count"],
            "raw_far": raw["bands"]["far"]["count"],
            "raw_far_ang_density": raw["bands"]["far"]["angular_density_per_deg2"],
            "raw_far_cells_1deg": _far_cells(pts),
            "single_total": len(single),
            "single_near": single.band_output_counts[0],
            "single_far": single.band_output_counts[2],
            "single_far_ang_density": ms["bands"]["far"]["angular_density_per_deg2"],
            "single_far_cells_1deg": _far_cells(single.points),
            "single_near_ang_density": ms["bands"]["near"]["angular_density_per_deg2"],
            "acc_total": len(q),
            "acc_memory_bytes": st["memory_bytes"],
            "out_total": len(out),
            "out_near": out.band_output_counts[0],
            "out_far": out.band_output_counts[2],
            "out_far_ang_density": mo["bands"]["far"]["angular_density_per_deg2"],
            "out_far_cells_1deg": _far_cells(out.points),
            "out_near_ang_density": mo["bands"]["near"]["angular_density_per_deg2"],
            "out_far_narrow_share": mo["bands"]["far"]["narrow_share"],
            "single_far_narrow_share": ms["bands"]["far"]["narrow_share"],
            "suppressed_by_narrow": out.suppressed_by_narrow,
        }
        per_query.append(row)
    assert per_query, f"{name}: no usable query frames"
    summ = {"clip": name, "frames": n_frames, "queries": per_query}
    for k in ("raw_far", "single_far", "out_far", "single_far_ang_density", "out_far_ang_density",
              "single_far_cells_1deg", "out_far_cells_1deg", "single_near", "out_near",
              "single_near_ang_density", "out_near_ang_density", "out_total", "single_total",
              "out_far_narrow_share", "single_far_narrow_share", "acc_memory_bytes"):
        summ["mean_" + k] = float(np.mean([r[k] for r in per_query]))
    return summ


def test_real_clips_density() -> None:
    require_real = "--require-real-clips" in sys.argv
    clips = (
        ("clip_000", CLIP_000_DIR, CLIP_000_DIR / "raw"),
        ("clip015", CLIP_015_DIR, CLIP_015_GT_DEPTH),
    )
    checked = 0
    for name, clip, depth_root in clips:
        if not (clip / "cameras.json").is_file() or not (clip / "state.jsonl").is_file() or not depth_root.is_dir():
            if require_real:
                raise AssertionError(f"missing real clip {name} ({clip}, depth {depth_root})")
            print(f"SKIP real clip {name}: not on this machine")
            continue
        s = evaluate_real_clip(name, clip, depth_root)
        checked += 1
        print(f"REAL {name}: frames={s['frames']} queries={len(s['queries'])}")
        for r in s["queries"]:
            print("  " + json.dumps(r, sort_keys=True))
        print("  mean " + json.dumps({k: round(v, 3) for k, v in s.items() if k.startswith("mean_")}, sort_keys=True))
        # budget respected
        assert all(r["out_total"] <= REAL_BUDGET and r["single_total"] <= REAL_BUDGET for r in s["queries"])
        # far-field point count increases substantially vs the single-frame sampled cloud
        assert s["mean_out_far"] >= 1.5 * s["mean_single_far"], (name, s["mean_out_far"], s["mean_single_far"])
        # far angular coverage (occupied 1-deg cells) does not shrink
        assert s["mean_out_far_cells_1deg"] >= s["mean_single_far_cells_1deg"], name
        # near field stays crisp: same near budget as single frame (within 10%)
        assert s["mean_out_near"] >= 0.9 * s["mean_single_near"], (name, s["mean_out_near"], s["mean_single_near"])
        assert s["mean_out_near_ang_density"] >= 0.9 * s["mean_single_near_ang_density"], name
        # accumulation is bounded in memory
        assert all(r["acc_memory_bytes"] <= AccumulatorConfig().max_memory_bytes for r in s["queries"])
    if require_real:
        assert checked == 2, f"expected both real clips, checked {checked}"


def test_mutant_kills_budget_centre_support_newest_memory() -> None:
    # M05: exactly budget+1 representatives -> exactly budget survive
    az = np.linspace(-30, 30, 11)
    pts = _rays(az, np.zeros_like(az), np.full(az.size, 60.0))
    base = sample_distance_adaptive(pts)
    assert len(base) == 11, len(base)
    out = sample_distance_adaptive(pts, max_points=10)
    assert len(out) == 10, len(out)

    # M08: representative is the point closest to the cell centre, not the lowest index
    cfg = DensityConfig(bands=(BandSpec("all", 0, math.inf, 10.0, 100.0),))
    # radial bin [0, 100): centre at 50. index 0 at 10 (edge), index 1 at 50 (centre)
    pts = np.array([[0.0, 10.0, 0.0], [0.0, 50.0, 0.0]])
    out = sample_distance_adaptive(pts, config=cfg)
    assert out.indices.tolist() == [1], out.indices

    # M24 / M27: a point supported by exactly 2 older frames but seen-through by the
    # latest frame is static (support == min_support_frames) and must be kept.
    wall = _wall(100.0)
    ghost = np.array([[0.0, 40.0, 1.0], [0.3, 40.0, 1.0]])
    acc = FarFieldAccumulator(max_age_s=100, max_frames=10, min_support_frames=2)
    acc.ingest(np.concatenate([wall, ghost]), np.eye(4), 0.0)
    acc.ingest(np.concatenate([wall, ghost]), np.eye(4), 0.1)
    acc.ingest(wall, np.eye(4), 0.2)  # latest sees the wall behind the old ghost spot
    q = acc.query_ego()
    assert np.all(_nn_dist(ghost, q.points) < 1e-9), "supported static point pruned"
    sup = q.support[_nn_dist(q.points, ghost) < 1e-9]
    assert np.all(sup == 2), sup

    # M28: newest-frame points are never pruned, even in aggressive mode
    acc = FarFieldAccumulator(max_age_s=100, drop_unconfirmed=True)
    acc.ingest(wall, np.eye(4), 0.0)
    fresh = np.array([[3.0, 45.0, 1.0], [-4.0, 70.0, 2.0]])
    acc.ingest(np.concatenate([wall, fresh]), np.eye(4), 0.1)
    q = acc.query_ego()
    assert np.all(_nn_dist(fresh, q.points) < 1e-9), "newest frame point pruned"

    # M30: query honours the memory cap even when max_buffer_points is large
    rng = np.random.default_rng(7)
    acc = FarFieldAccumulator(max_age_s=100, max_buffer_points=100000, max_memory_bytes=40 * 200,
                              dynamic_pruning=False)
    for i in range(3):
        acc.ingest(rng.uniform([-30, 25, -2], [30, 120, 5], size=(150, 3)), np.eye(4), float(i))
    q = acc.query_ego()
    assert len(q) <= 200, len(q)



def _ang_cells(points: np.ndarray, deg: float = 1.0):
    az, el = D._angles_deg(points)
    return np.floor(az / deg).astype(np.int64), np.floor(el / deg).astype(np.int64)


def _dense_multi_radial_cloud(seed: int = 17, n: int = 9000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    az = rng.uniform(-40, 40, n)
    el = rng.uniform(-25, 5, n)
    rr = np.exp(rng.uniform(np.log(2.0), np.log(120.0), n))
    return _rays(az, el, rr)


def test_budget_spread_over_angular_cells_and_radial_bins() -> None:
    """Budget prefixes must cover distinct angular cells (az AND el) before radial copies."""
    pts = _dense_multi_radial_cloud()
    r_all = np.linalg.norm(pts, axis=1)
    bands = [(0.0, 15.0), (15.0, 35.0), (35.0, np.inf)]
    for budget in (30, 100, 300, 900):
        out = sample_distance_adaptive(pts, max_points=budget)
        assert len(out) == budget
        rr = np.linalg.norm(out.points, axis=1)
        for lo, hi in bands:
            cand = pts[(r_all >= lo) & (r_all < hi)]
            kept = out.points[(rr >= lo) & (rr < hi)]
            assert kept.shape[0] > 0
            ca, ce = _ang_cells(cand)
            ka, ke = _ang_cells(kept)
            cand_cells = len(set(zip(ca.tolist(), ce.tolist())))
            kept_cells = len(set(zip(ka.tolist(), ke.tolist())))
            # every kept point sits in its own angular cell until the candidates' cells run out
            # 1-deg measurement cells may merge neighbouring sampler cells; allow 5%
            assert kept_cells >= 0.95 * min(kept.shape[0], cand_cells), (budget, lo, kept.shape[0], kept_cells)
            # spread across both axes: several elevation rows and azimuth columns
            if kept.shape[0] >= 30:
                assert len(np.unique(ke)) >= min(5, len(np.unique(ce))), (budget, lo, np.unique(ke))
                assert len(np.unique(ka)) >= min(8, len(np.unique(ca))), (budget, lo, np.unique(ka))
            # elevation coverage spans most of the candidate elevation extent
            span_c = ce.max() - ce.min()
            span_k = ke.max() - ke.min()
            assert span_k >= 0.6 * span_c, (budget, lo, span_k, span_c)
    # explicit B=100 near-field regression: 34 kept near points -> 34 distinct 1-deg cells
    out = sample_distance_adaptive(pts, max_points=100)
    rr = np.linalg.norm(out.points, axis=1)
    near = out.points[rr < 15.0]
    ka, ke = _ang_cells(near)
    assert near.shape[0] >= 30
    assert len(set(zip(ka.tolist(), ke.tolist()))) == near.shape[0]
    assert len(np.unique(ke)) >= 5
    # deterministic
    again = sample_distance_adaptive(pts, max_points=100)
    assert np.array_equal(out.points, again.points)


def test_spread_order_wide_cell_index_span() -> None:
    """Cell index spans beyond 2**20 must still spread over azimuth and elevation."""
    rng = np.random.default_rng(5)
    # direct: 2D occupied cells with index span > 2**20 on both axes
    span = 3_000_000
    iaz = rng.integers(-span // 2, span // 2, 1500)
    iel = rng.integers(-span // 2, span // 2, 1500)
    ir = rng.integers(0, 3, 1500)  # radial copies
    iaz = np.repeat(iaz, 2)
    iel = np.repeat(iel, 2)
    ir = np.concatenate([np.zeros(1500, np.int64), np.ones(1500, np.int64)])
    tie = np.arange(iaz.size)
    so = D._spread_order(iaz, iel, ir, tie)
    assert sorted(so.tolist()) == list(range(iaz.size))
    for B in (30, 100, 300):
        sel = so[:B]
        cells = set(zip(iaz[sel].tolist(), iel[sel].tolist()))
        assert len(cells) == B, (B, len(cells))  # no radial copy before every cell had one
        for arr_all, arr_sel in ((iaz, iaz[sel]), (iel, iel[sel])):
            cov = (arr_sel.max() - arr_sel.min()) / (arr_all.max() - arr_all.min())
            assert cov > 0.85, (B, cov)
            qs = np.quantile(arr_all, np.linspace(0, 1, 6))
            hit = sum(np.any((arr_sel >= qs[k]) & (arr_sel <= qs[k + 1])) for k in range(5))
            assert hit == 5, (B, hit)
    # end-to-end: tiny angular cells make the cell index span exceed 2**20
    pts = _dense_multi_radial_cloud(seed=3, n=6000)
    tiny = (BandSpec("near", 0.0, 15.0, 1e-5, 1.0),
            BandSpec("mid", 15.0, 35.0, 1e-5, 2.0),
            BandSpec("far", 35.0, math.inf, 1e-5, 4.0))
    cfg = DensityConfig(bands=tiny)
    az_all, el_all = D._angles_deg(pts)
    assert (az_all.max() - az_all.min()) / 1e-5 > 2 ** 20
    for budget in (100, 300):
        out = sample_distance_adaptive(pts, config=cfg, max_points=budget)
        assert len(out) == budget
        az_k, el_k = D._angles_deg(out.points)
        for a_all, a_k in ((az_all, az_k), (el_all, el_k)):
            cov = (a_k.max() - a_k.min()) / (a_all.max() - a_all.min())
            assert cov > 0.85, (budget, cov)
            qs = np.quantile(a_all, np.linspace(0, 1, 6))
            hit = sum(np.any((a_k >= qs[k]) & (a_k <= qs[k + 1])) for k in range(5))
            assert hit == 5, (budget, hit)


def test_huge_python_int_scalars_rejected() -> None:
    H = 10 ** 400
    for v in (H, -H):
        for kw in (dict(min_m=v), dict(cell_deg=v), dict(radial_bin_m=v), dict(weight=v)):
            base = dict(name="a", min_m=0.0, max_m=5.0, cell_deg=1.0, radial_bin_m=1.0)
            base.update(kw)
            _raises(lambda b=base: BandSpec(**b))
        _raises(lambda: DensityConfig(narrow_priority_min_dist_m=v))
        _raises(lambda: DensityConfig(camera_angular_resolution={"main": v}))
        for kw in (dict(accum_min_dist_m=v), dict(max_age_s=v), dict(support_voxel_m=v),
                   dict(occlusion_margin_m=v), dict(occlusion_rel_margin=v), dict(occlusion_cell_deg=v),
                   dict(max_frames=v), dict(max_buffer_points=v), dict(max_memory_bytes=v),
                   dict(min_support_frames=v)):
            _raises(lambda k=kw: AccumulatorConfig(**k))
        _raises(lambda: DensityConfig(max_points=v))
        acc = FarFieldAccumulator()
        _raises(lambda: acc.ingest([[0.0, 30.0, 0.0]], np.eye(4), v))
        acc.ingest([[0.0, 30.0, 0.0]], np.eye(4), 0.0)
        _raises(lambda: acc.query_ego(timestamp=v))
        pts = np.array([[0.0, 5.0, 0.0], [0.0, 50.0, 0.0]])
        for kw in (dict(bev_cell_m=v), dict(voxel_m=v), dict(angular_cell_deg=v), dict(far_min_m=v)):
            _raises(lambda k=kw: compute_density_metrics(pts, **k))
        _raises(lambda: sample_distance_adaptive(pts, max_points=v))
        cam = {"intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 2.0, "cy": 2.0}, "far_m": 300.0,
               "pos_m": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}
        depth = np.full((4, 4), 1000, dtype=np.uint16)
        for key in ("fx", "fy", "cx", "cy"):
            bad = dict(cam, intrinsics=dict(cam["intrinsics"], **{key: v}))
            _raises(lambda b=bad: D.unproject_depth_to_ego(depth, b))
        _raises(lambda: D.unproject_depth_to_ego(depth, dict(cam, far_m=v)))
        _raises(lambda: D.unproject_depth_to_ego(depth, cam, max_range_m=v))
        _raises(lambda: D.unproject_depth_to_ego(depth, cam, v))
        _raises(lambda: BandSpec("a", v, math.inf, 1.0, 1.0))
    # negative huge max_m is invalid; positive huge max_m means unbounded (== inf)
    _raises(lambda: BandSpec("a", 0.0, -H, 1.0, 1.0))
    assert BandSpec("a", 0.0, H, 1.0, 1.0).max_m == math.inf
    cfg = DensityConfig(bands=(BandSpec("n", 0.0, 15.0, 0.6, 1.0), BandSpec("f", 15.0, H, 0.3, 2.0)))
    assert len(sample_distance_adaptive(np.array([[0.0, 10.0, 0.0], [0.0, 50.0, 0.0]]), config=cfg)) == 2


def test_mutant_kills_skeptic_r1_survivors() -> None:
    # S17: band is part of the representative group key. Same integer (iaz, iel, ir)
    # in two bands (different cell sizes) must keep one representative per band.
    p_near = _rays([0.1], [0.1], [14.5])   # near: iaz=iel=0 (0.6 deg), ir=14 (1 m)
    p_mid = _rays([0.1], [0.1], [29.0])    # mid:  iaz=iel=0 (0.3 deg), ir=14 (2 m)
    out = sample_distance_adaptive(np.concatenate([p_near, p_mid]))
    assert len(out) == 2, out.points

    # A03 (query-time): with exactly max_frames frames buffered, a query that passes
    # a timestamp must return the same frames as a query without one.
    acc = FarFieldAccumulator(max_age_s=None, max_frames=2)
    for i in range(3):
        acc.ingest([[float(i + 1), 30.0, 0.0]], np.eye(4), float(i + 1))
    no_ts = sorted(acc.query_ego().points[:, 0].tolist())
    with_ts = sorted(acc.query_ego(timestamp=3.0).points[:, 0].tolist())
    assert no_ts == [2.0, 3.0], no_ts
    assert with_ts == [2.0, 3.0], with_ts
    later = sorted(acc.query_ego(timestamp=9.0).points[:, 0].tolist())
    assert later == [2.0, 3.0], later

    # A10: latest hit only 0.5 m behind an old point (inside the 1 m margin) is NOT
    # evidence that the ray passed through it -> old point kept.
    acc = FarFieldAccumulator(max_age_s=100.0, max_frames=10, accum_min_dist_m=20.0)
    acc.ingest(_rays([0.0], [0.0], [40.0]), np.eye(4), 0.0)
    acc.ingest(_rays([0.0], [0.0], [40.5]), np.eye(4), 0.1)
    q = acc.query_ego()
    qr = np.sort(np.linalg.norm(q.points, axis=1))
    assert qr.size == 2 and abs(qr[0] - 40.0) < 1e-6, qr
    # ... but a hit well beyond the margin does prune the unsupported old point
    acc = FarFieldAccumulator(max_age_s=100.0, max_frames=10, accum_min_dist_m=20.0)
    acc.ingest(_rays([0.0], [0.0], [40.0]), np.eye(4), 0.0)
    acc.ingest(_rays([0.0], [0.0], [45.0]), np.eye(4), 0.1)
    qr = np.sort(np.linalg.norm(acc.query_ego().points, axis=1))
    assert qr.size == 1 and abs(qr[0] - 45.0) < 1e-6, qr

    # A11: free space uses the NEAREST hit per angular cell. An old point at 60 m
    # behind a 30 m occluder (with background at 100 m in the same cell) is kept.
    acc = FarFieldAccumulator(max_age_s=100.0, max_frames=10, accum_min_dist_m=20.0)
    acc.ingest(_rays([0.0], [0.0], [60.0]), np.eye(4), 0.0)
    acc.ingest(_rays([0.0, 0.05], [0.0, 0.0], [30.0, 100.0]), np.eye(4), 0.1)
    qr = np.sort(np.linalg.norm(acc.query_ego().points, axis=1))
    assert qr.size == 3 and np.allclose(qr, [30.0, 60.0, 100.0], atol=1e-6), qr

    # M02: a point at exactly far_min_m counts as far (closed lower bound)
    m = compute_density_metrics(np.array([[0.0, 35.0, 0.0], [0.0, 50.0, 0.0], [0.0, 34.9, 0.0]]))
    assert m["far_count"] == 2, m["far_count"]
    m = compute_density_metrics(np.array([[0.0, 20.0, 0.0], [0.0, 25.0, 0.0]]), far_min_m=20.0)
    assert m["far_count"] == 2, m["far_count"]


def _ref_spread_order(iaz, iel, ir):
    """Independent pure-Python reference for the documented spread order.

    Distinct angular cells ordered by Morton(bitrev(rank_az), bitrev(rank_el)) with
    ranks ascending over distinct values; radial bins nearest-first inside a cell;
    round-robin over cells by radial rank. Ties broken by input index.
    """
    iaz = [int(v) for v in iaz]
    iel = [int(v) for v in iel]
    ir = [int(v) for v in ir]
    n = len(iaz)
    if n == 0:
        return []
    ra = {v: k for k, v in enumerate(sorted(set(iaz)))}
    re_ = {v: k for k, v in enumerate(sorted(set(iel)))}
    top = max(max(ra.values()), max(re_.values()))
    bits = max(1, top.bit_length())

    def rev(x):
        return int(format(x, f"0{bits}b")[::-1], 2)

    cells = sorted(set(zip(iaz, iel)))

    def key(c):
        a, e = rev(ra[c[0]]), rev(re_[c[1]])
        k = 0
        for b in range(bits):
            k |= ((a >> b) & 1) << (2 * b)
            k |= ((e >> b) & 1) << (2 * b + 1)
        return k

    cell_rank = {c: k for k, c in enumerate(sorted(cells, key=key))}
    members = {}
    for i in range(n):
        members.setdefault((iaz[i], iel[i]), []).append(i)
    radial_rank = [0] * n
    for m in members.values():
        for k, i in enumerate(sorted(m, key=lambda i: (ir[i], i))):
            radial_rank[i] = k
    return sorted(range(n), key=lambda i: (radial_rank[i], cell_rank[(iaz[i], iel[i])], i))


def test_spread_order_exact_pinned_order() -> None:
    # small fixed 4x4 grid, one point per cell: exact bit-reversed Morton order
    grid = [(a, e) for a in range(4) for e in range(4)]
    iaz = np.array([g[0] for g in grid], dtype=np.int64)
    iel = np.array([g[1] for g in grid], dtype=np.int64)
    ir = np.zeros(len(grid), dtype=np.int64)
    tie = np.arange(len(grid), dtype=np.int64)
    got = [grid[i] for i in D._spread_order(iaz, iel, ir, tie)]
    # rank 0..3, bits 2: rev = [0, 2, 1, 3]; Morton interleaves rev(az) (even bits) and rev(el)
    expect = [(0, 0), (2, 0), (0, 2), (2, 2), (1, 0), (3, 0), (1, 2), (3, 2),
              (0, 1), (2, 1), (0, 3), (2, 3), (1, 1), (3, 1), (1, 3), (3, 3)]
    assert got == expect, got
    assert [grid[i] for i in _ref_spread_order(iaz, iel, ir)] == expect

    # negative, non-dense indices must order exactly like their dense ranks
    az_map = {0: -7, 1: -3, 2: 4, 3: 40}
    el_map = {0: -20, 1: -19, 2: -2, 3: 9}
    naz = np.array([az_map[g[0]] for g in grid], dtype=np.int64)
    nel = np.array([el_map[g[1]] for g in grid], dtype=np.int64)
    az_map_inv = {v: k for k, v in az_map.items()}
    got_neg = [(az_map_inv[int(naz[i])], {v: k for k, v in el_map.items()}[int(nel[i])])
               for i in D._spread_order(naz, nel, ir, tie)]
    assert got_neg == expect, got_neg

    # wide raw spans (> 2**20) with gaps: shifting without rank compression changes the order
    big = 5_000_000
    waz = np.array([az_map[g[0]] * big for g in grid], dtype=np.int64)
    wel = np.array([el_map[g[1]] * big - 3 * big for g in grid], dtype=np.int64)
    got_w = [(az_map_inv[int(waz[i]) // big], {v: k for k, v in el_map.items()}[(int(wel[i]) + 3 * big) // big])
             for i in D._spread_order(waz, wel, ir, tie)]
    assert got_w == expect, got_w
    # one axis gapped/negative, the other dense (separates az-only and el-only compression)
    got_a = [(az_map_inv[int(naz[i])], int(iel[i])) for i in D._spread_order(naz, iel, ir, tie)]
    got_e = [(int(iaz[i]), {v: k for k, v in el_map.items()}[int(nel[i])]) for i in D._spread_order(iaz, nel, ir, tie)]
    assert got_a == expect, got_a
    assert got_e == expect, got_e
    # wide span on one axis only
    got_wa = [(az_map_inv[int(waz[i]) // big], int(iel[i])) for i in D._spread_order(waz, iel, ir, tie)]
    got_we = [(int(iaz[i]), {v: k for k, v in el_map.items()}[(int(wel[i]) + 3 * big) // big])
              for i in D._spread_order(iaz, wel, ir, tie)]
    assert got_wa == expect, got_wa
    assert got_we == expect, got_we

    # radial copies: every cell's nearest radial bin first, then round-robin repeats
    rng = np.random.default_rng(9)
    base_az = rng.integers(-50, 50, 60) * 100003
    base_el = rng.integers(-30, 10, 60) * 70001 - 11
    reps = rng.integers(1, 4, 60)
    A = np.repeat(base_az, reps)
    E = np.repeat(base_el, reps)
    R = np.concatenate([rng.permutation(k) for k in reps]).astype(np.int64)
    T = np.arange(A.size, dtype=np.int64)
    got_r = D._spread_order(A, E, R, T).tolist()
    assert got_r == _ref_spread_order(A, E, R), (got_r[:20], _ref_spread_order(A, E, R)[:20])
    # the first pass visits each distinct cell exactly once, taking its nearest radial bin
    ncell = len(set(zip(A.tolist(), E.tolist())))
    first = got_r[:ncell]
    assert len(set(zip(A[first].tolist(), E[first].tolist()))) == ncell
    for i in first:
        same = (A == A[i]) & (E == E[i])
        assert R[i] == R[same].min()


def test_budget_single_cell_keeps_nearest_radial_bins() -> None:
    # one angular cell (same az/el), radial bins 4 m apart in the far band (radial bin 4 m)
    ranges = np.arange(37.0, 121.0, 4.0)
    pts = _rays(np.full(ranges.size, 3.0), np.full(ranges.size, 1.0), ranges)
    for budget, k in ((1, 1), (3, 3), (7, 7)):
        out = sample_distance_adaptive(pts, max_points=budget)
        if len(out) != budget:
            continue  # other bands empty: allocation gives the whole budget to this band
        rr = np.sort(np.linalg.norm(out.points, axis=1))
        assert np.allclose(rr, ranges[:k], atol=1e-9), (budget, rr)
    # direct: a single cell returns radial bins nearest first
    n = ranges.size
    so = D._spread_order(np.zeros(n, np.int64), np.zeros(n, np.int64),
                         np.arange(n, dtype=np.int64)[::-1].copy(), np.arange(n, dtype=np.int64))
    assert so.tolist() == list(range(n))[::-1], so


def test_int_limit_2_pow_62_boundary() -> None:
    big = 2 ** 62
    ok = big - 1
    assert DensityConfig(max_points=ok).max_points == ok
    pts = np.array([[0.0, 5.0, 0.0], [0.0, 50.0, 0.0]])
    assert len(sample_distance_adaptive(pts, max_points=ok)) == 2
    cam = {"intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 2.0, "cy": 2.0}, "far_m": 300.0,
           "pos_m": [0.0, 0.0, 0.0], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}
    depth = np.full((3, 3), 1000, dtype=np.uint16)
    assert D.unproject_depth_to_ego(depth, cam, ok).shape == (1, 3)
    assert AccumulatorConfig(max_frames=ok).max_frames == ok
    for v in (big, np.int64(big) if np.int64(big) > 0 else big):
        _raises(lambda: DensityConfig(max_points=v))
        _raises(lambda: sample_distance_adaptive(pts, max_points=v))
        _raises(lambda: D.unproject_depth_to_ego(depth, cam, v))
        _raises(lambda: AccumulatorConfig(max_frames=v))

ALL_TESTS = [
    test_points_validation,
    test_config_validation,
    test_se3_validation,
    test_overflow_safe_ranges_and_angles,
    test_band_boundaries_half_open,
    test_near_field_thinned_harder_than_far,
    test_radial_bins_separate_surfaces,
    test_representative_priority_confidence_and_ties,
    test_narrow_priority_suppression_and_no_holes,
    test_budget_band_preserving_allocation,
    test_allocate_waterfill_exact,
    test_budget_survivors_spread_in_angle,
    test_determinism_and_output_order,
    test_sampler_camera_outputs,
    test_accumulator_config_validation,
    test_accumulator_pose_compensation_and_conventions,
    test_accumulator_input_validation_and_atomicity,
    test_accumulator_ttl_and_max_frames,
    test_dynamic_ghost_pruning,
    test_support_counts_distinct_frames,
    test_accumulator_caps_deterministic,
    test_accumulator_query_outputs_and_empty,
    test_density_metrics,
    test_png_reader_and_unprojection,
    test_zero_heavy_imports,
    test_mutant_kills_budget_centre_support_newest_memory,
    test_real_clips_density,
    test_budget_spread_over_angular_cells_and_radial_bins,
    test_spread_order_wide_cell_index_span,
    test_huge_python_int_scalars_rejected,
    test_mutant_kills_skeptic_r1_survivors,
    test_spread_order_exact_pinned_order,
    test_budget_single_cell_keeps_nearest_radial_bins,
    test_int_limit_2_pow_62_boundary,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
    print(f"test_rv_distance_density: {len(ALL_TESTS)}/{len(ALL_TESTS)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
