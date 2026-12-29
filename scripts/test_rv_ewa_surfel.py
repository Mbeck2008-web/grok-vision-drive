#!/usr/bin/env python3
"""Adversarial property, fuzz, and invariant tests for python/viz/rv_ewa_surfel.py.

Standalone + pytest compatible. Runs with or without pytest/hypothesis installed.
ASCII-only output for Windows cp1252 compatibility.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

try:
    from hypothesis import given, settings, strategies as st
    HAS_HYPOTHESIS = True
except Exception:  # pragma: no cover
    HAS_HYPOTHESIS = False

import python.viz.rv_far_view as F  # noqa: E402
import python.viz.rv_ewa_surfel as EWA  # noqa: E402
from python.viz.reality_view_c import CameraPose, UNKNOWN_RGB  # noqa: E402


def _make_cam(
    width: int = 32,
    height: int = 24,
    pos: tuple[float, float, float] = (0.0, 0.0, 1.5),
    yaw_deg: float = 0.0,
    pitch_deg: float = -8.0,
    vfov_deg: float = 50.0,
    near_m: float = 0.2,
    far_m: float = 300.0,
) -> CameraPose:
    fy = 0.5 * height / math.tan(math.radians(vfov_deg) * 0.5)
    ya = math.radians(yaw_deg)
    pi = math.radians(pitch_deg)
    fwd = (math.sin(ya) * math.cos(pi), math.cos(ya) * math.cos(pi), math.sin(pi))
    right = (math.cos(ya), -math.sin(ya), 0.0)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )
    return CameraPose(
        cam_id="test",
        pos=pos,
        right=right,
        up=up,
        fwd=fwd,
        width=width,
        height=height,
        fx=fy,
        fy=fy,
        cx=width * 0.5,
        cy=height * 0.5,
        near_m=near_m,
        far_m=far_m,
    )


def _planar_ground_depth(cam: CameraPose, z_ground: float = 0.0) -> np.ndarray:
    """Compute exact camera depth to horizontal plane z = z_ground in ego frame."""
    h, w = cam.height, cam.width
    rot = np.asarray(cam.rotation_matrix(), np.float64)
    pos = np.asarray(cam.pos, np.float64)
    xs = (np.arange(w, dtype=np.float64) + 0.5 - cam.cx) / cam.fx
    ys = -(np.arange(h, dtype=np.float64) + 0.5 - cam.cy) / cam.fy
    gx, gy = np.meshgrid(xs, ys)
    dirs_c = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
    dirs_e = dirs_c @ rot
    dz = dirs_e[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z_ground - pos[2]) / dz
    depth = np.where((dz < -1e-4) & (t > 0.5) & (t < cam.far_m), t, np.nan)
    return depth.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Continuity-gated unproject_surfels
# ---------------------------------------------------------------------------

def test_unproject_smooth_surface_invariants():
    cam = _make_cam(160, 120, pos=(0.0, 0.0, 1.5), pitch_deg=-20.0)
    depth = _planar_ground_depth(cam, z_ground=0.0)
    rgb = np.full((120, 160, 3), 120, np.uint8)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=None, stride=1, labels=None)

    sc = EWA.unproject_surfels(view, max_stretch_smooth=5.0, max_stretch_porous=1.15)
    assert sc.pts.shape[0] > 50, "expected valid ground surfels"
    assert np.all(np.isfinite(sc.pts))
    assert np.all(np.isfinite(sc.tu))
    assert np.all(np.isfinite(sc.tv))
    assert np.all(np.isfinite(sc.normal))
    assert np.all(np.isfinite(sc.foot))
    # Normals are unit length and point toward camera (dot(n, cam_pos - pt) >= 0)
    nlen = np.linalg.norm(sc.normal, axis=1)
    assert np.allclose(nlen, 1.0, atol=1e-4)
    view_dir = np.asarray(cam.pos, np.float32)[None, :] - sc.pts
    dots = np.sum(sc.normal * view_dir, axis=1)
    assert np.all(dots >= -1e-4)
    # Majority of smooth ground interior is non-porous and has upward z normal
    assert (~sc.is_porous).mean() > 0.6
    assert np.median(sc.normal[~sc.is_porous, 2]) > 0.95
    # Footprint bounded by max_stretch_smooth * lateral
    c_pts = (sc.pts - np.asarray(cam.pos, np.float32)) @ np.asarray(cam.rotation_matrix(), np.float32).T
    lateral = c_pts[:, 2] / min(cam.fx, cam.fy)
    assert np.all(sc.foot <= lateral * 5.0 * 1.01 + 1e-4)


def test_unproject_porous_foliage_no_6x_confetti_inflation():
    """Alternating depth jumps (porous foliage) must stay <= max_stretch_porous * lateral."""
    cam = _make_cam(24, 24, pos=(0.0, 0.0, 1.5), pitch_deg=0.0)
    yy, xx = np.mgrid[0:24, 0:24]
    # Checkerboard of 10 m and 15 m depths (50% depth jump on every 4-neighbor!)
    depth = np.where((xx + yy) % 2 == 0, 10.0, 15.0).astype(np.float32)
    # Add a 1-pixel vertical stem at 20m (distinct from 10m/15m checkerboard) so n_cont <= 2
    depth[4:20, 10] = 20.0
    rgb = np.full((24, 24, 3), (40, 110, 45), np.uint8)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=None, stride=1, labels=None)

    sc = EWA.unproject_surfels(view, max_stretch_smooth=5.0, max_stretch_porous=1.15, drop_flying_pixels=True)
    assert sc.pts.shape[0] > 0
    # Every checkerboard pixel with 0 continuous neighbors is dropped; stem has <= 2 cont neighbors -> porous
    assert sc.is_porous.all(), "high-jump foliage stem must be classified porous"
    c_pts = (sc.pts - np.asarray(cam.pos, np.float32)) @ np.asarray(cam.rotation_matrix(), np.float32).T
    lateral = c_pts[:, 2] / min(cam.fx, cam.fy)
    assert np.all(sc.foot <= lateral * 1.15 * 1.01 + 1e-5), "porous footprint inflated past 1.15x lateral"


def test_unproject_flying_pixel_and_sky_fringe_rejection():
    cam = _make_cam(16, 16, pos=(0.0, 0.0, 1.5), pitch_deg=0.0)
    depth = np.full((16, 16), np.nan, np.float32)
    # 1 isolated flying pixel at (8, 8)
    depth[8, 8] = 12.0
    # 2-pixel sky-adjacent fringe at (3, 3..4) -> n_cont == 1, adjacent to NaN sky
    depth[3, 3:5] = 12.0
    # Solid 5x5 patch at [10:15, 10:15] -> interior has n_cont == 4
    depth[10:15, 10:15] = 12.0
    rgb = np.full((16, 16, 3), 100, np.uint8)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=None, stride=1, labels=None)

    sc_drop = EWA.unproject_surfels(view, drop_flying_pixels=True, sky_dilate_px=1)
    sc_keep = EWA.unproject_surfels(view, drop_flying_pixels=False, sky_dilate_px=1)
    # Solid 5x5 interior (3x3 = 9 px) survives; isolated spike + 2-px sky fringe + outer corners are dropped
    assert sc_keep.pts.shape[0] == 1 + 2 + 25
    assert sc_drop.pts.shape[0] == 21, f'expected 21 px (5x5 minus 4 corners; spike + 2px sky fringe dropped), got {sc_drop.pts.shape[0]}'


def test_unproject_edge_cases():
    # 1x1 frame
    cam1 = _make_cam(1, 1)
    v1 = F.SourceFrame(cam=cam1, rgb=np.zeros((1, 1, 3), np.uint8), depth_m=np.array([[10.0]], np.float32))
    sc1_drop = EWA.unproject_surfels(v1, drop_flying_pixels=True)
    assert sc1_drop.pts.shape == (0, 3)
    sc1_keep = EWA.unproject_surfels(v1, drop_flying_pixels=False)
    assert sc1_keep.pts.shape == (1, 3)
    assert np.all(np.isfinite(sc1_keep.pts)) and np.all(np.isfinite(sc1_keep.normal))

    # All-NaN / Inf / zero / negative depths
    cam = _make_cam(8, 8)
    bad_d = np.array([[np.nan, np.inf, -np.inf, 0.0, -5.0, np.nan, 0.0, -1.0]] * 8, np.float32)
    v_bad = F.SourceFrame(cam=cam, rgb=np.zeros((8, 8, 3), np.uint8), depth_m=bad_d)
    sc_bad = EWA.unproject_surfels(v_bad)
    assert sc_bad.pts.shape == (0, 3)

    # All-False keep_mask
    v_mask = F.SourceFrame(
        cam=cam,
        rgb=np.zeros((8, 8, 3), np.uint8),
        depth_m=np.full((8, 8), 10.0, np.float32),
        keep_mask=np.zeros((8, 8), bool),
    )
    assert EWA.unproject_surfels(v_mask).pts.shape == (0, 3)

    # Stride 2
    v_s2 = F.SourceFrame(
        cam=_make_cam(16, 16),
        rgb=np.full((16, 16, 3), 80, np.uint8),
        depth_m=np.full((16, 16), 20.0, np.float32),
        stride=2,
    )
    sc_s2 = EWA.unproject_surfels(v_s2)
    assert sc_s2.pts.shape[0] == 64


# ---------------------------------------------------------------------------
# 2. merge_surfel_clouds
# ---------------------------------------------------------------------------

def test_merge_surfel_clouds_rigid_transform():
    assert EWA.merge_surfel_clouds([]).pts.shape == (0, 3)
    sc = EWA.SurfelCloud(
        pts=np.array([[1.0, 2.0, 0.0]], np.float32),
        cols=np.array([[10, 20, 30]], np.uint8),
        tu=np.array([[0.1, 0.0, 0.0]], np.float32),
        tv=np.array([[0.0, 0.1, 0.0]], np.float32),
        normal=np.array([[0.0, 0.0, 1.0]], np.float32),
        foot=np.array([0.1], np.float32),
        is_porous=np.array([False]),
        is_ground=np.array([False]),
        labels=np.array([2], np.int32),
    )
    # 90 deg rotation around Z: (x, y, z) -> (-y, x, z), plus translation (5, 0, 1)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
    t = np.array([5.0, 0.0, 1.0], np.float32)
    merged = EWA.merge_surfel_clouds([("a", sc, None), ("b", sc, (R, t))])
    assert merged.pts.shape == (2, 3)
    assert np.allclose(merged.pts[1], [3.0, 1.0, 1.0], atol=1e-5)
    assert np.allclose(merged.tu[1], [0.0, 0.1, 0.0], atol=1e-5)
    assert np.allclose(merged.tv[1], [-0.1, 0.0, 0.0], atol=1e-5)
    assert np.allclose(merged.normal[1], [0.0, 0.0, 1.0], atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Huber IRLS quadratic ground-plane regularization
# ---------------------------------------------------------------------------

def test_regularize_ground_plane_exact_quadratic_with_outliers():
    rng = np.random.default_rng(42)
    n_gnd = 1200
    x = rng.uniform(-10.0, 10.0, n_gnd)
    y = rng.uniform(3.0, 45.0, n_gnd)
    # True gently sloped + cambered road
    c_true = np.array([0.05, 0.008, 0.02, -0.0005, 0.0002, 0.0004], dtype=np.float64)
    z_true = c_true[0] + c_true[1]*x + c_true[2]*y + c_true[3]*x*x + c_true[4]*x*y + c_true[5]*y*y
    noise = rng.normal(0.0, 0.03, n_gnd)  # 3 cm quantization noise
    z = z_true + noise

    # Inject 150 gross outliers (curbs/cars/bumps 0.5..1.8 m high)
    n_out = 150
    xo = rng.uniform(-10.0, 10.0, n_out)
    yo = rng.uniform(5.0, 40.0, n_out)
    z_true_o = c_true[0] + c_true[1]*xo + c_true[2]*yo + c_true[3]*xo*xo + c_true[4]*xo*yo + c_true[5]*yo*yo
    zo = z_true_o + rng.uniform(0.5, 1.8, n_out)

    pts = np.vstack([np.column_stack([x, y, z]), np.column_stack([xo, yo, zo])]).astype(np.float32)
    n_tot = pts.shape[0]
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (n_tot, 1))
    tu = np.tile(np.array([[0.1, 0.0, 0.05]], np.float32), (n_tot, 1))
    tv = np.tile(np.array([[0.0, 0.1, -0.04]], np.float32), (n_tot, 1))
    cloud = EWA.SurfelCloud(
        pts=pts,
        cols=np.full((n_tot, 3), 90, np.uint8),
        tu=tu,
        tv=tv,
        normal=nrm,
        foot=np.full(n_tot, 0.1, np.float32),
        is_porous=np.zeros(n_tot, bool),
        is_ground=np.zeros(n_tot, bool),
        labels=np.full(n_tot, -1, np.int32),
    )

    rms_before = float(np.sqrt(np.mean((pts[:n_gnd, 2] - z_true) ** 2)))
    reg, coef = EWA.regularize_ground_plane(cloud)
    assert coef is not None
    assert np.all(np.isfinite(coef))
    rms_after = float(np.sqrt(np.mean((reg.pts[:n_gnd, 2] - z_true) ** 2)))
    assert rms_after < rms_before * 0.35, f"expected RMS drop: before={rms_before:.4f}, after={rms_after:.4f}"
    # Outliers (0.5..1.8m) must NOT be flattened into the road
    assert np.allclose(reg.pts[n_gnd:, 2], pts[n_gnd:, 2], atol=1e-6)
    assert not reg.is_ground[n_gnd:].any()
    # Ground tangents must be orthogonal to regularized ground normal
    gi = np.nonzero(reg.is_ground)[0]
    assert gi.size > 900
    assert np.max(np.abs(np.sum(reg.tu[gi] * reg.normal[gi], axis=1))) < 1e-4
    assert np.max(np.abs(np.sum(reg.tv[gi] * reg.normal[gi], axis=1))) < 1e-4
    assert np.allclose(np.linalg.norm(reg.normal[gi], axis=1), 1.0, atol=1e-5)


def test_regularize_ground_plane_degenerate_fallbacks():
    # Too few points
    sc_empty = EWA.empty_surfel_cloud()
    out, coef = EWA.regularize_ground_plane(sc_empty)
    assert coef is None and out.pts.shape == (0, 3)

    # All-NaN points (600 rows)
    n = 600
    sc_nan = EWA.SurfelCloud(
        pts=np.full((n, 3), np.nan, np.float32),
        cols=np.zeros((n, 3), np.uint8),
        tu=np.zeros((n, 3), np.float32),
        tv=np.zeros((n, 3), np.float32),
        normal=np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (n, 1)),
        foot=np.ones(n, np.float32),
        is_porous=np.zeros(n, bool),
        is_ground=np.zeros(n, bool),
        labels=np.full(n, -1, np.int32),
    )
    out2, coef2 = EWA.regularize_ground_plane(sc_nan)
    assert coef2 is None
    assert out2.pts.shape == (n, 3)


# ---------------------------------------------------------------------------
# 4. 2-pass fuzzy depth-buffer anisotropic EWA surfel rasterizer
# ---------------------------------------------------------------------------

def test_render_ewa_occlusion_and_fuzzy_blending():
    chase = _make_cam(32, 24, pos=(0.0, 0.0, 1.5), pitch_deg=0.0)
    # 1. Occlusion: near red surfel at y=10.0 m vs far blue surfel at y=10.4 m (just past fuzzy_eps=0.25 m)
    sc_occ = EWA.SurfelCloud(
        pts=np.array([[0.0, 10.0, 1.5], [0.0, 10.4, 1.5]], np.float32),
        cols=np.array([[220, 0, 0], [0, 0, 220]], np.uint8),
        tu=np.array([[0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], np.float32),
        tv=np.array([[0.0, 0.0, -0.25], [0.0, 0.0, -0.25]], np.float32),
        normal=np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], np.float32),
        foot=np.array([0.25, 0.25], np.float32),
        is_porous=np.array([False, False]),
        is_ground=np.array([False, False]),
        labels=np.array([1, 2], np.int32),
    )
    r_occ = EWA.render_ewa_surfels(sc_occ, chase)
    cy, cx = 12, 16
    assert r_occ.observed[cy, cx]
    assert int(r_occ.rgb[cy, cx, 0]) == 220 and int(r_occ.rgb[cy, cx, 2]) == 0, f"near red must strictly occlude far blue past fuzzy_eps, got {r_occ.rgb[cy, cx]}"
    assert abs(float(r_occ.depth_m[cy, cx]) - 10.0) < 0.1

    # 1b. Porous radius cap: large tangent surfel marked is_porous=True must stay within rad <= 1 px
    sc_por = EWA.SurfelCloud(
        pts=np.array([[0.0, 10.0, 1.5]], np.float32),
        cols=np.array([[40, 180, 40]], np.uint8),
        tu=np.array([[2.0, 0.0, 0.0]], np.float32),
        tv=np.array([[0.0, 0.0, -2.0]], np.float32),
        normal=np.array([[0.0, -1.0, 0.0]], np.float32),
        foot=np.array([2.0], np.float32),
        is_porous=np.array([True]),
        is_ground=np.array([False]),
        labels=np.array([12], np.int32),
    )
    r_por = EWA.render_ewa_surfels(sc_por, chase, max_radius_px=4)
    assert r_por.observed[cy, cx]
    assert not r_por.observed[cy, cx + 2], "porous surfel must be capped to rad <= 1 px"

    # 2. Fuzzy blending: two co-planar surfels at y=10.00 m and y=10.02 m (within fuzzy_eps=0.25 m)
    sc_blend = EWA.SurfelCloud(
        pts=np.array([[0.0, 10.00, 1.5], [0.0, 10.02, 1.5]], np.float32),
        cols=np.array([[200, 0, 0], [0, 0, 200]], np.uint8),
        tu=np.array([[0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], np.float32),
        tv=np.array([[0.0, 0.0, -0.25], [0.0, 0.0, -0.25]], np.float32),
        normal=np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], np.float32),
        foot=np.array([0.25, 0.25], np.float32),
        is_porous=np.array([False, False]),
        is_ground=np.array([False, False]),
        labels=np.array([1, 2], np.int32),
    )
    r_blend = EWA.render_ewa_surfels(sc_blend, chase)
    assert r_blend.observed[cy, cx]
    # Both red and blue channels must be blended (neither 0 nor 200)
    assert 60 < int(r_blend.rgb[cy, cx, 0]) < 160, f"expected fuzzy blend R, got {r_blend.rgb[cy, cx]}"
    assert 40 < int(r_blend.rgb[cy, cx, 2]) < 150, f"expected fuzzy blend B, got {r_blend.rgb[cy, cx]}"


def test_render_ewa_empty_and_nonfinite_sanitization():
    chase = _make_cam(20, 16)
    r0 = EWA.render_ewa_surfels(EWA.empty_surfel_cloud(), chase)
    assert r0.rgb.shape == (16, 20, 3) and r0.rgb.dtype == np.uint8
    assert not r0.observed.any() and r0.point_count == 0
    assert np.all(r0.rgb == np.asarray(UNKNOWN_RGB, np.uint8))

    # Mix of NaN/Inf and 1 valid surfel
    sc = EWA.SurfelCloud(
        pts=np.array([[np.nan, 10.0, 1.0], [0.0, np.inf, 1.0], [0.0, 10.0, 0.0]], np.float32),
        cols=np.array([[255, 0, 0], [0, 255, 0], [100, 150, 200]], np.uint8),
        tu=np.array([[0.1, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.2, 0.0, 0.0]], np.float32),
        tv=np.array([[0.0, 0.1, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0]], np.float32),
        normal=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], np.float32),
        foot=np.array([0.1, 0.1, 0.2], np.float32),
        is_porous=np.array([False, False, False]),
        is_ground=np.array([False, False, True]),
        labels=np.array([-1, -1, -1], np.int32),
    )
    r1 = EWA.render_ewa_surfels(sc, chase)
    assert np.all(np.isfinite(r1.depth_m))
    assert np.all(np.isfinite(r1.height_m))
    assert r1.point_count == 1
    assert r1.observed.any()


# ---------------------------------------------------------------------------
# 5. Unbounded true-SKY carve_memory_strict_v2 + occlusion-cone guard + bg_occlusion_fill
# ---------------------------------------------------------------------------

def test_carve_memory_strict_v2_unbounded_and_true_sky():
    cam = _make_cam(32, 24, pos=(0.0, 0.0, 1.5), pitch_deg=0.0, far_m=200.0)
    mem = F.WorldMemory()
    # 5 voxels:
    # 0: ego corridor (0.0, 1.0, 1.0) -> carved by corridor
    # 1: dynamic car ghost at 100 m (0.0, 100.0, 1.5) -> beyond legacy 55m, fresh depth sees 140m -> carved
    # 2: floating pole ghost at 30 m, z=6.0 m -> beyond legacy 3.5m height cap, fresh ray is true SKY -> carved
    # 3: distant valid terrain at 190 m (> 0.90 * 200 m) along SKY/dropout ray -> NOT carved
    # 4: solid building at 40 m behind fresh depth 35 m -> NOT carved (occluded behind foreground)
    pts = np.array([
        [0.0, 1.0, 1.0],
        [0.0, 100.0, 1.5],
        [0.0, 30.0, 8.0],
        [0.0, 190.0, 45.0],
        [2.0, 40.0, 1.5],
    ], np.float32)
    cols = np.full((5, 3), 128, np.uint8)
    foot = np.full(5, 0.2, np.float32)
    mem.add(pts, cols, foot, t_s=0.0)
    assert len(mem) == 5

    # Build fresh depth & explicit sky mask
    depth = np.full((24, 32), 140.0, np.float32)
    sky_mask = np.zeros((24, 32), bool)
    # Upper rows see true SKY (NaN depth, sky_mask=True)
    depth[:10, :] = np.nan
    sky_mask[:10, :] = True
    # Project voxel 4 (2, 40, 1.5) and put a closer 35m occluder there
    rot_t = np.asarray(cam.rotation_matrix(), np.float64).T
    c4 = (pts[4].astype(np.float64) - np.asarray(cam.pos)) @ rot_t
    u4 = int(round(cam.cx + cam.fx * c4[0] / c4[2] - 0.5))
    v4 = int(round(cam.cy - cam.fy * c4[1] / c4[2] - 0.5))
    depth[v4, u4] = 35.0

    dropped = EWA.carve_memory_strict_v2(
        mem,
        lambda p: p,
        [(cam, depth, sky_mask, 200.0)],
        max_range_m=220.0,
    )
    assert dropped == 3, f"expected 3 carved (corridor, 100m car ghost, 6m sky pole), got {dropped}"
    assert len(mem) == 2
    rem_y = sorted(float(y) for y in mem._pos[:, 1])
    assert abs(rem_y[0] - 40.0) < 0.5 and abs(rem_y[1] - 190.0) < 0.5

    # Verify NaN depth with sky_mask=False (depth dropout) does NOT carve!
    mem2 = F.WorldMemory()
    mem2.add(np.array([[0.0, 30.0, 6.0]], np.float32), np.array([[100, 100, 100]], np.uint8), np.array([0.2], np.float32), 0.0)
    d_nan = np.full((24, 32), np.nan, np.float32)
    sky_false = np.zeros((24, 32), bool)
    dropped2 = EWA.carve_memory_strict_v2(mem2, lambda p: p, [(cam, d_nan, sky_false, 200.0)])
    assert dropped2 == 0, "depth dropout (sky_mask=False) must NOT carve memory"


def test_render_memory_clean_occlusion_cone_guard():
    chase = _make_cam(48, 36, pos=(0.0, 0.0, 1.5), pitch_deg=0.0)
    obs = np.ones((36, 48), bool)
    obs_depth = np.full((36, 48), 40.0, np.float32)
    # Foreground car silhouette on left-center at 10 m, unobserved occlusion cone right beside it
    obs_depth[12:24, 16:22] = 10.0
    obs[12:24, 22:28] = False  # unobserved hole adjacent to 10m->40m jump!
    obs_depth[12:24, 22:28] = 0.0

    # Place two memory voxels projecting into the unobserved hole:
    # 1) mid-air ghost at z = 1.5 m -> MUST be blocked by occlusion-cone guard
    # 2) flat ground at z = 0.0 m -> MUST be kept (ground is <= 0.35 m)
    rot = np.asarray(chase.rotation_matrix(), np.float64)
    pos = np.asarray(chase.pos, np.float64)

    def _unproj_px(u: float, v: float, d: float) -> np.ndarray:
        rc = np.array([(u + 0.5 - chase.cx) / chase.fx * d, -(v + 0.5 - chase.cy) / chase.fy * d, d])
        return (pos + rc @ rot).astype(np.float32)

    p_midair = _unproj_px(24.0, 18.0, 20.0)  # z ~ 1.5 m
    p_ground = np.array([p_midair[0], p_midair[1], 0.05], np.float32)  # ground level
    pts = np.stack([p_midair, p_ground], axis=0)
    cols = np.array([[200, 50, 50], [80, 80, 80]], np.uint8)
    foot = np.array([2.5, 0.25], np.float32)  # huge 2.5m foot should also be clamped to max_foot_m=0.28
    age = np.array([1.0, 1.0], np.float64)

    layer = EWA.render_memory_clean(pts, cols, foot, age, chase, obs, obs_depth)
    # Mid-air pixel (18, 24) must be blocked by occlusion-cone guard
    assert not layer.observed[18, 24], "mid-air memory ghost inside car occlusion halo must be rejected"
    # Ground voxel projects below mid-air voxel and has height <= 0.35 m -> allowed if inside unobserved hole
    assert np.all(np.isfinite(layer.depth_m))


def test_bg_occlusion_fill_zero_fg_bleed():
    h, w = 40, 60
    img = np.zeros((h, w, 3), np.uint8)
    obs = np.ones((h, w), bool)
    obs_depth = np.full((h, w), 50.0, np.float32)  # far blue background at 50 m
    img[:, :] = (30, 80, 200)  # blue background

    # Foreground bright red car on left at 10 m
    obs_depth[10:30, 10:25] = 10.0
    img[10:30, 10:25] = (230, 20, 20)

    # Unfilled occlusion hole immediately behind car right edge [12:28, 25:33]
    taken = np.ones((h, w), bool)
    taken[12:28, 25:33] = False
    obs[12:28, 25:33] = False
    obs_depth[12:28, 25:33] = 0.0
    img[12:28, 25:33] = 0

    out, filled = EWA.bg_occlusion_fill(img, taken, obs, obs_depth)
    assert int((~taken & ~filled).sum()) == 0, "all occlusion holes must be filled"
    hole_rgb = out[12:28, 25:33]
    # Must strongly prefer far blue background over foreground red (guard blocks fg edge bleed)
    assert float(hole_rgb[..., 2].mean()) > float(hole_rgb[..., 0].mean()) + 40.0, f"expected blue bg dominance, got mean RGB {hole_rgb.mean(axis=(0,1))}"
    # Compare against disabled fg-edge guard (fg_edge_rel=100.0): guard must reduce red bleed substantially
    out_noguard, _ = EWA.bg_occlusion_fill(img, taken, obs, obs_depth, fg_edge_rel=100.0)
    assert float(hole_rgb[..., 0].mean()) < float(out_noguard[12:28, 25:33, 0].mean()) - 15.0

    # Already full frame -> no-op
    out2, filled2 = EWA.bg_occlusion_fill(out, np.ones((h, w), bool), obs, obs_depth)
    assert not filled2.any()

    # Zero donors (all unfilled) -> safe no-op, no NaN
    out3, filled3 = EWA.bg_occlusion_fill(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), bool), np.zeros((8, 8), bool), np.zeros((8, 8), np.float32))
    assert out3.dtype == np.uint8 and not filled3.any()


# ---------------------------------------------------------------------------
# 6. Property-based / deterministic fuzz tests
# ---------------------------------------------------------------------------

def _check_pipeline_invariants(depth: np.ndarray, rgb: np.ndarray, keep: np.ndarray):
    h, w = depth.shape
    cam = _make_cam(w, h, pos=(0.0, 0.0, 1.5), pitch_deg=-10.0)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=1, labels=None)
    sc = EWA.unproject_surfels(view)
    n = sc.pts.shape[0]
    assert sc.cols.shape == (n, 3) and sc.cols.dtype == np.uint8
    assert sc.tu.shape == (n, 3) and sc.tv.shape == (n, 3) and sc.normal.shape == (n, 3)
    assert sc.foot.shape == (n,) and sc.is_porous.shape == (n,) and sc.is_ground.shape == (n,)
    if n > 0:
        assert np.all(np.isfinite(sc.pts))
        assert np.all(np.isfinite(sc.tu))
        assert np.all(np.isfinite(sc.tv))
        assert np.all(np.isfinite(sc.normal))
        assert np.all(np.isfinite(sc.foot))
        assert np.all(sc.foot >= 0.0)
        assert np.allclose(np.linalg.norm(sc.normal, axis=1), 1.0, atol=1e-3)
    reg, coef = EWA.regularize_ground_plane(sc, min_points=20, min_inliers=12)
    if coef is not None:
        assert np.all(np.isfinite(coef))
    assert np.all(np.isfinite(reg.pts))
    assert np.all(np.isfinite(reg.normal))
    chase = _make_cam(20, 16, pos=(0.0, -4.0, 3.0), pitch_deg=-15.0)
    ren = EWA.render_ewa_surfels(reg, chase)
    assert ren.rgb.shape == (16, 20, 3) and ren.rgb.dtype == np.uint8
    assert ren.depth_m.shape == (16, 20) and np.all(np.isfinite(ren.depth_m))
    assert np.all(ren.depth_m >= 0.0)
    assert np.all(np.isfinite(ren.height_m))
    if ren.observed.any():
        assert np.all(ren.depth_m[ren.observed] > 0.0)


if HAS_HYPOTHESIS:
    @settings(max_examples=25, deadline=None)
    @given(
        seed=st.integers(min_value=0, max_value=10000),
        h=st.integers(min_value=2, max_value=12),
        w=st.integers(min_value=2, max_value=12),
        nan_frac=st.floats(min_value=0.0, max_value=0.6),
    )
    def test_property_fuzz_pipeline(seed: int, h: int, w: int, nan_frac: float):
        rng = np.random.default_rng(seed)
        depth = rng.uniform(1.0, 80.0, size=(h, w)).astype(np.float32)
        mask_nan = rng.random((h, w)) < nan_frac
        depth[mask_nan] = np.nan
        if rng.random() < 0.3:
            depth[0, 0] = -3.0
            depth[-1, -1] = np.inf
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        keep = rng.random((h, w)) > 0.1
        _check_pipeline_invariants(depth, rgb, keep)
else:
    def test_property_fuzz_pipeline():
        for seed in range(25):
            rng = np.random.default_rng(seed)
            h = int(rng.integers(2, 13))
            w = int(rng.integers(2, 13))
            depth = rng.uniform(1.0, 80.0, size=(h, w)).astype(np.float32)
            depth[rng.random((h, w)) < 0.25] = np.nan
            if seed % 3 == 0:
                depth[0, 0] = -2.0
                depth[-1, -1] = np.inf
            rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            keep = rng.random((h, w)) > 0.1
            _check_pipeline_invariants(depth, rgb, keep)


# ---------------------------------------------------------------------------
# 7. CLI opt-in wiring in scripts/rv_far_preview.py
# ---------------------------------------------------------------------------

def test_rv_far_preview_surfel_mode_cli_and_render():
    import rv_far_preview as P
    import test_rv_far_preview as TP

    a_def = P.parse_args(["--clip", "/tmp/c", "--out", "/tmp/o", "--start", "0"])
    assert a_def.surfel_mode == "legacy", "default surfel_mode must remain legacy"
    a_ewa = P.parse_args(["--clip", "/tmp/c", "--out", "/tmp/o", "--start", "0", "--surfel-mode", "ewa"])
    assert a_ewa.surfel_mode == "ewa"

    with tempfile.TemporaryDirectory() as td:
        cdir = TP.build_clip(Path(td))
        clip = P.Clip(cdir)
        road = P.road_classes(clip.sem)
        chase = P.make_chase(64, 48)
        enh_leg = P.make_enhance(clip)
        enh_ewa = P.make_enhance(clip)
        P.warm_memory(clip, enh_leg, 0, 2, "all", road)
        P.warm_memory(clip, enh_ewa, 0, 2, "all", road, surfel_mode="ewa")

        img_leg, m_leg = P.render_tick(clip, 4, chase, None, "all", road, "green", 1.0, enh=enh_leg, surfel_mode="legacy")
        img_ewa, m_ewa = P.render_tick(clip, 4, chase, None, "all", road, "green", 1.0, enh=enh_ewa, surfel_mode="ewa")

        assert img_leg.shape == (48, 64, 3) and img_leg.dtype == np.uint8
        assert img_ewa.shape == (48, 64, 3) and img_ewa.dtype == np.uint8
        assert "surfel_mode" not in m_leg and "px_bg_fill" not in m_leg
        assert m_ewa["surfel_mode"] == "ewa"
        assert "px_bg_fill" in m_ewa
        assert m_ewa["rgb_finite"] is True


def test_render_tick_default_pixels_match_legacy_not_ewa():
    import cv2
    import rv_far_preview as P
    import test_rv_far_preview as TP

    h, w = TP.H, TP.W
    yy, xx = np.mgrid[0:h, 0:w]
    # Sloped depth patch with a porous lower band and some isolated flying pixels.
    depth = (2000.0 * (1.02 ** yy)).astype(np.float64)
    depth[9:, :] += np.where(xx[9:, :] % 3 == 0, 1200.0, 0.0)
    depth = depth.astype(np.uint16)
    depth[:2, :] = int(TP.FAR_M * 100)
    sem = np.zeros((h, w), np.uint8)
    sem[:2, :] = TP.SKY

    with tempfile.TemporaryDirectory() as td:
        cdir = TP.build_clip(Path(td))
        for cid in TP.CAMS:
            for kind, arr in (("_depth", depth), ("_sem", sem)):
                for fp in (cdir / "raw" / (cid + kind) / "000").glob("*.png"):
                    assert cv2.imwrite(str(fp), arr)
        clip = P.Clip(cdir)
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        tick = 4

        def scene(sc):
            img = sc.rgb.copy()
            tr = P.future_track(clip, tick)
            rrgb, ralpha, _ = F.render_ribbon_layer(
                tr, chase, sc.depth_m, sc.observed, scene_height_m=sc.height_m, style="green"
            )
            F.composite_ribbon(img, rrgb, ralpha)
            return img

        leg_cloud, _ = P.gather(clip, tick, "all", road)
        ref_legacy = scene(F.render_splats(leg_cloud.pts, leg_cloud.cols, leg_cloud.foot, chase, labels=leg_cloud.labels))
        ewa_cloud, _ = P.gather_ewa(clip, tick, "all", road)
        ewa_cloud, _ = EWA.regularize_ground_plane(ewa_cloud)
        ref_ewa = scene(EWA.render_ewa_surfels(ewa_cloud, chase))

        # Capture the rendered scene before the HUD (which covers this small frame almost entirely).
        captured = []
        orig_hud = P.hud

        def capture_hud(img, *args, **kwargs):
            captured.append(img.copy())
            return orig_hud(img, *args, **kwargs)

        P.hud = capture_hud
        try:
            args = (clip, tick, chase, None, "all", road, "green", 1.0)
            img_default, m_default = P.render_tick(*args)
            img_legacy, _ = P.render_tick(*args, surfel_mode="legacy")
            img_ewa, _ = P.render_tick(*args, surfel_mode="ewa")
        finally:
            P.hud = orig_hud

        assert np.array_equal(img_default, img_legacy), "default render must be pixel-identical to legacy"
        assert not np.array_equal(img_default, img_ewa), "EWA render must differ from default legacy render"
        assert "surfel_mode" not in m_default and "px_bg_fill" not in m_default
        distinct = np.any(np.abs(img_default.astype(np.int16) - img_ewa.astype(np.int16)) > 20, axis=-1)
        assert int(distinct.sum()) >= 100, f"expected visibly distinct renders, got {int(distinct.sum())} px"

        # Swapping both modes would preserve relative equality/inequality; pin each mode to its renderer.
        assert len(captured) == 3
        assert np.array_equal(captured[0], ref_legacy), "default render_tick must use the legacy splat renderer"
        assert np.array_equal(captured[1], ref_legacy), "explicit legacy render_tick must use the legacy splat renderer"
        assert np.array_equal(captured[2], ref_ewa), "explicit ewa render_tick must use the EWA surfel renderer"


MAIN_METRICS_SHA = "abd7543ccf86ba87967895a7f848c3107833bdfa"  # origin/main merged into #442 before the flag-OFF fix


def _load_main_preview():
    import subprocess
    import types

    cp = subprocess.run(["git", "show", f"{MAIN_METRICS_SHA}:scripts/rv_far_preview.py"], cwd=ROOT, capture_output=True)
    assert cp.returncode == 0, f"git object {MAIN_METRICS_SHA} not available (CI needs fetch-depth: 0): {cp.stderr.decode('utf-8', 'replace')}"
    mod = types.ModuleType("rv_far_preview_main_metrics")
    mod.__file__ = str(ROOT / "scripts" / "rv_far_preview.py")
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(cp.stdout.decode("utf-8"), mod.__file__, "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    return mod


def _run_preview_cli(mod, cdir: Path, out: Path, extra: list[str]) -> dict:
    import contextlib
    import io
    import json
    from unittest import mock

    real_which = mod.shutil.which

    def which(name, *args, **kwargs):
        return None if name == "ffmpeg" else real_which(name, *args, **kwargs)

    with mock.patch.object(mod.shutil, "which", which), contextlib.redirect_stdout(io.StringIO()):
        mod.main(["--clip", str(cdir), "--out", str(out), "--start", "3", "--frames", "3",
                  "--width", "64", "--height", "48", "--target-fps", "30"] + extra)
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_flag_off_metrics_keys_match_main():
    import rv_far_preview as P
    import test_rv_far_preview as TP

    B = _load_main_preview()
    failures = []

    def same_keys(label, got, expected):
        if set(got) != set(expected):
            failures.append(f"{label}: extra={sorted(set(got) - set(expected))} missing={sorted(set(expected) - set(got))}")

    def render_sequence(mod, cdir, enhanced, kwargs):
        clip = mod.Clip(cdir)
        road = mod.road_classes(clip.sem)
        chase = mod.make_chase(64, 48)
        enh = None
        if enhanced:
            enh = mod.make_enhance(clip)
            mod.warm_memory(clip, enh, 0, 2, "all", road)
        return [mod.render_tick(clip, k, chase, None, "all", road, "green", 1.0, enh=enh, **kwargs)[1] for k in (3, 4, 5)]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cdir = TP.build_clip(root)
        checked = 0
        for enhanced in (False, True):
            kind = "enhanced" if enhanced else "plain"
            base = render_sequence(B, cdir, enhanced, {})
            variants = (("default", {}), ("legacy", {"surfel_mode": "legacy"}))
            for name, kwargs in variants:
                got = render_sequence(P, cdir, enhanced, kwargs)
                assert len(got) == len(base) == 3
                for g, b in zip(got, base):
                    assert g["i"] == b["i"]
                    same_keys(f"render_tick {kind} {name} tick {g['i']}", g, b)
                    checked += 1

            plain_arg = [] if enhanced else ["--legacy"]
            base_cli = _run_preview_cli(B, cdir, root / f"{kind}_main", plain_arg)
            assert len(base_cli["frames"]) > 0
            for name, kwargs in variants:
                flags = list(plain_arg) + ([] if not kwargs else ["--surfel-mode", "legacy"])
                cli = _run_preview_cli(P, cdir, root / f"{kind}_{name}", flags)
                same_keys(f"metrics.json {kind} {name}", cli, base_cli)
                assert len(cli["frames"]) == len(base_cli["frames"])
                for g, b in zip(cli["frames"], base_cli["frames"]):
                    assert g["i"] == b["i"]
                    same_keys(f"metrics.json frame {kind} {name} tick {g['i']}", g, b)
                    checked += 1
        assert checked >= 12 + 8
    assert not failures, "flag-OFF metrics keys differ from main:\n" + "\n".join(failures)


def test_flag_on_metrics_emit_surfel_keys():
    import rv_far_preview as P
    import test_rv_far_preview as TP

    B = _load_main_preview()
    fill_errors = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cdir = TP.build_clip(root)
        for enhanced in (False, True):
            kind = "enhanced" if enhanced else "plain"
            clip = P.Clip(cdir)
            road = P.road_classes(clip.sem)
            chase = P.make_chase(64, 48)
            base_clip = B.Clip(cdir)
            enh = P.make_enhance(clip) if enhanced else None
            base_enh = B.make_enhance(base_clip) if enhanced else None
            _, m = P.render_tick(clip, 4, chase, None, "all", road, "green", 1.0, enh=enh, surfel_mode="ewa")
            _, b = B.render_tick(base_clip, 4, chase, None, "all", road, "green", 1.0, enh=base_enh)
            added = {"surfel_mode", "px_bg_fill"} if enhanced else {"surfel_mode"}
            assert set(m) == set(b) | added, (kind, sorted(set(m) ^ (set(b) | added)))
            assert m["surfel_mode"] == "ewa"
            if enhanced:
                assert isinstance(m["px_bg_fill"], int) and 0 <= m["px_bg_fill"] <= 64 * 48
                # 64x48 synthetic fixture: EWA fills exactly 38 background pixels per enhanced frame.
                if m["px_bg_fill"] != 38:
                    fill_errors.append(f"render_tick enhanced tick 4: px_bg_fill={m['px_bg_fill']!r}, expected 38")

            plain_arg = [] if enhanced else ["--legacy"]
            cli = _run_preview_cli(P, cdir, root / f"{kind}_ewa", plain_arg + ["--surfel-mode", "ewa"])
            base_cli = _run_preview_cli(B, cdir, root / f"{kind}_main", plain_arg)
            assert cli["surfel_mode"] == "ewa"
            assert set(cli) == set(base_cli) | {"surfel_mode"}
            assert cli["frames"] and len(cli["frames"]) == len(base_cli["frames"])
            assert [g["i"] for g in cli["frames"]] == [3, 4, 5]
            for g, bg in zip(cli["frames"], base_cli["frames"]):
                assert set(g) == set(bg) | added
                assert g["surfel_mode"] == "ewa"
                if enhanced:
                    assert isinstance(g["px_bg_fill"], int) and 0 <= g["px_bg_fill"] <= 64 * 48
                    if g["px_bg_fill"] != 38:
                        fill_errors.append(f"metrics.json enhanced tick {g['i']}: px_bg_fill={g['px_bg_fill']!r}, expected 38")
    assert not fill_errors, "; ".join(fill_errors)


def main() -> int:
    tests = [
        test_unproject_smooth_surface_invariants,
        test_unproject_porous_foliage_no_6x_confetti_inflation,
        test_unproject_flying_pixel_and_sky_fringe_rejection,
        test_unproject_edge_cases,
        test_merge_surfel_clouds_rigid_transform,
        test_regularize_ground_plane_exact_quadratic_with_outliers,
        test_regularize_ground_plane_degenerate_fallbacks,
        test_render_ewa_occlusion_and_fuzzy_blending,
        test_render_ewa_empty_and_nonfinite_sanitization,
        test_carve_memory_strict_v2_unbounded_and_true_sky,
        test_render_memory_clean_occlusion_cone_guard,
        test_bg_occlusion_fill_zero_fg_bleed,
        test_property_fuzz_pipeline,
        test_rv_far_preview_surfel_mode_cli_and_render,
        test_render_tick_default_pixels_match_legacy_not_ewa,
        test_flag_off_metrics_keys_match_main,
        test_flag_on_metrics_emit_surfel_keys,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"rv_ewa_surfel tests: {len(tests) - failed}/{len(tests)} passed (hypothesis={HAS_HYPOTHESIS})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
