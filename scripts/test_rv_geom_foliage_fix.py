#!/usr/bin/env python3
"""Fail-first regression tests for the 3 Reality View visual bugs (gvd/rv-geom-foliage-fix):

(a) Flat roads/surfaces looking wavy (coarse-camera splat shingling in render_splats).
(b) Stray random dots inside occluded cones in front of cars (flying depth-edge pixels,
    isolated observed splat speckles, and elevated memory ghosts trapped behind foreground cars).
(c) Trees/foliage turning into scattered random dots (non-planar depth-jump footprint blowup).

Offline CPU only, NumPy + stdlib fallback (no pytest required), cp1252-safe ASCII output.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_far_view as F  # noqa: E402
import math
from python.viz.reality_view_c import UNKNOWN_RGB, CameraPose  # noqa: E402

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def _make_cam(pos, pitch_deg: float, fov_v_deg: float, width: int, height: int, near_m: float = 0.5) -> CameraPose:
    pr = math.radians(pitch_deg)
    fwd = (0.0, math.cos(pr), math.sin(pr))
    up = (0.0, -math.sin(pr), math.cos(pr))
    fy = 0.5 * height / math.tan(0.5 * math.radians(fov_v_deg))
    return CameraPose(
        cam_id="test", pos=pos, right=(1.0, 0.0, 0.0), fwd=fwd, up=up,
        fx=fy, fy=fy, cx=0.5 * width, cy=0.5 * height,
        width=width, height=height, near_m=near_m, far_m=F.RV_FAR_UNBOUNDED_M,
    )


def _chase_cam(width: int = 160, height: int = 120) -> CameraPose:
    return _make_cam((0.0, -14.0, 7.0), -11.0, 50.0, width, height, near_m=0.5)


def _front_cam(fov_v_deg: float = 40.0, width: int = 64, height: int = 48) -> CameraPose:
    return _make_cam((0.0, 0.0, 1.5), -6.0, fov_v_deg, width, height, near_m=0.1)


# ---- (a) Flat road waviness / coarse-splat shingling ----

def test_a_anti_shingle_eliminates_coarse_over_fine_road_waves() -> None:
    """Coarse wide splats must not shingle over finer narrow/main road centers."""
    chase = _chase_cam(160, 120)
    # Sloped flat road along y = 10..40 m, z = 0.08 * (y - 10)
    ys_fine = np.linspace(10.0, 40.0, 180)
    xs_fine = np.linspace(-2.0, 2.0, 15)
    gx, gy = np.meshgrid(xs_fine, ys_fine)
    pts_fine = np.stack([gx.ravel(), gy.ravel(), 0.08 * (gy.ravel() - 10.0)], axis=1)
    cols_fine = np.full((pts_fine.shape[0], 3), (120, 120, 120), np.uint8)
    foot_fine = np.full(pts_fine.shape[0], 0.08, np.float64)

    # Sparse coarse wide points on the exact same road with large footprint (rad ~ 3)
    ys_coarse = np.linspace(12.0, 38.0, 6)
    xs_coarse = np.linspace(-1.5, 1.5, 5)
    cx, cy = np.meshgrid(xs_coarse, ys_coarse)
    pts_coarse = np.stack([cx.ravel(), cy.ravel(), 0.08 * (cy.ravel() - 10.0)], axis=1)
    cols_coarse = np.full((pts_coarse.shape[0], 3), (220, 40, 40), np.uint8)
    foot_coarse = np.full(pts_coarse.shape[0], 1.6, np.float64)

    pts = np.concatenate([pts_fine, pts_coarse], axis=0)
    cols = np.concatenate([cols_fine, cols_coarse], axis=0)
    foot = np.concatenate([foot_fine, foot_coarse], axis=0)
    labs = np.concatenate([np.zeros(pts_fine.shape[0], np.int32), np.ones(pts_coarse.shape[0], np.int32)])

    sc_legacy = F.render_splats(pts, cols, foot, chase, labels=labs, anti_shingle=False)
    sc_fixed = F.render_splats(pts, cols, foot, chase, labels=labs, anti_shingle=True)

    # Measure vertical height sign flips along the center column u = 80
    u0 = 80
    sc_fine_only = F.render_splats(pts_fine, cols_fine, foot_fine, chase, anti_shingle=False)
    inside = sc_fine_only.observed[:, u0]
    hm_true = sc_fine_only.height_m[inside, u0]
    hm_leg = sc_legacy.height_m[inside, u0]
    hm_fix = sc_fixed.height_m[inside, u0]
    err_leg = float(np.abs(hm_leg - hm_true).max())
    err_fix = float(np.abs(hm_fix - hm_true).max())
    dh_leg = float(np.abs(np.diff(hm_leg)).max())
    dh_fix = float(np.abs(np.diff(hm_fix)).max())

    assert err_leg > 0.15, f"expected legacy shingling height error > 0.15m, got {err_leg:.4f}m"
    assert err_fix < 0.04, f"anti_shingle should eliminate shingling height error, got {err_fix:.4f}m"
    assert dh_fix < dh_leg * 0.5, (dh_fix, dh_leg)
    # Coarse splat fringes should not dominate fine-covered pixels
    coarse_leg = int((sc_legacy.label == 1).sum())
    coarse_fix = int((sc_fixed.label == 1).sum())
    assert coarse_fix < coarse_leg, (coarse_fix, coarse_leg)


def test_a_anti_shingle_preserves_foreground_occlusion_and_gap_fill() -> None:
    """Anti-shingle must still let a real foreground object occlude background and fill real gaps."""
    chase = _chase_cam(120, 90)
    # Background road point at y=25, z=0 and a real foreground car point directly in front at y=10, z=0.8
    # Plus an isolated coarse point in a gap at x=3, y=20, z=0 with foot=1.5 (rad >= 2)
    pts = np.array([
        [0.0, 25.0, 0.0],   # bg road (fine)
        [0.0, 10.0, 1.0],   # fg car (small splat, closer by ~15m)
        [3.0, 20.0, 0.0],   # coarse point in an otherwise empty gap
    ], np.float64)
    cols = np.array([[100, 100, 100], [10, 200, 10], [200, 200, 10]], np.uint8)
    foot = np.array([0.1, 0.6, 1.8], np.float64)
    labs = np.array([0, 1, 2], np.int32)

    sc = F.render_splats(pts, cols, foot, chase, labels=labs, anti_shingle=True)
    # Foreground car (label 1) must draw a multi-pixel splat and win over bg where they overlap
    assert int((sc.label == 1).sum()) >= 1
    # Coarse point in empty gap (label 2) must still expand to fill its gap (> 1 pixel)
    assert int((sc.label == 2).sum()) >= 9, int((sc.label == 2).sum())

    # Exact foreground-over-background test on the SAME projected pixel with fg ring m=1
    # Place bg at (u, v) and fg 1 px below so fg's m=1 fringe covers bg's center (u, v)
    c_bg = np.array([0.0, 30.0, 0.0])
    # Ray through chase toward c_bg, then step 10m closer along ray + slight v offset
    d_vec = c_bg - np.asarray(chase.pos)
    c_fg = np.asarray(chase.pos) + d_vec * 0.55
    sc2 = F.render_splats(
        np.vstack([c_bg, c_fg]),
        np.array([[50, 50, 50], [250, 10, 10]], np.uint8),
        np.array([0.05, 0.8], np.float64),
        chase,
        labels=np.array([0, 1], np.int32),
        anti_shingle=True,
    )
    # Foreground is ~18m closer while bias is ~1.2m -> foreground MUST win at bg's pixel
    assert int((sc2.label == 0).sum()) == 0, "foreground object must occlude background even at m>=1"
    assert int((sc2.label == 1).sum()) >= 9


def test_a_anti_shingle_bias_zero_and_tiebreak() -> None:
    """shingle_bias=0 behaves like pure -zc; shingle_bias > 0 strictly penalizes off-center fringe."""
    chase = _chase_cam(80, 60)
    # Two points 1 px apart vertically: nearer coarse point (foot=2.0) vs slightly farther fine point (+0.4m)
    p_fine = np.array([0.0, 20.0, 0.0])
    # Project p_fine to get exact pixel, then offset p_coarse 1 px down in v and 0.4 m closer in zc
    rot = chase.rotation_matrix()
    cf = (p_fine - np.asarray(chase.pos)) @ rot.T
    zc_c = cf[2] - 0.4
    yc_c = cf[1] - (zc_c / chase.fy) * 1.0  # 1 px lower in image (v + 1)
    p_coarse = np.asarray(chase.pos) + np.array([cf[0] * zc_c / cf[2], yc_c, zc_c]) @ rot

    pts = np.vstack([p_fine, p_coarse])
    cols = np.array([[10, 20, 30], [200, 100, 50]], np.uint8)
    foot = np.array([0.05, 2.0], np.float64)
    labs = np.array([10, 20], np.int32)

    u_f = int(np.floor(chase.cx + chase.fx * cf[0] / cf[2]))
    v_f = int(np.floor(chase.cy - chase.fy * cf[1] / cf[2]))

    sc_zero = F.render_splats(pts, cols, foot, chase, labels=labs, anti_shingle=True, shingle_bias=0.0)
    sc_bias = F.render_splats(pts, cols, foot, chase, labels=labs, anti_shingle=True, shingle_bias=1.5)
    assert sc_zero.label[v_f, u_f] == 20, "with zero bias, nearer coarse fringe wins"
    assert sc_bias.label[v_f, u_f] == 10, "with bias=1.5, fine center wins over coarse fringe"


# ---- (b) Stray random dots inside occluded cones in front of cars ----

def test_b1_filter_depth_edges_drops_flying_pixels_keeps_solid_objects() -> None:
    """Flying mixed-depth silhouette pixels are dropped; solid cars, poles, and road stay intact."""
    h, w = 24, 32
    d = np.full((h, w), 35.0, np.float64)
    # Solid foreground car block: 6x8 at d = 12.0 m
    d[8:14, 10:18] = 12.0
    # Solid thin pole/sign: 4x3 at d = 18.0 m
    d[6:10, 24:27] = 18.0
    # Flying mixed-depth pixels right along car silhouette (1-px and 2-px stray dots at d = 22.0 m)
    d[7, 13] = 22.0
    d[10, 18] = 22.0
    d[11, 18] = 22.0  # 2-pixel flying pair: each has only 1 consistent neighbor (< 3)
    valid = np.ones((h, w), bool)

    kept = F.filter_depth_edges(d, valid)
    # Flying pixels dropped
    assert not kept[7, 13], "1-px flying pixel on car silhouette must be dropped"
    assert not kept[10, 18] and not kept[11, 18], "2-px flying pair must be dropped"
    # Solid car 100% preserved (even its corners have 3 consistent 8-neighbors!)
    assert kept[8:14, 10:18].all(), "solid car must be completely preserved"
    # Solid 4x3 pole 100% preserved
    assert kept[6:10, 24:27].all(), "solid 3-px wide pole must be preserved"
    # Background road away from flying pixels preserved
    assert kept[0:5, :].all() and kept[16:, :].all()


def test_b1_filter_depth_edges_boundaries() -> None:
    """Pin exact min_agree (1 vs 2, preserving grazing road rows) and jump threshold boundaries."""
    h, w = 10, 10
    # Case 1: 2-pixel flying pair (each has 1 consistent neighbor < default min_agree=2) on a jump -> dropped
    d = np.full((h, w), 30.0, np.float64)
    d[4, 4] = 10.0
    d[4, 5] = 10.0
    kept = F.filter_depth_edges(d, np.ones((h, w), bool))
    assert not kept[4, 4] and not kept[4, 5]

    # Case 2: continuous 1-row grazing road line (interior pixels have 2 left/right neighbors == min_agree=2) -> kept!
    d_row = np.full((h, w), 50.0, np.float64)
    d_row[5, :] = 20.0  # steep vertical jump to rows 4 and 6, but continuous horizontally
    kept_row = F.filter_depth_edges(d_row, np.ones((h, w), bool))
    assert kept_row[5, 1:-1].all(), "grazing road row (agree=2 left+right) must be preserved"

    # Case 3: small depth step below jump threshold (0.4m at d=4m -> jump_tol=max(0.55, 0.32)=0.55) -> kept even if 1 px
    d3 = np.full((h, w), 4.0, np.float64)
    d3[5, 5] = 4.4
    kept3 = F.filter_depth_edges(d3, np.ones((h, w), bool))
    assert kept3[5, 5], "sub-threshold depth step is not a flying edge pixel"

    # Case 4: relative jump threshold at long range (d=20m -> jump_tol=max(0.55, 1.6)=1.6m)
    d4 = np.full((h, w), 20.0, np.float64)
    d4[5, 5] = 21.5  # diff 1.5 <= 1.6 -> kept
    assert F.filter_depth_edges(d4, np.ones((h, w), bool))[5, 5]
    d4[5, 5] = 22.0  # diff 2.0 > 1.6 -> dropped
    assert not F.filter_depth_edges(d4, np.ones((h, w), bool))[5, 5]


def test_b2_prune_isolated_splats_clears_cone_dots_keeps_real_objects() -> None:
    """Tiny isolated observed islands (<= max_island_px) in unobserved cones are cleared."""
    h, w = 80, 100
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = np.asarray(UNKNOWN_RGB, np.uint8)
    depth = np.zeros((h, w), np.float32)
    obs = np.zeros((h, w), bool)
    hgt = np.zeros((h, w), np.float32)
    lab = np.full((h, w), -1, np.int32)

    def paint(ys, xs, col=(150, 150, 150), d=20.0, z=0.5, l=2):
        rgb[ys, xs] = col
        depth[ys, xs] = d
        obs[ys, xs] = True
        hgt[ys, xs] = z
        lab[ys, xs] = l

    # Main observed road/scene region
    paint(slice(50, 80), slice(0, 100), d=15.0, z=0.0, l=2)
    # Stray 1-px dot in occluded cone
    paint(20, 40, d=25.0, z=0.8, l=5)
    # Stray 3x3 (9-px) dot in occluded cone
    paint(slice(15, 18), slice(60, 63), d=26.0, z=0.9, l=5)
    # Boundary 4x6 (24-px) island -> dropped at max_island_px=24
    paint(slice(5, 9), slice(10, 16), d=28.0, z=1.0, l=5)
    # Real 5x5 (25-px) object AND a 1x25 thin bar (25-px, no 5x5 core) -> both kept at max_island_px=24
    paint(slice(5, 10), slice(80, 85), d=28.0, z=1.0, l=4)
    paint(35, slice(10, 35), d=28.0, z=1.0, l=4)

    sc = F.SplatRender(rgb, depth, obs, lab, 500, hgt)
    pruned = F.prune_isolated_splats(sc, max_island_px=24)

    # Stray islands cleared completely
    assert not pruned.observed[20, 40]
    assert not pruned.observed[15:18, 60:63].any()
    assert not pruned.observed[5:9, 10:16].any()
    assert tuple(pruned.rgb[20, 40].tolist()) == tuple(UNKNOWN_RGB)
    assert pruned.depth_m[20, 40] == 0.0 and pruned.height_m[20, 40] == 0.0 and pruned.label[20, 40] == -1
    # 25-px real objects (both 5x5 and 1x25 thin bar) and main road 100% preserved
    assert pruned.observed[5:10, 80:85].all()
    assert pruned.observed[35, 10:35].all()
    assert pruned.observed[50:80, :].all()
    # Original SplatRender is not mutated
    assert sc.observed[20, 40]


def test_b3_carve_occluded_elevated_evicts_moving_car_ghosts_keeps_ground() -> None:
    """Elevated memory voxels trapped inside a foreground car's occluded cone are evicted; ground stays."""
    cam = _front_cam(fov_v_deg=45.0, width=64, height=48)
    # Observed depth: foreground car at d = 14 m covering center of image
    depth = np.full((48, 64), 40.0, np.float32)
    depth[16:36, 20:44] = 14.0

    # Memory points in ego/world frame (identity world_to_ego):
    # 0: elevated ghost IN FRONT of car (y=10, z=0.8) -> carved by normal free-space ray
    # 1: elevated ghost BEHIND car inside occluded cone (y=22, z=0.8) -> carved ONLY when carve_occluded_elevated=True
    # 2: static ground/road BEHIND car inside occluded cone (y=22, z=0.0) -> ALWAYS preserved (z < 0.35)
    # 3: static surface AT observed car depth (y=14, z=0.8) -> ALWAYS preserved (|zc - d_obs| < margin)
    # 4: elevated point BEYOND max_range_m (y=90, z=1.0) -> preserved when max_range_m=80
    pts = np.array([
        [0.0, 10.0, 0.8],
        [0.0, 22.0, 0.8],
        [0.0, 22.0, 0.0],
        [0.0, 22.0, 0.25],  # low static curb (z_min_m=0.15 <= 0.25 < occluded_z_min_m=0.35) -> preserved
        [0.0, 14.0, 0.8],
        [0.0, 90.0, 1.0],
    ], np.float64)
    cols = np.full((6, 3), 128, np.uint8)
    foot = np.full(6, 0.2, np.float64)

    # Default carve_occluded_elevated=False keeps point 1
    m_off = F.WorldMemory()
    m_off.add(pts, cols, foot, t_s=1.0)
    d_off = m_off.carve_dynamic(lambda p: p, [(cam, depth)], max_range_m=80.0, carve_occluded_elevated=False)
    rem_off = [tuple(np.round(p, 1)) for p in m_off.points()[0]]
    assert d_off == 1, (d_off, rem_off)
    assert (0.0, 22.0, 0.8) in rem_off

    # With carve_occluded_elevated=True, point 1 is evicted while points 2, 3, 4 survive
    m_on = F.WorldMemory()
    m_on.add(pts, cols, foot, t_s=1.0)
    d_on = m_on.carve_dynamic(lambda p: p, [(cam, depth)], max_range_m=80.0, carve_occluded_elevated=True)
    rem_on = [tuple(np.round(p, 1)) for p in m_on.points()[0]]
    assert d_on == 2, (d_on, rem_on)
    assert (0.0, 10.0, 0.8) not in rem_on
    assert (0.0, 22.0, 0.8) not in rem_on, "elevated ghost in occluded cone must be evicted"
    assert (0.0, 22.0, 0.0) in rem_on, "static ground in occluded cone must be preserved"
    assert (0.0, 22.0, 0.2) in rem_on or any(abs(p[2] - 0.25) < 0.02 for p in m_on.points()[0]), "low curb < occluded_z_min_m must be preserved"
    assert (0.0, 14.0, 0.8) in rem_on, "observed surface at d_obs must be preserved"
    assert (0.0, 90.0, 1.0) in rem_on, "point beyond max_range_m must be preserved"


# ---- (c) Trees/foliage turning into scattered random dots ----

def test_c_planar_stretch_keeps_foliage_crisp_and_road_stretched() -> None:
    """planar_stretch=True keeps noisy foliage at lateral footprint while stretching smooth grazing roads."""
    cam = _front_cam(fov_v_deg=45.0, width=40, height=32)
    h, w = 32, 40
    rgb = np.full((h, w, 3), (80, 140, 60), np.uint8)

    # 1. Smooth grazing flat road (z = 0 plane): depth varies smoothly row by row
    yy, xx = np.mgrid[0:h, 0:w]
    dirs_c = np.stack([(xx + 0.5 - cam.cx) / cam.fx, -(yy + 0.5 - cam.cy) / cam.fy, np.ones((h, w))], axis=-1)
    dirs_e = dirs_c @ cam.rotation_matrix()
    # Lower half of image looks down at ground plane z = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t_road = np.where(dirs_e[..., 2] < -0.05, (0.0 - cam.pos[2]) / dirs_e[..., 2], np.nan)
    d_road = np.where(np.isfinite(t_road) & (t_road > 2.0) & (t_road < 80.0), t_road, np.nan).astype(np.float32)
    v_road = F.SourceFrame(cam=cam, rgb=rgb, depth_m=d_road)
    _, _, f_road_leg = F.unproject_unbounded(v_road, planar_stretch=False)
    _, _, f_road_fix = F.unproject_unbounded(v_road, planar_stretch=True)
    # Interior grazing road points must still stretch well above lateral!
    lat_road = d_road[np.isfinite(d_road)] / min(cam.fx, cam.fy)
    assert float(np.median(f_road_fix)) > float(np.median(f_road_leg)) * 0.90
    assert float(np.median(f_road_fix / lat_road)) > 1.5, "grazing road must still stretch above lateral"

    # 2. Noisy tree/foliage canopy: alternating leaf/branch depths jumping 2-5 m between neighbors
    rng = np.random.default_rng(7)
    d_tree = np.where(((yy + xx) % 2) == 0, 20.0, 24.5) + rng.uniform(-0.8, 0.8, size=(h, w))
    v_tree = F.SourceFrame(cam=cam, rgb=rgb, depth_m=d_tree.astype(np.float32))
    _, _, f_tree_leg = F.unproject_unbounded(v_tree, planar_stretch=False)
    _, _, f_tree_fix = F.unproject_unbounded(v_tree, planar_stretch=True)
    lat = d_tree.ravel() / min(cam.fx, cam.fy)
    # Legacy blows up foliage to ~6x lateral; planar_stretch keeps foliage at ~1x lateral!
    assert float(np.median(f_tree_leg / lat)) > 4.0, float(np.median(f_tree_leg / lat))
    assert float(np.median(f_tree_fix / lat)) <= 1.05, float(np.median(f_tree_fix / lat))


def test_c_planar_stretch_curv_boundary_and_merge_wiring() -> None:
    """Pin planar_curv_max boundary and verify merge_cameras + unproject_labels honor filter_edges/planar_stretch."""
    cam = _front_cam(fov_v_deg=45.0, width=12, height=12)
    rgb = np.full((12, 12, 3), 100, np.uint8)
    labs = np.arange(144, dtype=np.int32).reshape(12, 12)
    # 1. Flying pixel in center of a flat depth plane -> dropped by merge_cameras(filter_edges=True)
    d = np.full((12, 12), 20.0, np.float32)
    d[6, 6] = 10.0  # 1-px flying pixel on 10m jump
    v = F.SourceFrame(cam=cam, rgb=rgb, depth_m=d, labels=labs)
    mc_off = F.merge_cameras([("main", v, None)], filter_edges=False, planar_stretch=False)
    mc_on = F.merge_cameras([("main", v, None)], filter_edges=True, planar_stretch=True)
    assert mc_off.pts.shape[0] == 144 and mc_on.pts.shape[0] == 143
    assert mc_on.labels.shape[0] == 143 and (6 * 12 + 6) not in mc_on.labels

    # 2. Angular curvature boundary at r=4 on a 48x64 cam (lat4 ~ 0.25 m):
    # r<=4: +2.0 m/row; r>4: +0.4 m/row -> angle ~25-30 deg (1 - cos ~ 0.11), fmin(fwd, bwd) ~ 0.48 m > 1.5*lat4
    cam2 = _front_cam(fov_v_deg=45.0, width=64, height=48)
    rgb2 = np.full((48, 64, 3), 100, np.uint8)
    d_kink = np.full((48, 64), 10.0, np.float32)
    for r in range(48):
        d_kink[r, :] = 6.0 + (2.0 * r if r <= 4 else 8.0 + 0.4 * (r - 4))
    vk = F.SourceFrame(cam=cam2, rgb=rgb2, depth_m=d_kink)
    _, _, f_loose = F.unproject_unbounded(vk, planar_stretch=True, planar_curv_max=0.35)
    _, _, f_tight = F.unproject_unbounded(vk, planar_stretch=True, planar_curv_max=0.05)
    lat4 = float(d_kink[4, 32] / min(cam2.fx, cam2.fy))
    assert float(f_loose[4 * 64 + 32]) > lat4 * 1.5
    assert float(f_tight[4 * 64 + 32]) <= lat4 * 1.01


# ---- End-to-end rv_far_preview wiring ----

def test_preview_enh_enables_geom_fix_by_default() -> None:
    """make_enhance enables geom_fix by default and render_tick wires all 3 fixes cleanly."""
    if cv2 is None:
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv_geom_fix_"))
    try:
        clip = P.Clip(TP.build_clip(tmp))
        road = P.road_classes(clip.sem)
        enh = P.make_enhance(clip)
        assert enh.geom_fix is True
        chase = P.make_chase(160, 90)
        img, m = P.render_tick(clip, 3, chase, None, "all", road, "green", 1.0, enh=enh)
        assert img.shape == (90, 160, 3) and m["rgb_finite"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


ALL_TESTS = [
    test_a_anti_shingle_eliminates_coarse_over_fine_road_waves,
    test_a_anti_shingle_preserves_foreground_occlusion_and_gap_fill,
    test_a_anti_shingle_bias_zero_and_tiebreak,
    test_b1_filter_depth_edges_drops_flying_pixels_keeps_solid_objects,
    test_b1_filter_depth_edges_boundaries,
    test_b2_prune_isolated_splats_clears_cone_dots_keeps_real_objects,
    test_b3_carve_occluded_elevated_evicts_moving_car_ghosts_keeps_ground,
    test_c_planar_stretch_keeps_foliage_crisp_and_road_stretched,
    test_c_planar_stretch_curv_boundary_and_merge_wiring,
    test_preview_enh_enables_geom_fix_by_default,
]


def main() -> None:
    for fn in ALL_TESTS:
        fn()
    print(f"test_rv_geom_foliage_fix: {len(ALL_TESTS)}/{len(ALL_TESTS)} OK")


if __name__ == "__main__":
    main()
