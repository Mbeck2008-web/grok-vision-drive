"""Breaker property / fuzz tests for python/viz/rv_bev_densify.py (gvd/rv-3d-densify).

Invariants I1..I13: scratch/rv3d/prereg_invariants.md. Spec ACs: synthetic 2-cam scene recovers the ground plane; vertical walls
not extended; dynamic cells untouched; flag-off render byte-identical. Hypothesis is a dev-only dep (requirements-dev.txt): the
property block skips visibly without it, every hand-written example check still runs.
"""
from __future__ import annotations

import dataclasses
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None

from python.viz import rv_bev_densify as DZ  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402

ASPHALT, GRASS, WALL, CAR = 2, 9, 4, 5
GROUND = frozenset({ASPHALT, GRASS})
DYN = frozenset({CAR})
C = DZ.BEV_CELL_M


def cloud_from_cells(cells, *, per=4, z=0.0, label=ASPHALT, src=0, rgb=(100, 110, 120), zfun=None, jitter=0.0, seed=0):
    """'per' points per (ix, iy) cell, strictly inside the cell."""
    rng = np.random.default_rng(seed)
    pts, cols = [], []
    for ix, iy in cells:
        u = rng.uniform(0.1, 0.9, (per, 2))
        x = (ix + u[:, 0]) * C
        y = (iy + u[:, 1]) * C
        zz = np.full(per, z) if zfun is None else zfun(x, y)
        zz = zz + rng.uniform(-jitter, jitter, per)
        pts.append(np.stack([x, y, zz], 1))
        cols.append(np.tile(np.asarray(rgb, np.uint8), (per, 1)))
    n = per * len(cells)
    if n == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0, np.int32), np.empty(0, np.int8)
    return (np.concatenate(pts), np.concatenate(cols), np.full(n, label, np.int32), np.full(n, src, np.int8))


def cat(*clouds):
    return tuple(np.concatenate([c[k] for c in clouds]) for k in range(4))


def run(cloud, **kw):
    p, c, lab, s = cloud
    foot = kw.pop("foot", np.full(p.shape[0], 0.5))
    return DZ.densify(p, c, foot, lab, s, ground_ids=GROUND, dynamic_ids=DYN, **kw)


def block(x0, x1, y0, y1, minus=()):
    rm = set(minus)
    return [(x, y) for x in range(x0, x1) for y in range(y0, y1) if (x, y) not in rm]


def fill_cells(res):
    x, y = DZ.decode_keys(res.fill.keys)
    return set(zip(x.tolist(), y.tolist()))


# ---------------------------------------------------------------- example checks (always run)

def check_tags_and_cam_count() -> None:
    g = cloud_from_cells([(0, 0)], src=0)
    g2 = cloud_from_cells([(0, 0)], src=3)
    car = cloud_from_cells([(5, 5)], label=CAR, src=1, z=0.8)
    wall = cloud_from_cells([(9, 9)], label=WALL, src=2, zfun=lambda x, y: np.linspace(0.0, 3.0, x.size))
    res = run(cat(g, g2, car, wall), memory=make_mem(cloud_from_cells([(20, 20)], per=1, label=GRASS)), t_now=1.0)
    grid = res.grid
    tag = {k: i for i, k in enumerate(grid.keys.tolist())}
    k = lambda a, b: tag[int(DZ.cell_keys(np.array([a]), np.array([b]))[0])]  # noqa: E731
    assert grid.ground[k(0, 0)] and grid.cam_count[k(0, 0)] == 2 and grid.seen[k(0, 0)]
    assert grid.dynamic[k(5, 5)] and not grid.ground[k(5, 5)]
    assert not grid.ground[k(9, 9)] and not grid.dynamic[k(9, 9)], "a wall is neither ground nor dynamic"
    assert grid.hidden[k(20, 20)] and not grid.seen[k(20, 20)] and grid.cam_count[k(20, 20)] == 0, "memory-only = hidden"
    assert res.stats["cells_hidden"] == 1 and res.stats["cells_dynamic"] == 1
    print("check_tags_and_cam_count OK")


def check_small_holes_filled_edges_not_grown() -> None:
    holes = [(5, 5), (12, 12), (13, 12), (12, 13), (13, 13)]
    cl = cloud_from_cells(block(0, 20, 0, 20, holes))
    res = run(cl)
    got = fill_cells(res)
    assert got == set(holes), f"exactly the interior holes close: {sorted(got)}"
    assert res.fill_pts.shape == (5, 3) and res.fill_pts.dtype == np.float64
    assert np.all(res.fill_labels == ASPHALT) and np.all(res.fill_source == DZ.SRC_FILL)
    assert np.allclose(res.fill_pts[:, 2], 0.0) and np.all(np.isfinite(res.fill_pts))
    x, y = DZ.decode_keys(res.fill.keys)
    assert np.allclose(res.fill_pts[:, 0], (x + 0.5) * C) and np.allclose(res.fill_pts[:, 1], (y + 0.5) * C)
    assert np.all(res.fill_cols == np.array([100, 110, 120], np.uint8))
    assert np.all(res.fill_foot == DZ.FILL_FOOT_GAIN * C) and np.all(res.fill.donors >= DZ.FILL_MIN_DONORS)
    # a big hole (6x6) is not a small hole: its middle stays open
    cl2 = cloud_from_cells(block(0, 20, 0, 20, block(7, 13, 7, 13)))
    got2 = fill_cells(run(cl2))
    assert (10, 10) not in got2 and (9, 9) not in got2, "the middle of a 6x6 hole stays open"
    assert got2 <= set(block(7, 13, 7, 13)), "never outside the block"
    # a straight edge / one-cell strip never grows
    strip = cloud_from_cells([(x, 0) for x in range(30)])
    assert run(strip).fill.keys.size == 0
    print("check_small_holes_filled_edges_not_grown OK")


def check_wall_not_extended() -> None:
    wall_cells = [(x, 6) for x in range(0, 12)]
    gnd = cloud_from_cells(block(0, 12, 0, 12, [(5, 5), (3, 2)] + wall_cells))
    wall = cloud_from_cells(wall_cells, label=WALL, src=1, per=8, zfun=lambda x, y: np.linspace(0.0, 3.0, x.size))
    res = run(cat(gnd, wall))
    assert np.all(np.isin(res.fill_labels, list(GROUND))), "fills are ground only"
    assert res.fill_pts.shape[0] == 0 or res.fill_pts[:, 2].max() <= 1e-9, "never above the ground donors"
    assert fill_cells(res) == {(5, 5), (3, 2)}, f"the hole at the wall foot fills with ground only: {fill_cells(res)}"
    assert not (fill_cells(res) & set(wall_cells)), "wall cells never refilled"
    assert not any(y > 6 for _x, y in fill_cells(res)), "nothing beyond the wall"
    n_g = gnd[0].shape[0]
    assert np.array_equal(res.foot[n_g:], np.full(wall[0].shape[0], 0.5)), "wall footprint untouched"
    print(f"check_wall_not_extended OK ({res.fill.keys.size} ground fills)")


def check_dynamic_untouched() -> None:
    hole = (6, 6)
    car_cells = [(7, 6), (7, 7)]
    gnd = cloud_from_cells(block(0, 14, 0, 14, [hole] + car_cells))
    car = cloud_from_cells(car_cells, label=CAR, src=1, z=0.1)
    res = run(cat(gnd, car))
    assert hole not in fill_cells(res), "no fill next to a dynamic cell"
    assert not (fill_cells(res) & set(car_cells))
    assert np.array_equal(res.foot[gnd[0].shape[0]:], np.full(car[0].shape[0], 0.5)), "car footprint untouched"
    print("check_dynamic_untouched OK")


def check_curb_not_filled() -> None:
    hole = (5, 5)
    cl = cloud_from_cells(block(0, 11, 0, 11, [hole]), zfun=lambda x, y: np.where(x > 5.5 * C, 0.4, 0.0))
    assert hole not in fill_cells(run(cl)), "donor spread 0.4 m > FILL_DONOR_DZ_M: a step is not filled"
    print("check_curb_not_filled OK")


def check_foot_cap() -> None:
    cl = cloud_from_cells(block(0, 10, 0, 10))
    foot = np.full(cl[0].shape[0], 3.0)
    res = run(cl, foot=foot)
    x = cl[0][:, 0] / C
    y = cl[0][:, 1] / C
    inner = (x >= 1) & (x < 9) & (y >= 1) & (y < 9)
    assert np.all(res.foot[inner] == DZ.FOOT_CELL_GAIN * C), "covered ground: foot = cell footprint"
    assert np.all(res.foot[~inner] == 3.0), "edge cells keep their footprint (no gap opens)"
    small = run(cl, foot=np.full(cl[0].shape[0], 0.05))
    assert np.all(small.foot == 0.05), "the cap only shrinks"
    off = run(cl, foot=foot, cap_foot=False)
    assert np.array_equal(off.foot, foot)
    print("check_foot_cap OK")


def check_agreement() -> None:
    a = cloud_from_cells(block(0, 5, 0, 5), src=0, rgb=(100, 100, 100))
    b = cloud_from_cells(block(0, 5, 0, 5), src=1, rgb=(100, 100, 100), seed=1)
    r0 = run(cat(a, b)).stats["agree_all"]
    assert r0["cells"] == 25 and r0["color_p95"] == 0.0 and r0["height_p95"] == 0.0
    b2 = cloud_from_cells(block(0, 5, 0, 5), src=1, rgb=(100, 130, 90), seed=1, z=0.05)
    r1 = run(cat(a, b2)).stats["agree_ground"]
    assert r1["cells"] == 25 and math.isclose(r1["color_p50"], 30.0) and math.isclose(r1["height_p50"], 0.05, abs_tol=1e-12)
    r2 = run(cat(b2, a)).stats["agree_ground"]
    assert r2 == r1, "symmetric in camera order"
    one = run(a).stats["agree_all"]
    assert one["cells"] == 0 and one["color_p95"] is None, "single-camera cells are not an agreement sample"
    print("check_agreement OK")


def check_held_out_never_fused() -> None:
    cl = cloud_from_cells(block(0, 10, 0, 10, [(4, 4)]), src=0)
    ho = cloud_from_cells([(4, 4), (30, 30)], src=5, label=CAR, rgb=(255, 0, 0))
    res = run(cat(cl, ho), held_out_source=5)
    ref = run(cl)
    assert np.array_equal(res.fill.keys, ref.fill.keys) and np.array_equal(res.fill_pts, ref.fill_pts)
    assert res.keep.sum() == cl[0].shape[0] and not res.keep[cl[0].shape[0]:].any()
    assert (4, 4) in fill_cells(res), "the held-out camera's points do not occupy the hole"
    print("check_held_out_never_fused OK")


def check_fuzz() -> None:
    e = run(cloud_from_cells([]))
    assert e.fill_pts.shape == (0, 3) and e.foot.shape == (0,) and e.grid.keys.size == 0
    assert e.stats["agree_all"]["cells"] == 0
    p, c, lab, s = cloud_from_cells(block(0, 8, 0, 8, [(3, 3)]))
    p = p.copy()
    p[::7] = np.nan
    p[1::11, 0] = 1e9  # beyond BEV_MAX_ABS_M: passes through, never in the BEV
    p[2::13, 2] = np.inf
    res = DZ.densify(p, c, np.full(p.shape[0], 0.5), lab, s, ground_ids=GROUND, dynamic_ids=DYN)
    assert np.all(np.isfinite(res.fill_pts)) and np.all(np.isfinite(res.foot))
    bad = ~np.all(np.isfinite(p), 1) | (np.abs(p[:, 0]) > DZ.BEV_MAX_ABS_M)
    assert np.all(res.grid.point_cell[bad] == -1) and res.foot.shape[0] == p.shape[0], "never dropped"
    allbad = np.full((5, 3), np.nan)
    r2 = DZ.densify(allbad, np.zeros((5, 3), np.uint8), np.ones(5), np.zeros(5, np.int32), np.zeros(5, np.int8),
                    ground_ids=GROUND, dynamic_ids=DYN)
    assert r2.grid.keys.size == 0 and r2.fill_pts.shape == (0, 3) and np.array_equal(r2.foot, np.ones(5))
    # all-invalid depth from a real camera: unproject gives nothing, densify gives nothing
    cam = camera_from_angles("main", (0.0, 0.0, 1.5), 0.0, -10.0, 40.0, 16, 12)
    view = F.SourceFrame(cam=cam, rgb=np.zeros((12, 16, 3), np.uint8), depth_m=np.full((12, 16), np.nan, np.float32))
    pu, cu, fu = F.unproject_unbounded(view)
    r3 = DZ.densify(pu, cu, fu, np.zeros(0, np.int32), np.zeros(0, np.int8), ground_ids=GROUND, dynamic_ids=DYN)
    assert r3.fill_pts.shape == (0, 3)
    # extreme coordinates near the BEV bound: finite, nothing invented away from support
    far = cloud_from_cells([(int(4e6), 0)], per=3)
    r4 = run(far)
    assert r4.fill.keys.size == 0 and np.all(np.isfinite(r4.foot)) and r4.grid.keys.size == 1
    # shape / argument errors
    for bad_call in (lambda: DZ.densify(np.zeros((2, 3)), np.zeros((3, 3), np.uint8), np.ones(2), np.zeros(2), np.zeros(2),
                                        ground_ids=GROUND, dynamic_ids=DYN),
                     lambda: DZ.densify(np.zeros((2, 3)), np.zeros((2, 3), np.uint8), np.ones(3), np.zeros(2), np.zeros(2),
                                        ground_ids=GROUND, dynamic_ids=DYN),
                     lambda: DZ.densify(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.ones(1), np.zeros(1), np.full(1, -1),
                                        ground_ids=GROUND, dynamic_ids=DYN),
                     lambda: DZ.build_bev(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1), np.zeros(1),
                                          ground_ids=GROUND, dynamic_ids=DYN, cell_m=0.001),
                     lambda: DZ.build_bev(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1), np.zeros(1),
                                          ground_ids=GROUND, dynamic_ids=DYN, cell_m=float("nan"))):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    # missing camera / dt jump: no state between calls
    a = cloud_from_cells(block(0, 9, 0, 9, [(4, 4)]))
    r_a1 = run(a)
    run(cloud_from_cells(block(100, 140, 100, 140), seed=9))  # a "tick" far away in between
    r_a2 = run(a)
    assert np.array_equal(r_a1.fill_pts, r_a2.fill_pts) and r_a1.stats == r_a2.stats
    print("check_fuzz OK")


def _plane_view(cam, slope, holes, label=ASPHALT, rgb=(90, 90, 95)):
    h, w = cam.height, cam.width
    u = np.arange(w) + 0.5
    v = np.arange(h) + 0.5
    xc = (u[None, :] - cam.cx) / cam.fx
    yc = -(v[:, None] - cam.cy) / cam.fy
    rot = cam.rotation_matrix()
    d = xc[..., None] * rot[0] + yc[..., None] * rot[1] + rot[2]
    x0, y0, z0 = cam.pos
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (slope * y0 - z0) / (d[..., 2] - slope * d[..., 1])
    depth = np.where(t > 0, t, np.nan).astype(np.float32)
    for (r0, r1, c0, c1) in holes:
        depth[r0:r1, c0:c1] = np.nan
    return F.SourceFrame(cam=cam, rgb=np.full((h, w, 3), rgb, np.uint8), depth_m=depth,
                         labels=np.full((h, w), label, np.int32))


def check_two_cam_ground_plane() -> None:
    """AC: a synthetic 2-cam scene recovers the ground plane (z = 0.03 y), and the held-out cam sees fewer holes."""
    slope = 0.03
    a = camera_from_angles("main", (-0.6, 0.0, 1.6), -12.0, -35.0, 50.0, 160, 120)
    b = camera_from_angles("wide", (0.6, 0.0, 1.6), 12.0, -35.0, 50.0, 160, 120)
    ho = camera_from_angles("narrow", (0.0, -0.5, 2.2), 0.0, -40.0, 45.0, 160, 120)
    va = _plane_view(a, slope, [(60, 64, 40, 44), (90, 92, 100, 103)])
    vb = _plane_view(b, slope, [(70, 73, 50, 54)])
    cloud = F.merge_cameras([("main", va, None), ("wide", vb, None)])
    assert cloud.pts.shape[0] > 0 and np.allclose(cloud.pts[:, 2], slope * cloud.pts[:, 1], atol=1e-4), "precondition"
    res = DZ.densify(cloud.pts, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=GROUND, dynamic_ids=DYN)
    assert res.fill.keys.size > 0
    err = np.abs(res.fill_pts[:, 2] - slope * res.fill_pts[:, 1])
    assert err.max() <= 0.02, f"fill on the plane: max err {err.max():.4f} m"
    gq = res.grid.ground
    assert gq.mean() > 0.95, f"flat road cells classified ground ({gq.mean():.3f})"
    assert res.stats["agree_ground"]["cells"] > 0 and res.stats["agree_ground"]["color_p95"] == 0.0
    off = F.render_splats(cloud.pts, cloud.cols, cloud.foot, ho)
    pts = np.concatenate([cloud.pts, res.fill_pts])
    cols = np.concatenate([cloud.cols, res.fill_cols])
    foot = np.concatenate([res.foot, res.fill_foot])
    on = F.render_splats(pts, cols, foot, ho)
    truth = np.isfinite(_plane_view(ho, slope, []).depth_m)
    h_off = float((~off.observed & truth).sum()) / truth.sum()
    h_on = float((~on.observed & truth).sum()) / truth.sum()
    assert h_on <= h_off, (h_on, h_off)
    print(f"check_two_cam_ground_plane OK (fills {res.fill.keys.size}, max dz {err.max():.4f} m, "
          f"held-out holes {100 * h_off:.2f}% -> {100 * h_on:.2f}%)")


def check_camera_geometry() -> None:
    """I10: unproject -> project lands in the source pixel; stale_transform round trips."""
    rng = np.random.default_rng(3)
    for k in range(20):
        cam = camera_from_angles("main", tuple(rng.uniform(-2, 2, 3)), rng.uniform(-180, 180), rng.uniform(-30, 10),
                                 rng.uniform(20, 90), 32, 24)
        depth = rng.uniform(0.5, 2000.0, (24, 32)).astype(np.float32)
        depth[rng.random((24, 32)) < 0.2] = np.nan
        view = F.SourceFrame(cam=cam, rgb=np.zeros((24, 32, 3), np.uint8), depth_m=depth)
        p, _c, _f = F.unproject_unbounded(view)
        ys, xs = np.nonzero(np.isfinite(depth))
        cc = (p - np.asarray(cam.pos)) @ cam.rotation_matrix().T
        u = cam.cx + cam.fx * cc[:, 0] / cc[:, 2]
        v = cam.cy - cam.fy * cc[:, 1] / cc[:, 2]
        assert np.all(np.floor(u) == xs) and np.all(np.floor(v) == ys), f"lands in its source pixel ({k})"
        assert np.all(np.abs(u - (xs + 0.5)) < 1e-3) and np.all(np.abs(v - (ys + 0.5)) < 1e-3), k
        assert np.allclose(cc[:, 2], depth[ys, xs], rtol=1e-9, atol=1e-6)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q2, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    ref = rng.normal(size=3)
    pi, pj = rng.normal(size=3) * 50, rng.normal(size=3) * 50
    R, tt = F.stale_transform(q, pi, q2, pj, ref)
    Rb, tb = F.stale_transform(q2, pj, q, pi, ref)
    x = rng.normal(size=(50, 3)) * 30
    assert np.abs(F.rigid(F.rigid(x, R, tt), Rb, tb) - x).max() <= 1e-9
    print("check_camera_geometry OK")


def check_preview_flag() -> None:
    """I11 + AC: --bev-densify defaults off; flag off never calls densify and renders byte-identical; flag on adds fills."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("preview_flag", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    a = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
    assert a.bev_densify is False
    assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--bev-densify"]).bev_densify is True
    tmp = Path(tempfile.mkdtemp(prefix="rv3d_"))
    real = P.DZ.densify
    try:
        clip = P.Clip(TP.build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        assert clip.bev_densify is False
        ref_img, ref_m = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0)
        enh0 = P.make_enhance(clip)
        ref_e, _ = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0, enh=enh0)

        def boom(*_a, **_k):
            raise AssertionError("densify called with the flag off")

        P.DZ.densify = boom
        img, m = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0)
        enh = P.make_enhance(clip)
        img_e, _ = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0, enh=enh)
        P.DZ.densify = real
        m.pop("render_s")
        ref_m.pop("render_s")
        assert np.array_equal(img, ref_img) and m == ref_m and "bev" not in m
        assert np.array_equal(img_e, ref_e), "flag off with enhance: byte-identical"
        clip.bev_densify = True
        enh2 = P.make_enhance(clip)
        img_on, m_on = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0, enh=enh2)
        assert "bev" in m_on and m_on["points"] == ref_m["points"] + m_on["bev"]["fill_cells"] + m_on["bev"]["mem_points"]
        assert img_on.shape == img.shape and img_on.dtype == np.uint8
    finally:
        P.DZ.densify = real
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_preview_flag OK")


# ---------------------------------------------------------------- mutation guards (pass 1 survivors, see evidence mutants_pass1.json)

def _grid_cell(grid, a, b):
    k = int(DZ.cell_keys(np.array([a]), np.array([b]))[0])
    idx = np.searchsorted(grid.keys, k)
    assert idx < grid.keys.size and grid.keys[idx] == k, (a, b)
    return int(idx)


def check_contract_constants() -> None:
    """Preregistered numbers (scratch/rv3d/prereg_invariants.md D4-D8): changing one is a visible decision, not a silent tweak."""
    assert (DZ.BEV_CELL_M, DZ.BEV_MIN_CELL_M, DZ.BEV_MAX_ABS_M) == (0.2, 0.01, 1.0e6)
    assert (DZ.GROUND_FLAT_TOL_M, DZ.FILL_MIN_DONORS, DZ.FILL_MAX_PASSES, DZ.FILL_DONOR_DZ_M) == (0.15, 5, 2, 0.25)
    assert (DZ.FILL_FOOT_GAIN, DZ.FOOT_CELL_GAIN) == (1.5, 1.5)
    assert (DZ.SRC_MEMORY, DZ.SRC_FILL) == (-1, -2) and DZ.SRC_FILL not in range(0, 63)
    print("check_contract_constants OK")


def check_key_codec() -> None:
    rng = np.random.default_rng(5)
    lim = int(DZ.BEV_MAX_ABS_M / DZ.BEV_MIN_CELL_M) + 2
    ix = np.concatenate([rng.integers(-lim, lim, 2000), [-lim, lim, -1, 0, 1]])
    iy = np.concatenate([rng.integers(-lim, lim, 2000), [lim, -lim, -1, 0, -1]])
    k = DZ.cell_keys(ix, iy)
    x2, y2 = DZ.decode_keys(k)
    assert np.array_equal(x2, ix) and np.array_equal(y2, iy), "codec round trip over the whole BEV domain"
    o = np.lexsort((iy, ix))
    assert np.all(np.diff(k[o]) > 0) or np.all(np.diff(k[o]) >= 0), "keys sort like (ix, iy)"
    holes = [(-5, -7), (-12, 3)]
    cl = cloud_from_cells(block(-20, 0, -20, 10, holes))
    res = run(cl)
    assert fill_cells(res) == set(holes), fill_cells(res)
    fx = np.floor(res.fill_pts[:, 0] / C).astype(int)
    fy = np.floor(res.fill_pts[:, 1] / C).astype(int)
    assert set(zip(fx.tolist(), fy.tolist())) == set(holes), "fill xy in the negative quadrant"
    print("check_key_codec OK")


def check_in_sorted_and_mode() -> None:
    ks = np.array([3, 7, 9], np.int64)
    assert DZ._in_sorted(ks, np.array([9, 3, 7, 10, 0, 8])).tolist() == [True, True, True, False, False, False]
    assert DZ._in_sorted(np.array([4], np.int64), np.array([4, 5])).tolist() == [True, False]
    assert DZ._in_sorted(np.empty(0, np.int64), np.array([4])).tolist() == [False]
    assert DZ._in_sorted(ks, np.empty(0, np.int64)).shape == (0,)
    g = np.array([0, 0, 0, 0, 2, 2, 3])
    v = np.array([9, 4, 9, 4, 1, 1, 5])
    assert DZ._group_mode(g, v, 5).tolist() == [4, -1, 1, 5, -1], "ties -> smallest, empty -> -1"
    assert DZ._group_mode(np.array([1]), np.array([7]), 3).tolist() == [-1, 7, -1]
    g2 = np.array([0, 0, 0, 0, 1, 1, 1])
    v2 = np.array([2, 2, 2, 9, 9, 9, 2])
    assert DZ._group_mode(g2, v2, 2).tolist() == [2, 9], "most common wins"
    print("check_in_sorted_and_mode OK")


def check_cell_stats_exact() -> None:
    zs = np.array([0.0, 0.01, 0.02, 0.03])
    p = np.stack([np.full(4, 0.05), np.full(4, 0.05), zs], 1)
    cols = np.array([[0, 255, 100], [0, 255, 101], [0, 255, 101], [0, 255, 101]], np.uint8)
    lab = np.array([ASPHALT, ASPHALT, ASPHALT, GRASS], np.int32)
    src = np.array([0, 0, 62, 62], np.int8)
    g = DZ.build_bev(p, cols, lab, src, ground_ids=GROUND, dynamic_ids=DYN)
    assert g.keys.size == 1 and g.z_ground[0] == 0.01 and g.z_min[0] == 0.0 and g.z_max[0] == 0.03, "lower median / range"
    assert g.rgb[0].tolist() == [0, 255, 101] and g.label[0] == ASPHALT and g.n_cam_pts[0] == 4
    assert g.cam_mask[0] == (1 | (1 << 62)) and g.cam_count[0] == 2 and g.ground[0]
    one = DZ.build_bev(np.array([[0.3, 0.3, 0.0]]), np.array([[10, 20, 30]], np.uint8), np.array([CAR]), np.array([5]),
                       ground_ids=GROUND, dynamic_ids=DYN)
    assert one.keys.size == 1 and one.seen[0] and one.dynamic[0] and not one.ground[0] and one.label[0] == CAR
    assert one.rgb[0].tolist() == [10, 20, 30] and one.cam_mask[0] == 1 << 5 and one.cam_count[0] == 1
    # camera + memory in one cell: seen, not hidden; memory only: hidden, label -1, rgb 0, not ground
    mix = DZ.build_bev(np.array([[0.1, 0.1, 0.0], [0.1, 0.1, 0.0], [5.1, 5.1, 0.0], [5.15, 5.1, 0.0]]),
                       np.array([[50, 50, 50]] * 4, np.uint8), np.array([ASPHALT, -1, -1, -1]), np.array([0, -1, -1, -1]),
                       ground_ids=GROUND, dynamic_ids=DYN)
    assert mix.keys.size == 2 and mix.seen.tolist() == [True, False] and mix.hidden.tolist() == [False, True]
    assert mix.label[1] == -1 and mix.rgb[1].tolist() == [0, 0, 0] and not mix.ground[1] and mix.cam_count[1] == 0
    assert mix.rgb.shape == (2, 3) and mix.ground[0]
    memonly = DZ.build_bev(np.array([[0.1, 0.1, 0.0], [0.3, 0.1, 0.0]]), np.zeros((2, 3), np.uint8), np.array([-1, -1]),
                           np.array([-1, -1]), ground_ids=GROUND, dynamic_ids=DYN)
    assert memonly.rgb.shape == (2, 3) and not memonly.ground.any() and memonly.hidden.all()
    # ground needs a flat cell (<= 0.15 m spread, inclusive), ground labels only, no dynamic point
    for spread, want in ((0.15, True), (0.1501, False)):
        pp = np.array([[0.1, 0.1, 0.0], [0.1, 0.1, spread]])
        gg = DZ.build_bev(pp, np.zeros((2, 3), np.uint8), np.array([ASPHALT, ASPHALT]), np.array([0, 0]),
                          ground_ids=GROUND, dynamic_ids=DYN)
        assert bool(gg.ground[0]) is want, spread
    for labs, want in (([ASPHALT, WALL], False), ([ASPHALT, CAR], False), ([GRASS, ASPHALT], True)):
        gg = DZ.build_bev(np.zeros((2, 3)) + 0.1, np.zeros((2, 3), np.uint8), np.array(labs), np.array([0, 1]),
                          ground_ids=GROUND, dynamic_ids=DYN)
        assert bool(gg.ground[0]) is want, labs
    e = DZ.build_bev(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0), np.empty(0), ground_ids=GROUND, dynamic_ids=DYN)
    for arr in (e.keys, e.z_ground, e.z_min, e.z_max, e.label, e.n_cam_pts, e.cam_mask, e.cam_count, e.seen, e.hidden,
                e.dynamic, e.ground, e.point_cell):
        assert arr.shape == (0,), arr.shape
    assert e.rgb.shape == (0, 3)
    # validation edges: source 62 ok, 63 / -2 rejected; cell_m 0.01 ok; |x| or |y| == 1e6 inside, beyond outside
    DZ.build_bev(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1), np.array([62]), ground_ids=GROUND, dynamic_ids=DYN)
    DZ.build_bev(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1), np.zeros(1), ground_ids=GROUND, dynamic_ids=DYN,
                 cell_m=0.01)
    for bad in (np.array([63]), np.array([-2])):
        try:
            DZ.build_bev(np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1), bad, ground_ids=GROUND, dynamic_ids=DYN)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    edge = np.array([[1.0e6, 0.0, 0.0], [0.0, -1.0e6, 0.0], [1.0e6 + 1.0, 0.0, 0.0], [0.0, 1.0e6 + 1.0, 0.0], [0.0, 0.0, 1e9]])
    ge = DZ.build_bev(edge, np.zeros((5, 3), np.uint8), np.zeros(5), np.zeros(5), ground_ids=GROUND, dynamic_ids=DYN)
    assert (ge.point_cell >= 0).tolist() == [True, True, False, False, True], "x / y bound inclusive; z is not bounded"
    print("check_cell_stats_exact OK")


def check_fill_rules_exact() -> None:
    # 3x3 ring only: the centre has exactly 8 donors; drop any one -> 7; with 4 -> not filled
    ring = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
    r8 = run(cloud_from_cells(ring))
    assert fill_cells(r8) == {(0, 0)} and r8.fill.donors.tolist() == [8]
    for gone in ring:
        rr = run(cloud_from_cells([c for c in ring if c != gone]))
        k0 = int(DZ.cell_keys(np.array([0]), np.array([0]))[0])
        assert (0, 0) in fill_cells(rr) and rr.fill.donors[rr.fill.keys == k0].tolist() == [7], gone
        assert fill_cells(rr) <= {(0, 0), gone}, "only the centre, or the gone edge cell in pass 2 (centre is then a donor)"
    five = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0)]
    assert fill_cells(run(cloud_from_cells(five))) == {(0, 0)}, "5 donors fill"
    assert fill_cells(run(cloud_from_cells(five[:4]))) == set(), "4 donors do not"
    # a dynamic cell in ANY of the 8 neighbour positions (or the 2nd ring: no) blocks the fill
    base = block(-3, 4, -3, 4, [(0, 0)])
    for pos in ring:
        g = cloud_from_cells([c for c in base if c != pos])
        car = cloud_from_cells([pos], label=CAR, src=1)
        assert (0, 0) not in fill_cells(run(cat(g, car))), pos
    g = cloud_from_cells([c for c in base if c != (2, 2)])
    assert (0, 0) in fill_cells(run(cat(g, cloud_from_cells([(2, 2)], label=CAR, src=1)))), "2 cells away does not block"
    one_car = cloud_from_cells([(1, 0)], label=CAR, src=1, per=1)
    assert (0, 0) not in fill_cells(run(cat(cloud_from_cells([c for c in base if c != (1, 0)]), one_car))), "1 car point"
    # passes: a 4-wide hole closes in 2 passes, a 6-wide one does not fully; donor spread boundary (inclusive)
    h2 = block(3, 5, 3, 5)
    assert fill_cells(run(cloud_from_cells(block(0, 9, 0, 9, h2)))) == set(h2), "2x2 hole closes in pass 1"
    h3 = block(3, 6, 3, 6)
    r3 = run(cloud_from_cells(block(0, 9, 0, 9, h3)))
    assert fill_cells(r3) == set(h3) - {(4, 4)} and r3.fill.passes == 2, "3x3: corners pass 1, edges pass 2, centre needs pass 3"
    for dz, want in ((0.25, True), (0.2501, False)):
        cells = block(0, 5, 0, 5, [(2, 2)])
        cl = cloud_from_cells(cells, zfun=lambda x, y, dz=dz: np.where(x > 2.5 * C, dz, 0.0))
        assert ((2, 2) in fill_cells(run(cl))) is want, dz
    # an elevated flat road (z = 1.0) still fills; a tilted plane fills at the mean donor height exactly
    assert fill_cells(run(cloud_from_cells(block(0, 5, 0, 5, [(2, 2)]), z=1.0))) == {(2, 2)}
    cells = block(0, 5, 0, 5, [(2, 2)])
    cl = cloud_from_cells(cells, per=1, zfun=lambda x, y: 0.02 * np.floor(x / C) + 1.0)
    rz = run(cl)
    assert rz.fill_pts.shape == (1, 3) and abs(rz.fill_pts[0, 2] - (1.0 + 0.02 * 2)) < 1e-12, rz.fill_pts
    # fill colour: mean of donor cell colours, rounded half-to-even; black / white stay in range
    for rgb in ((0, 0, 0), (255, 255, 255)):
        rr = run(cloud_from_cells(ring, rgb=rgb))
        assert rr.fill_cols.tolist() == [list(rgb)]
    p, c, lab, s = cloud_from_cells(ring, per=1)
    c = c.copy()
    c[:, 0] = [100, 101, 101, 101, 101, 101, 101, 101]  # mean 100.875 -> 101 (floor would give 100)
    rr = DZ.densify(p, c, np.full(8, 0.5), lab, s, ground_ids=GROUND, dynamic_ids=DYN)
    assert rr.fill_cols[0, 0] == 101
    # fill footprint and cap values; capped count; cap off -> 0 capped
    assert np.all(r8.fill_foot == 1.5 * DZ.BEV_CELL_M)
    blk = cloud_from_cells(block(0, 6, 0, 6))
    rc = run(blk, foot=np.full(blk[0].shape[0], 3.0))
    assert rc.stats["foot_capped"] == 16 * 4 and np.isclose(rc.foot.min(), 0.3)
    assert run(blk, foot=np.full(blk[0].shape[0], 3.0), cap_foot=False).stats["foot_capped"] == 0
    # cap needs all 4 edge neighbours, never the diagonals
    for gone in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        cells = [c for c in block(-3, 4, -3, 4) if c != gone]
        cl = cloud_from_cells(cells)
        rr = run(cl, foot=np.full(cl[0].shape[0], 3.0), agreement=False)
        at = np.nonzero((np.floor(cl[0][:, 0] / C) == 0) & (np.floor(cl[0][:, 1] / C) == 0))[0]
        capped = bool(np.all(rr.foot[at] < 3.0))
        edge = gone in ((1, 0), (-1, 0), (0, 1), (0, -1))
        # the removed cell itself is refilled (8 - 1 donors >= 5), so the edge neighbour is covered by a fill
        assert capped, (gone, "refilled neighbour still covers")
        _ = edge
    print("check_fill_rules_exact OK")


def check_cap_edge_direction() -> None:
    """A covered cell needs ground/fill on all 4 edges: an open edge (unfillable) keeps the full footprint."""
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        # line of 3 removed cells along the edge direction -> the neighbour stays empty (only 3 + 2 donors? no: open strip)
        cells = [c for c in block(-4, 5, -4, 5)]
        strip = [(d[0] + k * d[1], d[1] + k * d[0]) for k in range(-4, 5)]
        strip += [(2 * d[0] + k * d[1], 2 * d[1] + k * d[0]) for k in range(-4, 5)]
        strip += [(3 * d[0] + k * d[1], 3 * d[1] + k * d[0]) for k in range(-4, 5)]
        cl = cloud_from_cells([c for c in cells if c not in set(strip)])
        rr = run(cl, foot=np.full(cl[0].shape[0], 3.0), agreement=False)
        at = np.nonzero((np.floor(cl[0][:, 0] / C) == 0) & (np.floor(cl[0][:, 1] / C) == 0))[0]
        assert at.size and np.all(rr.foot[at] == 3.0), d
        diag = (d[0] + d[1], d[1] - d[0])
        _ = diag
    print("check_cap_edge_direction OK")


def check_agreement_reference() -> None:
    """Agreement vs a brute-force reference on 150 cells with varied disagreements (all + ground, memory ignored)."""
    parts = []
    k = 0
    for x in range(15):
        for y in range(10):
            lab = WALL if (x + y) % 9 == 0 else ASPHALT
            parts.append(cloud_from_cells([(x, y)], per=2, src=0, rgb=(100, 100, 100), z=1.0, label=lab, seed=k))
            if k % 5:
                parts.append(cloud_from_cells([(x, y)], per=2, src=1 + k % 3, rgb=(100 + k % 37, 90, 100 + (k * 7) % 50),
                                              z=1.0 + ((k * 37) % 101) * 0.001, label=lab, seed=1000 + k))
            k += 1
    cl = cat(*parts)
    mem = np.array([[0.5 * C, 0.5 * C, 3.0], [5.5 * C, 0.5 * C, 3.0]])  # in cells (0,0) (single-cam) and (5,0)
    res = run(cl, memory=make_mem((mem, np.zeros((2, 3), np.uint8), np.full(2, ASPHALT, np.int32), np.zeros(2, np.int8))), t_now=1.0)
    p, c, lab, s = cl
    cx, cy = np.floor(p[:, 0] / C).astype(int), np.floor(p[:, 1] / C).astype(int)

    def ref(ground_only):
        cd, hd = [], []
        for (a, b) in set(zip(cx.tolist(), cy.tolist())):
            m = (cx == a) & (cy == b)
            if ground_only and not np.all(np.isin(lab[m], list(GROUND))):
                continue
            cams = sorted(set(s[m].tolist()))
            if len(cams) < 2:
                continue
            cm = np.array([c[m & (s == q)].astype(float).mean(0) for q in cams])
            zm = np.array([p[m & (s == q), 2].mean() for q in cams])
            cd.append((cm.max(0) - cm.min(0)).max())
            hd.append(zm.max() - zm.min())
        return len(cd), [np.percentile(cd, q) for q in (50, 95)], [np.percentile(hd, q) for q in (50, 95)]

    for key, go in (("agree_all", False), ("agree_ground", True)):
        n, cq, hq = ref(go)
        a = res.stats[key]
        assert a["cells"] == n and n > 60, (key, a["cells"], n)
        assert abs(a["color_p50"] - cq[0]) < 1e-9 and abs(a["color_p95"] - cq[1]) < 1e-9, (key, a, cq)
        assert abs(a["height_p50"] - hq[0]) < 1e-9 and abs(a["height_p95"] - hq[1]) < 1e-9, (key, a, hq)
    assert res.stats["cells_multi_cam"] == int(np.sum([1 for kk in range(150) if kk % 5])), res.stats["cells_multi_cam"]
    print("check_agreement_reference OK")


def check_memory_input() -> None:
    cl = cloud_from_cells(block(0, 5, 0, 5, [(2, 2)]))
    mem = np.array([[2.5 * C, 2.5 * C, 0.0], [10.5 * C, 10.5 * C, 0.0]])
    res = run(cl, memory=make_mem((mem, np.zeros((2, 3), np.uint8), np.full(2, GRASS, np.int32), np.zeros(2, np.int8))), t_now=1.0)
    assert (2, 2) not in fill_cells(res), "a memory cell is occupied (hidden), never filled"
    assert res.stats["cells_hidden"] == 2 and res.foot.shape[0] == cl[0].shape[0]
    print("check_memory_input OK")


def check_more_guards() -> None:
    """Pass-2 survivors: 4-edge cap rule vs diagonals, 5-point lower median, frozen results, single query, passes on no fill."""
    import dataclasses
    edges = ((1, 0), (-1, 0), (0, 1), (0, -1))
    diags = ((1, 1), (-1, -1), (1, -1), (-1, 1))
    for pos in edges + diags:
        g = cloud_from_cells([c for c in block(-3, 4, -3, 4) if c != pos])
        wall = cloud_from_cells([pos], label=WALL, src=1, zfun=lambda x, y: np.linspace(0.0, 2.0, x.size))
        cl = cat(g, wall)
        rr = run(cl, foot=np.full(cl[0].shape[0], 3.0), agreement=False)
        at = np.nonzero((np.floor(cl[0][:, 0] / C) == 0) & (np.floor(cl[0][:, 1] / C) == 0))[0]
        capped = bool(np.all(rr.foot[at] < 3.0))
        assert capped is (pos in diags), (pos, capped)
    zs = np.array([0.04, 0.0, 0.03, 0.01, 0.02])
    p = np.stack([np.full(5, 0.05), np.full(5, 0.05), zs], 1)
    g5 = DZ.build_bev(p, np.zeros((5, 3), np.uint8), np.full(5, ASPHALT), np.zeros(5), ground_ids=GROUND, dynamic_ids=DYN)
    assert g5.z_ground[0] == 0.02, g5.z_ground
    res = run(cloud_from_cells(block(0, 4, 0, 4)))
    assert res.fill.keys.size == 0 and res.fill.passes == 0 and res.stats["fill_passes"] == 0
    assert run(cloud_from_cells([])).fill.passes == 0
    for obj in (res, res.grid, res.fill):
        try:
            setattr(obj, dataclasses.fields(obj)[0].name, None)
        except dataclasses.FrozenInstanceError:
            pass
        else:
            raise AssertionError(f"{type(obj).__name__} must be frozen")
    assert DZ._in_sorted(np.array([3, 7, 9], np.int64), np.array([7])).tolist() == [True]
    print("check_more_guards OK")


# ---------------------------------------------------------------- memory fill (addendum 1, section 3)

def make_mem(cloud, t=0.0, **kw):
    m = DZ.BevMemory()
    p, c, lab, s = cloud
    m.ingest(p, c, lab, s, t, dynamic_ids=DYN, **kw)
    return m


def cells_of(pts):
    pts = np.asarray(pts).reshape(-1, 3)
    return set(zip(np.floor(pts[:, 0] / C).astype(int).tolist(), np.floor(pts[:, 1] / C).astype(int).tolist()))


def check_memory_fill_basic() -> None:
    now = cloud_from_cells([(x, 0) for x in range(6)], per=3, rgb=(10, 20, 30))  # current: cells (0..5, 0)
    past = cat(cloud_from_cells([(2, 0), (8, 0)], per=3, rgb=(200, 100, 50), z=0.5, label=GRASS),  # (2,0) is seen now
               cloud_from_cells([(8, 1)], per=3, label=WALL, rgb=(1, 2, 3), zfun=lambda x, y: np.linspace(0.0, 1.0, x.size)))
    mem = make_mem(past, t=4.0)
    res = run(now, memory=mem, t_now=7.0)
    assert cells_of(res.mem_pts) == {(8, 0), (8, 1)}, "only cells no camera sees now"
    assert np.all(res.mem_source == DZ.SRC_MEMFILL) and res.mem_source.dtype == np.int8
    assert np.allclose(res.mem_age, 3.0) and np.all(res.mem_foot == DZ.FILL_FOOT_GAIN * C)
    g = res.mem_cols[res.mem_labels == GRASS]
    assert g.shape[0] == 1 and g[0].tolist() == [200, 100, 50], "remembered rgb"
    z = res.mem_pts[res.mem_labels == GRASS][:, 2]
    assert abs(z[0] - 0.5) < 1e-12, "remembered z"
    wall = res.mem_pts[res.mem_labels == WALL]
    assert wall.shape[0] >= 2 and wall[:, 2].max() - wall[:, 2].min() > 0.4, "a remembered wall keeps its height (observed, not invented)"
    assert res.stats["cells_hidden"] == 2 and res.stats["mem_points"] == res.mem_pts.shape[0]
    assert run(now).mem_pts.shape == (0, 3)
    assert run(now, memory=DZ.BevMemory(), t_now=1.0).mem_pts.shape == (0, 3)
    try:
        run(now, memory=mem)
    except ValueError:
        pass
    else:
        raise AssertionError("memory without t_now must be refused")
    print("check_memory_fill_basic OK")


def check_memory_precedence_and_age() -> None:
    holes = [(5, 5), (9, 9)]
    cur = cloud_from_cells(block(0, 14, 0, 14, holes))
    mem = make_mem(cloud_from_cells([(5, 5)], per=2, rgb=(255, 0, 0), label=GRASS), t=0.0)
    res = run(cur, memory=mem, t_now=5.0)
    assert fill_cells(res) == {(9, 9)}, "memory cell is drawn, not invented over"
    assert cells_of(res.mem_pts) == {(5, 5)} and res.mem_cols[0].tolist() == [255, 0, 0]
    at = run(cur, memory=mem, t_now=DZ.MEMORY_FILL_MAX_AGE_S)
    assert cells_of(at.mem_pts) == {(5, 5)} and fill_cells(at) == {(9, 9)}, "age == cap is drawn"
    over = run(cur, memory=mem, t_now=DZ.MEMORY_FILL_MAX_AGE_S + 1e-6)
    assert over.mem_pts.shape[0] == 0 and fill_cells(over) == set(holes), "over the cap: never drawn, then invented (ground only)"
    assert over.stats["cells_hidden"] == 0
    assert run(cur, memory=mem, t_now=-1.0).mem_pts.shape[0] == 0, "a voxel from the future (clock jump) is never drawn"
    assert np.all(over.fill_labels == ASPHALT)
    wmem = make_mem(cloud_from_cells([(9, 9)], per=2, label=WALL, rgb=(9, 9, 9), zfun=lambda x, y: np.linspace(0.0, 2.0, x.size)), t=0.0)
    rw = run(cur, memory=wmem, t_now=1.0)
    assert cells_of(rw.mem_pts) == {(9, 9)} and fill_cells(rw) == {(5, 5)}
    print("check_memory_precedence_and_age OK")


def check_memory_dynamic_rule() -> None:
    assert len(make_mem(cloud_from_cells([(3, 3)], label=CAR, src=1, rgb=(1, 1, 1)), t=0.0)) == 0, "dynamic points never enter memory"
    m = make_mem(cloud_from_cells([(3, 3), (7, 7)], per=2, label=GRASS, rgb=(5, 6, 7)), t=0.0)
    n0 = len(m)
    assert n0 >= 2
    now = cat(cloud_from_cells([(4, 3)], label=CAR, src=2, z=0.4), cloud_from_cells(block(10, 12, 10, 12)))
    res = run(now, memory=m, t_now=1.0)
    assert cells_of(res.mem_pts) == {(7, 7)}, cells_of(res.mem_pts)
    m.ingest(*cloud_from_cells([(3, 3)], label=CAR, src=2), 2.0, dynamic_ids=DYN)
    assert len(m) < n0 and cells_of(m.query(2.0)[0]) == {(7, 7)}, "a car now at (3,3): what was remembered there is erased"
    m2 = DZ.BevMemory()
    m2.ingest(*cat(cloud_from_cells([(3, 3)], label=CAR, src=2), cloud_from_cells([(4, 4), (9, 9)], per=2, label=GRASS)), 1.0,
              dynamic_ids=DYN)
    assert cells_of(m2.query(1.0)[0]) == {(9, 9)}, "static points in the car's 3x3 are not stored"
    m3 = DZ.BevMemory()
    m3.ingest(*cat(cloud_from_cells([(3, 3)], label=CAR, src=2), cloud_from_cells([(5, 5)], per=2, label=GRASS)), 1.0, dynamic_ids=DYN)
    assert cells_of(m3.query(1.0)[0]) == {(5, 5)}, "the 2nd ring is not blocked"
    m4 = DZ.BevMemory()
    m4.ingest(*cloud_from_cells([(0, 0)], label=27, src=0), 0.0, dynamic_ids={27, 28})
    assert len(m4) == 0
    print("check_memory_dynamic_rule OK")


def check_bevmemory_ingest_api() -> None:
    cl = cat(cloud_from_cells([(0, 0)], per=2, src=1), cloud_from_cells([(1, 0)], per=2, src=3), cloud_from_cells([(2, 0)], per=2, src=5))
    for ho, gone in ((3, (1, 0)), (1, (0, 0)), (None, None)):
        m = make_mem(cl, held_out_source=ho)
        want = {(0, 0), (1, 0), (2, 0)} - ({gone} if gone else set())
        assert cells_of(m.query(0.0)[0]) == want, (ho, cells_of(m.query(0.0)[0]))
    bad = cat(cl, (np.array([[np.nan, 0, 0], [1e9, 0, 0], [0, np.inf, 0]]), np.zeros((3, 3), np.uint8), np.zeros(3, np.int32),
                   np.zeros(3, np.int8)))
    assert len(make_mem(bad)) == len(make_mem(cl))
    neg = (np.zeros((1, 3)), np.zeros((1, 3), np.uint8), np.zeros(1, np.int32), np.array([-1], np.int8))
    for fn in (lambda: make_mem(cat(cl, neg)), lambda: make_mem(cl, t=float("nan")), lambda: make_mem(cl, t=float("inf")),
               lambda: DZ.BevMemory(max_age_s=0.0), lambda: DZ.BevMemory(max_voxels=0), lambda: DZ.BevMemory(cell_m=0.0),
               lambda: DZ.BevMemory().query(float("nan"))):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    m = DZ.BevMemory()
    m.ingest(*cloud_from_cells([(0, 0), (1, 0)], per=1, rgb=(1, 1, 1), label=GRASS), 1.0, dynamic_ids=DYN)
    m.ingest(*cloud_from_cells([(0, 0)], per=1, rgb=(9, 9, 9), label=ASPHALT, seed=5), 2.0, dynamic_ids=DYN)
    p, c, lab, age = m.query(3.0)
    d = {tuple(np.floor(q[:2] / C).astype(int)): (c[i].tolist(), int(lab[i]), float(age[i])) for i, q in enumerate(p)}
    assert d[(0, 0)] == ([9, 9, 9], ASPHALT, 1.0) and d[(1, 0)] == ([1, 1, 1], GRASS, 2.0), d
    m.ingest(*cloud_from_cells([(0, 0)], per=1, rgb=(7, 7, 7), seed=6), 2.0, dynamic_ids=DYN)
    got = {tuple(np.floor(q[:2] / C).astype(int)): m.query(2.0)[1][i].tolist() for i, q in enumerate(m.query(2.0)[0])}
    assert got[(0, 0)] == [7, 7, 7], "equal t: the later ingest wins"
    m = DZ.BevMemory(max_age_s=5.0)
    m.ingest(*cloud_from_cells([(0, 0)], per=1), 0.0, dynamic_ids=DYN)
    m.ingest(*cloud_from_cells([(9, 9)], per=1), 5.0, dynamic_ids=DYN)
    assert len(m) == 2
    m.ingest(*cloud_from_cells([(9, 9)], per=1, seed=3), 5.5, dynamic_ids=DYN)
    assert cells_of(m.query(5.5)[0]) == {(9, 9)} and len(m) == 1, "older than the cap at ingest time is pruned"
    m = DZ.BevMemory(max_voxels=3)
    for k in range(5):
        m.ingest(*cloud_from_cells([(k, 0)], per=1), float(k), dynamic_ids=DYN)
    assert len(m) == 3 and cells_of(m.query(4.0)[0]) == {(2, 0), (3, 0), (4, 0)}, "capacity drops the oldest"
    m = DZ.BevMemory()
    pts = np.array([[0.05, 0.05, 0.01], [0.05, 0.05, 0.03], [0.05, 0.05, 0.45]])
    m.ingest(pts, np.array([[10, 0, 0], [20, 0, 0], [0, 0, 0]], np.uint8), np.array([GRASS, GRASS, WALL]), np.zeros(3), 0.0,
             dynamic_ids=DYN)
    q = m.query(0.0)
    assert len(m) == 2 and abs(q[0][0, 2] - 0.02) < 1e-12 and q[1][0].tolist() == [15, 0, 0] and q[2].tolist() == [GRASS, WALL]
    assert DZ.MEMORY_FILL_MAX_AGE_S == 10.0 and DZ.SRC_MEMFILL == -3 and DZ.MEM_MAX_VOXELS == 4_000_000 and DZ.MEM_Z_BIN_M == 0.2
    assert DZ.MEMORY_FILL_MAX_AGE_S == F.MEMORY_MAX_AGE_S, "same age contract as the world memory"
    print("check_bevmemory_ingest_api OK")


def check_agreement_tie_order() -> None:
    """F4: the summation order inside a (cell, camera) group must not depend on input order, even for tied x / y."""
    zs = np.array([1.0e16, 1.0, -1.0e16, 3.0, 2.0, 1.0e-3])
    pts = np.stack([np.full(6, 0.05), np.full(6, 0.05), zs], 1)
    other = np.array([[0.1, 0.1, 0.0]])
    base = None
    rng = np.random.default_rng(11)
    for k in range(40):
        pm = rng.permutation(6)
        p = np.concatenate([pts[pm], other])
        c = np.zeros((7, 3), np.uint8)
        lab = np.full(7, ASPHALT, np.int32)
        s = np.array([0] * 6 + [1], np.int8)
        r = DZ.densify(p, c, np.full(7, 0.5), lab, s, ground_ids=GROUND, dynamic_ids=DYN).stats["agree_all"]
        key = (r["height_p50"], r["height_p95"], r["color_p95"])
        assert base is None or key == base, (k, key, base)
        base = key
    print("check_agreement_tie_order OK")


def _render_cam():
    return camera_from_angles("chase", (0.0, -3.0, 3.5), 0.0, -32.0, 45.0, 160, 120, near_m=0.05, far_m=1.0e6)


def check_shared_hole_gain() -> None:
    """F3: where BOTH cameras miss a patch (a real shared hole) the held-out render gets fewer holes; the earlier
    12.96 % -> 12.96 % scenario had no shared hole (each punched hole was covered by the other camera)."""
    slope = 0.03
    a = camera_from_angles("main", (-0.6, 0.0, 1.6), -12.0, -35.0, 50.0, 160, 120)
    b = camera_from_angles("wide", (0.6, 0.0, 1.6), 12.0, -35.0, 50.0, 160, 120)
    ho = camera_from_angles("narrow", (0.0, -0.5, 2.2), 0.0, -40.0, 45.0, 160, 120)
    centres = np.array([[0.0, 2.2], [0.5, 2.9], [-0.5, 2.9]])

    def view(cam):
        v = _plane_view(cam, slope, [])
        h, w = cam.height, cam.width
        u, vv = np.arange(w) + 0.5, np.arange(h) + 0.5
        xc, yc = (u[None, :] - cam.cx) / cam.fx, -(vv[:, None] - cam.cy) / cam.fy
        rot = cam.rotation_matrix()
        d = xc[..., None] * rot[0] + yc[..., None] * rot[1] + rot[2]
        t = np.asarray(v.depth_m, np.float64)
        g = np.asarray(cam.pos) + t[..., None] * d
        near = np.zeros((h, w), bool)
        for cx, cy in centres:
            near |= np.hypot(g[..., 0] - cx, g[..., 1] - cy) < 0.45
        depth = np.where(near, np.nan, v.depth_m).astype(np.float32)
        return F.SourceFrame(cam=cam, rgb=v.rgb, depth_m=depth, labels=v.labels)

    cloud = F.merge_cameras([("main", view(a), None), ("wide", view(b), None)])
    res = DZ.densify(cloud.pts, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=GROUND, dynamic_ids=DYN,
                     cap_foot=False)
    assert res.fill.keys.size >= 3, res.fill.keys.size
    off = F.render_splats(cloud.pts, cloud.cols, cloud.foot, ho)
    on = F.render_splats(np.concatenate([cloud.pts, res.fill_pts]), np.concatenate([cloud.cols, res.fill_cols]),
                         np.concatenate([cloud.foot, res.fill_foot]), ho)
    truth = np.isfinite(_plane_view(ho, slope, []).depth_m)
    h_off = float((~off.observed & truth).sum()) / truth.sum()
    h_on = float((~on.observed & truth).sum()) / truth.sum()
    assert h_on < h_off, (h_on, h_off)
    print(f"check_shared_hole_gain OK (held-out holes {100 * h_off:.2f}% -> {100 * h_on:.2f}%, fills {res.fill.keys.size})")


def _rewrite_cam_frames(clip_dir, cam_ids, seed):
    """Overwrite every rgb / depth / sem frame of the given cameras with noise (same shape / dtype)."""
    import cv2
    rng = np.random.default_rng(seed)
    n = 0
    for cid in cam_ids:
        for kind in ("", "_depth", "_sem"):
            for f in sorted(Path(clip_dir).glob(f"raw/{cid}{kind}/*/*.png")):
                old = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                if kind == "":
                    new = rng.integers(0, 256, old.shape, dtype=np.uint8)
                elif kind == "_depth":
                    new = rng.integers(50, 4000, old.shape).astype(old.dtype)
                else:
                    new = rng.integers(0, 6, old.shape).astype(old.dtype)
                cv2.imwrite(str(f), new)
                n += 1
    return n


def _preview_run(clip_dir, ho, tick):
    import rv_far_preview as P
    clip = P.Clip(clip_dir)
    clip.held_out = ho
    clip.bev_densify = True
    road = P.road_classes(clip.sem)
    chase = P.make_chase(160, 90)
    enh = P.make_enhance(clip)
    P.warm_memory(clip, enh, 0, tick, "all", road)
    img, m = P.render_tick(clip, tick, chase, None, "all", road, "green", 10.0, enh=enh)
    mem = enh.memory.points(None)
    bm = clip.bev_memory
    blob = [img.tobytes(), repr(sorted((k, v) for k, v in m.items() if k not in ("render_s", "peak_rss_mb", "box_load_1min", "bev"))),
            b"".join(np.asarray(x).tobytes() for x in mem), bm._pos.tobytes(), bm._rgb.tobytes(), bm._lab.tobytes(), bm._t.tobytes()]
    return blob, (len(enh.memory), len(bm))


def check_preview_heldout_isolation() -> None:
    """F1: the held-out camera never reaches memory (world memory AND BEV memory) nor the render: rewriting ALL its frames,
    warm-up included, changes nothing byte-wise (pillarL primary, main secondary). Negative control: without held_out it does."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("preview_heldout_isolation", "cv2 not installed")
        return
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv3dho_"))
    try:
        src = TP.build_clip(tmp / "a")
        for ho in ("pillarL", "main"):
            dst = tmp / f"b_{ho}" / src.name  # same basename: the render caption prints the clip dir name
            shutil.copytree(src, dst)
            n = _rewrite_cam_frames(dst, [ho], seed=7)
            assert n >= 12, n
            ref, nref = _preview_run(src, ho, 8)
            mut, nmut = _preview_run(dst, ho, 8)
            assert nref == nmut and nref[0] > 0 and nref[1] > 0, nref
            assert ref == mut, f"held-out {ho} influenced the render or a memory"
            # negative control (the test has power): the same rewrite with nothing held out is visible
            lref, _ = _preview_run(src, None, 8)
            lmut, _ = _preview_run(dst, None, 8)
            assert lref != lmut, f"control: rewriting {ho} must matter when it is not held out"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_preview_heldout_isolation OK")


def check_preview_bev_contract() -> None:
    """Preview-level contract of the BEV memory path (kills the integration mutants): bev_ids, ingest drops dynamic and held-out,
    the --no-memory warm-up still fills the BEV memory, the appended tail == the direct densify result mapped to the origin frame,
    neighbour padding, camera points untouched and first, t_now honoured, --held-out reaches the clip."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("preview_bev_contract", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv3dbc_"))
    try:
        cdir = TP.build_clip(tmp)
        sc = json.loads((cdir / "sem_classes.json").read_text())
        sc["classes"].update({"7": "CAR", "8": "TRUCK", "9": "TRUCK_TRAILERS"})
        (cdir / "sem_classes.json").write_text(json.dumps(sc))
        clip = P.Clip(cdir)
        clip.bev_densify = True
        road = P.road_classes(clip.sem)
        ground, dynamic = P.bev_ids(clip)
        assert dynamic == {7, 8, 9} and 2 in ground and 21 not in ground, (ground, dynamic)
        HO = 3  # pillarL
        assert P.RIG[HO] == "pillarL"
        # --no-memory warm-up still fills the BEV memory
        enh = P.make_enhance(clip, memory=False)
        assert enh.memory is None
        P.warm_memory(clip, enh, 0, 6, "all", road)
        assert clip.bev_memory is not None and len(clip.bev_memory) > 0
        tick = 7
        cloud, _u = P.gather(clip, tick, "all", road)
        assert (cloud.cam_index == HO).any(), "scene must contain pillarL points for the second-wall checks"
        n = cloud.pts.shape[0]
        nbr = np.arange(n * 4, dtype=np.int64).reshape(n, 4)
        out, stats, nb = P.bev_densify_cloud(clip, tick, cloud, nbr)
        assert stats["mem_points"] > 0, stats
        for a_, b_ in ((out.pts[:n], cloud.pts), (out.cols[:n], cloud.cols), (out.foot[:n], cloud.foot), (out.labels[:n], cloud.labels),
                       (out.cam_index[:n], cloud.cam_index), (nb[:n], nbr)):
            assert np.array_equal(a_, b_), "camera points and their neighbours come first and are untouched"
        res = DZ.densify(clip.to_world(cloud.pts, tick), cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=ground,
                         dynamic_ids=dynamic, memory=clip.bev_memory, t_now=float(clip.t[tick]), agreement=False)
        tail_w = np.concatenate([res.mem_pts, res.fill_pts])
        assert out.pts.shape[0] == n + tail_w.shape[0] and tail_w.shape[0] > 0
        assert np.allclose(out.pts[n:], clip.to_origin(tail_w, tick), atol=1e-6)
        assert np.array_equal(out.cam_index[n:], np.concatenate([res.mem_source, res.fill_source]))
        assert nb.shape == (out.pts.shape[0], 4) and np.all(nb[n:] == -1)
        # held-out is a second wall inside bev_densify_cloud: pillarL points in the input must not change what is appended
        keep = cloud.cam_index != HO
        sub = F.MergedCloud(cloud.pts[keep], cloud.cols[keep], cloud.foot[keep], cloud.labels[keep], cloud.cam_index[keep], cloud.used_cams)
        # pillarL "sees" exactly the cells memory would draw: they are only drawn when pillarL is held out
        m = min(60, res.mem_pts.shape[0])
        ex = F.MergedCloud(clip.to_origin(res.mem_pts[:m] + np.array([0.0, 0.0, 0.0]), tick), res.mem_cols[:m], np.full(m, 0.3),
                           np.full(m, 2, sub.labels.dtype), np.full(m, HO, sub.cam_index.dtype), cloud.used_cams)
        cloud = F.MergedCloud(np.concatenate([sub.pts, ex.pts]), np.concatenate([sub.cols, ex.cols]), np.concatenate([sub.foot, ex.foot]),
                              np.concatenate([sub.labels, ex.labels]), np.concatenate([sub.cam_index, ex.cam_index]), cloud.used_cams)
        clip.held_out = "pillarL"
        full_o, _s, _n = P.bev_densify_cloud(clip, tick, cloud, None)
        sub_o, _s2, _n2 = P.bev_densify_cloud(clip, tick, sub, None)
        t_full, t_sub = full_o.pts[cloud.pts.shape[0]:], sub_o.pts[sub.pts.shape[0]:]
        assert t_full.shape == t_sub.shape and np.array_equal(t_full, t_sub), "held-out points influenced what is drawn/filled"
        clip.held_out = None
        ctl_o, _s3, _n3 = P.bev_densify_cloud(clip, tick, cloud, None)
        assert not (ctl_o.pts[cloud.pts.shape[0]:].shape == t_sub.shape and np.array_equal(ctl_o.pts[cloud.pts.shape[0]:], t_sub)), \
            "control: with nothing held out the pillarL points must matter"
        # held-out is a second wall inside bev_ingest
        def ingest_state(cl, cld):
            cl.bev_memory = DZ.BevMemory()
            P.bev_ingest(cl, tick, cld)
            m = cl.bev_memory
            return len(m), m._pos.tobytes(), m._rgb.tobytes(), m._t.tobytes()
        clip.held_out = "pillarL"
        assert ingest_state(clip, cloud) == ingest_state(clip, sub), "held-out points entered the BEV memory"
        clip.held_out = None
        assert ingest_state(clip, cloud) != ingest_state(clip, sub), "control: pillarL points enter memory when not held out"
        # dynamic-labelled points never enter memory
        dyn = cloud.labels.copy()
        dyn[np.arange(dyn.size) % 5 == 0] = 7
        dcloud = F.MergedCloud(cloud.pts, cloud.cols, cloud.foot, dyn, cloud.cam_index, cloud.used_cams)
        clip.bev_memory = DZ.BevMemory()
        P.bev_ingest(clip, tick, dcloud)
        assert len(clip.bev_memory) > 0 and not np.any(np.isin(clip.bev_memory._lab, [7, 8, 9]))
        clip.bev_memory = DZ.BevMemory()
        P.bev_ingest(clip, tick, cloud)
        assert len(clip.bev_memory) > 0
        # --held-out reaches the clip and the memory is skipped for it: metrics record what the run held out
        outd = tmp / "out_ho"
        P.main(["--clip", str(cdir), "--out", str(outd), "--start", "4", "--frames", "1", "--stills", "0", "--width", "160", "--height", "90",
                "--bev-densify", "--held-out", "pillarL"])
        mj = json.loads((outd / "metrics.json").read_text())
        assert mj.get("held_out") == "pillarL" and mj.get("bev_densify") is True, mj
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_preview_bev_contract OK")



def check_eval_cli() -> None:
    """rv_bev_densify_eval: exit 2 on bad / locked args, exit 3 on NOT JUDGED or zero ticks (no pass/fail booleans), 0 when judged;
    exploratory output is stamped NOT AC; the held-out camera is never in the cloud."""
    try:
        import cv2
    except ImportError:
        skip_check("eval_cli", "cv2 not installed")
        return
    import rv_bev_densify_eval as EV
    import test_rv_far_preview as TP

    def code_of(argv):
        try:
            return EV.main(argv)
        except SystemExit as e:
            return e.code

    tmp = Path(tempfile.mkdtemp(prefix="rv3dev_"))
    try:
        cdir = TP.build_clip(tmp / "clip")
        o = str(tmp / "o.json")
        base = ["--clip", str(cdir), "--out", o]
        assert code_of(base + ["--held-out", "nope"]) == 2
        assert code_of(base + ["--every", "5"]) == 2 and code_of(base + ["--max-ticks", "3"]) == 2 and code_of(base + ["--warmup", "1"]) == 2
        assert code_of(base + ["--every", "0", "--exploratory"]) == 2 and code_of(base + ["--max-ticks", "0", "--exploratory"]) == 2
        assert code_of(base + ["--warmup", "-1", "--exploratory"]) == 2
        assert not Path(o).exists()
        expl = ["--exploratory", "--every", "1", "--max-ticks", "2", "--warmup", "2"]
        assert code_of(base + expl + ["--held-out", "pillarL"]) == 0
        j = json.loads(Path(o).read_text())["summary"]
        assert j["verdict"] == "judged" and "NOT AC" in j["label"] and "EXPLORATORY" in j["label"] and j["locked_args"] is False
        assert j["n"] == 2 and j["held_out"] == "pillarL" and j["warmup_ticks"] == 2 and "P4_rss" in j and "P5_time" in j
        assert j["load_avg_start"] and j["load_avg_end"] and "densify_s_agree_med" in j and "densify_s_render_med" in j
        # L1/L1b: end-to-end per tick includes gather, BEV-memory ingest, densify and render; P5 is judged on it (GVD ruling 11:19)
        assert set(j["stage_s_med"]) == {"gather", "ingest", "densify_render", "densify_agree", "render_on", "render_off"}, j["stage_s_med"]
        assert all(v is not None and v >= 0 for v in j["stage_s_med"].values()) and j["stage_s_med"]["ingest"] > 0
        assert j["e2e_bar_s"] == 1.5 and j["e2e_s_med"] is not None
        for rr in json.loads(Path(o).read_text())["rows"]:
            st = rr["stage_s"]
            assert rr["e2e_s"] >= st["gather"] + st["ingest"] + st["densify_render"] + st["render_on"] - 4e-4, rr
            assert rr["e2e_s"] > rr["densify_s_render"], rr
        assert j["P5_time"] == (j["e2e_s_med"] <= 1.5)
        # no labels (all-zero sem): NOT JUDGED -> exit 3, neutral numbers, no pass / fail booleans
        for f in sorted(cdir.glob("raw/*_sem/*/*.png")):
            old = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(f), np.zeros_like(old))
        o2 = str(tmp / "o2.json")
        assert code_of(["--clip", str(cdir), "--out", o2] + expl + ["--held-out", "main"]) == 3
        s2 = json.loads(Path(o2).read_text())["summary"]
        assert s2["verdict"].startswith("NOT JUDGED") and "NOT AC" in s2["label"]
        assert not any(k.startswith("P") and k[1:2].isdigit() for k in s2), [k for k in s2 if k.startswith("P")]
        assert s2["rss_gb_bar"] == 3.0 and s2["densify_s_bar"] == 1.5 and s2["rss_gb"] > 0 and s2["densify_s_render_median"] >= 0
        # zero ticks: the held-out camera has no frames at all -> exit 3, verdict says so
        real_clip = EV.P.Clip

        class NoMain(real_clip):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.avail["main"] = []

        EV.P.Clip = NoMain
        try:
            o3 = str(tmp / "o3.json")
            assert code_of(["--clip", str(cdir), "--out", o3, "--exploratory", "--every", "1", "--max-ticks", "2", "--warmup", "0",
                            "--held-out", "main"]) == 3
        finally:
            EV.P.Clip = real_clip
        s3 = json.loads(Path(o3).read_text())["summary"]
        assert s3["n"] == 0 and s3["verdict"] == "NOT JUDGED: zero ticks" and not any(k.startswith("P") and k[1:2].isdigit() for k in s3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_eval_cli OK")



def check_memory_exact() -> None:
    """Exact-value checks on BevMemory.ingest and the memory-drawn path (written to kill surviving mutants, see mutants_equivalence.md)."""
    import itertools

    def ing(m, pts, rgb=None, lab=None, t=0.0):
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        c = np.zeros((p.shape[0], 3), np.uint8) if rgb is None else np.asarray(rgb, np.uint8).reshape(-1, 3)
        lb = np.full(p.shape[0], GRASS, np.int32) if lab is None else np.asarray(lab, np.int32)
        m.ingest(p, c, lb, np.zeros(p.shape[0], np.int8), t, dynamic_ids=DYN)

    def nvox(pts):
        m = DZ.BevMemory()
        ing(m, pts)
        return len(m)

    # constructor limits: the exact boundaries are legal, one step beyond is not
    DZ.BevMemory(cell_m=DZ.BEV_MIN_CELL_M)
    DZ.BevMemory(max_age_s=0.5)
    DZ.BevMemory(max_voxels=1)
    for kw in ({"cell_m": DZ.BEV_MIN_CELL_M / 2}, {"max_age_s": 0.0}, {"max_voxels": 0}):
        try:
            DZ.BevMemory(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"BevMemory({kw}) must raise")
    # range / finiteness gate (x, y at the limit are kept, beyond dropped; any non-finite coordinate drops the point)
    L = DZ.BEV_MAX_ABS_M
    keep_pts = [[L, 0.1, 0.1], [-L, 0.1, 0.1], [0.1, L, 0.1], [0.1, -L, 0.1]]
    assert nvox(keep_pts) == 4
    for bad in ([L + 1.0, 0.1, 0.1], [-L - 1.0, 0.1, 0.1], [0.1, L + 1.0, 0.1], [0.1, -L - 1.0, 0.1],
                [0.1, 0.1, np.nan], [np.nan, 0.1, 0.1], [0.1, np.inf, 0.1], [0.1, 0.1, -np.inf]):
        assert nvox([[0.5, 0.5, 0.1], [0.1, 0.1, 0.1], bad]) == 2, bad
    # voxel boundaries are half-open [k*cell, (k+1)*cell): a point exactly on a boundary belongs to the upper voxel
    assert nvox([[0.2, 0.1, 0.1], [0.19, 0.1, 0.1]]) == 2
    assert nvox([[0.1, 0.2, 0.1], [0.1, 0.19, 0.1]]) == 2
    assert nvox([[0.1, 0.1, 0.2], [0.1, 0.1, 0.19]]) == 2
    assert nvox([[0.2, 0.1, 0.1], [0.3, 0.1, 0.1]]) == 1 and nvox([[0.1, 0.2, 0.1], [0.1, 0.3, 0.1]]) == 1
    assert nvox([[0.1, 0.1, 0.2], [0.1, 0.1, 0.3]]) == 1
    # z bins are clipped at +-2**20 bins: far-away heights collapse, nearby ones do not
    assert nvox([[0.1, 0.1, 1.0e5], [0.1, 0.1, 1.5e5]]) == 2
    assert nvox([[0.1, 0.1, 3.0e5], [0.1, 0.1, 4.0e5]]) == 1 and nvox([[0.1, 0.1, -3.0e5], [0.1, 0.1, -4.0e5]]) == 1
    # z-bin clip limit is exactly +-2**20 bins (209715.2 m): bins 600000 and 800000 differ, both above 2**19 = 524288
    assert nvox([[0.1, 0.1, 120000.1], [0.1, 0.1, 160000.1]]) == 2
    assert nvox([[0.1, 0.1, -120000.1], [0.1, 0.1, -160000.1]]) == 2
    # voxel groups of >= 3 points in one cell, stacked in z: every z-bin boundary is found (not only the first)
    G = lambda z, x=0.1, y=0.1: [x, y, z]  # noqa: E731
    m = DZ.BevMemory()
    ing(m, [G(0.1), G(0.1), G(0.3), G(0.3)])
    pos, _r, _l, _a = m.query(0.0)
    assert len(m) == 2 and np.allclose(np.sort(pos[:, 2]), [0.1, 0.3]), pos
    m = DZ.BevMemory()
    ing(m, [G(0.1), G(0.3), G(0.5)])
    pos, _r, _l, _a = m.query(0.0)
    assert len(m) == 3 and np.allclose(np.sort(pos[:, 2]), [0.1, 0.3, 0.5]), pos
    m = DZ.BevMemory()
    ing(m, [G(0.1), G(0.1), G(0.3)])
    pos, _r, _l, _a = m.query(0.0)
    assert len(m) == 2 and np.allclose(np.sort(pos[:, 2]), [0.1, 0.3]), pos
    # a voxel holding 3 points whose positions differ inside the bin: splitting the group would change the stored mean
    m = DZ.BevMemory()
    ing(m, [G(0.02), G(0.10), G(0.18)])
    assert len(m) == 1 and np.allclose(m._pos[0], [0.1, 0.1, 0.10]), m._pos
    m = DZ.BevMemory()  # a lower voxel comes first in the sorted order, then the 3-point voxel
    ing(m, [G(-0.5), G(0.02), G(0.10), G(0.18)])
    o = np.argsort(m._pos[:, 2])
    assert len(m) == 2 and np.allclose(m._pos[o][1], [0.1, 0.1, 0.10]), m._pos
    m = DZ.BevMemory()  # lower voxel first, then a voxel observed at t=1 and again at t=2: ONE voxel, the t=2 colour
    ing(m, [G(-0.5), G(0.1)], rgb=[[3, 3, 3], [1, 1, 1]], t=1.0)
    ing(m, [G(0.1)], rgb=[[9, 9, 9]], t=2.0)
    pos, rgb, _l, _a = m.query(2.0)
    o = np.argsort(pos[:, 2])
    assert len(m) == 2 and rgb[o].tolist() == [[3, 3, 3], [9, 9, 9]], (len(m), rgb[o].tolist())
    # merge of old and new voxels: groups of >= 3 rows with the same (cell, z bin) collapse to ONE voxel, newest wins
    m = DZ.BevMemory()
    ing(m, [G(0.1), G(0.7)], rgb=[[1, 1, 1], [7, 7, 7]], t=1.0)
    ing(m, [G(0.1), G(0.1)], rgb=[[9, 9, 9], [9, 9, 9]], t=2.0)
    ing(m, [G(0.1)], rgb=[[5, 5, 5]], t=1.5)
    pos, rgb, _l, _a = m.query(2.0)
    o = np.argsort(pos[:, 2])
    assert len(m) == 2 and rgb[o].tolist() == [[9, 9, 9], [7, 7, 7]], (len(m), rgb[o].tolist())
    # voxel mean position / rgb for group shapes A,B,B and A,A,B and A,B,C (the groups are sorted by cell key)
    A = [0.1, 0.1, 0.1]
    Bs = [[0.45, 0.1, 0.1], [0.5, 0.1, 0.1], [0.55, 0.1, 0.1]]
    rgbs = [[10, 20, 30], [11, 21, 31], [11, 21, 32]]
    m = DZ.BevMemory()
    ing(m, [A] + Bs, rgb=[[1, 2, 3]] + rgbs)
    pos, rgb, _lab, _age = m.query(0.0)
    o = np.argsort(pos[:, 0])
    assert len(m) == 2 and np.allclose(pos[o][0], A) and np.allclose(pos[o][1], [0.5, 0.1, 0.1])
    assert rgb[o][0].tolist() == [1, 2, 3] and rgb[o][1].tolist() == [11, 21, 31], rgb[o].tolist()  # means 10.67 21 31.0 -> rint 11 21 31
    m = DZ.BevMemory()
    ing(m, [[0.05, 0.1, 0.1], [0.15, 0.1, 0.1], [0.45, 0.1, 0.1]], rgb=[[10, 10, 10], [11, 11, 11], [50, 50, 50]])
    pos, rgb, _l, _a = m.query(0.0)
    o = np.argsort(pos[:, 0])
    assert len(m) == 2 and np.allclose(pos[o][0], [0.1, 0.1, 0.1]) and rgb[o][0].tolist() == [10, 10, 10] and rgb[o][1].tolist() == [50, 50, 50]
    m = DZ.BevMemory()
    ing(m, [[0.1, 0.1, 0.1], [0.5, 0.1, 0.1], [0.9, 0.1, 0.1]])
    assert len(m) == 3
    # newest wins per voxel: the same voxel observed at t=1 and t=2 keeps the t=2 colour and time; older voxel elsewhere stays
    m = DZ.BevMemory()
    ing(m, [A, [0.7, 0.1, 0.1]], rgb=[[1, 1, 1], [7, 7, 7]], t=1.0)
    ing(m, [A], rgb=[[9, 9, 9]], t=2.0)
    pos, rgb, _l, age = m.query(2.0)
    o = np.argsort(pos[:, 0])
    assert len(m) == 2 and rgb[o].tolist() == [[9, 9, 9], [7, 7, 7]] and np.allclose(age[o], [0.0, 1.0])
    # the float sum never depends on the input order: points of one voxel that tie on two coordinates and differ on the third
    rng = np.random.default_rng(5)
    vals = np.random.default_rng(11).uniform(0.001, 0.199, 10)
    for axis in range(3):
        base = np.full((vals.size, 3), 0.05)
        base[:, axis] = vals
        def seq(a):  # plain left-to-right float sum (python's sum() is compensated since 3.12)
            acc = 0.0
            for v in a.tolist():
                acc += v
            return acc

        s_forward = seq(base[:, axis])
        assert any(seq(base[rng.permutation(vals.size), axis]) != s_forward for _ in range(50)), "power: the sum must be order dependent"
        ref = None
        for _ in range(12):
            m = DZ.BevMemory()
            ing(m, base[rng.permutation(vals.size)])
            cur = m._pos.tobytes()
            assert ref is None or cur == ref, f"axis {axis}: voxel mean depends on input order"
            ref = cur
    # capacity: exactly max_voxels voxels are all kept; one more drops the oldest
    m = DZ.BevMemory(max_voxels=3)
    ing(m, [[0.1, 0.1, 0.1], [0.5, 0.1, 0.1], [0.9, 0.1, 0.1]], t=1.0)
    assert len(m) == 3
    ing(m, [[1.3, 0.1, 0.1]], t=2.0)
    assert len(m) == 3 and not np.any(np.isclose(m._pos[:, 0], 0.1))
    # drawn path: a memory-only voxel in the lowest-key cell is drawn; one voxel / one donor cell fills when min_donors allows it
    mem = DZ.BevMemory()
    ing(mem, [[-50.0, -50.0, 0.0]], t=0.0)
    cam = cloud_from_cells([(3, 3), (4, 3), (3, 4), (4, 4)], per=2)
    res = DZ.densify(cam[0], cam[1], np.full(cam[0].shape[0], 0.3), cam[2], cam[3], ground_ids=GROUND, dynamic_ids=DYN, memory=mem, t_now=1.0)
    assert res.stats["mem_points"] == 1 and res.mem_pts[0, 0] == -50.0
    g1 = DZ.build_bev(*cloud_from_cells([(0, 0)], per=2), ground_ids=GROUND, dynamic_ids=DYN)
    assert DZ.fill_ground_holes(g1, passes=1, min_donors=1).keys.size == 8
    cc = cloud_from_cells([(0, 0)], per=2)
    wall = cloud_from_cells([(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1)], per=2, label=WALL)
    g2 = DZ.build_bev(*cat(cc, wall), ground_ids=GROUND, dynamic_ids=DYN)
    assert DZ.fill_ground_holes(g2, passes=1, min_donors=1).keys.size == 1
    # foot cap: a foot exactly at the cap is not counted as capped
    full = cloud_from_cells([(i, j) for i in range(5) for j in range(5)], per=2)
    exact = np.full(full[0].shape[0], DZ.FOOT_CELL_GAIN * DZ.BEV_CELL_M)
    r_ex = DZ.densify(full[0], full[1], exact, full[2], full[3], ground_ids=GROUND, dynamic_ids=DYN)
    r_hi = DZ.densify(full[0], full[1], exact * 2.0, full[2], full[3], ground_ids=GROUND, dynamic_ids=DYN)
    assert r_ex.stats["foot_capped"] == 0 and r_hi.stats["foot_capped"] > 0
    print("check_memory_exact OK")



def check_preview_render_path() -> None:
    """Render path does not pay for agreement stats; fills / memory points are appended after the camera points."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("preview_render_path", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv3drp_"))
    real = P.DZ.densify
    seen = {}

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    try:
        clip = P.Clip(TP.build_clip(tmp))
        clip.bev_densify = True
        P.DZ.densify = spy
        P.render_tick(clip, 5, P.make_chase(160, 90), None, "all", P.road_classes(clip.sem), "green", 10.0, enh=P.make_enhance(clip))
        assert seen.get("agreement") is False, seen
        assert "memory" in seen and "t_now" in seen
    finally:
        P.DZ.densify = real
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_preview_render_path OK")


# ---------------------------------------------------------------- speedups must be byte-identical to c0f7f8b
# _reference_build_bev is rv_bev_densify.build_bev as of c0f7f8b (np.unique + a separate (z, cell) lexsort), copied verbatim with DZ. prefixes.
def _reference_build_bev(pts, cols, labels, source, *, ground_ids, dynamic_ids, cell_m: float = DZ.BEV_CELL_M) -> DZ.BevGrid:
    """Bin camera (source >= 0) and memory (source == SRC_MEMORY) points into the BEV."""
    if not (isinstance(cell_m, (int, float)) and math.isfinite(cell_m) and cell_m >= DZ.BEV_MIN_CELL_M):
        raise ValueError(f"cell_m must be finite and >= {DZ.BEV_MIN_CELL_M}, got {cell_m!r}")
    p, c, lab, src = DZ._validate(pts, cols, labels, source)
    n = p.shape[0]
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= DZ.BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= DZ.BEV_MAX_ABS_M)
    oi = np.nonzero(ok)[0]
    if oi.size == 0:
        return DZ._empty_grid(cell_m, n)
    point_cell = np.full(n, -1, np.int64)
    ix = np.floor(p[oi, 0] / cell_m).astype(np.int64)
    iy = np.floor(p[oi, 1] / cell_m).astype(np.int64)
    keys, inv = np.unique(DZ.cell_keys(ix, iy), return_inverse=True)
    inv = inv.reshape(-1)
    point_cell[oi] = inv
    m = keys.size
    cam = src[oi] >= 0
    ci, cinv = oi[cam], inv[cam]
    n_cam = np.bincount(cinv, minlength=m).astype(np.int64)
    n_mem = np.bincount(inv[~cam], minlength=m).astype(np.int64)
    z_ground = np.full(m, np.nan)
    z_min = np.full(m, np.nan)
    z_max = np.full(m, np.nan)
    rgb = np.zeros((m, 3), np.uint8)
    cam_mask = np.zeros(m, np.int64)
    if ci.size:
        z = p[ci, 2]
        o = np.lexsort((z, cinv))
        zs, gs = z[o], cinv[o]
        starts = np.nonzero(np.r_[True, gs[1:] != gs[:-1]])[0]
        cnt = np.diff(np.append(starts, gs.size))
        g = gs[starts]
        z_min[g] = zs[starts]
        z_max[g] = zs[starts + cnt - 1]
        z_ground[g] = zs[starts + (cnt - 1) // 2]
        sums = np.stack([np.bincount(cinv, weights=c[ci, k].astype(np.float64), minlength=m) for k in range(3)], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where((n_cam > 0)[:, None], sums / np.maximum(n_cam, 1)[:, None], 0.0)  # memory-only cell: rgb 0
        rgb = np.clip(np.rint(mean), 0, 255).astype(np.uint8)
        bits = np.left_shift(np.int64(1), src[ci][o]).astype(np.int64)
        cam_mask[g] = np.bitwise_or.reduceat(bits, starts)
    cam_count = np.zeros(m, np.int64)
    for b in range(63):
        cam_count += (cam_mask >> b) & 1
    dyn_pt = np.isin(lab[ci], np.asarray(sorted(dynamic_ids), np.int64))
    gnd_pt = np.isin(lab[ci], np.asarray(sorted(ground_ids), np.int64))
    dynamic = np.bincount(cinv[dyn_pt], minlength=m) > 0
    all_ground = np.bincount(cinv[gnd_pt], minlength=m) == n_cam
    seen = n_cam > 0
    with np.errstate(invalid="ignore"):
        flat = (z_max - z_min) <= DZ.GROUND_FLAT_TOL_M
    ground = seen & all_ground & ~dynamic & flat
    label = DZ._group_mode(cinv, lab[ci], m)
    hidden = ~seen & (n_mem > 0)
    return DZ.BevGrid(float(cell_m), keys, z_ground, z_min, z_max, rgb, label, n_cam, cam_mask, cam_count, seen, hidden,
                   dynamic, ground, point_cell)


def _grid_bytes(g):
    out = []
    for f in dataclasses.fields(g):
        v = getattr(g, f.name)
        out.append((f.name, v.dtype.str, v.shape, v.tobytes()) if isinstance(v, np.ndarray) else (f.name, v))
    return out


def _speed_cloud(rng, n, span, zlevels, mem_frac):
    """Ties everywhere: coordinates drawn from a few levels so equal (cell, z), (x, y) pairs and exact duplicates are common."""
    x = rng.integers(-span, span + 1, n) * 0.1 + rng.choice([0.0, 0.05], n)
    y = rng.integers(-span, span + 1, n) * 0.1 + rng.choice([0.0, 0.05], n)
    z = rng.integers(-zlevels, zlevels + 1, n) * 0.1 + rng.choice([0.0, -0.0, 0.07], n)
    p = np.stack([x, y, z], axis=1).astype(np.float64)
    if n:
        k = rng.integers(0, n, max(n // 10, 1))
        p[k] = p[rng.integers(0, n, k.size)]  # exact duplicate points
        bad = rng.integers(0, n, max(n // 25, 1))
        p[bad[: bad.size // 2], 0] = np.nan
        p[bad[bad.size // 2:], 1] = np.inf
        p[rng.integers(0, n, max(n // 30, 1)), 0] = 2.0e8  # outside the BEV
    c = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    lab = rng.choice([ASPHALT, GRASS, WALL, CAR], n).astype(np.int32)
    src = rng.integers(0, 5, n).astype(np.int8)
    src[rng.random(n) < mem_frac] = DZ.SRC_MEMORY
    return p, c, lab, src


def check_world_cache_byte_identical() -> None:
    """world_of: one to_world per (tick, point values); identical output to recomputing; never stale after an in-place edit or a new tick."""
    import rv_far_preview as P

    class Stub:
        calls = 0
        ref = np.array([1.0, -2.0, 0.5])
        rot = [np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.eye(3)]
        pos = [np.array([3.0, 4.0, 0.0]), np.array([-1.0, 0.0, 2.0])]
        to_world = P.Clip.to_world

    def counting(self, pts, i):
        Stub.calls += 1
        return P.Clip.to_world(self, pts, i)
    Stub.to_world = counting
    clip = Stub()
    rng = np.random.default_rng(5)
    pts = rng.normal(size=(50, 3)) * 20
    w1 = P.world_of(clip, pts, 0)
    w2 = P.world_of(clip, pts, 0)
    assert Stub.calls == 1 and w1 is w2, "second call for the same tick / values must hit the cache"
    assert w1.tobytes() == P.Clip.to_world(clip, pts, 0).tobytes()
    Stub.calls = 0
    P.world_of(clip, pts, 1)
    assert Stub.calls == 1, "a different tick must recompute"
    pts2 = pts.copy()
    w3 = P.world_of(clip, pts2, 1)
    assert Stub.calls == 1 and w3.tobytes() == P.Clip.to_world(clip, pts2, 1).tobytes(), "equal values hit"
    pts2[3, 1] += 1e-9
    w4 = P.world_of(clip, pts2, 1)
    assert Stub.calls == 2 and w4.tobytes() == P.Clip.to_world(clip, pts2, 1).tobytes(), "an in-place edit must recompute"
    assert w4.tobytes() != w3.tobytes()
    # edit the very array that was cached (the cache must hold a private copy, not the caller's array)
    Stub.calls = 0
    pts3 = pts.copy()
    w5 = P.world_of(clip, pts3, 0)
    pts3[0, 0] += 1.0
    w6 = P.world_of(clip, pts3, 0)
    assert Stub.calls == 2, Stub.calls
    assert w6.tobytes() == P.Clip.to_world(clip, pts3, 0).tobytes() and w6.tobytes() != w5.tobytes(), "edit of the cached array must not hit"
    print("check_world_cache_byte_identical OK")


def check_speedups_byte_identical() -> None:
    """build_bev and the ingest voxel order == the c0f7f8b implementations, byte for byte, on tie-heavy random clouds."""
    rng = np.random.default_rng(11)
    ground, dynamic = {ASPHALT}, set(DYN)
    for trial in range(60):
        n = int(rng.choice([0, 1, 2, 7, 60, 400, 3000]))
        p, c, lab, src = _speed_cloud(rng, n, int(rng.choice([1, 3, 12])), int(rng.choice([0, 1, 4])), float(rng.choice([0.0, 0.3])))
        a = DZ.build_bev(p, c, lab, src, ground_ids=ground, dynamic_ids=dynamic)
        b = _reference_build_bev(p, c, lab, src, ground_ids=ground, dynamic_ids=dynamic)
        assert _grid_bytes(a) == _grid_bytes(b), ("build_bev differs", trial, n)
        ok = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= DZ.BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= DZ.BEV_MAX_ABS_M)
        q = p[ok]
        if q.shape[0]:
            ck = DZ.cell_keys(np.floor(q[:, 0] / 0.2).astype(np.int64), np.floor(q[:, 1] / 0.2).astype(np.int64))
            iz = np.clip(np.floor(q[:, 2] / DZ.MEM_Z_BIN_M), -DZ._MEM_IZ_LIM, DZ._MEM_IZ_LIM).astype(np.int64)
            assert np.array_equal(DZ._voxel_point_order(q, iz, ck), np.lexsort((q[:, 1], q[:, 0], q[:, 2], iz, ck))), ("order", trial)
    # exact tie cases, smallest sizes (the early return for < 2 points must not skip a 2-point tie): same cell, same z, only x / y differ
    def order5(q):
        ck = DZ.cell_keys(np.floor(q[:, 0] / 0.2).astype(np.int64), np.floor(q[:, 1] / 0.2).astype(np.int64))
        iz = np.clip(np.floor(q[:, 2] / DZ.MEM_Z_BIN_M), -DZ._MEM_IZ_LIM, DZ._MEM_IZ_LIM).astype(np.int64)
        return DZ._voxel_point_order(q, iz, ck), np.lexsort((q[:, 1], q[:, 0], q[:, 2], iz, ck))
    for q, want in (([[0.15, 0.05, 0.3], [0.05, 0.15, 0.3]], [1, 0]),                      # x decides
                    ([[0.05, 0.15, 0.3], [0.05, 0.05, 0.3]], [1, 0]),                      # x equal, y decides
                    ([[0.05, 0.05, 0.3], [0.05, 0.05, 0.3]], [0, 1]),                      # full tie keeps input order
                    ([[0.15, 0.05, 0.3], [0.05, 0.15, 0.3], [0.1, 0.1, 0.3]], [1, 2, 0]),  # three tied points
                    ([[0.1, 0.1, 0.3], [0.0, 0.1, 0.3], [0.1, 0.0, 0.3]], [1, 2, 0])):
        got, ref = order5(np.array(q, np.float64))
        assert got.tolist() == ref.tolist() == want, (q, got.tolist(), ref.tolist(), want)
    print("check_speedups_byte_identical OK")


# ---------------------------------------------------------------- incremental ingest == full lexsort (GVD 11:19)
def _reference_ingest(m, pts, cols, labels, source, t, *, dynamic_ids, held_out_source=None):
    """BevMemory.ingest as of 62363f0: the merge step is a full lexsort over (seq, t, iz, ck) of store + new voxels."""
    t = float(t)
    p, c, lab, src = DZ._validate(pts, cols, labels, source)
    with np.errstate(invalid="ignore"):
        keep = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= DZ.BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= DZ.BEV_MAX_ABS_M)
    if held_out_source is not None:
        keep &= src != int(held_out_source)
    ki = np.nonzero(keep)[0]
    ck = DZ.cell_keys(np.floor(p[ki, 0] / m.cell_m).astype(np.int64), np.floor(p[ki, 1] / m.cell_m).astype(np.int64))
    isdyn = np.isin(lab[ki], np.asarray(sorted(dynamic_ids), np.int64))
    blocked = DZ._dyn_blocked_keys(np.unique(ck[isdyn]))
    if blocked.size and m._ck.size:
        m._select(np.nonzero(~DZ._in_sorted(blocked, m._ck))[0])
    use = ~isdyn & ~DZ._in_sorted(blocked, ck)
    ki, ck = ki[use], ck[use]
    if ki.size:
        iz = np.clip(np.floor(p[ki, 2] / DZ.MEM_Z_BIN_M), -DZ._MEM_IZ_LIM, DZ._MEM_IZ_LIM).astype(np.int64)
        o = np.lexsort((p[ki, 1], p[ki, 0], p[ki, 2], iz, ck))
        gk, gz = ck[o], iz[o]
        first = np.r_[True, (gk[1:] != gk[:-1]) | (gz[1:] != gz[:-1])]
        starts = np.nonzero(first)[0]
        cnt = np.diff(np.append(starts, gk.size))
        gid = np.cumsum(first) - 1
        npos = np.add.reduceat(p[ki][o], starts, axis=0) / cnt[:, None]
        nrgb = np.clip(np.rint(np.add.reduceat(c[ki][o].astype(np.int64), starts, axis=0) / cnt[:, None]), 0, 255).astype(np.uint8)
        nlab = DZ._group_mode(gid, lab[ki][o], starts.size)
        nck, niz = gk[starts], gz[starts]
        ck_all = np.concatenate([m._ck, nck])
        iz_all = np.concatenate([m._iz, niz])
        t_all = np.concatenate([m._t, np.full(starts.size, t)])
        seq = np.concatenate([np.zeros(m._ck.size, np.int8), np.ones(starts.size, np.int8)])
        m._ck, m._iz, m._t = ck_all, iz_all, t_all
        m._pos = np.concatenate([m._pos, npos])
        m._rgb = np.concatenate([m._rgb, nrgb])
        m._lab = np.concatenate([m._lab, nlab])
        so = np.lexsort((seq, t_all, iz_all, ck_all))
        last = np.r_[(ck_all[so][1:] != ck_all[so][:-1]) | (iz_all[so][1:] != iz_all[so][:-1]), True]
        m._select(so[last])
    if m._ck.size:
        m._select(np.nonzero(m._t >= t - m.max_age_s)[0])
    if m._ck.size > m.max_voxels:
        newest = np.argsort(m._t, kind="stable")[-m.max_voxels:]
        m._select(np.sort(newest))


def _state(m):
    return (m._ck.tobytes(), m._iz.tobytes(), m._pos.tobytes(), m._rgb.tobytes(), m._lab.tobytes(), m._t.tobytes(),
            m._ck.dtype.str, m._pos.dtype.str, m._rgb.dtype.str, m._lab.dtype.str, m._t.dtype.str)


def _tick_cloud(rng, n, span=3):
    cells = [(int(rng.integers(-span, span)), int(rng.integers(-span, span))) for _ in range(n)]
    p = np.array([[(a + rng.random()) * C, (b + rng.random()) * C, rng.integers(-2, 3) * 0.2 + rng.random() * 0.19] for a, b in cells],
                 np.float64).reshape(n, 3)
    c = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    lab = rng.choice([ASPHALT, GRASS, WALL, CAR], n).astype(np.int32)
    src = rng.integers(0, 4, n).astype(np.int8)
    return p, c, lab, src


def check_incremental_matches_reference() -> None:
    """Fixed sequences: ties in time, time going backwards, empty ticks, dynamic cells, held-out cam, capacity eviction."""
    rng = np.random.default_rng(3)
    for trial, (max_voxels, ho) in enumerate([(4_000_000, None), (12, None), (4_000_000, 2), (7, 1)]):
        a, b = DZ.BevMemory(max_voxels=max_voxels), DZ.BevMemory(max_voxels=max_voxels)
        times = [0.0, 0.5, 0.5, 0.2, 1.0, 3.0, 3.0, 11.5, 12.0, 12.0, 20.0, 25.0]
        for k, t in enumerate(times):
            n = 0 if k in (2, 7) else int(rng.integers(1, 40))
            cl = _tick_cloud(rng, n)
            a.ingest(*cl, t, dynamic_ids=DYN, held_out_source=ho)
            _reference_ingest(b, *cl, t, dynamic_ids=DYN, held_out_source=ho)
            assert _state(a) == _state(b), (trial, k, len(a), len(b))
            for tq in (t, t + 5.0, t + 10.0, t + 10.001):
                qa, qb = a.query(tq), b.query(tq)
                assert all(x.tobytes() == y.tobytes() for x, y in zip(qa, qb)), (trial, k, tq)
    print("check_incremental_matches_reference OK")



def check_cli_bev_memory_flags() -> None:
    """L2: through main(), --bev-densify fills the BEV memory the same way with default flags, --no-memory and --legacy."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("cli_bev_memory_flags", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv3dl2_"))
    try:
        cdir = TP.build_clip(tmp / "clip")
        got = {}
        for name, extra in (("default", []), ("no_memory", ["--no-memory"]), ("legacy", ["--legacy"])):
            outd = tmp / ("out_" + name)
            P.main(["--clip", str(cdir), "--out", str(outd), "--start", "6", "--frames", "6", "--stills", "0", "--width", "160",
                    "--height", "90", "--target-fps", "1", "--fps", "1", "--memory-warmup", "3", "--bev-densify"] + extra)
            mj = json.loads((outd / "metrics.json").read_text())
            got[name] = [(f["i"], f.get("bev", {}).get("mem_points")) for f in mj["frames"]]
        assert got["default"] and all(b is not None for _, b in got["default"]), got
        assert any((b or 0) > 0 for _, b in got["default"]), ("default flags must draw from the BEV memory", got)
        for name in ("no_memory", "legacy"):
            assert got[name] == got["default"], (name, "BEV memory fill differs from default flags", got)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_cli_bev_memory_flags OK")



def _preview_splat_render(clip, i, chase, far):
    """render_tick's splat stage only: returns the SplatRender the preview draws (spy on render_splats / render_far)."""
    import rv_far_preview as P
    got = {}
    real_s, real_f = P.F.render_splats, P.RFD.render_far

    def spy_s(*a, **k):
        r = real_s(*a, **k)
        got.setdefault("r", r)
        return r

    def spy_f(*a, **k):
        r = real_f(*a, **k)
        got.setdefault("r", r)
        return r
    P.F.render_splats, P.RFD.render_far = spy_s, spy_f
    try:
        P.render_tick(clip, i, chase, None, "all", P.road_classes(clip.sem), "green", 10.0, enh=None if far else P.make_enhance(clip))
    finally:
        P.F.render_splats, P.RFD.render_far = real_s, real_f
    return got["r"]


def check_depth_tie_preview() -> None:
    """L5 at preview level: memory / fill points are appended after the camera points, and the renderer breaks an exact depth
    tie by point index (later wins). The preview must draw the new points FIRST so an exact tie keeps the camera pixel, while a
    strictly nearer new point still wins. Ties are forced: appended copies of 25% of the camera points at exactly the same
    position, moved 2 cm nearer along the camera -> point ray, or moved 2 cm farther. Checked on render_splats and render_far."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("depth_tie_preview", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rv3dtie_"))
    real_bev = P.bev_densify_cloud
    try:
        cdir = TP.build_clip(tmp / "clip")
        for far in (False, True):
            clip = P.Clip(cdir, far_at_cap=far)
            clip.bev_densify = True
            road = P.road_classes(clip.sem)
            P.warm_memory(clip, P.make_enhance(clip, memory=False), 0, 7, "all", road)
            chase = P.make_chase(160, 90)
            cam_pos = np.asarray(chase.position if hasattr(chase, "position") else chase.pos, dtype=np.float64)
            render = (lambda pts, cols, foot: P.RFD.render_far(pts, cols, foot, chase)) if far else (lambda pts, cols, foot: F.render_splats(pts, cols, foot, chase))
            for mode in ("tie", "nearer", "farther"):
                def forced(clip_, i, cloud, nbr, mode=mode):
                    out, stats, nb = real_bev(clip_, i, cloud, nbr)
                    n = cloud.pts.shape[0]
                    rng = np.random.default_rng(3)
                    idx = np.sort(rng.choice(n, max(1, n // 4), replace=False))
                    p = cloud.pts[idx].astype(np.float64)
                    if mode != "tie":
                        d = p - cam_pos
                        u = d / np.linalg.norm(d, axis=1, keepdims=True)
                        p = p + (-0.02 if mode == "nearer" else 0.02) * u
                    cols = 255 - cloud.cols[idx]
                    fo = F.MergedCloud(np.concatenate([cloud.pts, p]), np.concatenate([cloud.cols, cols]),
                                       np.concatenate([out.foot[:n], cloud.foot[idx]]),
                                       np.concatenate([cloud.labels, cloud.labels[idx]]),
                                       np.concatenate([cloud.cam_index, cloud.cam_index[idx]]), cloud.used_cams)
                    nb2 = None if nb is None else np.concatenate([nb[:n], np.full((idx.size, nb.shape[1]), -1, nb.dtype)])
                    return fo, stats, nb2
                P.bev_densify_cloud = forced
                try:
                    drawn = _preview_splat_render(clip, 7, chase, far)
                finally:
                    P.bev_densify_cloud = real_bev
                cloud, _ = P.gather(clip, 7, "all", road)
                out, _, _ = forced(clip, 7, cloud, None)
                n = cloud.pts.shape[0]
                new = slice(n, out.pts.shape[0])
                cam_only = render(cloud.pts, cloud.cols, cloud.foot)
                first = render(np.concatenate([out.pts[new], cloud.pts]), np.concatenate([out.cols[new], cloud.cols]),
                               np.concatenate([out.foot[new], cloud.foot]))
                appended = render(out.pts, out.cols, out.foot)
                seen = cam_only.observed
                diff = lambda a, b: seen & np.any(a.rgb != b.rgb, axis=-1)
                app_changed = int(diff(appended, cam_only).sum())
                pre_changed = int(diff(drawn, cam_only).sum())
                assert np.array_equal(drawn.rgb, first.rgb) and np.array_equal(drawn.depth_m, first.depth_m), \
                    ("preview must draw the appended points first", far, mode)
                if mode == "tie":
                    assert app_changed > 0, ("fixture must exercise ties in appended order", far)
                    assert pre_changed == 0, ("an appended point at exactly the camera depth overwrote camera pixels", far,
                                              pre_changed, int(seen.sum()))
                if mode == "nearer":
                    assert pre_changed > 0, ("a strictly nearer appended point must still win", far)
                    assert np.all(drawn.depth_m[diff(drawn, cam_only)] < cam_only.depth_m[diff(drawn, cam_only)])
                print(f"  far={far} {mode}: camera px changed: appended order {app_changed}, preview {pre_changed} (of {int(seen.sum())})")
    finally:
        P.bev_densify_cloud = real_bev
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_depth_tie_preview OK")



# ---------------------------------------------------------------- hypothesis properties

def _scene(draw):
    n_cells = draw(st.integers(0, 120))
    cells = draw(st.lists(st.tuples(st.integers(-12, 12), st.integers(-12, 12)), min_size=n_cells, max_size=n_cells))
    labs = draw(st.lists(st.sampled_from([ASPHALT, GRASS, WALL, CAR, -1]), min_size=len(cells), max_size=len(cells)))
    srcs = draw(st.lists(st.integers(0, 7), min_size=len(cells), max_size=len(cells)))
    zs = draw(st.lists(st.sampled_from([0.0, 0.05, 0.1, 0.2, 0.5, 2.0]), min_size=len(cells), max_size=len(cells)))
    per = draw(st.integers(1, 3))
    seed = draw(st.integers(0, 2 ** 16))
    parts = [cloud_from_cells([cl], per=per, label=lb, src=s, z=z, rgb=(lb % 7 * 30, s * 30, 77), seed=seed + i)
             for i, (cl, lb, s, z) in enumerate(zip(cells, labs, srcs, zs))]
    return cat(*parts) if parts else cloud_from_cells([])


if given is not None:
    scenes = st.composite(lambda draw: _scene(draw))()
    PSET = settings(max_examples=60, deadline=None, derandomize=True, database=None, suppress_health_check=list(HealthCheck))

    @PSET
    @given(scenes, st.integers(0, 2 ** 16))
    def prop_permutation_invariant(cl, seed):
        perm = np.random.default_rng(seed).permutation(cl[0].shape[0])
        a = run(cl)
        b = run(tuple(x[perm] for x in cl))
        assert np.array_equal(a.fill.keys, b.fill.keys) and np.array_equal(a.fill_pts, b.fill_pts)
        assert np.array_equal(a.fill_cols, b.fill_cols) and np.array_equal(a.fill_labels, b.fill_labels)
        assert a.stats == b.stats
        assert np.array_equal(a.foot[perm], b.foot)

    @PSET
    @given(scenes)
    def prop_fill_contract(cl):
        res = run(cl)
        g = res.grid
        occ = set(g.keys.tolist())
        fk = res.fill.keys
        assert len(set(fk.tolist())) == fk.size and not (set(fk.tolist()) & occ), "I4"
        assert res.fill_pts.dtype == np.float64 and res.fill_pts.shape == (fk.size, 3) and np.all(np.isfinite(res.fill_pts))
        assert res.fill_cols.dtype == np.uint8 and res.fill_labels.dtype == np.int32 and res.fill_source.dtype == np.int8
        assert np.all(np.isin(res.fill_labels, list(GROUND))), "I5 ground labels only"
        assert np.all(res.fill.donors >= DZ.FILL_MIN_DONORS), "I7"
        gz = g.z_ground[g.ground]
        if fk.size:
            assert res.fill_pts[:, 2].min() >= gz.min() - 1e-12 and res.fill_pts[:, 2].max() <= gz.max() + 1e-12, "I5 height"
        # independent of the key codec: each fill sits in a cell with >= FILL_MIN_DONORS ground-or-filled neighbours,
        # recomputed from the raw points' floor(x / C), floor(y / C)
        if fk.size:
            okp = g.point_cell >= 0
            gcell = {(int(a), int(b)) for a, b, gg in zip(np.floor(cl[0][okp, 0] / C), np.floor(cl[0][okp, 1] / C),
                                                          g.ground[g.point_cell[okp]]) if gg}
            fcell = {(int(a), int(b)) for a, b in zip(np.floor(res.fill_pts[:, 0] / C), np.floor(res.fill_pts[:, 1] / C))}
            occ_xy = {(int(a), int(b)) for a, b in zip(np.floor(cl[0][okp, 0] / C), np.floor(cl[0][okp, 1] / C))}
            assert len(fcell) == fk.size and not (fcell & occ_xy), "fill xy lands in an empty cell"
            for (a, b) in fcell:
                nb = [(a + dx, b + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
                assert sum((q in gcell) or (q in fcell) for q in nb) >= DZ.FILL_MIN_DONORS, (a, b)
        dyn = g.keys[g.dynamic]
        dx, dy = DZ.decode_keys(dyn)
        near = set(DZ.cell_keys(np.repeat(dx, 9) + np.tile([-1, -1, -1, 0, 0, 0, 1, 1, 1], dx.size),
                                np.repeat(dy, 9) + np.tile([-1, 0, 1] * 3, dy.size)).tolist())
        assert not (set(fk.tolist()) & near), "I6"
        assert np.all(res.foot <= 0.5) and np.all(res.foot > 0), "I2 foot only shrinks"
        nong = (g.point_cell < 0) | ~g.ground[np.maximum(g.point_cell, 0)]
        assert np.all(res.foot[nong] == 0.5), "I2 non-ground foot unchanged"
        assert np.all(g.cam_count <= 8) and np.all(g.cam_count[g.seen] >= 1)
        srcs = cl[3].astype(np.int64)
        for ci in range(g.keys.size):
            pass
        if g.keys.size:
            want = np.zeros(g.keys.size, np.int64)
            for b in range(8):
                has = np.bincount(g.point_cell[srcs == b], minlength=g.keys.size) > 0
                want += has
            assert np.array_equal(g.cam_count, want), "per-cell source-camera count"
            assert np.array_equal(g.n_cam_pts, np.bincount(g.point_cell, minlength=g.keys.size))
        for key in ("agree_all", "agree_ground"):
            a = res.stats[key]
            if a["cells"]:
                assert 0 <= a["color_p50"] <= a["color_p95"] <= 255 and 0 <= a["height_p50"] <= a["height_p95"]

    @PSET
    @given(scenes, scenes)
    def prop_held_out_invariant(cl, other):
        keep = cl[3] != 7
        base = tuple(x[keep] for x in cl)
        ho = (other[0], other[1], other[2], np.full(other[0].shape[0], 7, np.int8))
        a = run(base, held_out_source=7)
        b = run(cat(base, ho), held_out_source=7)
        assert np.array_equal(a.fill_pts, b.fill_pts) and a.stats == b.stats, "I3"
        assert np.array_equal(a.foot, b.foot)

    @PSET
    @given(scenes, st.lists(st.sampled_from([np.nan, np.inf, -np.inf, 1e7, -1e12, 1e300]), min_size=1, max_size=20))
    def prop_nonfinite_is_inert(cl, junk):
        n = len(junk)
        jp = np.stack([np.asarray(junk, np.float64), np.zeros(n), np.zeros(n)], 1)
        jc = (jp, np.zeros((n, 3), np.uint8), np.full(n, ASPHALT, np.int32), np.zeros(n, np.int8))
        a = run(cl)
        b = run(cat(cl, jc))
        assert np.array_equal(a.fill_pts, b.fill_pts) and a.stats == b.stats, "I8"
        assert np.all(b.grid.point_cell[cl[0].shape[0]:] == -1) and np.all(np.isfinite(b.foot))


    def _frames(draw):
        k = draw(st.integers(1, 3))
        return [draw(scenes) for _ in range(k + 1)]  # k past frames + the current one

    frame_sets = st.composite(lambda draw: _frames(draw))()

    def _build_mem(frames, ho=None, perm_seed=None):
        m = DZ.BevMemory()
        for k, f in enumerate(frames[:-1]):
            if perm_seed is not None:
                pm = np.random.default_rng(perm_seed + k).permutation(f[0].shape[0])
                f = tuple(x[pm] for x in f)
            m.ingest(*f, 3.0 * k, dynamic_ids=DYN, held_out_source=ho)
        return m

    def _car_cells(f):
        car = np.isin(f[2], list(DYN)) & np.all(np.isfinite(f[0]), axis=1)
        return {(a + dx, b + dy) for a, b in cells_of(f[0][car]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}

    @PSET
    @given(frame_sets, st.sampled_from([0.0, 2.0, 7.0, 10.0, 10.5, 25.0]))
    def prop_memory_contract(frames, extra):
        """dynamic never drawn / over-cap never drawn / memory before invented fill."""
        mem = _build_mem(frames)
        cur = frames[-1]
        t_now = 3.0 * (len(frames) - 2) + extra
        res = run(cur, memory=mem, t_now=t_now)
        assert not np.isin(res.mem_labels, list(DYN)).any() and not np.isin(mem.query(t_now)[2], list(DYN)).any()
        now_block = _car_cells(cur)
        mc = np.floor(res.mem_pts[:, :2] / C).astype(int)
        for (a, b), age in zip(map(tuple, mc.tolist()), res.mem_age):
            assert (a, b) not in now_block, "never drawn next to a car seen now"
            assert 0.0 <= age <= DZ.MEMORY_FILL_MAX_AGE_S, "never over the cap"
            k = int(round((t_now - age) / 3.0))
            assert abs(t_now - age - 3.0 * k) < 1e-9
            for j in range(k, len(frames) - 1):
                assert (a, b) not in _car_cells(frames[j]), "a car seen at or after the voxel was stored erases it"
        fin = np.all(np.isfinite(cur[0]), axis=1)
        assert not (cells_of(res.mem_pts) & cells_of(cur[0][fin])), "a camera-seen cell is never drawn from memory"
        elig = cells_of(mem.query(t_now)[0])
        assert not (fill_cells(res) & elig), "memory takes precedence over invented fill"
        assert not (fill_cells(res) & cells_of(res.mem_pts))
        assert np.all(np.isin(res.fill_labels, list(GROUND)))

    @PSET
    @given(frame_sets, st.sampled_from([3, 1]), st.integers(0, 2 ** 16), st.sampled_from([0.0, 4.0]))
    def prop_held_out_memory_isolation(frames, ho, seed, extra):
        """Mutating the held-out cam's data in ALL past frames (and now) gives byte-identical output (pillarL=3, main=1)."""
        rng = np.random.default_rng(seed)

        def mutate(f):
            p, c, lab, s = (np.array(x) for x in f)
            m = s == ho
            n = int(m.sum())
            p[m] = np.stack([rng.uniform(-3, 3, n), rng.uniform(-3, 3, n), rng.uniform(-1, 3, n)], 1)
            c[m] = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            lab[m] = rng.choice([ASPHALT, CAR, WALL, -1, GRASS], n)
            en = int(rng.integers(0, 6))
            ep = np.stack([rng.uniform(-3, 3, en), rng.uniform(-3, 3, en), rng.uniform(-1, 3, en)], 1)
            if rng.random() < 0.3:
                ep[::2] = np.nan
            return (np.concatenate([p, ep]), np.concatenate([c, rng.integers(0, 256, (en, 3), dtype=np.uint8)]),
                    np.concatenate([lab, rng.choice([CAR, ASPHALT], en).astype(np.int32)]),
                    np.concatenate([s, np.full(en, ho, np.int8)]))

        frames2 = [mutate(f) for f in frames]
        t_now = 3.0 * (len(frames) - 2) + extra
        outs = []
        for fr in (frames, frames2):
            mem = _build_mem(fr, ho=ho)
            res = run(fr[-1], memory=mem, t_now=t_now, held_out_source=ho)
            q = mem.query(t_now)
            outs.append((mem._pos.tobytes(), mem._rgb.tobytes(), mem._lab.tobytes(), mem._t.tobytes(), mem._ck.tobytes(),
                         mem._iz.tobytes(), q[0].tobytes(), res.fill_pts.tobytes(), res.fill_cols.tobytes(),
                         res.fill_labels.tobytes(), res.fill_foot.tobytes(), res.mem_pts.tobytes(), res.mem_cols.tobytes(),
                         res.mem_labels.tobytes(), res.mem_age.tobytes(), res.mem_foot.tobytes(), repr(res.stats)))
        assert outs[0] == outs[1], "held-out camera data influenced the output"

    @PSET
    @given(frame_sets, st.integers(0, 2 ** 16))
    def prop_memory_deterministic(frames, seed):
        t_now = 3.0 * (len(frames) - 2) + 1.0
        a_mem = _build_mem(frames)
        b_mem = _build_mem(frames, perm_seed=seed)
        cur = frames[-1]
        pm = np.random.default_rng(seed + 99).permutation(cur[0].shape[0])
        a = run(cur, memory=a_mem, t_now=t_now)
        b = run(tuple(x[pm] for x in cur), memory=b_mem, t_now=t_now)
        for nm in ("_pos", "_rgb", "_lab", "_t", "_ck", "_iz"):
            assert getattr(a_mem, nm).tobytes() == getattr(b_mem, nm).tobytes(), nm
        for name in ("mem_pts", "mem_cols", "mem_labels", "mem_age", "mem_foot", "fill_pts", "fill_cols"):
            assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name
        c = run(cur, memory=a_mem, t_now=t_now)
        assert c.mem_pts.tobytes() == a.mem_pts.tobytes() and repr(c.stats) == repr(a.stats), "no state between calls"

    @PSET
    @given(st.sets(st.tuples(st.integers(-6, 6), st.integers(-6, 6)), max_size=30), frame_sets,
           st.sampled_from([0.0, 3.0, 12.0]), st.integers(0, 2 ** 16))
    def prop_splats_never_overdraw_camera_pixels(holes, frames, extra, seed):
        """A pixel the plain render draws keeps its colour with fills + memory unless the new point is strictly nearer."""
        gnd = cloud_from_cells(block(-8, 9, -8, 9, holes), per=3, seed=seed)
        cl = cat(gnd, frames[-1])
        mem = _build_mem(frames)
        t_now = 3.0 * (len(frames) - 2) + extra
        res = run(cl, memory=mem, t_now=t_now, cap_foot=False)
        cam = _render_cam()
        fin = np.all(np.isfinite(cl[0]), axis=1)
        off = F.render_splats(cl[0][fin], cl[1][fin], np.full(int(fin.sum()), 0.5), cam)
        pts = np.concatenate([cl[0][fin], res.fill_pts, res.mem_pts])
        cols = np.concatenate([cl[1][fin], res.fill_cols, res.mem_cols])
        foot = np.concatenate([np.full(int(fin.sum()), 0.5), res.fill_foot, res.mem_foot])
        on = F.render_splats(pts, cols, foot, cam)
        seen = off.observed
        changed = seen & (np.any(on.rgb != off.rgb, axis=-1) | (on.depth_m != off.depth_m))
        assert np.all(on.observed[seen]), "a drawn pixel stays drawn"
        assert np.all(on.depth_m[changed] < off.depth_m[changed]), "only a strictly nearer new point may overdraw"
        assert not np.any(np.any(on.rgb != off.rgb, axis=-1) & (on.depth_m == off.depth_m) & seen)

    @PSET
    @given(st.lists(st.tuples(st.floats(0, 0.19), st.floats(0, 0.19), st.sampled_from([1e16, 1.0, -1e16, 3.0, 2.0, 1e-3, 0.0])),
                    min_size=3, max_size=8), st.integers(0, 2 ** 16))
    def prop_agreement_permutation_invariant(rows, seed):
        pts = np.array(rows, np.float64)
        n = pts.shape[0]
        c = np.zeros((n, 3), np.uint8)
        c[:, 0] = np.arange(n) * 7
        cam = np.zeros(n, np.int8)
        cam[::3] = 1
        res = []
        for pm in (np.arange(n), np.random.default_rng(seed).permutation(n)):
            r = DZ.densify(pts[pm], c[pm], np.full(n, 0.5), np.full(n, ASPHALT, np.int32), cam[pm], ground_ids=GROUND,
                           dynamic_ids=DYN)
            res.append(repr(r.stats))
        assert res[0] == res[1], "agreement stats must not depend on input order (bitwise)"

    @PSET
    @given(st.integers(0, 2 ** 20), st.integers(1, 7), st.sampled_from([None, 1, 2]), st.sampled_from([4_000_000, 5, 15]),
           st.sampled_from([10.0, 2.0]))
    def prop_incremental_ingest_equals_full_lexsort(seed, n_ticks, ho, max_voxels, age):
        """Incremental merge + exact age/capacity eviction == the 62363f0 full-lexsort ingest, byte for byte, over random tick
        sequences (time ties, backwards time, empty ticks, dynamic classes, held-out cam)."""
        rng = np.random.default_rng(seed)
        a = DZ.BevMemory(max_voxels=max_voxels, max_age_s=age)
        b = DZ.BevMemory(max_voxels=max_voxels, max_age_s=age)
        t = 0.0
        for k in range(n_ticks):
            t = max(t + float(rng.choice([0.0, 0.3, 1.0, 4.0, 9.0, -0.5])), 0.0)
            n = int(rng.choice([0, 1, 5, 30]))
            cl = _tick_cloud(rng, n)
            a.ingest(*cl, t, dynamic_ids=DYN, held_out_source=ho)
            _reference_ingest(b, *cl, t, dynamic_ids=DYN, held_out_source=ho)
            assert _state(a) == _state(b), (k, len(a), len(b))
            if a._ck.size > 1:
                assert np.all((a._ck[1:] > a._ck[:-1]) | ((a._ck[1:] == a._ck[:-1]) & (a._iz[1:] > a._iz[:-1]))), "store stays sorted and unique"
        for tq in (t, t + age, t + age + 0.01):
            qa, qb = a.query(tq), b.query(tq)
            assert all(x.tobytes() == y.tobytes() for x, y in zip(qa, qb))
            assert not np.isin(qa[2], list(DYN)).any()



    _tie_fx: dict = {}

    def _tie_fixture(far):
        if far not in _tie_fx:
            import rv_far_preview as P
            import test_rv_far_preview as TP
            tmp = Path(tempfile.mkdtemp(prefix="rv3dtiep_"))
            cdir = TP.build_clip(tmp / "clip")
            clip = P.Clip(cdir, far_at_cap=far)
            clip.bev_densify = True
            P.warm_memory(clip, P.make_enhance(clip, memory=False), 0, 7, "all", P.road_classes(clip.sem))
            _tie_fx[far] = (tmp, clip, P.make_chase(160, 90))
        return _tie_fx[far][1], _tie_fx[far][2]

    @PSET
    @given(seed=st.integers(0, 2**31 - 1), frac=st.floats(0.02, 0.6), delta=st.sampled_from([0.0, 0.0, 0.0, -0.05, -0.01, 0.01, 0.05]),
           far=st.booleans())
    def prop_preview_depth_tie_keeps_camera_pixel(seed, frac, delta, far):
        """L5: with --bev-densify, no camera-drawn pixel may change unless the covering point is strictly nearer. Appended copies of
        random camera points: exact same position (delta 0, tie), nearer or farther along the camera -> point ray."""
        try:
            import cv2  # noqa: F401
        except ImportError:
            return
        import rv_far_preview as P
        clip, chase = _tie_fixture(far)
        real_bev = P.bev_densify_cloud
        cam_pos = np.asarray(chase.pos, dtype=np.float64)
        render = (lambda pts, cols, foot: P.RFD.render_far(pts, cols, foot, chase)) if far else (lambda pts, cols, foot: F.render_splats(pts, cols, foot, chase))

        def forced(clip_, i, cloud, nbr):
            out, stats, nb = real_bev(clip_, i, cloud, nbr)
            n = cloud.pts.shape[0]
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(n, max(1, int(n * frac)), replace=False))
            p = cloud.pts[idx].astype(np.float64)
            if delta != 0.0:
                d = p - cam_pos
                p = p + delta * d / np.linalg.norm(d, axis=1, keepdims=True)
            fo = F.MergedCloud(np.concatenate([cloud.pts, p]), np.concatenate([cloud.cols, 255 - cloud.cols[idx]]),
                               np.concatenate([out.foot[:n], cloud.foot[idx]]), np.concatenate([cloud.labels, cloud.labels[idx]]),
                               np.concatenate([cloud.cam_index, cloud.cam_index[idx]]), cloud.used_cams)
            nb2 = None if nb is None else np.concatenate([nb[:n], np.full((idx.size, nb.shape[1]), -1, nb.dtype)])
            return fo, stats, nb2
        P.bev_densify_cloud = forced
        try:
            drawn = _preview_splat_render(clip, 7, chase, far)
        finally:
            P.bev_densify_cloud = real_bev
        cloud, _ = P.gather(clip, 7, "all", P.road_classes(clip.sem))
        cam_only = render(cloud.pts, cloud.cols, cloud.foot)
        seen = cam_only.observed
        changed = seen & np.any(drawn.rgb != cam_only.rgb, axis=-1)
        if delta >= 0.0:
            assert not changed.any(), ("camera pixel overwritten by a point not strictly nearer", far, delta, int(changed.sum()))
        assert np.all(drawn.depth_m[changed] < cam_only.depth_m[changed]), "overdraw only by strictly nearer depth"

    @PSET
    @given(seed=st.integers(0, 2**31 - 1), n=st.sampled_from([0, 1, 2, 5, 40, 300, 2000]), span=st.sampled_from([1, 3, 12]),
           zl=st.sampled_from([0, 1, 4]))
    def prop_voxel_order_equals_5key_lexsort(seed, n, span, zl):
        """The cheaper ingest order == np.lexsort((y, x, z, iz, ck)) (the c0f7f8b one) on tie-heavy clouds (equal z, equal x/y, -0.0,
        exact duplicates); and ingest of such a cloud equals the reference ingest byte for byte."""
        rng = np.random.default_rng(seed)
        p, c, lab, src = _speed_cloud(rng, n, span, zl, 0.0)
        src = np.where(src < 0, 0, src).astype(np.int8)
        ok = np.all(np.isfinite(p), axis=1) & (np.abs(p[:, 0]) <= DZ.BEV_MAX_ABS_M) & (np.abs(p[:, 1]) <= DZ.BEV_MAX_ABS_M)
        q = p[ok]
        if q.shape[0]:
            ck = DZ.cell_keys(np.floor(q[:, 0] / 0.2).astype(np.int64), np.floor(q[:, 1] / 0.2).astype(np.int64))
            iz = np.clip(np.floor(q[:, 2] / DZ.MEM_Z_BIN_M), -DZ._MEM_IZ_LIM, DZ._MEM_IZ_LIM).astype(np.int64)
            assert np.array_equal(DZ._voxel_point_order(q, iz, ck), np.lexsort((q[:, 1], q[:, 0], q[:, 2], iz, ck)))
        a, b = DZ.BevMemory(), DZ.BevMemory()
        for t in (0.0, 1.0):
            a.ingest(p, c, lab, src, t, dynamic_ids=DYN)
            _reference_ingest(b, p, c, lab, src, t, dynamic_ids=DYN)
            assert _state(a) == _state(b)

    PROPS = [prop_permutation_invariant, prop_fill_contract, prop_held_out_invariant, prop_nonfinite_is_inert,
             prop_memory_contract, prop_held_out_memory_isolation, prop_memory_deterministic,
             prop_splats_never_overdraw_camera_pixels, prop_agreement_permutation_invariant, prop_incremental_ingest_equals_full_lexsort,
             prop_preview_depth_tie_keeps_camera_pixel, prop_voxel_order_equals_5key_lexsort]
else:
    PROPS = []


def _run_props() -> None:
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep)")
        return
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")


CHECKS = [check_tags_and_cam_count, check_small_holes_filled_edges_not_grown, check_wall_not_extended,
          check_dynamic_untouched, check_curb_not_filled, check_foot_cap, check_agreement, check_held_out_never_fused,
          check_fuzz, check_two_cam_ground_plane, check_camera_geometry, check_preview_flag, check_contract_constants,
          check_key_codec, check_in_sorted_and_mode, check_cell_stats_exact, check_fill_rules_exact, check_cap_edge_direction,
          check_agreement_reference, check_memory_input, check_more_guards, check_bevmemory_ingest_api,
          check_memory_fill_basic, check_memory_precedence_and_age, check_memory_dynamic_rule, check_agreement_tie_order,
          check_shared_hole_gain, check_preview_heldout_isolation, check_preview_render_path, check_preview_bev_contract, check_eval_cli, check_memory_exact, check_incremental_matches_reference, check_speedups_byte_identical, check_world_cache_byte_identical, check_cli_bev_memory_flags, check_depth_tie_preview]


def main() -> None:
    only = set(sys.argv[1:])
    for chk in CHECKS:
        if not only or chk.__name__ in only:
            chk()
    if not only or "props" in only:
        _run_props()
    print("test_rv_bev_densify: OK")


if __name__ == "__main__":
    main()
