"""Breaker property / fuzz tests for python/viz/rv_bev_densify.py (gvd/rv-3d-densify).

Invariants I1..I13: scratch/rv3d/prereg_invariants.md. Spec ACs: synthetic 2-cam scene recovers the ground plane; vertical walls
not extended; dynamic cells untouched; flag-off render byte-identical. Hypothesis is a dev-only dep (requirements-dev.txt): the
property block skips visibly without it, every hand-written example check still runs.
"""
from __future__ import annotations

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
    res = run(cat(g, g2, car, wall), memory_pts=np.array([[20.5 * C, 20.5 * C, 0.0]]))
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
        assert "bev" in m_on and m_on["points"] == ref_m["points"] + m_on["bev"]["fill_cells"]
        assert img_on.shape == img.shape and img_on.dtype == np.uint8
    finally:
        P.DZ.densify = real
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_preview_flag OK")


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

    PROPS = [prop_permutation_invariant, prop_fill_contract, prop_held_out_invariant, prop_nonfinite_is_inert]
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
          check_fuzz, check_two_cam_ground_plane, check_camera_geometry, check_preview_flag]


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
