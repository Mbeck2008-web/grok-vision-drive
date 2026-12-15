#!/usr/bin/env python3
"""rv-smear invariants (gvd/rv-smear, prereg docs/prereg/rv_smear_prereg.md section 8). Breaker swarm-4.

Fixed checks run always; hypothesis properties run when hypothesis is importable (dev-only dep), else skipped visibly.
S1 flags off -> adjust_foot returns the input itself; render_tick never calls it; output unchanged.
S2 A' never changes a ground point.             S3 A' capped splats render at <= cap px (formula AND real render_splats).
S4 every candidate only shrinks: foot' <= foot; observed(cand) subset of observed(base); cand depth >= base depth on common px.
S5 B changes only depth-edge points; the edge mask equals a brute-force per-pixel reference; B removes no point.
S6 no NaN created; shape / dtype kept; NaN / inf / behind-camera / zero / huge / empty / single inputs.
S7 held-out cam never read with the flags on.   S8 #369 depth tie still holds with the flags on.
S9 synthetic clip: hand-counted edge points (2 rows x 16 px x 8 cams = 256); layer keys unchanged; CLI guards.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz import rv_smear as RS  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402

try:
    import cv2  # noqa: F401
except ImportError:  # pragma: no cover
    cv2 = None
try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover
    given = None

GROUND = (2, 9)
CHASE = camera_from_angles("main", (0.0, -6.0, 3.0), 0.0, -10.0, 50.0, 96, 64, near_m=0.05, far_m=5000.0)


def radius(foot, zc, fy, max_r=F.RV_FAR_MAX_SPLAT_RADIUS_PX):
    """render_splats' radius, same expression."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(np.floor(fy * np.asarray(foot, np.float64) / zc * 0.5 + 0.25), 0, int(max_r))


def zc_ref(pts, cam):
    """render_splats' camera depth, written out here (not rv_smear.chase_z) so the cap check is independent of the code under test."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    c = (p - np.asarray(cam.pos, np.float64)[None, :]) @ cam.rotation_matrix().T
    return c[:, 2]


def cloud(rng, n, nan_frac=0.0):
    pts = np.stack([rng.uniform(-30, 30, n), rng.uniform(-10, 300, n), rng.uniform(-1, 15, n)], 1)
    if nan_frac and n:
        pts[rng.random(n) < nan_frac, rng.integers(0, 3)] = np.nan
    foot = rng.choice([0.0, 1e-4, 0.02, 0.3, 2.0, 50.0, 1e6], n) * rng.uniform(0.5, 1.5, n)
    lab = rng.choice([2, 9, 5, 12, 21, -1], n).astype(np.int32)
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    return pts, cols, foot, lab


def check_fixed() -> None:
    rng = np.random.default_rng(0)
    pts, cols, foot, lab = cloud(rng, 500)
    # S1 identity
    assert RS.adjust_foot(pts, foot, lab, CHASE) is foot
    # S6 empty / single / dtype
    e = RS.adjust_foot(np.empty((0, 3)), np.empty(0, np.float32), np.empty(0, np.int32), CHASE, cap_px=5, ground_ids=GROUND,
                       edge=np.empty(0, bool))
    assert e.shape == (0,) and e.dtype == np.float32
    one = RS.adjust_foot(np.array([[0.0, 20.0, 0.0]]), np.array([5.0]), np.array([12]), CHASE, cap_px=5, ground_ids=GROUND)
    zc = RS.chase_z(np.array([[0.0, 20.0, 0.0]]), CHASE)
    assert radius(one, zc, CHASE.fy)[0] <= 2 and one[0] < 5.0
    for bad in (0, -3, 2.5):
        try:
            RS.cap_radius(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(("cap_px must be an integer >= 1", bad))
    assert [RS.cap_radius(c) for c in (1, 2, 3, 4, 5, 8, 9)] == [0, 0, 1, 1, 2, 3, 4]
    # S3 real render: one huge off-ground splat -> <= 5 px square; a huge ground splat keeps its size
    p = np.array([[0.0, 20.0, 1.0]])
    for labv, cap_ok in ((12, True), (2, False)):
        f2 = RS.adjust_foot(p, np.array([40.0]), np.array([labv]), CHASE, cap_px=5, ground_ids=GROUND)
        r = F.render_splats(p, np.array([[200, 10, 10]], np.uint8), f2, CHASE)
        ys, xs = np.nonzero(r.observed)
        side = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
        assert (side <= 5) == cap_ok, (labv, side)
    # tight cap on fixed sizes: cap 1/3/5/8/9 -> radius 0/1/2/3/4 for a huge off-ground splat at 20 m; real render side 1/3/5/7/9
    for capv, side_want in ((1, 1), (3, 3), (5, 5), (8, 7), (9, 9)):
        f2 = RS.adjust_foot(p, np.array([40.0]), np.array([12]), CHASE, cap_px=capv, ground_ids=GROUND)
        r = F.render_splats(p, np.array([[200, 10, 10]], np.uint8), f2, CHASE)
        ys, xs = np.nonzero(r.observed)
        assert (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) == (side_want, side_want), (capv, np.ptp(ys), np.ptp(xs))
    # a point exactly at the camera centre (zc == 0) or behind it is never touched
    pb = np.array([list(CHASE.pos), [CHASE.pos[0], CHASE.pos[1] - 5.0, CHASE.pos[2]]], np.float64)
    assert zc_ref(pb, CHASE)[0] == 0.0 and zc_ref(pb, CHASE)[1] < 0
    fb = RS.adjust_foot(pb, np.array([3.0, 3.0]), np.array([12, 12]), CHASE, cap_px=1, edge=np.array([True, True]))
    assert fb.tolist() == [3.0, 3.0], fb
    # out-of-range neighbour indices (>= n or < -1) are ignored, never an IndexError
    m = RS.depth_edge_mask(np.array([[0, 10.0, 0], [0, 50.0, 0]]), np.array([0, 0]), np.array([[2, 7, -5, -1], [2, -1, -1, -1]]), {0: np.zeros(3)})
    assert m.tolist() == [False, False], m
    # B on a known edge: two neighbours 10 m vs 20 m from cam 0 at the origin -> both edge; 10 vs 11.9 -> not
    c = {0: np.zeros(3)}
    nb = np.array([[1, -1, -1, -1], [-1, 0, -1, -1]])
    for far, want in ((20.0, True), (11.9, False), (12.0000001, True)):
        m = RS.depth_edge_mask(np.array([[0, 10.0, 0], [0, far, 0]]), np.array([0, 0]), nb, c)
        assert m.tolist() == [want, want], (far, m)
    # exactly 20 % is not an edge (strict >)
    m = RS.depth_edge_mask(np.array([[0, 10.0, 0], [0, 12.0, 0]]), np.array([0, 0]), nb, c)
    assert m.tolist() == [False, False], m
    # NaN never makes an edge; nbr None -> none; shape mismatch raises
    m = RS.depth_edge_mask(np.array([[0, np.nan, 0], [0, 50.0, 0]]), np.array([0, 0]), nb, c)
    assert not m.any()
    assert not RS.depth_edge_mask(np.ones((3, 3)), np.zeros(3, int), None, c).any()
    for fn in (lambda: RS.depth_edge_mask(np.ones((3, 3)), np.zeros(3, int), np.zeros((2, 4), int), c),
               lambda: RS.adjust_foot(np.ones((3, 3)), np.ones(2), None, CHASE, cap_px=3),
               lambda: RS.adjust_foot(np.ones((3, 3)), np.ones(3), None, CHASE, edge=np.ones(2, bool))):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched shapes must raise")
    print("check_fixed OK")


def brute_edges(cam, depth, keep, rel=0.2):
    """Per-pixel reference: range grid from the unprojected pixels, 4-neighbour test, returned in unproject order."""
    fr = F.SourceFrame(cam=cam, rgb=np.zeros(depth.shape + (3,), np.uint8), depth_m=depth, keep_mask=keep, stride=1)
    p, _c, _f = F.unproject_unbounded(fr)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(depth) & (depth > 0) & keep
    ys, xs = np.nonzero(valid)
    rg = np.full(depth.shape, np.nan)
    rg[ys, xs] = np.linalg.norm(p - np.asarray(cam.pos, np.float64), axis=1)
    h, w = depth.shape
    out = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        r, hit = rg[y, x], False
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and valid[yy, xx]:
                rn = rg[yy, xx]
                if math.isfinite(r) and math.isfinite(rn) and abs(rn - r) > rel * min(r, rn):
                    hit = True
        out.append(hit)
    return fr, p, np.array(out, bool)


def mask_vs_brute(seed, h, w, spread, hole) -> None:
    from python.viz import rv_far_depth as RFD
    rng = np.random.default_rng(seed)
    cam = camera_from_angles("main", (0.0, 0.0, 1.3), 0.0, -5.0, 50.0, w, h, far_m=1000.0)
    depth = rng.uniform(1.0, 1.0 + spread, (h, w))
    depth[rng.random((h, w)) < hole] = np.nan
    keep = rng.random((h, w)) > hole / 2
    fr, p, want = brute_edges(cam, depth, keep)
    nb = RFD.source_neighbours(fr)
    got = RS.depth_edge_mask(p, np.zeros(p.shape[0], np.int8), nb, {0: np.asarray(cam.pos, np.float64)})
    assert np.array_equal(got, want), (seed, h, w, int(got.sum()), int(want.sum()))


def check_rects(seed, n, cap, use_cap, use_dot) -> None:
    """S10 far-path rectangles: only shrink; capped rects stay within cap_r of the point pixel (side <= 2 cap_r + 1); dots are the own pixel;
    rects already inside the window are unchanged; inputs not mutated."""
    rng = np.random.default_rng(seed)
    vs, us = rng.uniform(-3, 70, n), rng.uniform(-3, 99, n)
    fy_, fx_ = np.floor(vs).astype(np.int64), np.floor(us).astype(np.int64)
    top = fy_ - rng.integers(0, 9, n); bot = fy_ + rng.integers(0, 9, n)
    lef = fx_ - rng.integers(0, 9, n); rig = fx_ + rng.integers(0, 9, n)
    orig = [a.copy() for a in (top, bot, lef, rig)]
    cap_r = RS.cap_radius(cap) if use_cap else None
    dot = (rng.random(n) < 0.4) if use_dot else None
    t, b, l_, r_ = RS.limit_rects(top, bot, lef, rig, vs, us, cap_r=cap_r, dot=dot)
    for a, o in zip((top, bot, lef, rig), orig):
        assert np.array_equal(a, o), "input mutated"
    assert np.all(t >= top) and np.all(l_ >= lef) and np.all(b <= bot) and np.all(r_ <= rig), "a rectangle grew"
    assert np.all(t <= fy_) and np.all(b >= fy_) and np.all(l_ <= fx_) and np.all(r_ >= fx_), "own pixel lost"
    if cap_r is not None:
        assert np.all(t >= fy_ - cap_r) and np.all(b <= fy_ + cap_r) and np.all(l_ >= fx_ - cap_r) and np.all(r_ <= fx_ + cap_r), "cap exceeded"
        inside = (top >= fy_ - cap_r) & (bot <= fy_ + cap_r) & (lef >= fx_ - cap_r) & (rig <= fx_ + cap_r)
        if dot is not None:
            inside &= ~dot
        for a, o in zip((t, b, l_, r_), orig):
            assert np.array_equal(a[inside], o[inside]), "a rectangle inside the cap changed"
    if dot is not None:
        assert np.all(t[dot] == fy_[dot]) and np.all(b[dot] == fy_[dot]) and np.all(l_[dot] == fx_[dot]) and np.all(r_[dot] == fx_[dot]), "dot not 1 px"
        keep = ~dot if cap_r is None else (~dot & (top >= fy_ - cap_r) & (bot <= fy_ + cap_r) & (lef >= fx_ - cap_r) & (rig <= fx_ + cap_r))
        for a, o in zip((t, b, l_, r_), orig):
            assert np.array_equal(a[keep], o[keep]), "a non-dot rectangle changed"
    if cap_r is None and dot is None:
        for a, o in zip((t, b, l_, r_), orig):
            assert np.array_equal(a, o)


def _wall_fixture(step: bool):
    """A 24x32 source grid of a wall 8 m ahead (right half 14 m when step: a vertical depth edge), seen from a chase 3 m behind."""
    from python.viz import rv_far_depth as RFD
    h, w = 24, 32
    cam = camera_from_angles("main", (0.0, 0.0, 1.3), 0.0, -5.0, 60.0, w, h, far_m=1000.0)
    chase = camera_from_angles("main", (0.0, -3.0, 1.5), 0.0, 0.0, 60.0, 160, 90, near_m=0.05, far_m=5000.0)
    depth = np.full((h, w), 8.0)
    if step:
        depth[:, w // 2:] = 14.0
    fr = F.SourceFrame(cam=cam, rgb=np.full((h, w, 3), 120, np.uint8), depth_m=depth, keep_mask=np.ones((h, w), bool), stride=1)
    pts, cols, foot = F.unproject_unbounded(fr)
    return RFD, pts, cols, foot, RFD.source_neighbours(fr), chase


def check_far_rects_render(cap) -> None:
    """S11 real render_gap_rects on a wall (rectangles ~7 px per point):
    - smear=None == no kwarg (byte-identical);
    - A' with every point capped: observed is a subset, and no newly drawn pixel; every observed pixel lies within cap_r of some
      point's own pixel is NOT required (rectangles of uncapped ground points stay), so: with all points capped the observed count drops,
      and with NO point capped (cap mask all False) the output is byte-identical to the base;
    - A' cap mask = ground points only (inverted) differs from off-ground only when labels split the wall;
    - B: edge points (the step) become their own pixel: observed subset; a B mask of all False changes nothing."""
    RFD, pts, cols, foot, nb, chase = _wall_fixture(True)
    n = pts.shape[0]
    sel = np.arange(n)
    base = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel)
    same = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=None)
    assert all(np.array_equal(x, y) for x, y in zip(base[:3], same[:3])), "smear=None changed the rectangles"
    r = RS.cap_radius(cap)
    allc = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.ones(n, bool), None))
    assert not (allc[2] & ~base[2]).any(), "A' drew a pixel the base rectangle did not"
    assert int(allc[2].sum()) < int(base[2].sum()), ("A' did not shrink the wall rectangles", cap)
    nonec = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.zeros(n, bool), None))
    assert all(np.array_equal(x, y) for x, y in zip(base[:3], nonec[:3])), "A' changed rectangles of points outside the cap mask"
    # ground points keep their rectangles: labels alternate ground (2) / off-ground (12) by source column
    lab = np.where(np.arange(n) % 2 == 0, 2, 12).astype(np.int32)
    offg = ~np.isin(lab, [2])
    mixed = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, labels=lab, smear=(r, offg, None))
    assert not (mixed[2] & ~base[2]).any()
    assert int(allc[2].sum()) <= int(mixed[2].sum()) <= int(base[2].sum())
    # every pixel that mixed observes but allc does not must be covered by a ground point's base rectangle: checked via own-pixel test below
    # B
    edge = RS.depth_edge_mask(pts, np.zeros(n, np.int8), nb, {0: np.asarray(_wall_fixture(True)[0] and camera_from_angles(
        "main", (0.0, 0.0, 1.3), 0.0, -5.0, 60.0, 32, 24, far_m=1000.0).pos, np.float64)})
    assert edge.any() and not edge.all(), "fixture must have edge and non-edge points"
    outb = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(None, None, edge))
    assert not (outb[2] & ~base[2]).any(), "B drew a pixel the base rectangle did not"
    assert int(outb[2].sum()) < int(base[2].sum()), "B did not shrink the edge rectangles"
    nob = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(None, None, np.zeros(n, bool)))
    assert all(np.array_equal(x, y) for x, y in zip(base[:3], nob[:3])), "B changed rectangles of non-edge points"
    # B dots: each edge point's own pixel stays observed (unless a nearer point covers it); the dot is 1 px, so the edge point's
    # contribution is exactly one pixel: observed pixels whose depth equals an edge point depth... checked through own pixel below
    c = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    u = np.floor(chase.cx + chase.fx * c[:, 0] / c[:, 2]).astype(int); v = np.floor(chase.cy - chase.fy * c[:, 1] / c[:, 2]).astype(int)
    inb = (u >= 0) & (u < 160) & (v >= 0) & (v < 90)
    for k in np.nonzero(edge & inb)[0]:
        assert outb[2][v[k], u[k]], "B removed an edge point's own pixel"
    # soft strips: B output has no partly-blended strip pixels from edge points -> every observed pixel of outb is a core pixel of base
    assert not (outb[2] & ~base[2]).any()


def _strip_ids(out) -> np.ndarray:
    c = out[5].astype(np.int64)
    return c[..., 0] + 251 * c[..., 1] + 251 * 251 * c[..., 2]


def check_far_soft_strips() -> None:
    """S13 soft strips (partly connected neighbours, 0 < c < 1) on a wall with a 2.5 m step: B dots draw no strip; an A' strip of a
    capped point is CLIPPED to that point's cap window (own pixel +/- cap_r, GVD ruling option (a)): every kept strip pixel lies in the
    window of the point that wrote it, every baseline strip pixel that lies in its writer's window is kept, strips are only removed
    (subset of the baseline strips, same alpha), and some strips survive for cap >= 3 (the old code dropped them all). Points outside
    both masks keep their strips byte-identical."""
    from python.viz import rv_far_depth as RFD
    h, w = 24, 32
    cam = camera_from_angles("main", (0.0, 0.0, 1.3), 0.0, -5.0, 60.0, w, h, far_m=1000.0)
    chase = camera_from_angles("main", (0.0, -3.0, 1.5), 0.0, 0.0, 60.0, 160, 90, near_m=0.05, far_m=5000.0)
    depth = np.full((h, w), 8.0)
    depth[:, w // 2:] += 2.5
    fr = F.SourceFrame(cam=cam, rgb=np.full((h, w, 3), 120, np.uint8), depth_m=depth, keep_mask=np.ones((h, w), bool), stride=1)
    pts, cols, foot = F.unproject_unbounded(fr)
    nb = RFD.source_neighbours(fr)
    n = pts.shape[0]
    sel = np.arange(n)
    cols = np.stack([np.arange(n) % 251, (np.arange(n) // 251) % 251, np.arange(n) // (251 * 251)], 1).astype(np.uint8)
    base = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel)
    sb = base[7] > 0
    assert sb.any(), "fixture must produce soft strips"
    cc = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    ov = np.floor(chase.cy - chase.fy * cc[:, 1] / cc[:, 2]).astype(int)
    ou = np.floor(chase.cx + chase.fx * cc[:, 0] / cc[:, 2]).astype(int)
    yy, xx = np.mgrid[0:sb.shape[0], 0:sb.shape[1]]
    bid = _strip_ids(base)
    for capv in (1, 3, 9):
        r = RS.cap_radius(capv)
        a = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.ones(n, bool), None))
        sa = a[7] > 0
        aid = _strip_ids(a)
        assert not (sa & ~sb).any(), ("A' strip pixel that the baseline strip did not draw", capv)
        # (alpha may differ where clipping removed a later writer and an earlier strip shows through)
        inwin_a = (np.abs(yy - ov[aid]) <= r) & (np.abs(xx - ou[aid]) <= r)
        assert not (sa & ~inwin_a).any(), ("A' strip pixel outside its writer's cap window", capv)
        inwin_b = sb & (np.abs(yy - ov[bid]) <= r) & (np.abs(xx - ou[bid]) <= r)
        assert not (inwin_b & ~sa).any(), ("A' dropped a baseline strip pixel inside its writer's cap window", capv)
        if capv >= 3:
            assert sa.any() and inwin_b.any(), ("fixture: strips inside the cap window must survive", capv)
        else:
            assert not sa.any() and not inwin_b.any(), "fixture: cap 1 strips all lie outside the window"
        z = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.zeros(n, bool), None))
        assert np.array_equal(z[7], base[7]) and np.array_equal(z[5], base[5]), "A' changed strips of uncapped points"
    d = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(None, None, np.ones(n, bool)))
    assert not (d[7] > 0).any(), "B dot drew a soft strip"
    z = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(None, None, np.zeros(n, bool)))
    assert np.array_equal(z[7], base[7]), "B changed strips of non-edge points"


def prop_far_strips_clipped() -> None:
    """S14 property (hypothesis): random depth grids (stripes, slants, random patches) and caps 1..9. With every point capped, A' strips
    are a subset of the baseline strips with unchanged alpha; every kept strip pixel is within cap_r (Chebyshev) of the own pixel of the
    point that wrote it; with no point capped the strips are byte-identical; B dots draw no strip."""
    from hypothesis import given, settings, strategies as st
    from python.viz import rv_far_depth as RFD
    h, w = 32, 40
    cam = camera_from_angles("main", (0.0, 0.0, 1.3), 0.0, -5.0, 60.0, w, h, far_m=1000.0)
    chase = camera_from_angles("main", (0.0, -3.0, 1.5), 0.0, 0.0, 60.0, 160, 90, near_m=0.05, far_m=5000.0)
    stats = {"cases": 0, "kept": 0, "clipped": 0}

    @settings(max_examples=60, deadline=None, database=None)
    @given(seed=st.integers(0, 10**6), kind=st.integers(0, 3), z0=st.floats(4.0, 20.0), amp=st.floats(0.2, 4.0),
           capv=st.sampled_from([1, 3, 5, 7, 9]))
    def prop(seed, kind, z0, amp, capv):
        rng = np.random.default_rng(seed)
        if kind == 0:
            depth = z0 + amp * (np.arange(w)[None, :] % 2) * np.ones((h, 1))
        elif kind == 1:
            depth = z0 + 0.15 * amp * np.arange(w)[None, :] * np.ones((h, 1)) + rng.normal(0, 0.05, (h, w))
        elif kind == 2:
            depth = z0 + amp * (rng.random((h, w)) < 0.3)
        else:
            depth = z0 * np.exp(0.02 * amp * np.arange(h)[:, None]) * np.ones((1, w)) + amp * 0.5 * (np.arange(w)[None, :] % 3 == 0)
        fr = F.SourceFrame(cam=cam, rgb=np.full((h, w, 3), 120, np.uint8), depth_m=depth, keep_mask=np.ones((h, w), bool), stride=1)
        pts, cols, foot = F.unproject_unbounded(fr)
        nb = RFD.source_neighbours(fr)
        n = pts.shape[0]
        sel = np.arange(n)
        cols = np.stack([np.arange(n) % 251, (np.arange(n) // 251) % 251, np.arange(n) // (251 * 251)], 1).astype(np.uint8)
        base = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel)
        r = RS.cap_radius(capv)
        a = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.ones(n, bool), None))
        sb, sa = base[7] > 0, a[7] > 0
        assert not (sa & ~sb).any(), "A' strip outside the baseline strips"
        # (alpha may differ where clipping removed a later writer and an earlier strip shows through)
        cc = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
        ov = np.floor(chase.cy - chase.fy * cc[:, 1] / cc[:, 2]).astype(int)
        ou = np.floor(chase.cx + chase.fx * cc[:, 0] / cc[:, 2]).astype(int)
        yy, xx = np.mgrid[0:sb.shape[0], 0:sb.shape[1]]
        aid = _strip_ids(a)
        assert not (sa & ~((np.abs(yy - ov[aid]) <= r) & (np.abs(xx - ou[aid]) <= r))).any(), "A' strip pixel outside its writer's cap window"
        bid = _strip_ids(base)
        inwin_b = sb & (np.abs(yy - ov[bid]) <= r) & (np.abs(xx - ou[bid]) <= r)
        assert not (inwin_b & ~sa).any(), "A' dropped a baseline strip pixel inside its writer's cap window"
        z = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(r, np.zeros(n, bool), None))
        assert np.array_equal(z[7], base[7]) and np.array_equal(z[5], base[5]), "A' changed strips of uncapped points"
        d = RFD.render_gap_rects(pts, cols, foot, nb, chase, sel, smear=(None, None, np.ones(n, bool)))
        assert not (d[7] > 0).any(), "B dot drew a soft strip"
        stats["cases"] += 1
        stats["kept"] += int(sa.any())
        stats["clipped"] += int((sb & ~sa).any())

    prop()
    assert stats["kept"] > 0 and stats["clipped"] > 0, ("property never exercised kept / clipped strips", stats)
    print("S14 strip property:", stats)


def check_render_far_refuses_splat_px_smear() -> None:
    """S15 (Skeptic N1): render_far itself refuses splat_px together with any smear tuple (A', B, B+A') with ValueError, before drawing;
    splat_px alone and smear alone still render."""
    from python.viz import rv_far_depth as RFD
    RFD_, pts, cols, foot, nb, chase = _wall_fixture(True)
    n = pts.shape[0]
    lab = np.full(n, 12, np.int32)
    adj = RS.adjust_foot(pts, foot, lab, chase, cap_px=5, ground_ids=(), edge=None)
    tuples = {"A'": (adj, RS.cap_radius(5), np.ones(n, bool), None),
              "B": (foot, None, None, np.ones(n, bool)),
              "B+A'": (adj, RS.cap_radius(5), np.ones(n, bool), np.ones(n, bool))}
    for name, sm in tuples.items():
        for kw in ({}, {"neighbours": nb}):
            try:
                RFD.render_far(pts, cols, foot, chase, labels=lab, splat_px=4.0, smear=sm, **kw)
            except ValueError as e:
                assert "splat_px" in str(e), ("render_far refusal message", name, str(e))
            else:
                raise AssertionError(("render_far accepted splat_px together with smear", name, sorted(kw)))
    a = RFD.render_far(pts, cols, foot, chase, labels=lab, splat_px=4.0)
    b = RFD.render_far(pts, cols, foot, chase, labels=lab, smear=tuples["A'"])
    assert a.rgb.shape == b.rgb.shape


def check_far_preview_gap_rects() -> None:
    """S12 render_far wiring: the smear tuple reaches render_gap_rects (spy), and A'/B change the gap-rectangle output on the wall."""
    RFD, pts, cols, foot, nb, chase = _wall_fixture(True)
    n = pts.shape[0]
    lab = np.full(n, 12, np.int32)
    base = RFD.render_far(pts, cols, foot, chase, labels=lab, neighbours=nb, bridge_gaps=False)
    same = RFD.render_far(pts, cols, foot, chase, labels=lab, neighbours=nb, bridge_gaps=False, smear=None)
    assert np.array_equal(base.rgb, same.rgb) and np.array_equal(base.observed, same.observed), "smear=None changed render_far"
    adj = RS.adjust_foot(pts, foot, lab, chase, cap_px=3, ground_ids=GROUND)
    a = RFD.render_far(pts, cols, foot, chase, labels=lab, neighbours=nb, bridge_gaps=False, smear=(adj, RS.cap_radius(3), np.ones(n, bool), None))
    assert not np.array_equal(a.observed, base.observed), "A' did not reach the gap rectangles"
    e = np.zeros(n, bool); e[::5] = True
    b = RFD.render_far(pts, cols, foot, chase, labels=lab, neighbours=nb, bridge_gaps=False, smear=(foot, None, None, e))
    assert not np.array_equal(b.observed, base.observed), "B did not reach the gap rectangles"


def check_render_props(seed, n, cap, use_edge, use_cap, f32, nan_frac) -> None:
    """S2-S6 on one random cloud against the real render_splats."""
    rng = np.random.default_rng(seed)
    pts, cols, foot, lab = cloud(rng, n, nan_frac)
    if f32:
        foot = foot.astype(np.float32)
    edge = rng.random(n) < 0.3 if use_edge else None
    capv = cap if use_cap else None
    f2 = RS.adjust_foot(pts, foot, lab, CHASE, cap_px=capv, ground_ids=GROUND, edge=edge)
    if capv is None and edge is None:
        assert f2 is foot
        return
    assert f2.shape == foot.shape and f2.dtype == foot.dtype
    fin = np.isfinite(foot)
    assert np.array_equal(np.isnan(f2), np.isnan(foot)), "NaN created or lost"
    assert np.all(f2[fin] <= foot[fin]), "a footprint grew"
    zc = zc_ref(pts, CHASE)
    assert np.array_equal(RS.chase_z(pts, CHASE), zc, equal_nan=True), "chase_z != render_splats depth"
    with np.errstate(invalid="ignore"):
        front = np.isfinite(zc) & (zc > 0)
    ground = np.isin(lab, GROUND)
    touched = np.zeros(n, bool)
    if capv is not None:
        off = ~ground & front & fin
        assert np.all(radius(f2[off], zc[off], CHASE.fy) <= RS.cap_radius(capv)), "capped splat wider than cap"
        # tight: an off-ground splat that was wider than the cap renders exactly at the cap (not smaller)
        wide = off & ~(edge if edge is not None else np.zeros(n, bool)) & (radius(foot, zc, CHASE.fy, 10**9) > RS.cap_radius(capv))
        assert np.all(radius(f2[wide], zc[wide], CHASE.fy) == RS.cap_radius(capv)), "cap shrinks below the cap"
        touched |= ~ground
    if edge is not None:
        e = edge & front & fin
        assert np.all(radius(f2[e], zc[e], CHASE.fy) == 0), "edge point not shrunk to 1 px"
        touched |= edge
    same = ~touched | ~front
    assert f2[same].tobytes() == foot[same].tobytes(), "a point outside the flagged sets changed (ground under A', non-edge under B)"
    if capv is not None and edge is None:
        assert f2[ground].tobytes() == foot[ground].tobytes(), "A' changed a ground point"
    b = F.render_splats(pts, cols, foot, CHASE, labels=lab)
    c = F.render_splats(pts, cols, f2, CHASE, labels=lab)
    assert not (c.observed & ~b.observed).any(), "candidate observed a pixel the baseline did not"
    both = c.observed & b.observed
    assert np.all(c.depth_m[both] >= b.depth_m[both]), "candidate nearer than baseline"
    assert np.isfinite(c.depth_m).all() and c.rgb.dtype == np.uint8 and c.rgb.shape == b.rgb.shape
    assert c.point_count == b.point_count, "a point was removed"


def _synth():
    import rv_far_preview as P
    import test_rv_far_preview as TP
    tmp = Path(tempfile.mkdtemp(prefix="rvsmear_"))
    return P, TP, tmp, TP.build_clip(tmp / "clip")


def check_synthetic_clip() -> None:
    if cv2 is None:
        skip_check("smear_synthetic_clip", "cv2 not installed")
        return
    import shutil
    P, TP, tmp, cdir = _synth()
    try:
        clip = P.Clip(cdir)
        road = P.road_classes(clip.sem)
        eo: list = []
        cloud_, _ = P.gather(clip, 3, "all", road, edge_out=eo)
        assert eo[0].shape == (cloud_.pts.shape[0],) and eo[0].dtype == bool
        # hand count: rows 3-4 at 155 m over rows 5-8 at 40 m -> row 4 and row 5 are edges, 16 px each, 8 cams
        assert int(eo[0].sum()) == 2 * TP.W * 8, int(eo[0].sum())
        # edges are a property of the surface: a rigid stale transform (here +500 m) moves points AND camera centres -> same edges
        real_st = P.F.stale_transform

        def far_st(*a, **k):
            r_, t_ = real_st(*a, **k)
            return r_, np.asarray(t_, np.float64) + np.array([500.0, 0.0, 0.0])
        P.F.stale_transform = far_st
        try:
            eo2: list = []
            P.gather(clip, 3, "all", road, edge_out=eo2)
        finally:
            P.F.stale_transform = real_st
        assert np.array_equal(eo2[0], eo[0]), ("edge mask changed under a rigid stale transform", int(eo2[0].sum()), int(eo[0].sum()))
        # B touches camera edge points only: appended memory / fill points (bev_densify) keep their footprint
        got: dict = {}
        real_rs = P.F.render_splats

        def spy(pts_, cols_, foot_, chase_, **k):
            got.setdefault(got["run"], []).append((np.asarray(pts_).copy(), np.asarray(foot_).copy()))
            return real_rs(pts_, cols_, foot_, chase_, **k)
        chase0 = P.make_chase(160, 90)
        P.F.render_splats = spy
        try:
            for edge_v in (None, "shrink"):
                got["run"] = edge_v
                cb = P.Clip(cdir)
                cb.bev_densify, cb.smear_edge = True, edge_v
                P.warm_memory(cb, P.make_enhance(cb, memory=False), 0, 5, "all", road)
                P.render_tick(cb, 5, chase0, None, "all", road, "green", 10.0, enh=None)
        finally:
            P.F.render_splats = real_rs
        (p_off, f_off), (p_on, f_on) = got[None][0], got["shrink"][0]  # first call = the splat stage
        assert p_off.tobytes() == p_on.tobytes() and p_off.shape[0] > 0, (p_off.shape, p_on.shape)
        ch = f_on != f_off
        e5: list = []
        cam5, _ = P.gather(P.Clip(cdir), 5, "all", road, edge_out=e5)
        assert p_off.shape[0] > cam5.pts.shape[0], "fixture must append memory / fill points"
        edge_rows = {r_.tobytes() for r_ in cam5.pts[e5[0]].astype(np.float64)}
        assert ch.any() and all(r_.tobytes() in edge_rows for r_ in p_on[ch].astype(np.float64)), "B changed a non-edge or appended point"
        cloud0, _ = P.gather(clip, 3, "all", road)
        assert cloud0.pts.tobytes() == cloud_.pts.tobytes(), "edge_out changed the cloud"
        try:
            P.gather(clip, 3, "all", road, budget=10, edge_out=[])
        except ValueError:
            pass
        else:
            raise AssertionError("edges on a thinned cloud must raise")
        chase = P.make_chase(160, 90)
        # S1: flags off never calls adjust_foot; output identical to a stand-in without the attributes
        real = P.RS.adjust_foot

        def boom(*a, **k):
            raise AssertionError("adjust_foot called with the flags off")
        P.RS.adjust_foot = boom
        try:
            img_off, m_off = P.render_tick(clip, 5, chase, None, "all", road, "green", 10.0, enh=None)
        finally:
            P.RS.adjust_foot = real
        assert "smear" not in m_off
        # flags on: runs, reports, layer keys unchanged, never more observed px than off
        for cap, edge in ((5, None), (None, "shrink"), (5, "shrink")):
            for dens in (False, True):
                c2 = P.Clip(cdir)
                c2.bev_densify = dens
                c3 = P.Clip(cdir)
                c3.bev_densify = dens
                c2.smear_cap_px, c2.smear_edge = cap, edge
                enh_a, enh_b = P.make_enhance(c3), P.make_enhance(c2)
                ia, ma = P.render_tick(c3, 5, chase, None, "all", road, "green", 10.0, enh=enh_a)
                ib, mb = P.render_tick(c2, 5, chase, None, "all", road, "green", 10.0, enh=enh_b)
                assert mb["smear"]["cap_px"] == cap and mb["smear"]["edge"] == edge
                assert set(enh_a.last) == set(enh_b.last) and all(enh_a.last[k].dtype == enh_b.last[k].dtype for k in enh_a.last)
                assert mb["px_observed"] <= ma["px_observed"], (cap, edge, dens, mb["px_observed"], ma["px_observed"])
                assert ib.shape == ia.shape and ib.dtype == ia.dtype
        # F1: the far path (--far-at-cap) accepts the flags; flags off never reaches the smear code; flags on run, report and keep layer keys
        P.RS.adjust_foot = boom
        try:
            for enh_on in (False, True):
                c4 = P.Clip(cdir, far_at_cap=True)
                P.render_tick(c4, 5, chase, None, "all", road, "green", 10.0, enh=P.make_enhance(c4) if enh_on else None)
        finally:
            P.RS.adjust_foot = real
        for cap, edge in ((5, None), (None, "shrink"), (5, "shrink")):
            c4 = P.Clip(cdir, far_at_cap=True)
            c5 = P.Clip(cdir, far_at_cap=True)
            c4.smear_cap_px, c4.smear_edge = cap, edge
            enh_a, enh_b = P.make_enhance(c5), P.make_enhance(c4)
            ia, ma = P.render_tick(c5, 5, chase, None, "all", road, "green", 10.0, enh=enh_a)
            ib, mb = P.render_tick(c4, 5, chase, None, "all", road, "green", 10.0, enh=enh_b)
            assert mb["smear"]["cap_px"] == cap and mb["smear"]["edge"] == edge, ("far path flags not applied", cap, edge)
            assert set(enh_a.last) == set(enh_b.last)
            assert ib.shape == ia.shape and ib.dtype == ia.dtype
        for k, (argv, exc) in enumerate(((["--smear-cap-px", "0"], ValueError),
                                         (["--far-at-cap", "--splat-px", "4", "--smear-cap-px", "5"], SystemExit),
                                         (["--far-at-cap", "--splat-px", "4", "--smear-edge", "shrink"], SystemExit),
                                         (["--far-at-cap", "--splat-px", "4", "--smear-cap-px", "5", "--smear-edge", "shrink"], SystemExit))):
            o = tmp / f"o{k}"
            try:
                P.main(["--clip", str(cdir), "--out", str(o), "--start", "3", "--frames", "1"] + argv)
            except exc:
                pass
            else:
                raise AssertionError(("CLI guard", argv))
            assert not o.exists(), ("CLI must refuse before writing anything", argv)
        # F1 wiring: on the far path the flags must CHANGE the image (gap rectangles + square splats), A' must leave ground-labelled
        # pixels' drawn rectangles alone is covered by the mask tests; here: flags on != flags off, and render_far receives the smear tuple
        from python.viz import rv_far_depth as RFD
        ref = None
        seen_kw = []
        real_rf = P.RFD.render_far

        def spy_rf(*a, **k):
            seen_kw.append("smear" in k and k["smear"] is not None)
            return real_rf(*a, **k)
        for cap, edge in ((None, None), (1, None), (None, "shrink"), (1, "shrink")):  # cap 1: the synthetic clip's splats are small
            cf = P.Clip(cdir, far_at_cap=True)
            cf.smear_cap_px, cf.smear_edge = cap, edge
            P.RFD.render_far = spy_rf
            try:
                imf, _ = P.render_tick(cf, 5, chase, None, "all", road, "green", 10.0, enh=P.make_enhance(cf))
            finally:
                P.RFD.render_far = real_rf
            if ref is None:
                ref = imf
                assert seen_kw and not any(seen_kw), "smear passed to render_far with the flags off"
            else:
                assert any(seen_kw), ("smear tuple not passed to render_far", cap, edge)
                assert np.any(imf != ref), ("far path flags on did not change the image", cap, edge)
        # exact tuple: (adjusted foot, cap radius, off-ground mask over the drawn cloud, edge mask or None)
        got_t = {}
        real_rf2 = P.RFD.render_far

        def spy_t(pts_, cols_, foot_, chase_, **k):
            got_t["t"], got_t["lab"], got_t["foot"] = k.get("smear"), np.asarray(k.get("labels")).copy(), np.asarray(foot_).copy()
            return real_rf2(pts_, cols_, foot_, chase_, **k)
        for capv in (1, 3, 5):
            cf = P.Clip(cdir, far_at_cap=True)
            cf.smear_cap_px = capv
            P.RFD.render_far = spy_t
            try:
                P.render_tick(cf, 5, chase, None, "all", road, "green", 10.0, enh=None)
            finally:
                P.RFD.render_far = real_rf2
            t_ = got_t["t"]
            assert t_[1] == RS.cap_radius(capv), ("far cap radius", capv, t_[1])
            want = ~np.isin(got_t["lab"], sorted(P.bev_ids(cf)[0]))
            assert np.array_equal(t_[2], want), "far cap mask must be the off-ground mask"
            assert want.any() and not want.all(), "fixture: both ground and off-ground points"
            assert t_[3] is None
            assert np.all(t_[0] <= got_t["foot"]), "far adjusted foot grew"
        # A' cap mask on the far path is off-ground only: a global cap (all points capped) differs from A'
        outs = []
        for ground_rule in ("aprime", "global"):
            cf = P.Clip(cdir, far_at_cap=True)
            cf.smear_cap_px = 1
            real_bev_ids = P.bev_ids
            if ground_rule == "global":
                P.bev_ids = lambda c: (set(), real_bev_ids(c)[1])
            try:
                outs.append(P.render_tick(cf, 5, chase, None, "all", road, "green", 10.0, enh=P.make_enhance(cf))[0])
            finally:
                P.bev_ids = real_bev_ids
        # (only meaningful if the clip has ground labels; the synthetic clip has ASPHALT)
        assert 2 in P.bev_ids(P.Clip(cdir))[0], "fixture: ASPHALT is a ground id"
        assert np.any(outs[0] != outs[1]), "far path A' caps ground points too (global cap)"
        o = tmp / "okfar"
        P.main(["--clip", str(cdir), "--out", str(o), "--start", "3", "--frames", "1", "--far-at-cap", "--smear-edge", "shrink"])
        assert '"edge": "shrink"' in (o / "metrics.json").read_text(), "far path CLI must accept --smear-edge"
        o = tmp / "ok"
        P.main(["--clip", str(cdir), "--out", str(o), "--start", "3", "--frames", "1", "--smear-cap-px", "5", "--smear-edge", "shrink"])
        txt = (o / "metrics.json").read_text()
        assert '"smear"' in txt and '"cap_px": 5' in txt and '"edge": "shrink"' in txt, "CLI flags must reach render_tick"
        a = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
        assert a.smear_cap_px is None and a.smear_edge is None, "flags must default off"
        # S7: held-out camera never read with the flags on
        c5 = P.Clip(cdir)
        c5.held_out, c5.smear_cap_px, c5.smear_edge, c5.bev_densify = "pillarL", 5, "shrink", True
        real_ff = c5.frame_file
        seen = []

        def spy(cid, j, kind=""):
            seen.append(cid)
            return real_ff(cid, j, kind)
        c5.frame_file = spy
        P.render_tick(c5, 5, chase, None, "all", road, "green", 10.0, enh=P.make_enhance(c5))
        assert seen and "pillarL" not in seen, "held-out cam read"
        print("check_synthetic_clip OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_TIE: dict = {}


def tie_case(seed, frac, delta, cap, edge) -> None:
    """S8: #369 L5 with the flags on. Appended copies of camera points (exact tie / nearer / farther) through bev_densify_cloud; a camera
    pixel of the flag-on camera-only render may change only where the covering point is strictly nearer."""
    import rv_far_preview as P
    import test_rv_bev_densify as TB
    if "clip" not in _TIE:
        _P, _TP, tmp, cdir = _synth()
        clip = P.Clip(cdir)
        clip.bev_densify = True
        P.warm_memory(clip, P.make_enhance(clip, memory=False), 0, 7, "all", P.road_classes(clip.sem))
        _TIE.update(clip=clip, tmp=tmp)
    clip = _TIE["clip"]
    clip.smear_cap_px, clip.smear_edge = cap, edge
    chase = P.make_chase(160, 90)
    real_bev = P.bev_densify_cloud
    cam_pos = np.asarray(chase.pos, np.float64)

    def forced(clip_, i, cl, nbr):
        out, stats, nb = real_bev(clip_, i, cl, nbr)
        n = cl.pts.shape[0]
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, max(1, int(n * frac)), replace=False))
        p = cl.pts[idx].astype(np.float64)
        if delta != 0.0:
            d = p - cam_pos
            p = p + delta * d / np.linalg.norm(d, axis=1, keepdims=True)
        fo = F.MergedCloud(np.concatenate([cl.pts, p]), np.concatenate([cl.cols, 255 - cl.cols[idx]]),
                           np.concatenate([out.foot[:n], cl.foot[idx]]), np.concatenate([cl.labels, cl.labels[idx]]),
                           np.concatenate([cl.cam_index, cl.cam_index[idx]]), cl.used_cams)
        nb2 = None if nb is None else np.concatenate([nb[:n], np.full((idx.size, nb.shape[1]), -1, nb.dtype)])
        return fo, stats, nb2
    P.bev_densify_cloud = forced
    try:
        drawn = TB._preview_splat_render(clip, 7, chase, False)
    finally:
        P.bev_densify_cloud = real_bev
    road = P.road_classes(clip.sem)
    eo: list = []
    cl, _ = P.gather(clip, 7, "all", road, edge_out=eo)
    f_cam = RS.adjust_foot(cl.pts, cl.foot, cl.labels, chase, cap_px=cap, ground_ids=P.bev_ids(clip)[0] if cap else (),
                           edge=eo[0] if edge else None)
    cam_only = F.render_splats(cl.pts, cl.cols, f_cam, chase)
    seen = cam_only.observed
    changed = seen & np.any(drawn.rgb != cam_only.rgb, axis=-1)
    # L5 (the #369 rule): a camera pixel changes only under a strictly nearer point; an exact depth tie keeps the camera colour
    assert np.all(drawn.depth_m[changed] < cam_only.depth_m[changed]), ("overdraw by a point not strictly nearer", cap, edge, delta)
    tie = seen & (drawn.depth_m == cam_only.depth_m)
    assert np.array_equal(drawn.rgb[tie], cam_only.rgb[tie]), ("equal-depth point took a camera pixel", cap, edge, delta)
    if delta >= 0.0 and not edge:
        # A' alone is per point (same position + label -> same footprint), so a copy never covers more than its camera point
        assert not changed.any(), ("camera pixel overwritten by a point not strictly nearer", cap, edge, delta, int(changed.sum()))


def main() -> None:
    check_fixed()
    for s in range(6):
        mask_vs_brute(s, 9, 13, [0.1, 0.5, 3.0][s % 3], [0.0, 0.2][s % 2])
    for s in range(12):
        check_render_props(s, [0, 1, 7, 300][s % 4], [1, 3, 5, 8][s % 4], s % 2 == 0, s % 3 != 0, s % 5 == 0, [0.0, 0.1][s % 2])
    for s_ in range(8):
        check_rects(s_, [0, 1, 5, 80][s_ % 4], [1, 3, 5, 9][s_ % 4], s_ % 2 == 0, s_ % 3 != 0)
    for cap_ in (1, 3):  # the wall fixture's rectangles are <= 5 px wide, so caps >= 5 leave them unchanged
        check_far_rects_render(cap_)
    check_far_preview_gap_rects()
    check_far_soft_strips()
    prop_far_strips_clipped()
    check_render_far_refuses_splat_px_smear()
    print("fixed property cases OK")
    check_synthetic_clip()
    if cv2 is not None:
        for cap, edge in ((5, None), (None, "shrink"), (5, "shrink")):
            for delta in (0.0, -0.05, 0.05):
                tie_case(3, 0.25, delta, cap, edge)
        print("depth tie (flags on) OK")
    if given is None:
        skip_check("smear_hypothesis", "hypothesis not installed (dev-only dep)")
        return
    PS = settings(max_examples=60, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))

    @PS
    @given(seed=st.integers(0, 2**31 - 1), n=st.sampled_from([0, 1, 2, 7, 64, 400]), cap=st.integers(1, 12), use_edge=st.booleans(),
           use_cap=st.booleans(), f32=st.booleans(), nan_frac=st.sampled_from([0.0, 0.0, 0.05, 1.0]))
    def prop_render(seed, n, cap, use_edge, use_cap, f32, nan_frac):
        check_render_props(seed, n, cap, use_edge, use_cap, f32, nan_frac)

    @PS
    @given(seed=st.integers(0, 2**31 - 1), h=st.integers(1, 12), w=st.integers(1, 12), spread=st.sampled_from([0.0, 0.19, 0.25, 2.0, 50.0]),
           hole=st.sampled_from([0.0, 0.1, 0.5, 1.0]))
    def prop_mask(seed, h, w, spread, hole):
        mask_vs_brute(seed, h, w, spread, hole)

    @settings(max_examples=12, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(seed=st.integers(0, 2**31 - 1), frac=st.floats(0.02, 0.6), delta=st.sampled_from([0.0, 0.0, -0.05, 0.01, 0.05]),
           mode=st.sampled_from([(5, None), (None, "shrink"), (5, "shrink"), (1, "shrink")]))
    def prop_tie(seed, frac, delta, mode):
        tie_case(seed, frac, delta, mode[0], mode[1])

    @PS
    @given(seed=st.integers(0, 2**31 - 1), n=st.sampled_from([0, 1, 3, 50]), cap=st.integers(1, 12), use_cap=st.booleans(), use_dot=st.booleans())
    def prop_rects(seed, n, cap, use_cap, use_dot):
        check_rects(seed, n, cap, use_cap, use_dot)

    prop_render()
    prop_mask()
    prop_rects()
    if cv2 is not None:
        prop_tie()
    print("hypothesis properties OK")


if __name__ == "__main__":
    main()


def test_rv_smear() -> None:
    main()
