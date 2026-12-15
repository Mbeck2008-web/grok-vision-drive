#!/usr/bin/env python3
"""RV hatch bridge (GVD, gvd/rv-hatch-bridge): same-surface elongated bridge in render_far's round-splat (splat_px) branch.

H1 (fail-first) A flat grazing ground plane seen by a repeater-style source camera: neighbouring source rows project farther apart in the
   chase view than the isotropic splat disc reaches, so the base render is striped (hatch lines, thin holes). With the bridge
   (bridge_depth_m = the points' planar source depth, plus neighbours) the stripes close: hatch lines <= 1, thin-hole px <= 15 % of base,
   no drawn pixel lost.
H2 (hard bound) The same ground with a floating panel (a depth step: panel 12 m, ground behind it ~52 m): against a dense 3x reference of the
   true scene the bridge draws 0 new px outside the true surface and 0 at the wrong depth (hard bound 0). The pinned cross-depth metric
   (3x3 neighbour at a > 15 % different depth) is also reported: 1 px here, a ground px beside the panel silhouette that continues the far surface.
   Non-vacuous: the bridge draws new pixels on the plane part. Negative control: lifting the stretch cap to 12 smears across the step.
H3 Off by default: without bridge_depth_m the render is byte-identical; the bridge never changes a source point (inserted points only).
Metric definitions are the ones pinned in /workspace/shared-cache/handoffs/rv_hatch_diagnosis.md section 0 (hatch_lines, thin_hole_px, cross-depth new px).
Pillars are out of scope: no claim is made for hatch on pillar cameras (their gaps are mostly real depth edges).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

CHASE = chase_pose_preset("far", 960, 540)


def _kw(fn, **kw) -> dict:
    """Optional render_far kwargs the module under test supports (so this test runs, and fails on behaviour, at 7e6c03e)."""
    ok = set(inspect.signature(fn).parameters)
    return {k: v for k, v in kw.items() if k in ok}


def _scene(cam_args, panel: bool):
    """Flat checker ground (z = 0) seen by one source camera; optional fronto-parallel panel at 12 m planar depth, ego z 1..3 m, right half."""
    cid, pos, yaw, pitch, fov = cam_args
    cam = camera_from_angles(cid, pos, yaw, pitch, fov, 640, 480, near_m=0.05, far_m=1e6)
    h, w = 480, 640
    ys, xs = np.mgrid[0:h, 0:w]
    rx = (xs + 0.5 - cam.cx) / cam.fx
    ry = -(ys + 0.5 - cam.cy) / cam.fy
    R = cam.rotation_matrix()
    p0 = np.asarray(cam.pos, np.float64)
    dirs = np.stack([rx, ry, np.ones(rx.shape)], -1) @ R  # world step per metre of planar depth
    with np.errstate(divide="ignore", invalid="ignore"):
        zg = np.where(dirs[..., 2] < -1e-9, -p0[2] / dirs[..., 2], np.nan)
    depth = zg.copy()
    gp = p0 + dirs * np.nan_to_num(zg)[..., None]
    chk = (np.floor(gp[..., 0] / 2.0) + np.floor(gp[..., 1] / 2.0)) % 2
    rgb = np.where(chk[..., None] > 0, 150, 90).astype(np.uint8) * np.ones(3, np.uint8)
    if panel:
        zp = p0[2] + dirs[..., 2] * 12.0
        hit = (zp >= 1.0) & (zp <= 3.0) & (xs > cam.cx + 40)
        depth = np.where(hit, 12.0, depth)
        rgb[hit] = (200, 40, 40)
    depth = np.where(depth > 99.0, np.nan, depth).astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=valid, stride=1)
    pts, cols, foot = F.unproject_unbounded(view)
    return view, pts, cols, foot, depth[valid].astype(np.float64), D.source_neighbours(view)


def _render(sc, bridge: bool, **kw):
    view, pts, cols, foot, dep, nb = sc
    extra = _kw(D.render_far, bridge_depth_m=dep) if bridge else {}
    return D.render_far(pts, cols, foot, CHASE, fade=False, neighbours=nb, splat_px=2.0, sky_fill=False, **extra, **kw)


def hatch(obs: np.ndarray) -> dict:
    clo = cv2.morphologyEx(obs.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    hole = clo & ~obs
    thick = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    thin = hole & ~thick
    n, _lab, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    lines = sum(1 for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 15 and max(st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]) >= 10)
    return {"lines": int(lines), "thin": int(thin.sum()), "obs": int(obs.sum())}


def cross_depth_new(base, var, rel: float = 0.15):
    """(new px, new px whose depth differs > rel from a base-drawn pixel in the 3x3 neighbourhood = bridged across a depth jump)."""
    new = var.observed & ~base.observed
    zs = var.depth_m.astype(np.float32)
    zb = base.depth_m.astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    zmin = cv2.erode(np.where(base.observed, zb, np.float32(1e9)), k)
    zmax = cv2.dilate(np.where(base.observed, zb, np.float32(0)), k)
    cross = new & (zmax > 0) & ((np.abs(zmax - zs) > rel * zs) | (np.abs(zmin - zs) > rel * zs))
    return int(new.sum()), int(cross.sum())


REPEATER = ("repeatL", (-1.1, 0.0, 0.9), -150.0, -8.0, 55.4)
PILLAR = ("pillarL", (-0.88, 0.4, 1.18), -78.0, -6.0, 55.4)


def test_plane_hatch_closes() -> None:
    sc = _scene(REPEATER, panel=False)
    b0, b1 = _render(sc, False), _render(sc, True)
    h0, h1 = hatch(b0.observed), hatch(b1.observed)
    assert h0["lines"] >= 6, f"fixture must show hatch at base: {h0}"
    assert h1["lines"] <= 1, f"bridge must close the stripes: base {h0} bridge {h1}"
    assert h1["thin"] <= 0.15 * h0["thin"], f"thin-hole px must fall to <= 15 %: base {h0} bridge {h1}"
    assert h1["obs"] >= h0["obs"], f"drawn px must not shrink: base {h0} bridge {h1}"
    print(f"test_rv_hatch_bridge: plane hatch lines {h0['lines']} -> {h1['lines']}, thin px {h0['thin']} -> {h1['thin']} OK")


def _dense_ref(sc, panel: bool):
    """Ground truth for the same scene: 3x supersampled analytic rays drawn by the same renderer (foot 0 = min 2 px discs)."""
    cam = sc[0].cam
    n = 3
    h, w = 480 * n, 640 * n
    ys, xs = np.mgrid[0:h, 0:w]
    rx = ((xs + 0.5) / n - cam.cx) / cam.fx
    ry = -((ys + 0.5) / n - cam.cy) / cam.fy
    dirs = np.stack([rx, ry, np.ones(rx.shape)], -1) @ cam.rotation_matrix()
    p0 = np.asarray(cam.pos, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(dirs[..., 2] < -1e-9, -p0[2] / dirs[..., 2], np.nan)
    if panel:
        zp = p0[2] + dirs[..., 2] * 12.0
        d = np.where((zp >= 1.0) & (zp <= 3.0) & (xs / n > cam.cx + 40), 12.0, d)
    d = np.where(d > 99.0, np.nan, d)
    v = np.isfinite(d)
    P = p0 + dirs[v] * d[v][:, None]
    return D.render_far(P, np.full((len(P), 3), 128, np.uint8), np.zeros(len(P)), CHASE, fade=False, splat_px=2.0, limit_foot=False, sky_fill=False)


def _smear_vs_truth(base, var, ref):
    """New px (var, not base) that the dense reference does not support: outside the reference coverage (dilated 2 px = the splat radius) or at a depth > 15 % off it."""
    new = var.observed & ~base.observed
    near = cv2.dilate(ref.observed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outside = new & ~near
    wrong = new & ref.observed & (np.abs(var.depth_m - ref.depth_m) > 0.15 * ref.depth_m)
    return int(new.sum()), int(outside.sum()), int(wrong.sum())


def test_depth_step_zero_smear() -> None:
    sc = _scene(PILLAR, panel=True)
    ref = _dense_ref(sc, True)
    b0, b1 = _render(sc, False), _render(sc, True)
    new, outside, wrong = _smear_vs_truth(b0, b1, ref)
    assert new > 0, "vacuous: the bridge drew nothing new on the plane part of the step fixture"
    assert outside + wrong == 0, f"smear: {outside} new px outside the true surface, {wrong} at the wrong depth (hard bound 0), of {new} new"
    # The 3x3 metric flags 1 px because a new, correct ground px (36.9 m) sits in the image right beside the panel silhouette (20.9 m), so a 3x3 window holds both depths; the dense-reference check above is exactly 0.
    _n, cross = cross_depth_new(b0, b1)
    assert cross <= 1, f"{cross} new px bridge a depth jump by the pinned neighbour metric"
    # negative control: the stretch-cap-12 alternative smears across the same step by the same truth metric
    old = F.RV_FAR_FOOT_MAX_STRETCH
    F.RV_FAR_FOOT_MAX_STRETCH = 12.0
    try:
        p12, c12, f12 = F.unproject_unbounded(sc[0])
        c0 = D.render_far(p12, c12, f12, CHASE, fade=False, splat_px=2.0, sky_fill=False)
    finally:
        F.RV_FAR_FOOT_MAX_STRETCH = old
    n12, out12, wrong12 = _smear_vs_truth(b0, c0, ref)
    assert out12 + wrong12 > 0, "metric is blind: cap 12 should smear across the step in this fixture"
    print(f"test_rv_hatch_bridge: step fixture new px {new}, smear {outside + wrong} (pinned cross-depth {cross}); cap-12 control smear {out12 + wrong12} of {n12} OK")


def test_off_by_default_and_points_unchanged() -> None:
    sc = _scene(REPEATER, panel=False)
    view, pts, cols, foot, dep, nb = sc
    a = D.render_far(pts, cols, foot, CHASE, fade=False, neighbours=nb, splat_px=2.0, sky_fill=False)
    b = _render(sc, False)
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.observed, b.observed) and np.array_equal(a.depth_m, b.depth_m)
    c = _render(sc, True)
    assert int(c.observed[a.observed].sum()) == int(a.observed.sum()), "a base-drawn pixel was lost"
    both = a.observed & c.observed
    # Derived bound (not a fitted number). On the ground plane z_chase = K / (v - v_h) (v_h = chase horizon row), so two samples whose centres are
    # dv rows apart differ by |dz| / z <= dv / (v - v_h - dv). A pixel's front depth comes from a splat centre within one splat radius of it, in the base and
    # with the bridge, so dv <= 2 x R = D = 2 x RV_FAR_MAX_SPLAT_RADIUS_PX (the clamp on any splat diameter, 16 px): allowed = D / (v - v_h - D).
    # (Where it is above the 1.16 % measured on this fixture, that is the geometry's allowance, not slack I picked.)
    Dpx = 2.0 * F.RV_FAR_MAX_SPLAT_RADIUS_PX
    vh = F.horizon_v(CHASE)
    vrow = np.mgrid[0:CHASE.height, 0:CHASE.width][0] + 0.5
    den = (vrow - vh) - Dpx
    finite = both & (den > 0)
    allowed = Dpx / np.where(den > 0, den, np.inf)
    rel = np.abs(c.depth_m - a.depth_m) / np.where(a.depth_m > 0, a.depth_m, 1.0)
    assert int(finite.sum()) >= 0.99 * int(both.sum()), "the derived bound must cover (almost) every drawn pixel of the fixture"
    assert not np.any(rel[finite] > allowed[finite]), f"depth change above the derived bound: worst ratio {float(np.max(rel[finite] / allowed[finite])):.3f}"
    print("test_rv_hatch_bridge: default identical, source points unchanged OK")


def _spy_round_splats(sc, bridge: bool):
    """Render and capture the arrays handed to render_round_splats (pts, cols, foot) by the splat_px branch."""
    seen = {}
    real = D.render_round_splats

    def spy(pts, cols, foot, chase, **kw):
        seen["pts"], seen["cols"], seen["foot"] = np.array(pts), np.array(cols), np.array(foot)
        return real(pts, cols, foot, chase, **kw)

    D.render_round_splats = spy
    try:
        out = _render(sc, bridge)
    finally:
        D.render_round_splats = real
    return seen, out


def test_no_source_point_moves() -> None:
    """The bridge only ADDS points: the first n arrays handed to the splatter are bit-identical to the base's, the inputs are not mutated, and every
    inserted point lies on a TRUE surface of the scene (ground z = 0 or the panel plane): none sits between the two surfaces of a depth step."""
    for args, panel in ((REPEATER, False), (PILLAR, True)):
        sc = _scene(args, panel)
        view, pts, cols, foot, dep, nb = sc
        before = (pts.copy(), cols.copy(), foot.copy(), dep.copy(), nb.copy())
        base, _ = _spy_round_splats(sc, False)
        br, _ = _spy_round_splats(sc, True)
        assert all(np.array_equal(x, y) for x, y in zip(before, (pts, cols, foot, dep, nb))), "render_far mutated its inputs"
        n = len(base["pts"])
        assert len(br["pts"]) > n, "the bridge must add points on this fixture"
        for k in ("pts", "cols", "foot"):
            assert np.array_equal(br[k][:n], base[k]), f"source {k} changed with the bridge on"
        ins = br["pts"][n:]
        fwd = np.asarray(view.cam.fwd, np.float64)
        on_ground = np.abs(ins[:, 2]) < 1e-6
        on_panel = panel and (np.abs((ins - np.asarray(view.cam.pos)) @ fwd - 12.0) < 1e-6)
        assert np.all(on_ground | on_panel), f"{int((~(on_ground | on_panel)).sum())} inserted points are off every true surface"
    print("test_rv_hatch_bridge: no source point moves, inserted points only on true surfaces OK")


def _seam(pa, cam_b, depth_b):
    """Seams-style proxy: world points of camera A projected into camera B vs B's depth there: median |z - d_B| / d_B (the metric of seams2.py)."""
    c = (pa - np.asarray(cam_b.pos)) @ cam_b.rotation_matrix().T
    z = c[:, 2]
    with np.errstate(all="ignore"):
        u = np.floor(cam_b.cx + cam_b.fx * c[:, 0] / z).astype(np.int64)
        v = np.floor(cam_b.cy - cam_b.fy * c[:, 1] / z).astype(np.int64)
        ok = (z > 0.1) & (u >= 0) & (u < depth_b.shape[1]) & (v >= 0) & (v < depth_b.shape[0])
        d = np.where(ok, depth_b[np.clip(v, 0, depth_b.shape[0] - 1), np.clip(u, 0, depth_b.shape[1] - 1)], np.nan)
        rel = np.abs(z - d) / d
    good = ok & np.isfinite(rel) & (rel < 1.0)
    assert good.sum() > 1000, "no overlap between the two seam cameras"
    return float(np.median(rel[good])), int(good.sum())


def test_seam_no_regression() -> None:
    """Seam AC scope (GVD amendment 2026-12-13 4:30 PM CST): the 2 % repeater seam belongs to #351. For this branch: the seam metric on synthetic
    fixtures is unchanged vs base. Two overlapping rear cameras see the same ground; B sits 0.5 m to the side and the source points are 0.3 deg off in pitch (a stand-in for pose lag) so the seam is
    not trivially 0. The source points handed to the splatter are identical (so the metric on them is identical), and adding the inserted points
    (which lie on the surface) does not move the median."""
    sa = _scene(REPEATER, False)
    sb = _scene(("repeatL", (-1.1, 0.5, 0.9), -150.0, -8.0, 55.4), False)
    cam_b = sb[0].cam
    depth_b = np.asarray(sb[0].depth_m, np.float64)
    th = np.deg2rad(0.3)
    rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    base, _ = _spy_round_splats(sa, False)
    br, _ = _spy_round_splats(sa, True)
    n = len(base["pts"])
    m_base, cnt = _seam(base["pts"] @ rx.T, cam_b, depth_b)
    m_src, _ = _seam(br["pts"][:n] @ rx.T, cam_b, depth_b)
    m_all, cnt_all = _seam(br["pts"] @ rx.T, cam_b, depth_b)
    assert m_base > 1e-3, f"fixture seam is trivially 0 ({m_base})"
    assert cnt_all > cnt, "vacuous: no inserted point lies in the overlap"
    assert m_src == m_base, f"seam on the source points changed: {m_base} -> {m_src}"
    assert abs(m_all - m_base) <= 0.05 * m_base, f"seam with inserted points moved: {m_base:.5f} -> {m_all:.5f}"
    print(f"test_rv_hatch_bridge: seam proxy base {m_base:.5f} source {m_src:.5f} with inserted {m_all:.5f} ({cnt} -> {cnt_all} overlap pts) OK")


def test_bridge_cost_bound() -> None:
    """Deterministic cost bound (replaces a timing gate that SKIPs on a noisy box): inserted points and splat pixel writes are bounded vs the source cloud, and
    the count is a pure function of the input. Per pair at most ceil(HATCH_BRIDGE_MAX_SPAN_PX / 2) - 1 = 11 points (spacing > 2 px diameter) and
    HATCH_BRIDGE_MAX_POINTS caps it; measured on the fixtures: plane +2.2 % points / +2.5 % writes, step +5.7 % / +10 %."""
    assert D.HATCH_BRIDGE_MAX_POINTS >= int(np.ceil(D.HATCH_BRIDGE_MAX_SPAN_PX / 2.0)) - 1
    for args, panel, max_pts, max_writes in ((REPEATER, False, 0.04, 0.05), (PILLAR, True, 0.08, 0.15)):
        sc = _scene(args, panel)
        view, pts, cols, foot, dep, nb = sc
        base, _ = _spy_round_splats(sc, False)
        br, _ = _spy_round_splats(sc, True)
        n = len(base["pts"])
        ins = len(br["pts"]) - n
        e1 = D.hatch_bridge_points(pts, cols, foot, dep, nb, CHASE, size_px=2.0)
        e2 = D.hatch_bridge_points(pts, cols, foot, dep, nb, CHASE, size_px=2.0)
        assert all(np.array_equal(x, y) for x, y in zip(e1[:3], e2[:3])), "bridge points are not deterministic"
        assert 0 < ins <= max_pts * n, f"inserted {ins} of {n} source points (bound {max_pts})"
        assert ins <= D.HATCH_BRIDGE_MAX_POINTS * 2 * n, "hard structural bound: <= MAX_POINTS per pair, 2 pairs per source pixel"

        def writes(p, f):
            cc = (p - np.asarray(CHASE.pos)) @ CHASE.rotation_matrix().T
            with np.errstate(all="ignore"):
                d = np.maximum(2.0, np.minimum(CHASE.fy * f / cc[:, 2], 2.0 * F.RV_FAR_MAX_SPLAT_RADIUS_PX))
            d = d[np.isfinite(d)]
            return float(((2 * np.ceil(0.5 * d) + 1) ** 2).sum())

        wr = writes(br["pts"][n:], br["foot"][n:]) / writes(base["pts"], base["foot"])
        assert wr <= max_writes, f"splat writes +{wr:.3f} of the source writes (bound {max_writes})"
    print("test_rv_hatch_bridge: cost bound (points, splat writes, determinism) OK")



# ---- rule fixtures: each pins one safety rule of hatch_bridge_points (a mutant that loosens the rule must fail here) ----

def _chase_pts(us, vs=None, z: float = 30.0) -> np.ndarray:
    """World points that project to chase pixel columns us (rows vs, default the image middle) at depth z."""
    us = np.asarray(us, np.float64)
    vs = np.full(us.shape, CHASE.cy + 40.0) if vs is None else np.asarray(vs, np.float64)
    c = np.stack([(us - CHASE.cx) * z / CHASE.fx, -(vs - CHASE.cy) * z / CHASE.fy, np.full(us.shape, z)], -1)
    return np.asarray(CHASE.pos, np.float64)[None, :] + c @ CHASE.rotation_matrix()


def _strip(inv, spacing_px: float, solid=None, cut=()):
    """One source row of len(inv) points, chase-view spacing spacing_px, inverse depth inv (1 / planar source depth).
    Returns the u (chase column) of every inserted point of hatch_bridge_points and the source u's. cut = pair indices whose links are removed."""
    inv = np.asarray(inv, np.float64)
    n = len(inv)
    us = 100.0 + spacing_px * np.arange(n)
    pts = _chase_pts(us)
    nb = np.full((n, 4), -1, np.int64)
    nb[:-1, 2] = np.arange(1, n)
    nb[1:, 3] = np.arange(n - 1)
    for k in cut:  # cut the link between k and k+1 (as an image border / mask edge does)
        nb[k, 2] = -1
        nb[k + 1, 3] = -1
    ep, _ec, _ef, _el = D.hatch_bridge_points(pts, np.full((n, 3), 128, np.uint8), np.zeros(n), 1.0 / inv, nb, CHASE, size_px=2.0, solid=solid)
    c = (ep - np.asarray(CHASE.pos, np.float64)[None, :]) @ CHASE.rotation_matrix().T
    return CHASE.cx + CHASE.fx * c[:, 0] / c[:, 2], us


def _bridged_gaps(inv, spacing_px: float = 8.0, **kw) -> list:
    ins, us = _strip(inv, spacing_px, **kw)
    return [bool(np.any((ins > us[k] + 1e-6) & (ins < us[k + 1] - 1e-6))) for k in range(len(us) - 1)]


PLANE_INV = 0.02 + 0.001 * np.arange(6)
STEP_INV = np.array([0.020, 0.021, 0.022, 0.060, 0.061, 0.062])  # depth edge between points 2 and 3 (50 m -> 16.7 m), the pair is 8 px apart: inside the 24 px span


def test_rule_plane_bridged_non_vacuous() -> None:
    assert _bridged_gaps(PLANE_INV) == [True] * 5, "a clean plane strip must bridge every gap (else the rule tests below are vacuous)"
    assert _bridged_gaps(0.02 + 0.001 * np.arange(5), 20.0) == [True] * 4, "20 px gaps (inside the 24 px span) bridge"


def test_rule_depth_step_inside_span_rejected() -> None:
    """A depth edge 8 px apart (inside the span cap): the plane test itself must refuse the edge pair and the pairs next to it (TAU)."""
    assert _bridged_gaps(STEP_INV) == [True, False, False, False, True], _bridged_gaps(STEP_INV)
    assert _bridged_gaps(STEP_INV[::-1]) == [True, False, False, False, True], _bridged_gaps(STEP_INV[::-1])


def test_rule_needs_an_outer_neighbour() -> None:
    assert _bridged_gaps(PLANE_INV[:2]) == [False], "a pair with no outer neighbour on either side must not be bridged"
    assert _bridged_gaps(PLANE_INV[:4], cut=(1,))[1] is False, "pair whose outer links were cut (image border / mask edge) must not be bridged"


def test_rule_every_existing_outer_side_must_agree() -> None:
    """Pair (1,2) of STEP_INV agrees on its previous side but not on its next side (and the mirrored strip the other way round): refused."""
    for inv in (STEP_INV, STEP_INV[::-1]):
        g = _bridged_gaps(inv)
        assert g[1] is False, f"one disagreeing outer side must refuse the pair: {g}"
    # only the previous side disagrees: strip [step | plane] read from the other end
    g = _bridged_gaps(np.array([0.020, 0.060, 0.061, 0.062, 0.063]))
    assert g[1] is False and g[0] is False, f"only the previous side disagrees: {g}"


def test_rule_span_cap() -> None:
    inv = 0.02 + 0.001 * np.arange(5)
    for sp in (26.0, 30.0, 60.0):
        assert _bridged_gaps(inv, sp) == [False] * 4, f"same-plane pairs {sp} px apart (> {D.HATCH_BRIDGE_MAX_SPAN_PX} px span) must not be bridged"


def test_rule_eps_noise_on_fronto_parallel_wall() -> None:
    """A fronto-parallel wall has ~0 inverse-depth steps; sensor noise of 0.25 % makes the relative step test fail on its own, EPS (1 % of 1/z) lets it through."""
    wall = 0.02 + 5e-5 * (np.arange(6) % 2)
    assert _bridged_gaps(wall) == [True] * 5, "noisy fronto-parallel wall must bridge (needs EPS)"
    big = 0.02 + 5e-3 * (np.arange(6) % 2)  # 25 % jitter is not noise, it is relief: refused
    assert not any(_bridged_gaps(big)), "large alternating steps must stay refused"


def test_rule_faded_points_never_bridged() -> None:
    solid = np.ones(6, bool)
    solid[2] = False
    g = _bridged_gaps(PLANE_INV, solid=solid)
    assert g == [True, False, False, True, True], f"gaps touching the faded point must not get inserted (opaque) points: {g}"
    # wiring: render_far(fade=True) hands the solid mask to the bridge and inserts fewer points when some are faded
    view, pts, cols, foot, dep, nb = _scene(REPEATER, False)
    n = len(pts)
    got = []
    real_b, real_a = D.hatch_bridge_points, D.occluder_alpha

    def spy(*a, **k):
        out = real_b(*a, **k)
        got.append((None if k.get("solid") is None else np.array(k["solid"]), len(out[0])))
        return out

    try:
        D.hatch_bridge_points = spy
        D.occluder_alpha = lambda p, c: np.ones(len(p), np.float32)
        D.render_far(pts, cols, foot, CHASE, fade=True, neighbours=nb, splat_px=2.0, sky_fill=False, **_kw(D.render_far, bridge_depth_m=dep))
        faded = np.where(np.arange(n) % 5 == 0, 0.5, 1.0).astype(np.float32)
        D.occluder_alpha = lambda p, c: faded
        D.render_far(pts, cols, foot, CHASE, fade=True, neighbours=nb, splat_px=2.0, sky_fill=False, **_kw(D.render_far, bridge_depth_m=dep))
    finally:
        D.hatch_bridge_points, D.occluder_alpha = real_b, real_a
    assert len(got) == 2 and got[0][0].all() and np.array_equal(got[1][0], faded >= 0.999), "render_far must pass the opaque mask to the bridge"
    assert 0 < got[1][1] < got[0][1], f"faded points must reduce the inserted points: all solid {got[0][1]}, some faded {got[1][1]}"


# ---- default output == base, computed in the same run (no byte goldens: pixels depend on the opencv / numpy build) ----

def _arrays(sc):
    return (sc.rgb, sc.observed, np.ascontiguousarray(sc.depth_m), np.ascontiguousarray(sc.height_m))


def _same(a, b, msg: str) -> None:
    for x, y in zip(_arrays(a), _arrays(b)):
        assert np.array_equal(x, y), msg


class _no_bridge_code:
    """Base behaviour in the same run: every entry point of the bridge raises, so any default path that reaches the bridge code fails loudly."""

    NAMES = ("hatch_bridge_points", "merged_source_depth", "source_depth")

    def __enter__(self):
        self.saved = {n: getattr(D, n) for n in self.NAMES}

        def boom(*a, **k):
            raise AssertionError("bridge code reached on a default (flag-off) path")

        for n in self.NAMES:
            setattr(D, n, boom)

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(D, n, f)


def _frames(out: Path) -> dict:
    return {f.name: f.read_bytes() for f in sorted((out / "frames").glob("*"))}


def test_default_output_identical_to_base() -> None:
    """Flag-off output must not depend on the bridge: render_far fixtures and preview runs are compared with the same code run with the bridge entry
    points made unreachable (same process, same opencv / numpy). Any default path that touches the bridge raises; outputs must be equal arrays / bytes."""
    for nm, args in (("PLANE", (REPEATER, False)), ("STEP", (PILLAR, True))):
        view, pts, cols, foot, dep, nb = _scene(*args)
        runs = {
            "default_v5": lambda: D.render_far(pts, cols, foot, CHASE, neighbours=nb),
            "splat2": lambda: D.render_far(pts, cols, foot, CHASE, fade=False, neighbours=nb, splat_px=2.0, sky_fill=False),
            "noneigh": lambda: D.render_far(pts, cols, foot, CHASE),
        }
        for k, fn in runs.items():
            a = fn()
            with _no_bridge_code():
                b = fn()
            _same(a, b, f"{nm} {k}: default render_far output changed with the bridge made unreachable")
        # bridge_depth_m without splat_px, or without neighbours, is ignored (the bridge needs both)
        with _no_bridge_code():
            _same(D.render_far(pts, cols, foot, CHASE, neighbours=nb, **_kw(D.render_far, bridge_depth_m=dep)), D.render_far(pts, cols, foot, CHASE, neighbours=nb), f"{nm}: bridge_depth_m without splat_px must be ignored")
            _same(D.render_far(pts, cols, foot, CHASE, fade=False, splat_px=2.0, sky_fill=False, **_kw(D.render_far, bridge_depth_m=dep)),
                  D.render_far(pts, cols, foot, CHASE, fade=False, splat_px=2.0, sky_fill=False), f"{nm}: bridge_depth_m without neighbours must be ignored")
    # preview CLI: without --hatch-bridge the bridge is never used, whatever --splat-px says (rv-splats default = dots, --splat-px N > 0 = round splats)
    import contextlib
    import importlib.util
    import io
    import tempfile

    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P

    spec = importlib.util.spec_from_file_location("test_rv_far_preview", ROOT / "scripts" / "test_rv_far_preview.py")
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clip_dir = tp.build_clip(tmp)
        common = ["--clip", str(clip_dir), "--start", "2", "--frames", "6", "--width", "160", "--height", "90", "--target-fps", "1000", "--memory-warmup", "0", "--far-at-cap"]

        def run(tag: str, extra: list, guard: bool) -> dict:
            out = tmp / tag
            with contextlib.redirect_stdout(io.StringIO()):
                if guard:
                    with _no_bridge_code():
                        P.main(common + ["--out", str(out)] + extra)
                else:
                    P.main(common + ["--out", str(out)] + extra)
            return _frames(out)

        for nm, extra in (("default", []), ("splat0", ["--splat-px", "0"]), ("splat2_no_flag", ["--splat-px", "2"]), ("splat4_no_flag", ["--splat-px", "4"])):
            a, b = run(nm + "_a", extra, False), run(nm + "_b", extra, True)
            assert len(a) == 6 and a == b, f"preview {nm}: output differs from the same run with the bridge unreachable (or a bridge call raised)"
        # non-vacuous: with the flag the bridge is reached (so the guard above can fail), and the flag needs round splats
        calls = []
        real = D.hatch_bridge_points
        D.hatch_bridge_points = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        try:
            run("flag_on", ["--splat-px", "2", "--hatch-bridge"], False)
        finally:
            D.hatch_bridge_points = real
        assert calls, "--hatch-bridge with --splat-px 2 never reached the bridge: the no-flag checks above would be vacuous"
        try:
            P.main(common + ["--out", str(tmp / "bad"), "--hatch-bridge"] + ["--splat-px", "0"])
        except SystemExit:
            pass
        else:
            raise AssertionError("--hatch-bridge with --splat-px 0 must exit")
    print("test_rv_hatch_bridge: default output == same-run base (bridge unreachable), CLI without --hatch-bridge identical OK")


def main() -> None:
    test_off_by_default_and_points_unchanged()
    test_plane_hatch_closes()
    test_depth_step_zero_smear()
    test_no_source_point_moves()
    test_seam_no_regression()
    test_bridge_cost_bound()
    test_rule_plane_bridged_non_vacuous()
    test_rule_depth_step_inside_span_rejected()
    test_rule_needs_an_outer_neighbour()
    test_rule_every_existing_outer_side_must_agree()
    test_rule_span_cap()
    test_rule_eps_noise_on_fronto_parallel_wall()
    test_rule_faded_points_never_bridged()
    test_default_output_identical_to_base()
    print("test_rv_hatch_bridge: OK")


if __name__ == "__main__":
    main()
