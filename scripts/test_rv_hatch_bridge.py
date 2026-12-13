#!/usr/bin/env python3
"""RV hatch bridge (GVD, gvd/rv-hatch-bridge): same-surface elongated bridge in render_far's round-splat (splat_px) branch.

H1 (fail-first) A flat grazing ground plane seen by a repeater-style source camera: neighbouring source rows project farther apart in the
   chase view than the isotropic splat disc reaches, so the base render is striped (hatch lines, thin holes). With the bridge
   (bridge_depth_m = the points' planar source depth, plus neighbours) the stripes close: hatch lines <= 1, thin-hole px <= 15 % of base,
   no drawn pixel lost.
H2 (hard bound) The same ground with a floating panel (a depth step: panel 12 m, ground behind it ~52 m): the bridge draws NO new pixel
   across a depth jump (a new pixel whose depth differs by more than 15 % from a base-drawn pixel in its 3x3 neighbourhood): bound is 0.
   Non-vacuous: the bridge draws new pixels on the plane part of the same frame. Negative control: lifting the stretch cap to 12 (the other
   candidate fix) does cross the step.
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


def test_depth_step_zero_smear() -> None:
    sc = _scene(PILLAR, panel=True)
    b0, b1 = _render(sc, False), _render(sc, True)
    new, cross = cross_depth_new(b0, b1)
    assert cross == 0, f"{cross} new px bridge a depth jump (hard bound 0), of {new} new"
    assert new > 0, "vacuous: the bridge drew nothing new on the plane part of the step fixture"
    # negative control for the metric: the stretch-cap-12 alternative smears across the same step
    old = F.RV_FAR_FOOT_MAX_STRETCH
    F.RV_FAR_FOOT_MAX_STRETCH = 12.0
    try:
        p12, c12, f12 = F.unproject_unbounded(sc[0])
        c0 = D.render_far(p12, c12, f12, CHASE, fade=False, splat_px=2.0, sky_fill=False)
    finally:
        F.RV_FAR_FOOT_MAX_STRETCH = old
    _n12, cross12 = cross_depth_new(b0, c0)
    assert cross12 > 0, "metric is blind: cap 12 should cross the depth step in this fixture"
    print(f"test_rv_hatch_bridge: step fixture new px {new}, across depth jumps {cross} (cap-12 control {cross12}) OK")


def test_off_by_default_and_points_unchanged() -> None:
    sc = _scene(REPEATER, panel=False)
    view, pts, cols, foot, dep, nb = sc
    a = D.render_far(pts, cols, foot, CHASE, fade=False, neighbours=nb, splat_px=2.0, sky_fill=False)
    b = _render(sc, False)
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.observed, b.observed) and np.array_equal(a.depth_m, b.depth_m)
    c = _render(sc, True)
    # every pixel the base draws is still drawn, and the front depth there is unchanged within 1 % (inserted points only fill, never move a source point)
    both = a.observed & c.observed
    assert int(c.observed[a.observed].sum()) == int(a.observed.sum()), "a base-drawn pixel was lost"
    assert float(np.max(np.abs(c.depth_m[both] - a.depth_m[both]) / a.depth_m[both])) < 0.01
    print("test_rv_hatch_bridge: default identical, source points unchanged OK")


def main() -> None:
    test_off_by_default_and_points_unchanged()
    test_plane_hatch_closes()
    test_depth_step_zero_smear()
    print("test_rv_hatch_bridge: OK")


if __name__ == "__main__":
    main()
