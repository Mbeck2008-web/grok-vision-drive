#!/usr/bin/env python3
"""RV lead-car smear + round splats (GVD, gvd/rv-splats; Michael 7:37 PM Dec 9).

S1 (fail-first) A near box (a lead car, 15 m) on a road in front of a far wall (60 m), seen by one forward source camera: the wall the box
   hides from the source camera is seen by the far chase camera (it looks over the box). Nothing saw it, so ``render_far`` must
   leave it empty: 0 px drawn in the occluded zone beyond the reach of one square splat from its edge (zone eroded by
   ``RV_FAR_MAX_SPLAT_RADIUS_PX`` = 8 px: road splats at a grazing angle reach that far sideways; that rim is measured, not hidden:
   at 9444f4a the eroded zone had 598 px drawn, all from ``bridge_disocclusions``).
S2 ``bridge_disocclusions`` never fills a run whose two sides differ in depth by more than max(1 m, 40 % of the nearer side).
S3 ``render_round_splats``: the size parameter is real (coverage grows with size), a far splat never paints over a nearer surface
   (no bleed across a depth edge), no NaN, deterministic.
S5 ``sky_fill``: sky only at / above the world horizon per pixel (pitch, roll, ego slope); below it an unseen pixel stays the gap.
S6 ``shadow_fill``: no ground shade on a gap with a drawn object below it in its column (the road behind a lead car).
S4 Default path: ``render_far(..., splat_px=None)`` is byte-identical to ``render_far`` without the kwarg.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import UNKNOWN_RGB, camera_from_angles, chase_pose_preset  # noqa: E402

WALL_M, BOX_M = 60.0, 15.0
BOX_X, BOX_Z = (-0.9, 0.9), (0.3, 1.8)


def _scene():
    """Source camera 1.26 m up looking forward: road (z = 0) out to a wall at 60 m planar depth, a 1.8 x 1.5 m box (lead car) at 15 m."""
    src = camera_from_angles("main", (0.0, 1.2, 1.26), 0.0, 0.0, 40.0, 320, 180, near_m=0.05, far_m=1e6)
    h, w = 180, 320
    ys, xs = np.mgrid[0:h, 0:w]
    rx = (xs + 0.5 - src.cx) / src.fx
    ry = -(ys + 0.5 - src.cy) / src.fy
    R = src.rotation_matrix()
    pos = np.asarray(src.pos, np.float64)
    dirs = np.stack([rx, ry, np.ones(rx.shape)], -1) @ R  # world step per metre of planar depth
    pb = pos + BOX_M * dirs
    box = (pb[..., 0] >= BOX_X[0]) & (pb[..., 0] <= BOX_X[1]) & (pb[..., 2] >= BOX_Z[0]) & (pb[..., 2] <= BOX_Z[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        zg = np.where(dirs[..., 2] < -1e-9, -pos[2] / dirs[..., 2], np.inf)  # planar depth of the road hit
    depth = np.where(box, BOX_M, np.minimum(zg, WALL_M)).astype(np.float32)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = (150, 150, 150)
    rgb[zg < WALL_M] = (70, 70, 75)
    rgb[box] = (200, 30, 30)
    view = F.SourceFrame(cam=src, rgb=rgb, depth_m=depth, stride=1)
    pts, cols, foot = F.unproject_unbounded(view)
    return src, depth, view, pts, cols, foot


def _occluded_zone(chase, src, sdepth):
    """Chase pixels whose first scene hit (road, wall or box, analytic) the source camera does not see (its depth there is nearer)."""
    H, W = int(chase.height), int(chase.width)
    ys, xs = np.mgrid[0:H, 0:W]
    d = np.stack([(xs + 0.5 - chase.cx) / chase.fx, -(ys + 0.5 - chase.cy) / chase.fy, np.ones((H, W))], -1) @ chase.rotation_matrix()
    R = src.rotation_matrix()
    o = np.asarray(chase.pos, np.float64) - np.asarray(src.pos, np.float64)  # relative to the source camera
    oz, dz = o @ R[2], d @ R[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_wall = np.where(dz > 1e-9, (WALL_M - oz) / dz, np.inf)
        t_road = np.where(d[..., 2] < -1e-9, -(chase.pos[2]) / d[..., 2], np.inf)
        t_box = np.where(dz > 1e-9, (BOX_M - oz) / dz, np.inf)
    pb = np.asarray(chase.pos, np.float64) + t_box[..., None] * d
    on_box = (pb[..., 0] >= BOX_X[0]) & (pb[..., 0] <= BOX_X[1]) & (pb[..., 2] >= BOX_Z[0]) & (pb[..., 2] <= BOX_Z[1]) & np.isfinite(t_box)
    t = np.minimum(t_wall, t_road)
    t = np.where(on_box & (t_box < t), t_box, t)
    p = o[None, None, :] + t[..., None] * d
    c = p @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.floor(src.cx + src.fx * c[..., 0] / c[..., 2])
        v = np.floor(src.cy - src.fy * c[..., 1] / c[..., 2])
    ok = np.isfinite(t) & (c[..., 2] > 0) & (u >= 0) & (u < sdepth.shape[1]) & (v >= 0) & (v < sdepth.shape[0])
    sd = sdepth[np.clip(v, 0, sdepth.shape[0] - 1).astype(int), np.clip(u, 0, sdepth.shape[1] - 1).astype(int)]
    return ok & (sd < c[..., 2] - np.maximum(0.3, 0.03 * c[..., 2])) & ~on_box


def _erode(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _drawn(sc):
    return sc.observed | (np.abs(sc.rgb.astype(int) - np.asarray(UNKNOWN_RGB)[None, None]).max(-1) > 0)


def test_lead_car_no_smear() -> None:
    chase = chase_pose_preset("far", 960, 540)
    src, sdep, view, pts, cols, foot = _scene()
    zone = _occluded_zone(chase, src, sdep)
    core = _erode(zone, F.RV_FAR_MAX_SPLAT_RADIUS_PX)
    assert core.sum() > 1500, f"precondition: the chase camera sees a real occluded zone behind the box ({int(core.sum())} px)"
    sc = D.render_far(pts, cols, foot, chase, fade=False, neighbours=D.source_neighbours(view))
    smear = int((_drawn(sc) & core).sum())
    assert smear == 0, f"lead-car smear: {smear} px drawn in the zone the box hides from every camera ({int(core.sum())} px)"
    seen = _drawn(sc) & ~zone
    assert seen.sum() > 20000, "precondition: wall and box are drawn"
    print(f"test_rv_splats: lead-car occluded zone {int(core.sum())} px, smear {smear} px OK")


def test_bridge_step_bound() -> None:
    H, W = 60, 40
    rgb = np.zeros((H, W, 3), np.uint8)
    dep = np.zeros((H, W), np.float32)
    obs = np.zeros((H, W), bool)
    hgt = np.full((H, W), 2.0, np.float32)
    for far, should in ((20.5, True), (27.5, True), (28.5, False), (40.0, False), (60.0, False)):
        dep[:] = 0
        obs[:] = False
        rgb[:] = UNKNOWN_RGB
        dep[:20], obs[:20], rgb[:20] = far, True, (100, 100, 100)
        dep[24:], obs[24:], rgb[24:] = 20.0, True, (200, 50, 50)
        _r, _d, o, _h = D.bridge_disocclusions(rgb, dep, obs, hgt)
        got = bool(o[20:24, 5:35].any())
        assert got == should, f"bridge 20 m -> {far} m (step {far - 20.0:.1f} m): filled={got}, expected {should}"
    print("test_rv_splats: bridge depth-step bound OK")


def test_round_splats() -> None:
    chase = chase_pose_preset("far", 320, 180)
    rng = np.random.default_rng(3)
    n = 4000
    far = np.stack([rng.uniform(-20, 20, n), np.full(n, 60.0), rng.uniform(0.5, 12, n)], 1)
    near = np.stack([rng.uniform(-1, 1, 400), np.full(400, 12.0), rng.uniform(0.5, 2.0, 400)], 1)
    pts = np.vstack([far, near])
    cols = np.vstack([np.tile([[0, 0, 255]], (n, 1)), np.tile([[255, 0, 0]], (400, 1))]).astype(np.uint8)
    foot = np.full(len(pts), 1e-3)
    cov = []
    for s in (1.5, 2.0, 3.0, 4.0, 6.0):
        sc = D.render_round_splats(pts, cols, foot, chase, size_px=s)
        assert np.isfinite(sc.depth_m).all() and sc.rgb.dtype == np.uint8
        sc2 = D.render_round_splats(pts, cols, foot, chase, size_px=s)
        assert np.array_equal(sc.rgb, sc2.rgb) and np.array_equal(sc.observed, sc2.observed), "deterministic"
        cov.append(int(sc.observed.sum()))
        nearpx = sc.observed & (sc.depth_m < 30.0)
        assert nearpx.any()
        # no bleed: a pixel whose front surface is the near (red) layer carries no blue from the far layer
        assert int(sc.rgb[nearpx][:, 2].max()) == 0, f"size {s}: far colour bled into the near surface"
    assert all(b > a for a, b in zip(cov, cov[1:])), f"coverage must grow with splat size: {cov}"
    print(f"test_rv_splats: round splats coverage {cov} OK")


def test_default_identical() -> None:
    chase = chase_pose_preset("far", 960, 540)
    src, sdep, view, pts, cols, foot = _scene()
    nb = D.source_neighbours(view)
    a = D.render_far(pts, cols, foot, chase, neighbours=nb)
    b = D.render_far(pts, cols, foot, chase, neighbours=nb, splat_px=None)
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.observed, b.observed) and np.array_equal(a.depth_m, b.depth_m)
    c = D.render_far(pts, cols, foot, chase, neighbours=nb, splat_px=2.0)
    core = _erode(_occluded_zone(chase, src, sdep), F.RV_FAR_MAX_SPLAT_RADIUS_PX)
    assert int((_drawn(c) & core).sum()) == 0, "round-splat path: no smear in the occluded zone either"
    print("test_rv_splats: default path identical, splat path no smear OK")


def main() -> None:
    test_lead_car_no_smear()
    test_bridge_step_bound()
    test_round_splats()
    test_default_identical()
    test_sky_fill_horizon()
    test_shadow_fill_behind_object()
    print("test_rv_splats: OK")



def _rolled(cam, roll_deg):
    """``cam`` rolled about its optical axis."""
    import dataclasses
    a = np.radians(roll_deg)
    r, u = np.asarray(cam.right, float), np.asarray(cam.up, float)
    return dataclasses.replace(cam, right=tuple(np.cos(a) * r + np.sin(a) * u), up=tuple(-np.sin(a) * r + np.cos(a) * u))


def test_sky_fill_horizon() -> None:
    """S5 sky_fill: sky only where the pixel's own ray points at or above the world horizon (per pixel, camera pitch + roll,
    ego slope via ``up``); an unobserved pixel below it is left exactly as rendered (UNKNOWN_RGB gap), open to the top or not."""
    sky = F.SkyModel.from_samples(np.empty((0, 3)), np.empty((0, 3), np.uint8))
    for cam, up in ((chase_pose_preset("far", 320, 180), None),
                    (camera_from_angles("c", (0.0, -14.0, 7.0), 0.0, -20.0, 50.0, 320, 180, far_m=1e6), None),  # pitched down harder
                    (_rolled(chase_pose_preset("far", 320, 180), 12.0), None),  # rolled camera
                    (chase_pose_preset("far", 320, 180), (0.0, -np.sin(np.radians(10)), np.cos(np.radians(10))))):  # ego on a 10 deg uphill
        img = np.empty((180, 320, 3), np.uint8)
        img[:] = UNKNOWN_RGB
        obs = np.zeros((180, 320), bool)  # nothing observed: every column is "open to the top"
        out, mask = F.sky_fill(img, obs, cam, sky, **({} if up is None else {"up": up}))
        u = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up) / np.linalg.norm(up)
        elev = F.chase_ray_dirs(cam) @ u
        assert np.array_equal(mask, elev >= 0.0), "sky = ray at or above the world horizon, per pixel"
        assert (elev < 0).sum() > 1000 and mask.sum() > 200, "precondition: both sides of the horizon in frame"
        below = elev < 0
        assert (out[below] == np.asarray(UNKNOWN_RGB, np.uint8)).all(), "below the horizon an unseen pixel stays the UNKNOWN_RGB gap"
        assert (np.abs(out[mask].astype(int) - np.asarray(UNKNOWN_RGB)).max(axis=1) > 0).all(), "the sky above the horizon is drawn"
    print("test_rv_splats: sky_fill per-pixel horizon (flat, pitched, rolled, sloped) OK")


def test_shadow_fill_behind_object() -> None:
    """S6 shadow_fill: an unseen ground gap with drawn geometry below it in its column (the road a lead car hides) keeps the
    UNKNOWN_RGB gap; with nothing below it the plain ground shade near the ego is unchanged."""
    chase = chase_pose_preset("far", 320, 180)
    img = np.empty((180, 320, 3), np.uint8)
    img[:] = UNKNOWN_RGB
    taken = np.zeros((180, 320), bool)
    _o0, m0 = F.shadow_fill(img, taken, chase, (100, 100, 100))
    assert m0.sum() > 1000, "precondition: the shade reaches these pixels when nothing is drawn"
    ys, xs = np.nonzero(m0)
    car = np.zeros_like(taken)
    car[int(np.percentile(ys, 60)):int(np.percentile(ys, 60)) + 10, 140:180] = True  # a lead car drawn in the shaded area
    out, m = F.shadow_fill(img, car, chase, (100, 100, 100))
    above = np.zeros_like(taken)
    above[:int(np.percentile(ys, 60)), 140:180] = True
    assert not (m & above).any(), "the gap above (behind) the car gets no ground shade"
    assert (out[above & ~car] == np.asarray(UNKNOWN_RGB, np.uint8)).all(), "it stays UNKNOWN_RGB"
    other = m0 & ~car
    other[:, 130:190] = False
    assert np.array_equal(m[other], m0[other]), "the shade elsewhere is unchanged"
    print("test_rv_splats: shadow_fill leaves the gap behind a car OK")


if __name__ == "__main__":
    main()
