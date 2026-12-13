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
S7-S9 memory round footprint; stale-frame capture pose (0.7 s lag, interpolated); frames > MAX_CAP_AGE_S dropped.
S10 merge #344 v7 + #351: far memory layer faded (render_memory_far) AND round (renderer=). S11 render_tick wiring: sky up= (pitched ego),
    shadow blockers, memory renderer. S12 pass A with the capture pose. S13 CLI default dots (--splat-px opts in).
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
    # far splats in the same chase px as the near patch: near-patch points pushed 4x further along the chase ray (front-surface filter)
    c0 = np.asarray(chase.pos, np.float64)
    nb = np.stack([rng.uniform(-1, 1, 3000), np.full(3000, 12.0), rng.uniform(0.5, 2.0, 3000)], 1)
    behind = c0 + 4.0 * (nb - c0)
    far = np.vstack([far, behind])
    n = len(far)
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


def test_memory_far_forwards_age_tiers() -> None:
    """Merge with a791169 (#344 v7): the far path draws memory through rv_far_depth.render_memory_far, so the newest-wins
    ordering must reach it. Same points as S10. fade=False: render_memory_far is render_memory exactly, with and without tiers."""
    chase = chase_pose_preset("far", 960, 540)
    pts = np.stack([_mem_px(chase, (0, 0, 20.0)), _mem_px(chase, (0, 0, 40.0)), _mem_px(chase, (6.0, 0, 20.0))])
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    foot = np.array([0.4, 0.4, 0.4])
    age = np.array([3.0, 0.5, 3.0])
    obs0 = np.zeros((540, 960), bool)
    px = (int(chase.cy), int(chase.cx))
    ref = F.render_memory(pts, rgb, foot, age, chase, obs0)
    plain = D.render_memory_far(pts, rgb, foot, age, chase, obs0, fade=False)
    assert np.array_equal(plain.rgb, ref.rgb) and np.array_equal(plain.observed, ref.observed), "age_tiers_s=None: unchanged"
    assert tuple(plain.rgb[px]) == (255, 0, 0), "precondition: without tiers the nearer older point wins"
    tiered = D.render_memory_far(pts, rgb, foot, age, chase, obs0, fade=False, age_tiers_s=F.MEMORY_AGE_TIERS_S)
    want = F.render_memory(pts, rgb, foot, age, chase, obs0, age_tiers_s=F.MEMORY_AGE_TIERS_S)
    assert np.array_equal(tiered.rgb, want.rgb) and np.array_equal(tiered.label, want.label), "tiers forwarded"
    assert tuple(tiered.rgb[px]) == (0, 255, 0), f"newest tier wins through render_memory_far, got {tuple(tiered.rgb[px])}"
    print("test_rv_splats: render_memory_far forwards age_tiers_s, newest wins OK")


def main() -> None:
    test_lead_car_no_smear()
    test_memory_far_forwards_age_tiers()
    test_bridge_step_bound()
    test_round_splats()
    test_default_identical()
    test_sky_fill_horizon()
    test_shadow_fill_behind_object()
    test_memory_round_splat()
    test_memory_newest_wins()
    test_stale_frame_pose()
    test_stale_frame_dropped()
    test_memory_far_fade_and_round()
    test_preview_layers_wiring()
    test_retexture_capture_pose()
    test_cli_splat_default()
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


def _mem_footprint(renderer=None):
    chase = chase_pose_preset("far", 960, 540)
    pt = np.array([[0.0, 10.0, 0.0]])
    kw = {} if renderer is None else {"renderer": renderer}
    lay = F.render_memory(pt, np.array([[200, 100, 50]], np.uint8), np.array([0.5]), np.array([1.0]), chase,
                          np.zeros((540, 960), bool), **kw)
    ys, xs = np.nonzero(lay.observed)
    return lay, ys, xs


def test_memory_round_splat() -> None:
    """S7 the memory layer draws a point as a round footprint when given the round renderer (default: the square splat, unchanged)."""
    import functools

    lay0, y0, x0 = _mem_footprint()
    box0 = (y0.max() - y0.min() + 1) * (x0.max() - x0.min() + 1)
    assert lay0.observed.sum() == box0 and box0 > 100, "precondition: the default memory splat is a filled square tile"
    lay, ys, xs = _mem_footprint(functools.partial(D.render_round_splats, size_px=2.0))
    box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    fill = lay.observed.sum() / box
    assert 0.70 < fill < 0.86, f"round footprint: pi/4 of its bounding box, got {fill:.3f}"
    for yy, xx in ((ys.min(), xs.min()), (ys.min(), xs.max()), (ys.max(), xs.min()), (ys.max(), xs.max())):
        assert not lay.observed[yy, xx], "no square corner"
    assert lay.label[lay.observed].min() == 1000, "memory age (ms) is still carried in the label"
    print(f"test_rv_splats: memory layer round footprint (fill {fill:.3f}, square 1.000) OK")


def _mem_px(chase, c_xyz):
    """World point whose chase-camera coordinates are c_xyz (the pixel it lands on is the same for any depth z)."""
    return np.asarray(chase.pos, np.float64) + np.asarray(c_xyz, np.float64) @ np.asarray(chase.rotation_matrix(), np.float64)


def test_memory_newest_wins() -> None:
    """S10 nearest-in-time memory fill (gvd/rv-nearest-time-fill): two frames see one chase pixel at different depths. The default
    (z-buffer) paints the nearer one even when it is the older frame; with age_tiers_s the newest tier wins the pixel and
    an older tier only fills pixels still empty. Input order does not matter."""
    chase = chase_pose_preset("far", 960, 540)
    old_near, new_far, old_only = _mem_px(chase, (0, 0, 20.0)), _mem_px(chase, (0, 0, 40.0)), _mem_px(chase, (6.0, 0, 20.0))
    pts = np.stack([old_near, new_far, old_only])
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)  # old red, new green, old-elsewhere blue
    foot = np.array([0.4, 0.4, 0.4])
    age = np.array([3.0, 0.5, 3.0])
    obs0 = np.zeros((540, 960), bool)
    px = (int(chase.cy), int(chase.cx))
    ox = (int(chase.cy), int(chase.cx + chase.fx * 6.0 / 20.0))
    base = F.render_memory(pts, rgb, foot, age, chase, obs0)
    assert tuple(base.rgb[px]) == (255, 0, 0), "precondition: the default z-buffer paints the nearer (older) point"
    tiers = (0.25, 1.0, 2.0)
    lay = F.render_memory(pts, rgb, foot, age, chase, obs0, age_tiers_s=tiers)
    assert tuple(lay.rgb[px]) == (0, 255, 0), f"the newest observation wins the pixel, got {tuple(lay.rgb[px])}"
    assert lay.label[px] == 500, "its label is the newest age (ms)"
    assert tuple(lay.rgb[ox]) == (0, 0, 255) and lay.label[ox] == 3000, "an older frame still fills the pixels the newer ones left empty"
    assert lay.observed[base.observed].all(), "coverage never shrinks: every pixel the default fills is still filled"
    perm = np.array([2, 0, 1])
    lay2 = F.render_memory(pts[perm], rgb[perm], foot[perm], age[perm], chase, obs0, age_tiers_s=tiers)
    assert np.array_equal(lay.rgb, lay2.rgb) and np.array_equal(lay.label, lay2.label) and np.array_equal(lay.depth_m, lay2.depth_m)
    same = F.render_memory(pts[:2], rgb[:2], foot[:2], np.array([0.5, 0.5]), chase, obs0, age_tiers_s=tiers)
    assert tuple(same.rgb[px]) == (255, 0, 0), "inside one tier (same age) the nearer point still wins"
    print("test_rv_splats: memory fill newest-wins, older only where empty, order-independent OK")


def _lag_clip(tmp: Path, age_wide_s: float):
    """Synthetic static scene: a wall 40 m ahead (world y = 40), ego driving +y at 8 m/s, 5 Hz rows. ``main`` is in sync;
    ``wide``'s frame is stored at the current row but was captured ``age_wide_s`` earlier (cap_how = repeat)."""
    import json
    import cv2
    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P

    V, n, W_, H_ = 8.0, 12, 64, 48
    clip = object.__new__(P.Clip)
    clip.dir = tmp
    pc = 1000.0 + 0.2 * np.arange(n)
    clip.pcs = pc.copy()
    clip.pos = np.stack([np.zeros(n), V * (pc - 1000.0), np.zeros(n)], 1)
    clip.dirs = np.tile([0.0, 1.0, 0.0], (n, 1))
    clip.ups = np.tile([0.0, 0.0, 1.0], (n, 1))
    clip.rot = np.stack([P.ego_rot(d, u) for d, u in zip(clip.dirs, clip.ups)])
    clip.ref = np.zeros(3)
    clip.t = pc.copy()
    clip.sem = {"SKY": 21, "CAR": 5}
    clip.far_at_cap = True
    clip.cap_pose = True
    clip.splat_px = None
    cam = {"pos_m": [0.0, 0.0, 1.2], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "resolution": [W_, H_], "far_m": 800.0,
           "intrinsics": {"fx": 60.0, "fy": 60.0, "cx": W_ / 2, "cy": H_ / 2}}
    clip.cams = {"main": dict(cam, id="main"), "wide": dict(cam, id="wide")}
    j = 10
    clip.rows = []
    for k in range(n):
        clip.rows.append({"i": k, "t": float(pc[k]), "cams": {}, "ego": {}})
    for cid, age in (("main", 0.0), ("wide", age_wide_s)):
        tc = pc[j] - age
        d = (40.0 - V * (tc - 1000.0))  # planar depth of the wall from the camera at its capture time
        for kind, arr in (("", np.full((H_, W_, 3), 120, np.uint8)), ("_depth", np.full((H_, W_), int(round(d * 100)), np.uint16)),
                          ("_sem", np.full((H_, W_), 4, np.uint8))):
            f = tmp / f"{cid}{kind}.png"
            cv2.imwrite(str(f), arr)
            clip.rows[j]["cams"][cid + kind] = {"file": f.name}
        clip.rows[j]["cams"][cid].update({"cap_est": float(tc), "cap_how": "repeat" if age else "changed"})
    clip.avail = {c: ([j] if c in ("main", "wide") else []) for c in P.RIG}
    return P, clip, j, V


def test_stale_frame_pose() -> None:
    """S8 a camera frame stored at row j but captured ``age`` earlier is unprojected with the ego pose at its capture time: static
    wall points of the lagging cam land within 0.5 % depth of the in-sync cam's (fail-first at 7b32319: row pose; the 0.7 s lag is off the 0.2 s row grid,
    so without interpolation the pose is 0.1 s x 8 m/s = 0.8 m off = 2 %, over the 0.5 % bound)."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        P, clip, j, V = _lag_clip(Path(td), 0.7)  # 0.7 s: off the 0.2 s row grid, so the pose is interpolated
        cloud, used = P.gather(clip, j, "all", set())
        assert set(used) == {"main", "wide"}, used
        y = {c: cloud.pts[cloud.cam_index == F.RV_FAR_RIG.index(c)][:, 1] for c in ("main", "wide")}
        assert y["main"].size > 1000 and y["wide"].size > 1000
        d_main = float(np.median(y["main"]))
        err = abs(float(np.median(y["wide"])) - d_main) / d_main
        assert err <= 0.005, f"lagging wide cam wall at {np.median(y['wide']):.2f} m vs in-sync {d_main:.2f} m: {100 * err:.1f} % depth disagreement"
        clip.cap_pose = False  # the old row-pose behaviour is what the test guards against
        cloud0, _ = P.gather(clip, j, "all", set())
        e0 = abs(float(np.median(cloud0.pts[cloud0.cam_index == F.RV_FAR_RIG.index("wide")][:, 1])) - d_main) / d_main
        assert e0 > 0.08, f"precondition: with the row pose the lag is a real error ({100 * e0:.1f} %)"
    print(f"test_rv_splats: stale-frame pose: lagging cam within {100 * err:.2f} % of in-sync (row pose: {100 * e0:.1f} %) OK")


def test_stale_frame_dropped() -> None:
    """S9 a frame captured more than MAX_CAP_AGE_S before the tick is dropped, never drawn torn."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        P, clip, j, _ = _lag_clip(Path(td), 2.5)
        cloud, used = P.gather(clip, j, "all", set())
        assert "wide" not in used and "main" in used, used
        assert F.RV_FAR_RIG.index("wide") not in set(cloud.cam_index.tolist())
    print("test_rv_splats: frame older than MAX_CAP_AGE_S dropped OK")

def _spy(mod, name, calls):
    """Wrap ``mod.name`` so every call's (args, kwargs) is recorded; returns the restore function."""
    orig = getattr(mod, name)

    def wrap(*a, **k):
        calls.append((a, k))
        return orig(*a, **k)

    setattr(mod, name, wrap)
    return lambda: setattr(mod, name, orig)


def test_memory_far_fade_and_round() -> None:
    """S10 merge contract (#344 v7 + #351): the far path's memory layer keeps BOTH the occluder fade (render_memory_far) AND the round
    splats (renderer=): a ceiling point on the camera -> ego line is drawn faded AND round; a solid point is round, as render_memory."""
    import functools

    chase = chase_pose_preset("far", 960, 540)
    c = np.asarray(chase.pos)
    tgt = np.asarray(D.FADE_TARGETS[0])
    ceil_pt = c + 0.5 * (tgt - c)
    wall_pt = ceil_pt + np.array([4.6, 0.0, 0.0])
    obs = np.zeros((540, 960), bool)
    red = np.array([[255, 0, 0]], np.uint8)
    rnd = functools.partial(D.render_round_splats, size_px=2.0)
    assert float(D.occluder_alpha(ceil_pt[None], chase)[0]) < 0.999 <= float(D.occluder_alpha(wall_pt[None], chase)[0]), "precondition"

    def foot(lay):
        ys, xs = np.nonzero(lay.observed)
        assert ys.size > 40, f"precondition: a visible footprint ({ys.size} px)"
        box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        corners = [lay.observed[y, x] for y in (ys.min(), ys.max()) for x in (xs.min(), xs.max())]
        return lay.observed.sum() / box, any(corners)

    one = (np.array([0.4]), np.array([1.0]))
    faded = D.render_memory_far(ceil_pt[None], red, *one, chase, obs, renderer=rnd)
    fill, corner = foot(faded)
    assert fill < 0.86 and not corner, f"faded memory point is drawn round (fill {fill:.3f}, corner {corner})"
    assert int(faded.rgb[faded.observed][:, 0].max()) < 250, "faded memory point is blended (alpha < 1), not opaque red"
    sq = D.render_memory_far(ceil_pt[None], red, *one, chase, obs)
    assert foot(sq)[0] > 0.99, "precondition: without renderer= the faded point is a square tile"
    solid = D.render_memory_far(wall_pt[None], red, *one, chase, obs, renderer=rnd)
    ref = F.render_memory(wall_pt[None], red, *one, chase, obs, renderer=rnd)
    assert np.array_equal(solid.observed, ref.observed) and np.array_equal(solid.rgb, ref.rgb), "solid memory = render_memory(renderer=)"
    assert foot(solid)[0] < 0.86, "solid memory point is round"
    print(f"test_rv_splats: far memory layer faded AND round (fill {fill:.3f}) OK")


def _tick_clip(td: Path, splat_px, pitch_deg: float = 0.0):
    """_lag_clip ready for render_tick (speed, optional ego pitch nose-up)."""
    P, clip, j, V = _lag_clip(td, 0.7)
    a = np.radians(pitch_deg)
    clip.dirs = np.tile([0.0, np.cos(a), np.sin(a)], (len(clip.rows), 1))
    clip.ups = np.tile([0.0, -np.sin(a), np.cos(a)], (len(clip.rows), 1))
    clip.rot = np.stack([P.ego_rot(d, u) for d, u in zip(clip.dirs, clip.ups)])
    for r in clip.rows:
        r["ego"]["speed_mps"] = V
    clip.splat_px = splat_px
    return P, clip, j


def test_preview_layers_wiring() -> None:
    """S11 render_tick wiring (preview level): the sky follows world up of a pitched ego (sky_fill up=), the shadow gets the drawn
    elevated px as blockers, and with splat_px set the memory layer is render_memory_far with the round renderer of that size."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        P, clip, j = _tick_clip(Path(td), 2.0, pitch_deg=8.0)
        chase = P.make_chase(320, 180)
        enh = P.make_enhance(clip)
        sky_c, sh_c, mem_c = [], [], []
        undo = [_spy(F, "sky_fill", sky_c), _spy(F, "shadow_fill", sh_c), _spy(D, "render_memory_far", mem_c)]
        try:
            P.render_tick(clip, j, chase, None, "all", set(), F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
            P.render_tick(clip, j + 1, chase, None, "all", set(), F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
        finally:
            for u in undo:
                u()
        up = clip.rot[j + 1][:, 2]
        assert abs(up[2] - 1.0) > 1e-3, "precondition: ego pitched"
        taken = sky_c[-1][0][1]
        dirs = F.chase_ray_dirs(chase)
        want, flat = ~taken & (dirs @ up >= 0.0), ~taken & (dirs[..., 2] >= 0.0)
        assert (want != flat).sum() > 100, "precondition: pitch moves the horizon"
        assert np.array_equal(enh.last["sky"], want), "sky_fill in render_tick follows world up (ego pitch)"
        bl = sh_c[-1][1].get("blockers")
        assert bl is not None and bl.dtype == bool and bl.any(), "shadow_fill gets the elevated drawn px as blockers"
        assert not (bl & ~enh.last["observed"]).any(), "blockers are drawn px only"
        assert mem_c, "the far path's memory layer is render_memory_far (occluder fade)"
        r = mem_c[-1][1].get("renderer")
        assert r is not None and r.func is D.render_round_splats and r.keywords.get("size_px") == 2.0, r
    with tempfile.TemporaryDirectory() as td:
        P, clip, j = _tick_clip(Path(td), None)
        chase = P.make_chase(320, 180)
        enh = P.make_enhance(clip)
        mem_c = []
        undo = _spy(D, "render_memory_far", mem_c)
        try:
            P.render_tick(clip, j, chase, None, "all", set(), F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
            P.render_tick(clip, j + 1, chase, None, "all", set(), F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
        finally:
            undo()
        assert mem_c and mem_c[-1][1].get("renderer") is None, "dots path: square memory tiles (renderer None)"
    print("test_rv_splats: render_tick sky up= / shadow blockers / memory fade+round renderer OK")


def test_retexture_capture_pose() -> None:
    """S12 pass A samples a lagging cam with the ego pose of its capture: the static wall is visible in it (its own depth agrees);
    with the row pose the depth disagrees by the lag x speed and the cam is never used."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        P, clip, j, V = _lag_clip(Path(td), 0.7)
        cache: dict = {}
        cloud, used = P.gather(clip, j, "all", set(), cache=cache)
        assert "wide" in cache, sorted(cache)
        cache = {"wide": cache["wide"]}  # the lagging cam only
        chase = P.make_chase(320, 180)
        wide = cloud.cam_index == F.RV_FAR_RIG.index("wide")
        sc = F.render_splats(cloud.pts[wide], cloud.cols[wide], cloud.foot[wide], chase)
        assert sc.observed.sum() > 500, "precondition: the wall is drawn"
        k = P.RIG.index("wide")
        _v, _u, col, src = P.retexture(clip, j, chase, sc.depth_m, sc.observed, None, cache)
        hit = float((src == k).mean())
        assert hit > 0.9, f"capture pose: the lagging cam re-textures the static wall ({100 * hit:.1f} % of drawn px)"
        assert np.abs(col[src == k] - 120.0).max() < 2.0, "with its true colour"
        clip.cap_pose = False
        _v, _u, _c, src0 = P.retexture(clip, j, chase, sc.depth_m, sc.observed, None, cache)
        assert float((src0 == k).mean()) < 0.1, "precondition: with the row pose its depth disagrees (not visible)"
    print(f"test_rv_splats: retexture capture pose ({100 * hit:.1f} % from the lagging cam, row pose {100 * float((src0 == k).mean()):.1f} %) OK")


def test_cli_splat_default() -> None:
    """S13 CLI: --far-at-cap defaults to dots (splat_px None; the 2 px round splats skip #344's gap rects + bridge, t160 stripe
    0.093 > 0.02); --splat-px N opts in, --splat-px 0 = dots."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P

    base = ["--clip", "x", "--out", "y", "--start", "0", "--far-at-cap"]
    assert P.splat_px_from_args(P.parse_args(base)) is None, "far path default: dots"
    assert P.splat_px_from_args(P.parse_args(base + ["--splat-px", "2"])) == 2.0
    assert P.splat_px_from_args(P.parse_args(base + ["--splat-px", "0"])) is None
    print("test_rv_splats: CLI splat default dots, --splat-px 2 / 0 OK")


if __name__ == "__main__":
    main()
