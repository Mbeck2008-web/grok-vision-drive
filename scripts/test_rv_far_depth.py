#!/usr/bin/env python3
"""Reality View far depth (Tracer, gvd/rv-far-depth): a far pixel survives net output -> depth source -> unproject -> splat.

Trace result (probes removed): ``rv_far_view.unproject_unbounded`` and ``render_splats`` have no range cut. The far value
is born bad in the depth source: the ``depth_hires`` head gives a far *class* (logit) with no metres for GT >= 250 m, and the
old preview rule drops metres >= 120 m, so far cells became NaN before they reached the unproject.

F1 A metric cell beyond 120 m (180 m) reaches the render at 180 m with ``far_to_cap`` on (fail-first).
F2 A non-sky far-class cell is drawn at the head's far range (250 m) at the right ray (fail-first).
F3 Sky is never drawn, flag on or off; NaN/inf head output makes no point and no NaN.
F4 A far cell below the horizon never goes under the road: it is capped at the ground-plane hit x 1.1 (fail-first).
F5 Default (flag off) is the legacy rule exactly: far / sky / >= 120 m are NaN, the rest is the plain
   inverse-depth upsample; the flag changes only far / >= 120 m pixels.
F6 Constants: the head far class equals ``python.train.depth_hires.FAR_CLASS_M``; cap rules.
F7 Preview driver (``scripts/rv_far_preview.py``): default ``gather`` output is byte-identical to main's (digest pinned
   on main @ 4661094); ``--far-at-cap`` draws non-sky sensor no-return pixels at the sensor far range (fail-first).
F9 near ring, F11 splat footprint (dots not tiles), F12 occluder alpha, F13 faded render, t060 tunnel on clip_015.
F8 Head-ceiling chain: ``depth_hires_targets`` of a GT depth image -> source -> render: far-point count >120 m / >200 m up.
"""
from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402

HW = (96, 128)
MAIN = ((0.0, 1.2, 1.26), 0.0, -2.0, 34.0)
BASE_DIGEST_MAIN_4661094 = "3d86e94f8832b00621e74bb602449d0979ae43e84355fac0e6b72f862e27db17"


def _cam(far_m: float = 1e6):
    pos, yaw, pitch, fov = MAIN
    return camera_from_angles("main", pos, yaw, pitch, fov, HW[1], HW[0], near_m=0.05, far_m=far_m)


def _head(metres: float = 30.0):
    """48x64 head output: ``metres`` everywhere, far logit negative."""
    return np.full((48, 64), metres, np.float32), np.full((48, 64), -6.0, np.float32)


def _render_same_pose(depth: np.ndarray):
    """Splat the source's own points back from its own pose (unbounded far plane): render depth == source depth."""
    cam = _cam()
    rgb = np.full(HW + (3,), 128, np.uint8)
    pts, cols, foot = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1))
    return F.render_splats(pts, cols, foot, cam), pts


def test_far_depth() -> None:
    cam = _cam()
    horizon = int(round(cam.cy - cam.fy * math.tan(math.radians(-MAIN[2]))))  # image row of the true horizon

    # F1: a 180 m metric cell (above the horizon row so no ground cap applies)
    d, lg = _head(30.0)
    d[8:18, 20:44] = 180.0  # a wide 180 m patch (px rows 16..36, cols 40..88 of the 96x128 output)
    r0, c0 = 26, 64
    assert r0 < horizon - 4, (r0, horizon)
    legacy = D.hires_depth_source(d, lg, None, 300.0, HW, cam=cam)
    assert np.isnan(legacy[r0, c0]), "legacy rule drops >= 120 m (the baseline this fixes)"
    on = D.hires_depth_source(d, lg, None, 300.0, HW, cam=cam, far_to_cap=True)
    assert abs(on[r0, c0] - 180.0) < 1.0, on[r0, c0]
    sc, pts = _render_same_pose(on)
    assert sc.observed[r0, c0], "far pixel did not reach the render"
    assert abs(sc.depth_m[r0, c0] - 180.0) / 180.0 < 0.01, sc.depth_m[r0, c0]
    assert int((np.linalg.norm(pts - np.asarray(cam.pos), axis=1) > 120.0).sum()) > 100

    # F2: far-class cell (metres are junk) -> drawn at the head far class 250 m, same ray
    d, lg = _head(30.0)
    d[8:18, 20:44] = 3.0
    lg[8:18, 20:44] = 5.0
    off = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam)
    assert np.isnan(off[r0, c0]), "legacy: far cell is no data"
    on = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True)
    assert abs(on[r0, c0] - D.HEAD_FAR_CLASS_M) < 1e-3, on[r0, c0]
    sc, _ = _render_same_pose(on)
    assert sc.observed[r0, c0] and abs(sc.depth_m[r0, c0] - 250.0) / 250.0 < 0.01, sc.depth_m[r0, c0]
    # a camera whose sensor far plane is 100 m cannot support 250 m: cap just inside it
    on100 = D.hires_depth_source(d, lg, None, 100.0, HW, cam=cam, far_to_cap=True)
    assert abs(on100[r0, c0] - 99.5) < 1e-3

    # F3: sky. Flag off: dropped. Flag on: on the dome (own camera colour), behind every far point; sky_dome_m=None drops it.
    sky = np.zeros(HW, bool)
    sky[18:34, 50:78] = True
    rgb_s = np.zeros(HW + (3,), np.uint8)
    rgb_s[...] = (200, 180, 150)
    rgb_s[sky] = (90, 150, 230)
    o_off = D.hires_depth_source(d, lg, sky, 800.0, HW, cam=cam)
    assert np.isnan(o_off[sky]).all(), "flag off: default behaviour, sky is dropped"
    o_on = D.hires_depth_source(d, lg, sky, 800.0, HW, cam=cam, far_to_cap=True)
    assert np.allclose(o_on[sky], D.SKY_DOME_M), "flag on: sky pixels are on the dome"
    assert D.SKY_DOME_M > 800.0 * D.NO_HIT_FRAC and np.nanmax(o_on[~sky]) < D.SKY_DOME_M, "dome is behind every far point"
    assert np.isnan(D.hires_depth_source(d, lg, sky, 800.0, HW, cam=cam, far_to_cap=True, sky_dome_m=None)[sky]).all()
    scd = F.render_splats(*F.unproject_unbounded(F.SourceFrame(cam=_cam(), rgb=rgb_s, depth_m=o_on, stride=1)), _cam())
    r_s, c_s = 26, 64
    assert scd.observed[r_s, c_s] and abs(scd.depth_m[r_s, c_s] - D.SKY_DOME_M) / D.SKY_DOME_M < 0.01
    assert tuple(scd.rgb[r_s, c_s]) == (90, 150, 230), "the dome keeps the camera's own sky colour"
    # a sky-masked pixel where the head sees a metric surface (30 m) is not trusted as sky: dropped, never on the dome
    sky_m = np.zeros(HW, bool)
    sky_m[60:70, 20:40] = True
    o_m = D.hires_depth_source(d, lg, sky_m, 800.0, HW, cam=cam, far_to_cap=True)
    assert np.isnan(o_m[62:68, 22:38]).all(), "metric surface under a coarse sky block must not go to the dome"
    d2, lg2 = _head(30.0)
    d2[5, 5], d2[6, 6], lg2[7, 7], d2[8, 8] = np.nan, np.inf, np.nan, -3.0
    for flag in (False, True):
        o = D.hires_depth_source(d2, lg2, None, 300.0, HW, cam=cam, far_to_cap=flag)
        assert not np.isinf(o).any() and (o[np.isfinite(o)] > 0).all() and np.nanmax(o) <= (250.0 if flag else 120.0) + 1e-3

    # F3b: optional colour guard: a bright blue-dominant far pixel is sky, a tan one is terrain; metric pixels untouched
    d, lg = _head(30.0)
    d[8:18, 20:44] = 3.0
    lg[8:18, 20:44] = 5.0
    rgb = np.zeros(HW + (3,), np.uint8)
    rgb[...] = (200, 180, 150)  # tan
    rgb[16:26, 40:64] = (150, 190, 235)  # blue sky colour in the left half of the far patch
    g_on = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True, rgb=rgb)
    g_none = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True)
    assert g_on[20, 50] == np.float32(D.SKY_DOME_M) and abs(g_on[26, 80] - 250.0) < 1e-3 and abs(g_none[20, 50] - 250.0) < 1e-3, "guard routes sky-coloured far pixels to the dome"
    assert np.array_equal(g_on[60:], g_none[60:], equal_nan=True), "colour guard touched pixels outside the far patch"
    try:
        D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True, rgb=rgb[:5])
        raise AssertionError("bad rgb shape must raise")
    except ValueError:
        pass

    # F4: far cell below the horizon: ground cap, never under the road
    d, lg = _head(30.0)
    lg[34:46, 20:44] = 5.0  # output rows 68..92: well below the horizon
    on = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True)
    gcap = D.ground_range_cap(cam, HW)
    rr, cc = 80, 64
    assert horizon + 10 < rr and np.isfinite(gcap[rr, cc]) and gcap[rr, cc] < 250.0
    assert abs(on[rr, cc] - gcap[rr, cc]) < 1e-3, (on[rr, cc], gcap[rr, cc])
    far_px = D.resize_bilinear(lg, HW) > 0
    drawn = far_px & np.isfinite(on)  # the near ring around the patch is dropped, the rest is drawn
    assert far_px.sum() > 1000 and drawn.sum() > 500 and (on[drawn] <= gcap[drawn] + 1e-3).all(), "a far cell went under the road"
    assert (on[drawn] > 0).all()

    # F5: default = legacy rule exactly; flag only touches far / >= 120 m pixels
    d, lg = _head(30.0)
    d[10:14, 30:34] = 180.0
    lg[20:24, 10:14] = 5.0
    d[30:34, 50:54] = 60.0
    off = D.hires_depth_source(d, lg, None, 300.0, HW)
    assert D.FAR_DEFAULT is False
    ref = 1.0 / D.resize_bilinear(np.where(lg > 0, 1.0 / 250.0, 1.0 / d), HW)
    ref_drop = (D.resize_bilinear(lg, HW) > 0) | (ref >= 120.0)
    assert np.array_equal(np.isnan(off), ref_drop)
    assert np.allclose(off[~ref_drop], ref[~ref_drop], rtol=1e-5)
    on = D.hires_depth_source(d, lg, None, 300.0, HW, cam=cam, far_to_cap=True)
    assert np.array_equal(on[~ref_drop], off[~ref_drop]), "flag changed a pixel it must not touch"
    on0 = D.hires_depth_source(d, lg, None, 300.0, HW, cam=cam, far_to_cap=True, near_margin_cells=0.0)
    assert np.isfinite(on0[ref_drop]).all() and (on0[ref_drop] > 0).all()
    assert (np.isnan(on[ref_drop]) | (on[ref_drop] > 0)).all() and np.array_equal(on[~ref_drop], on0[~ref_drop])

    # F6: constants and cap rules
    from python.train import depth_hires as H

    assert D.HEAD_FAR_CLASS_M == H.FAR_CLASS_M == 250.0 and D.LEGACY_FAR_M == 120.0
    assert D.depth_cap_m(300.0, 250.0) == 250.0 and abs(D.depth_cap_m(100.0, 250.0) - 99.5) < 1e-9
    assert abs(D.depth_cap_m(800.0) - 655.35) < 1e-9, "uint16 cm saturates at 655.35 m"
    try:
        D.depth_cap_m(0.0)
        raise AssertionError("far_m 0 must raise")
    except ValueError:
        pass
    z, fm = D.far_to_cap(np.array([[1.0, 2.0]], np.float32), np.array([[True, True]]), np.array([[False, True]]), 50.0)
    assert z.tolist() == [[50.0, 2.0]] and fm.tolist() == [[True, False]]

    # F8: head-ceiling chain on a synthetic GT image (uint16 cm): far wall at 400 m, no-hit sky at 250 m+ sentinel
    gt = np.full((480, 640), 3000, np.uint16)  # 30 m
    gt[40:200, 100:400] = 40000  # 400 m surface above the horizon
    gt[:20, :] = 30005  # sensor no-return (sky)
    t = H.depth_hires_targets(gt)
    far_logit = np.where(t["far"] > 0.5, 5.0, -5.0).astype(np.float32)
    sky_full = np.zeros((480, 640), bool)
    sky_full[:20, :] = True
    big = (480, 640)
    legacy = D.hires_depth_source(t["depth_m"], far_logit, sky_full, 300.0, big)
    farc = D.hires_depth_source(t["depth_m"], far_logit, sky_full, 300.0, big, cam=camera_from_angles("main", MAIN[0], MAIN[1], MAIN[2], MAIN[3], 640, 480, far_m=1e6), far_to_cap=True)
    dome_lim = 0.9 * D.SKY_DOME_M
    far_set = np.isfinite(farc) & (farc > 120.0) & (farc < dome_lim)
    n_leg, n_far = int(np.nansum(legacy > 120.0)), int(far_set.sum())
    assert n_leg == 0 and n_far > 30000, (n_leg, n_far)
    assert int((far_set & (farc > 200.0)).sum()) > 30000 and farc[far_set].max() <= D.depth_cap_m(300.0, 250.0) + 1e-3
    assert (farc[:16] == np.float32(D.SKY_DOME_M)).all(), "sky is on the dome, behind the far set"
    assert np.isnan(legacy[:16]).all(), "legacy drops sky"
    print("test_rv_far_depth: depth source OK")


def test_near_ring() -> None:
    cam = _cam()
    # F9 near ring: a far pixel within the margin of a near cell is dropped, one inside the far patch is drawn, margin 0 = old rule
    d, lg = _head(30.0)
    d[8:18, 20:44] = 3.0
    lg[8:18, 20:44] = 5.0
    ring = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True)
    flat = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam, far_to_cap=True, near_margin_cells=0.0)
    assert np.isnan(ring[26, 41]) and np.isfinite(flat[26, 41]), "pixel 1 px inside the patch edge shares a cell with the near wall"
    assert abs(ring[26, 64] - 250.0) < 1e-3 and abs(flat[26, 64] - 250.0) < 1e-3
    assert int(np.isfinite(ring).sum()) < int(np.isfinite(flat).sum())
    off = D.hires_depth_source(d, lg, None, 800.0, HW, cam=cam)
    assert np.isnan(off[26, 64]), "flag off unchanged"

    print("test_rv_far_depth: near ring OK")


def test_far_footprint() -> None:
    from python.viz.reality_view_c import chase_pose_preset

    # F11 footprint: far splats are dots, never tiles; nearer splats and the flag-off path keep their footprint
    chase = chase_pose_preset("far", 960, 540)
    wide = camera_from_angles("wide", (0.0, 1.2, 1.24), 0.0, -8.0, 88.7, 128, 72, near_m=0.05, far_m=1e6)
    dep = np.full((72, 128), 250.0, np.float32)
    pts, cols, foot = F.unproject_unbounded(F.SourceFrame(cam=wide, rgb=np.zeros((72, 128, 3), np.uint8), depth_m=dep, stride=1))
    cz = ((pts - np.asarray(chase.pos)) @ chase.rotation_matrix().T)[:, 2]

    def radius(ft):
        return np.floor(chase.fy * ft / cz * 0.5 + 0.25)

    lim = D.limit_far_foot(foot, pts, chase)
    assert radius(foot).max() >= 3, "uncapped coarse far pixels paint tiles (the defect)"
    assert radius(lim).max() <= D.FAR_SPLAT_MAX_RADIUS_PX and (lim <= foot).all()
    near_pts = np.array([[0.0, 30.0, 1.0]])
    assert np.array_equal(D.limit_far_foot(np.array([9.0]), near_pts, chase), np.array([9.0])), "near points keep their footprint"
    dome = np.array([[0.0, 1000.0, 5.0]])
    cz_d = float(((dome - np.asarray(chase.pos)) @ chase.rotation_matrix().T)[0, 2])
    rd = np.floor(chase.fy * D.limit_far_foot(np.array([50.0]), dome, chase)[0] / cz_d * 0.5 + 0.25)
    assert D.FAR_SPLAT_MAX_RADIUS_PX < rd <= D.DOME_SPLAT_MAX_RADIUS_PX, rd

    # F11b the dome has no pinholes: a wide camera's sky at the dome depth renders gap-free from the chase camera
    wide_full = camera_from_angles("wide", (0.0, 1.2, 1.24), 0.0, -8.0, 88.7, 640, 360, near_m=0.05, far_m=1e6)  # the real wide resolution
    wd = np.full((360, 640), D.SKY_DOME_M, np.float32)
    dp, dc, df = F.unproject_unbounded(F.SourceFrame(cam=wide_full, rgb=np.full((360, 640, 3), 120, np.uint8), depth_m=wd, stride=1))
    sc = D.render_far(dp, dc, df, chase, fade=False)
    rows, cols_ = np.nonzero(sc.observed)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols_.min(), cols_.max()
    inner = sc.observed[r0 + 6:r1 - 5, c0 + 6:c1 - 5]
    assert inner.size > 5000 and inner.all(), f"{int((~inner).sum())} pinholes in the dome"
    print("test_rv_far_depth: footprint OK")


def test_occluder_fade() -> None:
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    # F12 occluder alpha: on the camera -> ego ray < 1, off the rays 1, smooth in between, never a hard delete
    c = np.asarray(chase.pos)
    tgt = np.asarray(D.FADE_TARGETS[0])
    on_ray = c + 0.5 * (tgt - c)
    assert on_ray[2] >= D.FADE_MIN_HEIGHT_M
    a_on = float(D.occluder_alpha(on_ray[None], chase)[0])
    assert a_on < 0.5 and abs(a_on - D.FADE_ALPHA_FLOOR) < 1e-3, a_on
    off_ray = on_ray + np.array([8.0, 0.0, 0.0])
    assert float(D.occluder_alpha(off_ray[None], chase)[0]) == 1.0
    beyond = np.array([[0.0, 300.0, 6.0]])
    assert float(D.occluder_alpha(beyond, chase)[0]) == 1.0, "a point behind every target blocks nothing"
    car = np.array([[0.0, 23.0, 1.2]])  # a lead car just short of the 25 m road target, inside the cone
    assert float(D.occluder_alpha(car, chase)[0]) == 1.0, "cars and other low content never fade"
    road = on_ray.copy()
    road[2] = 0.2
    assert float(D.occluder_alpha(road[None], chase, targets=((0.0, 0.0, 0.2),))[0]) == 1.0, "the road itself never fades"
    u = (tgt - c) / np.linalg.norm(tgt - c)
    side = np.cross(u, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    sweep = np.array([on_ray + side * x for x in np.linspace(0.0, 4.0, 81)])
    al = D.occluder_alpha(sweep, chase)
    assert (np.diff(al) >= -1e-6).all() and al[0] < 0.2 and al[-1] == 1.0, "alpha rises monotonically from the ray to the cone edge"
    assert np.abs(np.diff(al)).max() < 0.12, "smooth, no step"
    assert D.occluder_alpha(np.empty((0, 3)), chase).shape == (0,)

    # F13 render: the faded occluder lets the ego-side point show through; an off-ray point stays opaque
    red, green = np.array([[255, 0, 0]], np.uint8), np.array([[0, 255, 0]], np.uint8)
    behind = tgt + 0.5 * u  # just behind the ego target, on the same ray
    pts2 = np.vstack([on_ray, behind])
    cols2 = np.vstack([red, green])
    foot2 = np.array([1.5, 1.5])
    plain = F.render_splats(pts2, cols2, foot2, chase)
    faded = D.render_far(pts2, cols2, foot2, chase, limit_foot=False)
    u0 = int(np.floor(chase.cx + chase.fx * ((tgt - c) @ chase.rotation_matrix().T)[0] / ((tgt - c) @ chase.rotation_matrix().T)[2]))
    v0 = int(np.floor(chase.cy - chase.fy * ((tgt - c) @ chase.rotation_matrix().T)[1] / ((tgt - c) @ chase.rotation_matrix().T)[2]))
    assert tuple(plain.rgb[v0, u0]) == (255, 0, 0), "opaque: the occluder hides the ego-side point"
    g = int(faded.rgb[v0, u0][1])
    assert g > 150 and faded.rgb[v0, u0][0] < 100 and faded.observed[v0, u0], faded.rgb[v0, u0]
    off_pt = on_ray + np.array([8.0, 0.0, 0.0])
    only = D.render_far(off_pt[None], red, np.array([1.5]), chase, limit_foot=False)
    ref = F.render_splats(off_pt[None], red, np.array([1.5]), chase)
    assert np.array_equal(only.rgb, ref.rgb) and np.array_equal(only.observed, ref.observed), "off-ray points keep alpha 1"
    print("test_rv_far_depth: occluder fade OK")


def test_t060_tunnel() -> None:
    """clip_015 tick 60 (tunnel mouth): far pixels must not come from near surfaces that share a coarse head cell."""
    import cv2

    clip = Path("/workspace/rv-preview/v2src")
    preds_f = Path("/workspace/rv-preview/v2/preds_clip015.npz")
    if not (clip / "gt_eval_only").is_dir() or not preds_f.is_file():
        skip_check("t060 tunnel", "clip_015 recording not on this box")
        return
    import rv_far_depth_eval as E

    src = E.Src("clip015")
    drawn = bad = 0
    for cid in E.CAMS:
        c = src.cams[cid]
        rgb, gt, sky, _true, sent = src.frame(cid, 60)
        metres, far_logit, _t = E.head_output(gt)
        on = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=E.cam_pose(c), far_to_cap=True, rgb=rgb)
        fp = np.isfinite(on) & (on > 120.0) & (on < 0.9 * D.SKY_DOME_M)
        drawn += int(fp.sum())
        bad += int((fp & (gt / 100.0 <= 120.0) & ~sent).sum())
    frac = bad / max(drawn, 1)
    assert drawn > 10000, drawn
    assert frac <= 0.05, f"t060: {bad} of {drawn} far-capped pixels ({frac:.1%}) are near surfaces (GT <= 120 m) pushed out to the cap"
    print(f"test_rv_far_depth: t060 tunnel OK ({bad}/{drawn} = {frac:.1%} near-surface pixels in the far set)")


SLAB_MAX = 0.044   # t060 slab contamination at 9444f4a (865 / 19,792 = 4.37%): must not grow
B_T060_MAX_PCT = 2.90      # t060 exact B, % of the chase frame (9444f4a exact audit 2.896%)
B_OTHER_MAX_PCT = 1.0      # every other audit tick, exact B
B_C017_T130_MAX_PCT = 1.292  # c017 t130, no-regress bound = the 9444f4a exact B (GVD amendment 2026-12-09 8:2x PM)


def _exact_b(clip_name: str, tick: int) -> float:
    """Redesigner's EXACT "seen but dropped" B, % of the chase frame, from his review sheet (scripts/rv_review_sheet.py, copied unchanged
    from gvd/rv-review-sheet @ 744eacd): fresh render + rolling 10 s WorldMemory, black = neither drew; B = black & (raw splat cover | sky-seen)."""
    import tempfile

    import rv_review_sheet as S

    tmp = Path(tempfile.mkdtemp(prefix="rvfd_exactb_"))
    orig_cover = S._cover
    cover_mod = _CoverOnlySplats(None)

    def cover(F, pts, foot, chase, chunk: int = 250_000):
        # raw-cover pass: observed mask only (identical mask, see _CoverOnlySplats)
        cover_mod._F = F
        return orig_cover(cover_mod, pts, foot, chase, chunk)

    try:
        S._cover = cover
        m = S.measure_tick(S._load_head(ROOT), clip_name, tick, tmp)
        return float(m["result"].counts()["pct"]["B"])
    finally:
        S._cover = orig_cover
        shutil.rmtree(tmp, ignore_errors=True)


class _ObservedOnly:
    """Just the observed mask of a splat render (all _cover reads)."""

    __slots__ = ("observed",)

    def __init__(self, observed: np.ndarray) -> None:
        self.observed = observed


class _CoverOnlySplats:
    """Stand-in for rv_far_view inside rv_review_sheet._cover: render_splats computes only observed.

    Same projection, near/far test, centre-pixel test, radius and per-pixel offsets as render_splats; the painter's
    order (lexsort) and the colour / depth / label / height writes only decide which splat wins a pixel, never whether a
    pixel is covered. So observed is identical (checked bit for bit per call on clip015), ~3x cheaper. Every other
    attribute falls through to the real module."""

    def __init__(self, F) -> None:
        self._F = F

    def __getattr__(self, name: str):
        return getattr(self._F, name)

    def render_splats(self, pts, cols, foot_m, chase, *, labels=None, max_radius_px=None):
        F = self._F
        h, w = int(chase.height), int(chase.width)
        obs = np.zeros((h, w), bool)
        p = np.asarray(pts, np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return _ObservedOnly(obs)
        c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
        zc = c[:, 2]
        foot = np.asarray(foot_m, np.float64).reshape(-1)
        with np.errstate(invalid="ignore"):
            ok = np.all(np.isfinite(c), axis=1) & np.isfinite(foot) & (zc > chase.near_m) & (zc <= chase.far_m)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return _ObservedOnly(obs)
        c = c[idx]
        zc = c[:, 2]
        u = np.floor(chase.cx + chase.fx * c[:, 0] / zc).astype(np.int64)
        v = np.floor(chase.cy - chase.fy * c[:, 1] / zc).astype(np.int64)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx, u, v, zc = idx[inside], u[inside], v[inside], zc[inside]
        if idx.size == 0:
            return _ObservedOnly(obs)
        size = chase.fy * foot[idx] / zc
        rmax = int(F.RV_FAR_MAX_SPLAT_RADIUS_PX if max_radius_px is None else max_radius_px)
        rad = np.clip(np.floor(size * 0.5 + 0.25), 0, rmax).astype(np.int64)
        for r in np.unique(rad):
            sel = np.nonzero(rad == r)[0]
            ur, vr = u[sel], v[sel]
            for dy in range(-int(r), int(r) + 1):
                yy = vr + dy
                oky = (yy >= 0) & (yy < h)
                for dx in range(-int(r), int(r) + 1):
                    xx = ur + dx
                    k = oky & (xx >= 0) & (xx < w)
                    obs[yy[k], xx[k]] = True
        return _ObservedOnly(obs)


def _exact_b_job(job: tuple[str, int]) -> float:
    return _exact_b(*job)


def _exact_b_all(jobs: list[tuple[str, int]]) -> list[float]:
    """``_exact_b`` for every (clip, tick), same order. Each tick is an independent ``measure_tick`` (own Src / Clip /
    WorldMemory / tmp dir, no RNG, no shared state), ~75 s single-threaded: 5 in a row were the whole 300 s suite budget.
    Forked workers compute the same numbers in parallel; without fork (Windows) it falls back to the serial loop."""
    if len(jobs) < 2 or "fork" not in multiprocessing.get_all_start_methods():
        return [_exact_b(*j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor

    workers = max(1, min(len(jobs), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as ex:
        return list(ex.map(_exact_b_job, jobs))


def test_t060_dropped_and_slab() -> None:
    """#344 AC (GVD decision (b) + amendment 2026-12-09 8:2x PM), all B = Redesigner's EXACT B (no stride proxy):
    t060 exact B <= 2.90% AND slab contamination <= 4.4%; c017 t130 exact B <= 1.292% (no-regress at 9444f4a);
    clip015 t110 / t160 / t200 and c017 t240 exact B <= 1.0%.
    AC CHANGE: the earlier 1.0% t060 target is gone. Oracle ablations (v6): fixing every wrong-depth pixel at 48x64-cell resolution only
    reaches B 1.48%; B 0.40% needs full-frame (per-pixel) GT depth. Head = the GT stand-in, so every number is an upper bound."""
    if not (Path("/workspace/rv-preview/v2src/gt_eval_only").is_dir() and Path("/workspace/rv-preview/v2/preds_clip015.npz").is_file()):
        skip_check("t060 dropped+slab", "clip_015 recording not on this box")
        return
    import rv_far_depth_eval as E

    slab = E.contamination(E.Src("clip015"), 60)
    present = []
    for name, tick, bound in (("clip015", 110, B_OTHER_MAX_PCT), ("clip015", 160, B_OTHER_MAX_PCT), ("clip015", 200, B_OTHER_MAX_PCT),
                              ("c017", 130, B_C017_T130_MAX_PCT), ("c017", 240, B_OTHER_MAX_PCT)):
        if name not in E.CLIPS or not E.CLIPS[name]["dir"].is_dir():
            skip_check(f"{name} t{tick} exact B", "clip not on this box")
            continue
        present.append((name, tick, bound))
    b60, *b_rest = _exact_b_all([("clip015", 60)] + [(n, t) for n, t, _b in present])
    print(f"test_rv_far_depth: t060 exact B {b60:.3f}%  slab {slab['bad']}/{slab['drawn']} = {slab['frac']:.2%}")
    assert slab["frac"] <= SLAB_MAX, f"t060 slab contamination {slab['frac']:.2%} > {SLAB_MAX:.1%}"
    assert b60 <= B_T060_MAX_PCT, f"t060 exact B {b60:.3f}% > {B_T060_MAX_PCT}%"
    seen = []
    for (name, tick, bound), bv in zip(present, b_rest, strict=True):
        seen.append(f"{name} t{tick} {bv:.3f}% (bound {bound}%)")
        assert bv <= bound, f"{name} t{tick}: exact B {bv:.3f}% > {bound}%"
    print("test_rv_far_depth: exact B OK: t060 %.3f%%; " % b60 + "; ".join(seen))


def test_tunnel_fade_gate() -> None:
    """v7: Redesigner's pre-registered tunnel gate (scripts/rv_tunnel_fade.py, thresholds unchanged) on this checkout's own composite:
    (a) ceiling alpha <= 0.10 inside the camera->target cones (fresh AND memory layer), (b) walls outside the cones unchanged,
    (c) the sky past the portal still drawn."""
    import rv_tunnel_fade as T

    assert T.main(["--variant", "head"]) == 0, "tunnel fade gate failed (see the printed (a)/(b)/(c) lines)"
    print("test_rv_far_depth: tunnel fade gate OK")


def test_memory_fade() -> None:
    """v7: the memory layer gets the occluder fade (it was drawn opaque), through ``render_memory_far``; default render_memory untouched."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    c = np.asarray(chase.pos)
    tgt = np.asarray(D.FADE_TARGETS[0])
    u = (tgt - c) / np.linalg.norm(tgt - c)
    ceil_pt = c + 0.5 * (tgt - c)  # ceiling on the camera -> ego ray (z >= 2.5)
    assert ceil_pt[2] >= D.FADE_MIN_HEIGHT_M
    road_pt = tgt + 0.3 * u  # just behind the ego target, same ray
    wall_pt = ceil_pt + np.array([4.6, 0.0, 0.0])  # beside the cone: untouched
    pts = np.vstack([ceil_pt, road_pt, wall_pt])
    cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    foot = np.full(3, 0.4)
    age = np.array([1.0, 1.0, 1.0])
    obs = np.zeros((int(chase.height), int(chase.width)), bool)
    rot = chase.rotation_matrix().T @ (tgt - c)
    u0, v0 = int(chase.cx + chase.fx * rot[0] / rot[2]), int(chase.cy - chase.fy * rot[1] / rot[2])
    plain = F.render_memory(pts, cols, foot, age, chase, obs)
    faded = D.render_memory_far(pts, cols, foot, age, chase, obs)
    assert tuple(plain.rgb[v0, u0]) == (255, 0, 0), "opaque memory: the ceiling hides what is behind it (the defect)"
    assert faded.observed[v0, u0] and faded.rgb[v0, u0][1] > 200 and faded.rgb[v0, u0][0] < 40, faded.rgb[v0, u0]
    # nothing in a cone: identical to render_memory (default path), also with fade off
    solid_pts = np.vstack([wall_pt, road_pt])
    ref = F.render_memory(solid_pts, cols[[2, 1]], foot[:2], age[:2], chase, obs)
    for got in (D.render_memory_far(solid_pts, cols[[2, 1]], foot[:2], age[:2], chase, obs), D.render_memory_far(pts, cols, foot, age, chase, obs, fade=False)):
        assert got.rgb.shape == ref.rgb.shape
    same = D.render_memory_far(solid_pts, cols[[2, 1]], foot[:2], age[:2], chase, obs)
    assert np.array_equal(same.rgb, ref.rgb) and np.array_equal(same.observed, ref.observed) and np.array_equal(same.label, ref.label)
    off = D.render_memory_far(pts, cols, foot, age, chase, obs, fade=False)
    assert np.array_equal(off.rgb, plain.rgb) and np.array_equal(off.observed, plain.observed)
    # the plateau: ceiling within the core is ~floor, outside the lateral cap and the wall stay 1
    assert float(D.occluder_alpha(wall_pt[None], chase)[0]) == 1.0, "a wall 4.6 m off the centre line is outside the fade radius"
    assert D.FADE_MAX_RADIUS_M < 4.5 and D.FADE_LATERAL_MAX_RADIUS_M <= 2.0 + 1e-9
    print("test_rv_far_depth: memory fade OK")


def test_preview_driver() -> None:
    try:
        import cv2
    except ImportError:  # pragma: no cover
        skip_check("rv_far_depth driver", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as T

    tmp = Path(tempfile.mkdtemp(prefix="rvfd_"))
    try:
        clip_dir = T.build_clip(tmp)
        for f in clip_dir.rglob("*_depth/000/*.png"):  # rows 9-10: non-sky pixels with the sensor no-return value
            d = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            d[9:11, :] = int(T.FAR_M * 100)
            assert cv2.imwrite(str(f), d)
        for f in clip_dir.rglob("*_sem/000/*.png"):
            s = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            s[9:11, :] = T.NATURE
            assert cv2.imwrite(str(f), s)
        clip = P.Clip(clip_dir)
        road = P.road_classes(clip.sem)
        assert getattr(clip, "far_at_cap", None) is False, "default must be OFF"
        h = hashlib.sha256()
        for i in (3, 5):
            c, _ = P.gather(clip, i, "all", road)
            for a in (c.pts, c.cols, c.foot):
                h.update(np.ascontiguousarray(a).tobytes())
        assert h.hexdigest() == BASE_DIGEST_MAIN_4661094, "default gather output changed vs main"

        base, _ = P.gather(clip, 3, "all", road)
        clip_f = P.Clip(clip_dir, far_at_cap=True)
        far, _ = P.gather(clip_f, 3, "all", road)
        extra = far.pts.shape[0] - base.pts.shape[0]
        assert extra == 8 * 2 * T.W, extra  # every non-sky no-return pixel of every cam (2 rows x W x 8 cams)
        cap = D.depth_cap_m(T.FAR_M)
        new = far.pts[np.argsort(far.pts[:, 1])]  # extra points only: those not in the base cloud
        base_set = {tuple(np.round(p, 5)) for p in base.pts}
        added = np.array([p for p in far.pts if tuple(np.round(p, 5)) not in base_set])
        assert len(added) == extra and new is not None
        assert (added[:, 2] > -0.5).all(), "no-return pixels below the horizon went under the road"
        assert float(np.linalg.norm(added, axis=1).max()) <= cap * 1.05 + 3.0
        # the opt-in render path: render_far is used with the flag, never without it (default render unchanged)
        calls: list[int] = []
        real = D.render_far

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)

        D.render_far = spy
        try:
            road2 = P.road_classes(clip_f.sem)
            _img, mf = P.render_tick(clip_f, 3, P.make_chase(64, 36), None, "all", road2, "green", 10.0)
            assert len(calls) == 1 and mf["points"] > 0 and mf["rgb_finite"], (calls, mf["points"])
            P.render_tick(clip, 3, P.make_chase(64, 36), None, "all", road, "green", 10.0)
            assert len(calls) == 1, "default render must not use render_far"
        finally:
            D.render_far = real
        # sky pixels with the no-return value stay dropped
        assert far.pts.shape[0] == base.pts.shape[0] + extra and (far.labels != T.SKY).all()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_far_depth: driver OK")


# ---------------------------------------------------------------------------------------------------------------- v3
SKY = (140, 190, 250)  # a clear-sky colour (B well above any guard)
HEAD_HW = (480, 640)  # 10-px head cells (48 x 64)


def test_pixel_sky() -> None:
    """V3-1 pixel-level sky: a sky-masked pixel in a metric cell gets the dome iff its own colour is sky (next to real sky);
    everything else in the coarse block keeps the head's metric surface. No hole, and no near surface thrown to the dome."""
    cam = camera_from_angles("main", (0.0, 1.2, 1.26), 0.0, -2.0, 34.0, 640, 480, near_m=0.05, far_m=1e6)
    d = np.full((48, 64), 30.0, np.float32)
    lg = np.full((48, 64), -6.0, np.float32)
    lg[:24] = 6.0  # rows 0..239 are far-class sky
    rgb = np.empty(HEAD_HW + (3,), np.uint8)
    rgb[:] = (120, 90, 60)  # brown surface
    rgb[:245] = SKY  # the true sky/surface edge is at row 245, inside the metric cell row 24 (px 240..249)
    # a bright-blue wall deep inside the metric area, under a coarse sky block but far from any far cell
    rgb[400:440, 100:200] = SKY
    sky = np.zeros(HEAD_HW, bool)
    sky[:260] = True  # the net's coarse mask over-extends 15 px below the edge
    sky[400:440, 100:200] = True
    on = D.hires_depth_source(d, lg, sky, 800.0, HEAD_HW, cam=cam, far_to_cap=True, rgb=rgb)
    dome = lambda a: np.isfinite(a) & (a >= 0.9 * D.SKY_DOME_M)  # noqa: E731
    edge = on[240:245, 20:620]  # sky-coloured pixels in the metric cell: they are sky
    assert dome(edge).mean() > 0.95, f"sky pixels in a metric cell must reach the dome, got {dome(edge).mean():.2f}"
    surf = on[252:259, 20:620]  # brown pixels under the coarse block: the head's metric surface, not a hole, not the dome
    assert np.isfinite(surf).all() and not dome(surf).any() and (np.abs(surf - 30.0) < 6.0).all(), "surface under a coarse sky block must keep its metric depth"
    wall = on[405:435, 110:190]
    assert np.isfinite(wall).all() and not dome(wall).any() and (np.abs(wall - 30.0) < 1.0).all(), "a sky-coloured near wall far from real sky must not be thrown onto the dome"
    print("test_rv_far_depth: pixel sky OK")


def _chase_pts(chase, rows, cols, depth: float):
    """World points on the chase camera's pixel rays at planar depth ``depth`` for rows x cols (pixel centres)."""
    rot = chase.rotation_matrix()
    v, u = np.meshgrid(np.asarray(rows), np.asarray(cols), indexing="ij")
    xn, yn = (u.ravel() + 0.5 - chase.cx) / chase.fx, -(v.ravel() + 0.5 - chase.cy) / chase.fy
    dirs = xn[:, None] * rot[0][None] + yn[:, None] * rot[1][None] + rot[2][None]  # camera -> world is rot.T (rotation_matrix is world -> camera)
    return np.asarray(chase.pos)[None] + depth * dirs


def test_gap_close() -> None:
    """V3-2 dome <-> ground band: unobserved pixels between the dome and the terrain below it are closed with the far ring's colour
    (backdrop at dome depth); the dome continues up to the frame top; nothing is invented below the ground or above bare terrain."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    rows_dome, cols_all = np.arange(20, 80), np.arange(0, 960)
    rows_ter, cols_ter = np.arange(160, 300), np.arange(150, 800)
    p_dome = _chase_pts(chase, rows_dome, cols_all, D.SKY_DOME_M)
    p_ter = _chase_pts(chase, rows_ter, cols_ter, 60.0)
    pts = np.vstack([p_dome, p_ter])
    cols = np.vstack([np.tile(np.array(SKY, np.uint8), (len(p_dome), 1)), np.tile(np.array([200, 170, 120], np.uint8), (len(p_ter), 1))])
    foot = np.concatenate([np.full(len(p_dome), 2.0 * D.SKY_DOME_M / chase.fy), np.full(len(p_ter), 2.0 * 60.0 / chase.fy)])
    sc = D.render_far(pts, cols, foot, chase, close_gaps=True)  # v4: the v3 fill is opt-in
    assert sc.observed[25:75, 20:940].all(), "precondition: the dome itself is drawn"
    band = sc.observed[90:150, 200:760]
    assert band.all(), f"{int((~band).sum())} of {band.size} px empty between dome and terrain"
    assert (sc.rgb[90:150, 200:760].max(2) > 40).all(), "closed band must not be black"
    assert (sc.depth_m[90:150, 200:760] >= 0.9 * D.SKY_DOME_M).all(), "closed band is backdrop (dome depth)"
    assert not sc.observed[420:540, 200:760].any(), "nothing is invented below the ground"
    # terrain with no dome above is not a sky gap: columns 0..59 have terrain only (the dome points above are not in those columns)
    cols_nodome = np.arange(0, 60)
    p2 = _chase_pts(chase, np.arange(160, 300), cols_nodome, 60.0)
    sc2 = D.render_far(p2, np.tile(np.array([200, 170, 120], np.uint8), (len(p2), 1)), np.full(len(p2), 2.0 * 60.0 / chase.fy), chase, close_gaps=True)
    assert not sc2.observed[0:150, 0:60].any(), "no dome above bare terrain: nothing invented"
    print("test_rv_far_depth: gap close OK")


def test_fade_v3() -> None:
    """V3-3 fade: alpha ~0 on the camera -> ego ray, a wide soft falloff, 1 at the cone edge; lead car (low) stays opaque."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    c = np.asarray(chase.pos)
    tgt = np.asarray(D.FADE_TARGETS[2])  # the 25 m road target
    u = (tgt - c) / np.linalg.norm(tgt - c)
    mid = c + 0.5 * (tgt - c)
    assert mid[2] >= D.FADE_MIN_HEIGHT_M
    side = np.array([1.0, 0.0, 0.0])  # u has no x component: a sideways offset is exactly the distance from the ray (and keeps the height)
    assert abs(u[0]) < 1e-12
    at = lambda off: float(D.occluder_alpha((mid + side * off)[None], chase, targets=(tgt,))[0])  # noqa: E731
    assert at(0.0) <= 0.05, f"on the ray alpha must be ~0, got {at(0.0):.3f}"
    assert at(1.0) < 0.35, f"1 m off the ray is still mostly faded, got {at(1.0):.3f}"
    assert 0.2 < at(2.6) < 0.9, f"wide soft falloff: 2.6 m off the ray alpha {at(2.6):.3f}"
    assert at(8.0) == 1.0
    sweep = np.array([at(x) for x in np.linspace(0.0, 6.0, 121)])
    assert (np.diff(sweep) >= -1e-6).all() and np.abs(np.diff(sweep)).max() < 0.06, "monotone and smooth"
    car = np.array([[0.0, 23.0, 1.2]])
    assert float(D.occluder_alpha(car, chase)[0]) == 1.0, "lead car stays opaque"
    edge = np.array([[3.0, 8.0, 3.6]])  # ceiling above the lane edge, between the camera and the road ahead
    assert float(D.occluder_alpha(edge, chase)[0]) < 0.3, "the lane edges and the far road (100 m) are part of the line of sight"
    on100 = np.asarray(chase.pos) + (np.array(D.FADE_TARGETS[4]) - np.asarray(chase.pos)) * (74.0 / 114.0)  # on the ray to the 100 m road point, y = 60
    assert on100[2] >= D.FADE_MIN_HEIGHT_M and float(D.occluder_alpha(on100[None], chase)[0]) < 0.1, "the 100 m road point is part of the line of sight"
    assert float(D.occluder_alpha(np.array([[9.0, 90.0, 3.0]]), chase)[0]) == 1.0, "far trees beside the road: the cone stops widening (max radius)"
    assert float(D.occluder_alpha(np.array([[12.0, 8.0, 3.6]]), chase)[0]) == 1.0, "a wall 12 m to the side blocks nothing"
    # a faded occluder on the ray leaves (almost) only what is behind it
    red, green = np.array([[255, 0, 0]], np.uint8), np.array([[0, 255, 0]], np.uint8)
    behind = tgt + 0.5 * u
    r = D.render_far(np.vstack([mid, behind]), np.vstack([red, green]), np.array([1.5, 1.5]), chase, limit_foot=False)
    rot = chase.rotation_matrix().T @ (tgt - c)
    u0, v0 = int(chase.cx + chase.fx * rot[0] / rot[2]), int(chase.cy - chase.fy * rot[1] / rot[2])
    assert r.rgb[v0, u0][0] <= 20 and r.rgb[v0, u0][1] >= 230, f"occluder on the ray must be ~invisible, got {r.rgb[v0, u0]}"
    print("test_rv_far_depth: fade v3 OK")


def test_fog_guard() -> None:
    """V3-4 adaptive sky guard: hazy terrain (B=170) in a bright-sky frame is far surface, not sky; the same B in a dim-sky frame is sky."""
    cam = camera_from_angles("main", (0.0, 1.2, 1.26), 0.0, -2.0, 34.0, 640, 480, near_m=0.05, far_m=1e6)
    d = np.full((48, 64), 30.0, np.float32)
    lg = np.full((48, 64), 6.0, np.float32)  # the whole head is far-class
    far_hw = (480, 640)

    def frame(sky_rgb, haze_rgb):
        rgb = np.empty(far_hw + (3,), np.uint8)
        rgb[:] = sky_rgb
        rgb[300:420, 100:540] = haze_rgb  # far terrain the net did NOT mask as sky
        sky = np.zeros(far_hw, bool)
        sky[:300] = True  # the net's sky mask: 300 rows of seeds
        return D.hires_depth_source(d, lg, sky, 800.0, far_hw, cam=cam, far_to_cap=True, rgb=rgb)

    bright = frame((140, 190, 250), (150, 160, 170))
    hz = bright[320:400, 120:520]
    assert np.isfinite(hz).all() and (hz < 0.9 * D.SKY_DOME_M).all(), "hazy far terrain in a bright-sky frame must be drawn at the far range, not on the dome"
    dim = frame((120, 150, 175), (150, 160, 170))
    hz2 = dim[320:400, 120:520]
    assert np.isfinite(hz2).all() and (hz2 >= 0.9 * D.SKY_DOME_M).all(), "in a dim-sky frame the same colour is sky: dome"
    print("test_rv_far_depth: fog guard OK")


# ---------------------------------------------------------------------------------------------------------------- v4
def _dome_footprint_check(P, C, FT, chase):
    """Dome pixels of the full render that lie outside the (dilated) footprint of the cameras' own sky-ray points."""
    zc = (P - np.asarray(chase.pos)) @ chase.rotation_matrix().T[:, 2]
    is_dome = zc > 0.9 * D.SKY_DOME_M
    foot_only = D.render_far(P[is_dome], C[is_dome], FT[is_dome], chase, fade=False, close_gaps=False)
    full = D.render_far(P, C, FT, chase)
    dome_full = full.observed & (full.depth_m >= 0.9 * D.SKY_DOME_M)
    near = foot_only.observed.copy()
    for _ in range(3):  # dilate the footprint by 3 px (the dome splat radius is capped at 3)
        n = near.copy()
        n[1:] |= near[:-1]; n[:-1] |= near[1:]; n[:, 1:] |= near[:, :-1]; n[:, :-1] |= near[:, 1:]
        near = n
    return int(dome_full.sum()), int((dome_full & ~near).sum()), full


def test_dome_footprint() -> None:
    """V4-1: the dome exists only where a camera ray saw sky. No row-sky fill of empty pixels above the horizon, and a tunnel ceiling
    has no dome above it: dome pixels outside the footprint of the cameras' sky-ray points are ~0 (clip_015 t060 + a synthetic window)."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    # synthetic: a sky window (rows 60..90, cols 400..560) and a ceiling (rows 100..140) below it: nothing above the window is dome
    win = _chase_pts(chase, np.arange(60, 90), np.arange(400, 560), D.SKY_DOME_M)
    ter = _chase_pts(chase, np.arange(100, 300), np.arange(300, 660), 40.0)
    P = np.vstack([win, ter])
    C = np.vstack([np.tile(np.array(SKY, np.uint8), (len(win), 1)), np.tile(np.array([90, 90, 90], np.uint8), (len(ter), 1))])
    FT = np.concatenate([np.full(len(win), 2.0 * D.SKY_DOME_M / chase.fy), np.full(len(ter), 2.0 * 40.0 / chase.fy)])
    n, out, full = _dome_footprint_check(P, C, FT, chase)
    assert n > 1000 and out == 0, f"synthetic window: {out} of {n} dome px outside the sky-ray footprint"
    assert not (full.observed[0:50, :] & (full.depth_m[0:50, :] >= 0.9 * D.SKY_DOME_M)).any(), "nothing above the window is dome"

    import cv2  # noqa: F401

    clip = Path("/workspace/rv-preview/v2src")
    if not (clip / "gt_eval_only").is_dir() or not Path("/workspace/rv-preview/v2/preds_clip015.npz").is_file():
        skip_check("dome footprint t060", "clip_015 recording not on this box")
        return
    import rv_far_depth_eval as E

    src = E.Src("clip015")
    Pl, Cl, Fl = [], [], []
    for cid in E.CAMS:
        c = src.cams[cid]
        rgb, gt, sky, _t, _s = src.frame(cid, 60)
        metres, far_logit, _h = E.head_output(gt)
        cam = E.cam_pose(c)
        dep = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, far_to_cap=True, rgb=rgb)
        p, cl, ft = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=dep, stride=1))
        Pl.append(p), Cl.append(cl), Fl.append(ft)
    n, out, full = _dome_footprint_check(np.vstack(Pl), np.vstack(Cl), np.concatenate(Fl), chase)
    assert n > 1000, n
    assert out <= 0.005 * n, f"t060: {out} of {n} dome px ({out / n:.1%}) are outside the footprint of the cameras' sky rays (filled, not seen)"
    print(f"test_rv_far_depth: dome footprint OK (synthetic window; t060 {out}/{n} outside)")


def test_no_stretch() -> None:
    """V4-2a: a splat above the ground is never stretched into a tile (its footprint stays a few pixels); the ground keeps its
    grazing-angle stretch so the road stays contiguous; the default render fills nothing between dome and terrain."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    col = np.array([[200, 170, 120]], np.uint8)
    tree = np.array([[0.0, 30.0, 4.0]])  # canopy 4 m above the ground, a depth-edge splat with a 20 m footprint
    r = D.render_far(tree, col, np.array([20.0]), chase, fade=False)
    assert 0 < int(r.observed.sum()) <= 49, f"elevated splat covers {int(r.observed.sum())} px (limit 7x7 = 49)"
    road = np.array([[0.0, 30.0, 0.0]])
    r2 = D.render_far(road, col, np.array([20.0]), chase, fade=False)
    assert int(r2.observed.sum()) > 200, "the ground keeps its grazing-angle footprint"

    rows_dome, rows_ter = np.arange(20, 80), np.arange(160, 300)
    p_dome = _chase_pts(chase, rows_dome, np.arange(0, 960), D.SKY_DOME_M)
    p_ter = _chase_pts(chase, rows_ter, np.arange(150, 800), 60.0)
    pts = np.vstack([p_dome, p_ter])
    cols = np.vstack([np.tile(np.array(SKY, np.uint8), (len(p_dome), 1)), np.tile(np.array([200, 170, 120], np.uint8), (len(p_ter), 1))])
    foot = np.concatenate([np.full(len(p_dome), 2.0 * D.SKY_DOME_M / chase.fy), np.full(len(p_ter), 2.0 * 60.0 / chase.fy)])
    sc = D.render_far(pts, cols, foot, chase)
    assert sc.observed[25:75, 20:940].all(), "precondition: the dome is drawn"
    assert not sc.observed[95:150, 200:760].any(), "default: the band between dome and terrain stays empty (no blend fill)"
    assert not sc.observed[0:15, 100:900].any(), "default: no row-sky fill above the dome"
    print("test_rv_far_depth: no stretch / no fill OK")


def _kw(fn, **kw) -> dict:
    """Optional render_far kwargs the module under test supports (so these tests also run, and fail on behaviour, against v4)."""
    import inspect

    ok = set(inspect.signature(fn).parameters)
    return {k: v for k, v in kw.items() if k in ok}


def _chain_nbr(n: int, links) -> np.ndarray:
    """(n, 4) neighbour table [next row, prev row, next col, prev col] for a vertical chain of n points; ``links`` = indices i whose i->i+1 link exists."""
    nb = np.full((n, 4), -1, np.int32)
    for i in links:
        nb[i, 0] = i + 1
        nb[i + 1, 1] = i
    return nb


def test_row_gaps() -> None:
    """V5-2: an elevated surface is filled exactly to the next source row (no stripes); a depth discontinuity between neighbouring
    source rows is NOT bridged (the gap stays empty); the stripe metric on clip_015 t160 is low."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    rows = np.arange(100, 191, 10)  # 10 source rows, 10 chase px apart
    col = np.tile(np.array([[200, 170, 120]], np.uint8), (len(rows), 1))
    p = _chase_pts(chase, rows, [480], 40.0)
    assert (p[:, 2] >= 1.0).all(), "precondition: the chain is above the ground"
    ft = np.full(len(rows), 1.0)  # a source pixel's footprint (m)
    nb = _chain_nbr(len(rows), range(len(rows) - 1))
    sc = D.render_far(p, col, ft, chase, fade=False, **_kw(D.render_far, neighbours=nb))
    col480 = sc.observed[rows[0]:rows[-1] + 1, 480]
    assert col480.all(), f"continuous surface: {int((~col480).sum())} empty rows between source rows 100..190 (stripes)"
    # discontinuity: the link between source row 4 and 5 jumps from 40 m to 100 m behind: the gap is left alone
    pf = p.copy()
    pf[5:] = _chase_pts(chase, rows[5:], [480], 100.0)
    nb2 = _chain_nbr(len(rows), [i for i in range(len(rows) - 1)])
    sc2 = D.render_far(pf, col, ft, chase, fade=False, **_kw(D.render_far, neighbours=nb2, bridge_gaps=False))
    mid = sc2.observed[rows[4] + 3:rows[5] - 2, 480]
    assert not mid.any(), f"depth edge (40 m -> 100 m between neighbouring rows): {int(mid.sum())} px of the gap were bridged"
    assert sc2.observed[rows[4], 480] and sc2.observed[rows[5], 480], "the source rows themselves are drawn"
    # the disocclusion bridge (a soft, farther-side-coloured fade across a range step) never paints a depth edge as opaque surface
    sc3 = D.render_far(pf, col, ft, chase, fade=False, **_kw(D.render_far, neighbours=nb2))
    bridged = sc3.rgb[rows[4] + 3:rows[5] - 2, 480].astype(int)[sc3.observed[rows[4] + 3:rows[5] - 2, 480]]
    assert (np.abs(bridged - col[0][None].astype(int)).max(axis=1) >= 15).all(), "a bridge across a depth step is faded, never an opaque copy of the surface"

    import cv2  # noqa: F401

    clip = Path("/workspace/rv-preview/v2src")
    if not (clip / "gt_eval_only").is_dir() or not Path("/workspace/rv-preview/v2/preds_clip015.npz").is_file():
        skip_check("row gaps t160", "clip_015 recording not on this box")
        return
    import rv_far_depth_eval as E

    P, C, FT, nbr = _real_cloud(E, 160)
    full = D.render_far(P, C, FT, chase, **_kw(D.render_far, neighbours=nbr))
    m = E.stripe_metric(full)
    assert m["elevated_px"] > 50000, m
    assert m["stripe_frac"] <= 0.02, f"t160 stripe metric {m['stripe_frac']:.4f} (stripe px {m['stripe_px']} of {m['elevated_px']} elevated px) > 0.02"
    print(f"test_rv_far_depth: row gaps OK (t160 stripe_frac {m['stripe_frac']:.4f}, v3 0.0000, v4 0.0794)")


def _real_cloud(E, tick: int):
    """clip_015 points / colours / footprints of the three front cameras at ``tick`` (+ the source-grid neighbour table when the module has one)."""
    src = E.Src("clip015")
    Pl, Cl, Fl, Nl = [], [], [], []
    off = 0
    for cid in E.CAMS:
        c = src.cams[cid]
        rgb, gt, sky, _t, _s = src.frame(cid, tick)
        metres, far_logit, _h = E.head_output(gt)
        cam = E.cam_pose(c)
        dep = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, far_to_cap=True, rgb=rgb)
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=dep, stride=1)
        p, cl, ft = F.unproject_unbounded(view)
        Pl.append(p), Cl.append(cl), Fl.append(ft)
        if hasattr(D, "source_neighbours"):
            nb = D.source_neighbours(view)
            Nl.append(np.where(nb >= 0, nb + off, -1).astype(np.int32))
        off += len(p)
    return np.vstack(Pl), np.vstack(Cl), np.concatenate(Fl), (np.vstack(Nl) if Nl else None)


def test_sky_inpaint() -> None:
    """V5-3: an empty pixel above the horizon that is enclosed by dome (dome above it in its column, dome left and right of it in its
    row) takes the nearest sky colour of its row; nothing outside that footprint is ever filled (open notches, above the dome, beside it)."""
    from python.viz.reality_view_c import chase_pose_preset

    chase = chase_pose_preset("far", 960, 540)
    hz = F.horizon_v(chase)
    sky_rows, sky_cols = np.arange(30, 121), np.arange(300, 701)
    p_sky = _chase_pts(chase, sky_rows, sky_cols, D.SKY_DOME_M)
    rr, cc = np.meshgrid(sky_rows, sky_cols, indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    hole = (rr >= 60) & (rr <= 100) & (cc >= 450) & (cc <= 550)  # enclosed hole (terrain below it)
    notch = (rr >= 60) & (rr <= 100) & (cc <= 330)  # open to the left: no dome beyond it
    keep = ~hole & ~notch
    p_sky = p_sky[keep]
    p_ter = _chase_pts(chase, np.arange(101, 161), np.arange(300, 701), 40.0)
    assert 161 < hz + 5 and 100 < hz, "precondition: the test rows are above the horizon"
    P = np.vstack([p_sky, p_ter])
    C = np.vstack([np.tile(np.array(SKY, np.uint8), (len(p_sky), 1)), np.tile(np.array([90, 90, 90], np.uint8), (len(p_ter), 1))])
    FT = np.concatenate([np.full(len(p_sky), 2.0 * D.SKY_DOME_M / chase.fy), np.full(len(p_ter), 2.0 * 40.0 / chase.fy)])
    sc = D.render_far(P, C, FT, chase, fade=False)
    inner = sc.observed[63:98, 455:546]
    assert inner.all(), f"enclosed hole: {int((~inner).sum())} of {inner.size} px left empty"
    d = np.abs(sc.rgb[63:98, 455:546].astype(int) - np.array(SKY)[None, None]).max()
    assert d <= 6, f"the hole takes the sky colour (max channel error {d})"
    assert not sc.observed[0:25, 300:700].any(), "nothing above the dome is filled"
    assert not sc.observed[63:98, 305:326].any(), "the notch that is open to the left (no dome beside it) is not filled"
    assert not sc.observed[40:110, 720:800].any(), "nothing beside the dome is filled"

    import cv2  # noqa: F401

    clip = Path("/workspace/rv-preview/v2src")
    if not (clip / "gt_eval_only").is_dir() or not Path("/workspace/rv-preview/v2/preds_clip015.npz").is_file():
        skip_check("sky inpaint t160", "clip_015 recording not on this box")
        return
    import rv_far_depth_eval as E

    P, C, FT, nbr = _real_cloud(E, 160)
    full = D.render_far(P, C, FT, chase, **_kw(D.render_far, neighbours=nbr))
    lvl = getattr(D, "SKY_INPAINT_DEPTH_M", -1.0)
    ink = full.observed & (np.abs(full.depth_m - lvl) < 1e-3)
    assert int(ink.sum()) > 2000, f"t160: only {int(ink.sum())} sky px inpainted (the black blotches at the top right)"
    dome = full.observed & (full.depth_m >= 0.9 * D.SKY_DOME_M)
    H, W = dome.shape
    dl = np.maximum.accumulate(np.where(dome, np.arange(W)[None, :], -1), axis=1)
    dr = np.minimum.accumulate(np.where(dome, np.arange(W)[None, :], 10 * W)[:, ::-1], axis=1)[:, ::-1]
    du = np.maximum.accumulate(np.where(dome, np.arange(H)[:, None], -1), axis=0)
    y, x = np.nonzero(ink)
    bad = ~((dl[y, x] >= 0) & (dr[y, x] < W) & (du[y, x] >= 0) & (y < F.horizon_v(chase)))
    assert not bad.any(), f"{int(bad.sum())} inpainted px are outside the sky footprint (no dome left / right / above, or below the horizon)"
    off = D.render_far(P, C, FT, chase, **_kw(D.render_far, neighbours=nbr, sky_fill=False))
    chg = (np.abs(full.rgb.astype(int) - off.rgb.astype(int)).max(axis=2) > 0) | (full.observed != off.observed)
    assert not (chg & ~ink).any(), "sky inpaint changed pixels other than the empty ones it fills"
    print(f"test_rv_far_depth: sky inpaint OK (synthetic hole; t160 {int(ink.sum())} px, 0 outside the footprint)")


def test_neighbours() -> None:
    """V5-2 plumbing: ``source_neighbours`` gives the real source-grid neighbours in ``unproject_unbounded`` order (invalid pixels are not neighbours,
    the links are symmetric, a stride-2 view steps by 2); ``merged_neighbours`` matches ``merge_cameras`` (camera order, ego-body cut)."""
    cam = _cam()
    rgb = np.full(HW + (3,), 128, np.uint8)
    d = np.full(HW, 30.0)
    d[10, 20] = np.nan
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=d, stride=1)
    nb = D.source_neighbours(view)
    p, _c, _f = F.unproject_unbounded(view)
    assert nb.shape == (len(p), 4) and nb.dtype == np.int32
    ids = np.full(HW, -1)
    ids[np.isfinite(d)] = np.arange(len(p))
    ys, xs = np.nonzero(np.isfinite(d))
    i = int(ids[11, 20])  # below the NaN pixel: its previous row is no point
    assert nb[i, 1] == -1 and nb[i, 0] == ids[12, 20] and nb[i, 2] == ids[11, 21] and nb[i, 3] == ids[11, 19]
    for k, kk in ((0, 1), (2, 3)):  # symmetric links
        j = nb[:, k]
        ok = j >= 0
        assert (nb[j[ok], kk] == np.nonzero(ok)[0]).all()
    assert (nb[ys == HW[0] - 1, 0] == -1).all() and (nb[xs == 0, 3] == -1).all()
    v2 = F.SourceFrame(cam=cam, rgb=rgb, depth_m=np.full(HW, 30.0), stride=2)
    n2 = D.source_neighbours(v2)
    p2, _c2, _f2 = F.unproject_unbounded(v2)
    assert n2.shape[0] == len(p2) and len(p2) == (HW[0] // 2) * (HW[1] // 2)
    j = n2[0, 2]
    assert j == 1, "stride 2: the next column of the first point is the second point of the grid"
    items = [("main", view, None), ("narrow", F.SourceFrame(cam=cam, rgb=rgb, depth_m=np.full(HW, 40.0), stride=1), None)]
    cloud = F.merge_cameras(items)
    mn = D.merged_neighbours(items)
    assert mn.shape == (cloud.pts.shape[0], 4)
    ok = mn >= 0
    gaps = np.linalg.norm(cloud.pts[np.where(ok, mn, 0)[:, 0]] - cloud.pts, axis=1)
    assert (gaps[ok[:, 0]] < 5.0).all(), "merged neighbours point at the adjacent source row, not at another camera"
    print("test_rv_far_depth: neighbours OK")


def main() -> None:
    test_far_depth()
    test_near_ring()
    test_far_footprint()
    test_occluder_fade()
    test_t060_tunnel()
    test_t060_dropped_and_slab()
    test_tunnel_fade_gate()
    test_memory_fade()
    test_preview_driver()
    test_pixel_sky()
    test_gap_close()
    test_fade_v3()
    test_fog_guard()
    test_dome_footprint()
    test_no_stretch()
    test_neighbours()
    test_row_gaps()
    test_sky_inpaint()
    print("test_rv_far_depth: OK")


if __name__ == "__main__":
    main()
