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
F8 Head-ceiling chain: ``depth_hires_targets`` of a GT depth image -> source -> render: far-point count >120 m / >200 m up.
"""
from __future__ import annotations

import hashlib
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

    # F3: sky is never drawn; NaN/inf never leak
    sky = np.zeros(HW, bool)
    sky[18:34, 50:78] = True
    for flag in (False, True):
        o = D.hires_depth_source(d, lg, sky, 800.0, HW, cam=cam, far_to_cap=flag)
        assert np.isnan(o[sky]).all(), flag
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
    assert np.isnan(g_on[20, 50]) and abs(g_on[26, 80] - 250.0) < 1e-3 and abs(g_none[20, 50] - 250.0) < 1e-3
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
    assert far_px.sum() > 1000 and (on[far_px] <= gcap[far_px] + 1e-3).all(), "a far cell went under the road"
    assert (on[far_px] > 0).all()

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
    assert np.isfinite(on[ref_drop]).all() and (on[ref_drop] > 0).all()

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
    n_leg, n_far = int(np.nansum(legacy > 120.0)), int(np.nansum(farc > 120.0))
    assert n_leg == 0 and n_far > 30000, (n_leg, n_far)
    assert int(np.nansum(farc > 200.0)) > 30000 and np.nanmax(farc) <= D.depth_cap_m(300.0, 250.0) + 1e-3
    assert np.isnan(farc[:16]).all(), "sky stays no-point"
    print("test_rv_far_depth: depth source OK")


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
        # sky pixels with the no-return value stay dropped
        assert far.pts.shape[0] == base.pts.shape[0] + extra and (far.labels != T.SKY).all()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_far_depth: driver OK")


def main() -> None:
    test_far_depth()
    test_preview_driver()
    print("test_rv_far_depth: OK")


if __name__ == "__main__":
    main()
