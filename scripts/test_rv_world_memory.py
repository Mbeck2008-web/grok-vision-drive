#!/usr/bin/env python3
"""Offline CPU checks for the Reality View world-anchored memory (python/viz/rv_world_memory.py, ``--memory-mode world``).

Spec/AC: /workspace/shared-cache/gvd-rv-world-memory-spec.md. Synthetic scenes are ray-cast analytically here (ground
plane z = 0 + axis-aligned boxes), unprojected with the real ``rv_far_view.unproject_unbounded`` and rendered with the
real ``render_splats`` / ``render_memory``, so the map is exercised on the same path the preview uses.

W1 Occlusion fill: a static region hidden at tick 1 is filled from the tick-0 view (>= 90 %, colours close); OFF leaves it
   unfilled; the carve keeps voxels that are merely occluded.
W2 Labelled mover: nothing of a vehicle (nor its 0.5 m margin) is stored; the ground it uncovers is.
W3 Unlabelled mover: with the carve, the vacated places hold no voxel; the naive map (no carve) does (the check can fail).
W4 Cap: len <= max_voxels, lowest confidence evicted first (tie -> blurrier); nbytes = len x 36 B; default cap <= 0.3 GB.
W5 Decay: conf = exp(-dt/tau); re-observation refreshes; below conf_min not returned and pruned.
W6 Update rule: sharpest (smallest footprint) wins in a batch and against the map; a decayed voxel takes a blurrier view.
W7 Carve unit: seen-through voxels (incl. sky / no-return) deleted; within tolerance, behind the surface, off-image, behind the
   camera and next to a nearer edge (3x3 min filter) kept.
W8 Preview: default --memory-mode is rolling and byte-identical with the world module poisoned; world mode uses WorldMap.
W8b Preview hooks: world mode carves only with this tick's frames, through the recorded pose (yawed ego), and masks vehicles.
W9 Metric harness: unseen fraction, masked MAE / PSNR / coverage, ghost voxels on hand-computed inputs.
W10 Isolation + determinism: numpy-only module, no safety / control words; identical inputs give identical maps.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402

GROUND, STATIC, CAR, SKY = 2, 4, 5, 21


# ----------------------------------------------------------------------------- synthetic ray caster
def ground_rgb(x, y):
    """Smooth, position-unique ground colour (so a misplaced memory point shows up as a colour error)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    r = 60.0 + 60.0 * (1.0 + np.sin(0.3 * x))
    g = 60.0 + 4.0 * np.mod(y, 40.0)
    b = np.full_like(r, 90.0)
    return np.clip(np.rint(np.stack([r, g, b], -1)), 0, 255).astype(np.uint8)


def cast(cam, boxes=()):
    """Analytic render of ground z=0 + boxes [(lo xyz, hi xyz, rgb, label)] -> (rgb, planar depth m (NaN = sky), labels)."""
    h, w = cam.height, cam.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    xc = (xs + 0.5 - cam.cx) / cam.fx
    yc = -(ys + 0.5 - cam.cy) / cam.fy
    rot = np.asarray(cam.rotation_matrix(), np.float64)
    d = xc[..., None] * rot[0] + yc[..., None] * rot[1] + rot[2]  # forward component 1 -> t is planar depth
    o = np.asarray(cam.pos, np.float64)
    depth = np.full((h, w), np.inf)
    rgb = np.zeros((h, w, 3), np.uint8)
    lab = np.full((h, w), SKY, np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[..., 2] < -1e-9, -o[2] / d[..., 2], np.inf)
    hit = np.isfinite(tg) & (tg > 0)
    depth[hit] = tg[hit]
    gp = o + d * np.where(hit, tg, 0.0)[..., None]
    rgb[hit] = ground_rgb(gp[..., 0], gp[..., 1])[hit]
    lab[hit] = GROUND
    for lo, hi, col, label in boxes:
        lo = np.asarray(lo, np.float64)
        hi = np.asarray(hi, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        bh = (tf >= tn) & (tn > 0) & (tn < depth)
        depth[bh] = tn[bh]
        rgb[bh] = np.asarray(col, np.uint8)
        lab[bh] = label
    out = depth.astype(np.float32)
    out[~np.isfinite(depth)] = np.nan
    return rgb, out, lab


def observe(cam, boxes=()):
    """Cast + unproject with the production path -> (pts, rgb, foot, labels, depth)."""
    rgb, depth, lab = cast(cam, boxes)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=lab != SKY, labels=lab)
    p, c, f = F.unproject_unbounded(view)
    return p, c, f, F.unproject_labels(view), depth


def src_cam(y0, x0=0.0, w=96, h=64, yaw=0.0, pitch=-10.0, fov=60.0, z=1.5):
    return camera_from_angles("main", (x0, y0, z), yaw, pitch, fov, w, h, far_m=1e6)


def top_cam(cx=0.0, cy=12.0, z=30.0, n=80, fov=40.0):
    return camera_from_angles("top", (cx, cy, z), 0.0, -89.9, fov, n, n, far_m=1e6)


def _wm():
    from python.viz import rv_world_memory as WM
    return WM


# ----------------------------------------------------------------------------- W1
def check_occlusion_fill() -> None:
    WM = _wm()
    # source cams 3 m up (ground seen at <= 5x grazing, inside rv_far_view's 6x footprint stretch, so the tick-0 ground
    # splats tile without row gaps); the wall is taller than the camera so its shadow on the ground is unbounded
    wall = ((-1.0, 8.0, 0.0), (1.0, 9.0, 4.0), (200, 200, 40), STATIC)
    s0, s1 = src_cam(0.0, w=192, h=128, z=3.0, pitch=-15.0), src_cam(1.0, w=192, h=128, z=3.0, pitch=-15.0)
    p0, c0, f0, l0, d0 = observe(s0)
    p1, c1, f1, l1, d1 = observe(s1, [wall])
    top = top_cam()
    fresh = F.render_splats(p1, c1, f1, top, labels=l1)
    # region R: ground pixels of the top view behind the wall (y 9.6..14, |x| < 0.9) that tick 1 does not observe
    rgb_t, dep_t, lab_t = cast(top, [wall])
    ys, xs = np.mgrid[0:top.height, 0:top.width].astype(np.float64)
    rot = np.asarray(top.rotation_matrix(), np.float64)
    dd = ((xs + 0.5 - top.cx) / top.fx)[..., None] * rot[0] + (-(ys + 0.5 - top.cy) / top.fy)[..., None] * rot[1] + rot[2]
    gp = np.asarray(top.pos) + dd * dep_t[..., None]
    reg = (lab_t == GROUND) & (np.abs(gp[..., 0]) < 0.9) & (gp[..., 1] > 9.6) & (gp[..., 1] < 14.0) & ~fresh.observed
    assert reg.sum() >= 60, int(reg.sum())
    # OFF: nothing fills the region
    m = WM.WorldMap()
    assert int(m.add(p0, c0, f0, 0.0, labels=l0)) > 0
    before = _count_in(m, 0.0, lambda q: (np.abs(q[:, 0]) < 0.9) & (q[:, 1] > 9.6) & (q[:, 1] < 14.0))
    m.carve(s1, d1, None, 0.2)
    after = _count_in(m, 0.2, lambda q: (np.abs(q[:, 0]) < 0.9) & (q[:, 1] > 9.6) & (q[:, 1] < 14.0))
    assert before > 50 and after == before, ("carve must keep occluded voxels", before, after)
    m.add(p1, c1, f1, 0.2, labels=l1)
    pos, rgb, foot, tc = m.points(0.2)
    layer = F.render_memory(pos, rgb, foot, 0.2 - tc, top, fresh.observed)
    img, filled = F.fill_unobserved(fresh.rgb, fresh.observed, layer)
    frac = float((filled & reg).sum()) / float(reg.sum())
    assert frac >= 0.9, frac
    err = np.abs(img[filled & reg].astype(np.int32) - rgb_t[filled & reg].astype(np.int32)).mean()
    assert err < 6.0, err
    assert not np.any(fresh.observed & filled), "memory never paints a fresh pixel"


def _count_in(m, t, pred):
    pos = m.points(t)[0]
    return int(pred(pos).sum()) if pos.shape[0] else 0


# ----------------------------------------------------------------------------- W2 / W3
def _car(k):
    x = -3.0 + 1.2 * k
    return ((x - 1.0, 8.0, 0.0), (x + 1.0, 10.0, 1.5), (30, 30, 200), CAR)


def check_labelled_mover_stores_nothing() -> None:
    WM = _wm()
    m = WM.WorldMap()
    cam = src_cam(0.0)
    for k in range(6):
        p, c, f, lab, d = observe(cam, [_car(k)])
        m.carve(cam, d, None, 0.2 * k)
        m.add(p, c, f, 0.2 * k, vehicle=lab == CAR, labels=lab)
    pos = m.points(1.0)[0]
    labs = m.labels(1.0)
    assert pos.shape[0] > 0
    assert not np.any(labs == CAR), "a vehicle point was stored"
    assert float(pos[:, 2].max()) < 0.05, float(pos[:, 2].max())
    # margin: a single tick with the car stores no voxel within 0.45 m of it (footprint x -4..-2, y 8..10)
    one = WM.WorldMap()
    p, c, f, lab, d = observe(cam, [_car(0)])
    one.add(p, c, f, 0.0, vehicle=lab == CAR, labels=lab)
    q = one.points(0.0)[0]
    lo, hi = np.array([-4.0 - 0.45, 8.0 - 0.45]), np.array([-2.0 + 0.45, 10.0 + 0.45])
    near0 = np.all((q[:, :2] > lo) & (q[:, :2] < hi), axis=1)
    assert q.shape[0] > 100 and not near0.any(), int(near0.sum())
    # same tick without the vehicle mask stores those points (the margin check can fail)
    raw = WM.WorldMap()
    raw.add(p, c, f, 0.0, labels=lab)
    assert int(np.all((raw.points(0.0)[0][:, :2] > lo) & (raw.points(0.0)[0][:, :2] < hi), axis=1).sum()) > 20
    # the ground the car uncovered at tick 0 (x -4..-2, front strip y 8..8.6) is stored after it left
    unc = (pos[:, 0] > -3.8) & (pos[:, 0] < -2.2) & (pos[:, 1] > 8.0) & (pos[:, 1] < 8.6)
    assert unc.sum() > 3, int(unc.sum())


def _run_unlabelled(carve: bool):
    WM = _wm()
    m = WM.WorldMap()
    cam = src_cam(0.0)
    for k in range(6):
        p, c, f, lab, d = observe(cam, [(*_car(k)[:3], 0)])
        if carve:
            m.carve(cam, d, None, 0.2 * k)
        m.add(p, c, f, 0.2 * k, labels=lab)
    pos = m.points(1.0)[0]
    vac = (pos[:, 2] > 0.3) & (pos[:, 0] < 0.85)
    cur = (pos[:, 2] > 0.3) & (pos[:, 0] > 1.05)
    return int(vac.sum()), int(cur.sum())


def check_unlabelled_mover_carved() -> None:
    vac_c, cur_c = _run_unlabelled(True)
    vac_n, _ = _run_unlabelled(False)
    assert vac_n > 50, ("the naive map must show the trail, or this check could never fail", vac_n)
    assert vac_c == 0, ("trail left after carve", vac_c)
    assert cur_c > 20, ("the box is still there at tick 5; carve must not eat it", cur_c)


# ----------------------------------------------------------------------------- W4
def _grid(n, z, off=0.0):
    k = np.arange(n, dtype=np.float64)
    return np.stack([0.05 + 0.1 * (k % 100) + off, 0.05 + 0.1 * (k // 100), np.full(n, z)], 1)


def check_cap_and_bytes() -> None:
    WM = _wm()
    assert WM.WM_BYTES_PER_VOXEL == 36
    m = WM.WorldMap(max_voxels=1000)
    col = np.zeros((600, 3), np.uint8)
    m.add(_grid(600, 0.05), col, np.full(600, 0.01), 0.0)
    foot1 = np.linspace(0.01, 0.6, 600)
    m.add(_grid(600, 1.05), col, foot1, 1.0)
    assert len(m) == 1000
    m.add(_grid(600, 2.05), col, np.full(600, 0.01), 2.0)
    assert len(m) == 1000, len(m)
    pos, _, foot, tc = m.points(2.0)
    assert int((tc == 0.0).sum()) == 0 and int((tc == 2.0).sum()) == 600 and int((tc == 1.0).sum()) == 400
    kept1 = np.sort(foot[tc == 1.0])
    assert np.allclose(kept1, np.sort(foot1)[:400].astype(np.float32)), "tie on confidence -> blurrier evicted first"
    assert m.nbytes == len(m) * WM.WM_BYTES_PER_VOXEL
    item = sum(a.dtype.itemsize * (a.shape[1] if a.ndim == 2 else 1) for a in m._arrays())
    assert item == WM.WM_BYTES_PER_VOXEL, item
    assert WM.WM_MAX_VOXELS * WM.WM_BYTES_PER_VOXEL <= 300_000_000
    assert WM.WorldMap().max_voxels == WM.WM_MAX_VOXELS


# ----------------------------------------------------------------------------- W5
def check_decay() -> None:
    WM = _wm()
    assert WM.WM_CONF_TAU_S == 30.0 and WM.WM_CONF_MIN == 0.2 and WM.WM_CONF_REFRESH == 0.5
    m = WM.WorldMap()
    one = np.array([[0.05, 0.05, 0.05]])
    m.add(one, np.array([[9, 9, 9]], np.uint8), np.array([0.02]), 0.0)
    assert math.isclose(float(m.confidence(10.0)[0]), math.exp(-10.0 / 30.0), rel_tol=1e-5)
    cut = 30.0 * math.log(5.0)
    assert m.points(cut - 0.05)[0].shape[0] == 1
    assert m.points(cut + 0.05)[0].shape[0] == 0
    m.add(one, np.array([[1, 1, 1]], np.uint8), np.array([0.5]), 15.0)  # re-seen (blurrier, conf 0.61): confirmed, colour kept
    assert m.points(15.0 + cut - 0.05)[0].shape[0] == 1, "re-observation refreshed the confidence"
    assert int(m.points(60.0)[1][0, 0]) == 9
    assert m.points(15.0 + cut + 0.05)[0].shape[0] == 0
    m.add(np.array([[50.05, 0.05, 0.05]]), np.array([[2, 2, 2]], np.uint8), np.array([0.1]), 100.0)
    assert len(m) == 1, "decayed voxel pruned"


# ----------------------------------------------------------------------------- W6
def check_update_rule() -> None:
    WM = _wm()
    m = WM.WorldMap()
    v = np.array([[0.05, 0.05, 0.05]])
    batch = np.array([[0.02, 0.03, 0.05], [0.05, 0.05, 0.05], [0.08, 0.07, 0.05]])
    m.add(batch, np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0]], np.uint8), np.array([0.3, 0.05, 0.2]), 0.0)
    assert len(m) == 1 and int(m.points(0.0)[1][0, 0]) == 2, "sharpest in batch wins"
    tie = WM.WorldMap()
    tie.add(batch, np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0]], np.uint8), np.array([0.05, 0.3, 0.05]), 0.0)
    assert int(tie.points(0.0)[1][0, 0]) == 3, "equal sharpness inside a batch -> the later point wins"
    m.add(v, np.array([[4, 0, 0]], np.uint8), np.array([0.2]), 1.0)
    pos, rgb, foot, tc = m.points(1.0)
    assert int(rgb[0, 0]) == 2 and float(tc[0]) == 1.0, "blurrier view confirms but does not replace"
    m.add(v, np.array([[5, 0, 0]], np.uint8), np.array([0.05]), 2.0)
    assert int(m.points(2.0)[1][0, 0]) == 5, "equal sharpness -> newer wins"
    m.add(v, np.array([[6, 0, 0]], np.uint8), np.array([0.01]), 3.0)
    assert int(m.points(3.0)[1][0, 0]) == 6, "sharper replaces"
    stale = 3.0 + 30.0 * math.log(2.0) + 0.5  # conf < 0.5
    m.add(v, np.array([[7, 0, 0]], np.uint8), np.array([0.4]), stale)
    assert int(m.points(stale)[1][0, 0]) == 7, "decayed voxel takes a blurrier fresh view"
    fresh = 3.0 + 30.0 * math.log(2.0) - 0.5
    m2 = WM.WorldMap()
    m2.add(v, np.array([[6, 0, 0]], np.uint8), np.array([0.01]), 3.0)
    m2.add(v, np.array([[8, 0, 0]], np.uint8), np.array([0.4]), fresh)
    assert int(m2.points(fresh)[1][0, 0]) == 6, "conf >= 0.5 keeps the sharper colour"
    # stored point is the observed point, not the voxel centre
    assert np.allclose(m.points(stale)[0][0], v[0], atol=1e-6)


# ----------------------------------------------------------------------------- W7
def check_carve_unit() -> None:
    WM = _wm()
    cam = camera_from_angles("c", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, 64, 48, far_m=1e6)
    depth = np.full((48, 64), 20.0, np.float32)
    depth[:6, :] = np.nan  # sky rows
    depth[30:33, 40:43] = 5.0  # a small near post
    rot = np.asarray(cam.rotation_matrix())

    def at(u, v, z):
        xc = (u + 0.5 - cam.cx) / cam.fx * z
        yc = -(v + 0.5 - cam.cy) / cam.fy * z
        return np.asarray(cam.pos) + np.array([xc, yc, z]) @ rot

    pts = np.stack([
        at(20, 24, 10.0),   # 0 seen through -> carved
        at(20, 24, 18.6),   # 1 just inside the tolerance band edge (20*0.95-0.3 = 18.7) -> carved
        at(20, 24, 18.8),   # 2 within tolerance -> kept
        at(20, 24, 25.0),   # 3 behind the wall -> kept
        at(20, 2, 30.0),    # 4 sky pixel (no return) -> carved
        at(43, 31, 12.0),   # 5 next to the post (3x3 min filter sees 5 m) -> kept
        at(200, 24, 10.0),  # 6 off image -> kept
        np.array([0.0, -5.0, 1.0]),  # 7 behind the camera -> kept
    ])
    m = WM.WorldMap(voxel_m=0.1)
    m.add(pts, np.zeros((8, 3), np.uint8), np.full(8, 0.01), 0.0)
    assert len(m) == 8
    n = m.carve(cam, depth, None, 0.1)
    left = m.points(0.1)[0]
    keep_idx = [2, 3, 5, 6, 7]
    assert n == 3 and len(m) == 5, (n, len(m))
    for k in keep_idx:
        assert np.any(np.all(np.abs(left - pts[k]) < 1e-4, axis=1)), k
    # world_to_origin: same scene, map in a world frame shifted by +100 m x
    m2 = WM.WorldMap(voxel_m=0.1)
    m2.add(pts + np.array([100.0, 0.0, 0.0]), np.zeros((8, 3), np.uint8), np.full(8, 0.01), 0.0)
    n2 = m2.carve(cam, depth, (np.eye(3), np.array([-100.0, 0.0, 0.0])), 0.1)
    assert n2 == 3 and len(m2) == 5
    # no-return is free space only up to the sensor range: a 25 m sensor cannot carve a voxel at 30 m on a sky pixel
    m3 = WM.WorldMap(voxel_m=0.1)
    m3.add(pts[[0, 4]], np.zeros((2, 3), np.uint8), np.full(2, 0.01), 0.0)
    assert m3.carve(cam, depth, None, 0.1, no_return_m=25.0) == 1 and len(m3) == 1
    assert np.allclose(m3.points(0.1)[0][0], pts[4], atol=1e-4)
    m4 = WM.WorldMap(voxel_m=0.1)
    m4.add(pts[[4]], np.zeros((1, 3), np.uint8), np.full(1, 0.01), 0.0)
    assert m4.carve(cam, depth, None, 0.1, no_return_m=40.0) == 1
    # angular tolerance: window radius = ceil(10 mrad x focal) px; a nearer surface 10 px off the ray protects the voxel
    # on a long lens (pose jitter of a few mrad must not carve), 20 px off it does not
    assert WM.WM_CARVE_ANG_RAD == 0.010 and WM.carve_radius_px(cam) == 1
    tele = camera_from_angles("t", (0.0, 0.0, 1.0), 0.0, 0.0, 20.0, 640, 480, far_m=1e6)
    r = WM.carve_radius_px(tele)
    assert r == math.ceil(0.01 * tele.fy) and 12 <= r <= 16, r
    rt = np.asarray(tele.rotation_matrix())
    for off, carved, axis in ((10, 0, 1), (20, 1, 1), (10, 0, 0), (20, 1, 0)):
        dt = np.full((480, 640), 40.0, np.float32)
        if axis:
            dt[:, 320 + off:] = 12.0  # a nearer wall starting `off` px right of the voxel's column
        else:
            dt[240 + off:, :] = 12.0  # a nearer surface starting `off` rows below the voxel's row
        q = np.asarray(tele.pos) + np.array([(320 + 0.5 - tele.cx) / tele.fx * 20.0, -(240 + 0.5 - tele.cy) / tele.fy * 20.0, 20.0]) @ rt
        mt = WM.WorldMap()
        mt.add(q[None, :], np.zeros((1, 3), np.uint8), np.array([0.01]), 0.0)
        assert mt.carve(tele, dt, None, 0.1) == carved, (off, carved, axis)
    assert WM.WorldMap().prefer == "sharpest"


# ----------------------------------------------------------------------------- W8
def check_preview_default_unchanged() -> None:
    try:
        import cv2  # noqa: F401
    except ImportError:  # pragma: no cover
        from gvd_test_env import skip_check
        skip_check("preview", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP
    WM = _wm()
    a = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
    assert a.memory_mode == "rolling"
    tmp = Path(tempfile.mkdtemp(prefix="rvwm_"))
    try:
        clip_dir = TP.build_clip(tmp)
        clip = P.Clip(clip_dir)
        assert isinstance(P.make_enhance(clip).memory, F.WorldMemory)
        assert isinstance(P.make_enhance(clip, memory_mode="world").memory, WM.WorldMap)
        args = ["--clip", str(clip_dir), "--start", "4", "--frames", "4", "--stills", "0,3", "--width", "96",
                "--height", "54", "--target-fps", "4", "--memory-warmup", "4"]

        def run(name, extra=()):
            out = tmp / name
            P.main(args + ["--out", str(out)] + list(extra))
            fr = sorted((out / "frames").glob("*.png"))
            return [hashlib.sha256(f.read_bytes()).hexdigest() for f in fr], json.loads((out / "metrics.json").read_text())

        h_def, m_def = run("default")
        h_roll, _ = run("rolling", ["--memory-mode", "rolling"])
        orig = WM.WorldMap.__init__

        def poisoned(self, *a_, **k_):
            raise AssertionError("world memory constructed on the default path")

        WM.WorldMap.__init__ = poisoned
        try:
            h_poison, m_poison = run("poisoned")
        finally:
            WM.WorldMap.__init__ = orig
        assert h_def and h_def == h_roll == h_poison
        assert [f["memory_voxels"] for f in m_def["frames"]] == [f["memory_voxels"] for f in m_poison["frames"]]
        assert m_def.get("memory_mode", "rolling") == "rolling"
        h_w, m_w = run("world", ["--memory-mode", "world"])
        assert len(h_w) == len(h_def)
        assert m_w["memory_mode"] == "world" and all(f["memory_voxels"] > 0 for f in m_w["frames"])
        assert all("memory_update_ms" in f and "memory_carved" in f for f in m_w["frames"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_preview_world_hooks() -> None:
    """W8b: world-mode update_memory carves with THIS tick's frames in the right frame and masks vehicles."""
    try:
        import cv2  # noqa: F401
    except ImportError:  # pragma: no cover
        from gvd_test_env import skip_check
        skip_check("preview_hooks", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP
    WM = _wm()
    tmp = Path(tempfile.mkdtemp(prefix="rvwm_h_"))
    try:
        clip = P.Clip(TP.build_clip(tmp))
        # a yawed, offset ego pose (the synthetic clip drives straight up +y), so a transposed or skipped transform shows
        yaw = math.radians(37.0)
        rot = np.array([[math.cos(yaw), math.sin(yaw), 0.0], [-math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        clip.rot[:] = rot
        clip.pos[:] = clip.pos + np.array([120.0, -40.0, 3.0])
        pts = np.array([[1.0, 5.0, 0.5], [-3.0, 20.0, 2.0], [7.0, -4.0, 1.0]])
        for j in (0, 5):
            r, t = P.world_to_origin(clip, j)
            assert np.allclose(clip.to_world(pts, j) @ np.asarray(r).T + t, pts, atol=1e-9)
        i = 4
        cam = clip.source_pose("main")
        p_org = np.asarray(cam.pos) + 10.0 * np.asarray(cam.fwd)
        far = np.full((cam.height, cam.width), 50.0, np.float32)
        empty = F.MergedCloud(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0), np.empty(0, np.int32),
                              np.empty(0, np.int8), ())
        for j, expect in ((i, 0), (i - 1, 1)):  # a stale frame was used at its own tick; it must not carve again
            enh = P.make_enhance(clip, memory_mode="world")
            enh.memory.add(clip.to_world(p_org[None, :], i), np.zeros((1, 3), np.uint8), np.array([0.02]), float(clip.t[i]))
            P.update_memory(enh, clip, i, empty, {"main": (j, None, far)})
            assert len(enh.memory) == expect, (j, len(enh.memory))
            assert enh.mem_stats["carved"] == 1 - expect
        enh = P.make_enhance(clip, memory_mode="world")
        enh.vehicle_ids = frozenset({CAR})
        cloud = F.MergedCloud(np.array([[0.0, 30.0, 0.5], [6.0, 30.0, 0.0]]), np.array([[1, 1, 1], [2, 2, 2]], np.uint8),
                              np.array([0.05, 0.05]), np.array([CAR, GROUND], np.int32), np.zeros(2, np.int8), ("main",))
        P.update_memory(enh, clip, i, cloud, {})
        assert len(enh.memory) == 1 and enh.memory.labels().tolist() == [GROUND], enh.memory.labels().tolist()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- W9
def check_metric_harness() -> None:
    import rv_world_memory_eval as E
    h, w = 4, 5
    z = np.zeros((h, w), bool)
    obs, hole, mem, sky = z.copy(), z.copy(), z.copy(), z.copy()
    obs[0, :] = True
    hole[1, 0] = True
    mem[2, :] = True
    sky[3, :2] = True
    assert math.isclose(E.unseen_fraction({"observed": obs, "hole": hole, "memory": mem, "sky": sky}), 7.0 / 20.0)
    raw = np.full((h, w, 3), 100, np.uint8)
    ren = raw.copy()
    ren[..., 0] = 110
    ren[..., 1] = 90
    cov = np.ones((h, w), bool)
    cov[0, 0] = False
    valid = np.ones((h, w), bool)
    valid[3, :] = False
    r = E.photometric(ren, cov, raw, valid)
    assert r["n_valid"] == 15 and r["n_covered"] == 14
    assert math.isclose(r["coverage"], 14.0 / 15.0)
    assert math.isclose(r["mae"], 20.0 / 3.0)
    assert math.isclose(r["psnr_db"], 10.0 * math.log10(255.0 ** 2 / (200.0 / 3.0)), rel_tol=1e-9)
    unk = np.asarray(F.UNKNOWN_RGB, np.float64)
    shown = ren.copy()
    shown[~cov] = np.asarray(F.UNKNOWN_RGB, np.uint8)
    exp_shown = (14 * 20.0 / 3.0 + np.abs(unk - 100.0).mean()) / 15.0
    assert math.isclose(r["mae_as_shown"], exp_shown, rel_tol=1e-9)
    e = E.photometric(ren, np.zeros((h, w), bool), raw, valid)
    assert e["n_covered"] == 0 and e["mae"] is None and e["coverage"] == 0.0
    # ghosts: vehicle cells seen at tick 0, gone at tick 1
    sw = E.VehicleSweep(cell_m=0.25)
    sw.add(np.array([[1.1, 1.1, 0.6], [5.1, 5.1, 0.6]]), 0)
    sw.add(np.array([[5.1, 5.1, 0.6]]), 1)
    pos = np.array([[1.15, 1.2, 0.6], [5.05, 5.2, 0.6], [1.12, 1.18, 0.6], [9.0, 9.0, 0.6]])
    labs = np.array([STATIC, STATIC, GROUND, STATIC], np.uint8)
    g = sw.ghosts(pos, labs, now=1, road_labels={GROUND})
    assert g.tolist() == [True, False, False, False], g.tolist()
    assert sw.ghosts(pos, None, now=1, road_labels={GROUND}).tolist() == [True, False, True, False]


# ----------------------------------------------------------------------------- W10
def check_isolation_and_determinism() -> None:
    WM = _wm()
    src = (ROOT / "python" / "viz" / "rv_world_memory.py").read_text(encoding="utf-8")
    mods: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    allowed = {"__future__", "math", "dataclasses", "typing", "numpy", "python.viz.reality_view_c"}
    assert mods <= allowed, mods - allowed
    low = src.lower()
    for word in ("supervisor", "heartbeat", "aeb", "engage", "actuate", "pipeline", "cipv", "gt.jsonl"):
        assert word not in low, word
    outs = []
    for _ in range(2):
        m = WM.WorldMap()
        cam = src_cam(0.0)
        for k in range(3):
            p, c, f, lab, d = observe(cam, [_car(k)])
            m.carve(cam, d, None, 0.2 * k)
            m.add(p, c, f, 0.2 * k, vehicle=lab == CAR, labels=lab)
        outs.append(hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in m.points(0.4))).hexdigest())
    assert outs[0] == outs[1]


def check_nonfinite_timestamp_keeps_store() -> None:
    """A NaN / +-inf frame timestamp must not wipe the store (rolling WorldMemory and world WorldMap).

    The frame is skipped: ``add`` returns 0, the store is byte-identical to before, ``skipped_nonfinite_ts`` counts it.
    """
    from python.viz import rv_world_memory as WM
    rng = np.random.default_rng(3)
    pts = rng.uniform(-5, 5, (60, 3))
    rgb = rng.integers(0, 255, (60, 3), dtype=np.uint8)
    foot = np.full(60, 0.05)
    for cls in (F.WorldMemory, WM.WorldMap):
        for bad in (float("nan"), float("inf"), float("-inf")):
            m = cls()
            m.add(pts, rgb, foot, 1.0)
            before = [a.copy() for a in m._arrays()] if hasattr(m, "_arrays") else [
                m._keys.copy(), m._pos.copy(), m._rgb.copy(), m._foot.copy(), m._t.copy()]
            n0 = len(m)
            assert n0 > 0
            ret = m.add(pts + 20.0, rgb, foot, bad)
            after = list(m._arrays()) if hasattr(m, "_arrays") else [m._keys, m._pos, m._rgb, m._foot, m._t]
            assert ret == 0, (cls.__name__, bad, "add returned", ret)
            assert len(m) == n0, (cls.__name__, bad, "store size", n0, "->", len(m))
            for b, a in zip(before, after):
                assert np.array_equal(b, a), (cls.__name__, bad, "store contents changed")
            assert getattr(m, "skipped_nonfinite_ts", None) == 1, (cls.__name__, bad, "counter",
                                                                    getattr(m, "skipped_nonfinite_ts", None))
        # a finite timestamp after the bad ones still works and does not count
        m2_ret = m.add(pts + 1.0, rgb, foot, 1.5)
        assert m.skipped_nonfinite_ts == 1 and m2_ret > 0


def test_nonfinite_timestamp_keeps_store() -> None:
    check_nonfinite_timestamp_keeps_store()


def check_prune_nonfinite_keeps_store() -> None:
    """``prune`` with a NaN / +-inf time must not wipe the store (rolling WorldMemory and world WorldMap): no-op + counter."""
    from python.viz import rv_world_memory as WM
    rng = np.random.default_rng(5)
    pts = rng.uniform(-5, 5, (60, 3))
    rgb = rng.integers(0, 255, (60, 3), dtype=np.uint8)
    foot = np.full(60, 0.05)
    for cls in (F.WorldMemory, WM.WorldMap):
        for bad in (float("nan"), float("inf"), float("-inf")):
            m = cls()
            m.add(pts, rgb, foot, 1.0)
            n0 = len(m)
            snap = [a.copy() for a in m._arrays()] if hasattr(m, "_arrays") else [
                m._keys.copy(), m._pos.copy(), m._rgb.copy(), m._foot.copy(), m._t.copy()]
            m.prune(bad)
            after = list(m._arrays()) if hasattr(m, "_arrays") else [m._keys, m._pos, m._rgb, m._foot, m._t]
            assert len(m) == n0, (cls.__name__, bad, "prune wiped", n0, "->", len(m))
            for b, a in zip(snap, after):
                assert np.array_equal(b, a), (cls.__name__, bad, "prune changed the store")
            assert getattr(m, "skipped_nonfinite_ts", None) == 1, (cls.__name__, bad, "counter",
                                                                    getattr(m, "skipped_nonfinite_ts", None))
            m.prune(1.0)  # finite prune still works
            assert len(m) == n0 and m.skipped_nonfinite_ts == 1


def test_prune_nonfinite_keeps_store() -> None:
    check_prune_nonfinite_keeps_store()


def check_evict_past_cap_by_distance() -> None:
    """Past the cap the map evicts by distance from the ego (farthest first), not newest-first.

    Real clip_008 (diag r2): at the 8M cap newest-first eviction held only ~10 s of history (map age p90 10.4 s, the same
    window as the rolling memory) and kept recent far residue (ghost-cell voxels, median ~200 m, beyond every carve range)
    while it dropped older near ground that the chase view needs. Scene: per tick, a new 400-voxel ground strip where the ego
    is, plus 300 fresh far voxels at +200 m that no camera can carve. Cap 3000, 10 ticks (7000 offered).
    """
    WM = _wm()
    cap = 3000
    col = np.zeros((400, 3), np.uint8)
    for ego_kw in (True, False):
        m = WM.WorldMap(max_voxels=cap)
        lens = []
        for k in range(10):
            t = 0.5 * k
            ego = np.array([2.0 * k + 1.0, 2.0, 0.0])
            g = np.stack([0.05 + 2.0 * k + 0.1 * (np.arange(400) % 20), 0.05 + 0.1 * (np.arange(400) // 20), np.zeros(400)], 1)
            far = g[:300] + np.array([200.0, 0.0, 1.0])
            kw = {"ego": ego} if ego_kw else {}
            m.add(g, col, np.full(400, 0.02), t, **kw)
            m.add(far, col[:300], np.full(300, 0.02), t, **kw)
            assert len(m) <= cap, len(m)
            lens.append(len(m))
        pos = m.points(4.5)[0]
        n_far = int((pos[:, 0] > 150.0).sum())
        near = int(((pos[:, 0] > 12.0) & (pos[:, 0] < 20.0) & (pos[:, 2] < 0.05)).sum())  # strips k=6..9 (x 12..20)
        if ego_kw:
            assert n_far == 0, ("far residue kept past the cap", n_far)
            assert near == 1600, ("near ground evicted", near)
            assert m.evicted_total == 7000 - len(m), (m.evicted_total, len(m))
            # ego mode evicts in batches down to (1 - slack) x cap, so the O(N) selection does not run every tick
            assert int(cap * (1.0 - WM.WM_EVICT_SLACK)) in lens and WM.WM_EVICT_SLACK > 0, lens
        else:
            # without any ego known the old rule applies (lowest confidence first; check_cap_and_bytes pins its order)
            assert len(m) == cap
    # the ego also comes from carve_views(world_to_origin): origin = world @ R.T + t  ->  ego(world) = -t @ R
    m = WM.WorldMap(max_voxels=10)
    m.add(_grid(5, 0.0), np.zeros((5, 3), np.uint8), np.full(5, 0.02), 0.0)
    cam = camera_from_angles("c", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, 16, 12, far_m=1e6)
    r = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    e = np.array([30.0, -4.0, 2.0])
    m.carve_views([(cam, np.full((12, 16), np.nan, np.float32), 0.5)], (r, -e @ r.T), 0.1)
    assert m.ego is not None and np.allclose(m.ego, e), m.ego
    # decayed voxels never compete for a slot: 600 near voxels confirmed long ago (dead) + 1200 fresh far ones, cap 1000
    m = WM.WorldMap(max_voxels=1000)
    near_old = np.stack([0.05 + 0.1 * (np.arange(600) % 30), 0.05 + 0.1 * (np.arange(600) // 30), np.zeros(600)], 1)
    far_new = np.stack([60.05 + 0.1 * (np.arange(1200) % 40), 0.05 + 0.1 * (np.arange(1200) // 40), np.zeros(1200)], 1)
    m.add(near_old, np.zeros((600, 3), np.uint8), np.full(600, 0.02), 0.0, ego=np.zeros(3))
    t_late = 200.0  # >> 48.3 s life: near_old is dead
    m.add(far_new, np.zeros((1200, 3), np.uint8), np.full(1200, 0.02), t_late, ego=np.zeros(3))
    alive_pos = m.points(t_late)[0]
    assert alive_pos.shape[0] == int(1000 * (1.0 - WM.WM_EVICT_SLACK)), ("dead voxels took slots", alive_pos.shape[0])
    assert float(alive_pos[:, 0].min()) > 50.0


def test_evict_past_cap_by_distance() -> None:
    check_evict_past_cap_by_distance()


def check_view_points_cull_is_exact() -> None:
    """``view_points`` (float32 frustum + near-unobserved cull before the float64 render) renders bit-identically.

    The world-mode preview renders memory from ``view_points`` instead of all ``points``; the cull only drops voxels that
    ``render_memory`` would drop anyway (margins cover float32 error), so the layer must be identical.
    """
    WM = _wm()
    rng = np.random.default_rng(11)
    n = 60_000
    ego = np.array([812.4, -431.7, 74.2])
    pos = ego + np.stack([rng.uniform(-60, 60, n), rng.uniform(-60, 90, n), rng.uniform(-2, 8, n)], 1)
    m = WM.WorldMap()
    m.add(pos, rng.integers(0, 255, (n, 3), dtype=np.uint8), rng.uniform(0.01, 0.3, n), 0.0, ego=ego)
    yaw = 0.37
    r0 = np.array([[math.cos(yaw), math.sin(yaw), 0.0], [-math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    t0 = -ego @ r0.T + np.array([0.0, 0.0, 0.3])
    chase = camera_from_angles("chase", (0.0, -14.0, 7.0), 0.0, -11.0, 50.0, 320, 180, far_m=1e6)
    observed = np.zeros((180, 320), bool)
    observed[40:150, 60:260] = True
    observed[90:100, 100:120] = False  # a hole inside the observed area
    # voxels just past the near plane (z in near + [0.02, 0.45]) spread over the whole image
    nn = 4000
    zc = chase.near_m + rng.uniform(0.02, 0.45, nn)
    uc, vc = rng.uniform(0, 320, nn), rng.uniform(0, 180, nn)
    cc = np.stack([(uc - chase.cx) * zc / chase.fx, -(vc - chase.cy) * zc / chase.fy, zc], 1)
    rc = np.asarray(chase.rotation_matrix(), np.float64)
    org = cc @ rc + np.asarray(chase.pos, np.float64)  # camera = (origin - pos) @ rc.T
    m.add((org - t0) @ r0, np.full((nn, 3), 250, np.uint8), np.full(nn, 0.01), 0.9, ego=ego)  # origin = world @ r0.T + t0
    # decayed voxels in view, added last (an add prunes at its own time): confirmed at t = -48, dead at t = 1 (life 48.3 s)
    m.add(pos[:5000] + np.array([0.05, 0.0, 0.5]), np.full((5000, 3), 7, np.uint8), np.full(5000, 0.001), -48.0, ego=ego)
    t = 1.0
    pw, rgb, foot, tc = m.points(t)
    full = F.render_memory((pw @ r0.T + t0), rgb, foot, t - tc, chase, observed)
    vw, vrgb, vfoot, vtc = m.view_points(t, chase, (r0, t0), observed)
    sub = F.render_memory((vw @ r0.T + t0), vrgb, vfoot, t - vtc, chase, observed)
    assert vw.shape[0] < pw.shape[0], (vw.shape, pw.shape)
    for name in ("rgb", "depth_m", "observed", "label"):
        a, b = getattr(full, name), getattr(sub, name)
        assert np.array_equal(a, b), ("cull changed the memory layer", name)
    assert int(full.observed.sum()) > 500
    assert int((full.rgb == 250).all(-1).sum()) > 50, "near-plane voxels not drawn: the near-plane case is not exercised"
    assert not (vrgb == 7).all(-1).any(), "view_points returned decayed voxels"
    assert int((m.points(-48.0)[1] == 7).all(-1).sum()) > 1000  # the decayed case is really in the store
    assert WM.WM_RENDER_DILATE_PX == F.MEMORY_DILATE_PX


def test_view_points_cull_is_exact() -> None:
    check_view_points_cull_is_exact()


def check_trail_metric() -> None:
    """Trail = ghost cell (a vehicle there earlier, none now) AND the voxel last confirmed at/after the vehicle first came.

    A voxel confirmed before any vehicle reached its cell cannot carry vehicle colour (colour is only set when a voxel is
    confirmed, vehicles are never stored), so the plain ghost rule over-counts static surfaces a car later drove past.
    """
    import rv_world_memory_eval as E
    sw = E.VehicleSweep()
    car_at_5 = np.array([[10.1, 0.1, 0.1]])
    sw.add(np.empty((0, 3)), 4)
    sw.add(car_at_5, 5)
    sw.add(car_at_5 + np.array([[0.0, 3.0, 0.0]]), 6)  # the car moved on
    sw.add(np.empty((0, 3)), 7)
    pos = np.array([[10.12, 0.12, 0.12], [10.13, 0.13, 0.13], [50.0, 0.1, 0.1]])
    labs = np.array([1, 1, 1], np.uint8)
    tick_t = {4: 4.0, 5: 5.0, 6: 6.0, 7: 7.0}
    t_conf = np.array([4.0, 5.0, 7.0])  # confirmed before the car / while it was there / elsewhere
    g = sw.ghosts(pos, labs, 7)
    assert g.tolist() == [True, True, False], g
    tr = sw.trails(pos, labs, t_conf, 7, tick_t)
    assert tr.tolist() == [False, True, False], tr


def test_trail_metric() -> None:
    check_trail_metric()


CHECKS = [
    check_occlusion_fill, check_labelled_mover_stores_nothing, check_unlabelled_mover_carved, check_cap_and_bytes,
    check_decay, check_update_rule, check_carve_unit, check_preview_default_unchanged, check_preview_world_hooks,
    check_metric_harness,
    check_isolation_and_determinism,
    check_nonfinite_timestamp_keeps_store,
    check_prune_nonfinite_keeps_store,
    check_evict_past_cap_by_distance,
    check_view_points_cull_is_exact,
    check_trail_metric,
]


def main() -> None:
    failed = []
    for chk in CHECKS:
        try:
            chk()
            print(f"  ok   {chk.__name__}")
        except Exception as exc:  # report every check, then fail
            failed.append(chk.__name__)
            print(f"  FAIL {chk.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=1)
    if failed:
        print(f"test_rv_world_memory: FAILED {len(failed)}/{len(CHECKS)}: {', '.join(failed)}")
        sys.exit(1)
    print(f"test_rv_world_memory: OK ({len(CHECKS)} checks)")


if __name__ == "__main__":
    main()


def test_occlusion_fill() -> None:
    check_occlusion_fill()


def test_labelled_mover_stores_nothing() -> None:
    check_labelled_mover_stores_nothing()


def test_unlabelled_mover_carved() -> None:
    check_unlabelled_mover_carved()


def test_cap_and_bytes() -> None:
    check_cap_and_bytes()


def test_decay() -> None:
    check_decay()


def test_update_rule() -> None:
    check_update_rule()


def test_carve_unit() -> None:
    check_carve_unit()


def test_preview_default_unchanged() -> None:
    check_preview_default_unchanged()


def test_preview_world_hooks() -> None:
    check_preview_world_hooks()


def test_metric_harness() -> None:
    check_metric_harness()


def test_isolation_and_determinism() -> None:
    check_isolation_and_determinism()
