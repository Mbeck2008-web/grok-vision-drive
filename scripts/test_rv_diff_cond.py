#!/usr/bin/env python3
"""Offline checks for the RV diffusion conditioning export (python/viz/rv_diff_cond.py, scripts/rv_diff_cond_export.py).

Prereg: docs/rv_diff_cond_prereg.md (committed before this file).
C1 (A1/A2) packed arrays: shapes, fp16, ranges, NaN/valid agreement, every plane 0 where its valid plane is 0.
C2 (A3) geo planes: vendored formula (5e10cb6 gvd/rv_diffuse/geometry.py) against hand-computed values.
C3 crop_camera: a point at full-res pixel (u, v) lands at floor((u - x0) * k), floor((v - y0) * k) on the output grid.
C4 (A4) depth: isolated points land in the pinhole pixel, depth == planar z (fp16 rel 1e-3), back-projection within 1 px;
   nearest wins; z-buffer == rv_far_view.render_splats depth_m bit-for-bit on a random splatted cloud.
C5 (A5) BEV: per-cell colours under pixels with AND without a fused point (ground hit), height = cell top in the ego frame.
C6 (A6) held-out: on a synthetic 8-cam clip, changing / deleting every held-out-camera file leaves the export byte-identical,
   changing a source camera changes it; a held-out file read inside the guard raises; source cams exclude the target.
C7 (A10) CLI end to end on the synthetic clip: manifest sha256 per file + manifest sha, rerun byte-identical, split sha refused.
Memory fill (opt-in; prereg amendment docs/rv_diff_cond_prereg_amend1.md, committed before this code):
C8 (M1) coverage: a wall seen only at an earlier tick gets depth with memory and none without; source trace adds up to every pixel.
C9 (M3) memory depth is planar camera z (the wall plane y = 12 m reads 12 m on every memory pixel) and == one z-buffer over all points.
C10 (M4) dynamic cells never come from memory: car points never remembered, nothing drawn in the 3x3 of a car cell now or earlier.
C11 (M2) flag off: arrays are the d82cd04 arrays (golden sha256 taken from the d82cd04 code), memory_ticks=0 == default.
C12 (M5) held-out with memory on: noise / delete the target cam (warm-up rows included) -> byte-identical; source change -> differs;
    a warm-up gather that reports the target raises; gather cache is a pure speed-up (byte-identical, pruned to the window).
C13 CLI --memory-fill: manifest says so, memory meta only then, rerun byte-identical, flag-off meta unchanged.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None


def _cam(w=64, h=48, fx=40.0, fy=40.0, cx=None, cy=None, pos=(0.0, 0.0, 1.2), fwd=(0.0, 1.0, 0.0), up=(0.0, 0.0, 1.0)):
    from python.viz.reality_view_c import CameraPose

    f = np.asarray(fwd, float)
    f /= np.linalg.norm(f)
    u = np.asarray(up, float)
    u = u - f * (u @ f)
    u /= np.linalg.norm(u)
    r = np.cross(f, u)
    return CameraPose(cam_id="t", pos=tuple(pos), right=tuple(r), up=tuple(u), fwd=tuple(f), width=w, height=h, fx=fx, fy=fy,
                      cx=w / 2 if cx is None else cx, cy=h / 2 if cy is None else cy, near_m=0.05, far_m=1e9)


def _project(cam, p):
    c = (np.asarray(p, float) - np.asarray(cam.pos)) @ cam.rotation_matrix().T
    return cam.cx + cam.fx * c[..., 0] / c[..., 2], cam.cy - cam.fy * c[..., 1] / c[..., 2], c[..., 2]


def check_pack_ranges() -> None:
    from python.viz import rv_diff_cond as C

    rng = np.random.default_rng(1)
    h, w = 32, 40
    depth = rng.uniform(-5, 400, (h, w)).astype(np.float32)
    depth[rng.random((h, w)) < 0.2] = 0.0
    depth[0, 0] = np.nan
    bev = np.zeros((h, w, 4), np.float32)
    bev[..., 0] = rng.uniform(-9, 9, (h, w))
    bev[..., 1:] = rng.uniform(0, 255, (h, w, 3))
    unk = rng.random((h, w)) < 0.3
    bev[unk, 0] = np.nan
    bev[unk, 1:] = 0.0
    depth[1, :4] = [0.1, 0.49, 250.0, -1.0]
    bev[1, 0, :] = [1.0, 300.0, -4.0, 255.5]
    unk[1, 0] = False
    out = C.pack(depth, bev)
    assert set(out) == {"depth", "bev", "geo"}, sorted(out)
    assert out["depth"][1, :4].astype(np.float32).tolist() == [0.5, 0.5, 200.0, 0.0], out["depth"][1, :4]
    assert out["bev"][1, 0].astype(np.float32).tolist() == [1.0, 255.0, 0.0, 255.0], out["bev"][1, 0]
    assert out["depth"].shape == (h, w) and out["bev"].shape == (h, w, 4) and out["geo"].shape == (h, w, 7)
    assert all(a.dtype == np.float16 for a in out.values())
    d = out["depth"].astype(np.float32)
    ok = d > 0
    assert np.all((d == 0) | ((d >= 0.5) & (d <= 200.0))), "depth outside {0} U [0.5, 200]"
    assert not ok[0, 0], "NaN depth must become 0 (no point)"
    src_ok = np.isfinite(depth) & (depth > 0)
    assert np.array_equal(ok, src_ok), "valid depth set changed by packing"
    assert np.all(d[src_ok & (depth > 200)] == 200.0) and np.all(d[src_ok & (depth < 0.5)] == 0.5)
    b = out["bev"].astype(np.float32)
    hv = b[..., 0]
    nan = np.isnan(hv)
    assert np.array_equal(nan, unk), "bev NaN must be exactly the unknown cells"
    assert np.all(np.abs(hv[~nan]) <= 4.0) and np.abs(hv[~nan]).max() == 4.0
    assert np.all(b[nan, 1:] == 0) and np.all((b[..., 1:] >= 0) & (b[..., 1:] <= 255))
    g = out["geo"].astype(np.float32)
    assert np.all(np.isfinite(g))
    assert g[..., 0].min() >= 0 and g[..., 0].max() <= 1
    for k in (1, 6):
        assert set(np.unique(g[..., k]).tolist()) <= {0.0, 1.0}
    assert np.all(np.abs(g[..., 2:6]) <= 1.0)
    assert np.array_equal(g[..., 1] > 0, ok) and np.array_equal(g[..., 6] > 0, ~nan)
    assert np.all(g[..., 0][~ok] == 0) and np.all(g[..., 2:6][nan] == 0)
    print("C1 pack: shapes/fp16/ranges/valid agreement OK")


def check_geo_formula() -> None:
    from python.viz import rv_diff_cond as C

    assert (C.DEPTH_MIN, C.DEPTH_MAX, C.BEV_HEIGHT_RANGE, C.GEO_CHANNELS) == (0.5, 200.0, 4.0, 7)
    depth = np.array([[0.5, 200.0, 10.0, 0.0, 1000.0, 0.1]], np.float32)
    bev = np.zeros((1, 6, 4), np.float32)
    bev[0, :, 0] = [0.0, 2.0, -10.0, np.nan, 4.0, -1.0]
    bev[0, :, 1:] = [[0, 0, 0], [255, 255, 255], [127.5, 0, 255], [9, 9, 9], [10, 20, 30], [300, -4, 51]]
    g = C.geo_planes(depth, bev)
    assert g.shape == (1, 6, 7) and g.dtype == np.float32
    want0 = [0.0, 1.0, math.log(20.0) / math.log(400.0), 0.0, 1.0, 0.0]
    assert np.allclose(g[0, :, 0], want0, atol=1e-6), g[0, :, 0]
    assert g[0, :, 1].tolist() == [1, 1, 1, 0, 1, 1]
    assert np.allclose(g[0, :, 2], [0.0, 0.5, -1.0, 0.0, 1.0, -0.25])
    assert g[0, :, 6].tolist() == [1, 1, 1, 0, 1, 1]
    assert np.allclose(g[0, 0, 3:6], -1) and np.allclose(g[0, 1, 3:6], 1) and np.allclose(g[0, 2, 3:6], [0, -1, 1])
    assert np.all(g[0, 3, 2:7] == 0)
    assert np.allclose(g[0, 5, 3:6], [1.0, -1.0, 51 / 127.5 - 1])
    print("C2 geo planes: consumer formula values OK")


def check_crop_camera() -> None:
    from python.viz import rv_diff_cond as C

    cam = _cam(w=640, h=480, fx=300.0, fy=310.0, cx=322.3, cy=238.9)
    out = C.crop_camera(cam, [0, 80, 480, 480], 256)
    assert (out.width, out.height) == (256, 256)
    k = 256 / 480
    rng = np.random.default_rng(2)
    p = np.stack([rng.uniform(-10, 10, 500), rng.uniform(2, 50, 500), rng.uniform(-3, 4, 500)], 1)
    u, v, _ = _project(cam, p)
    uc, vc, _ = _project(out, p)
    inside = (u >= 80) & (u < 560) & (v >= 0) & (v < 480)
    assert inside.sum() > 50
    assert np.allclose(uc[inside], (u[inside] - 80) * k, atol=1e-9) and np.allclose(vc[inside], v[inside] * k, atol=1e-9)
    ns = C.crop_camera(cam, [40, 100, 400, 300], 64)  # non-square crop: x scale 64/300, y scale 64/400
    un, vn, _ = _project(ns, p)
    ins = (u >= 100) & (u < 400) & (v >= 40) & (v < 440)
    assert np.allclose(un[ins], (u[ins] - 100) * 64 / 300, atol=1e-9) and np.allclose(vn[ins], (v[ins] - 40) * 64 / 400, atol=1e-9)
    print(f"C3 crop_camera: {int(inside.sum())} points map to floor((u-x0)*k) OK")


def check_depth_alignment() -> None:
    from python.viz import rv_diff_cond as C
    from python.viz import rv_far_view as F

    cam = _cam(w=96, h=80, fx=60.0, fy=60.0)
    rng = np.random.default_rng(3)
    # one point per 4x4 pixel block, jittered inside the block, tiny footprint (radius 0)
    pts, want = [], []
    for by in range(1, 19):
        for bx in range(1, 23):
            u = bx * 4 + rng.uniform(0.1, 3.9)
            v = by * 4 + rng.uniform(0.1, 3.9)
            z = rng.uniform(0.6, 180.0)
            x = (u - cam.cx) / cam.fx * z
            y = -(v - cam.cy) / cam.fy * z
            pts.append(np.asarray(cam.pos) + x * np.asarray(cam.right) + y * np.asarray(cam.up) + z * np.asarray(cam.fwd))
            want.append((int(math.floor(u)), int(math.floor(v)), z))
    pts = np.asarray(pts)
    d = C.zbuffer_depth(pts, np.full(len(pts), 1e-4), cam)
    assert d.shape == (80, 96) and d.dtype == np.float32
    assert int((d > 0).sum()) == len(pts), "every isolated point must fill exactly one pixel"
    packed = C.pack(d, np.full((80, 96, 4), np.nan, np.float32))["depth"].astype(np.float32)
    back = C.pixel_points(packed, cam)
    worst_px, worst_rel = 0.0, 0.0
    for (u, v, z), p in zip(want, pts):
        assert d[v, u] > 0, (u, v)
        worst_rel = max(worst_rel, abs(packed[v, u] - z) / z)
        bu, bv, _ = _project(cam, back[v, u])
        pu, pv, _ = _project(cam, p)
        worst_px = max(worst_px, math.hypot(bu - pu, bv - pv))
    assert worst_rel <= 1e-3, worst_rel
    assert worst_px <= 1.0, worst_px
    # nearest wins
    p_far = np.asarray(cam.pos) + 50.0 * np.asarray(cam.fwd)
    p_near = np.asarray(cam.pos) + 5.0 * np.asarray(cam.fwd)
    d2 = C.zbuffer_depth(np.stack([p_near, p_far]), np.full(2, 1e-4), cam)
    d3 = C.zbuffer_depth(np.stack([p_far, p_near]), np.full(2, 1e-4), cam)
    assert d2.max() == np.float32(5.0) and np.array_equal(d2, d3)
    # near plane (render_splats: z > near_m = 0.05): a point at z = 0.03 is not drawn, z = 0.07 is
    p_n = np.stack([np.asarray(cam.pos) + 0.03 * np.asarray(cam.fwd), np.asarray(cam.pos) + 0.07 * np.asarray(cam.fwd) + 0.0])
    dn = C.zbuffer_depth(p_n[:1], np.full(1, 1e-6), cam)
    assert not (dn > 0).any(), "a point inside the near plane must not be drawn"
    assert (C.zbuffer_depth(p_n[1:], np.full(1, 1e-6), cam) > 0).sum() == 1
    # ground hits beyond DEPTH_MAX are unknown: a level camera 1.2 m up sees ground out to the horizon
    lvl = _cam(w=64, h=400, fx=400.0, fy=400.0, pos=(0.0, 0.0, 1.2))
    gh = C.pixel_points(np.zeros((400, 64)), lvl)
    cz = (gh - np.asarray(lvl.pos)) @ np.asarray(lvl.fwd)
    fin = np.isfinite(gh).all(-1)
    below = np.arange(400)[:, None] + 0.5 > lvl.cy
    assert fin.any() and np.nanmax(np.where(fin, cz, np.nan)) <= 200.0, "ground hit beyond 200 m kept"
    assert (below & ~fin).any(), "rays just below the horizon (hit > 200 m) must be unknown"
    # same footprint rule as the fused render
    n = 20000
    cloud = np.asarray(cam.pos) + np.stack([rng.uniform(-30, 30, n), rng.uniform(-1, 120, n), rng.uniform(-3, 6, n)], 1)
    foot = rng.uniform(0.01, 0.6, n)
    ref = F.render_splats(cloud, np.zeros((n, 3), np.uint8), foot, cam).depth_m
    for chunk in (1, 777, 1 << 20):
        got = C.zbuffer_depth(cloud, foot, cam, chunk=chunk)
        assert np.array_equal(got, ref), f"z-buffer != render_splats depth (chunk {chunk})"
    print(f"C4 depth: {len(pts)} points, max reproj {worst_px:.3f} px, max rel {worst_rel:.2e}; == render_splats depth OK")


def check_bev_alignment() -> None:
    from python.viz import rv_diff_cond as C
    from python.viz import rv_bev_densify as DZ

    cell = DZ.BEV_CELL_M
    # ground points (z = 0) on a 0.05 m lattice over x [-6, 6], y [2, 20], colour = f(cell)
    xs = np.arange(-6.0, 6.0, 0.05) + 0.025
    ys = np.arange(2.0, 20.0, 0.05) + 0.025
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()

    def colour(x, y):
        ix = np.floor(x / cell).astype(np.int64)
        iy = np.floor(y / cell).astype(np.int64)
        return np.stack([(ix * 37) % 256, (iy * 53) % 256, ((ix + iy) * 11) % 256], -1).astype(np.uint8)

    hole = (gx > -1.0) & (gx < 1.0) & (gy > 8.0) & (gy < 11.0)  # no fused point here -> ground-hit lookup
    box = (gx > 2.0) & (gx < 3.0) & (gy > 12.0) & (gy < 13.0)
    keep = ~hole & ~box
    pts = np.stack([gx[keep], gy[keep], np.zeros(keep.sum())], 1)
    cols = colour(pts[:, 0], pts[:, 1])
    # a 1.0 m box (non-ground) on its own cells: a top layer only, so the lookup's height there is the top
    bx, by = np.meshgrid(np.arange(2.0, 3.0, 0.05) + 0.025, np.arange(12.0, 13.0, 0.05) + 0.025)
    bpts = np.concatenate([np.stack([bx.ravel(), by.ravel(), np.full(bx.size, zb)], 1) for zb in (0.5, 1.0)])  # top != lower median
    allp = np.concatenate([pts, bpts])
    allc = np.concatenate([cols, np.full((bpts.shape[0], 3), 200, np.uint8)])
    labels = np.concatenate([np.full(len(pts), 2), np.full(len(bpts), 7)])
    source = np.zeros(len(allp), np.int64)
    foot = np.full(len(allp), 0.05)
    tgt = _cam(w=80, h=60, fx=40.0, fy=40.0, pos=(0.0, 0.0, 1.5), fwd=(0.0, 1.0, -0.35))
    off = np.array([100.0, -50.0, 7.0])  # world = ego origin + off (cell-aligned in x/y; z tests the ego-frame height)
    ident = lambda p: np.asarray(p, float) + off  # noqa: E731
    back = lambda p: np.asarray(p, float) - off  # noqa: E731
    depth, bev = C.conditioning_from_cloud(allp, allc, foot, labels, source, tgt, to_world=ident, to_origin=back,
                                           ground_ids={2}, dynamic_ids=set())
    from dataclasses import replace

    hit = C.pixel_points(np.zeros_like(depth), tgt)  # pure ground hits through the pixel centre (independent of the cloud)
    ok_hit = np.isfinite(hit).all(-1)
    # a pixel is "inside the hole" only when the ground hits of all 4 pixel corners are inside it (a pixel covers ~0.5 m)
    corners = [C.pixel_points(np.zeros_like(depth), replace(tgt, cx=tgt.cx + sx, cy=tgt.cy + sy))
               for sx in (-0.5, 0.5) for sy in (-0.5, 0.5)]
    in_hole = ok_hit.copy()
    for cp in corners:
        in_hole &= np.isfinite(cp).all(-1) & (cp[..., 0] > -0.95) & (cp[..., 0] < 0.95) & (cp[..., 1] > 8.05) & (cp[..., 1] < 10.95)
    on_grid = ok_hit & (hit[..., 0] > -5.8) & (hit[..., 0] < 5.8) & (hit[..., 1] > 2.2) & (hit[..., 1] < 19.8)
    assert in_hole.sum() >= 4, int(in_hole.sum())
    assert np.all(depth[in_hole] == 0), "pixels whose whole footprint is in the hole must have no fused depth"
    assert np.all(np.isnan(bev[in_hole, 0])) and np.all(bev[in_hole, 1:4] == 0), "no BEV cell exists there: nothing invented"
    pp = C.pixel_points(depth, tgt)
    px_, py_ = np.nan_to_num(pp[..., 0], nan=1e9), np.nan_to_num(pp[..., 1], nan=1e9)
    # pixels whose fused point is >= 0.3 m from every lattice / hole / box edge (a pixel spans up to ~0.5 m of ground)
    grid_px = on_grid & (depth > 0) & (np.abs(px_) < 5.7) & (py_ > 2.3) & (py_ < 19.7)
    grid_px &= ~((px_ > -1.3) & (px_ < 1.3) & (py_ > 7.7) & (py_ < 11.3)) & ~((px_ > 1.7) & (px_ < 3.3) & (py_ > 11.7) & (py_ < 13.3))
    assert grid_px.sum() > 200
    want = colour(pp[..., 0], pp[..., 1]).astype(np.float32)
    got = bev[..., 1:4]
    exact = np.all(got == want, -1)
    ok_n = np.zeros_like(exact)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ok_n |= np.all(got == colour(pp[..., 0] + dx * cell, pp[..., 1] + dy * cell).astype(np.float32), -1)
    assert ok_n[grid_px].all(), "BEV colour is not the pixel's own cell (or a border neighbour)"
    assert exact[grid_px].mean() > 0.9, exact[grid_px].mean()
    assert np.allclose(bev[grid_px, 0], 0.0), "ground height must be 0 in the ego frame"
    # the densify fills are part of both outputs: drawn into depth, and their cells are in the BEV table
    st: dict = {}
    C.conditioning_from_cloud(allp, allc, foot, labels, source, tgt, to_world=ident, to_origin=back, ground_ids={2},
                              dynamic_ids=set(), stats=st)
    res = DZ.densify(ident(allp), allc, foot, labels, source, ground_ids={2}, dynamic_ids=set(), agreement=False)
    assert st["n_fills"] == res.fill.keys.size > 0, (st, res.fill.keys.size)
    tk = C.bev_table(res)[0]
    assert tk.size == int(res.grid.seen.sum()) + res.fill.keys.size and np.all(np.isin(res.fill.keys, tk))
    hi = _cam(w=640, h=480, fx=320.0, fy=320.0, pos=(0.0, 0.0, 1.5), fwd=(0.0, 1.0, -0.35))  # px << cell: fills visible
    d_hi, _ = C.conditioning_from_cloud(allp, allc, foot, labels, source, hi, to_world=ident, to_origin=back, ground_ids={2},
                                        dynamic_ids=set())
    cam_only = C.zbuffer_depth(allp, res.foot, hi)
    assert int(((d_hi > 0) & (cam_only == 0)).sum()) > 0, "fill points must be drawn into the depth"
    # pixels WITHOUT a fused point: the lookup goes through the ground hit. Full-grid table, depth all 0.
    fx_, fy_ = gx + 0.0, gy + 0.0
    full = DZ.densify(np.stack([fx_, fy_, np.zeros(fx_.size)], 1) + off, colour(fx_, fy_), np.full(fx_.size, 0.05),
                      np.full(fx_.size, 2), np.zeros(fx_.size, np.int64), ground_ids={2}, dynamic_ids=set(), agreement=False)
    bz = C.sample_bev(np.zeros_like(depth), tgt, C.bev_table(full), cell, to_world=ident, to_origin=back)
    gpx = on_grid
    exact_h = np.all(bz[..., 1:4] == colour(hit[..., 0], hit[..., 1]).astype(np.float32), -1)
    assert exact_h[gpx].all(), "ground-hit lookup must give the hit cell's colour"
    assert np.allclose(bz[gpx, 0], 0.0) and np.all(np.isnan(bz[~ok_hit, 0])), "height 0 on the ground, unknown above the horizon"
    known = gpx
    on_box = (depth > 0) & (px_ > 2.05) & (px_ < 2.95) & (py_ > 12.05) & (py_ < 12.95)
    assert on_box.sum() >= 2, int(on_box.sum())
    assert np.all(np.all(bev[on_box, 1:4] == 200, -1)), "box pixels must look up the box cells"
    assert np.allclose(bev[on_box, 0], 1.0, atol=1e-5), bev[on_box, 0]
    print(f"C5 BEV: {int(grid_px.sum())} px with a point ({exact[grid_px].mean():.3f} exact cell), {int(known.sum())} ground-hit px"
          f" exact, {int(in_hole.sum())} hole px unknown, box top 1.0 m OK")


def _synth_clip(root: Path) -> Path:
    import test_rv_far_preview as TFP

    return TFP.build_clip(root)


def check_held_out(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip_dir = _synth_clip(tmp / "a")

    def run():
        clip = P.Clip(clip_dir)
        arrs, info = C.export_pair(P, clip, 6, "pillarL", [0, 2, 12, 12], 64)
        return arrs, info

    a0, info0 = run()
    assert "pillarL" not in info0["source_cams"] and len(info0["source_cams"]) == 7, info0
    assert P.RIG == tuple(P.F.RV_FAR_RIG) and "pillarL" in P.RIG, "RIG must be restored after the export"
    assert (a0["depth"] > 0).any() and np.isfinite(a0["bev"][..., 0].astype(np.float32)).any(), "vacuous export"
    clip = P.Clip(clip_dir)
    with C.held_out(P, "pillarL"):
        cloud_all, _ = P.gather(clip, 6, "all", P.road_classes(clip.sem))
        cloud_road, _ = P.gather(clip, 6, "road", P.road_classes(clip.sem))
    assert info0["n_points"] == cloud_all.pts.shape[0] > cloud_road.pts.shape[0], "export must use every non-sky pixel (mask all)"

    class LeakyP:  # a gather that (wrongly) reports the target camera: the export's own check must refuse
        def __getattr__(self, k):
            return getattr(P, k)

        @staticmethod
        def gather(*a, **k):
            with C.held_out(P, "pillarL"):  # the real module's RIG (the export patched only this proxy's attribute)
                cl, used = P.gather(*a, **k)
            return cl, {**used, "pillarL": 0}

    try:
        C.export_pair(LeakyP(), clip, 6, "pillarL", [0, 2, 12, 12], 64)
    except C.HoldoutLeak as e:
        assert "in the fused cloud" in str(e), e  # the export's own check, not the file guard
    else:
        raise AssertionError("a gather reporting the target cam must raise HoldoutLeak")
    rng = np.random.default_rng(4)
    for f in sorted((clip_dir / "raw").glob("pillarL*/*/*.png")):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        noise = rng.integers(0, np.iinfo(img.dtype).max, img.shape, dtype=img.dtype)
        assert cv2.imwrite(str(f), noise)
    a1, _ = run()
    for k in a0:
        assert a0[k].tobytes() == a1[k].tobytes(), f"held-out cam data changed {k}"
    shutil.rmtree(clip_dir / "raw" / "pillarL_depth")
    shutil.rmtree(clip_dir / "raw" / "pillarL")
    a2, _ = run()
    for k in a0:
        assert a0[k].tobytes() == a2[k].tobytes(), f"deleting the held-out cam changed {k}"
    changed = 0
    for f in sorted(p for c in ("narrow", "main", "wide", "repeatL", "rear") for p in (clip_dir / "raw").glob(f"{c}_depth/*/*.png")):
        changed += 1
        d = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        d[5:9, :] = 2500  # 25 m instead of 40 m
        assert cv2.imwrite(str(f), d)
    assert changed > 0
    a3, _ = run()
    assert a3["depth"].tobytes() != a0["depth"].tobytes(), "a source cam change must change the export (non-vacuous)"
    # the guard: any held-out file read raises
    clip = P.Clip(clip_dir)
    with C.held_out(P, "narrow"):
        try:
            clip.frame_file("narrow", 0)
        except C.HoldoutLeak:
            pass
        else:
            raise AssertionError("held-out frame read did not raise")
        assert "narrow" not in P.RIG
    assert "narrow" in P.RIG
    print("C6 held-out: noise / delete held-out cam -> byte-identical; source change -> differs; guard raises OK")


def _write_pairs(tmp: Path, clip_dir: Path):
    pairs = tmp / "pairs"
    for split, cam, row in (("train", "pillarL", 4), ("train", "pillarR", 6), ("val", "pillarL", 8)):
        clip = "cA" if split == "train" else "cB"
        d = pairs / split
        d.mkdir(parents=True, exist_ok=True)
        meta = {"clip": clip, "cam": cam, "row": row, "size": 64, "crop": [0, 2, 12, 12], "source_cams": [], "split": split}
        np.savez_compressed(d / f"{clip}__{cam}__r{row:05d}.npz", meta=np.array(json.dumps(meta)),
                            layer=np.zeros((64, 64), np.uint8))
    split = tmp / "split.json"
    split.write_text(json.dumps({"train": ["cA"], "val": ["cB"], "holdout": []}))
    return pairs, split, hashlib.sha256(split.read_bytes()).hexdigest()


def check_cli(tmp: Path) -> None:
    clip_dir = _synth_clip(tmp / "c")
    pairs, split, sha = _write_pairs(tmp, clip_dir)
    py = sys.executable
    exe = str(ROOT / "scripts" / "rv_diff_cond_export.py")
    base = [py, exe, "--pairs-dir", str(pairs), "--split", str(split), "--clip", f"cA={clip_dir}", "--clip", f"cB={clip_dir}"]
    bad = subprocess.run(base + ["--out", str(tmp / "o0"), "--expected-split-sha", "0" * 64], capture_output=True, text=True)
    assert bad.returncode == 2 and "refused: split sha256" in bad.stderr, (bad.returncode, bad.stderr[-400:])
    outs = []
    for k in (1, 2):
        r = subprocess.run(base + ["--out", str(tmp / f"o{k}"), "--expected-split-sha", sha], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(tmp / f"o{k}")
    man = json.loads((outs[0] / "manifest.json").read_text())
    assert len(man["files"]) == 3 and man["split_sha256"] == sha
    assert (outs[0] / "manifest.sha256").read_text().split()[0] == hashlib.sha256((outs[0] / "manifest.json").read_bytes()).hexdigest()
    for e in man["files"]:
        f = outs[0] / e["file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == e["sha256"], e
        z0, z1 = np.load(f, allow_pickle=False), np.load(outs[1] / e["file"], allow_pickle=False)
        for k in ("depth", "bev", "geo"):
            assert z0[k].dtype == np.float16 and z0[k].tobytes() == z1[k].tobytes(), (e["file"], k)
        meta = json.loads(str(z0["meta"]))
        assert meta["cam"] not in meta["source_cams"] and meta["depth_kind"] == "planar_z"
    # a pair sitting in a split its clip is not in -> refused
    (pairs / "val" / "cA__pillarL__r00010.npz").write_bytes((pairs / "train" / "cA__pillarL__r00004.npz").read_bytes())
    r = subprocess.run(base + ["--out", str(tmp / "o3"), "--expected-split-sha", sha], capture_output=True, text=True)
    assert r.returncode == 2 and "refused: pair" in r.stderr, (r.returncode, r.stderr[-400:])
    assert not (tmp / "o3" / "manifest.json").exists(), "a refused run must not write a manifest"
    print("C7 CLI: manifest + per-file sha, rerun byte-identical, wrong split sha / misplaced pair refused (exit 2) OK")


# ---- opt-in memory fill (prereg amendment 1) ----

def _wall(y=12.0, x0=-2.0, x1=2.0, z0=0.0, z1=3.0, step=0.1, label=0):
    xs = np.arange(x0, x1 + 1e-9, step)
    zs = np.arange(z0, z1 + 1e-9, step)
    gx, gz = np.meshgrid(xs, zs)
    p = np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], 1)
    return p, np.full(p.shape[0], label, np.int32)


def _cloud(p, lab, src=0, rgb=(10, 200, 30)):
    n = p.shape[0]
    return p, np.tile(np.asarray(rgb, np.uint8), (n, 1)), np.full(n, 0.2), lab, np.full(n, src, np.int64)


def _ident(q):
    return np.asarray(q, np.float64)


def _cond(cam, cur, mem=None, t_now=None, dyn=(5,), stats=None, off=(0.0, 0.0, 0.0)):
    """off != 0: the world frame is the ego frame shifted by off (so to_world / to_origin are not the identity)."""
    from python.viz import rv_diff_cond as C

    p, c, f, lab, src = cur
    o = np.asarray(off, np.float64)
    return C.conditioning_from_cloud(p, c, f, lab, src, cam, to_world=lambda q: np.asarray(q, np.float64) + o,
                                     to_origin=lambda q: np.asarray(q, np.float64) - o, ground_ids={2}, dynamic_ids=set(dyn),
                                     stats=stats, memory=mem, t_now=t_now)


def _mem_with(ticks, dyn=(5,), off=(0.0, 0.0, 0.0)):
    from python.viz import rv_bev_densify as DZ

    mem = DZ.BevMemory()
    for (p, c, f, lab, src), t in ticks:
        mem.ingest(p + np.asarray(off, np.float64), c, lab, src, t, dynamic_ids=set(dyn))
    return mem


def check_memory_coverage_and_planar(off=(0.0, 0.0, 0.0)) -> None:
    from python.viz import rv_diff_cond as C

    cam = _cam(w=64, h=64, fx=60.0, fy=60.0)
    wall, wl = _wall()
    far = np.array([[30.0, 40.0, 1.0]])  # something the camera sees now elsewhere, so the BEV grid is non-empty
    cur = _cloud(far, np.zeros(1, np.int32), src=1)
    mem = _mem_with([(_cloud(wall, wl), 0.0)], off=off)
    d_off, _ = _cond(cam, cur, off=off)
    st: dict = {}
    d_on, bev_on = _cond(cam, cur, mem, 1.0, stats=st, off=off)
    ok_off, ok_on = d_off > 0, d_on > 0
    assert ok_off.sum() <= 1 and ok_on.sum() > 300, (int(ok_off.sum()), int(ok_on.sum()))  # C8: memory-only coverage
    assert st["px_mem"] + st["px_fill"] + st["px_cam"] + st["px_none"] == 64 * 64, st
    assert st["px_mem"] >= ok_on.sum() - 1 and st["px_none"] == 64 * 64 - ok_on.sum(), st
    assert st["mem_points"] > 100 and st["mem_dynamic_label_pts"] == 0 and st["mem_in_dynamic_3x3_pts"] == 0, st
    from python.viz import rv_bev_densify as DZ

    p_, c_, f_, l_, s_ = cur  # independent of conditioning_from_cloud: the memory-only depth == a z-buffer of the drawn memory points at #369's footprint
    o_ = np.asarray(off, np.float64)
    res = DZ.densify(p_ + o_, c_, f_, l_, s_, ground_ids={2}, dynamic_ids={5}, memory=mem, t_now=1.0, agreement=False)
    assert res.mem_pts.shape[0] > 100 and np.all(res.mem_foot > 0.05)
    z_ref = C.zbuffer_depth(res.mem_pts - o_, res.mem_foot, cam)
    z_far = C.zbuffer_depth(p_, f_, cam)
    only = (z_far == 0)
    assert np.array_equal(d_on[only], z_ref[only]) and (z_ref > 0).sum() == ok_on.sum(), "memory depth != z-buffer of the drawn memory points"
    # C9: planar z. the wall is the plane y = 12 and the camera looks down +y from y = 0: every memory pixel reads 12 m (not the ray length)
    vals = d_on[ok_on & (d_off == 0)]
    assert np.allclose(vals, 12.0, rtol=1e-3), (vals.min(), vals.max())
    ray = np.hypot(np.hypot(*(_pix_off(cam)[ok_on & (d_off == 0)].T)), 12.0)
    assert ray.max() > 12.1, "fixture must be off-axis, else planar z == ray length and the check is vacuous"
    # the BEV lookup also sees the remembered cells (height = cell top in the ego frame, colour = the memory colour)
    hb = bev_on[ok_on & (d_off == 0)]
    assert np.isfinite(hb[:, 0]).mean() > 0.9 and np.allclose(hb[np.isfinite(hb[:, 0]), 1:], [10, 200, 30]), hb[:3]
    hh = hb[np.isfinite(hb[:, 0]), 0]  # the wall is 0..3 m high in the ego frame: cell top = its highest remembered voxel (~2.8-3.0 m)
    assert hh.min() >= 2.7 and hh.max() <= 3.0 + 1e-3, (hh.min(), hh.max())
    if tuple(off) != (0.0, 0.0, 0.0):
        print(f"C8/C9 with the world frame shifted by {tuple(off)}: memory depth / BEV height / colour in the ego frame OK")
        return
    # C9b: nearest_depth over the layers == one z-buffer over every point (what the flag-off path does for camera + fill)
    rng = np.random.default_rng(3)
    pts = np.concatenate([rng.uniform([-3, 5, 0], [3, 30, 3], (400, 3)) for _ in range(3)])
    ft = rng.uniform(0.05, 0.6, 1200)
    z_all = C.zbuffer_depth(pts, ft, cam)
    zs = [C.zbuffer_depth(pts[k * 400:(k + 1) * 400], ft[k * 400:(k + 1) * 400], cam) for k in range(3)]
    dn, srcix = C.nearest_depth(*zs)
    assert np.array_equal(dn, z_all) and np.array_equal(srcix >= 0, z_all > 0), "layered nearest != single z-buffer"
    tie = np.array([[0.0, 5.0, 7.0]], np.float32)
    dt, st_ = C.nearest_depth(tie, np.array([[3.0, 5.0, 0.0]], np.float32), tie)
    assert dt.tolist() == [[3.0, 5.0, 7.0]] and st_.tolist() == [[1, 0, 0]], (dt, st_)  # nearest wins; an exact tie -> the first layer; 0 = none
    assert C.nearest_depth(np.zeros((1, 2), np.float32))[1].tolist() == [[-1, -1]]
    print(f"C8 coverage: wall px off={int(ok_off.sum())} on={int(ok_on.sum())} (trace mem={st['px_mem']} none={st['px_none']}); "
          f"C9 planar z: memory px read 12 m (ray up to {ray.max():.1f} m), layered == single z-buffer OK")


def check_memory_camera_first() -> None:
    """amend2 A2-D1: a stale memory wall NEARER than a live camera wall never overrides a live pixel; memory still fills the rest."""
    cam = _cam(w=64, h=64, fx=60.0, fy=60.0)
    live, ll = _wall(y=20.0, x0=-4.0, x1=4.0, z0=0.0, z1=6.0)  # what the camera sees now: a wall 20 m away
    stale, sl = _wall(y=12.0, x0=-6.0, x1=6.0, z0=0.0, z1=3.0)  # remembered earlier: a wider wall 12 m away (in front of it, other cells)
    cur = _cloud(live, ll, src=1)
    mem = _mem_with([(_cloud(stale, sl), 0.0)])
    d_off, _ = _cond(cam, cur)
    st: dict = {}
    d_on, _ = _cond(cam, cur, mem, 1.0, stats=st)
    far = _cloud(np.array([[30.0, 40.0, 1.0]]), np.zeros(1, np.int32), src=1)
    z_mem = _cond(cam, far, mem, 1.0)[0]  # the memory alone
    live_px = d_off > 0
    nearer = live_px & (z_mem > 0) & (z_mem < d_off)
    assert live_px.sum() > 100 and nearer.sum() > 50, "vacuous: memory must be nearer than the live wall on many live pixels"
    assert np.array_equal(d_on[live_px], d_off[live_px]), "memory overrode a live camera pixel"
    assert st["px_mem_shadowed"] == nearer.sum(), (st["px_mem_shadowed"], int(nearer.sum()))
    fill = (~live_px) & (z_mem > 0)
    assert fill.sum() > 100 and np.array_equal(d_on[fill], z_mem[fill]), "memory must still fill every pixel with no live depth"
    assert st["px_mem"] == fill.sum() and st["px_cam"] + st["px_fill"] == live_px.sum(), st
    assert (d_on > 0).sum() == (live_px | (z_mem > 0)).sum(), "coverage is the union of live and memory pixels"
    print(f"C8c camera-first: {int(nearer.sum())} live px with a nearer stale memory point keep their live depth; {int(fill.sum())} empty px filled from memory OK")


def _pix_off(cam):
    vv, uu = np.mgrid[0:cam.height, 0:cam.width]
    return np.stack([(uu + 0.5 - cam.cx) / cam.fx * 12.0, (vv + 0.5 - cam.cy) / cam.fy * 12.0], -1)


def check_memory_dynamic() -> None:
    cam = _cam(w=64, h=64, fx=60.0, fy=60.0)
    wall, wl = _wall()
    car_box, _ = _wall(y=12.0, x0=-0.4, x1=0.4, z0=0.6, z1=1.4)
    far = _cloud(np.array([[30.0, 40.0, 1.0]]), np.zeros(1, np.int32), src=1)
    # (a) a car seen at an earlier tick is never remembered, nor the wall points in the 3x3 around it
    t0 = _cloud(np.concatenate([wall, car_box]), np.concatenate([wl, np.full(car_box.shape[0], 5, np.int32)]))
    mem = _mem_with([(t0, 0.0)])
    d_clean, _ = _cond(cam, far, _mem_with([(_cloud(wall, wl), 0.0)]), 1.0)
    st: dict = {}
    d, _ = _cond(cam, far, mem, 1.0, stats=st)
    assert st["mem_dynamic_label_pts"] == 0 and st["mem_in_dynamic_3x3_pts"] == 0, st
    cx0, cy0 = int(cam.cx - 0.4 * 60 / 12), int(cam.cy - 0.4 * 60 / 12)
    hole = d[cy0 + 2: cam.height - cy0 - 2, cx0 + 2: cam.width - cx0 - 2]
    # the car's own pixels (and one 0.2 m cell around them) hold no memory depth; the wall beside the car still does
    assert (hole > 0).sum() == 0, int((hole > 0).sum())
    assert (d_clean > 0).sum() > (d > 0).sum() + 20 and (d > 0).sum() > 200, (int((d_clean > 0).sum()), int((d > 0).sum()))
    # (b) memory of a static wall, then a car appears in front of it NOW: the 3x3 around the car cells draws nothing from memory
    now = _cloud(car_box, np.full(car_box.shape[0], 5, np.int32), src=1)
    mem2 = _mem_with([(_cloud(wall, wl), 0.0)])
    st2: dict = {}
    d2, _ = _cond(cam, now, mem2, 1.0, stats=st2)
    assert st2["mem_dynamic_label_pts"] == 0 and st2["mem_in_dynamic_3x3_pts"] == 0, st2
    # independent of the stats: the BEV is x-y, so the 3x3 around the car cells blocks whole columns: x cells -2..1 (+-0.4 m) widened by one
    # cell = x in [-0.6, 0.6) at every height. No drawn memory point there, and no memory-only pixel inside the car's own columns.
    from python.viz import rv_bev_densify as DZ

    p, c, f, lab, src = _cloud(car_box, np.full(car_box.shape[0], 5, np.int32), src=1)
    res = DZ.densify(p, c, f, lab, src, ground_ids={2}, dynamic_ids={5}, memory=mem2, t_now=1.0, agreement=False)
    assert res.mem_pts.shape[0] > 100, "vacuous: memory must draw the wall beside the car"
    assert not ((res.mem_pts[:, 0] >= -0.6 - 1e-9) & (res.mem_pts[:, 0] < 0.6 - 1e-9)).any(), "memory drawn in the 3x3 of a car cell"
    mo = (d2 > 0) & (_cond(cam, now)[0] == 0)
    ys, xs = np.nonzero(mo)
    wx = (xs + 0.5 - cam.cx) / cam.fx * 12.0
    assert mo.sum() > 100 and not (np.abs(wx) <= 0.3).any(), int((np.abs(wx) <= 0.3).sum())
    # (c) the car is erased from memory when seen as a car later: the earlier static voxels under it do not come back next tick
    mem3 = _mem_with([(_cloud(wall, wl), 0.0), (now, 0.5)])
    d3, _ = _cond(cam, far, mem3, 1.0)
    assert (d3 > 0).sum() < (d_clean > 0).sum(), "voxels in the 3x3 of a later-seen car must be erased from memory"
    print(f"C10 dynamic: car never remembered ({int((d_clean > 0).sum()) - int((d > 0).sum())} px withheld around it), nothing drawn in the 3x3 of a car cell now / earlier OK")


def check_memory_dynamic_detectors() -> None:
    """The M4 audit counters are not vacuous: a crafted densify result with a car-labelled memory point / a memory point in the 3x3
    of a car cell makes them count."""
    from dataclasses import replace

    from python.viz import rv_bev_densify as DZ

    cam = _cam(w=64, h=64, fx=60.0, fy=60.0)
    wall, wl = _wall()
    car_box, _ = _wall(y=12.0, x0=-0.4, x1=0.4, z0=0.6, z1=1.4)
    now = _cloud(car_box, np.full(car_box.shape[0], 5, np.int32), src=1)
    mem = _mem_with([(_cloud(wall, wl), 0.0)])
    orig = DZ.densify

    def bad(*a, **k):
        r = orig(*a, **k)
        extra = np.array([[0.0, 12.0, 1.0], [3.0, 12.0, 1.0]])  # one inside the car's 3x3 columns, one outside
        return replace(r, mem_pts=np.concatenate([r.mem_pts, extra]), mem_cols=np.concatenate([r.mem_cols, np.full((2, 3), 9, np.uint8)]),
                       mem_foot=np.concatenate([r.mem_foot, np.full(2, 0.2)]), mem_labels=np.concatenate([r.mem_labels, np.array([5, 0], np.int32)]))

    DZ.densify = bad
    try:
        st: dict = {}
        _cond(cam, now, mem, 1.0, stats=st)
    finally:
        DZ.densify = orig
    assert st["mem_dynamic_label_pts"] == 1 and st["mem_in_dynamic_3x3_pts"] == 1, st
    assert st["mem_voxels_dynamic"] == 0, st
    mem._lab[0] = 5  # a car voxel sitting in the memory itself is counted too
    st2: dict = {}
    _cond(cam, now, mem, 1.0, stats=st2)
    assert st2["mem_voxels_dynamic"] == 1, st2
    print("C10b M4 audit counters count a crafted violation (car label, 3x3 cell, car voxel in memory) and are 0 otherwise OK")


GOLDEN_FLAGOFF = {  # sha256[:16] of the packed arrays, taken from the d82cd04 code (logs/rv_cond/golden_flagoff_d82cd04.json)
    "narrow@10": ("05fec47afee7e37d", "a4d37399e75c001e", "44b804a87334605a", 3702),
    "pillarL@4": ("192c0010840502d4", "d5ee8bbe806cf57c", "c544cbf6099e23fb", 345),
    "pillarL@6": ("192c0010840502d4", "d5ee8bbe806cf57c", "c544cbf6099e23fb", 345),
    "pillarR@8": ("913cfee019de4ed7", "72b6669746d146cb", "2c6debea4a2155b8", 327),
}


def check_flag_off_identity(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip = P.Clip(_synth_clip(tmp / "g"))
    n_diff = 0
    for key, (hb, hd, hg, nv) in GOLDEN_FLAGOFF.items():
        cam, row = key.split("@")[0], int(key.split("@")[1])
        for kw in ({}, {"memory_ticks": 0}):
            arrs, info = C.export_pair(P, clip, row, cam, [0, 2, 12, 12], 64, **kw)
            got = tuple(hashlib.sha256(arrs[k].tobytes()).hexdigest()[:16] for k in ("bev", "depth", "geo"))
            assert got == (hb, hd, hg) and int((arrs["depth"] > 0).sum()) == nv, (key, kw, got)
            assert not any(k.startswith(("px_", "mem_")) for k in info), info
        on, _ = C.export_pair(P, clip, row, cam, [0, 2, 12, 12], 64, memory_ticks=12)
        n_diff += on["depth"].tobytes() != arrs["depth"].tobytes()
    assert n_diff >= 2, "non-vacuous: the flag must change the output on the synthetic clip"
    print(f"C11 flag off: {len(GOLDEN_FLAGOFF)} pairs == d82cd04 golden hashes (default and memory_ticks=0); flag on differs on {n_diff}/4 OK")


def check_memory_held_out(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip_dir = _synth_clip(tmp / "m")

    def run(**kw):
        return C.export_pair(P, P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, **kw)

    a0, i0 = run()
    assert i0["mem_ticks_ingested"] == 8 and i0["px_mem"] > 0 and "pillarL" not in i0["source_cams"], i0
    # independent replica of the warm-up (same inputs, written out here): the export's memory holds exactly these voxels
    from python.viz import rv_bev_densify as DZ

    rp = P.Clip(clip_dir)
    road = P.road_classes(rp.sem)
    dyn = {rp.sem[n] for n in P.VEHICLE_CLASSES if n in rp.sem}
    ref = DZ.BevMemory()
    for k in range(0, 8):
        with C.held_out(P, "pillarL"):
            cl_k, _ = P.gather(rp, k, "all", road)
        ref.ingest(rp.to_world(cl_k.pts, k), cl_k.cols, cl_k.labels, cl_k.cam_index, float(rp.t[k]), dynamic_ids=dyn)
    assert i0["mem_voxels"] == len(ref) > 1000, (i0["mem_voxels"], len(ref))
    cache: dict = {}
    a_c, i_c = run(gather_cache=cache)
    assert all(a0[k].tobytes() == a_c[k].tobytes() for k in a0) and {k[2] for k in cache} == set(range(0, 8)), sorted(cache)
    n_g = [0]
    real_gather = P.gather

    def counting(*a, **k):
        n_g[0] += 1
        return real_gather(*a, **k)

    P.gather = counting
    try:
        C.export_pair(P, P.Clip(clip_dir), 9, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, gather_cache=cache)
    finally:
        P.gather = real_gather
    assert n_g[0] == 2, f"row 9 with a warm cache gathers its own tick + the one new warm-up tick 8 only, got {n_g[0]}"
    a_c2, _ = C.export_pair(P, P.Clip(clip_dir), 9, "pillarL", [0, 2, 12, 12], 64, memory_ticks=3, gather_cache=cache)
    assert {k[2] for k in cache} == {6, 7, 8}, "cache must be pruned to the window of the last call"
    ref, _ = C.export_pair(P, P.Clip(clip_dir), 9, "pillarL", [0, 2, 12, 12], 64, memory_ticks=3)
    assert all(ref[k].tobytes() == a_c2[k].tobytes() for k in ref), "gather cache changed the output"

    class LeakyP:  # a gather that reports the target camera at a warm-up tick: refused, not remembered
        def __getattr__(self, k):
            return getattr(P, k)

        @staticmethod
        def gather(clip, i, *a, **k):
            with C.held_out(P, "pillarL"):
                cl, used = P.gather(clip, i, *a, **k)
            return cl, ({**used, "pillarL": 0} if i == 5 else used)

    try:
        C.export_pair(LeakyP(), P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12)
    except C.HoldoutLeak as e:
        assert "warm-up cloud of tick 5" in str(e), e
    else:
        raise AssertionError("a warm-up gather reporting the target cam must raise HoldoutLeak")
    rng = np.random.default_rng(5)
    for f in sorted((clip_dir / "raw").glob("pillarL*/*/*.png")):  # every row: warm-up rows 0..7 included
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        assert cv2.imwrite(str(f), rng.integers(0, np.iinfo(img.dtype).max, img.shape, dtype=img.dtype))
    a1, _ = run()
    assert all(a0[k].tobytes() == a1[k].tobytes() for k in a0), "held-out cam data (warm-up rows) changed the memory export"
    shutil.rmtree(clip_dir / "raw" / "pillarL_depth")
    shutil.rmtree(clip_dir / "raw" / "pillarL")
    a2, _ = run()
    assert all(a0[k].tobytes() == a2[k].tobytes() for k in a0), "deleting the held-out cam changed the memory export"
    for f in sorted(p for c in ("narrow", "main", "wide", "repeatL", "rear") for p in (clip_dir / "raw").glob(f"{c}_depth/*/00000[0-5].png")):
        d = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        d[5:9, :] = 2500
        assert cv2.imwrite(str(f), d)
    a3, _ = run()
    assert a3["depth"].tobytes() != a0["depth"].tobytes(), "a source change at a WARM-UP row must change the export (memory is live)"
    print("C12 held-out with memory: noise / delete target cam at every row -> byte-identical; warm-up source change -> differs; "
          "warm-up leak raises; gather cache pure + pruned OK")


def check_memory_age_and_cars(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    # (a) the age cap (15 s since rv-bev-objmem) is applied with the recorded tick times: stretching the clock x5 (2.5 s / tick) ages ticks 0..3 out at row 8
    clip_dir = _synth_clip(tmp / "age")
    _, i_norm = C.export_pair(P, P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12)
    clip = P.Clip(clip_dir)
    clip.t = clip.t * 5.0
    _, i_str = C.export_pair(P, clip, 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12)
    assert i_str["mem_voxels"] < i_norm["mem_voxels"] and i_str["mem_points"] < i_norm["mem_points"], (i_norm, i_str)
    # (b) cars: a car-labelled block in the source cams at every row is never stored (through the export path, warm-up ticks included)
    clip_dir = _synth_clip(tmp / "car")
    cj = json.loads((clip_dir / "sem_classes.json").read_text())
    cj["classes"]["5"] = "CAR"
    (clip_dir / "sem_classes.json").write_text(json.dumps(cj))
    for cid in ("narrow", "main", "wide"):
        for f in sorted((clip_dir / "raw").glob(f"{cid}_sem/*/*.png")):
            a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            a[5:9, 10:50] = 5
            assert cv2.imwrite(str(f), a)
    clip = P.Clip(clip_dir)
    assert clip.sem.get("CAR") == 5
    with C.held_out(P, "pillarL"):
        cl, _ = P.gather(clip, 5, "all", P.road_classes(clip.sem))
    assert (cl.labels == 5).sum() > 15, "vacuous: the fixture must put car-labelled points in the cloud"
    _, i_car = C.export_pair(P, clip, 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12)
    assert i_car["mem_voxels_dynamic"] == 0 and i_car["mem_dynamic_label_pts"] == 0 and i_car["mem_in_dynamic_3x3_pts"] == 0, i_car
    assert i_car["mem_voxels"] > 0
    print(f"C12b memory: age cap uses the recorded clock (voxels {i_norm['mem_voxels']} -> {i_str['mem_voxels']} at x5); "
          f"car-labelled points ({int((cl.labels == 5).sum())} per tick) never reach memory through the export path OK")


def check_cli_cache_reuse(tmp0: Path) -> None:
    """The exporter hands one gather cache to every pair: consecutive rows of a cam gather each earlier tick once."""
    import rv_diff_cond_export as X
    import rv_far_preview as P

    tmp = tmp0 / "clicache"
    tmp.mkdir()
    clip_dir = _synth_clip(tmp / "cc")
    pairs = tmp / "pairs" / "train"
    pairs.mkdir(parents=True)
    for row in (5, 6, 7):
        meta = {"clip": "cA", "cam": "pillarL", "row": row, "size": 64, "crop": [0, 2, 12, 12], "source_cams": [], "split": "train"}
        np.savez_compressed(pairs / f"cA__pillarL__r{row:05d}.npz", meta=np.array(json.dumps(meta)), layer=np.zeros((64, 64), np.uint8))
    split = tmp / "split.json"
    split.write_text(json.dumps({"train": ["cA"], "val": [], "holdout": []}))
    sha = hashlib.sha256(split.read_bytes()).hexdigest()
    n_g = [0]
    real_gather = P.gather

    def counting(*a, **k):
        n_g[0] += 1
        return real_gather(*a, **k)

    P.gather = counting
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            X.main(["--pairs-dir", str(tmp / "pairs"), "--split", str(split), "--expected-split-sha", sha, "--clip", f"cA={clip_dir}",
                    "--out", str(tmp / "out"), "--memory-fill"])
    finally:
        P.gather = real_gather
    assert n_g[0] == 3 + 7, f"3 own ticks + warm-up ticks 0..6 once each = 10 gathers, got {n_g[0]}"
    print("C13b exporter shares one gather cache across pairs (10 gathers for rows 5,6,7 instead of 21) OK")


def check_coverage_script(tmp0: Path) -> None:
    """scripts/rv_diff_cond_coverage.py: M1 statistic / bar edge, PASS/FAIL words + exit codes, M2 identity, trace, multi-cache merge, holdout refusal."""
    import rv_diff_cond_coverage as K

    tmp = tmp0 / "covs"
    tmp.mkdir()

    def make(name, covs, n_clip000=0, tweak=None, holdout=False, holdout_meta=False, dyn=0, dyn3=0, mismatch=False, cam_in_src=False):
        root = tmp / name
        files, per_pair = [], []
        for n, cv in enumerate(list(covs) + [0.1] * n_clip000):
            clip = "clip015" if n < len(covs) else "clip000"
            sp = "holdout" if (holdout and n == 0) else ("val" if clip == "clip015" else "train")
            fn = f"{sp}/{clip}__pillarL__r{n:05d}.npz"
            d = np.zeros((256, 256), np.float16)
            d.reshape(-1)[: int(round(cv * 65536))] = 3.0
            bev = np.zeros((256, 256, 4), np.float16)
            if tweak and n == 0:
                if tweak == "bev":
                    bev[0, 0, 0] = 1.0
                else:
                    d.reshape(-1)[-1] = 250.0 if tweak == "range" else 3.0
            meta = {"clip": clip, "cam": "pillarL", "row": n, "split": "holdout" if (holdout_meta and n == 0) else sp,
                    "source_cams": ["main", "pillarL"] if (cam_in_src and n == 0) else ["main"]}
            (root / fn).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(root / fn, depth=d, bev=bev, geo=np.zeros((256, 256, 7), np.float16), meta=np.array(json.dumps(meta)))
            files.append({"file": fn})
            per_pair.append({"pair": fn, "s": 1.0, "load1": 1.0, "px_cam": 100, "px_fill": 0, "px_mem": int(round(cv * 65536)) - 100,
                             "px_none": 65536 - int(round(cv * 65536)), "px_mem_shadowed": 7, "mem_dynamic_label_pts": dyn if n == 0 else 0, "mem_in_dynamic_3x3_pts": dyn3 if n == 0 else 0,
                             "mem_ticks_ingested": 12, "mem_voxels": 5})
        (root / "manifest.json").write_text(json.dumps({"files": files, "head": "x"}))
        (root / "export_run.json").write_text(json.dumps({"per_pair": per_pair, "source_mismatch": ["x"] if mismatch else [], "peak_rss_mb": 900.0, "wall_s": 5.0}))
        return root

    def judge(on, off, old, *extra):
        out = tmp / "r.json"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            code = K.main(["--on", str(on), "--off", str(off), "--old", str(old), "--out", str(out)] + list(extra))
        return code, json.loads(out.read_text()), buf.getvalue()

    lo = [0.30] * 40 + [0.50] * 40  # median = mean of the two middle values = 0.40 -> PASS (>=)
    base = make("off", [0.1] * 80, 3)
    code, r, txt = judge(make("on1", lo, 3), base, base)
    assert code == 0 and r["M1_verdict"]["result"] == "PASS" and abs(r["M1_verdict"]["clip015_median_on"] - 0.40) < 1e-4, r["M1_verdict"]
    assert "INDICATIVE" in r["M1_verdict"]["label"] and "M1 PASS (INDICATIVE" in txt and "RESULT PASS (exit 0)" in txt, txt
    assert r["M2"]["result"] == "PASS" and r["M2"]["byte_identical"] == 83 and r["results"]["M6"] == "PASS"
    assert r["M1"]["clip015"]["off_rerun"]["median"] < 0.11 and r["pairs_hit_bar_clip015"] == 40
    assert abs(r["trace_share_of_pixels"]["clip015"]["px_mem"]["median"] - 0.40) < 0.01 and r["trace_share_of_pixels"]["clip015"]["px_mem_shadowed"]["median"] == 7
    code, r, txt = judge(make("on2", [0.30] * 41 + [0.50] * 39, 3), base, base)
    assert code == 1 and r["M1_verdict"]["result"] == "FAIL" and "M1 FAIL" in txt and "RESULT FAIL (exit 1)" in txt, (code, r["M1_verdict"], txt)
    code, r, txt = judge(make("on3", [0.9] * 79, 3), base, base)
    assert code == 3 and r["M1_verdict"]["result"] == "NOT_JUDGED" and r["M1_verdict"]["n"] == 79 and "RESULT NOT_JUDGED (exit 3)" in txt, (code, r["M1_verdict"])
    code, r, txt = judge(make("on4", [0.9] * 80, 3, tweak="range"), base, base)
    assert code == 1 and r["M3"]["range_fail_files"] == 1 and r["M3"]["result"] == "FAIL" and r["M1_verdict"]["result"] == "PASS"
    code, r, _ = judge(make("on5", lo, 3), make("off2", [0.1] * 80, 3, tweak="same-px"), base)
    assert code == 1 and r["M2"]["result"] == "FAIL" and r["M2"]["byte_identical"] == 82, r["M2"]  # one flag-off array differs from the old cache
    code, r, _ = judge(make("on6", lo, 3), make("off3", [0.1] * 80, 3, tweak="bev"), base)
    assert code == 1 and r["M2"]["result"] == "FAIL" and r["M2"]["byte_identical"] == 82, r["M2"]  # ... in any of depth / bev / geo
    code, r, _ = judge(make("on7", [0.3] * 41 + [0.9] * 39, 3), base, base)  # the mean is 0.59: the verdict is the MEDIAN
    assert code == 1 and r["M1_verdict"]["result"] == "FAIL" and abs(r["M1"]["clip015"]["on"]["median"] - 0.3) < 1e-4, r["M1_verdict"]
    K.BAR = 0.5  # a median exactly on the bar passes and every pair at the bar counts as a hit
    try:
        code, r, _ = judge(make("on8", [0.5] * 80, 3), base, base)
        assert code == 0 and r["M1_verdict"]["result"] == "PASS" and r["pairs_hit_bar_clip015"] == 80, r
        K.BAR = 0.5001
        assert judge(make("on9", [0.5] * 80, 3), base, base)[0] == 1
    finally:
        K.BAR = 0.40
    # exit-code precedence: any FAIL (1) beats NOT_JUDGED (3); M4 (dynamic from memory) and M5 (held-out / source mismatch) are FAILs too
    code, r, _ = judge(make("p1", [0.9] * 79, 3, tweak="range"), base, base)
    assert code == 1 and r["M1_verdict"]["result"] == "NOT_JUDGED" and r["M3"]["result"] == "FAIL"
    code, r, _ = judge(make("p2", lo, 3, dyn=2), base, base)
    assert code == 1 and r["M4"]["result"] == "FAIL" and r["M4"]["mem_dynamic_label_pts_total"] == 2
    code, r, _ = judge(make("p2b", lo, 3, dyn3=4), base, base)
    assert code == 1 and r["M4"]["result"] == "FAIL" and r["M4"]["mem_in_dynamic_3x3_pts_total"] == 4
    code, r, _ = judge(make("p3", lo, 3, mismatch=True), base, base)
    assert code == 1 and r["M5"]["result"] == "FAIL"
    code, r, _ = judge(make("p4", lo, 3, cam_in_src=True), base, base)
    assert code == 1 and r["M5"]["result"] == "FAIL" and r["M5"]["target_cam_in_source_cams"] == 1
    # RSS bar: over 3 GB is a FAIL
    on10 = make("on10", lo, 3)
    run = json.loads((on10 / "export_run.json").read_text())
    run["peak_rss_mb"] = 4000.0
    (on10 / "export_run.json").write_text(json.dumps(run))
    code, r, _ = judge(on10, base, base)
    assert code == 1 and r["M6"]["result"] == "FAIL"
    # --on may list several cache dirs (one per clip): merged, same verdict
    a, b = make("on11a", lo, 0), make("on11b", [], 3)
    code, r, _ = judge(f"{a},{b}", base, base)
    assert code == 0 and r["n_on"] == 83 and r["M6"]["processes"] == 2 and r["M1_verdict"]["result"] == "PASS", (code, r["n_on"])
    # holdout files are refused (exit 2) unless --allow-holdout
    ho = make("on12", lo, 3, holdout=True)
    try:
        judge(ho, base, base)
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("a holdout file must be refused without --allow-holdout")
    assert judge(ho, base, base, "--allow-holdout")[0] in (0, 1, 3)
    ghost = make("on12b", lo, 3)  # the manifest alone lists a holdout file that does not exist: refused before any file is read
    mj = json.loads((ghost / "manifest.json").read_text())
    mj["files"].append({"file": "holdout/ghost.npz"})
    (ghost / "manifest.json").write_text(json.dumps(mj))
    try:
        judge(ghost, base, base)
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("manifest-level holdout refusal")
    try:  # a file under val/ whose meta says holdout is refused too
        judge(make("on13", lo, 3, holdout_meta=True), base, base)
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("meta split holdout must be refused")
    print("C14 coverage script: median of 80 vs bar (edge, mean vs median), PASS/FAIL words + exit 0/1/3, M2/M3/M6 FAIL -> exit 1, multi-cache merge, holdout refused (exit 2) OK")


def check_holdout_and_gt_tools(tmp0: Path) -> None:
    """Holdout parity with #361 for exporter / verify / accuracy; named GT skips; accuracy numbers on a synthetic clip; --only-clip."""
    import rv_diff_cond_accuracy as ACC
    import rv_diff_cond_export as X
    import rv_diff_cond_verify as V
    import rv_far_preview as P

    tmp = tmp0 / "tools"
    tmp.mkdir()
    clip_dir = _synth_clip(tmp / "tc")
    pairs, split, sha = _write_pairs(tmp, clip_dir)
    # exporter: a non-empty holdout dir is refused without the flag, exported with it; --only-clip filters
    hd = pairs / "holdout"
    hd.mkdir()
    meta = {"clip": "cB", "cam": "pillarL", "row": 6, "size": 64, "crop": [0, 2, 12, 12], "source_cams": [], "split": "holdout"}
    np.savez_compressed(hd / "cB__pillarL__r00006.npz", meta=np.array(json.dumps(meta)), layer=np.zeros((64, 64), np.uint8))
    split.write_text(json.dumps({"train": ["cA"], "val": ["cB"], "holdout": ["cB"]}))
    sha = hashlib.sha256(split.read_bytes()).hexdigest()
    base = ["--pairs-dir", str(pairs), "--split", str(split), "--expected-split-sha", sha, "--clip", f"cA={clip_dir}", "--clip", f"cB={clip_dir}"]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            X.main(base + ["--out", str(tmp / "o_ho")])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("holdout pairs must be refused without --allow-holdout")
    assert not (tmp / "o_ho" / "manifest.json").exists()
    with contextlib.redirect_stdout(io.StringIO()):
        X.main(base + ["--out", str(tmp / "o_all"), "--allow-holdout"])
        X.main(base + ["--out", str(tmp / "o_cA"), "--allow-holdout", "--only-clip", "cA"])
    assert len(json.loads((tmp / "o_all" / "manifest.json").read_text())["files"]) == 4
    assert [e["file"].split("/")[0] for e in json.loads((tmp / "o_cA" / "manifest.json").read_text())["files"]] == ["train", "train"]
    # verify / accuracy refuse a manifest with holdout files before reading any target frame or GT
    man = json.loads((tmp / "o_all" / "manifest.json").read_text())
    try:
        V.refuse_holdout(man, False)
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("verify must refuse holdout files")
    V.refuse_holdout(man, True)
    V.refuse_holdout(json.loads((tmp / "o_cA" / "manifest.json").read_text()), False)
    try:
        ACC.main(["--off", str(tmp / "o_all"), "--old", str(tmp / "o_all"), "--new", str(tmp / "o_all"), "--pairs-dir", str(pairs),
                  "--clip", f"cA={clip_dir}", "--out", str(tmp / "acc_ho.json")])
    except SystemExit as e:
        assert e.code == 2 and not (tmp / "acc_ho.json").exists()
    else:
        raise AssertionError("accuracy must refuse holdout files")
    shutil.rmtree(hd)
    # accuracy on the synthetic clip: OFF = flag off, OLD = NEW = flag on (camera-first) -> sets, equality and named skips
    with contextlib.redirect_stdout(io.StringIO()):
        X.main(base + ["--out", str(tmp / "off")])
        X.main(base + ["--out", str(tmp / "on"), "--memory-fill"])
    clip = P.Clip(clip_dir)
    gt = V.gt_depth(clip, "pillarL", 6, [0, 2, 12, 12], 64)
    assert gt.shape == (64, 64) and gt.dtype == np.float32 and np.isfinite(gt).any()
    acc = ["--off", str(tmp / "off"), "--old", str(tmp / "on"), "--new", str(tmp / "on"), "--pairs-dir", str(pairs), "--clip", f"cA={clip_dir}",
           "--clip", f"cB={clip_dir}"]
    with contextlib.redirect_stdout(io.StringIO()):
        assert ACC.main(acc + ["--out", str(tmp / "acc.json")]) == 0
    r = json.loads((tmp / "acc.json").read_text())
    assert r["gt_skipped_n"] == 0 and r["S_cam_px_new_equals_off"]["n"] > 0 and r["depth_px_where_GT_invalid_total"]["new"] >= 0
    g = r["groups"]["cA:all"]
    assert g["off"]["S_cam"]["n_px"] > 0 and g["new"]["S_cam"]["n_px"] == g["off"]["S_cam"]["n_px"] and g["new"]["S_cam"]["set_px_without_depth"] == 0
    assert g["new"]["S_all"]["n_px"] >= g["new"]["S_cam"]["n_px"] and "S_mem" in g["new"] and "S_mem" not in g["off"]
    assert g["new"]["coverage_of_GT_valid_px"]["gt_valid_cov_median"] >= g["off"]["coverage_of_GT_valid_px"]["gt_valid_cov_median"]
    assert g["new"]["S_cam"]["pooled_median"] == g["old"]["S_cam"]["pooled_median"]
    # independent recomputation of every accuracy number straight from the arrays, on GT scaled so that the sign of the error, the 0.5 m
    # floor and the 10 % tolerance all matter (OLD = the flag-off cache here, so S_all differs from "NEW > 0")
    import cv2 as _cv2

    gt_pngs = sorted(p_ for c_ in ("pillarL", "pillarR") for p_ in (clip_dir / "raw").glob(f"{c_}_depth/*/*.png"))
    orig_png = {p_: p_.read_bytes() for p_ in gt_pngs}
    on_files = [e["file"] for e in json.loads((tmp / "on" / "manifest.json").read_text())["files"]]
    seen = {"floor": 0, "tol_band": 0, "neg": 0, "pos": 0, "within": 0, "qc_pos": 0}
    for si, scale in enumerate((1.0, 0.87, 0.05, 0.1, 1.6, "c5000", "c5500")):
        old_dir = "on" if si % 2 == 0 else "off"  # OLD = the flag-on cache half the time (then S_mem is non-empty), the flag-off cache otherwise  # a float scales the recorded GT, "cNNNN" = constant GT of NNNN cm
        for p_ in gt_pngs:
            a_ = _cv2.imdecode(np.frombuffer(orig_png[p_], np.uint8), _cv2.IMREAD_UNCHANGED).astype(np.float64)
            _cv2.imwrite(str(p_), np.full(a_.shape, int(scale[1:]), np.uint16) if isinstance(scale, str) else np.clip(a_ * scale, 1, 65534).astype(np.uint16))
        acc2 = ["--off", str(tmp / "off"), "--old", str(tmp / old_dir), "--new", str(tmp / "on"), "--pairs-dir", str(pairs), "--clip", f"cA={clip_dir}",
                "--clip", f"cB={clip_dir}", "--out", str(tmp / "acc2.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            assert ACC.main(acc2) == 0
        full2 = json.loads((tmp / "acc2.json").read_text())
        g2 = full2["groups"]["cA:all"]
        kq, ng = {"n": 0, "equal": 0}, {"off": 0, "old": 0, "new": 0}
        exp = {k: {"pm": {}, "pool": {}, "gtc": [], "qc": []} for k in ("off", "old", "new")}
        for fn in on_files:
            zn, zo, zl = np.load(tmp / "on" / fn), np.load(tmp / "off" / fn), np.load(tmp / old_dir / fn)
            m = json.loads(str(zn["meta"]))
            gtp = V.gt_depth(P.Clip(clip_dir), m["cam"], m["row"], m["crop"], m["size"])
            G = np.isfinite(gtp) & (gtp > 0.5) & (gtp <= 200)
            if G.sum() < 50:
                continue
            dn0, do0 = zn["depth"].astype(np.float32), zo["depth"].astype(np.float32)
            kq["n"] += int((G & (do0 > 0)).sum())
            kq["equal"] += int((G & (do0 > 0) & (dn0 == do0)).sum())
            ng["off"] += int(((do0 > 0) & ~G).sum())
            ng["old"] += int(((zl["depth"].astype(np.float32) > 0) & ~G).sum())
            ng["new"] += int(((dn0 > 0) & ~G).sum())
            if m["clip"] != "cA":
                continue
            seen["floor"] += int(((gtp > 0.5) & (gtp <= 5.0)).sum())
            dn, do = zn["depth"].astype(np.float32), zo["depth"].astype(np.float32)
            dl = zl["depth"].astype(np.float32)
            dd = {"off": do, "old": dl, "new": dn}
            s_cam = G & (do > 0)
            s_all = G & (dn > 0) & (dl > 0)
            for k in ("off", "old", "new"):
                valid = G & (dd[k] > 0)
                re = np.where(valid, np.abs(dd[k] - gtp) / np.where(G, gtp, 1.0), np.nan)
                exp[k]["gtc"].append(valid.sum() / G.sum())
                exp[k]["qc"].append((valid & (re <= 0.10)).sum() / G.sum())
                seen["qc_pos"] += int(exp[k]["qc"][-1] > 0 and exp[k]["qc"][-1] != exp[k]["gtc"][-1])
                for nm, sm in (("S_cam", s_cam), ("S_all", s_all), ("S_mem", s_all & ~s_cam)):
                    if k == "off" and nm != "S_cam":
                        continue
                    mm = sm & valid
                    if k == "new":
                        seen["within"] += int((mm & (re <= 0.10)).sum())
                        seen["tol_band"] += int((mm & (re > 0.10) & (re <= 0.20)).sum())
                        seen["neg"] += int((mm & (dd[k] < gtp)).sum())
                        seen["pos"] += int((mm & (dd[k] > gtp)).sum())
                    if mm.any():
                        exp[k]["pm"].setdefault(nm, []).append(float(np.median(re[mm])))
                        exp[k]["pool"].setdefault(nm, []).append(re[mm])
        for k in ("off", "old", "new"):
            cov = g2[k]["coverage_of_GT_valid_px"]
            assert abs(cov["gt_valid_cov_median"] - float(np.median(exp[k]["gtc"]))) < 1e-9, (scale, k)
            assert abs(cov["within_10pct_cov_median"] - float(np.median(exp[k]["qc"]))) < 1e-9, (scale, k, "tol")
            for nm in ("S_cam", "S_all", "S_mem"):  # the script's sets hold exactly the expected pixels (an empty expected set has 0 px)
                if nm in g2[k]:
                    assert g2[k][nm]["n_px"] == sum(a.size for a in exp[k]["pool"].get(nm, [])), (scale, k, nm, "n_px")
            for nm, pl in exp[k]["pool"].items():
                allp = np.concatenate(pl)
                assert abs(g2[k][nm]["pooled_median"] - float(np.median(allp))) < 1e-6 and g2[k][nm]["n_px"] == allp.size, (scale, k, nm)
                assert abs(g2[k][nm]["median_of_pair_medians"] - float(np.median(exp[k]["pm"][nm]))) < 1e-6, (scale, k, nm, "pm")
        assert full2["S_cam_px_new_equals_off"]["n"] == kq["n"] and full2["S_cam_px_new_equals_off"]["equal"] == kq["equal"], (scale, kq)
        assert full2["depth_px_where_GT_invalid_total"] == ng, (scale, ng)
        assert "S_mem" not in g2["off"] and set(g2["new"]) >= {"S_cam", "S_all", "S_mem"}
    for p_ in gt_pngs:
        p_.write_bytes(orig_png[p_])
    assert min(seen.values()) > 0, seen  # non-vacuous: GT in (0.5, 5] m, errors in the 10-20 % band, both error signs, both depth > and < GT
    # end-to-end verify (A1-A3, A6, A7 + GT error): a pair whose GT cannot be read is NAMED in gt_skipped (never silently dropped)
    for f in sorted(pairs.glob("*/*.npz")):
        m = json.loads(str(np.load(f)["meta"]))
        cm = json.loads(str(np.load(tmp / "off" / f.relative_to(pairs))["meta"]))
        bgr = _cv2.imread(str(clip.frame_file(m["cam"], m["row"])), _cv2.IMREAD_COLOR)
        m["source_cams"] = cm["source_cams"]
        np.savez_compressed(f, meta=np.array(json.dumps(m)), layer=np.zeros((64, 64), np.uint8),
                            target=V.fit(_cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB), m["crop"], 64, _cv2.INTER_AREA))
    vargs = ["--cache", str(tmp / "off"), "--pairs-dir", str(pairs), "--clip", f"cA={clip_dir}", "--clip", f"cB={clip_dir}"]
    with contextlib.redirect_stdout(io.StringIO()):
        V.main(vargs + ["--out", str(tmp / "v1.json")])
    v1 = json.loads((tmp / "v1.json").read_text())
    assert v1["fails"] == {k: 0 for k in v1["fails"]} and v1["gt_skipped_n"] == 0 and v1["indicative"]["gt_n"] == 3, v1
    # a pair whose GT cannot be read is NAMED with its reason, never dropped silently
    shutil.rmtree(clip_dir / "raw" / "pillarR_depth")
    with contextlib.redirect_stdout(io.StringIO()):
        V.main(vargs + ["--out", str(tmp / "v2.json")])
    v2 = json.loads((tmp / "v2.json").read_text())
    assert v2["gt_skipped_n"] == 1 and v2["indicative"]["gt_n"] == 2 and "pillarR" in v2["gt_skipped"][0]["pair"], v2["gt_skipped"]
    assert "missing or unreadable" in v2["gt_skipped"][0]["reason"] or "KeyError" in v2["gt_skipped"][0]["reason"], v2["gt_skipped"]
    # GT present but with no valid depth: skipped by name with the pixel count
    zp = clip.frame_file("pillarR", 6, "_depth")
    zp.parent.mkdir(parents=True, exist_ok=True)
    ref_png = _cv2.imread(str(clip.frame_file("pillarL", 4, "_depth")), _cv2.IMREAD_UNCHANGED)
    _cv2.imwrite(str(zp), np.full_like(ref_png, 65535))
    with contextlib.redirect_stdout(io.StringIO()):
        V.main(vargs + ["--out", str(tmp / "v3.json")])
    v3 = json.loads((tmp / "v3.json").read_text())
    assert v3["gt_skipped_n"] == 1 and v3["gt_skipped"][0]["reason"].startswith("only 0 px with both depth and GT"), v3["gt_skipped"]
    shutil.rmtree(clip_dir / "raw" / "pillarR_depth")
    with contextlib.redirect_stdout(io.StringIO()):
        ACC.main(acc + ["--out", str(tmp / "acc2.json")])
    r2 = json.loads((tmp / "acc2.json").read_text())
    assert r2["gt_skipped_n"] == 1 and "pillarR" in r2["gt_skipped"][0]["pair"] and r2["gt_skipped"][0]["reason"], r2["gt_skipped"]
    assert "missing or unreadable" in r2["gt_skipped"][0]["reason"] or "KeyError" in r2["gt_skipped"][0]["reason"], r2["gt_skipped"]
    try:
        V.gt_depth(clip, "pillarR", 6, [0, 2, 12, 12], 64)
    except V.GT_ERRORS as e:
        assert str(e) or type(e).__name__
    else:
        raise AssertionError("an unreadable GT must raise")
    print("C16 tools: exporter refuses holdout w/o --allow-holdout, --only-clip; verify / accuracy refuse holdout before reading GT; accuracy fixed sets; unreadable GT named OK")


def check_single_fusion_path(tmp0: Path) -> None:
    """One fusion path: the exporter's npz arrays == pack(fuse_conditioning(...)) called directly (flag off and on), the exporter calls
    fuse_conditioning once per pair and nothing else, and the public function works without a P argument."""
    import rv_diff_cond_export as X
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    tmp = tmp0 / "single"
    tmp.mkdir()
    clip_dir = _synth_clip(tmp / "sc")
    pairs, split, sha = _write_pairs(tmp, clip_dir)
    src = (ROOT / "scripts" / "rv_diff_cond_export.py").read_text()
    assert "conditioning_from_cloud" not in src and "densify" not in src and "zbuffer_depth" not in src, "the exporter must not fuse itself"
    calls = []
    real = C.fuse_conditioning

    def counting(clip, row, cam, crop, size, **kw):
        calls.append((int(row), cam, kw.get("memory_ticks")))
        return real(clip, row, cam, crop, size, **kw)

    C.fuse_conditioning = counting
    try:
        for name, extra, mt in (("off", [], 0), ("on", ["--memory-fill"], 12)):
            calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                X.main(["--pairs-dir", str(pairs), "--split", str(split), "--expected-split-sha", sha, "--clip", f"cA={clip_dir}",
                        "--clip", f"cB={clip_dir}", "--out", str(tmp / name)] + extra)
            assert sorted(calls) == sorted([(4, "pillarL", mt), (6, "pillarR", mt), (8, "pillarL", mt)]), calls
            n_mem = 0
            for f in sorted((tmp / name).glob("*/*.npz")):
                z = np.load(f, allow_pickle=False)
                m = json.loads(str(z["meta"]))
                depth, bev, info = real(P.Clip(clip_dir), m["row"], m["cam"], m["crop"], m["size"], memory_ticks=mt)  # P omitted on purpose
                assert depth.dtype == np.float32 and depth.shape == (64, 64) and bev.shape == (64, 64, 4) and bev.dtype == np.float32
                direct = C.pack(depth, bev)
                for k in ("depth", "bev", "geo"):
                    assert z[k].tobytes() == direct[k].tobytes(), (name, f.name, k)
                assert info["source_cams"] == m["source_cams"] and m["cam"] not in info["source_cams"]
                if not mt:  # the opt-in is OFF by default on the public function itself
                    d0, b0, i0 = real(P.Clip(clip_dir), m["row"], m["cam"], m["crop"], m["size"])
                    assert d0.tobytes() == depth.tobytes() and b0.tobytes() == bev.tobytes() and "px_mem" not in i0
                n_mem += int(info.get("px_mem", 0) > 0)
            assert (n_mem >= 2) == bool(mt), (name, n_mem)
    finally:
        C.fuse_conditioning = real
    print("C15 one fusion path: exporter npz == pack(fuse_conditioning(...)) byte-for-byte, flag off and on; exporter calls it once per pair OK")


def check_cli_memory(tmp0: Path) -> None:
    tmp = tmp0 / "climem"  # own pairs dir: check_cli leaves a misplaced pair in tmp / "pairs"
    tmp.mkdir()
    clip_dir = _synth_clip(tmp / "cm")
    pairs, split, sha = _write_pairs(tmp, clip_dir)
    py = sys.executable
    exe = str(ROOT / "scripts" / "rv_diff_cond_export.py")
    base = [py, exe, "--pairs-dir", str(pairs), "--split", str(split), "--clip", f"cA={clip_dir}", "--clip", f"cB={clip_dir}",
            "--expected-split-sha", sha]
    outs = {}
    for name, extra in (("off", []), ("on1", ["--memory-fill"]), ("on2", ["--memory-fill"]), ("w3", ["--memory-fill", "--memory-warmup", "3"])):
        r = subprocess.run(base + ["--out", str(tmp / name)] + extra, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        outs[name] = tmp / name
    bad = subprocess.run(base + ["--out", str(tmp / "bad"), "--memory-fill", "--memory-warmup", "0"], capture_output=True, text=True)
    assert bad.returncode == 2 and "--memory-warmup" in bad.stderr, (bad.returncode, bad.stderr[-300:])
    mo = {n: json.loads((p / "manifest.json").read_text()) for n, p in outs.items()}
    assert (mo["off"]["memory_fill"], mo["on1"]["memory_fill"], mo["on1"]["memory_warmup"], mo["w3"]["memory_warmup"]) == (False, True, 12, 3)
    n_diff = 0
    for e in mo["off"]["files"]:
        z = {n: np.load(outs[n] / e["file"], allow_pickle=False) for n in outs}
        for k in ("depth", "bev", "geo"):
            assert z["on1"][k].tobytes() == z["on2"][k].tobytes(), ("memory rerun not byte-identical", e["file"], k)
        n_diff += z["on1"]["depth"].tobytes() != z["off"]["depth"].tobytes()
        m_off, m_on = json.loads(str(z["off"]["meta"])), json.loads(str(z["on1"]["meta"]))
        assert "memory_fill" not in m_off and m_on["memory_fill"]["warmup_ticks"] == 12 and m_on["memory_fill"]["mem_dynamic_label_pts"] == 0
        assert m_on["memory_fill"]["px_mem"] + m_on["memory_fill"]["px_fill"] + m_on["memory_fill"]["px_cam"] + m_on["memory_fill"]["px_none"] == 64 * 64
        assert json.loads(str(z["w3"]["meta"]))["memory_fill"]["warmup_ticks"] == 3
    assert n_diff >= 2
    run = json.loads((outs["on1"] / "export_run.json").read_text())
    for r_ in run["per_pair"]:  # the trace's coverage is the exported depth's valid fraction
        zf = np.load(outs["on1"] / r_["pair"], allow_pickle=False)
        assert r_["cov"] == round(float((zf["depth"] > 0).mean()), 5), (r_["pair"], r_["cov"])
    assert all("cov" in r and "px_mem" in r for r in run["per_pair"]) and "px_mem" not in json.loads((outs["off"] / "export_run.json").read_text())["per_pair"][0]
    print(f"C13 CLI --memory-fill: manifest flag, memory meta only when on, rerun byte-identical, differs from off on {n_diff}/3, warmup 0 refused OK")


def main() -> None:
    if cv2 is None:
        skip_check("all", "cv2 not installed")
        return
    check_pack_ranges()
    check_geo_formula()
    check_crop_camera()
    check_depth_alignment()
    check_bev_alignment()
    check_memory_coverage_and_planar()
    check_memory_coverage_and_planar((100.0, -37.0, 5.0))
    check_memory_camera_first()
    check_memory_dynamic()
    check_memory_dynamic_detectors()
    tmp = Path(tempfile.mkdtemp(prefix="rv_cond_"))
    try:
        check_held_out(tmp)
        check_cli(tmp)
        check_flag_off_identity(tmp)
        check_memory_held_out(tmp)
        check_memory_age_and_cars(tmp)
        check_cli_memory(tmp)
        check_cli_cache_reuse(tmp)
        check_coverage_script(tmp)
        check_single_fusion_path(tmp)
        check_holdout_and_gt_tools(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_diff_cond: all checks passed")


if __name__ == "__main__":
    main()
