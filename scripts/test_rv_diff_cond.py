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
"""
from __future__ import annotations

import hashlib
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


def main() -> None:
    if cv2 is None:
        skip_check("all", "cv2 not installed")
        return
    check_pack_ranges()
    check_geo_formula()
    check_crop_camera()
    check_depth_alignment()
    check_bev_alignment()
    tmp = Path(tempfile.mkdtemp(prefix="rv_cond_"))
    try:
        check_held_out(tmp)
        check_cli(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_diff_cond: all checks passed")


if __name__ == "__main__":
    main()
