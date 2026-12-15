#!/usr/bin/env python3
"""render_splats is built in bounded chunks (rv-diff-pairs RSS fix): bit-identical to the former all-at-once version, and its peak memory is bounded.

The pair builder's RV renders from a pillar camera that sits close to walls: footprints there are large, the splat radius is clipped at
RV_FAR_MAX_SPLAT_RADIUS_PX, and the old code built every splat pixel's (y, x, z, src) int64 arrays for ALL points at once (2-4 GB peak, 4.8 GB build RSS).
S1 chunked == reference (the former implementation, copied below) for every output field, with a tiny chunk and with the default chunk.
S2 tracemalloc peak of the chunked render is bounded (<= 0.35x the reference peak, and <= 40 MB) on a near-wall scene.
S3 ties (equal depth, several points on the same pixel) go to the larger source index in both.
"""
from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402


def ref_render_splats(pts, cols, foot_m, chase, *, labels=None, max_radius_px=F.RV_FAR_MAX_SPLAT_RADIUS_PX):
    """The pre-fix implementation (all candidates at once, one global lexsort), kept verbatim as the reference."""
    h, w = int(chase.height), int(chase.width)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(F.UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    zc = c[:, 2]
    foot = np.asarray(foot_m, np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & np.isfinite(foot) & (zc > chase.near_m) & (zc <= chase.far_m)
    idx = np.nonzero(ok)[0]
    c = c[idx]
    zc = c[:, 2]
    u = np.floor(chase.cx + chase.fx * c[:, 0] / zc).astype(np.int64)
    v = np.floor(chase.cy - chase.fy * c[:, 1] / zc).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, zc = idx[inside], u[inside], v[inside], zc[inside]
    size = chase.fy * foot[idx] / zc
    rad = np.clip(np.floor(size * 0.5 + 0.25), 0, int(max_radius_px)).astype(np.int64)
    ys_l, xs_l, zs_l, src_l = [], [], [], []
    for r in np.unique(rad):
        sel = np.nonzero(rad == r)[0]
        offs = np.arange(-r, r + 1, dtype=np.int64)
        dy, dx = np.meshgrid(offs, offs, indexing="ij")
        dy = dy.reshape(-1)
        dx = dx.reshape(-1)
        ys_l.append((v[sel, None] + dy[None, :]).reshape(-1))
        xs_l.append((u[sel, None] + dx[None, :]).reshape(-1))
        zs_l.append(np.repeat(zc[sel], dy.size))
        src_l.append(np.repeat(sel, dy.size))
    ys, xs, zs, src = (np.concatenate(x) for x in (ys_l, xs_l, zs_l, src_l))
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    ys, xs, zs, src = ys[keep], xs[keep], zs[keep], src[keep]
    order = np.lexsort((src, -zs))
    ys, xs, zs, src = ys[order], xs[order], zs[order], src[order]
    ci = idx[src]
    out_rgb[ys, xs] = np.asarray(cols, np.uint8).reshape(-1, 3)[ci]
    out_depth[ys, xs] = zs.astype(np.float32)
    out_obs[ys, xs] = True
    if out_lab is not None:
        out_lab[ys, xs] = np.asarray(labels).reshape(-1)[ci].astype(np.int32)
    out_hgt[ys, xs] = p[ci, 2].astype(np.float32)
    return F.SplatRender(out_rgb, out_depth, out_obs, out_lab, int(idx.size), out_hgt)


def scene(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    cam = camera_from_angles("near_wall", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, 320, 240)
    pts = np.stack([rng.uniform(-3, 3, n), rng.uniform(1.0, 6.0, n), rng.uniform(0.0, 2.0, n)], 1)
    cols = rng.integers(0, 255, (n, 3), dtype=np.uint8)
    foot = rng.uniform(0.05, 0.4, n)
    labels = rng.integers(0, 9, n)
    return cam, pts, cols, foot, labels


def same(a, b):
    for f in ("rgb", "depth_m", "observed", "label", "height_m"):
        x, y = getattr(a, f), getattr(b, f)
        assert (x is None) == (y is None) and (x is None or np.array_equal(x, y)), f
    assert a.point_count == b.point_count


def test_s1_bit_identical() -> None:
    cam, pts, cols, foot, labels = scene()
    ref = ref_render_splats(pts, cols, foot, cam, labels=labels)
    assert ref.observed.sum() > 1000
    old = F._SPLAT_CHUNK_ENTRIES
    try:
        for chunk in (1 << 10, 1 << 14, old):
            F._SPLAT_CHUNK_ENTRIES = chunk
            same(F.render_splats(pts, cols, foot, cam, labels=labels), ref)
        F._SPLAT_CHUNK_ENTRIES = 1 << 12
        same(F.render_splats(pts, cols, foot, cam), ref_render_splats(pts, cols, foot, cam))  # no labels
    finally:
        F._SPLAT_CHUNK_ENTRIES = old


def test_s2_peak_is_bounded() -> None:
    cam, pts, cols, foot, labels = scene()
    old = F._SPLAT_CHUNK_ENTRIES
    try:
        F._SPLAT_CHUNK_ENTRIES = 1 << 14
        tracemalloc.start()
        F.render_splats(pts, cols, foot, cam, labels=labels)
        new_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        tracemalloc.start()
        ref_render_splats(pts, cols, foot, cam, labels=labels)
        ref_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    finally:
        F._SPLAT_CHUNK_ENTRIES = old
    assert ref_peak > 50e6, ref_peak  # the scene really is the heavy case
    assert new_peak <= 0.35 * ref_peak and new_peak <= 40e6, (new_peak, ref_peak)


def test_s3_ties_go_to_larger_source() -> None:
    cam = camera_from_angles("t", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, 64, 48)
    pts = np.array([[0.0, 5.0, 1.0]] * 5)  # five points, same pixel, same depth
    cols = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0]], np.uint8)
    foot = np.full(5, 0.05)
    ref = ref_render_splats(pts, cols, foot, cam)
    old = F._SPLAT_CHUNK_ENTRIES
    try:
        F._SPLAT_CHUNK_ENTRIES = 1  # one point per chunk
        got = F.render_splats(pts, cols, foot, cam)
    finally:
        F._SPLAT_CHUNK_ENTRIES = old
    same(got, ref)
    assert int(got.rgb[got.observed][0, 0]) == 50


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("test_rv_splat_chunk: all passed")


if __name__ == "__main__":
    main()
