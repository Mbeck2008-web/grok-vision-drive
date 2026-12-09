#!/usr/bin/env python3
"""Per-frame cost budget for the Reality View splat renderer (python/viz/rv_far_view.render_splats).

``scripts/bench_rv_frame.py`` (stage-level ms/frame, 320x240 x 8 cams, 480x270 chase) shows ``render_splats``
(main splat layer + memory layer + ribbon layer) as the largest stage of an RV preview frame. Inside it the
painter's-order step used to scatter four channels (colour, depth, label, height) for EVERY splat entry
(about 2.2 M entries for 170 k points) after reordering four entry-sized arrays. Only one entry per pixel
survives, so the cost is wasted work that scales with the splat count, not the frame size.

B1 Output equivalence (the fix must not change a pixel): ``render_splats`` equals a plain sequential painter
   (one python loop, no sorting: min depth wins, equal depth -> the higher source index wins) on a seeded
   scene full of exact depth ties, mixed splat radii, off-screen splats and non-finite points.
B2 Output equivalence at scale: on a dense 480x270 scene (~2.2 M splat entries) the result is bit-identical to
   ``_render_splats_per_entry``, the pre-fix implementation kept here as the reference (every channel
   scattered for every entry in sorted order).
B3 Cost budget, relative so box noise cancels: ``render_splats`` must cost at most BUDGET_RATIO of the
   per-entry reference on the same scene, each timed as the min of REPS interleaved runs (min filters
   other suites' load; interleaving gives both the same load), best of ATTEMPTS attempts. An absolute ms
   budget would flake on a loaded box, and an operation count is not observable from outside numpy; peak
   heap (tracemalloc) was measured and does not separate the two (106 vs 99 B/entry: the peak is the sort,
   not the painting). Main measures ratio ~1.0 (it IS the reference; noise seen 0.86-1.04); the fix 0.09-0.16; the old per-entry channel scatters grafted back onto the fix 0.44.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import warnings  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", message="invalid value encountered in matmul", category=RuntimeWarning)

from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import chase_pose_preset  # noqa: E402

BUDGET_RATIO = 0.3  # render_splats time / per-entry reference time, must stay below this (main 0.86-1.04, fix 0.09-0.16)
REPS = 5
ATTEMPTS = 3


def _scene(n: int, seed: int, tie_z: bool, w: int = 160, h: int = 90):
    rng = np.random.default_rng(seed)
    chase = chase_pose_preset("far", w, h)
    # points in front of the far chase camera (it looks along +y from (0,-14,7), pitched down 11 deg)
    x = rng.uniform(-30, 30, n)
    y = rng.uniform(-5, 120, n)
    z = rng.uniform(0.0, 4.0, n)
    if tie_z:
        y = np.round(y / 8.0) * 8.0  # many points share an exact chase depth
        z = np.round(z)
    pts = np.stack([x, y, z], axis=1)
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    foot = rng.uniform(0.05, 2.5, n)
    foot[: n // 50] = np.nan  # non-finite footprints are dropped
    pts[n // 50: n // 25, 0] = np.inf  # non-finite points are dropped (the matmul warns on them; harmless)
    labels = rng.integers(0, 30, n).astype(np.int32)
    return pts, cols, foot, labels, chase


def _reference(pts, cols, foot, chase, labels, max_radius_px: int = F.RV_FAR_MAX_SPLAT_RADIUS_PX):
    """Sequential painter: min chase depth wins a pixel; equal depth -> the higher point index wins."""
    h, w = int(chase.height), int(chase.width)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = np.asarray(F.UNKNOWN_RGB, np.uint8)
    depth = np.zeros((h, w), np.float32)
    obs = np.zeros((h, w), bool)
    lab = np.full((h, w), -1, np.int32)
    hgt = np.zeros((h, w), np.float32)
    best = {}  # (v, u) -> (z, src)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    count = 0
    for k in range(p.shape[0]):
        ck, zk, fk = c[k], c[k, 2], foot[k]
        if not (np.all(np.isfinite(ck)) and np.isfinite(fk) and zk > chase.near_m and zk <= chase.far_m):
            continue
        u = int(np.floor(chase.cx + chase.fx * ck[0] / zk))
        v = int(np.floor(chase.cy - chase.fy * ck[1] / zk))
        if not (0 <= u < w and 0 <= v < h):
            continue
        count += 1
        r = int(np.clip(np.floor(chase.fy * fk / zk * 0.5 + 0.25), 0, max_radius_px))
        for dv in range(-r, r + 1):
            for du in range(-r, r + 1):
                vv, uu = v + dv, u + du
                if not (0 <= uu < w and 0 <= vv < h):
                    continue
                cur = best.get((vv, uu))
                if cur is None or zk < cur[0] or (zk == cur[0] and k > cur[1]):
                    best[(vv, uu)] = (zk, k)
    for (vv, uu), (zk, k) in best.items():
        rgb[vv, uu] = cols[k]
        depth[vv, uu] = np.float32(zk)
        obs[vv, uu] = True
        lab[vv, uu] = labels[k]
        hgt[vv, uu] = np.float32(p[k, 2])
    return rgb, depth, obs, lab, hgt, count


def check_equivalence_to_sequential_painter() -> None:
    for seed, tie in ((1, True), (2, True), (3, False)):
        pts, cols, foot, labels, chase = _scene(400, seed, tie)
        got = F.render_splats(pts, cols, foot, chase, labels=labels)
        rgb, depth, obs, lab, hgt, count = _reference(pts, cols, foot, chase, labels)
        assert got.observed.any() and got.observed.sum() < got.observed.size, "scene must cover part of the frame"
        assert got.point_count == count, (seed, got.point_count, count)
        assert np.array_equal(got.observed, obs), seed
        assert np.array_equal(got.rgb, rgb), seed
        assert np.array_equal(got.depth_m, depth), seed
        assert np.array_equal(got.label, lab), seed
        assert np.array_equal(got.height_m, hgt), seed
        # without labels the label plane stays absent
        nol = F.render_splats(pts, cols, foot, chase)
        assert nol.label is None and np.array_equal(nol.rgb, rgb) and np.array_equal(nol.height_m, hgt)


def _render_splats_per_entry(pts, cols, foot_m, chase, *, labels=None, max_radius_px=F.RV_FAR_MAX_SPLAT_RADIUS_PX):
    """The pre-fix ``render_splats`` (main @ 4661094): paints all four channels for every splat entry in sorted order."""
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


def _same(a, b) -> bool:
    return (a.point_count == b.point_count and np.array_equal(a.rgb, b.rgb) and np.array_equal(a.depth_m, b.depth_m)
            and np.array_equal(a.observed, b.observed) and np.array_equal(a.height_m, b.height_m)
            and ((a.label is None and b.label is None) or np.array_equal(a.label, b.label)))


def check_equivalence_to_per_entry_reference() -> None:
    for seed, tie in ((7, False), (8, True)):
        pts, cols, foot, labels, chase = _scene(60000, seed, tie, w=480, h=270)
        for lab in (None, labels):
            kw = {} if lab is None else {"labels": lab}
            got = F.render_splats(pts, cols, foot, chase, **kw)
            assert got.observed.mean() > 0.3, "dense scene expected"
            assert _same(got, _render_splats_per_entry(pts, cols, foot, chase, **kw)), (seed, lab is not None)


def check_painter_cost_ratio() -> float:
    pts, cols, foot, labels, chase = _scene(60000, 7, False, w=480, h=270)
    ratios = []
    for _ in range(ATTEMPTS):
        t_ref = t_new = float("inf")
        for _ in range(REPS):  # interleaved: the reference and the renderer see the same box load
            t0 = time.perf_counter()
            _render_splats_per_entry(pts, cols, foot, chase, labels=labels)
            t_ref = min(t_ref, time.perf_counter() - t0)
            t0 = time.perf_counter()
            F.render_splats(pts, cols, foot, chase, labels=labels)
            t_new = min(t_new, time.perf_counter() - t0)
        ratios.append(t_new / t_ref)
        if ratios[-1] <= BUDGET_RATIO:
            return ratios[-1]
    raise AssertionError(f"render_splats costs {min(ratios):.2f}x the per-entry reference (budget {BUDGET_RATIO}x; "
                         f"ratios per attempt {[round(r, 2) for r in ratios]})")


def main() -> None:
    check_equivalence_to_sequential_painter()
    check_equivalence_to_per_entry_reference()
    ratio = check_painter_cost_ratio()
    print(f"test_rv_frame_budget: render_splats / per-entry reference time = {ratio:.2f} (budget {BUDGET_RATIO})")
    print("test_rv_frame_budget: OK")


def test_equivalence_to_sequential_painter() -> None:
    check_equivalence_to_sequential_painter()


def test_equivalence_to_per_entry_reference() -> None:
    check_equivalence_to_per_entry_reference()


def test_painter_cost_ratio() -> None:
    check_painter_cost_ratio()


if __name__ == "__main__":
    main()
