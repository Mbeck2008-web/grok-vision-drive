#!/usr/bin/env python3
"""RV side-cam depth densify (Breaker, gvd/rv-side-depth-dense; spec gvd_rv_round_2026-12-13.md swarm-4 + 3:55 PM amendment).

Synthetic fixtures only (the c017 / clip015 frames are gone from the box; real-clip stills are an open item).

D1 (pre-registered metric, fail-first) A pillarL-like side camera (yaw -78, pitch -6, vfov 65.3, 320x240) sees textured ground and a
   near box (face x = -5 m, y 2..6 m, z 0..1.6 m: a depth edge against the ground behind it). Its depth gets stripe holes (every 3rd row
   of the ground band, "hatch"), 4 % dot holes (seed 0), a 2 px column stripe and a 3 px gap across the box top edge. All rendered with
   rv_far_depth.render_far(splat_px=2) into the far chase (960x540). Reference = the same render from the hole-free depth (GT).
     hole_px     = GT observed & not observed            (the holes / dots / hatch the viewer sees)
     bleed_px    = both observed & |depth - GT depth| > max(1 m, 10 % GT depth)   (fill across the depth edge)
     spurious_px = observed & not GT observed
   PASS (fixed before any after-value was measured): hole_px_after <= 0.5 x hole_px_before AND hole_px_after <= 1 % of GT observed px
   AND bleed_px_after <= bleed_px_before AND spurious_px_after <= spurious_px_before.
D2 properties of densify_depth against a brute-force oracle, seeded fuzz (always) + hypothesis (when importable, dev-only):
   shape / dtype; valid input px bit-identical; only invalid & fill_mask px filled, finite > 0; never across a jump
   > min(edge_rel x (gap + 1), edge_max_rel) x min; gap <= max_gap_px; empty / zero-size / all-NaN / inf / <= 0 inputs; input not mutated;
   deterministic; planar surface filled exactly (inverse depth is linear in the image for a plane).
D3 RGB untouched: densify takes depth only; unprojected colours are the camera's own pixels; the RGB array is byte-identical.
D4 memory: densify of one 480x640 frame peaks < 64 MB (tracemalloc); the fixture process peak RSS <= 1024 MB.
D5 default off: Clip.side_dense defaults to False (the preview output is unchanged unless --side-dense).
"""
from __future__ import annotations

import hashlib
import inspect
import resource
import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

try:
    from python.viz import rv_side_densify as RSD  # noqa: E402
except ImportError:  # fail-first: the base has no densify
    RSD = None

# pre-registered D1 thresholds
HOLE_RATIO_MAX = 0.5
HOLE_FRAC_MAX = 0.01
BOX_X, BOX_Y, BOX_Z = -5.0, (2.0, 6.0), (0.0, 1.6)
GROUND_MAX_M = 40.0


def _identity(depth, fill_mask=None, **_):
    d = np.asarray(depth, np.float32).copy()
    return d, np.zeros(d.shape, bool)


def side_fixture():
    """(cam, rgb, gt depth, holed depth, box mask). Planar depth, NaN = no return (beyond 40 m: sky)."""
    cam = camera_from_angles("pillarL", (-0.9, 1.0, 1.2), -78.0, -6.0, 65.3, 320, 240, near_m=0.05, far_m=1e6)
    h, w = 240, 320
    ys, xs = np.mgrid[0:h, 0:w]
    rx = (xs + 0.5 - cam.cx) / cam.fx
    ry = -(ys + 0.5 - cam.cy) / cam.fy
    dirs = np.stack([rx, ry, np.ones(rx.shape)], -1) @ cam.rotation_matrix()
    pos = np.asarray(cam.pos, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(dirs[..., 2] < -1e-9, -pos[2] / dirs[..., 2], np.inf)
        tb = np.where(dirs[..., 0] < -1e-9, (BOX_X - pos[0]) / dirs[..., 0], np.inf)
        pb = pos + tb[..., None] * dirs
    box = np.isfinite(tb) & (pb[..., 1] >= BOX_Y[0]) & (pb[..., 1] <= BOX_Y[1]) & (pb[..., 2] >= BOX_Z[0]) & (pb[..., 2] <= BOX_Z[1]) & (tb < tg)
    t = np.where(box, tb, tg)
    gt = np.where(np.isfinite(t) & (t <= GROUND_MAX_M), t, np.nan).astype(np.float32)
    p = pos + np.where(np.isfinite(t), t, 0.0)[..., None] * dirs
    chk = ((np.floor(p[..., 0] * 2) + np.floor(p[..., 1] * 2)) % 2).astype(np.uint8)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = (170, 200, 235)  # sky
    g = np.isfinite(gt) & ~box
    rgb[g] = np.where(chk[g, None] == 1, (190, 170, 120), (120, 105, 80))
    rgb[box] = np.where(chk[box, None] == 1, (200, 40, 40), (140, 20, 20))
    holed = gt.copy()
    band = g & (ys % 3 == 0) & (ys > h // 2)  # hatch: every 3rd ground row
    holed[band] = np.nan
    rng = np.random.default_rng(0)
    holed[rng.random((h, w)) < 0.04] = np.nan  # dots
    holed[:, 100:102] = np.nan  # 2 px column stripe (crosses the box and the ground)
    top = int(np.nonzero(box.any(1))[0].min())  # 3 px gap across the box top edge (box below, ground / sky above)
    holed[max(top - 1, 0):top + 2, 40:200] = np.nan
    return cam, rgb, gt, holed, box


def _render(cam, rgb, depth, chase):
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1)
    cloud = F.merge_cameras([("pillarL", view, None)])
    return D.render_far(cloud.pts, cloud.cols, cloud.foot, chase, labels=cloud.labels, splat_px=2.0)


def side_metric(densify=None):
    densify = densify or (RSD.densify_depth if RSD is not None else _identity)
    chase = chase_pose_preset("far", 960, 540)
    cam, rgb, gt, holed, _ = side_fixture()
    ref = _render(cam, rgb, gt, chase)
    out, imgs = {}, {"gt": ref.rgb}
    for name, dep in (("before", holed), ("after", densify(holed, fill_mask=None)[0])):
        sc = _render(cam, rgb, dep, chase)
        both = sc.observed & ref.observed
        bleed = both & (np.abs(sc.depth_m - ref.depth_m) > np.maximum(1.0, 0.1 * ref.depth_m))
        out[name] = dict(hole_px=int((ref.observed & ~sc.observed).sum()), bleed_px=int(bleed.sum()),
                         spurious_px=int((sc.observed & ~ref.observed).sum()))
        imgs[name] = sc.rgb
        imgs[name + "_hole"] = ref.observed & ~sc.observed
    out["gt_observed_px"] = int(ref.observed.sum())
    return out, imgs


def test_side_metric() -> None:
    m, _ = side_metric()
    b, a, n = m["before"], m["after"], m["gt_observed_px"]
    print(f"D1 metric: gt_observed_px={n} before={b} after={a} hole_frac before={b['hole_px'] / n:.4f} after={a['hole_px'] / n:.4f}")
    assert b["hole_px"] > 0.02 * n, f"fixture precondition: the holed depth must leave visible holes, got {b}"
    assert a["hole_px"] <= HOLE_RATIO_MAX * b["hole_px"], f"hole_px {a['hole_px']} > {HOLE_RATIO_MAX} x {b['hole_px']}"
    assert a["hole_px"] <= HOLE_FRAC_MAX * n, f"hole_px {a['hole_px']} > {HOLE_FRAC_MAX:.0%} of {n}"
    assert a["bleed_px"] <= b["bleed_px"], f"bleed grew: {b['bleed_px']} -> {a['bleed_px']}"
    assert a["spurious_px"] <= b["spurious_px"], f"spurious grew: {b['spurious_px']} -> {a['spurious_px']}"
    print("test_rv_side_dense: D1 hole metric PASS")


# ---------- D2 oracle + properties ----------

def oracle(M, depth, fill_mask=None):
    """Brute force, pixel by pixel: nearest valid px left/right (row) and up/down (column); the shorter qualifying gap wins, row on a tie."""
    g, e = M.DENSE_MAX_GAP_PX, M.DENSE_EDGE_REL
    d = np.asarray(depth, np.float32)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0)
    fm = np.ones(d.shape, bool) if fill_mask is None else np.asarray(fill_mask, bool)
    out = d.copy()
    filled = np.zeros(d.shape, bool)
    h, w = d.shape
    for y in range(h):
        for x in range(w):
            if valid[y, x] or not fm[y, x]:
                continue
            best = None
            for line, lv, pos, n in ((d[y, :], valid[y, :], x, w), (d[:, x], valid[:, x], y, h)):
                lo = pos - 1
                while lo >= 0 and not lv[lo]:
                    lo -= 1
                hi = pos + 1
                while hi < n and not lv[hi]:
                    hi += 1
                if lo < 0 or hi >= n:
                    continue
                gap = hi - lo - 1
                a, b = float(line[lo]), float(line[hi])
                if gap > g or abs(a - b) > min(e * (gap + 1), M.DENSE_EDGE_MAX_REL) * min(a, b):
                    continue
                if best is None or gap < best[0]:
                    tt = (pos - lo) / (hi - lo)
                    best = (gap, 1.0 / ((1 - tt) / a + tt / b))
            if best is not None:
                out[y, x] = np.float32(best[1])
                filled[y, x] = True
    return out, filled


SPECIALS = (np.nan, np.inf, -np.inf, 0.0, -1.0, 1e-30, 1e30, 3.0e38)


def gen_case(rng):
    h, w = int(rng.integers(0, 13)), int(rng.integers(0, 13))
    kind = int(rng.integers(0, 4))
    ys, xs = np.mgrid[0:h, 0:w]
    if kind == 0:  # plane in inverse depth
        d = 1.0 / (0.05 + 0.01 * rng.random() * xs + 0.01 * rng.random() * ys)
    elif kind == 1:  # step edge
        d = np.where(xs < w // 2, rng.uniform(1, 10), rng.uniform(1, 100)) * np.ones((h, w))
    elif kind == 2:
        d = rng.uniform(0.1, 200.0, (h, w))
    else:
        d = rng.choice(np.array(SPECIALS + (5.0, 5.2, 50.0)), (h, w))
    d = np.array(d, np.float64)
    holes = rng.random((h, w)) < rng.uniform(0, 0.9)
    if holes.any():
        d[holes] = rng.choice(np.array(SPECIALS[:5]), int(holes.sum()))
    fm = None if rng.random() < 0.5 else rng.random((h, w)) < 0.7
    with np.errstate(over="ignore"):
        return d.astype(np.float32), fm


def check_case(M, d, fm):
    d0 = d.copy()
    out, filled = M.densify_depth(d, fill_mask=fm)
    assert np.array_equal(d, d0, equal_nan=True), "input mutated"
    assert out.shape == d.shape and filled.shape == d.shape and out.dtype == np.float32 and filled.dtype == bool
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0)
    assert np.array_equal(out[valid].view(np.uint32), d[valid].view(np.uint32)), "valid input px changed"
    assert not (filled & valid).any(), "filled a valid px"
    if fm is not None:
        assert not (filled & ~fm).any(), "filled outside fill_mask"
    assert np.all(np.isfinite(out[filled]) & (out[filled] > 0)), "filled px not finite > 0"
    keep = ~valid & ~filled
    assert np.array_equal(out[keep], d[keep], equal_nan=True), "unfilled invalid px changed"
    ro, rf = oracle(M, d, fm)
    assert np.array_equal(filled, rf), f"filled mask != oracle\n{d}\n{filled}\n{rf}"
    assert np.allclose(out[filled], ro[filled], rtol=1e-5, atol=0), "fill value != oracle"
    o2, f2 = M.densify_depth(d, fill_mask=fm)
    assert np.array_equal(o2, out, equal_nan=True) and np.array_equal(f2, filled), "not deterministic"


def check_props(M, n=400, seed=1234) -> None:
    assert M is not None, "python.viz.rv_side_densify missing"
    rng = np.random.default_rng(seed)
    for _ in range(n):
        d, fm = gen_case(rng)
        check_case(M, d, fm)
    for shp in ((0, 0), (0, 5), (5, 0), (1, 1)):
        o, f = M.densify_depth(np.full(shp, np.nan, np.float32))
        assert o.shape == shp and not f.any()
    o, f = M.densify_depth(np.full((6, 7), np.nan, np.float32))
    assert np.isnan(o).all() and not f.any(), "all-NaN must stay NaN"
    assert (M.DENSE_MAX_GAP_PX, M.DENSE_EDGE_REL, M.DENSE_EDGE_MAX_REL) == (4, 0.15, 0.35), "densify constants changed (pinned)"
    for bad, kw, msg in ((np.zeros(3), {}, "2-D"), (np.zeros((2, 2, 2)), {}, "2-D"),
                         (np.ones((3, 3)), {"fill_mask": np.ones((2, 3), bool)}, "fill_mask"),
                         (np.ones((3, 3)), {"max_gap_px": -1}, "max_gap_px")):
        try:
            M.densify_depth(bad, **kw)
        except ValueError as e:
            assert msg in str(e), f"wrong error for {bad.shape} {list(kw)}: {e}"
        else:
            raise AssertionError(f"bad input accepted: {bad.shape} {list(kw)}")
    # tie: row and column gaps both 1 -> the row bracket wins
    tie = np.full((3, 3), 10.2, np.float32)
    tie[1, :] = 10.0
    tie[1, 1] = np.nan
    o, f = M.densify_depth(tie)
    assert f[1, 1] and o[1, 1] == np.float32(10.0), f"tie must take the row: {o[1, 1]}"
    # edge bound is inclusive: a jump exactly at the bound is one surface
    hit = None
    for a in range(1, 400):
        for gap in (1, 2, 3):
            lim = min(M.DENSE_EDGE_REL * (gap + 1), M.DENSE_EDGE_MAX_REL) * a
            b = np.float32(a + lim)
            if float(b) - a == lim and lim > 0:
                hit = (a, gap, b)
                break
        if hit:
            break
    assert hit is not None, "no exact boundary case found"
    a, gap, b = hit
    row = np.array([[a] + [np.nan] * gap + [b]], np.float32)
    assert M.densify_depth(row)[1][0, 1:-1].all(), f"jump exactly at the bound not filled: {row}"
    row = np.array([[10, 10, np.nan, 30, 30]], np.float32)
    assert not M.densify_depth(row)[1].any(), "filled across a depth edge"
    row = np.array([[10, 10, np.nan, 10.4, 10.4]], np.float32)
    assert M.densify_depth(row)[1][0, 2], "same-surface 1 px hole not filled"
    g = M.DENSE_MAX_GAP_PX
    row = np.array([[10.0] + [np.nan] * (g + 1) + [10.0]], np.float32)
    assert not M.densify_depth(row)[1].any(), "gap > max_gap_px filled"
    row = np.array([[10.0] + [np.nan] * g + [10.0]], np.float32)
    assert M.densify_depth(row)[1][0, 1:-1].all(), "gap == max_gap_px not filled"
    ys, xs = np.mgrid[0:20, 0:30]
    true = (1.0 / (0.02 + 0.003 * xs + 0.004 * ys)).astype(np.float32)
    holed = true.copy()
    holed[::3, :] = np.nan
    holed[5, 5:9] = np.nan
    o, f = M.densify_depth(holed)
    assert f.sum() > 0 and np.allclose(o[f], true[f], rtol=1e-4), "plane not filled exactly"
    print(f"test_rv_side_dense: D2 properties OK ({n} seeded cases + edge cases)")


def check_hypothesis(M) -> bool:
    try:
        from hypothesis import given, settings, strategies as st
        from hypothesis.extra import numpy as hnp
    except ImportError:
        print("test_rv_side_dense: hypothesis not installed, seeded fuzz only")
        return False
    vals = st.one_of(st.floats(width=32, allow_nan=True, allow_infinity=True), st.sampled_from([np.nan, 5.0, 5.1, 50.0, 0.0]))

    @settings(max_examples=300, deadline=None, derandomize=True)
    @given(hnp.arrays(np.float32, hnp.array_shapes(min_dims=2, max_dims=2, min_side=0, max_side=10), elements=vals), st.booleans())
    def prop(d, use_mask):
        fm = (np.arange(d.size).reshape(d.shape) % 3 != 0) if use_mask else None
        check_case(M, d, fm)

    prop()
    print("test_rv_side_dense: D2 hypothesis OK (300 examples)")
    return True


def check_rgb(M) -> None:
    assert M is not None, "python.viz.rv_side_densify missing"
    assert "rgb" not in inspect.signature(M.densify_depth).parameters, "densify must not take RGB"
    cam, rgb, gt, holed, _ = side_fixture()
    h0 = hashlib.sha256(rgb.tobytes()).hexdigest()
    dep, filled = M.densify_depth(holed)
    view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=dep, stride=1)
    _, cols, _ = F.unproject_unbounded(view)
    ok = np.isfinite(dep) & (dep > 0)
    assert np.array_equal(cols, rgb[ok]), "point colours are not the camera's own pixels"
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == h0, "RGB changed"
    assert filled.any()
    print("test_rv_side_dense: D3 RGB untouched OK")


def check_memory(M) -> None:
    assert M is not None, "python.viz.rv_side_densify missing"
    rng = np.random.default_rng(7)
    d = rng.uniform(1, 100, (480, 640)).astype(np.float32)
    d[rng.random(d.shape) < 0.3] = np.nan
    tracemalloc.start()
    M.densify_depth(d)
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"test_rv_side_dense: D4 densify 480x640 peak {peak:.1f} MB, process peak RSS {rss:.0f} MB")
    assert peak < 64.0, peak
    assert rss <= 1024.0, rss


def check_default_off() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P
    assert "self.side_dense = False" in inspect.getsource(P.Clip.__init__), "Clip.side_dense must default to False"
    assert "--side-dense" in inspect.getsource(P.parse_args)
    print("test_rv_side_dense: D5 default off OK")


def main() -> None:
    test_side_metric()
    check_props(RSD)
    check_hypothesis(RSD)
    check_rgb(RSD)
    check_memory(RSD)
    check_default_off()
    print("test_rv_side_dense: ALL OK")


if __name__ == "__main__":
    main()
