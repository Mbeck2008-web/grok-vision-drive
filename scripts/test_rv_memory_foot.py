#!/usr/bin/env python3
"""RV memory-layer foot cap (Breaker, gvd/rv-memory-foot-cap; diagnosis: handoffs/rv_side_noise_rootcause.md, prereg: handoffs/rv_memory_foot_cap_prereg.md).

WorldMemory stores each point's raw footprint and render_memory handed it to the splat renderer unlimited, while live points get
limit_far_foot + limit_elevated_foot inside render_far: far hillside / foliage memory points became 9-16 px discs.

M1 (fail-first, calls render_memory directly) a far ground point, a far elevated point and a near elevated point are drawn by a recording
   renderer: the foot it receives with limit_foot=True must be <= what the live path gives the same point (limit_elevated_foot(limit_far_foot(foot))),
   strictly smaller for the three, and the near ground point unchanged.
M2 properties (seeded 300 cases always; hypothesis when importable, dev-only): foot received <= live-limited foot (equal), <= memory foot, independent
   bounds from the constants (far: (2R+1.5) z / fy; elevated: same with its R), near ground / unelevated untouched, finite in -> finite out, same
   selected points as the default call, deterministic, empty memory OK, inputs not mutated.
M3 byte identity: render_memory default (limit_foot off, with and without the round renderer, and empty memory) and the live path
   (render_far, empty memory) match digests pinned on the base 7e6c03e.
M4 preview wiring: --far-at-cap path calls render_memory with limit_foot=True; the non-far path does not.
M5 (merge a791169) the far path draws its memory through rv_far_depth.render_memory_far: with limit_foot=True the solid layer AND the faded
   layers get the live-limited foot; default (limit_foot off) is unchanged; render_tick passes limit_foot=far_at_cap to render_memory_far on the far
   path and to render_memory (False) on the non-far path.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import chase_pose_preset  # noqa: E402

CHASE = chase_pose_preset("far", 960, 540)
# digests of the base 7e6c03e (render_memory default, render_far live path), see digests(); live_render_far re-pinned on a791169 (base changed render_far)
PIN = {"mem_default_square": "7ef96a70322d6c301549", "mem_default_round": "68a921320dbdcd5398e2", "mem_empty": "097fb2f02aa9caf56c43",
       "live_render_far": "910ac8f410b1b3c652fe"}  # live_render_far re-derived on a791169 base without the fix (was 85089e00bf53529e7c35 on 7e6c03e)


class Rec:
    """Recording splat renderer: remembers what render_memory hands it, then draws with the stock splatter."""

    def __init__(self):
        self.calls = []

    def __call__(self, pts, cols, foot, chase, labels=None):
        self.calls.append((np.array(pts), np.array(foot)))
        return F.render_splats(pts, cols, foot, chase, labels=labels)

    @property
    def pts(self):
        return np.concatenate([c[0] for c in self.calls]) if self.calls else np.empty((0, 3))

    @property
    def foot(self):
        return np.concatenate([c[1] for c in self.calls]) if self.calls else np.empty(0)


def _mem(pts, foot, **kw):
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    n = len(pts)
    rec = Rec()
    lay = F.render_memory(pts, np.full((n, 3), 120, np.uint8), np.asarray(foot, np.float64), np.ones(n), CHASE, np.zeros((540, 960), bool),
                          renderer=rec, **kw)
    return rec, lay


def _live(pts, foot):
    f = np.maximum(np.asarray(foot, np.float64), F.MEMORY_FOOT_VOXEL_FACTOR * F.MEMORY_VOXEL_M)
    return D.limit_elevated_foot(D.limit_far_foot(f, np.asarray(pts, np.float64).reshape(-1, 3), CHASE), np.asarray(pts, np.float64).reshape(-1, 3), CHASE)


def _limited(pts, foot):
    """The limited call; on the base (no limit_foot option) falls back to the plain call so the assertion, not a TypeError, reports the numbers."""
    try:
        return _mem(pts, foot, limit_foot=True)
    except TypeError:
        return _mem(pts, foot)


FIX_PTS = np.array([[0.0, 200.0, 0.0], [-3.0, 220.0, 9.0], [3.0, 30.0, 5.0], [0.0, 10.0, 0.0]])
FIX_FOOT = np.array([6.0, 6.0, 1.0, 0.5])


def test_memory_foot_limited() -> None:
    rec, _ = _limited(FIX_PTS, FIX_FOOT)
    assert len(rec.foot) == 4, f"all four fixture points must be drawn, got {len(rec.foot)}"
    live = _live(FIX_PTS, FIX_FOOT)
    raw = np.maximum(FIX_FOOT, F.MEMORY_FOOT_VOXEL_FACTOR * F.MEMORY_VOXEL_M)
    assert (live[:3] < raw[:3]).all() and live[3] == raw[3], "fixture precondition: the live path limits the three far / elevated points only"
    z = (FIX_PTS - np.asarray(CHASE.pos)) @ CHASE.rotation_matrix().T[:, 2]
    diam_raw = CHASE.fy * raw / z
    assert (diam_raw[:3] > 8).all(), f"precondition: unlimited they are discs > 8 px, got {diam_raw}"
    assert (rec.foot[:3] <= live[:3] + 1e-12).all(), f"memory foot {rec.foot[:3]} m > live-limited {live[:3]} m (drawn {CHASE.fy * rec.foot[:3] / z[:3]} px)"
    assert (rec.foot[:3] < raw[:3]).all()
    assert rec.foot[3] == raw[3], "the near ground point is unchanged"
    print(f"test_rv_memory_foot: M1 far / elevated memory feet {np.round(raw[:3], 2)} m -> {np.round(rec.foot[:3], 3)} m (live {np.round(live[:3], 3)}) OK")


def gen_points(rng, n):
    p = np.stack([rng.uniform(-40, 40, n), rng.uniform(0, 400, n), rng.uniform(-1.0, 12.0, n)], 1)
    foot = np.exp(rng.uniform(np.log(0.01), np.log(8.0), n))
    return p, foot


def check_case(p, foot):
    rec, lay = _limited(p, foot)
    rec0, _ = _mem(p, foot)
    assert np.array_equal(rec.pts, rec0.pts), "limit option changed which points are drawn"
    n = len(rec.foot)
    if n == 0:
        return
    pp, ff = rec.pts, rec.foot
    raw = rec0.foot
    live = D.limit_elevated_foot(D.limit_far_foot(raw, pp, CHASE), pp, CHASE)  # raw = the memory footprint of the same points, same order
    assert np.all(np.isfinite(ff)), "non-finite foot handed to the renderer"
    assert np.array_equal(ff, live), "memory foot != live-limited foot"
    assert np.all(ff <= raw + 1e-12), "limit raised a foot"
    z = (pp - np.asarray(CHASE.pos)) @ CHASE.rotation_matrix().T[:, 2]
    far = z > D.FAR_FOOT_BEYOND_M
    assert np.all(ff[far] <= (2 * D.FAR_SPLAT_MAX_RADIUS_PX + 1.5) * z[far] / CHASE.fy + 1e-9), "far foot above its bound"
    el = (pp[:, 2] >= D.ELEV_GROUND_Z_M) & (z <= 0.9 * D.SKY_DOME_M)
    assert np.all(ff[el] <= (2 * D.ELEV_SPLAT_MAX_RADIUS_PX + 1.5) * z[el] / CHASE.fy + 1e-9), "elevated foot above its bound"
    free = ~far & ~el
    assert np.array_equal(ff[free], raw[free]), "a near ground point changed"
    rec2, _ = _limited(p, foot)
    assert np.array_equal(rec2.foot, ff) and np.array_equal(rec2.pts, pp), "not deterministic"
    assert np.all(np.isfinite(lay.rgb)) and lay.rgb.dtype == np.uint8


def check_props(n=300, seed=99) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(n):
        p, foot = gen_points(rng, int(rng.integers(1, 60)))
        p0, f0 = p.copy(), foot.copy()
        check_case(p, foot)
        assert np.array_equal(p, p0) and np.array_equal(foot, f0), "inputs mutated"
    rec, lay = _limited(np.empty((0, 3)), np.empty(0))
    assert not lay.observed.any() and len(rec.foot) == 0, "empty memory"
    print(f"test_rv_memory_foot: M2 properties OK ({n} seeded cases + empty memory)")


def check_hypothesis() -> bool:
    try:
        from hypothesis import given, settings, strategies as st
    except ImportError:
        print("test_rv_memory_foot: hypothesis not installed, seeded cases only")
        return False
    pt = st.tuples(st.floats(-40, 40), st.floats(0, 400), st.floats(-1, 12), st.floats(0.01, 8.0))

    @settings(max_examples=150, deadline=None, derandomize=True)
    @given(st.lists(pt, min_size=1, max_size=25))
    def prop(rows):
        a = np.array(rows, np.float64)
        check_case(a[:, :3], a[:, 3])

    prop()
    print("test_rv_memory_foot: M2 hypothesis OK (150 examples)")
    return True


def _h(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:20]


def digests() -> dict:
    rng = np.random.default_rng(5)
    p, foot = gen_points(rng, 400)
    cols = rng.integers(0, 255, (400, 3)).astype(np.uint8)
    age = rng.uniform(0, 5, 400)
    obs = np.zeros((540, 960), bool)
    obs[:, 480:] = True
    rnd = functools.partial(D.render_round_splats, size_px=2.0)
    out = {}
    for name, kw in (("mem_default_square", {}), ("mem_default_round", {"renderer": rnd})):
        lay = F.render_memory(p, cols, foot, age, CHASE, obs, **kw)
        out[name] = _h(lay.rgb, lay.depth_m, lay.observed, lay.label, lay.height_m)
    lay = F.render_memory(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0), np.empty(0), CHASE, obs)
    out["mem_empty"] = _h(lay.rgb, lay.depth_m, lay.observed)
    sc = D.render_far(p, cols, foot, CHASE, splat_px=2.0)  # live path, empty memory
    out["live_render_far"] = _h(sc.rgb, sc.depth_m, sc.observed, sc.height_m)
    return out


def test_byte_identity() -> None:
    d = digests()
    if any(v is None for v in PIN.values()):
        raise AssertionError(f"digests not pinned yet: {d}")
    assert d == PIN, f"byte identity broken: {d} != {PIN}"
    print("test_rv_memory_foot: M3 default memory render and live render_far byte-identical to base OK")


def test_preview_wiring() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P

    src = inspect.getsource(P.render_tick)
    assert "limit_foot=clip.far_at_cap" in src.replace(" ", "") or "limit_foot=clip.far_at_cap" in src, "preview must pass limit_foot for the far path only"
    print("test_rv_memory_foot: M4 preview wiring OK")


def _rec_far(pts, foot, **kw):
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    rec = Rec()
    D.render_memory_far(pts, np.full((len(pts), 3), 120, np.uint8), np.asarray(foot, np.float64), np.ones(len(pts)), CHASE,
                        np.zeros((540, 960), bool), renderer=rec, **kw)
    return rec


def test_memory_far_forwards_limit() -> None:
    c = np.asarray(CHASE.pos, np.float64)
    tgt = np.asarray(D.FADE_TARGETS[0], np.float64)
    faded = c + 0.5 * (tgt - c)  # overhead point on the camera -> ego line: faded by occluder_alpha (S10 fixture)
    solid = FIX_PTS  # far ground, far elevated, near elevated, near ground
    pts = np.vstack([solid, faded[None]])
    foot = np.concatenate([FIX_FOOT, [6.0]])
    a = D.occluder_alpha(pts, CHASE)
    assert a[-1] < 0.999 and (a[:-1] >= 0.999).sum() >= 2 and (a[:-1] < 0.999).any(), f"precondition: solid + faded points in FIX_PTS, last faded, alpha {a}"
    raw = np.maximum(foot, F.MEMORY_FOOT_VOXEL_FACTOR * F.MEMORY_VOXEL_M)
    live = _live(pts, foot)
    assert (live < raw - 1e-9).sum() >= 3, "precondition: the limits bite on at least three points"
    on = _rec_far(pts, foot, limit_foot=True)
    assert len(on.calls) >= 2, f"precondition: solid layer + faded layer(s) drawn, got {len(on.calls)} calls"
    for pp, ff in on.calls:
        idx = [int(np.nonzero((pts == q).all(1))[0][0]) for q in pp]
        assert np.array_equal(ff, live[idx]), f"render_memory_far(limit_foot=True) handed foot {ff}, live-limited {live[idx]}"
    off = _rec_far(pts, foot)
    got = np.concatenate([f for _, f in off.calls])
    assert np.array_equal(np.sort(got), np.sort(raw)), "render_memory_far default (limit_foot off) must keep the unlimited memory foot"
    print(f"test_rv_memory_foot: M5 render_memory_far forwards limit_foot to {len(on.calls)} layer calls (solid + faded) OK")


def test_render_tick_wiring() -> None:
    import tempfile

    sys.path.insert(0, str(ROOT / "scripts"))
    import test_rv_splats as S  # its render_tick fixture (_tick_clip)

    import rv_far_preview as P
    for far in (True, False):
        with tempfile.TemporaryDirectory() as td:
            _, clip, j = S._tick_clip(Path(td), None)
            clip.far_at_cap = far
            chase = P.make_chase(320, 180)
            enh = P.make_enhance(clip)
            seen = []
            tgt, name = (D, "render_memory_far") if far else (F, "render_memory")
            orig = getattr(tgt, name)

            def spy(*a, _o=orig, **k):
                seen.append(k.get("limit_foot", "absent"))
                return _o(*a, **k)

            setattr(tgt, name, spy)
            try:
                for jj in (j, j + 1):
                    P.render_tick(clip, jj, chase, None, "all", set(), F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
            finally:
                setattr(tgt, name, orig)
        assert seen, f"memory layer not drawn (far_at_cap={far}); fixture has no memory?"
        assert all(v is far for v in seen), f"render_tick far_at_cap={far}: {name} got limit_foot {seen}, want {far}"
    print("test_rv_memory_foot: M5b render_tick passes limit_foot=True (far, render_memory_far) / False (non-far, render_memory) OK")


def main() -> None:
    test_memory_foot_limited()
    check_props()
    check_hypothesis()
    test_byte_identity()
    test_preview_wiring()
    test_memory_far_forwards_limit()
    test_render_tick_wiring()
    print("test_rv_memory_foot: ALL OK")


if __name__ == "__main__":
    main()
