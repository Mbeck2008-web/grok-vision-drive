#!/usr/bin/env python3
"""rv-render-speed: offline CPU checks for the faster rv_far_view.render_splats (Historian, gvd/rv-render-speed).

The #369 render stage (rv_bev_densify_eval render_on: render_splats from the held-out camera's pose) cost 2.6-3.6 s per
tick for the main camera on the loaded box (Breaker, rv_3d_densify_c0f7f8b.md). render_splats is unchanged since it
was introduced (c193e8f, #323): it expands every splat into entries (7.9M for main@160 of clip015), bounds-tests,
lexsorts and writes all of them. The new painter ranks the points once and scatters max(rank) per splat offset.

S1  byte identity: every SplatRender field (rgb, depth_m, observed, label, point_count, height_m; values, dtype, shape)
    equals the pre-change implementation (kept verbatim below as _reference_render_splats) on seeded scenes: all radii
    0..cap, exact depth ties, several points on one pixel, splats crossing every border, behind / near plane / beyond far,
    NaN / inf points and footprints, labels None, empty, nothing on screen, max_radius_px 0 and 1, tiny canvases.
S2  real inputs (optional): the dumped clip015 render-stage inputs in $RV_RENDER_SPEED_INPUTS (main / pillarL held out,
    #369 c0f7f8b densified clouds) -> byte identity as S1; SKIP-CHECK when the directory is absent (CI).
S3  stage timers: rv_far_view.RENDER_STAGE_TIMER is None by default; None -> no stage recorded; a StageTimer -> the stages
    alloc, project, rank, splat, resolve, write are accumulated (seconds >= 0) and the output is byte-identical either way.
S4  render report: rv_far_preview.render_tick puts the per-stage seconds in metrics["render_stage_s"] only when timers are
    on (absent by default), and the image is identical with and without timers.
S5  relative cost budget: on a dense synthetic scene shaped like main@160 (radius mix incl. the 8 px cap), render_splats
    costs <= 0.5x the reference (interleaved, min of 3 each, best of 3 attempts). The pre-change code IS the reference,
    so it reads ~1.0x and fails.
"""
from __future__ import annotations

import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import UNKNOWN_RGB, CameraPose  # noqa: E402
from python.viz.rv_far_view import RV_FAR_MAX_SPLAT_RADIUS_PX, SplatRender  # noqa: E402

FIELDS = ("rgb", "depth_m", "observed", "label", "point_count", "height_m")
STAGES = {"alloc", "project", "rank", "splat", "resolve", "write"}


# ---- pre-change implementation (origin/main 4661094 == c193e8f), verbatim except the name ----
def _reference_render_splats(
    pts: np.ndarray,
    cols: np.ndarray,
    foot_m: np.ndarray,
    chase: CameraPose,
    *,
    labels: np.ndarray | None = None,
    max_radius_px: int = RV_FAR_MAX_SPLAT_RADIUS_PX,
) -> SplatRender:
    """Depth-adaptive square splats from ``chase``; nearest wins (deterministic painter's order).

    Splat size covers the source pixel's footprint (``foot_m``) at its chase depth. The only depth
    test is in front of the near plane and inside the (unbounded) far plane.
    """
    h, w = int(chase.height), int(chase.width)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n0 = p.shape[0]
    if n0 == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    zc = c[:, 2]
    foot = np.asarray(foot_m, np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & np.isfinite(foot) & (zc > chase.near_m) & (zc <= chase.far_m)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    c = c[idx]
    zc = c[:, 2]
    u = np.floor(chase.cx + chase.fx * c[:, 0] / zc).astype(np.int64)
    v = np.floor(chase.cy - chase.fy * c[:, 1] / zc).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, zc = idx[inside], u[inside], v[inside], zc[inside]
    if idx.size == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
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
    ys = np.concatenate(ys_l)
    xs = np.concatenate(xs_l)
    zs = np.concatenate(zs_l)
    src = np.concatenate(src_l)
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    ys, xs, zs, src = ys[keep], xs[keep], zs[keep], src[keep]
    order = np.lexsort((src, -zs))  # farthest first, nearest written last
    ys, xs, zs, src = ys[order], xs[order], zs[order], src[order]
    ci = idx[src]
    out_rgb[ys, xs] = np.asarray(cols, np.uint8).reshape(-1, 3)[ci]
    out_depth[ys, xs] = zs.astype(np.float32)
    out_obs[ys, xs] = True
    if out_lab is not None:
        out_lab[ys, xs] = np.asarray(labels).reshape(-1)[ci].astype(np.int32)
    out_hgt[ys, xs] = p[ci, 2].astype(np.float32)
    return SplatRender(out_rgb, out_depth, out_obs, out_lab, int(idx.size), out_hgt)


# ---- helpers ----
def cam(w: int = 160, h: int = 120, f: float = 140.0, near: float = 0.3, far: float = 1e5) -> CameraPose:
    return CameraPose("t", (0.0, 0.0, 1.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), w, h, f, f, w / 2.0, h / 2.0, near, far)


def scene(rng, n: int, c: CameraPose, *, ties: bool = False, dup: bool = False, bad: bool = False, big: bool = True):
    """Points in (and around) the view; footprints chosen so radii span 0..cap; optional exact ties / duplicates / NaN."""
    z = rng.uniform(0.5, 80.0, n)
    if ties:
        z = np.round(z / 4.0) * 4.0 + 0.5  # many exact depth ties
    u = rng.uniform(-0.15, 1.15, n) * c.width
    v = rng.uniform(-0.15, 1.15, n) * c.height
    x = (u - c.cx) * z / c.fx
    zz = (c.cy - v) * z / c.fy
    pts = np.stack([x + c.pos[0], z + c.pos[1], zz + c.pos[2]], axis=1)
    if dup:
        k = n // 4
        pts[k:2 * k] = pts[:k] + rng.choice([0.0, 1e-9], (k, 3))  # same pixel, same / nearly same depth
    rmax = 2 * RV_FAR_MAX_SPLAT_RADIUS_PX + 6 if big else 3
    px = rng.choice(np.arange(rmax), n, p=None)
    foot = (px + rng.uniform(-0.4, 0.4, n)).clip(0.0) * z / c.fy
    if bad:
        m = rng.random(n)
        pts[m < 0.02] = np.nan
        pts[(m >= 0.02) & (m < 0.03), 0] = np.inf
        foot[(m >= 0.03) & (m < 0.05)] = np.nan
        pts[(m >= 0.05) & (m < 0.08), 1] = -5.0  # behind the camera
        pts[(m >= 0.08) & (m < 0.09), 1] = c.pos[1] + c.near_m  # exactly on the near plane (dropped)
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    labels = rng.integers(-3, 50, n).astype(np.int32)
    return pts, cols, foot, labels


def same(a: SplatRender, b: SplatRender) -> list[str]:
    bad = []
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if x is None or y is None or x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                bad.append(f)
        elif x != y:
            bad.append(f)
    return bad


def check_byte_identity() -> int:
    rng = np.random.default_rng(20261215)
    n_cases = 0
    for c in (cam(), cam(7, 5, 6.0), cam(1, 1, 2.0), cam(97, 33, 300.0), cam(160, 120, 140.0, far=40.0)):
        for kw in ({}, {"ties": True}, {"dup": True}, {"bad": True}, {"ties": True, "dup": True, "bad": True}, {"big": False}):
            for n in (1, 3, 50, 2000):
                pts, cols, foot, labels = scene(rng, n, c, **kw)
                for lab in (labels, None):
                    for mr in (RV_FAR_MAX_SPLAT_RADIUS_PX, 0, 1, 3):
                        a = _reference_render_splats(pts, cols, foot, c, labels=lab, max_radius_px=mr)
                        b = F.render_splats(pts, cols, foot, c, labels=lab, max_radius_px=mr)
                        d = same(a, b)
                        assert not d, f"S1 byte identity broken in {d}: cam {c.width}x{c.height} n={n} {kw} labels={lab is not None} max_r={mr}"
                        n_cases += 1
    c = cam()
    empty = np.zeros((0, 3))
    for p_, f_ in ((empty, np.zeros(0)), (np.array([[0.0, -10.0, 0.0]]), np.array([1.0])), (np.array([[1e6, 5.0, 0.0]]), np.array([1.0]))):
        a = _reference_render_splats(p_, np.zeros((len(p_), 3), np.uint8), f_, c)
        b = F.render_splats(p_, np.zeros((len(p_), 3), np.uint8), f_, c)
        assert not same(a, b), "S1 empty / nothing on screen"
        n_cases += 1
    return n_cases


def check_real_inputs() -> str:
    d = os.environ.get("RV_RENDER_SPEED_INPUTS", "")
    if not d or not Path(d).is_dir():
        return "SKIP-CHECK (RV_RENDER_SPEED_INPUTS not set)"
    stems = sorted(p.name[: -len("_on.npz")] for p in Path(d).glob("*_on.npz"))
    assert stems, d
    for s in stems:
        z = np.load(Path(d) / f"{s}_on.npz")
        c = pickle.loads((Path(d) / f"{s}_cam.pkl").read_bytes())
        a = _reference_render_splats(z["pts"], z["cols"], z["foot"], c, labels=z["labels"])
        b = F.render_splats(z["pts"], z["cols"], z["foot"], c, labels=z["labels"])
        bad = same(a, b)
        assert not bad, f"S2 real input {s}: {bad}"
    return f"{len(stems)} real ticks byte-identical: {', '.join(stems)}"


def check_stage_timers() -> None:
    assert hasattr(F, "RENDER_STAGE_TIMER"), "S3 rv_far_view.RENDER_STAGE_TIMER missing (no per-stage timers)"
    assert F.RENDER_STAGE_TIMER is None, "S3 timers must be OFF by default"
    from python.viz.rv_stage_timer import StageTimer
    rng = np.random.default_rng(7)
    c = cam()
    pts, cols, foot, labels = scene(rng, 3000, c, bad=True)
    off = F.render_splats(pts, cols, foot, c, labels=labels)
    st = StageTimer()
    try:
        F.RENDER_STAGE_TIMER = st
        on = F.render_splats(pts, cols, foot, c, labels=labels)
        tm = dict(st.stages)
        _ = F.render_splats(pts, cols, foot, c, labels=labels)
        tm2 = dict(st.stages)
    finally:
        F.RENDER_STAGE_TIMER = None
    assert set(tm) == STAGES, f"S3 stages {sorted(tm)} != {sorted(STAGES)}"
    assert all(v >= 0.0 for v in tm.values()) and sum(tm.values()) > 0.0, tm
    assert all(tm2[k] >= tm[k] for k in STAGES), "S3 timers accumulate over calls"
    assert not same(off, on), "S3 output changed with timers on"
    assert not same(off, _reference_render_splats(pts, cols, foot, c, labels=labels)), "S3 output != reference"
    again = F.render_splats(pts, cols, foot, c, labels=labels)
    assert F.RENDER_STAGE_TIMER is None and not same(off, again)


def check_render_report() -> str:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "SKIP-CHECK (no cv2)"
    import rv_far_preview as P
    import test_rv_far_preview as TP
    tmp = Path(tempfile.mkdtemp(prefix="rvspeed_"))
    try:
        clip = P.Clip(TP.build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        img0, m0 = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0)
        assert "render_stage_s" not in m0, "S4 render_stage_s must be absent when timers are off"
        from python.viz.rv_stage_timer import StageTimer
        F.RENDER_STAGE_TIMER = StageTimer()
        try:
            img1, m1 = P.render_tick(clip, 3, chase, None, "all", road, "green", 10.0)
        finally:
            F.RENDER_STAGE_TIMER = None
        st = m1.get("render_stage_s")
        assert isinstance(st, dict) and set(st) == STAGES and all(v >= 0.0 for v in st.values()), f"S4 render report stages: {st}"
        assert img0.tobytes() == img1.tobytes(), "S4 image changed with timers on"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "ok"


def check_cost_budget(budget: float = 0.5) -> str:
    rng = np.random.default_rng(1215)
    c = cam(640, 480, 560.0)
    n = 150_000
    z = rng.uniform(2.0, 120.0, n)
    u = rng.uniform(0, c.width, n)
    v = rng.uniform(0, c.height, n)
    pts = np.stack([(u - c.cx) * z / c.fx, z + c.pos[1], (c.cy - v) * z / c.fy + c.pos[2]], axis=1)
    # radius mix of main@160 (clip015, on-screen): ~30% r0, 32% r1, 34% r2, ~1.5% r3-7, ~2% at the 8 px cap
    r = rng.choice(np.arange(9), n, p=[0.285, 0.324, 0.342, 0.008, 0.004, 0.006, 0.005, 0.004, 0.022])
    foot = (2.0 * r + 0.1) * z / c.fy
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    lab = rng.integers(0, 8, n).astype(np.int32)
    ratios = []
    for _attempt in range(3):
        tr, tn = [], []
        for _ in range(3):
            t0 = time.perf_counter(); a = _reference_render_splats(pts, cols, foot, c, labels=lab); tr.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); b = F.render_splats(pts, cols, foot, c, labels=lab); tn.append(time.perf_counter() - t0)
        assert not same(a, b)
        ratios.append(min(tn) / min(tr))
        if ratios[-1] <= budget:
            break
    best = min(ratios)
    assert best <= budget, f"S5 render_splats costs {best:.2f}x the reference (budget {budget}x; ratios per attempt {[round(x, 2) for x in ratios]})"
    return f"{best:.2f}x (ratios {[round(x, 2) for x in ratios]})"


def main() -> None:
    """Run every check, print one line each, fail (AssertionError) at the end if any failed."""
    checks = (
        ("S1 byte identity", lambda: f"{check_byte_identity()} seeded cases equal the reference"),
        ("S2 real inputs", check_real_inputs),
        ("S3 stage timers", lambda: (check_stage_timers(), "off by default, stages recorded when on, output identical")[1]),
        ("S4 render report", check_render_report),
        ("S5 cost vs reference", check_cost_budget),
    )
    failed = []
    for name, fn in checks:
        try:
            print(f"{name}: PASS {fn()}", flush=True)
        except AssertionError as e:
            failed.append(name)
            print(f"{name}: FAIL {e}", flush=True)
    print(f"test_rv_render_speed: {len(checks) - len(failed)} passed, {len(failed)} failed")
    assert not failed, f"failed: {failed}"


def test_driver() -> None:
    main()


if __name__ == "__main__":
    main()
