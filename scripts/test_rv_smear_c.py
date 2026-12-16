#!/usr/bin/env python3
"""rv-smear candidate C invariants (gvd/rv-smear-c, prereg docs/prereg/rv_smear_C_prereg.md sha256 6d5e9956...;
erratum docs/prereg/rv_smear_C_amend.md, C2 renamed C2'). Breaker swarm-4.

Fixed checks always; hypothesis properties when hypothesis is importable (dev-only dep), else skipped visibly.
C0  flags off: render_far(smear_c=None) / render_tick never call rv_smear_c; preview defaults off; CLI refuses C with --splat-px.
C1  render_splats_c with no flag (or no usable normal) == rv_far_view.render_splats byte for byte (rgb, depth, observed, label, height,
    count) on random clouds incl. NaN / inf / behind-camera / zero / huge footprints / empty.
C2  grid_normals: always finite; unit or exactly 0 (ok False); on any plane |n . n_true| >= 1 - 1e-6 and n points toward the source
    camera, also at borders, next to holes and next to a depth edge (one-sided, same-surface side); 1-px grid / 1-px row / column ->
    no normal; NaN / inf depth never makes a NaN normal.
C3  ellipse_axes: fronto-parallel disk (n along the optical axis, fx == fy) -> rho == 1 anywhere in the image; rho in (0, 1], e1
    unit; rho non-increasing as the disk tilts away from the view ray; at the image centre rho ~ |cos theta|.
C4  ellipse_keep: subset of the square; centre always kept; rho == 1 -> the whole square; major extent max|q.e1| >= r - 1.
C5  C1 render: observed subset of baseline observed (C1 only removes pixels); depth >= baseline depth on common pixels; every drawn
    colour / label / height comes from a point; point_count unchanged; deterministic; fronto-parallel normals -> byte-identical.
C6  C2' render: observed == baseline observed (no hole created); no NaN depth; without normals depth / label / height == baseline;
    weights in [0, 1], winner 1, non-increasing in dz, exact-tie losers 0 (#369: later index keeps the pixel), losers without a normal 0.
C9  #369 L5 through the preview with C on (C1, C2', C1+C2'): appended copies (tie / nearer / farther) change a camera pixel only where
    strictly nearer; an exact tie keeps the camera colour (tie_case_c).
C7  render_far(smear_c): splat_px + smear_c -> ValueError; (normals, False, False) and ellipse with no normals == smear_c None.
C8  preview: gather(normal_out) = grid_normals of the merged cloud; flags-on render_tick (layer1 and far) finite, C1 observed subset of
    flags-off; --point-budget refused with C on.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz import rv_far_depth as RFD  # noqa: E402
from python.viz import rv_smear_c as RSC  # noqa: E402
from python.viz.reality_view_c import camera_from_angles  # noqa: E402

try:
    import cv2  # noqa: F401
except ImportError:  # pragma: no cover
    cv2 = None
try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover
    given = None

CHASE = camera_from_angles("main", (0.0, -6.0, 3.0), 0.0, -10.0, 50.0, 96, 64, near_m=0.05, far_m=5000.0)
FIELDS = ("rgb", "depth_m", "observed", "label", "height_m")


def same_render(a, b) -> bool:
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        if (x is None) != (y is None):
            return False
        if x is not None and (x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes()):
            return False
    return a.point_count == b.point_count


def cloud(rng, n, nan_frac=0.0):
    pts = np.stack([rng.uniform(-30, 30, n), rng.uniform(-10, 300, n), rng.uniform(-1, 15, n)], 1)
    if nan_frac and n:
        pts[rng.random(n) < nan_frac, rng.integers(0, 3)] = np.nan
    foot = rng.choice([0.0, 1e-4, 0.02, 0.3, 2.0, 50.0, 1e6, np.inf, np.nan], n, p=[.1, .1, .2, .2, .2, .1, .05, .025, .025]) \
        * rng.uniform(0.5, 1.5, n)
    lab = rng.choice([2, 9, 5, 12, 21, -1], n).astype(np.int32)
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    return pts, cols, foot, lab


def rand_normals(rng, n, zero_frac=0.3):
    nr = rng.normal(size=(n, 3))
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
    if n:
        nr[rng.random(n) < zero_frac] = 0.0
    return nr


def fronto(n, cam=CHASE):
    """Unit normal facing the chase camera along its optical axis (cloud frame)."""
    return np.repeat(-(cam.rotation_matrix().T @ np.array([0.0, 0.0, 1.0]))[None, :], n, 0)


# ---------------------------------------------------------------- C1 identity
def check_identity(seed, n, nan_frac, f32) -> None:
    rng = np.random.default_rng(seed)
    pts, cols, foot, lab = cloud(rng, n, nan_frac)
    if f32:
        foot = foot.astype(np.float32)
    base = F.render_splats(pts, cols, foot, CHASE, labels=lab)
    nr = rand_normals(rng, n)
    for kw in ({}, {"normals": nr}, {"ellipse": True}, {"c2prime": True}, {"ellipse": True, "c2prime": True},
               {"normals": np.zeros((n, 3)), "ellipse": True}, {"normals": np.full((n, 3), np.nan), "ellipse": True}):
        got = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, **kw)
        assert same_render(got, base), ("C1 identity broken", sorted(kw), seed, n)
    got = RSC.render_splats_c(pts, cols, foot, CHASE)
    assert same_render(got, F.render_splats(pts, cols, foot, CHASE)), "identity without labels"


# ---------------------------------------------------------------- C2 normals
def plane_grid(h, w, n_true, d0, hole=0.0, seed=0, f=40.0):
    """Points of the plane n_true . X = d0 seen by a pinhole at the origin (h x w px), row-major like source_neighbours."""
    rng = np.random.default_rng(seed)
    i, j = np.mgrid[0:h, 0:w]
    dirs = np.stack([(j - (w - 1) / 2) / f, (i - (h - 1) / 2) / f, np.ones((h, w))], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = d0 / (dirs @ n_true)
    X = dirs * t[..., None]
    depth = np.where(t > 0, X[..., 2], np.nan)
    keep = rng.random((h, w)) >= hole
    view = SimpleNamespace(depth_m=depth, stride=1, keep_mask=keep)
    nb = RFD.source_neighbours(view)
    valid = np.isfinite(depth) & (depth > 0) & keep
    return X[valid], nb, valid


def check_normals_plane(seed, h, w, tilt, az, d0, hole) -> None:
    th, ph = np.radians(tilt), np.radians(az)
    n_true = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    pts, nb, valid = plane_grid(h, w, n_true, d0, hole, seed)
    nn, ok = RSC.grid_normals(pts, nb, np.zeros(len(pts), np.int64), {0: np.zeros(3)})
    assert nn.shape == (len(pts), 3) and ok.shape == (len(pts),) and nn.dtype == np.float64 and ok.dtype == bool
    assert np.isfinite(nn).all(), "non-finite normal"
    ln = np.linalg.norm(nn, axis=1)
    assert np.allclose(ln[ok], 1.0, atol=1e-9) and np.all(ln[~ok] == 0.0), "normal neither unit nor exactly 0"
    if ok.any():
        dots = nn[ok] @ n_true
        assert np.all(np.abs(dots) >= 1 - 1e-6), ("normal off the plane", float(np.abs(dots).min()), seed, h, w, tilt)
        assert np.all(np.einsum("ij,ij->i", nn[ok], -pts[ok]) > 0), "normal not toward the source camera"
    # ok exactly where a row AND a column tangent exist (planes here have no depth edge unless very oblique; check the subset rule)
    has_u = (nb[:, 2] >= 0) | (nb[:, 3] >= 0)
    has_v = (nb[:, 0] >= 0) | (nb[:, 1] >= 0)
    assert not (ok & ~(has_u & has_v)).any(), "normal without a row and a column neighbour"
    ref, rok = ref_normals(pts, nb, np.zeros(len(pts), np.int64), {0: np.zeros(3)})
    assert np.array_equal(ok, rok) and np.allclose(nn, ref, atol=1e-12, rtol=0), ("plane normals != loop reference", seed, h, w, tilt)


def check_normals_edge() -> None:
    """Two fronto planes (10 m and 30 m) side by side: the points next to the step must take the one-sided same-surface tangent."""
    h, w, f = 7, 10, 40.0
    i, j = np.mgrid[0:h, 0:w]
    z = np.where(j < 5, 10.0, 30.0)
    X = np.stack([(j - 4.5) / f * z, (i - 3) / f * z, z], -1).reshape(-1, 3)
    nb = RFD.source_neighbours(SimpleNamespace(depth_m=z, stride=1, keep_mask=None))
    nn, ok = RSC.grid_normals(X, nb, np.zeros(len(X), np.int64), {0: np.zeros(3)})
    assert ok.all(), "a point next to the depth edge lost its normal"
    assert np.allclose(nn, [0.0, 0.0, -1.0], atol=1e-12), ("edge normal mixed the two surfaces", nn[np.abs(nn[:, 2] + 1) > 1e-9][:3])
    # without the edge test the central difference straddles the step -> tilted normal; prove the fixture exercises it
    nn2, _ = RSC.grid_normals(X, nb, np.zeros(len(X), np.int64), {0: np.zeros(3)}, rel=10.0)
    assert np.abs(nn2[:, 2] + 1).max() > 1e-3, "fixture does not exercise the depth-edge branch"


def check_normals_fuzz(seed, h, w, mode) -> None:
    rng = np.random.default_rng(seed)
    if mode == "same":
        d = np.full((h, w), 7.0)
    elif mode == "nan":
        d = rng.uniform(1, 50, (h, w))
        d[rng.random((h, w)) < 0.3] = rng.choice([np.nan, np.inf, -np.inf, 0.0, -1.0])
    elif mode == "huge":
        d = rng.choice([1e-9, 1.0, 1e9, 1e300], (h, w))
    else:
        d = rng.uniform(0.1, 300, (h, w))
    nb = RFD.source_neighbours(SimpleNamespace(depth_m=d, stride=1, keep_mask=None))
    ii, jj = np.nonzero(np.isfinite(d) & (d > 0))
    X = np.stack([(jj - w / 2) / 40.0 * d[ii, jj], (ii - h / 2) / 40.0 * d[ii, jj], d[ii, jj]], 1)
    if mode == "nan" and len(X):
        X[rng.random(len(X)) < 0.2, 0] = np.nan  # a non-finite point inside the cloud
    centres = {0: np.zeros(3), 1: np.array([np.nan, 0.0, 0.0])}
    cam = rng.integers(0, 3, len(X))  # 2 = a camera with no centre
    nn, ok = RSC.grid_normals(X, nb, cam, centres)
    assert np.isfinite(nn).all(), ("NaN / inf normal", mode, seed)
    ln = np.linalg.norm(nn, axis=1)
    assert np.allclose(ln[ok], 1.0, atol=1e-9) and np.all(ln[~ok] == 0.0)
    assert not ok[cam != 0].any(), "normal without a finite source camera centre"
    if min(h, w) == 1:
        assert not ok.any(), "1-px row / column grid has no second tangent"
    if mode == "same" and ok.any():
        assert np.all(np.abs(nn[ok] @ np.array([0.0, 0.0, 1.0])) >= 1 - 1e-9), "all-same depth is the plane z = const"


def check_normals_contract() -> None:
    nn, ok = RSC.grid_normals(np.empty((0, 3)), np.empty((0, 4), np.int32), np.empty(0, np.int64), {})
    assert nn.shape == (0, 3) and ok.shape == (0,)
    nn, ok = RSC.grid_normals(np.zeros((3, 3)), None, np.zeros(3), {0: np.zeros(3)})
    assert not ok.any() and not nn.any()
    for bad_nb, bad_ci in ((np.zeros((2, 4), np.int32), np.zeros(3)), (np.full((3, 4), -1, np.int32), np.zeros(2))):
        try:
            RSC.grid_normals(np.zeros((3, 3)), bad_nb, bad_ci, {0: np.zeros(3)})
        except ValueError:
            pass
        else:
            raise AssertionError("shape mismatch accepted")


# ---------------------------------------------------------------- C3 / C4 ellipse
def check_ellipse_axes(seed, ux, vy, tilt_steps) -> None:
    cam = CHASE
    z = 20.0
    x = (ux - cam.cx) / cam.fx * z
    y = -(vy - cam.cy) / cam.fy * z
    c = np.array([[x, y, z]])
    e1, rho, has = RSC.ellipse_axes(c, np.array([[0.0, 0.0, -1.0]]), float(cam.fx), float(cam.fx))
    assert has[0] and abs(rho[0] - 1.0) <= 1e-9, ("fronto-parallel disk not a circle", rho[0], ux, vy)
    # tilt about a random in-plane axis at the image centre: rho ~ |cos theta| and non-increasing
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(a), np.sin(a), 0.0])
    thetas = np.linspace(0.0, np.radians(89.0), tilt_steps)
    ns = []
    for th in thetas:
        k = axis
        v0 = np.array([0.0, 0.0, -1.0])
        ns.append(v0 * np.cos(th) + np.cross(k, v0) * np.sin(th) + k * (k @ v0) * (1 - np.cos(th)))
    cc = np.repeat(np.array([[0.0, 0.0, z]]), tilt_steps, 0)
    e1, rho, has = RSC.ellipse_axes(cc, np.array(ns), float(cam.fx), float(cam.fx))
    assert has.all() and np.all((rho > 0) & (rho <= 1.0)), rho
    assert np.allclose(np.linalg.norm(e1, axis=1), 1.0), "e1 not unit"
    assert np.all(np.diff(rho) <= 1e-12), ("rho not monotone in tilt", rho)
    assert np.allclose(rho, np.abs(np.cos(thetas)), atol=1e-9), ("rho != |cos theta| at the centre", rho, np.cos(thetas))
    _, _, h0 = RSC.ellipse_axes(cc[:1], np.zeros((1, 3)), 50.0, 50.0)
    assert not h0[0], "zero normal must give no ellipse"


def check_ellipse_keep(seed, r, ang, rho) -> None:
    offs = np.arange(-r, r + 1)
    dy, dx = (a.reshape(1, -1) for a in np.meshgrid(offs, offs, indexing="ij"))
    e1 = np.array([[np.cos(ang), np.sin(ang)]])
    k = RSC.ellipse_keep(dx, dy, np.array([r]), e1, np.array([rho]), np.array([True]))
    assert k.shape == dx.shape and k[0, (dx[0] == 0) & (dy[0] == 0)].all(), "centre dropped"
    if rho >= 1.0 - 1e-12:
        assert k.all(), "rho = 1 must keep the whole square"
    q = (dx * e1[:, 0:1] + dy * e1[:, 1:2])[k]
    assert np.abs(q).max() >= r - 1 - 1e-9, ("major extent below r - 1", r, ang, rho, float(np.abs(q).max()))
    kn = RSC.ellipse_keep(dx, dy, np.array([r]), e1, np.array([rho]), np.array([False]))
    assert kn.all(), "no ellipse must keep the square"


# ---------------------------------------------------------------- C5 / C6 renders
def check_render_c(seed, n, nan_frac, zero_frac) -> None:
    rng = np.random.default_rng(seed)
    pts, cols, foot, lab = cloud(rng, n, nan_frac)
    nr = rand_normals(rng, n, zero_frac)
    base = F.render_splats(pts, cols, foot, CHASE, labels=lab)
    e = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=nr, ellipse=True)
    e2 = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=nr, ellipse=True)
    assert same_render(e, e2), "C1 not deterministic"
    assert not (e.observed & ~base.observed).any(), "C1 drew a pixel the baseline did not"
    both = e.observed & base.observed
    assert np.all(e.depth_m[both] >= base.depth_m[both]), "C1 made a pixel nearer"
    assert e.point_count == base.point_count, "C1 removed a point"
    colset = {tuple(c) for c in cols.tolist()}
    assert all(tuple(c) in colset for c in e.rgb[e.observed].tolist()), "C1 invented a colour"
    assert np.isfinite(e.depth_m).all() and np.isfinite(e.height_m).all()
    # unchanged pixels: where C1 and the baseline drew the same depth, the drawn point is the same up to an exact depth tie
    fr = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=fronto(n), ellipse=True)
    assert same_render(fr, base), "fronto-parallel normals must leave the render unchanged"
    s = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=nr, c2prime=True)
    assert np.array_equal(s.observed, base.observed), "C2' changed coverage"
    assert np.isfinite(s.depth_m).all() and s.point_count == base.point_count
    s0 = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=np.zeros((n, 3)), c2prime=True)
    assert same_render(s0, base), "C2' without normals must be the baseline"
    es = RSC.render_splats_c(pts, cols, foot, CHASE, labels=lab, normals=nr, ellipse=True, c2prime=True)
    assert not (es.observed & ~base.observed).any() and np.isfinite(es.depth_m).all()


def check_c2prime_weights(seed) -> None:
    rng = np.random.default_rng(seed)
    zf = rng.uniform(0.1, 3000, 400)
    dz = rng.choice([0.0, 1e-6, 0.01, 0.05, 0.3, 5.0, 100.0], 400) * rng.uniform(0, 2, 400)
    src = rng.integers(0, 5, 400)
    win = np.where(dz == 0, rng.integers(0, 5, 400), 99)
    hn = rng.random(400) < 0.8
    wt = RSC.c2prime_weights(zf + dz, zf, src, win, hn)
    assert np.all(wt[(src != win) & ~hn] == 0.0), "#369 L5: a loser without a normal must weigh 0"
    wt = RSC.c2prime_weights(zf + dz, zf, src, win, np.ones(400, bool))
    assert np.all((wt >= 0) & (wt <= 1)) and np.isfinite(wt).all()
    assert np.all(wt[src == win] == 1.0), "winner weight must be 1"
    tie_loser = (dz == 0) & (src != win)
    assert np.all(wt[tie_loser] == 0.0), "#369: an exact-tie loser must weigh 0"
    tau = np.maximum(RSC.C2PRIME_TAU_ABS_M, RSC.C2PRIME_TAU_REL * zf)
    lose = src != win
    assert np.all(wt[lose & (dz > 0) & (dz <= tau)] == 1.0) and np.all(wt[lose & (dz >= 2 * tau)] == 0.0)
    # monotone: for one front depth, weight non-increasing in dz
    zf1 = float(zf[0])
    dzs = np.sort(rng.uniform(1e-9, 4 * max(0.05, 0.02 * zf1), 200))
    w1 = RSC.c2prime_weights(zf1 + dzs, np.full(200, zf1), np.zeros(200, int), np.ones(200, int), np.ones(200, bool))
    assert np.all(np.diff(w1) <= 1e-12), "C2' weight not monotone in depth"


def check_c2prime_pixel() -> None:
    """Hand case: 3 coincident fronto splats (same pixel, 1 px): front A at 10 m, B 0.1 m behind (inside tau = 0.2 m), C 0.3 m behind
    (weight (0.4 - 0.3) / 0.2 = 0.5) -> colour (A + B + 0.5 C) / 2.5; a 4th exact tie earlier than A weighs 0."""
    cam = CHASE
    R = cam.rotation_matrix()
    ray = R.T @ np.array([0.0, 0.0, 1.0])
    p0 = np.asarray(cam.pos, np.float64) + ray * 10.0
    pts = np.stack([p0 + ray * 0.3, p0, p0 + ray * 0.1, p0])  # C, tie-loser T (index 1), B, A (index 3 = later -> wins tie)
    cols = np.array([[200, 0, 0], [0, 0, 250], [0, 100, 0], [0, 0, 50]], np.uint8)
    foot = np.full(4, 1e-4)
    nrm = fronto(4)
    s = RSC.render_splats_c(pts, cols, foot, cam, normals=nrm, c2prime=True)
    v, u = int(np.floor(cam.cy)), int(np.floor(cam.cx))
    assert s.observed[v, u]
    tau = max(0.05, 0.02 * 10.0)
    wc = (2 * tau - 0.3) / tau
    exp = np.rint((cols[3].astype(float) + cols[2] + wc * cols[0]) / (2.0 + wc))
    assert np.array_equal(s.rgb[v, u], exp.astype(np.uint8)), (s.rgb[v, u], exp)
    b = F.render_splats(pts, cols, foot, cam)
    assert np.array_equal(b.rgb[v, u], cols[3]) and s.depth_m[v, u] == b.depth_m[v, u]
    e = RSC.render_splats_c(pts, cols, foot, cam, normals=nrm, ellipse=True)
    assert np.array_equal(e.rgb[v, u], cols[3]), "#369 tie under C1"


def check_grazing_trim() -> None:
    """A big splat of a ground point seen at a grazing angle loses rows above / below; a wall facing the camera keeps its square."""
    cam = CHASE
    R = cam.rotation_matrix()
    ray = R.T @ np.array([0.0, 0.0, 1.0])
    p = (np.asarray(cam.pos, np.float64) + ray * 15.0)[None, :]
    up = np.array([[0.0, 0.0, 1.0]])
    foot = np.array([2.5])
    b = F.render_splats(p, np.array([[9, 9, 9]], np.uint8), foot, cam)
    e = RSC.render_splats_c(p, np.array([[9, 9, 9]], np.uint8), foot, cam, normals=up, ellipse=True)
    nb, ne = int(b.observed.sum()), int(e.observed.sum())
    assert nb >= 25 and ne < nb, ("grazing ground splat not trimmed", nb, ne)
    rows_b = np.nonzero(b.observed.any(1))[0]
    cols_b, cols_e = np.nonzero(b.observed.any(0))[0], np.nonzero(e.observed.any(0))[0]
    assert np.array_equal(cols_b, cols_e), "C1 shortened the splat ALONG the ground"
    assert np.nonzero(e.observed.any(1))[0].size < rows_b.size, "C1 did not trim across the ground"


# ---------------------------------------------------------------- C7 render_far
def check_render_far_c(seed, n) -> None:
    rng = np.random.default_rng(seed)
    pts, cols, foot, lab = cloud(rng, n, 0.05)
    nb = np.where(rng.random((n, 4)) < 0.6, rng.integers(0, max(n, 1), (n, 4)), -1).astype(np.int32)
    nr = rand_normals(rng, n)
    for kw in ({}, {"neighbours": nb}):
        ref = RFD.render_far(pts, cols, foot, CHASE, labels=lab, **kw)
        for sc in ((nr, False, False), (np.zeros((n, 3)), True, False)):
            got = RFD.render_far(pts, cols, foot, CHASE, labels=lab, smear_c=sc, **kw)
            assert same_render(got, ref), ("render_far smear_c identity", sc[1:], sorted(kw))
        on = RFD.render_far(pts, cols, foot, CHASE, labels=lab, smear_c=(nr, True, True), **kw)
        assert np.isfinite(on.depth_m).all() and on.rgb.shape == ref.rgb.shape
        e = RFD.render_far(pts, cols, foot, CHASE, labels=lab, smear_c=(nr, True, False), **kw, sky_fill=False)
        r0 = RFD.render_far(pts, cols, foot, CHASE, labels=lab, **kw, sky_fill=False)
        if "neighbours" not in kw:
            assert not (e.observed & ~r0.observed).any(), "far C1 drew a pixel the far baseline did not"
    for sc in ((nr, True, False), (nr, False, True)):
        try:
            RFD.render_far(pts, cols, foot, CHASE, labels=lab, splat_px=4.0, smear_c=sc)
        except ValueError as e_:
            assert "splat_px" in str(e_)
        else:
            raise AssertionError("render_far accepted splat_px together with smear_c")
    try:
        RFD.render_far(pts, cols, foot, CHASE, smear_c=(np.zeros((n + 1, 3)), True, False))
    except ValueError:
        pass
    else:
        raise AssertionError("smear_c normals of the wrong length accepted")


# ---------------------------------------------------------------- C0 / C8 preview
def check_preview() -> None:
    if cv2 is None:
        skip_check("smear_c_preview", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TP
    tmp = Path(tempfile.mkdtemp(prefix="rvsmearc_"))
    try:
        cdir = TP.build_clip(tmp / "clip")
        clip = P.Clip(cdir)
        assert clip.smear_ellipse is False and clip.smear_softz is False, "C flags must default off"
        road = P.road_classes(clip.sem)
        no: list = []
        cl, _ = P.gather(clip, 3, "all", road, normal_out=no)
        nn, ok = no[0]
        assert nn.shape == (cl.pts.shape[0], 3) and ok.shape == (cl.pts.shape[0],) and np.isfinite(nn).all() and ok.any()
        cl0, _ = P.gather(clip, 3, "all", road)
        assert cl0.pts.tobytes() == cl.pts.tobytes(), "normal_out changed the cloud"
        try:
            P.gather(clip, 3, "all", road, budget=10, normal_out=[])
        except ValueError:
            pass
        else:
            raise AssertionError("normals on a thinned cloud must raise")
        chase = P.make_chase(160, 90)
        real = P.RSC.render_splats_c

        def boom(*a, **k):
            raise AssertionError("rv_smear_c called with the flags off")
        P.RSC.render_splats_c = boom
        try:
            for far in (False, True):
                P.render_tick(P.Clip(cdir, far_at_cap=far), 5, chase, None, "all", road, "green", 10.0, enh=None)
        finally:
            P.RSC.render_splats_c = real
        for far in (False, True):
            off = P.render_tick(P.Clip(cdir, far_at_cap=far), 5, chase, None, "all", road, "green", 10.0, enh=None)
            for el, sz in ((True, False), (False, True), (True, True)):
                c = P.Clip(cdir, far_at_cap=far)
                c.smear_ellipse, c.smear_softz = el, sz
                img, m = P.render_tick(c, 5, chase, None, "all", road, "green", 10.0, enh=None)
                assert img.shape == off[0].shape and img.dtype == np.uint8
                assert m["smear_c"]["ellipse"] is el and m["smear_c"]["c2prime"] is sz
        for argv in (["--far-at-cap", "--splat-px", "4", "--smear-ellipse"], ["--far-at-cap", "--splat-px", "4", "--smear-softz"]):
            o = tmp / "o.mp4"
            try:
                P.main(["--clip", str(cdir), "--out", str(o), "--start", "3", "--frames", "1"] + argv)
            except SystemExit:
                pass
            else:
                raise AssertionError(("CLI guard", argv))
            assert not o.exists()
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


_TIE_C: dict = {}


def tie_case_c(seed, frac, delta, el, sz, strict=True):
    """C8 / #369 L5 with C on: appended copies of camera points (exact tie / nearer / farther) through bev_densify_cloud; a camera
    pixel of the flag-on camera-only render may change only where the covering point is strictly nearer, and an exact depth tie keeps
    the camera colour. Returns (changed-not-nearer px, tie px with another colour)."""
    import rv_far_preview as P
    import test_rv_far_preview as TP
    if "clip" not in _TIE_C:
        tmp = Path(tempfile.mkdtemp(prefix="rvsmearc_tie_"))
        clip = P.Clip(TP.build_clip(tmp / "clip"))
        clip.bev_densify = True
        P.warm_memory(clip, P.make_enhance(clip, memory=False), 0, 7, "all", P.road_classes(clip.sem))
        _TIE_C.update(clip=clip, tmp=tmp)
    clip = _TIE_C["clip"]
    clip.smear_ellipse, clip.smear_softz = el, sz
    chase = P.make_chase(160, 90)
    real_bev = P.bev_densify_cloud
    cam_pos = np.asarray(chase.pos, np.float64)

    def forced(clip_, i, cl, nbr):
        out, stats, nb = real_bev(clip_, i, cl, nbr)
        n = cl.pts.shape[0]
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, max(1, int(n * frac)), replace=False))
        p = cl.pts[idx].astype(np.float64)
        if delta != 0.0:
            d = p - cam_pos
            p = p + delta * d / np.linalg.norm(d, axis=1, keepdims=True)
        fo = F.MergedCloud(np.concatenate([cl.pts, p]), np.concatenate([cl.cols, 255 - cl.cols[idx]]),
                           np.concatenate([out.foot[:n], cl.foot[idx]]), np.concatenate([cl.labels, cl.labels[idx]]),
                           np.concatenate([cl.cam_index, cl.cam_index[idx]]), cl.used_cams)
        nb2 = None if nb is None else np.concatenate([nb[:n], np.full((idx.size, nb.shape[1]), -1, nb.dtype)])
        return fo, stats, nb2
    got = {}
    real_c = P.RSC.render_splats_c

    def spy(*a, **k):
        r = real_c(*a, **k)
        got.setdefault("r", r)
        return r
    P.bev_densify_cloud, P.RSC.render_splats_c = forced, spy
    try:
        P.render_tick(clip, 7, chase, None, "all", P.road_classes(clip.sem), "green", 10.0, enh=None)
    finally:
        P.bev_densify_cloud, P.RSC.render_splats_c = real_bev, real_c
        clip.smear_ellipse, clip.smear_softz = False, False
    drawn = got["r"]
    no: list = []
    cl, _ = P.gather(clip, 7, "all", P.road_classes(clip.sem), normal_out=no)
    cam_only = real_c(cl.pts, cl.cols, cl.foot, chase, normals=no[0][0], ellipse=el, c2prime=sz)
    seen = cam_only.observed
    changed = seen & np.any(drawn.rgb != cam_only.rgb, axis=-1)
    bad_near = int((changed & ~(drawn.depth_m < cam_only.depth_m)).sum())
    tie = seen & (drawn.depth_m == cam_only.depth_m)
    bad_tie = int(np.any(drawn.rgb[tie] != cam_only.rgb[tie], axis=-1).sum())
    if strict:
        assert bad_near == 0, ("overdraw by a point not strictly nearer", el, sz, delta, bad_near)
        assert bad_tie == 0, ("equal-depth point took a camera pixel", el, sz, delta, bad_tie)
    return bad_near, bad_tie


# ---------------------------------------------------------------- independent references (mutation-proofing)
def ref_normals(pts, nbr, cam, centres, rel=0.2, eps=1e-9):
    """Loop reference for grid_normals, literal constants."""
    p = np.asarray(pts, np.float64)
    n = len(p)
    out, ok = np.zeros((n, 3)), np.zeros(n, bool)
    with np.errstate(all="ignore"):
        def rng_(i):
            c = centres.get(int(cam[i]))
            if c is None:
                return np.nan
            return float(np.linalg.norm(p[i] - np.asarray(c, np.float64)))

        rr = [rng_(i) for i in range(n)]
        for i in range(n):
            def pick(k):
                j = int(nbr[i, k])
                if not (0 <= j < n):
                    return i
                a, b = rr[i], rr[j]
                if not (np.isfinite(a) and np.isfinite(b)):
                    return i
                return i if abs(b - a) > rel * min(a, b) else j
            tu = p[pick(2)] - p[pick(3)]
            tv = p[pick(0)] - p[pick(1)]
            cr = np.cross(tu, tv)
            ln = float(np.linalg.norm(cr))
            if not (ln > eps * float(np.linalg.norm(tu)) * float(np.linalg.norm(tv))):
                continue
            nn = cr / ln
            c = np.asarray(centres[int(cam[i])], np.float64)
            if float(nn @ (c - p[i])) < 0:
                nn = -nn
            out[i], ok[i] = nn, True
    return out, ok


def check_normals_vs_ref(seed, h, w, kind, hole, n_cams, junk_nb) -> None:
    rng = np.random.default_rng(seed)
    i, j = np.mgrid[0:h, 0:w]
    if kind == "sphere":
        z = 20.0 - np.sqrt(np.maximum(150.0 - ((i - h / 2) ** 2 + (j - w / 2) ** 2) * 0.5, 0.0))
    elif kind == "steps":
        z = np.where((i + j) % 5 < 2, 10.0, rng.choice([10.5, 12.2, 30.0]))
    elif kind == "noise":
        z = rng.uniform(1.0, 60.0, (h, w))
    else:
        z = 5.0 + 0.3 * i + 0.7 * j
    z = z * (rng.random((h, w)) >= hole)
    d = np.where(z > 0, z, np.nan)
    nb = RFD.source_neighbours(SimpleNamespace(depth_m=d, stride=1, keep_mask=None))
    ii, jj = np.nonzero(np.isfinite(d))
    X = np.stack([(jj - w / 2) / 30.0 * d[ii, jj], (ii - h / 2) / 30.0 * d[ii, jj], d[ii, jj]], 1) + rng.normal(0, 5, 3)
    m = len(X)
    if junk_nb and m:
        sel = rng.random((m, 4)) < 0.2
        nb = np.where(sel, rng.choice([-2, -1, m, m + 7, 0, m - 1], (m, 4)), nb).astype(np.int64)
    cam = rng.integers(0, n_cams + 1, m)
    centres = {k: rng.normal(0, 3, 3) for k in range(n_cams)}  # cam n_cams has no centre
    if n_cams > 1:
        centres[1] = np.array([np.nan, 0.0, 0.0])
    got, gok = RSC.grid_normals(X, nb, cam, centres)
    ref, rok = ref_normals(X, nb, cam, centres)
    assert np.array_equal(gok, rok), ("normal ok mask != loop reference", kind, seed, int((gok != rok).sum()))
    assert np.allclose(got, ref, atol=1e-12, rtol=0), ("normal != loop reference", kind, seed)


def check_normals_boundaries() -> None:
    """Exact boundary cases with hand numbers: edge test |dr| > 0.2 min(r, rn) (strict), min not max, NORMAL_EPS = 1e-9."""
    def one(q, rr, cen=(0.0, 0.0, 0.0)):
        pts = np.array([[0.0, 0.0, 10.0], q, rr])
        nb = np.array([[2, -1, 1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]])
        return RSC.grid_normals(pts, nb, np.zeros(3, int), {0: np.array(cen)})
    nn, ok = one([0.0, 0.0, 12.0], [0.0, 1.0, 10.0])  # dr = 2.0 = 0.2 * 10 exactly -> same surface
    assert ok[0] and np.allclose(nn[0], [-1.0, 0.0, 0.0]) or np.allclose(nn[0], [1.0, 0.0, 0.0]), nn[0]
    assert ok[0], "dr == rel * min(r, rn) must be same-surface (strict >)"
    assert not one([0.0, 0.0, 12.2], [0.0, 1.0, 10.0])[1][0], "dr = 2.2 > 0.2 * min(10, 12.2) = 2.0 is a depth edge"
    assert not one([0.0, 0.0, 12.0000001], [0.0, 1.0, 10.0])[1][0], "just past the threshold is a depth edge"
    # degenerate tangents: tu = (1, 0, 0), tv = (1, d, 0) -> |tu x tv| / (|tu| |tv|) ~ d
    assert one([1.0, 0.0, 10.0], [1.0, 1.5e-9, 10.0])[1][0], "d = 1.5e-9 > 1e-9 must give a normal"
    assert not one([1.0, 0.0, 10.0], [1.0, 7e-10, 10.0])[1][0], "d = 7e-10 < 1e-9 is degenerate"
    assert not one([1.0, 0.0, 10.0], [1.0, 0.0, 10.0])[1][0], "collinear tangents are degenerate"
    # unequal tangent lengths: tu = (100, 0, 0), tv = (10, 10 d, 0) -> ratio d; the threshold is eps * |tu| * |tv|
    def far_one(d):
        pts = np.array([[0.0, 0.0, 1e4], [100.0, 0.0, 1e4], [10.0, 10.0 * d, 1e4]])
        nb = np.array([[2, -1, 1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]])
        return RSC.grid_normals(pts, nb, np.zeros(3, int), {0: np.zeros(3)})[1][0]
    assert far_one(1.5e-9) and not far_one(7e-10), "degeneracy threshold must scale with |tu| |tv|"
    # orientation with an off-origin centre: plane z = 10 seen from z = 30 -> normal (0, 0, +1)
    nn, ok = one([1.0, 0.0, 10.0], [0.0, 1.0, 10.0], cen=(0.0, 0.0, 30.0))
    assert ok[0] and np.allclose(nn[0], [0.0, 0.0, 1.0]), nn[0]
    nn, ok = one([1.0, 0.0, 10.0], [0.0, 1.0, 10.0], cen=(0.0, 0.0, -30.0))
    assert ok[0] and np.allclose(nn[0], [0.0, 0.0, -1.0]), nn[0]


def ref_axes(c, n, fx, fy, cx=0.0, cy=0.0):
    """Numeric reference: SVD of the finite-difference Jacobian of the perspective projection on the tangent plane."""
    def proj(q):
        return np.array([cx + fx * q[0] / q[2], cy - fy * q[1] / q[2]])
    _, _, vt = np.linalg.svd(np.asarray(n, np.float64).reshape(1, 3))
    t1, t2 = vt[1], vt[2]
    hh = 1e-5 * abs(c[2])
    P = np.stack([(proj(c + hh * t) - proj(c - hh * t)) / (2 * hh) for t in (t1, t2)], 1)
    u, s, _ = np.linalg.svd(P)
    return u[:, 0], s[1] / s[0]


def check_axes_vs_ref(seed, ux, vy, z, fxy, axis_mode, tilt) -> None:
    rng = np.random.default_rng(seed)
    fx, fy = fxy
    x, y = ux / fx * z, -vy / fy * z
    c = np.array([x, y, z])
    a = {"x": 0.0, "y": np.pi / 2}.get(axis_mode, rng.uniform(0, 2 * np.pi))
    k = np.array([np.cos(a), np.sin(a), 0.0])
    v0 = np.array([0.0, 0.0, -1.0])
    th = np.radians(tilt)
    n = v0 * np.cos(th) + np.cross(k, v0) * np.sin(th) + k * (k @ v0) * (1 - np.cos(th))
    e1, rho, has = RSC.ellipse_axes(c[None, :], n[None, :], fx, fy)
    e_ref, rho_ref = ref_axes(c, n, fx, fy)
    assert has[0] and abs(rho[0] - rho_ref) <= 1e-5, ("rho != numeric reference", rho[0], rho_ref, seed, ux, vy, z, fxy, tilt)
    assert abs(np.linalg.norm(e1[0]) - 1.0) < 1e-12
    if rho_ref < 0.999:
        assert abs(e1[0] @ e_ref) >= 1 - 1e-6, ("major axis != numeric reference", e1[0], e_ref, seed, tilt)


def check_axes_literal() -> None:
    # fronto at the principal point with fx != fy: s12 == 0 exactly; major along the larger focal length
    for fx, fy, e in ((60.0, 40.0, [1.0, 0.0]), (40.0, 60.0, [0.0, 1.0])):
        e1, rho, has = RSC.ellipse_axes(np.array([[0.0, 0.0, 10.0]]), np.array([[0.0, 0.0, -1.0]]), fx, fy)
        assert has[0] and np.allclose(np.abs(e1[0]), e) and abs(rho[0] - 40.0 / 60.0) < 1e-12, (fx, fy, e1, rho)
    for nrm in ([0.0, 0.0, 0.0], [0.0, 0.0, -0.3], [0.0, 0.5, 0.0]):  # contract: |n| <= 0.5 = no normal
        assert not RSC.ellipse_axes(np.array([[1.0, 2.0, 10.0]]), np.array([nrm]), 50.0, 50.0)[2][0], nrm
    e1, rho, has = RSC.ellipse_axes(np.empty((0, 3)), np.empty((0, 3)), 50.0, 50.0)
    assert e1.shape == (0, 2) and rho.shape == (0,) and has.shape == (0,)


def ref_keep(dx, dy, r, ang, rho):
    ra = 2 ** 0.5 * (r + 0.5)
    rb = max(rho * ra, 0.5)
    a1 = dx * np.cos(ang) + dy * np.sin(ang)
    a2 = -dx * np.sin(ang) + dy * np.cos(ang)
    return ((a1 / ra) ** 2 + (a2 / rb) ** 2 <= 1.0) | ((dx == 0) & (dy == 0))


def check_keep_vs_ref(r, ang, rho) -> None:
    offs = np.arange(-r, r + 1)
    dy, dx = (a.reshape(1, -1) for a in np.meshgrid(offs, offs, indexing="ij"))
    k = RSC.ellipse_keep(dx, dy, np.array([r]), np.array([[np.cos(ang), np.sin(ang)]]), np.array([rho]), np.array([True]))
    assert np.array_equal(k[0], ref_keep(dx[0], dy[0], r, ang, rho)), ("ellipse_keep != reference", r, ang, rho)


def check_keep_literal() -> None:
    # exactly on the ellipse (a2 / Rb == 1 in floats) is inside (prereg: q' E^-1 q <= 1)
    ra = 2 ** 0.5 * 3.5
    rho = 2.0 / ra
    for _ in range(64):
        if rho * ra == 2.0:
            break
        rho = np.nextafter(rho, 1.0 if rho * ra < 2.0 else 0.0)
    assert rho * ra == 2.0
    kk = RSC.ellipse_keep(np.array([[0]]), np.array([[2]]), np.array([3]), np.array([[1.0, 0.0]]), np.array([rho]), np.array([True]))
    assert kk[0, 0], "a pixel exactly on the ellipse must be kept"
    offs = np.arange(-3, 4)
    dy, dx = (a.reshape(1, -1) for a in np.meshgrid(offs, offs, indexing="ij"))
    one = np.array([True])
    # edge-on disk, horizontal major: exactly the centre row (7 px)
    k = RSC.ellipse_keep(dx, dy, np.array([3]), np.array([[1.0, 0.0]]), np.array([0.0]), one)
    assert int(k.sum()) == 7 and np.all(dy[k] == 0), "rho = 0 must keep exactly the major-axis row"
    # edge-on at 20 deg: (1, 0) lies 0.342 px off the axis -> kept with the 0.5 px minor floor
    a = np.radians(20.0)
    k = RSC.ellipse_keep(dx, dy, np.array([3]), np.array([[np.cos(a), np.sin(a)]]), np.array([0.0]), one)
    assert k[0][(dx[0] == 1) & (dy[0] == 0)].all() and not k[0][(dx[0] == 1) & (dy[0] == 1)].any()
    # vertical major, rho = 0: (+-1, 0) are off the axis by 1 px -> dropped
    k = RSC.ellipse_keep(dx, dy, np.array([3]), np.array([[0.0, 1.0]]), np.array([0.0]), one)
    assert int(k.sum()) == 7 and np.all(dx[k] == 0)
    # rho = 0.5, r = 4: Ra = 4.5 sqrt 2 = 6.36, Rb = 3.18 -> (4, 2): 0.40 + 0.40 kept; (4, 3): 0.40 + 0.89 dropped
    o4 = np.arange(-4, 5)
    dy4, dx4 = (a.reshape(1, -1) for a in np.meshgrid(o4, o4, indexing="ij"))
    k = RSC.ellipse_keep(dx4, dy4, np.array([4]), np.array([[1.0, 0.0]]), np.array([0.5]), one)
    assert not k[0][(dx4[0] == 4) & (dy4[0] == 3)].any() and k[0][(dx4[0] == 4) & (dy4[0] == 2)].all()


def ref_plane(c, n, uf, vf, dx, dy, cam):
    if np.linalg.norm(n) <= 0.5:
        return c[2]
    if dx == 0 and dy == 0:
        return c[2]
    d = np.array([(uf + dx - cam.cx) / cam.fx, -(vf + dy - cam.cy) / cam.fy, 1.0])
    with np.errstate(all="ignore"):
        t = np.float64(n @ c) / np.float64(n @ d)
    if not (np.isfinite(t) and t > 0):
        return 2.0 * c[2]
    return min(max(t, 0.5 * c[2]), 2.0 * c[2])


def check_plane_depth_vs_ref(seed) -> None:
    rng = np.random.default_rng(seed)
    m = 40
    c = np.stack([rng.uniform(-20, 20, m), rng.uniform(-10, 10, m), rng.uniform(0.5, 300, m)], 1)
    n = rng.normal(size=(m, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[::7] = 0.0
    n[3::11] *= 0.3
    n[5] = [0.0, 0.3, -0.4]  # |n| = 0.5 exactly (tilted, so a used normal would change the depth): no normal
    ray = c / np.linalg.norm(c, axis=1, keepdims=True)
    graze = rng.random(m) < 0.3  # normals almost perpendicular to the view ray
    pr = np.cross(ray[graze], rng.normal(size=(int(graze.sum()), 3)))
    pr = pr / np.linalg.norm(pr, axis=1, keepdims=True) + rng.choice([-0.03, 0.03], (int(graze.sum()), 1)) * ray[graze]
    n[graze] = pr / np.linalg.norm(pr, axis=1, keepdims=True)  # near-grazing, camera not exactly in the plane (no float sign ties)
    uf = CHASE.cx + CHASE.fx * c[:, 0] / c[:, 2]
    vf = CHASE.cy - CHASE.fy * c[:, 1] / c[:, 2]
    offs = np.arange(-4, 5)
    dy, dx = (a.reshape(1, -1).astype(np.float64) for a in np.meshgrid(offs, offs, indexing="ij"))
    c[6] = [0.0, 0.0, 10.0]  # camera exactly in the plane (n . c == 0): t == 0 -> not in front -> 2 zc
    n[6] = [1.0, 0.0, 0.0]
    uf = CHASE.cx + CHASE.fx * c[:, 0] / c[:, 2]
    vf = CHASE.cy - CHASE.fy * c[:, 1] / c[:, 2]
    got = RSC.plane_depth(c, n, uf, vf, dx, dy, CHASE)
    assert np.all(got[6][(dx[0] != 0)] == 20.0), got[6]
    for i in range(m):
        for k in range(dx.shape[1]):
            ref = ref_plane(c[i], n[i], uf[i], vf[i], dx[0, k], dy[0, k], CHASE)
            assert abs(got[i, k] - ref) <= 1e-9 * max(1.0, abs(ref)), ("plane depth != reference", seed, i, k, got[i, k], ref)


def check_c2prime_render_depth() -> None:
    """One tilted splat alone: every drawn pixel's depth is the reference plane depth at that pixel's offset."""
    cam = CHASE
    R = cam.rotation_matrix()
    for tilt, az in ((0.0, 0.0), (35.0, 90.0), (70.0, 90.0), (50.0, 0.0), (60.0, 30.0)):
        th, ph = np.radians(tilt), np.radians(az)
        n_cam = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
        c = np.array([0.7, -0.4, 12.0])
        p = np.asarray(cam.pos, np.float64) + R.T @ c
        s = RSC.render_splats_c(p[None, :], np.array([[1, 2, 3]], np.uint8), np.array([3.0]), cam, normals=(R.T @ n_cam)[None, :],
                                c2prime=True)
        uf, vf = cam.cx + cam.fx * c[0] / c[2], cam.cy - cam.fy * c[1] / c[2]
        u0, v0 = int(np.floor(uf)), int(np.floor(vf))
        ys, xs = np.nonzero(s.observed)
        assert ys.size >= 9
        for y_, x_ in zip(ys, xs):
            ref = ref_plane(c, n_cam, uf, vf, x_ - u0, y_ - v0, cam)
            assert abs(float(s.depth_m[y_, x_]) - ref) <= 1e-5 * ref, ("C2' pixel depth", tilt, az, y_ - v0, x_ - u0, s.depth_m[y_, x_], ref)


def check_c2prime_tau_literal() -> None:
    """At 1 m tau = max(0.05, 0.02) = 0.05 m: a candidate 0.075 m behind weighs (0.1 - 0.075) / 0.05 = 0.5; 0.1 m behind weighs 0."""
    w = RSC.c2prime_weights(np.array([1.075, 1.1, 1.04]), np.ones(3), np.array([0, 1, 2]), np.full(3, 9), np.ones(3, bool))
    assert np.allclose(w, [0.5, 0.0, 1.0]), w


def check_normals_filter() -> None:
    """render_splats_c contract: a normal row with any non-finite entry, or |n| <= 0.5, is no normal. Grazing in-image splats (that
    WOULD change with a usable normal) given such rows must render exactly like the baseline."""
    cam = CHASE
    R = cam.rotation_matrix()
    rng = np.random.default_rng(11)
    m = 60
    c = np.stack([rng.uniform(-3, 3, m), rng.uniform(-2, 2, m), rng.uniform(8, 20, m)], 1)
    pts = np.asarray(cam.pos, np.float64) + c @ R
    cols = rng.integers(0, 256, (m, 3), dtype=np.uint8)
    foot = np.full(m, 3.0)
    up = np.tile([[0.0, 0.0, 1.0]], (m, 1))
    base = F.render_splats(pts, cols, foot, cam)
    live = RSC.render_splats_c(pts, cols, foot, cam, normals=up * 0.9, ellipse=True, c2prime=True)
    assert not same_render(live, base), "fixture: a usable grazing normal must change the render"
    for bad in (up * 0.5, up * 0.3, up * 0.0, np.where(np.arange(3) == 0, np.nan, 0.97 * up), np.where(np.arange(3) == 1, np.inf, up)):
        for kw in ({"ellipse": True}, {"c2prime": True}, {"ellipse": True, "c2prime": True}):
            assert same_render(RSC.render_splats_c(pts, cols, foot, cam, normals=bad, **kw), base), ("unusable normal used", kw)


def check_identity_edges() -> None:
    """Fuzz the render borders: points just outside / on every image edge with big footprints, negative footprints, exact near / far
    depths, non-unit / NaN normals -> render_splats_c without usable normals == render_splats."""
    import dataclasses
    cam = CHASE
    R = cam.rotation_matrix()
    rows = []
    for u in (-0.5, -1e-9, 0.0, cam.width - 1e-9, float(cam.width), cam.width + 0.5, 40.3):
        for v in (-0.5, -1e-9, 0.0, cam.height - 1e-9, float(cam.height), cam.height + 0.5, 30.7):
            z = 15.0
            rows.append([(u - cam.cx) / cam.fx * z, -(v - cam.cy) / cam.fy * z, z])
    c = np.array(rows)
    pts = np.asarray(cam.pos, np.float64) + c @ R
    n = len(pts)
    rng = np.random.default_rng(5)
    foot = rng.choice([-3.0, -0.01, 0.0, 0.5, 4.0, 1e9], n)
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    bad_n = rng.normal(size=(n, 3))
    bad_n /= np.linalg.norm(bad_n, axis=1, keepdims=True)
    bad_n[0::3] *= 0.5  # exactly 0.5: none
    bad_n[1::3] *= 0.3
    bad_n[2::3, 0] = np.nan
    base = F.render_splats(pts, cols, foot, cam)
    for kw in ({}, {"normals": bad_n, "ellipse": True}, {"normals": bad_n, "c2prime": True}, {"normals": bad_n, "ellipse": True, "c2prime": True}):
        assert same_render(RSC.render_splats_c(pts, cols, foot, cam, **kw), base), ("edge identity", sorted(kw))
    zc = (pts - np.asarray(cam.pos)[None, :]) @ R.T
    for f in ("near_m", "far_m"):
        cam2 = dataclasses.replace(cam, **{f: float(zc[n // 2, 2])})
        b2 = F.render_splats(pts, cols, foot, cam2)
        assert same_render(RSC.render_splats_c(pts, cols, foot, cam2, normals=bad_n, ellipse=True), b2), f


def main() -> None:
    check_normals_contract()
    check_normals_edge()
    for s in range(6):
        check_identity(s, [0, 1, 7, 300, 2000, 50][s], [0.0, 0.1][s % 2], s % 3 == 0)
        check_normals_plane(s, [1, 2, 5, 9, 12, 3][s], [1, 7, 5, 3, 12, 9][s], [0, 30, 60, 80, 45, 10][s], 40.0 * s, 5.0 + s, [0, .2][s % 2])
        check_render_c(s, [0, 1, 7, 300, 2000, 50][s], [0.0, 0.1][s % 2], [0.0, 0.3, 1.0][s % 3])
        check_render_far_c(s, [1, 7, 300, 50, 2, 120][s])
        check_c2prime_weights(s)
        check_ellipse_keep(s, [0, 1, 2, 5, 8, 3][s], s * 0.7, [1.0, 0.0, 0.3, 0.05, 0.9, 1.0][s])
        for mode in ("same", "nan", "huge", "rand"):
            check_normals_fuzz(s, [1, 1, 2, 12, 30, 5][s], [1, 9, 1, 12, 30, 6][s], mode)
    check_ellipse_axes(0, CHASE.cx, CHASE.cy, 30)
    check_normals_boundaries()
    check_axes_literal()
    check_keep_literal()
    check_c2prime_tau_literal()
    check_c2prime_render_depth()
    check_identity_edges()
    check_normals_filter()
    for s in range(8):
        check_normals_vs_ref(s, [1, 2, 6, 12, 9, 4, 14, 7][s], [1, 9, 6, 12, 3, 4, 14, 7][s], ["plane", "sphere", "steps", "noise"][s % 4],
                             [0.0, 0.2][s % 2], [1, 2, 3][s % 3], s % 2 == 1)
        check_axes_vs_ref(s, [-200.0, 0.0, 30.0, 5.0, -40.0, 0.0, 300.0, 17.0][s], [0.0, 25.0, -60.0, 5.0, 0.0, 0.0, -300.0, 9.0][s],
                          [1.0, 20.0, 300.0, 5.0, 0.6, 50.0, 80.0, 10.0][s], [(50.0, 50.0), (60.0, 40.0), (40.0, 70.0)][s % 3],
                          ["x", "y", "r"][s % 3], [0.0, 30.0, 60.0, 85.0, 10.0, 45.0, 75.0, 89.0][s])
        check_keep_vs_ref([0, 1, 2, 3, 5, 8, 4, 6][s], s * 0.83, [0.0, 0.1, 0.33, 0.5, 0.7, 0.9, 1.0, 0.05][s])
        check_plane_depth_vs_ref(s)
    check_c2prime_pixel()
    check_grazing_trim()
    print("fixed C cases OK")
    check_preview()
    if cv2 is not None:
        for el, sz in ((True, False), (False, True), (True, True)):
            for delta in (0.0, -0.05, 0.01, 0.05, 0.5):
                tie_case_c(3, 0.25, delta, el, sz)
        print("depth tie (C on) OK")
    if given is None:
        skip_check("smear_c_hypothesis", "hypothesis not installed (dev-only dep)")
        return
    PS = settings(max_examples=50, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    seeds = st.integers(0, 2**31 - 1)

    @PS
    @given(seed=seeds, n=st.sampled_from([0, 1, 2, 9, 120, 600]), nan_frac=st.sampled_from([0.0, 0.05, 1.0]), f32=st.booleans())
    def p_identity(seed, n, nan_frac, f32):
        check_identity(seed, n, nan_frac, f32)

    @PS
    @given(seed=seeds, h=st.integers(1, 14), w=st.integers(1, 14), tilt=st.floats(0, 85), az=st.floats(0, 360),
           d0=st.floats(0.5, 500), hole=st.sampled_from([0.0, 0.1, 0.5, 0.9]))
    def p_normals(seed, h, w, tilt, az, d0, hole):
        check_normals_plane(seed, h, w, tilt, az, d0, hole)

    @PS
    @given(seed=seeds, h=st.integers(1, 16), w=st.integers(1, 16), mode=st.sampled_from(["same", "nan", "huge", "rand"]))
    def p_fuzz(seed, h, w, mode):
        check_normals_fuzz(seed, h, w, mode)

    @PS
    @given(seed=seeds, ux=st.floats(0, 95), vy=st.floats(0, 63), steps=st.integers(2, 40))
    def p_axes(seed, ux, vy, steps):
        check_ellipse_axes(seed, ux, vy, steps)

    @PS
    @given(seed=seeds, r=st.integers(0, 8), ang=st.floats(0, 2 * np.pi), rho=st.floats(0, 1))
    def p_keep(seed, r, ang, rho):
        check_ellipse_keep(seed, r, ang, rho)

    @PS
    @given(seed=seeds, n=st.sampled_from([0, 1, 3, 40, 400]), nan_frac=st.sampled_from([0.0, 0.1]), zero_frac=st.sampled_from([0.0, 0.5, 1.0]))
    def p_render(seed, n, nan_frac, zero_frac):
        check_render_c(seed, n, nan_frac, zero_frac)

    @PS
    @given(seed=seeds)
    def p_weights(seed):
        check_c2prime_weights(seed)

    @settings(max_examples=20, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(seed=seeds, n=st.sampled_from([1, 5, 60, 300]))
    def p_far(seed, n):
        check_render_far_c(seed, n)

    @settings(max_examples=12, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(seed=seeds, frac=st.floats(0.02, 0.6), delta=st.sampled_from([0.0, 0.0, -0.05, 0.01, 0.05, 0.5]),
           mode=st.sampled_from([(True, False), (False, True), (True, True)]))
    def p_tie(seed, frac, delta, mode):
        tie_case_c(seed, frac, delta, mode[0], mode[1])

    @PS
    @given(seed=seeds, h=st.integers(1, 14), w=st.integers(1, 14), kind=st.sampled_from(["plane", "sphere", "steps", "noise"]),
           hole=st.sampled_from([0.0, 0.1, 0.5]), n_cams=st.integers(1, 3), junk=st.booleans())
    def p_nref(seed, h, w, kind, hole, n_cams, junk):
        check_normals_vs_ref(seed, h, w, kind, hole, n_cams, junk)

    @PS
    @given(seed=seeds, ux=st.floats(-400, 400), vy=st.floats(-400, 400), z=st.floats(0.3, 2000), fxy=st.tuples(st.floats(5, 500), st.floats(5, 500)),
           axis_mode=st.sampled_from(["x", "y", "r"]), tilt=st.floats(0, 89))
    def p_aref(seed, ux, vy, z, fxy, axis_mode, tilt):
        check_axes_vs_ref(seed, ux, vy, z, fxy, axis_mode, tilt)

    @PS
    @given(r=st.integers(0, 8), ang=st.floats(0, 2 * np.pi), rho=st.floats(0, 1))
    def p_kref(r, ang, rho):
        check_keep_vs_ref(r, ang, rho)

    @PS
    @given(seed=seeds)
    def p_pref(seed):
        check_plane_depth_vs_ref(seed)

    for p in (p_identity, p_normals, p_fuzz, p_axes, p_keep, p_render, p_weights, p_far, p_nref, p_aref, p_kref, p_pref):
        p()
    if cv2 is not None:
        p_tie()
    print("hypothesis properties OK")


if __name__ == "__main__":
    main()


def test_rv_smear_c() -> None:
    main()
