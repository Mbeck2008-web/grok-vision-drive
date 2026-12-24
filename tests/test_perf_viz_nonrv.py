"""Equivalence + branch tests for the non-RV viz perf changes (gvd/perf-viz-nonrv).

Runs standalone without pytest (``python tests/test_perf_viz_nonrv.py``) and under
``pytest -W error``. Each optimized drawing function is compared byte-for-byte
(pixels, dtype, shape, and exception type) with a frozen copy of the
``origin/main`` implementation (embedded below as ``ref_*``).

Optimized (all restrict full-frame blends/copies to the box the shape can touch):
* ``stage._draw_filled_corridor``: blend + painted mask only inside the quad bbox.
* ``stage._draw_underglow``: the three disc blends only inside the disc bbox.
* ``stage._draw_edge_piece``: kerb blend only inside the quad bbox.
* ``scene_ribbon.paint_tapered_ribbon``: glow/core blends only inside the stroke bbox.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

cv2.setNumThreads(1)

from python.runtime.state_io import default_state  # noqa: E402
from python.viz import scene_ribbon, stage  # noqa: E402

time.perf_counter = lambda: 0.0  # freeze the "viz NN ms" text in the nerd panel


RIBBON_BGR = scene_ribbon.RIBBON_BGR

# ---------------------------------------------------------------- reference copies (origin/main 95254d6)
for _n, _v in vars(stage).items():
    globals().setdefault(_n, _v)
for _n, _v in vars(scene_ribbon).items():
    globals().setdefault(_n, _v)
def ref_draw_filled_corridor(
    img: np.ndarray,
    path: list[dict],
    conf: float,
    cam: Cam,
    *,
    half_w: float,
    intent: float,
    preview: bool,
    gain: float = 1.0,
    max_dist: float | None = None,
    mark_origin: bool = False,
    fill: tuple[int, int, int] | None = None,
    connect_origin: bool = True,
    flare: bool = True,
) -> None:
    if len(path) < 2 or half_w <= 0.0:
        return
    samples = _ribbon_centerline(path, connect_origin=connect_origin)
    if len(samples) < 2:
        return
    total = samples[-1][2]
    if max_dist is not None:
        samples = _cut_ribbon(samples, max_dist)
    if len(samples) < 2:
        return
    fade_from = total * (1.0 - CORRIDOR_FADE_FRAC)

    left, right, center, alphas, dists = [], [], [], [], []
    for i, (x, y, d) in enumerate(samples):
        if i + 1 < len(samples):
            nx, ny = samples[i + 1][0], samples[i + 1][1]
        else:
            nx, ny = samples[i - 1][0], samples[i - 1][1]
            nx, ny = x - (nx - x), y - (ny - y)
        tx, ty = nx - x, ny - y
        norm = math.hypot(tx, ty) + 1e-6
        local = ribbon_half_m(d, half_w) if flare else half_w
        ox, oy = (ty / norm) * local, (-tx / norm) * local
        if total <= 1e-3 or d <= fade_from:
            fade = 1.0
        else:
            fade = max(0.0, 1.0 - (d - fade_from) / max(1e-3, total - fade_from))
        cx, cy = cam.project(x, y, 0.03)
        lx, ly = cam.project(x - ox, y - oy, 0.03)
        rx, ry = cam.project(x + ox, y + oy, 0.03)
        if abs(rx - lx) < 1 and abs(ry - ly) < 1 and local > 0.05:
            half_px = local * cam.scale_at(y)
            lx, ly = int(round(cx - half_px)), cy
            rx, ry = int(round(cx + half_px)), cy
        left.append((lx, ly))
        right.append((rx, ry))
        center.append((cx, cy))
        alphas.append(fade)
        dists.append(d)

    nseg = len(left) - 1
    overlay = np.zeros_like(img)
    fill = CORRIDOR if fill is None else fill
    painted = False
    a_use = 0.0
    for i in range(nseg):
        # Arc length, not vertex index: the flare is sampled finer than the route.
        near = 1.0 - min(1.0, dists[i] / max(total, 1e-3))
        a = gain * intent * (0.38 + 0.50 * near) * max(0.25, conf) * (0.55 * alphas[i] + 0.45 * alphas[i + 1])
        if a < 0.02:
            continue
        quad = np.array([left[i], left[i + 1], right[i + 1], right[i]], dtype=np.int32)
        cv2.fillPoly(overlay, [quad], fill)
        painted = True
        a_use = max(a_use, min(0.62, a))
    if painted and a_use > 0.0:
        blended = img.copy()
        cv2.addWeighted(overlay, a_use, img, 1.0 - a_use, 0, blended)
        # Overlay is otherwise black; only replace painted pixels so the
        # rest of the frame is not faded toward zero.
        painted_px = np.any(overlay != 0, axis=2)
        img[painted_px] = blended[painted_px]

    for i in range(nseg):
        edge = _mix(ICE_HI, 0.8 * alphas[i])
        _stroke_poly(img, [left[i], left[i + 1]], edge, 2, dashed=preview, dash=5, gap=4)
        _stroke_poly(img, [right[i], right[i + 1]], edge, 2, dashed=preview, dash=5, gap=4)
    if mark_origin and dists[0] <= 0.02:
        sc = cam.scale_at(samples[0][1])
        rad = max(2, min(4, int(round(0.08 * sc))))
        cv2.circle(img, center[0], rad, CORRIDOR, -1, cv2.LINE_AA)
        cv2.circle(img, center[0], rad, ICE_HI, 1, cv2.LINE_AA)


def ref_draw_underglow(img: np.ndarray, engaged: bool, cam: Cam) -> None:
    if not engaged:
        return
    ex, ey = cam.project(0.0, 0.2, 0.02)
    overlay = img.copy()
    for r, a in ((42, 0.22), (26, 0.32), (14, 0.42)):
        layer = img.copy()
        cv2.circle(layer, (ex, ey + 2), r, ICE, -1, cv2.LINE_AA)
        cv2.addWeighted(layer, a, overlay, 1 - a, 0, overlay)
    img[:] = overlay


def ref_draw_edge_piece(
    img: np.ndarray, cam: Cam, pts: list[dict[str, float]], *, solid: bool, alpha: float,
) -> None:
    if len(pts) < 2 or alpha <= 0.02:
        return
    base = _proj_poly(cam, pts, 0.0)
    top = _proj_poly(cam, pts, 0.13)
    quad = np.array(base + list(reversed(top)), dtype=np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [quad], KERB)
    w = (0.22 if solid else 0.14) * alpha
    cv2.addWeighted(overlay, w, img, 1.0 - w, 0, img)
    _stroke_poly(
        img, top, _mix(KERB, (0.85 if solid else 0.62) * alpha, (22, 20, 18)), 2,
        dashed=not solid, dash=6, gap=5,
    )


def ref_paint_tapered_ribbon(
    img: Any,
    points: list[dict[str, float]],
    project: Callable[[float, float], tuple[int, int] | None],
    color: tuple[int, int, int] = RIBBON_BGR,
    gain: float = 1.0,
) -> None:
    """Anti-aliased centerline. Width tapers with forward distance. One glow blend.

    ``project`` is the existing camera map. This function does not move the math.
    A gap in ``points`` is already a break in y; a rejected projection breaks the stroke.
    ``gain`` scales display opacity only (1.0 = full, ~0.40 = low-confidence dim).
    """
    if img is None or len(points) < 2:
        return
    import cv2
    import numpy as np

    runs: list[list[tuple[int, int, float]]] = []
    cur: list[tuple[int, int, float]] = []
    for p in points:
        uv = project(float(p["x"]), float(p["y"]))
        if uv is None:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            continue
        cur.append((int(uv[0]), int(uv[1]), float(p["y"])))
    if len(cur) >= 2:
        runs.append(cur)
    if not runs:
        return
    glow = np.zeros_like(img)

    def _width(y_m: float, core: bool) -> int:
        t = min(1.0, max(0.0, (float(y_m) - 5.0) / 25.0))
        px = 7.0 - 5.0 * t
        if not core:
            px += 6.0
        return max(1, int(round(px)))

    try:
        g = max(0.0, min(1.0, float(gain)))
    except (TypeError, ValueError):
        g = 1.0
    for run in runs:
        for a, b in zip(run, run[1:]):
            y_m = 0.5 * (a[2] + b[2])
            cv2.line(glow, (a[0], a[1]), (b[0], b[1]), color, _width(y_m, False), cv2.LINE_AA)
    blended = img.copy()
    glow_a = 0.35 * g
    cv2.addWeighted(glow, glow_a, img, 1.0 - glow_a, 0, blended)
    painted = np.any(glow != 0, axis=2)
    img[painted] = blended[painted]
    if g >= 0.999:
        for run in runs:
            for a, b in zip(run, run[1:]):
                y_m = 0.5 * (a[2] + b[2])
                cv2.line(img, (a[0], a[1]), (b[0], b[1]), color, _width(y_m, True), cv2.LINE_AA)
        return
    core = np.zeros_like(img)
    for run in runs:
        for a, b in zip(run, run[1:]):
            y_m = 0.5 * (a[2] + b[2])
            cv2.line(core, (a[0], a[1]), (b[0], b[1]), color, _width(y_m, True), cv2.LINE_AA)
    blended_core = img.copy()
    cv2.addWeighted(core, g, img, 1.0 - g, 0, blended_core)
    painted_core = np.any(core != 0, axis=2)
    img[painted_core] = blended_core[painted_core]



# ---------------------------------------------------------------- helpers
def _same(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.tobytes() == b.tobytes(), "pixel bytes differ"


def _outcome(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except Exception as exc:  # noqa: BLE001
        return ("raise", type(exc).__name__)
    return ("ok",)


def _img(h, w, seed=0, dtype=np.uint8, ch=3):
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(0, 255, (h, w, ch), dtype=dtype)
    return rng.random((h, w, ch)).astype(dtype)


def _path(curve=0.3, n=61, x0=0.0, y0=0.0):
    return [{"x": x0 + curve * float(np.sin(i / 7.0)), "y": y0 + float(i), "z": 0.0} for i in range(n)]


CAM_CASES = [
    dict(top_down=False),
    dict(top_down=True),
    dict(top_down=False, width=640, height=400),
    dict(top_down=True, width=1920, height=1080),
]


# ---------------------------------------------------------------- corridor
def test_corridor_matches_reference():
    n = 0
    for ci, ck in enumerate(CAM_CASES):
        cam = stage.Cam(**ck)
        h, w = cam.height, cam.width
        paths = [_path(), _path(curve=2.5), _path(n=2), _path(y0=30.0, n=20), _path(x0=400.0), _path(x0=-900.0)]
        for pi, path in enumerate(paths):
            for kw in (
                dict(half_w=1.0, intent=1.0, preview=False),
                dict(half_w=1.6, intent=0.5, preview=True, gain=0.4),
                dict(half_w=0.9, intent=1.0, preview=False, max_dist=12.0, mark_origin=True),
                dict(half_w=0.9, intent=1.0, preview=False, fill=stage.PATH_BLUE, connect_origin=False, flare=False),
                dict(half_w=1.0, intent=1.0, preview=False, fill=(0, 0, 0)),
                dict(half_w=0.0, intent=1.0, preview=False),
            ):
                a, b = _img(h, w, ci * 10 + pi), _img(h, w, ci * 10 + pi)
                ref_draw_filled_corridor(a, path, 0.8, cam, **kw)
                stage._draw_filled_corridor(b, path, 0.8, cam, **kw)
                _same(a, b)
                n += 1
    assert n == len(CAM_CASES) * 6 * 6


def test_corridor_non_uint8_and_layouts_fall_back():
    cam = stage.Cam()
    path = _path()
    for dtype in (np.float32, np.uint16, np.int16):
        a = _img(800, 1280, 3, dtype=dtype)
        b = a.copy()
        ra = _outcome(ref_draw_filled_corridor, a, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
        rb = _outcome(stage._draw_filled_corridor, b, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
        assert ra == rb, (dtype, ra, rb)
        if ra == ("ok",):
            _same(a, b)
    # 4-channel and non-contiguous (Fortran) uint8 frames keep the full-frame path.
    for mk in (lambda: _img(800, 1280, 4, ch=4), lambda: np.asfortranarray(_img(800, 1280, 5))):
        a = mk()
        b = a.copy(order="K")
        ra = _outcome(ref_draw_filled_corridor, a, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
        rb = _outcome(stage._draw_filled_corridor, b, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
        assert ra == rb, (ra, rb)
        if ra == ("ok",):
            _same(a, b)
    # A view into a larger frame (non-contiguous rows).
    big_a, big_b = _img(900, 1400, 6), _img(900, 1400, 6)
    a, b = big_a[50:850, 60:1340], big_b[50:850, 60:1340]
    ref_draw_filled_corridor(a, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
    stage._draw_filled_corridor(b, path, 0.8, cam, half_w=1.0, intent=1.0, preview=False)
    _same(big_a, big_b)


def test_painted_roi_branches():
    img = np.zeros((100, 200, 3), np.uint8)
    ov = np.zeros_like(img)
    roi = stage._painted_roi(img, ov, [(50, 40), (70, 60)])
    assert roi == (slice(39, 62), slice(49, 72)), roi
    # Clipped to the frame on every side.
    assert stage._painted_roi(img, ov, [(-30, -30), (10, 10)]) == (slice(0, 12), slice(0, 12))
    assert stage._painted_roi(img, ov, [(190, 90), (260, 140)]) == (slice(89, 100), slice(189, 200))
    # Fully off-frame -> None (caller keeps the full-frame path).
    assert stage._painted_roi(img, ov, [(-50, 10), (-20, 30)]) is None
    assert stage._painted_roi(img, ov, [(10, 300), (20, 400)]) is None
    assert stage._painted_roi(img, ov, [(500, 10), (600, 20)]) is None
    assert stage._painted_roi(img, ov, [(10, -80), (20, -40)]) is None
    # Empty point list -> None.
    assert stage._painted_roi(img, ov, []) is None
    # Non uint8 / non 3-channel / mismatched overlay -> None.
    assert stage._painted_roi(img.astype(np.float32), ov, [(1, 1)]) is None
    assert stage._painted_roi(img, ov.astype(np.float32), [(1, 1)]) is None
    i4 = np.zeros((10, 10, 4), np.uint8)
    assert stage._painted_roi(i4, i4.copy(), [(1, 1)]) is None
    assert stage._painted_roi(img, np.zeros((50, 50, 3), np.uint8), [(1, 1)]) is None
    assert stage._painted_roi(img[:, :, 0], ov[:, :, 0], [(1, 1)]) is None
    # int32 wrap is applied exactly as the drawing calls apply it.
    # Python ints outside int32 raise OverflowError, exactly as np.array(pts, np.int32) does in the draw call.
    for bad in (2**32 + 20, -(2**31) - 1, 2**31):
        try:
            stage._painted_roi(img, ov, [(bad, 5), (30, 9)])
        except OverflowError:
            pass
        else:
            raise AssertionError("expected OverflowError for %r" % bad)
        try:
            np.array([(bad, 5)], dtype=np.int32)
        except OverflowError:
            pass
        else:
            raise AssertionError("np.array no longer raises for %r" % bad)


# ---------------------------------------------------------------- underglow
class _FixedCam:
    def __init__(self, pt):
        self.pt = pt

    def project(self, x, y, z=0.0):
        return self.pt


def test_underglow_matches_reference():
    spots = [(640, 700), (0, 0), (1279, 799), (-30, 700), (1300, 700), (640, -40), (640, 840),
             (-44, 760), (640, 500), (20, 30), (10**6, 10), (-(10**6), 10), (2**31 - 1, 5), (-(2**31), 5)]
    for si, pt in enumerate(spots):
        for engaged in (True, False):
            a, b = _img(800, 1280, si), _img(800, 1280, si)
            ra = _outcome(ref_draw_underglow, a, engaged, _FixedCam(pt))
            rb = _outcome(stage._draw_underglow, b, engaged, _FixedCam(pt))
            assert ra == rb, (pt, engaged, ra, rb)
            if ra == ("ok",):
                _same(a, b)
    for ck in CAM_CASES:
        cam = stage.Cam(**ck)
        a, b = _img(cam.height, cam.width, 9), _img(cam.height, cam.width, 9)
        ref_draw_underglow(a, True, cam)
        stage._draw_underglow(b, True, cam)
        _same(a, b)


def test_underglow_non_uint8_and_views():
    cam = stage.Cam()
    for dtype in (np.float32, np.uint16):
        a, b = _img(800, 1280, 2, dtype=dtype), _img(800, 1280, 2, dtype=dtype)
        ra = _outcome(ref_draw_underglow, a, True, cam)
        rb = _outcome(stage._draw_underglow, b, True, cam)
        assert ra == rb
        if ra == ("ok",):
            _same(a, b)
    a, b = _img(800, 1280, 2, ch=4), _img(800, 1280, 2, ch=4)
    ra = _outcome(ref_draw_underglow, a, True, cam)
    rb = _outcome(stage._draw_underglow, b, True, cam)
    assert ra == rb
    if ra == ("ok",):
        _same(a, b)
    big_a, big_b = _img(900, 1400, 8), _img(900, 1400, 8)
    ref_draw_underglow(big_a[50:850, 60:1340], True, cam)
    stage._draw_underglow(big_b[50:850, 60:1340], True, cam)
    _same(big_a, big_b)
    fa, fb = np.asfortranarray(_img(800, 1280, 3)), np.asfortranarray(_img(800, 1280, 3))
    ref_draw_underglow(fa, True, cam)
    stage._draw_underglow(fb, True, cam)
    _same(fa, fb)


# ---------------------------------------------------------------- edges
def test_edge_piece_matches_reference():
    for ci, ck in enumerate(CAM_CASES):
        cam = stage.Cam(**ck)
        lines = [
            [{"x": -4.0, "y": float(y)} for y in range(0, 60)],
            [{"x": 4.2, "y": float(y)} for y in range(0, 60)],
            [{"x": -4.0 + 0.05 * y, "y": float(y)} for y in range(20, 60)],
            [{"x": 300.0, "y": float(y)} for y in range(0, 60)],
            [{"x": -300.0, "y": float(y)} for y in range(0, 5)],
            [{"x": 1.0, "y": 3.0}],
        ]
        for li, pts in enumerate(lines):
            for solid in (True, False):
                for alpha in (1.0, 0.3, 0.02, 0.0):
                    a = _img(cam.height, cam.width, ci + li)
                    b = a.copy()
                    ref_draw_edge_piece(a, cam, pts, solid=solid, alpha=alpha)
                    stage._draw_edge_piece(b, cam, pts, solid=solid, alpha=alpha)
                    _same(a, b)
        a = _img(cam.height, cam.width, 1, dtype=np.float32)
        b = a.copy()
        ra = _outcome(ref_draw_edge_piece, a, cam, lines[0], solid=True, alpha=1.0)
        rb = _outcome(stage._draw_edge_piece, b, cam, lines[0], solid=True, alpha=1.0)
        assert ra == rb
        if ra == ("ok",):
            _same(a, b)


# ---------------------------------------------------------------- scene ribbon
def _proj_for(w, h, scale=8.0, dx=0.0):
    def proj(x, y):
        if not np.isfinite(x) or not np.isfinite(y):
            return None
        return (int(w / 2 + x * 20 + dx), int(h - 40 - y * scale))
    return proj


def test_ribbon_matches_reference():
    sizes = [(800, 1280), (240, 320), (1080, 1920), (60, 90)]
    for si, (h, w) in enumerate(sizes):
        proj = _proj_for(w, h)
        polys = [
            [{"x": 0.1, "y": float(y)} for y in np.linspace(2, 30, 57)],
            [{"x": 0.3 * float(np.sin(y / 3)), "y": float(y)} for y in np.linspace(-10, 45, 40)],
            [{"x": 0.0, "y": 5.0}, {"x": 0.2, "y": 6.0}],
            [{"x": 0.0, "y": 5.0}],
            [],
            [{"x": 0.0, "y": float(y)} for y in (3, 4, 5)] + [{"x": float("nan"), "y": 6.0}]
            + [{"x": 0.5, "y": float(y)} for y in (8, 9, 10, 11)],
            [{"x": 60.0, "y": float(y)} for y in np.linspace(2, 30, 20)],
            [{"x": -60.0, "y": float(y)} for y in np.linspace(2, 30, 20)],
            [{"x": 0.0, "y": float(y)} for y in np.linspace(60, 120, 20)],
            [{"x": 0.0, "y": float(y)} for y in np.linspace(-80, -40, 20)],
        ]
        for pi, pts in enumerate(polys):
            for gain in (1.0, 0.4, 0.0, 0.9985, 1.5, -1.0, "bad", float("nan")):
                a = _img(h, w, si * 7 + pi)
                b = a.copy()
                ra = _outcome(ref_paint_tapered_ribbon, a, pts, proj, gain=gain)
                rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, pts, proj, gain=gain)
                assert ra == rb, (h, w, pi, gain, ra, rb)
                if ra == ("ok",):
                    _same(a, b)


def test_ribbon_fallback_dtypes_and_roi_branches():
    proj = _proj_for(1280, 800)
    pts = [{"x": 0.1, "y": float(y)} for y in np.linspace(2, 30, 40)]
    for dtype in (np.float32, np.uint16):
        a, b = _img(800, 1280, 1, dtype=dtype), _img(800, 1280, 1, dtype=dtype)
        ra = _outcome(ref_paint_tapered_ribbon, a, pts, proj, gain=0.4)
        rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, pts, proj, gain=0.4)
        assert ra == rb
        if ra == ("ok",):
            _same(a, b)
    a, b = _img(800, 1280, 1, ch=4), _img(800, 1280, 1, ch=4)
    ra = _outcome(ref_paint_tapered_ribbon, a, pts, proj, gain=0.4)
    rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, pts, proj, gain=0.4)
    assert ra == rb
    if ra == ("ok",):
        _same(a, b)
    img = np.zeros((100, 200, 3), np.uint8)
    glow = np.zeros_like(img)
    assert scene_ribbon._ribbon_roi(img, glow, [[(50, 40, 1.0), (70, 60, 2.0)]]) == (slice(24, 77), slice(34, 87))
    assert scene_ribbon._ribbon_roi(img, glow, [[(0, 0, 1.0), (5, 5, 2.0)]]) == (slice(0, 22), slice(0, 22))
    assert scene_ribbon._ribbon_roi(img, glow, [[(-100, 10, 1.0), (-50, 30, 2.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(10, 300, 1.0), (20, 400, 2.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(300, 10, 1.0), (400, 20, 2.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(10, -100, 1.0), (20, -50, 2.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[]]) is None
    assert scene_ribbon._ribbon_roi(img.astype(np.float32), glow, [[(1, 1, 0.0), (2, 2, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow.astype(np.float32), [[(1, 1, 0.0), (2, 2, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(None, glow, [[(1, 1, 0.0), (2, 2, 0.0)]]) is None
    i4 = np.zeros((10, 10, 4), np.uint8)
    assert scene_ribbon._ribbon_roi(i4, i4.copy(), [[(1, 1, 0.0), (2, 2, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, np.zeros((5, 5, 3), np.uint8), [[(1, 1, 0.0), (2, 2, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img[:, :, 0], glow[:, :, 0], [[(1, 1, 0.0), (2, 2, 0.0)]]) is None


# ---------------------------------------------------------------- whole stage
def _state(seed, engaged, ckpt):
    st = default_state(
        engaged=engaged, path_conf=0.9, path_width=2.0,
        tracks=[{"id": 1, "class": "vehicle", "x": -0.4, "y": 16, "speed_mps": 12, "yaw": 1.55, "yaw_rate": 0.0},
                {"id": 2, "class": "vehicle", "x": 3.0, "y": 25, "speed_mps": 8, "yaw": 1.6, "yaw_rate": 0.05}],
    )
    st["ego"] = {"speed_mps": 14.0}
    st["path_ego"] = _path(curve=0.12 * (seed + 1))
    st["lanes_bev"] = [[{"x": -1.8, "y": float(y)} for y in range(0, 60)],
                       [{"x": 1.8, "y": float(y)} for y in range(0, 60)]]
    st["edges"] = [[{"x": -4.0, "y": float(y)} for y in range(0, 60)],
                   [{"x": 4.2, "y": float(y)} for y in range(0, 60)]]
    if ckpt:
        st["scene_ckpt"] = {"confidence": ckpt, "centers": [{"x": 0.1, "y": float(y)} for y in range(3, 45)]}
    return st


def test_render_stage_matches_reference_functions():
    """render_stage with the origin/main drawing functions swapped in gives identical frames."""
    rng = np.random.default_rng(0)
    cams = {c: rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            for c in ["main", "narrow", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear"]}
    orig = (stage._draw_filled_corridor, stage._draw_underglow, stage._draw_edge_piece)
    n = 0
    for seed in range(3):
        for engaged in (True, False):
            for ckpt in (None, 0.8, 0.2):
                for tab in ("live", "cams"):
                    for td in (False, True):
                        outs = []
                        for use_ref in (True, False):
                            if use_ref:
                                stage._draw_filled_corridor = ref_draw_filled_corridor
                                stage._draw_underglow = ref_draw_underglow
                                stage._draw_edge_piece = ref_draw_edge_piece
                            else:
                                stage._draw_filled_corridor, stage._draw_underglow, stage._draw_edge_piece = orig
                            try:
                                ui = stage.VizUI()
                                ui.nerd_tab = tab
                                ui.top_down = td
                                if seed == 0:
                                    ui.layers = set(range(1, 10))
                                outs.append(stage.render_stage(_state(seed, engaged, ckpt), ui=ui, cam_frames=cams))
                            finally:
                                stage._draw_filled_corridor, stage._draw_underglow, stage._draw_edge_piece = orig
                        _same(outs[0], outs[1])
                        n += 1
    assert n == 3 * 2 * 3 * 2 * 2


def test_public_names_kept():
    for name in ("render_stage", "Cam", "VizUI"):
        assert hasattr(stage, name)
    assert hasattr(scene_ribbon, "paint_tapered_ribbon")
    assert scene_ribbon.cone_widths if hasattr(scene_ribbon, "cone_widths") else True



def test_painted_roi_degenerate_and_mismatched_inputs():
    img = np.zeros((100, 200, 3), np.uint8)
    ov = np.zeros_like(img)
    # Box exactly zero wide / zero tall after clipping (x1 == x0 or y1 == y0) -> None.
    assert stage._painted_roi(img, ov, [(-2, 10), (-2, 30)]) is None
    assert stage._painted_roi(img, ov, [(10, -2), (30, -2)]) is None
    assert stage._painted_roi(img, ov, [(202, 10), (240, 30)]) is None
    assert stage._painted_roi(img, ov, [(10, 102), (30, 140)]) is None
    # One pixel inside the frame is still a valid box.
    assert stage._painted_roi(img, ov, [(-1, 10), (-1, 30)]) == (slice(9, 32), slice(0, 1))
    # Mismatched rank: 2-D image with 3-D overlay (and vice versa) -> None, no IndexError.
    assert stage._painted_roi(img[:, :, 0], ov, [(1, 1), (5, 5)]) is None
    assert stage._painted_roi(img, ov[:, :, 0], [(1, 1), (5, 5)]) is None
    glow = np.zeros_like(img)
    runs = [[(1, 1, 0.0), (5, 5, 1.0)]]
    assert scene_ribbon._ribbon_roi(img[:, :, 0], glow, runs) is None
    assert scene_ribbon._ribbon_roi(img, glow[:, :, 0], runs) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(-18, 10, 0.0), (-18, 30, 0.0)]]) is None


def test_edge_piece_roi_uses_base_and_top():
    """Top edge (z=0.13) projects above the ground edge; the ROI must include both."""
    for td in (False, True):
        cam = stage.Cam(top_down=td)
        for pts in (
            [{"x": -4.0, "y": float(y)} for y in range(0, 60)],
            [{"x": 4.2, "y": float(y)} for y in range(0, 60)],
            [{"x": -3.0 + 0.1 * y, "y": float(y)} for y in range(2, 40)],
            # Near segments: the raised top edge projects above the ground edge by more than the 1 px margin.
            [{"x": -4.0, "y": float(y)} for y in range(0, 15)],
            [{"x": 4.2, "y": float(y)} for y in range(0, 15)],
            [{"x": -6.0, "y": float(y)} for y in range(0, 15)],
            [{"x": 6.5, "y": float(y)} for y in range(0, 60)],
        ):
            base = stage._proj_poly(cam, pts, 0.0)
            top = stage._proj_poly(cam, pts, 0.13)
            a = _img(cam.height, cam.width, 11)
            b = a.copy()
            ref_draw_edge_piece(a, cam, pts, solid=False, alpha=1.0)
            stage._draw_edge_piece(b, cam, pts, solid=False, alpha=1.0)
            _same(a, b)
            # The drawn kerb differs from the input somewhere, so the comparison is meaningful.
            assert a.tobytes() != _img(cam.height, cam.width, 11).tobytes()
            roi = stage._painted_roi(b, b.copy(), base + top)
            if roi is not None:
                ys, xs = np.nonzero(np.any(a != _img(cam.height, cam.width, 11), axis=2))
                # every changed pixel (fill + stroke) lies within roi expanded by the 2 px stroke
                assert ys.min() >= roi[0].start - 3 and ys.max() < roi[0].stop + 3
                assert xs.min() >= roi[1].start - 3 and xs.max() < roi[1].stop + 3


def test_underglow_zero_width_box_falls_back():
    # Disc centred so far right that ex - m == w: the clipped box is zero pixels wide.
    for w in (1280, 300):
        pt = (w + 44, 400)
        a, b = _img(800, w, 5), _img(800, w, 5)
        ra = _outcome(ref_draw_underglow, a, True, _FixedCam(pt))
        rb = _outcome(stage._draw_underglow, b, True, _FixedCam(pt))
        assert ra == rb == ("ok",), (ra, rb)
        _same(a, b)
        # And zero pixels tall: ey + 2 - m == h.
        pt = (w // 2, 800 + 44 - 2)
        a, b = _img(800, w, 6), _img(800, w, 6)
        ra = _outcome(ref_draw_underglow, a, True, _FixedCam(pt))
        rb = _outcome(stage._draw_underglow, b, True, _FixedCam(pt))
        assert ra == rb == ("ok",), (ra, rb)
        _same(a, b)


def test_ribbon_roi_int32_cast_matches_cv2():
    img = np.zeros((100, 200, 3), np.uint8)
    glow = np.zeros_like(img)
    for bad in (2**31, 2**32 + 20, -(2**31) - 1):
        runs = [[(bad, 5, 0.0), (30, 9, 1.0)]]
        try:
            scene_ribbon._ribbon_roi(img, glow, runs)
        except OverflowError:
            pass
        else:
            raise AssertionError("expected OverflowError for %r" % bad)
    # In-range coordinates give the padded box.
    assert scene_ribbon._ribbon_roi(img, glow, [[(50, 40, 0.0), (70, 60, 1.0)]]) == (slice(24, 77), slice(34, 87))

def test_edge_piece_nonfinite_and_huge_alpha_matches_reference():
    """Outside the quad the full-frame blend is img blended with itself; that is not a no-op
    for NaN / inf / huge alpha, so those must take the full-frame path (Skeptic 2 PR #427 R1 Minor 1)."""
    nan, inf = float("nan"), float("inf")
    alphas = [nan, -nan, inf, -inf, 1e9, -1e9, 1e300, 1e30, 1e6, 1e5, 5e5, 3e5, 1e4, 10.0, 5.0, 1.0,
              0.3, 0.0201, 0.02, 0.0, -0.5, -3.0, np.float32("nan"), np.float64("inf")]
    lines = [
        [{"x": -4.0, "y": float(y)} for y in range(0, 60)],
        [{"x": 4.2, "y": float(y)} for y in range(0, 60)],
        [{"x": -4.0, "y": float(y)} for y in range(0, 15)],
        [{"x": 300.0, "y": float(y)} for y in range(0, 60)],  # off-frame: roi None on both paths
    ]
    n = 0
    for ck in CAM_CASES:
        cam = stage.Cam(**ck)
        for li, pts in enumerate(lines):
            for solid in (True, False):
                for alpha in alphas:
                    a = _img(cam.height, cam.width, 17 + li)
                    b = a.copy()
                    ra = _outcome(ref_draw_edge_piece, a, cam, pts, solid=solid, alpha=alpha)
                    rb = _outcome(stage._draw_edge_piece, b, cam, pts, solid=solid, alpha=alpha)
                    assert ra == rb, (ck, li, solid, alpha, ra, rb)
                    if ra == ("ok",):
                        _same(a, b)
                    n += 1
    # Non-contiguous / flipped layouts with NaN and huge alpha.
    cam = stage.Cam()
    for view in (lambda x: np.asfortranarray(x), lambda x: x[:, ::-1], lambda x: x[::-1]):
        for alpha in (nan, inf, 1e9):
            src = view(_img(800, 1280, 5))
            a, b = src.copy(), src.copy()
            ra = _outcome(ref_draw_edge_piece, a, cam, lines[0], solid=True, alpha=alpha)
            rb = _outcome(stage._draw_edge_piece, b, cam, lines[0], solid=True, alpha=alpha)
            assert ra == rb, (alpha, ra, rb)
            if ra == ("ok",):
                _same(a, b)
            n += 1
    assert n == len(CAM_CASES) * len(lines) * 2 * len(alphas) + 9


def test_self_blend_identity_guard():
    """Pin the guard to the measured OpenCV behaviour: self-blend identity for every uint8 value."""
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)

    def identity(w):
        out = np.zeros_like(ramp)
        cv2.addWeighted(ramp, w, ramp, 1.0 - w, 0, out)
        return bool(np.array_equal(out, ramp))

    for w in (0.0, 0.5, 1.0, 2.2, 10.0, 1024.0, -1024.0, 1e4, -1e4, 6e4, -6e4):
        assert identity(w), w
    for w in (0.0, 0.5, 1.0, 2.2, 10.0, 1024.0, -1024.0):
        assert stage._self_blend_is_identity(w), w
    # Guard bound sits below the OpenCV identity limit; between them the fallback is still exact.
    for w in (1024.5, -1024.5, 1e4, -1e4):
        assert identity(w) and not stage._self_blend_is_identity(w), w
    for w in (float("nan"), float("inf"), float("-inf"), 1e5, -1e5, 1e6, 1e9, -1e9, 1e300):
        assert not identity(w), w
        assert not stage._self_blend_is_identity(w), w
    assert stage._self_blend_is_identity(np.float32(0.22))
    assert not stage._self_blend_is_identity("bad")
    assert not stage._self_blend_is_identity(None)


def test_other_blends_nonfinite_weights_match_reference():
    """Corridor / ribbon use painted masks (unpainted pixels keep img), underglow weights are constants."""
    vals = [float("nan"), float("inf"), float("-inf"), 1e9, -1e9, 1e6, 10.0, 0.4]
    for ck in CAM_CASES:
        cam = stage.Cam(**ck)
        for g in vals:
            for conf in (0.8, float("nan")):
                a, b = _img(cam.height, cam.width, 3), _img(cam.height, cam.width, 3)
                kw = dict(half_w=1.0, intent=1.0, preview=False, gain=g)
                ra = _outcome(ref_draw_filled_corridor, a, _path(), conf, cam, **kw)
                rb = _outcome(stage._draw_filled_corridor, b, _path(), conf, cam, **kw)
                assert ra == rb, (ck, g, conf, ra, rb)
                if ra == ("ok",):
                    _same(a, b)
    for h, w in ((800, 1280), (240, 320)):
        proj = _proj_for(w, h)
        pts = [{"x": 0.1, "y": float(y)} for y in np.linspace(2, 30, 40)]
        for g in vals:
            a, b = _img(h, w, 4), _img(h, w, 4)
            ra = _outcome(ref_paint_tapered_ribbon, a, pts, proj, gain=g)
            rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, pts, proj, gain=g)
            assert ra == rb, (h, w, g, ra, rb)
            if ra == ("ok",):
                _same(a, b)


def test_ribbon_zero_width_or_height_box_falls_back():
    """Stroke bbox exactly zero wide/tall after clipping (x1 == x0 or y1 == y0) -> full-frame path.

    With margin 16: max x == -17 gives x1 == 0; min x == w + 16 gives x0 == w; likewise y.
    Kills _ribbon_roi ``<=`` -> ``<`` (an empty ROI makes cv2 raise).
    """
    for h, w in ((240, 320), (800, 1280), (400, 640)):
        cases = []
        for xx in (-18, -17, -16, w + 15, w + 16, w + 17):
            cases.append([{"x": float(xx), "y": 100.0}, {"x": float(xx), "y": 150.0}])
        for yy in (-18, -17, -16, h + 15, h + 16, h + 17):
            cases.append([{"x": 100.0, "y": float(yy)}, {"x": 150.0, "y": float(yy)}])
        proj = lambda x, y: (int(x), int(y))  # noqa: E731
        for pts in cases:
            for g in (0.4, 1.0):
                a, b = _img(h, w, 2), _img(h, w, 2)
                ra = _outcome(ref_paint_tapered_ribbon, a, pts, proj, gain=g)
                rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, pts, proj, gain=g)
                assert ra == rb == ("ok",), (h, w, pts, g, ra, rb)
                _same(a, b)
    img = np.zeros((100, 200, 3), np.uint8)
    glow = np.zeros_like(img)
    assert scene_ribbon._ribbon_roi(img, glow, [[(-17, 10, 0.0), (-17, 30, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(216, 10, 0.0), (216, 30, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(10, -17, 0.0), (30, -17, 0.0)]]) is None
    assert scene_ribbon._ribbon_roi(img, glow, [[(10, 116, 0.0), (30, 116, 0.0)]]) is None
    # One pixel wide / tall is a valid box.
    assert scene_ribbon._ribbon_roi(img, glow, [[(-16, 10, 0.0), (-16, 30, 0.0)]]) == (slice(0, 47), slice(0, 1))



def test_negative_stride_reversed_views_match_reference():
    """Genuine reversed views (negative strides, no .copy()) must match origin/main, including
    exceptions: cv2 rejects a negative-stride full-frame dst but accepts the ROI slice
    (Skeptic 2 PR #427 R2 Minor)."""
    views = (
        ("rows", lambda x: x[::-1]),
        ("cols", lambda x: x[:, ::-1]),
        ("chans", lambda x: x[:, :, ::-1]),
        ("rows+cols", lambda x: x[::-1, ::-1]),
        ("all", lambda x: x[::-1, ::-1, ::-1]),
    )
    cam = stage.Cam()
    path = _path()
    lines = [
        [{"x": -4.0, "y": float(y)} for y in range(0, 60)],
        [{"x": 4.2, "y": float(y)} for y in range(0, 60)],
    ]
    ribbon = [{"x": 0.1, "y": float(y)} for y in np.linspace(2, 30, 57)]
    proj = _proj_for(1280, 800)
    edge_raised = 0
    corr_raised = 0
    n = 0

    def pair(seed, view):
        raw_a = _img(800, 1280, seed)
        raw_b = raw_a.copy()
        a, b = view(raw_a), view(raw_b)
        assert any(s < 0 for s in a.strides) and any(s < 0 for s in b.strides), a.strides
        return raw_a, raw_b, a, b

    for vi, (vname, view) in enumerate(views):
        # edge piece
        for li, pts in enumerate(lines):
            for solid in (True, False):
                for alpha in (1.0, 0.3, float("nan"), 1e9):
                    raw_a, raw_b, a, b = pair(30 + vi * 3 + li, view)
                    ra = _outcome(ref_draw_edge_piece, a, cam, pts, solid=solid, alpha=alpha)
                    rb = _outcome(stage._draw_edge_piece, b, cam, pts, solid=solid, alpha=alpha)
                    assert ra == rb, ("edge", vname, li, solid, alpha, ra, rb)
                    _same(raw_a, raw_b)
                    edge_raised += ra[0] == "raise"
                    n += 1
        # corridor
        for kw in (
            dict(half_w=1.0, intent=1.0, preview=False),
            dict(half_w=1.6, intent=0.5, preview=True, gain=0.4),
            dict(half_w=0.9, intent=1.0, preview=False, fill=stage.PATH_BLUE),
        ):
            raw_a, raw_b, a, b = pair(50 + vi, view)
            ra = _outcome(ref_draw_filled_corridor, a, path, 0.8, cam, **kw)
            rb = _outcome(stage._draw_filled_corridor, b, path, 0.8, cam, **kw)
            assert ra == rb, ("corridor", vname, kw, ra, rb)
            _same(raw_a, raw_b)
            corr_raised += ra[0] == "raise"
            n += 1
        # underglow
        for pt in ((640, 700), (0, 0), (1279, 799)):
            for engaged in (True, False):
                raw_a, raw_b, a, b = pair(70 + vi, view)
                ra = _outcome(ref_draw_underglow, a, engaged, _FixedCam(pt))
                rb = _outcome(stage._draw_underglow, b, engaged, _FixedCam(pt))
                assert ra == rb, ("underglow", vname, pt, engaged, ra, rb)
                _same(raw_a, raw_b)
                n += 1
        # scene ribbon
        for gain in (1.0, 0.4, 0.0):
            raw_a, raw_b, a, b = pair(90 + vi, view)
            ra = _outcome(ref_paint_tapered_ribbon, a, ribbon, proj, gain=gain)
            rb = _outcome(scene_ribbon.paint_tapered_ribbon, b, ribbon, proj, gain=gain)
            assert ra == rb, ("ribbon", vname, gain, ra, rb)
            _same(raw_a, raw_b)
            n += 1
    # The reversed-view case really reaches cv2 rejection on origin/main for edge + corridor.
    assert edge_raised > 0 and corr_raised > 0, (edge_raised, corr_raised)
    assert n == len(views) * (2 * 2 * 4 + 3 + 3 * 2 + 3)
    # ROI helpers return None on negative-stride frames.
    raw = _img(100, 200, 1)
    for view in (lambda x: x[::-1], lambda x: x[:, ::-1], lambda x: x[:, :, ::-1]):
        v = view(raw)
        assert stage._painted_roi(v, v.copy(), [(50, 40), (70, 60)]) is None
        assert stage._painted_roi(raw, v.copy(order="K"), [(50, 40), (70, 60)]) is None or not any(
            s < 0 for s in v.copy(order="K").strides)
        assert scene_ribbon._ribbon_roi(v, np.zeros_like(raw), [[(50, 40, 0.0), (70, 60, 1.0)]]) is None
        g = view(np.zeros_like(raw))
        if any(s < 0 for s in g.strides):
            assert scene_ribbon._ribbon_roi(raw, g, [[(50, 40, 0.0), (70, 60, 1.0)]]) is None
    # Positive-stride frames still get the ROI (guard is not over-broad).
    assert stage._painted_roi(raw, raw.copy(), [(50, 40), (70, 60)]) == (slice(39, 62), slice(49, 72))
    assert stage._painted_roi(raw[10:90, 20:180], raw[10:90, 20:180].copy(), [(50, 40), (70, 60)]) is not None

def _run_all():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL %s: %s: %s" % (name, type(exc).__name__, exc))
        else:
            print("PASS %s" % name)
    print("%d passed, %d failed" % (len(tests) - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
