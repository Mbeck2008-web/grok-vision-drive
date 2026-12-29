"""Equivalence tests for the live perception hot-path speedups (gvd/perf-perception-hotpath).

Runs standalone without pytest (python tests/test_perf_perception_hotpath.py) and
under pytest -W error. The three changed python/perception/lanes.py functions
are compared with frozen copies of the origin/main (95254d6d) implementations
(embedded below as ref_*): output bytes, dtype, shape, strides/contiguity and
exception type. End to end, lanes_from_view and ModularPerception.tick are
compared with the same functions bound to the reference implementations.

Changed (all byte-identical to origin/main):
* _lane_stripe_mask: 15x15 medians only on the yellow/white candidate box grown
  by the 7 px median radius; skipped entirely when there is no candidate.
* _trim_to_interior: precomputed linspace samples, first/last kept sample only.
* project_pose_pixel: per-(pose, size) camera basis cached in _pose_basis.
"""
from __future__ import annotations

import dataclasses
import math

import glob
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

cv2.setNumThreads(1)

from python.perception import lanes, pipeline, stitch360  # noqa: E402
from python.perception.lanes import _as_bgr  # noqa: E402  (used by the frozen reference copy)

FIX = ROOT / "tests" / "fixtures"

# ---------------------------------------------------------------- reference copies (origin/main 95254d6d)
def ref__lane_stripe_mask(bgr: np.ndarray) -> np.ndarray:
    """Thin yellow and white stripes. A sunlit sheet is not a lane line.

    ``lane_paint_mask`` still marks a bright gray road, which the tone tests
    check. On the ecf5d35 main camera that same cut painted the sunlit
    asphalt (S under 18, V about 185–210). Hough then followed the edge of
    that sheet into the yellow stripe and the fit never saw the white dash.
    A stripe is paint that is more saturated, or brighter, than the pixels
    around it.
    """
    hsv = cv2.cvtColor(_as_bgr(bgr), cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    yellow = cv2.inRange(hsv, (8, 28, 80), (42, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 185), (180, 18, 255))
    sat_med = cv2.medianBlur(sat, 15)
    val_med = cv2.medianBlur(val, 15)
    yel = (yellow > 0) & (sat.astype(np.int16) - sat_med.astype(np.int16) >= 12)
    wht = (white > 0) & (val.astype(np.int16) - val_med.astype(np.int16) >= 18)
    out = np.zeros(yellow.shape, dtype=np.uint8)
    out[yel | wht] = 255
    return out


def ref__trim_to_interior(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float,
) -> tuple[float, float, float, float] | None:
    """Drop the part of a segment that sits on the ±3 m sector edge.

    The kept piece is the measured interior. It is not moved onto the limit.
    """
    def inside(x: float) -> bool:
        u = float(x) / float(width)
        return 0.05 < u < 0.95

    if inside(x1) and inside(x2):
        return float(x1), float(y1), float(x2), float(y2)
    kept: list[tuple[float, float]] = []
    for t in np.linspace(0.0, 1.0, 24):
        x = float(x1) + (float(x2) - float(x1)) * float(t)
        y = float(y1) + (float(y2) - float(y1)) * float(t)
        if inside(x):
            kept.append((x, y))
    if len(kept) < 2:
        return None
    ax, ay = kept[0]
    bx, by = kept[-1]
    if abs(ax - bx) + abs(ay - by) < 4.0:
        return None
    return ax, ay, bx, by


def ref_project_pose_pixel(
    pose: CameraPose,
    u: float,
    v: float,
    *,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, float] | None:
    """Pixel on this camera to ego ground (x right, y forward, z up).

    The ray uses the camera position, yaw, pitch, vertical fov, and the
    image size. Image-right is camera-right. Image-down is camera-down.
    A ray that does not meet the ground in front of the lens is omitted.
    This is not the forward-camera map: y is not forced to at least 2 m
    and x is not forced into ±3 m.
    """
    from python.sensors.cameras import yaw_pitch_to_dir_up

    w = float(width or pose.width)
    h = float(height or pose.height)
    if w < 2.0 or h < 2.0 or pose.z <= 0.05:
        return None
    fov_v = math.radians(float(pose.fov_v_deg))
    if fov_v <= 1e-3 or fov_v >= math.pi - 1e-3:
        return None
    fov_h = 2.0 * math.atan(math.tan(fov_v * 0.5) * (w / h))
    nx = (float(u) - (w - 1.0) * 0.5) / (w * 0.5)
    ny = (float(v) - (h - 1.0) * 0.5) / (h * 0.5)
    rx = nx * math.tan(fov_h * 0.5)
    ry = ny * math.tan(fov_v * 0.5)
    rz = 1.0
    forward, up = yaw_pitch_to_dir_up(pose.yaw_deg, pose.pitch_deg)
    fx, fy, fz = forward
    ux, uy, uz = up
    right = (
        fy * uz - fz * uy,
        fz * ux - fx * uz,
        fx * uy - fy * ux,
    )
    vx = rz * fx + rx * right[0] - ry * ux
    vy = rz * fy + rx * right[1] - ry * uy
    vz = rz * fz + rx * right[2] - ry * uz
    if vz >= -1e-5:
        return None
    travel = -float(pose.z) / vz
    if travel <= 0.0:
        return None
    return {
        "x": float(pose.x + travel * vx),
        "y": float(pose.y + travel * vy),
        "z": 0.0,
    }


# ---------------------------------------------------------------- helpers
def _call(fn, *a, **k):
    try:
        return ("ok", fn(*a, **k))
    except Exception as exc:  # noqa: BLE001
        return ("exc", type(exc).__name__)


def _same_arr(a, b) -> bool:
    return (
        isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.strides == b.strides
        and a.flags.c_contiguous == b.flags.c_contiguous
        and a.flags.f_contiguous == b.flags.f_contiguous
        and a.tobytes() == b.tobytes()
    )


def _same_call(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "exc":
        return a[1] == b[1]
    return _same_arr(a[1], b[1])


def _hexf(v) -> str:
    return float(v).hex()


def _same_trim(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "exc":
        return a[1] == b[1]
    if (a[1] is None) != (b[1] is None):
        return False
    if a[1] is None:
        return True
    return len(a[1]) == len(b[1]) and all(_hexf(x) == _hexf(y) for x, y in zip(a[1], b[1]))


def _same_proj(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "exc":
        return a[1] == b[1]
    if (a[1] is None) != (b[1] is None):
        return False
    if a[1] is None:
        return True
    if list(a[1].keys()) != list(b[1].keys()):
        return False
    for k in a[1]:
        x, y = float(a[1][k]), float(b[1][k])
        if x != x and y != y:
            continue
        if x.hex() != y.hex():
            return False
    return True


def _same_lanes(a, b) -> bool:
    if _hexf(a.conf) != _hexf(b.conf) or _hexf(a.curvature) != _hexf(b.curvature):
        return False
    if len(a.lanes_bev) != len(b.lanes_bev):
        return False
    for pa, pb in zip(a.lanes_bev, b.lanes_bev):
        if len(pa) != len(pb):
            return False
        for x, y in zip(pa, pb):
            if list(x.keys()) != list(y.keys()):
                return False
            for k in x:
                if repr(x[k]) != repr(y[k]):
                    return False
    return True


def _strips():
    out = []
    for f in sorted(glob.glob(str(FIX / "**" / "*.jpg"), recursive=True)):
        im = cv2.imread(f)
        if im is not None and im.shape[:2] == (96, 1336):
            out.append((Path(f).name, im))
    cams = {}
    for c in stitch360.STITCH_ORDER:
        p = FIX / "cams8_clip015_000001" / "raw" / c / "000001.png"
        if p.exists():
            cams[c] = cv2.imread(str(p))
    if len(cams) == len(stitch360.STITCH_ORDER):
        out.append(("clip015_stitched", stitch360.stitch_frames(cams).bgr))
    return out


def _sectors(strip):
    return [np.ascontiguousarray(strip[:, i * 168 : i * 168 + 160]) for i in range(8)]


# ---------------------------------------------------------------- stripe mask
def test_stripe_mask_fixture_sectors_match_reference():
    strips = _strips()
    assert strips, "no strip fixtures found"
    n = 0
    for name, strip in strips:
        for i, sec in enumerate(_sectors(strip)):
            for view in (sec, strip[:, i * 168 : i * 168 + 160]):
                a = _call(lanes._lane_stripe_mask, view)
                b = _call(ref__lane_stripe_mask, view)
                assert _same_call(a, b), (name, i)
                n += 1
    assert n >= 100, n


def test_stripe_mask_dtype_matrix_and_layouts_match_reference():
    rng = np.random.default_rng(11)
    dtypes = [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.float32,
              np.float64, np.bool_, np.complex64, np.complex128]
    bad = []
    n = 0
    for t in range(len(dtypes) * 4 * 6):
        dt = dtypes[t % len(dtypes)]
        ch = [None, 3, 4, 1][(t // len(dtypes)) % 4]
        h = int(rng.integers(0, 48))
        w = int(rng.integers(0, 64))
        shape = (h, w) if ch is None else (h, w, ch)
        if dt == np.bool_:
            im = rng.random(shape) < 0.5
        elif np.issubdtype(dt, np.complexfloating):
            im = (rng.integers(0, 256, shape) + 1j * rng.integers(0, 2, shape)).astype(dt)
        elif dt in (np.float32, np.float64):
            im = rng.uniform(0, 255 if t % 2 else 1, shape).astype(dt)
        elif dt == np.int8:
            im = rng.integers(-128, 127, shape).astype(dt)
        else:
            im = rng.integers(0, 256, shape).astype(dt)
        mode = (t // (len(dtypes) * 4)) % 6
        if mode == 1 and h > 4 and w > 4:
            im[...] = 0
            im[h // 3 : h // 3 + 2, w // 2 : w // 2 + 2] = 120 if dt == np.int8 else 240
        if mode == 2:
            im[...] = 100 if dt == np.int8 else (200 if dt != np.bool_ else True)
        if mode == 3 and w > 2:
            big = np.zeros((h, w * 2) + shape[2:], dtype=im.dtype)
            big[:, ::2] = im
            im = big[:, ::2]
        if mode == 4:
            im = np.asfortranarray(im)
        if mode == 5 and h > 2 and w > 2:
            im = im[1:, 1:]
        a = _call(lanes._lane_stripe_mask, im)
        b = _call(ref__lane_stripe_mask, im)
        n += 1
        if not _same_call(a, b):
            bad.append((shape, np.dtype(dt).name, mode, a[0], b[0]))
    assert not bad, bad[:5]
    assert n == len(dtypes) * 4 * 6


def test_stripe_mask_candidates_on_borders_and_radius_edges():
    rng = np.random.default_rng(12)
    n = 0
    for t in range(800):
        h = int(rng.integers(1, 36))
        w = int(rng.integers(1, 36))
        im = rng.integers(0, 120, (h, w, 3)).astype(np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            y = int(rng.choice([0, h - 1, min(h - 1, 6), min(h - 1, 7), min(h - 1, 8),
                                max(0, h - 8), int(rng.integers(0, h))]))
            x = int(rng.choice([0, w - 1, min(w - 1, 6), min(w - 1, 7), min(w - 1, 8),
                                max(0, w - 8), int(rng.integers(0, w))]))
            im[y, x] = (255, 255, 255) if t % 2 else (0, 220, 230)
        assert _same_arr(lanes._lane_stripe_mask(im), ref__lane_stripe_mask(im)), (h, w)
        n += 1
    # single-row / single-column images and 1x1
    for shape in ((1, 1, 3), (1, 40, 3), (40, 1, 3), (2, 3, 3), (15, 15, 3), (16, 16, 3)):
        im = rng.integers(0, 256, shape).astype(np.uint8)
        assert _same_arr(lanes._lane_stripe_mask(im), ref__lane_stripe_mask(im)), shape
        im[...] = 0
        assert _same_arr(lanes._lane_stripe_mask(im), ref__lane_stripe_mask(im)), shape
    assert n == 800


def test_stripe_mask_empty_and_float_keep_reference_errors():
    for shape in ((0, 5, 3), (5, 0, 3), (0, 0, 3)):
        im = np.zeros(shape, np.uint8)
        a = _call(lanes._lane_stripe_mask, im)
        b = _call(ref__lane_stripe_mask, im)
        assert a[0] == "exc" and _same_call(a, b), (shape, a, b)
    f = np.zeros((20, 30, 3), np.float32)
    a = _call(lanes._lane_stripe_mask, f)
    b = _call(ref__lane_stripe_mask, f)
    assert a[0] == "exc" and _same_call(a, b), (a, b)
    f[3:6, 3:6] = 0.95
    a = _call(lanes._lane_stripe_mask, f)
    b = _call(ref__lane_stripe_mask, f)
    assert a[0] == "exc" and _same_call(a, b), (a, b)


def _fits_candidate(px) -> bool:
    hsv = cv2.cvtColor(np.array([[px]], np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
    h_, s_, v_ = int(hsv[0]), int(hsv[1]), int(hsv[2])
    return (8 <= h_ <= 42 and s_ >= 28 and v_ >= 80) or (s_ <= 18 and v_ >= 185)


def test_stripe_mask_horizontal_halo_is_full_median_radius():
    # Candidate stripes close to the left/right image edge but more than 7 px in,
    # on a random non-candidate background. The 15x15 median at the outermost
    # candidate column reads 7 columns further out, so a halo one column short
    # changes the median there and flips pixels whose contrast sits near the cut.
    cand_pal, bg_pal = [], []
    for b in range(0, 256, 5):
        for g in range(0, 256, 5):
            for r in range(0, 256, 5):
                (cand_pal if _fits_candidate((b, g, r)) else bg_pal).append((b, g, r))
    cand_pal = np.array(cand_pal, np.uint8)
    bg_pal = np.array([c for c in bg_pal if sum(c) % 3 == 0], np.uint8)
    rng = np.random.default_rng(123)
    n = 0
    for t in range(60):
        h = int(rng.integers(16, 64))
        w = int(rng.integers(40, 120))
        im = bg_pal[rng.integers(0, len(bg_pal), (h, w))]
        left = int(rng.integers(8, 18))
        right = int(rng.integers(w - 18, w - 8))
        im[:, left : left + 2] = cand_pal[rng.integers(0, len(cand_pal))]
        im[:, right : right + 2] = cand_pal[rng.integers(0, len(cand_pal))]
        a = lanes._lane_stripe_mask(im)
        b = ref__lane_stripe_mask(im)
        assert _same_arr(a, b), (t, h, w, left, right)
        n += 1
    assert n == 60


def test_stripe_fast_paths_are_taken():
    # no candidate -> zeros, no medianBlur call
    calls = []
    orig = cv2.medianBlur

    def spy(src, k, *a, **kw):
        calls.append(tuple(src.shape))
        return orig(src, k, *a, **kw)

    cv2.medianBlur = spy
    try:
        dark = np.full((96, 160, 3), 40, np.uint8)
        out = lanes._lane_stripe_mask(dark)
        assert out.shape == (96, 160) and out.dtype == np.uint8 and not out.any()
        assert calls == [], calls
        # small candidate blob -> medians on a crop smaller than the image
        blob = dark.copy()
        blob[60:70, 80:84] = 255
        lanes._lane_stripe_mask(blob)
        assert calls and all(s[0] < 96 or s[1] < 160 for s in calls), calls
        calls.clear()
        # candidates in opposite corners -> full image medians (original path)
        full = dark.copy()
        full[0, 0] = 255
        full[95, 159] = 255
        lanes._lane_stripe_mask(full)
        assert calls == [(96, 160), (96, 160)], calls
    finally:
        cv2.medianBlur = orig


# ---------------------------------------------------------------- trim
def test_trim_to_interior_matches_reference():
    rng = np.random.default_rng(13)
    widths = [160, 96, 1336, 1, 0, 7, 640, 320]
    bad = 0
    n = 0
    for t in range(60000):
        width = widths[t % len(widths)]
        if t % 3 == 0:
            xs = [float(v) for v in rng.integers(-10, width + 10, 2)]
        else:
            xs = [float(v) for v in rng.uniform(-20, width + 20, 2)]
        ys = [float(v) for v in rng.uniform(-10, 110, 2)]
        args = (xs[0], ys[0], xs[1], ys[1], width)
        if t % 17 == 0:
            args = (np.int32(xs[0]), np.float32(ys[0]), np.int64(xs[1]), ys[1], width)
        if t % 19 == 0:
            args = (xs[0], ys[0], xs[0], ys[1], width)  # vertical segment
        a = _call(lanes._trim_to_interior, *args)
        b = _call(ref__trim_to_interior, *args)
        n += 1
        if not _same_trim(a, b):
            bad += 1
    assert bad == 0, bad
    assert n == 60000


def test_trim_boundary_samples_and_special_values():
    # endpoints exactly on the 0.05 / 0.95 cut, segments that keep exactly one sample
    cases = []
    for width in (160, 100):
        lo = 0.05 * width
        hi = 0.95 * width
        for x1 in (lo, np.nextafter(lo, 1e9), np.nextafter(lo, -1e9), hi, 0.0, width):
            for x2 in (hi, np.nextafter(hi, 1e9), np.nextafter(hi, -1e9), width * 0.5, width * 0.2):
                cases.append((float(x1), 10.0, float(x2), 90.0, width))
                cases.append((float(x2), 90.0, float(x1), 10.0, width))
    specials = [
        (float("nan"), 1.0, 50.0, 60.0, 160),
        (2.0, float("nan"), 50.0, 60.0, 160),
        (2.0, 3.0, float("inf"), 60.0, 160),
        (2.0, 3.0, 4.0, float("-inf"), 160),
        (-0.0, -0.0, 159.0, 3.0, 160),
        ("a", 1.0, 2.0, 3.0, 160),
        (2.0, 3.0, 4.0, 5.0, None),
        (2.0, 3.0, 4.0, 5.0, "w"),
    ]
    for args in cases + specials:
        a = _call(lanes._trim_to_interior, *args)
        b = _call(ref__trim_to_interior, *args)
        assert _same_trim(a, b), (args, a, b)
    # Exactly one kept sample whose y is NaN: len(kept) < 2 must still win over the
    # "kept piece shorter than 4 px" check, which NaN would not trigger.
    for width in (160, 100, 640):
        sx = width / 160.0
        for x2 in np.linspace(8.05, 8.6, 12):
            for x1 in (-5.0, 0.0, 4.0, 7.9):
                for args in (
                    (x1 * sx, float("nan"), float(x2) * sx, 3.0, width),
                    (float(x2) * sx, 3.0, x1 * sx, float("nan"), width),
                    ((160.0 - x1) * sx, float("nan"), (160.0 - float(x2)) * sx, 3.0, width),
                    ((160.0 - float(x2)) * sx, 3.0, (160.0 - x1) * sx, float("nan"), width),
                    (x1 * sx, float("inf"), float(x2) * sx, 3.0, width),
                ):
                    a = _call(lanes._trim_to_interior, *args)
                    b = _call(ref__trim_to_interior, *args)
                    assert _same_trim(a, b), (args, a, b)
    # short kept piece (< 4 px) is dropped by both
    a = lanes._trim_to_interior(7.9, 10.0, 8.2, 11.0, 160)
    assert a == ref__trim_to_interior(7.9, 10.0, 8.2, 11.0, 160)


def test_trim_samples_are_the_numpy_linspace():
    ref = np.linspace(0.0, 1.0, 24)
    assert len(lanes._TRIM_T) == 24
    assert all(float(a).hex() == float(b).hex() for a, b in zip(lanes._TRIM_T, ref))



def test_trim_kept_piece_of_length_exactly_4_is_kept():
    # origin/main drops a kept piece only when its length is < 4.0, so a kept
    # piece of length exactly 4.0 is returned (pins < vs <=).
    cases = [
        (15.836543469202118, 50.0, -76.16345653079789, 50.0, 160),
        (147.70823758158983, 50.0, 178.37490424825648, 50.0, 160),
        (-76.16345653079789, 50.0, 15.836543469202118, 50.0, 160),  # reversed
        (15.836543469202118, 20.0, -76.16345653079789, 90.0, 160),  # diagonal (length > 4)
    ]
    exact = 0
    for args in cases:
        a = _call(lanes._trim_to_interior, *args)
        b = _call(ref__trim_to_interior, *args)
        assert _same_trim(a, b), (args, a, b)
        assert b[0] == "ok" and b[1] is not None, (args, b)
        kept_len = abs(b[1][0] - b[1][2]) + abs(b[1][1] - b[1][3])
        if kept_len == 4.0:
            exact += 1
        assert a[1] is not None, (args, a)
    assert exact >= 2, exact
    for args in cases[:2]:
        b = ref__trim_to_interior(*args)
        assert abs(b[0] - b[2]) + abs(b[1] - b[3]) == 4.0, (args, b)


def _trim_bad_values():
    return [
        "a", None, 10**400, -(10**400), 1 + 2j, complex(0, 1), [1.0], (1.0,),
        {"y": 1.0}, np.array([1.0]), np.array([[1.0]]), "1.5", b"2",
        np.complex64(1.0), np.complex128(2.0 + 1.0j),
    ]


def test_trim_non_numeric_exception_parity():
    # Non-numeric / overflow / complex inputs: same exception type (or same
    # return) as origin/main whether no sample, one sample, several samples are
    # kept, or both endpoints are inside; also when width itself is bad, which
    # pins the origin/main evaluation order (x1, width, x2, then y1, y2).
    bad = _trim_bad_values()
    geoms = [
        (200.0, 300.0), (-50.0, -10.0), (170.0, 400.0),  # nothing kept
        (4.0, 8.3), (155.0, 151.7),  # about one sample kept
        (2.0, 100.0), (-10.0, 170.0), (100.0, 2.0),  # crossing
        (50.0, 100.0), (20.0, 20.0),  # both inside
        (float("nan"), 50.0), (50.0, float("nan")),
    ]
    widths = [160, 96, 0, "w", None, 1 + 2j]
    n = 0
    for (gx1, gx2) in geoms:
        for w in widths:
            for b in bad:
                variants = [
                    (gx1, b, gx2, 60.0),
                    (gx1, 50.0, gx2, b),
                    (gx1, b, gx2, b),
                    (b, 50.0, gx2, 60.0),
                    (gx1, 50.0, b, 60.0),
                    (b, 50.0, b, 60.0),
                    (gx1, b, gx2, "a"),
                    (gx1, "a", gx2, b),
                    (b, b, gx2, 60.0),
                    (gx1, 50.0, b, b),
                ]
                for v in variants:
                    args = (v[0], v[1], v[2], v[3], w)
                    a = _call(lanes._trim_to_interior, *args)
                    r = _call(ref__trim_to_interior, *args)
                    n += 1
                    assert _same_trim(a, r), (args, a, r)
    assert n == len(geoms) * len(widths) * len(bad) * 10

# ---------------------------------------------------------------- projection
def _poses():
    poses = [lanes.camera_pose(c) for c in
             ("main", "wide", "narrow", "pillarL", "pillarR", "repeatL", "repeatR", "rear")]
    poses = [p for p in poses if p is not None]
    assert poses, "no camera poses"
    base = poses[0]
    extra = [
        dataclasses.replace(base, z=0.05),
        dataclasses.replace(base, z=0.0),
        dataclasses.replace(base, z=0.0500001),
        dataclasses.replace(base, fov_v_deg=0.0),
        dataclasses.replace(base, fov_v_deg=180.0),
        dataclasses.replace(base, fov_v_deg=179.99),
        dataclasses.replace(base, yaw_deg=150.0, pitch_deg=-20.0),
        dataclasses.replace(base, yaw_deg=-150.0, pitch_deg=5.0),
        dataclasses.replace(base, width=1, height=1),
        dataclasses.replace(base, width=0, height=0),
    ]
    return poses + extra


def test_project_pose_pixel_matches_reference():
    rng = np.random.default_rng(14)
    poses = _poses()
    kws = [{}, {"width": 160, "height": 96}, {"width": 0, "height": 0},
           {"width": 1, "height": 96}, {"width": None, "height": 48}, {"width": 160, "height": 1}]
    bad = 0
    n = 0
    for t in range(60000):
        p = poses[t % len(poses)]
        u = float(rng.uniform(-20, 200))
        v = float(rng.uniform(-20, 140))
        if t % 6 == 0:
            u = int(rng.integers(-5, 165))
            v = np.int64(rng.integers(-5, 100))
        kw = kws[t % len(kws)]
        a = _call(lanes.project_pose_pixel, p, u, v, **kw)
        b = _call(ref_project_pose_pixel, p, u, v, **kw)
        n += 1
        if not _same_proj(a, b):
            bad += 1
    assert bad == 0, bad
    assert n == 60000


def test_project_pose_pixel_special_values_and_errors():
    class NoHash:
        pass

    poses = _poses()
    for p in poses:
        for u, v in ((float("nan"), 5.0), (5.0, float("nan")), (float("inf"), 3.0),
                     (-0.0, -0.0), (float("-inf"), 1.0), (80.0, 95.0), (80.0, 0.0)):
            for kw in ({}, {"width": 160, "height": 96}):
                a = _call(lanes.project_pose_pixel, p, u, v, **kw)
                b = _call(ref_project_pose_pixel, p, u, v, **kw)
                assert _same_proj(a, b), (p, u, v, kw, a, b)
    p0 = poses[0]
    for args in ((p0, "x", 1.0), (p0, 1.0, None), (NoHash(), 1.0, 1.0), (None, 1.0, 1.0)):
        a = _call(lanes.project_pose_pixel, *args)
        b = _call(ref_project_pose_pixel, *args)
        assert a[0] == b[0] and (a[0] != "exc" or a[1] == b[1]), (args, a, b)


def test_project_pose_pixel_cache_key_includes_pose_value_and_size():
    lanes._POSE_BASIS.clear()
    p = lanes.camera_pose("main")
    assert p is not None
    q = dataclasses.replace(p, pitch_deg=p.pitch_deg - 3.0)
    for pose, kw in ((p, {}), (p, {"width": 160, "height": 96}), (q, {"width": 160, "height": 96}),
                     (p, {"width": 160, "height": 96})):
        for u, v in ((10.0, 50.0), (80.0, 70.0), (150.0, 95.0)):
            a = _call(lanes.project_pose_pixel, pose, u, v, **kw)
            b = _call(ref_project_pose_pixel, pose, u, v, **kw)
            assert _same_proj(a, b), (pose, kw, u, v, a, b)
    assert len(lanes._POSE_BASIS) >= 3


def test_project_pose_pixel_cache_is_bounded():
    lanes._POSE_BASIS.clear()
    p = lanes.camera_pose("main")
    for i in range(lanes._POSE_BASIS_MAX + 5):
        lanes.project_pose_pixel(p, 40.0, 60.0, width=160 + i, height=96)
    assert len(lanes._POSE_BASIS) <= lanes._POSE_BASIS_MAX
    a = _call(lanes.project_pose_pixel, p, 40.0, 60.0, width=160, height=96)
    b = _call(ref_project_pose_pixel, p, 40.0, 60.0, width=160, height=96)
    assert _same_proj(a, b)


def test_unhashable_pose_fields_still_project():
    p = lanes.camera_pose("main")
    class _UnhashableFloat(float):
        __hash__ = None

    for weird in (
        dataclasses.replace(p, yaw_deg=np.array([0.0])),
        # unhashable, but otherwise a valid pose: must project uncached, not raise
        dataclasses.replace(p, cam_id=["main"]),
        dataclasses.replace(p, yaw_deg=_UnhashableFloat(0.0)),
        dataclasses.replace(p, pitch_deg=[1.0]),
    ):
        for _ in range(2):
            a = _call(lanes.project_pose_pixel, weird, 40.0, 60.0, width=160, height=96)
            b = _call(ref_project_pose_pixel, weird, 40.0, 60.0, width=160, height=96)
            assert a[0] == b[0] and (a[0] != "exc" or a[1] == b[1]), (weird, a, b)
            if a[0] == "ok":
                assert _same_proj(a, b)
    ok = _call(lanes.project_pose_pixel, dataclasses.replace(p, cam_id=["main"]), 40.0, 60.0,
               width=160, height=96)
    assert ok[0] == "ok" and ok[1] is not None, ok


def test_project_pose_pixel_exact_guard_boundaries():
    """w == 2, h == 2 and fov_v == 1e-3 are valid; only strictly smaller (or equal-max) are rejected."""
    p = lanes.camera_pose("main")
    fov_lo_deg = math.degrees(1e-3)
    cases = []
    for w, h in ((2, 96), (2, 2), (3, 2), (160, 2), (2.0, 96.0)):
        cases.append((p, w / 2.0, h / 2.0, w, h))
    for pose in (dataclasses.replace(p, width=2, height=2), dataclasses.replace(p, width=2),
                 dataclasses.replace(p, height=2)):
        cases.append((pose, 0.5, 0.5, None, None))
    for fdeg in (fov_lo_deg, math.nextafter(fov_lo_deg, 1.0), math.nextafter(fov_lo_deg, 0.0)):
        cases.append((dataclasses.replace(p, fov_v_deg=fdeg), 80.0, 60.0, 160, 96))
    for pose, u, v, w, h in cases:
        kw = {} if w is None else {"width": w, "height": h}
        for _ in range(2):
            a = _call(lanes.project_pose_pixel, pose, u, v, **kw)
            b = _call(ref_project_pose_pixel, pose, u, v, **kw)
            assert a[0] == b[0] and (a[0] != "exc" or a[1] == b[1]), (pose, u, v, kw, a, b)
            if a[0] == "ok":
                assert _same_proj(a, b), (pose, u, v, kw, a, b)
    assert math.radians(fov_lo_deg) == 1e-3


# ---------------------------------------------------------------- end to end
def _ref_lanes_namespace():
    ns = dict(vars(lanes))
    ns["_lane_stripe_mask"] = ref__lane_stripe_mask
    ns["_trim_to_interior"] = ref__trim_to_interior
    ns["project_pose_pixel"] = ref_project_pose_pixel
    mod = types.ModuleType("lanes_ref_origin_main")
    mod.__dict__.update(ns)
    # the three reference implementations stay as installed above
    for name in ("_fit_sector", "_estimate_span_lanes", "_estimate_lanes_impl",
                 "estimate_lanes", "posed_lanes_from_image", "lanes_from_view",
                 "chain_lane_segments", "_ground_projector"):
        fn = getattr(lanes, name)
        if isinstance(fn, types.FunctionType):
            mod.__dict__[name] = types.FunctionType(
                fn.__code__, mod.__dict__, name, fn.__defaults__, fn.__closure__)
            mod.__dict__[name].__kwdefaults__ = fn.__kwdefaults__
    return mod


def test_lanes_from_view_end_to_end_matches_reference():
    ref = _ref_lanes_namespace()
    assert ref.lanes_from_view.__globals__["_lane_stripe_mask"] is ref__lane_stripe_mask
    main = cv2.imread(str(FIX / "cams8_clip015_000001" / "raw" / "main" / "000001.png"))
    cases = []
    for name, strip in _strips():
        cases.append((name, None, strip))
        cases.append((name + "+main", main, strip))
    if main is not None:
        cases.append(("main_only", main, None))
        cases.append(("main_gray", cv2.cvtColor(main, cv2.COLOR_BGR2GRAY), None))
    cases.append(("none", None, None))
    cases.append(("empty", np.zeros((0, 0, 3), np.uint8), None))
    n = 0
    for name, m, s in cases:
        a = lanes.lanes_from_view(m, s)
        b = ref.lanes_from_view(None if m is None else m.copy(), None if s is None else s.copy())
        assert _same_lanes(a, b), name
        n += 1
    assert n >= 10, n


def test_pipeline_ticks_match_reference():
    ref = _ref_lanes_namespace()
    main = cv2.imread(str(FIX / "cams8_clip015_000001" / "raw" / "main" / "000001.png"))
    strips = [s for _, s in _strips()]
    assert strips
    saved = (lanes.lanes_from_view, pipeline.lanes_from_view)

    def run(view_fn):
        lanes.lanes_from_view = view_fn
        pipeline.lanes_from_view = view_fn
        try:
            p = pipeline.ModularPerception(allow_synthetic=False, detector_id="empty")
            outs = []
            for k, s in enumerate(strips):
                for speed in (8.0, None, 0.0):
                    o = p.tick(main, stitch_bgr=s, ego_speed_mps=speed, dt_s=0.05)
                    outs.append(repr((o.lane_conf, o.lanes_bev, o.path_ego, o.planner,
                                      o.lane_source, o.tracks)))
                    o = p.tick(main, stitch_bgr=s, ego_speed_mps=speed, dt_s=0.05)  # held tick
                    outs.append(repr((o.lane_conf, o.lanes_bev, o.path_ego, o.planner,
                                      o.lane_source, o.tracks)))
            return outs
        finally:
            lanes.lanes_from_view, pipeline.lanes_from_view = saved

    a = run(lanes.lanes_from_view)
    b = run(ref.lanes_from_view)
    assert len(a) == len(b) and len(a) > 10
    diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert not diffs, diffs[:5]


def test_public_names_kept():
    for name in ("estimate_lanes", "lanes_from_view", "project_pose_pixel",
                 "pose_pixel_of_ground", "chain_lane_segments", "lane_paint_mask",
                 "hough_segments", "posed_lanes_from_image", "camera_pose"):
        assert callable(getattr(lanes, name)), name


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
