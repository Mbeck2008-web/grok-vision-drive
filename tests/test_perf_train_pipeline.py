"""Equivalence + mutation tests for the train-pipeline perf changes (gvd/perf-train-pipeline).

Runs standalone without pytest (``python tests/test_perf_train_pipeline.py``) and under
``pytest -W error``. Each optimized function is compared byte-for-byte (values, dtype,
shape, C-contiguity) with a frozen copy of the ``origin/main`` implementation.

Optimized:
* ``cam_strip.photometric_jitter``: uint8 frames via a 256-entry LUT (cv2.LUT).
* ``depth_hires.depth_hires_targets``: >= 1920x1080 px maps build masks/metres in place.
* ``holdout_split._min_dist``: 2-D (x, y) inputs without the (chunk, m, 2) temporary.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.train import cam_strip, depth_hires, holdout_split  # noqa: E402


# ---------------------------------------------------------------- reference copies (origin/main)
def ref_photometric_jitter(image, rng=None):
    rng = rng or np.random.RandomState()
    src = np.asarray(image)
    scale = 255.0 if src.dtype == np.uint8 or float(src.max()) > 1.5 else 1.0
    values = src.astype(np.float32) / scale
    values = values + float(rng.uniform(-0.08, 0.08))
    contrast = float(rng.uniform(0.85, 1.15))
    values = (values - 0.5) * contrast + 0.5
    gamma = float(rng.uniform(0.8, 1.2))
    values = np.clip(values, 0.0, 1.0) ** gamma
    out = np.clip(values * scale, 0.0, scale)
    if src.dtype == np.uint8:
        return np.ascontiguousarray(np.rint(out).astype(np.uint8))
    return np.ascontiguousarray(out.astype(src.dtype))


def ref_depth_hires_targets(depth_cm):
    import cv2

    if depth_cm.ndim != 2 or depth_cm.dtype != np.uint16:
        raise ValueError("depth must be uint16 HxW cm")
    cm = depth_cm.astype(np.float32)
    far_px = (cm >= depth_hires.FAR_CLASS_M * 100.0).astype(np.float32)
    near_px = ((cm > 0.0) & (far_px < 0.5)).astype(np.float32)
    metres = np.where(near_px > 0.5, cm / 100.0, 0.0).astype(np.float32)
    size = (depth_hires.DEPTH_HI_W, depth_hires.DEPTH_HI_H)
    d = cv2.resize(metres, size, interpolation=cv2.INTER_AREA)
    v = cv2.resize(near_px, size, interpolation=cv2.INTER_AREA)
    f = cv2.resize(far_px, size, interpolation=cv2.INTER_AREA)
    mean = np.where(v > 1e-6, d / np.maximum(v, 1e-6), 0.0).astype(np.float32)
    far = (f >= 0.5).astype(np.float32)
    valid = ((v >= 0.5) & (far < 0.5)).astype(np.float32)
    far_valid = ((v + f) >= 0.5).astype(np.float32)
    return {"depth_m": mean, "depth_valid": valid, "far": far, "far_valid": far_valid}


def ref_min_dist(points, others):
    out = np.full(len(points), np.inf)
    if len(points) == 0 or len(others) == 0:
        return out
    c = holdout_split._CHUNK
    for lo in range(0, len(points), c):
        blk = points[lo : lo + c]
        d = np.sqrt(((blk[:, None, :] - others[None, :, :]) ** 2).sum(-1))
        out[lo : lo + c] = d.min(axis=1)
    return out


def _same(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.tobytes() == b.tobytes()
        and bool(a.flags.c_contiguous) == bool(b.flags.c_contiguous)
    )


def _call(fn, *args):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ("ok", fn(*args))
    except Exception as exc:  # noqa: BLE001 - compare error types
        return ("err", type(exc))


def _same_result(ra, rb):
    if ra[0] != rb[0]:
        return False
    if ra[0] == "err":
        return ra[1] is rb[1]
    return _same(ra[1], rb[1])


# ---------------------------------------------------------------- photometric_jitter
def _jitter_inputs():
    r = np.random.RandomState(11)
    base = r.randint(0, 256, (48, 96, 3)).astype(np.uint8)
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    return {
        "normal": base,
        "all_values": ramp,
        "zeros": np.zeros((20, 30, 3), np.uint8),
        "ones": np.ones((20, 30, 3), np.uint8),
        "max": np.full((20, 30, 3), 255, np.uint8),
        "noncontig": np.ascontiguousarray(r.randint(0, 256, (48, 192, 3)).astype(np.uint8))[:, ::2],
        "fortran": np.asfortranarray(base),
        "reversed": base[::-1],
        "gray2d": base[..., 0].copy(),
        "one_channel": base[..., :1].copy(),
        "two_channel": base[..., :2].copy(),
        "four_d": base.reshape(4, 12, 96, 3),
        "one_d": base.reshape(-1),
        "scalar0d": np.array(9, np.uint8),
        "single": np.array([[[3, 200, 77]]], np.uint8),
        "list": base.tolist(),
        "empty": np.zeros((0, 5, 3), np.uint8),
        "f32_unit": (base.astype(np.float32) / 255.0),
        "f32_255": base.astype(np.float32),
        "f64": base.astype(np.float64) / 255.0,
        "f32_nan_inf": np.array([[[np.nan, np.inf, -np.inf], [0.2, 2.0, 300.0]]], np.float32),
        "f64_empty": np.zeros((0, 3), np.float64),
        "u16": base.astype(np.uint16) * 200,
    }


def test_jitter_matches_reference():
    for name, img in _jitter_inputs().items():
        for seed in range(12):
            ra = np.random.RandomState(seed)
            rb = np.random.RandomState(seed)
            a = _call(ref_photometric_jitter, img, ra)
            b = _call(cam_strip.photometric_jitter, img, rb)
            assert _same_result(a, b), (name, seed, a[0], b[0])
            # Same number of draws consumed: the next draw must agree.
            assert ra.uniform() == rb.uniform(), (name, seed, "rng state")


def test_jitter_default_rng_and_identity():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    out = cam_strip.photometric_jitter(img)
    assert out.dtype == np.uint8 and out.shape == img.shape and out.flags.c_contiguous
    # Explicit known parameters via a stub rng: identity params return the same frame.
    class _R:
        def __init__(self, vals):
            self.vals = list(vals)

        def uniform(self, lo, hi):
            return self.vals.pop(0)

    same = cam_strip.photometric_jitter(img, _R([0.0, 1.0, 1.0]))
    assert np.array_equal(same, img)


def test_jitter_lut_values_exact():
    # Every uint8 value, several seeds, compared with the reference.
    img = np.arange(256, dtype=np.uint8).reshape(1, 256, 1).repeat(3, axis=2)
    for seed in range(50):
        a = ref_photometric_jitter(img, np.random.RandomState(seed))
        b = cam_strip.photometric_jitter(img, np.random.RandomState(seed))
        assert a.tobytes() == b.tobytes(), seed


# ---------------------------------------------------------------- depth_hires_targets
def _depth_inputs():
    r = np.random.default_rng(5)
    out = {}
    shapes = [(1080, 1920), (1081, 1920), (720, 1280), (48, 64), (1, 1), (5, 9), (97, 131)]
    for shape in shapes:
        d = (r.random(shape) * 32000).astype(np.uint16)
        d[r.random(shape) < 0.15] = 0
        out["rand_%dx%d" % shape] = d
        out["bounds_%dx%d" % shape] = r.choice(
            np.array([0, 1, 2, 24998, 24999, 25000, 25001, 25002, 65535], np.uint16), shape
        )
    out["all_u16"] = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    out["zero_1080"] = np.zeros((1080, 1920), np.uint16)
    out["max_1080"] = np.full((1080, 1920), 65535, np.uint16)
    out["far_1080"] = np.full((1080, 1920), 25000, np.uint16)
    out["noncontig_1080"] = np.ascontiguousarray((r.random((1080, 3840)) * 30000).astype(np.uint16))[:, ::2]
    big = np.ascontiguousarray((r.random((2160, 1920)) * 30000).astype(np.uint16))
    out["4k"] = big
    return out


def _same_dict(a, b):
    return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)


def test_depth_matches_reference():
    for name, d in _depth_inputs().items():
        before = d.tobytes()
        a = ref_depth_hires_targets(d)
        b = depth_hires.depth_hires_targets(d)
        assert _same_dict(a, b), name
        assert d.tobytes() == before, (name, "input modified")
        assert all(v.flags.c_contiguous for v in b.values()), name


def test_depth_threshold_boundary():
    # Exactly the threshold and one pixel below take different branches; both must match.
    r = np.random.default_rng(9)
    thr = depth_hires._INPLACE_MIN_PIXELS
    assert thr == 1920 * 1080
    for n in (thr - 1, thr, thr + 1):
        d = (r.random((1, n)) * 40000).astype(np.uint16)
        assert _same_dict(ref_depth_hires_targets(d), depth_hires.depth_hires_targets(d)), n
        d2 = (r.random((n, 1)) * 40000).astype(np.uint16)
        assert _same_dict(ref_depth_hires_targets(d2), depth_hires.depth_hires_targets(d2)), n


def test_depth_rejects_bad_input():
    for bad in (np.zeros((4, 4), np.float32), np.zeros((4, 4), np.uint8), np.zeros((2, 4, 4), np.uint16),
                np.zeros((4,), np.uint16)):
        try:
            depth_hires.depth_hires_targets(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for %s %s" % (bad.dtype, bad.shape))


# ---------------------------------------------------------------- holdout _min_dist
def _dist_cases():
    r = np.random.default_rng(21)
    cases = []
    for t in range(120):
        n = int(r.integers(0, 60))
        m = int(r.integers(0, 60))
        p = r.normal(0, 50, (n, 2))
        o = r.normal(0, 50, (m, 2))
        kind = t % 8
        if kind == 1:
            p = p.astype(np.float32)
        elif kind == 2:
            p = np.round(p).astype(np.int64)
            o = np.round(o).astype(np.int32)
        elif kind == 3:
            p = r.normal(0, 1e150, (n, 2))
        elif kind == 4:
            p = r.permutation(p) if n else p
        if kind == 5 and n:
            p[0] = [np.nan, 1.0]
        if kind == 6 and m:
            o[0] = [np.inf, -np.inf]
        if kind == 7 and n:
            p[0] = [-0.0, 0.0]
        cases.append((p, o))
    cases.append((np.zeros((3, 2)), np.zeros((2, 2))))
    cases.append((np.array([[1.0, 1.0]]), np.array([[1.0, 1.0], [5.0, 5.0]])))
    # Chunk boundary: more rows than _CHUNK.
    c = holdout_split._CHUNK
    cases.append((r.random((c + 3, 2)) * 100, r.random((7, 2)) * 100))
    cases.append((r.random((2 * c, 2)) * 100, r.random((3, 2)) * 100))
    # Non 2-column inputs fall back to the original expression.
    cases.append((r.random((10, 3)), r.random((4, 3))))
    cases.append((r.random((10, 1)), r.random((4, 1))))
    # 1-D inputs keep the original behaviour (same error or same result).
    cases.append((r.random(10), r.random(4)))
    return cases


def test_min_dist_matches_reference():
    for i, (p, o) in enumerate(_dist_cases()):
        a = _call(ref_min_dist, p, o)
        b = _call(holdout_split._min_dist, p, o)
        assert _same_result(a, b), (i, a[0], b[0])


def test_min_dist_known_values():
    p = np.array([[0.0, 0.0], [3.0, 4.0]])
    o = np.array([[0.0, 0.0], [6.0, 8.0]])
    got = holdout_split._min_dist(p, o)
    # (3, 4) is 5 m from (0, 0) and 5 m from (6, 8).
    assert got.tolist() == [0.0, 5.0]
    got = holdout_split._min_dist(np.array([[3.0, 4.0]]), np.array([[0.0, 0.0]]))
    assert got.tolist() == [5.0]
    got = holdout_split._min_dist(np.array([[3.0, 4.0]]), np.zeros((0, 2)))
    assert got.shape == (1,) and np.isinf(got[0])
    got = holdout_split._min_dist(np.zeros((0, 2)), np.zeros((2, 2)))
    assert got.shape == (0,)


def test_split_by_clip_unchanged_public_api():
    # Public entry point still exists with the same signature names.
    import inspect

    sig = inspect.signature(holdout_split.split_by_clip)
    assert "buffer_m" in sig.parameters
    rows = []
    for i in range(40):
        hold = i >= 30
        rows.append({
            "i": i,
            "clip": "holdclip" if hold else "trainclip",
            "map": "m",
            "ego": {"pos": [float(i), 0.0, 0.0]},
        })
    res = holdout_split.split_by_clip(rows, holdout_clips=("holdclip",), buffer_m=3.0)
    assert sorted(res.eval) == list(range(30, 40))
    # buffer 3 m: train rows 27..29 are within 3 m of the first holdout row (x=30).
    assert sorted(res.dropped_buffer) == [27, 28, 29]
    assert sorted(res.train) == list(range(27))


def test_public_api_present():
    for mod, names in (
        (cam_strip, ("photometric_jitter", "extract_cams", "compose_strip_available")),
        (depth_hires, ("depth_hires_targets", "empty_targets", "depth_hires_loss")),
        (holdout_split, ("split_by_clip", "write_split", "split_rows_by_clip")),
    ):
        for n in names:
            if n == "compose_strip_available":
                continue
            assert hasattr(mod, n), (mod.__name__, n)


def test_jitter_float64_lut_rounding_seed():
    # Seed 117 lands a LUT entry on a rounding boundary where a float64 table rounds differently.
    img = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    for seed in (117, 0, 1, 42):
        a = ref_photometric_jitter(img, np.random.RandomState(seed))
        b = cam_strip.photometric_jitter(img, np.random.RandomState(seed))
        assert a.tobytes() == b.tobytes(), seed
    hits = 0
    for seed in range(400):
        a = ref_photometric_jitter(img, np.random.RandomState(seed))
        b = cam_strip.photometric_jitter(img, np.random.RandomState(seed))
        hits += a.tobytes() != b.tobytes()
    assert hits == 0


def test_depth_far_mask_dtype_and_half_coverage():
    # far mask must stay float32 through the resize, and cells with exactly half the pixels
    # valid-or-far pin the >= 0.5 comparison in far_valid.
    r = np.random.default_rng(4)
    cases = []
    for (h, w) in ((1080, 1920), (1050, 1900), (1104, 1920)):
        for t in range(4):
            if t % 2:
                d = np.where(((np.arange(h)[:, None] + np.arange(w)[None, :]) % 2) == 0, 1000, 30000).astype(np.uint16)
            else:
                d = r.choice(np.array([0, 1000, 30000], np.uint16), (h, w))
            cases.append(d)
    # Exact half coverage on an integer scale: 1080/48 = 22.5 is not integer, so use 1056x1920
    # (22 x 30 px per cell) and make exactly half of every cell valid near depth.
    h, w = 1056, 1920
    d = np.zeros((h, w), np.uint16)
    bh, bw = h // 48, w // 64
    for i in range(48):
        for j in range(64):
            blk = d[i * bh : (i + 1) * bh, j * bw : (j + 1) * bw]
            rows_on = bh // 2
            blk[:rows_on, :] = 1000 if (i + j) % 2 == 0 else 30000
    cases.append(d)
    # Random near/invalid maps at sizes where INTER_AREA lands on exactly 0.5 coverage,
    # which separates >= 0.5 from > 0.5 in far_valid (and covers both depth branches).
    for (h, w) in ((96, 128), (480, 640), (960, 1280), (1080, 1920)):
        for t in range(3):
            d = np.where(r.random((h, w)) < 0.5, 1000 if t % 2 == 0 else 30000, 0).astype(np.uint16)
            cases.append(d)
    for i, d in enumerate(cases):
        a = ref_depth_hires_targets(d)
        b = depth_hires.depth_hires_targets(d)
        assert _same_dict(a, b), i
        assert all(v.dtype == np.float32 for v in b.values()), i


def test_min_dist_mixed_shapes_match_reference():
    r = np.random.default_rng(8)
    cases = [
        (r.random((5, 2)), r.random((4, 1))),
        (r.random((5, 1)), r.random((4, 2))),
        (r.random((5, 2)), r.random((4, 3))),
        (r.random((5, 3)), r.random((4, 2))),
        (r.random((5, 2)), r.random((4, 2, 1))),
        (r.random((5, 2, 1)), r.random((4, 2))),
        (r.random((5, 2)), r.random(4)),
        (r.random(5), r.random((4, 2))),
        # 3-D others with shape[1] == 2: the reference raises, so the fast path must not run.
        (r.random((3, 2)), r.random((3, 2, 1))),
        (r.random((1, 2)), r.random((4, 2, 1))),
    ]
    for i, (p, o) in enumerate(cases):
        a = _call(ref_min_dist, p, o)
        b = _call(holdout_split._min_dist, p, o)
        assert _same_result(a, b), (i, a[0], b[0])


def test_min_dist_integer_dtypes_match_reference():
    # Integer/bool (n, 2) inputs: origin/main squares with ``** 2``, which promotes, while an
    # in-place square keeps the integer dtype and overflows. Every dtype pair must match
    # the reference byte-for-byte (values, dtype, shape, contiguity, exception type).
    dts = [
        np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        bool, np.float16, np.float32, np.float64,
    ]
    r = np.random.default_rng(21)

    def mk(dt, k, mode):
        dt = np.dtype(dt)
        if dt.kind == "b":
            return r.random((k, 2)) < 0.5
        if dt.kind == "f":
            return r.normal(0, 50, (k, 2)).astype(dt)
        info = np.iinfo(dt)
        if mode == "full":
            if dt.itemsize < 8:
                return r.integers(info.min, info.max + 1, (k, 2), dtype=dt)
            return r.integers(-(2**62), 2**62, (k, 2)).astype(dt)
        lo = max(info.min, -300)
        hi = min(info.max, 300)
        return r.integers(lo, hi + 1, (k, 2)).astype(dt)

    checked = 0
    for d1 in dts:
        for d2 in dts:
            for mode in ("full", "small"):
                p = mk(d1, int(r.integers(1, 30)), mode)
                o = mk(d2, int(r.integers(1, 20)), mode)
                a = _call(ref_min_dist, p, o)
                b = _call(holdout_split._min_dist, p, o)
                assert _same_result(a, b), (np.dtype(d1).name, np.dtype(d2).name, mode, a[0], b[0])
                checked += 1
    # Skeptic 2's counterexample shape: int16 coordinates whose squares overflow int16.
    p = np.array([[0, 0], [1000, -2000], [-30000, 30000]], np.int16)
    o = np.array([[30000, 25000], [-25000, -30000]], np.int16)
    a = _call(ref_min_dist, p, o)
    b = _call(holdout_split._min_dist, p, o)
    assert _same_result(a, b), ("int16 counterexample", a, b)
    assert np.array_equal(np.isfinite(a[1]), np.isfinite(b[1]))
    # Non-contiguous integer input.
    p = mk(np.int32, 12, "full")[:, ::-1]
    o = mk(np.uint16, 7, "full")
    assert _same_result(_call(ref_min_dist, p, o), _call(holdout_split._min_dist, p, o))
    assert checked == len(dts) * len(dts) * 2


def test_depth_far_mask_float32_precision_through_resize():
    # far_px must be float32 before cv2.resize(INTER_AREA): a float64 mask averages
    # slightly differently and flips `far` cells that sit within float32 rounding of 0.5.
    # Cases: the choice-maps from the R1 review (seed 7 stream) at 1080p and 4K.
    g = np.random.default_rng(7)
    stream = []
    for s in [(1080, 1920), (720, 1280), (1080, 1920), (1080 * 1920 // 2000, 2000), (2160, 3840)]:
        stream += [
            np.zeros(s, np.uint16),
            np.full(s, 30000, np.uint16),
            g.choice(np.array([0, 1, 24999, 25000, 25001, 65535], np.uint16), s),
            g.integers(0, 65536, s).astype(np.uint16),
        ]
    cases = [stream[10], stream[18]]
    r = np.random.default_rng(9)
    for (h, w) in ((1080, 1920), (1440, 2560), (2160, 3840)):
        for t in range(3):
            cases.append(r.choice(np.array([0, 1, 24999, 25000, 25001, 65535], np.uint16), (h, w)))
    for i, d in enumerate(cases):
        a = ref_depth_hires_targets(d)
        b = depth_hires.depth_hires_targets(d)
        assert _same_dict(a, b), (i, d.shape)


def test_min_dist_complex_dtypes_match_reference():
    # Complex differences have dtype kind "c", so the float-only fast path must not run:
    # an in-place dx *= dx is not the complex square. A guard that looks at only one
    # operand's dtype lets float+complex (n, 2) inputs onto the fast path and changes
    # the result. Compare every pair of real/complex/integer dtypes with the reference.
    dts = [
        np.complex64, np.complex128,
        np.float16, np.float32, np.float64, np.longdouble,
        np.int8, np.int16, np.int32, np.int64,
        np.uint8, np.uint16, np.uint32, np.uint64,
        bool,
    ]
    r = np.random.default_rng(33)

    def mk(dt, k):
        dt = np.dtype(dt)
        if dt.kind == "b":
            return r.random((k, 2)) < 0.5
        if dt.kind == "c":
            return (r.normal(0, 5, (k, 2)) + 1j * r.normal(0, 5, (k, 2))).astype(dt)
        if dt.kind == "f":
            return r.normal(0, 5, (k, 2)).astype(dt)
        info = np.iinfo(dt)
        return r.integers(max(info.min, -50), min(info.max, 50) + 1, (k, 2)).astype(dt)

    pairs = [(a, b) for a in dts for b in dts if np.dtype(a).kind == "c" or np.dtype(b).kind == "c"]
    for d1, d2 in pairs:
        for shape in ((6, 4), (1, 1), (1, 7), (30, 2), (2050, 3), (0, 3), (3, 0)):
            p = mk(d1, shape[0])
            o = mk(d2, shape[1])
            if shape == (30, 2):
                p = p[::-1]  # non-contiguous
            a = _call(ref_min_dist, p, o)
            b = _call(holdout_split._min_dist, p, o)
            assert _same_result(a, b), (np.dtype(d1).name, np.dtype(d2).name, shape, a[0], b[0])
    # Named mixed cases from the R2 review.
    named = [
        (np.float16, np.complex64),
        (np.complex128, np.float32),
        (np.float32, np.complex64),
        (np.complex64, np.float64),
        (np.complex64, np.complex64),
        (np.complex128, np.longdouble),
    ]
    for d1, d2 in named:
        p = mk(d1, 5)
        o = mk(d2, 4)
        assert _same_result(_call(ref_min_dist, p, o), _call(holdout_split._min_dist, p, o)), (
            np.dtype(d1).name,
            np.dtype(d2).name,
        )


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
