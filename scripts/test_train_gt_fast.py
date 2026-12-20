#!/usr/bin/env python3
"""Round C: ``train_gt_from_raw`` costs the same work whatever the palette size.

What the function has to guarantee (first principles):

1. Output dict, keys, dtypes, shapes and bytes are identical to the algorithm
   main shipped through 6bbddf0 (frozen below as ``_ref_train_gt``), for every
   input that version accepts, except one deliberate change: depth encoding
   follows depth-sentinel 91cc1fd (NaN, +/-inf and negative depth -> 0 =
   unknown, never the 65535 far-plane clamp); the reference carries 91cc1fd's
   depth lines verbatim. That includes NaN/inf depth, off-palette
   colours, duplicate palette colours (the later class id wins), more than
   255 classes (ids clamp at 255), 3- or 4-channel and non-contiguous
   annotations, and non-uint8 annotation arrays.
2. Bad palettes raise where main raised. The caller counts that as a soft
   decode failure.
3. Input buffers are never written to, because they are shmem or snapshot
   copies.
4. Safe to call from the parallel fetch pool's threads.
5. Speed property: the number of full-frame passes does not grow with the
   palette size, and depth allocates no float64 temporaries beyond the one
   working copy.

5 fails on main, where there is one ``key == colour`` pass per class and
nan_to_num/rint/clip copies. 1-4 pin that the fast path changes nothing.
Speed is shown only by the IQU45 live A/B, never by this box test.

Also pinned here, with a mutant that must fail: in-place palette mutation
does not keep a stale LUT (the cache key is an immutable snapshot of the
colour contents); the cached LUT is read-only and untorn under 8 threads;
non-contiguous / 3-channel annotations use the explicit packing fallback.
"""
from __future__ import annotations

import sys
import threading
import tracemalloc
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data import raw_frames  # noqa: E402
from python.data.raw_frames import DEPTH_CM_MAX, _plane, sem_class_ids, train_gt_from_raw  # noqa: E402


def _ref_train_gt(cam_id: str, cam: Any, raw: Any) -> dict[str, np.ndarray]:
    """Reference ``train_gt_from_raw`` (reference only): main 6bbddf0 with the depth
    lines of depth-sentinel 91cc1fd (NaN/+-inf -> 0, see ``_REF_DEPTH_LINES``).
    Everything else is verbatim main 6bbddf0 (the slow per-class sem loop)."""
    if not isinstance(raw, Mapping):
        return {}
    res = getattr(cam, "resolution", None)
    try:
        w, h = int(res[0]), int(res[1])
    except Exception:
        return {}
    out: dict[str, np.ndarray] = {}
    if getattr(cam, "is_render_depth", False):
        depth = _plane(raw.get("depth"), np.float32, (h, w))
        if depth is not None:
            far = float((getattr(cam, "near_far_planes", None) or (0.0, 0.0))[1])
            # Verbatim from depth-sentinel 91cc1fd (python/data/raw_frames.py, train_gt_from_raw).
            with np.errstate(invalid="ignore", over="ignore"):
                cm = np.where(np.isfinite(depth), depth.astype(np.float64) * far * 100.0, 0.0)
            out[f"{cam_id}_depth"] = np.clip(np.rint(cm), 0, DEPTH_CM_MAX).astype(np.uint16)
    if getattr(cam, "is_render_annotations", False):
        ann = raw.get("annotation")
        arr = None
        if isinstance(ann, np.ndarray) and ann.ndim == 3:
            arr = ann
        elif ann is not None:
            arr = _plane(ann, np.uint8, (h, w, 4))
        if arr is not None:
            rgb = arr[..., :3].astype(np.int32)
            key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
            sem = np.zeros(key.shape, dtype=np.uint8)
            palette = dict(getattr(cam, "gvd_sem_palette", None) or {})
            for name, cid in sem_class_ids(palette).items():
                r, g, b = (int(v) for v in list(palette[name])[:3])
                sem[key == ((r << 16) | (g << 8) | b)] = min(cid, 255)
            out[f"{cam_id}_sem"] = sem
    return out


class _Cam:
    def __init__(self, w: int, h: int, palette: Any, far: float = 1000.0, depth: bool = True, ann: bool = True):
        self.resolution = (w, h)
        self.near_far_planes = (0.05, far)
        self.is_render_depth = depth
        self.is_render_annotations = ann
        self.gvd_sem_palette = palette


def _palette(rng: np.random.Generator, n: int) -> dict[str, tuple[int, int, int]]:
    cols = rng.integers(0, 256, (n, 3))
    return {f"class_{i:03d}": (int(c[0]), int(c[1]), int(c[2])) for i, c in enumerate(cols)}


def _ann(rng: np.random.Generator, w: int, h: int, palette: Mapping[str, Any], noise: float = 0.2) -> np.ndarray:
    cols = np.array([list(v)[:3] for v in palette.values()] or [[0, 0, 0]], dtype=np.uint8)
    pick = rng.integers(0, len(cols), (h, w))
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = cols[pick]
    off = rng.random((h, w)) < noise
    out[off, :3] = rng.integers(0, 256, (int(off.sum()), 3), dtype=np.uint8)
    out[..., 3] = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return out


def _depth(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    d = rng.random((h, w), dtype=np.float32) * np.float32(1.5) - np.float32(0.2)
    flat = d.reshape(-1)
    k = max(1, flat.size // 50)
    flat[rng.integers(0, flat.size, k)] = np.nan
    flat[rng.integers(0, flat.size, k)] = np.inf
    flat[rng.integers(0, flat.size, k)] = -np.inf
    flat[rng.integers(0, flat.size, k)] = np.float32(3.4e38)
    flat[:4] = (np.float32(0.0065535), np.float32(0.00655355), np.float32(-0.0), np.float32(5e-6))
    return d


def _same(a: dict, b: dict, what: str) -> None:
    assert set(a) == set(b), (what, sorted(a), sorted(b))
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, (what, k, a[k].dtype, b[k].dtype)
        assert a[k].tobytes() == b[k].tobytes(), (what, k)


def _both(cam: _Cam, raw: Any, what: str) -> dict:
    ref = _ref_train_gt("main", cam, raw)
    got = train_gt_from_raw("main", cam, raw)
    _same(got, ref, what)
    return got


def check_byte_identical_random() -> None:
    rng = np.random.default_rng(1234)
    for trial in range(40):
        w, h = int(rng.integers(1, 97)), int(rng.integers(1, 61))
        pal = _palette(rng, int(rng.integers(0, 40)))
        far = float(rng.choice([1.0, 50.0, 300.0, 1000.0, 2000.0, 0.0]))
        cam = _Cam(w, h, pal, far=far)
        d, a = _depth(rng, w, h), _ann(rng, w, h, pal)
        _both(cam, {"depth": d, "annotation": a}, f"arrays {trial}")
        _both(cam, {"depth": d.tobytes(), "annotation": a.tobytes()}, f"bytes {trial}")
        _both(cam, {"depth": bytearray(d.tobytes()), "annotation": memoryview(a.tobytes())}, f"buffers {trial}")
        _both(cam, {"depth": np.frombuffer(d.tobytes(), np.uint8), "annotation": a.reshape(-1)}, f"flat {trial}")
    w, h = 640, 480
    pal = _palette(rng, 30)
    _both(_Cam(w, h, pal), {"depth": _depth(rng, w, h), "annotation": _ann(rng, w, h, pal)}, "640x480")
    print("byte-identical vs main on random arrays, bytes, buffers, flat views, 640x480")


def check_byte_identical_edges() -> None:
    rng = np.random.default_rng(7)
    w, h = 32, 24
    a = _ann(rng, w, h, {"x": (1, 2, 3)})
    # Duplicate colours: the later sorted name wins, as main's loop did.
    dup = {"b": (10, 20, 30), "a": (10, 20, 30), "c": (1, 2, 3), "d": (1, 2, 3)}
    a2 = a.copy()
    a2[: h // 2, :, :3] = (10, 20, 30)
    got = _both(_Cam(w, h, dup), {"annotation": a2}, "duplicates")
    assert int(got["main_sem"][0, 0]) == sem_class_ids(dup)["b"]
    # More than 255 classes: ids clamp at 255.
    big = _palette(rng, 300)
    got = _both(_Cam(w, h, big), {"annotation": _ann(rng, w, h, big, noise=0.0)}, ">255 classes")
    assert int(got["main_sem"].max()) == 255
    # RGBA / list palette values, out-of-range and negative components (main's packed key).
    odd = {"rgba": [5, 6, 7, 255], "list": [9, 9, 9], "g256": (1, 256, 3), "neg": (-1, 0, 0),
           "huge": (1 << 30, 0, 0), "np": (np.uint8(4), np.int64(4), np.float64(4.0))}
    a3 = a.copy()
    a3[0, :4, :3] = ((5, 6, 7), (9, 9, 9), (2, 0, 3), (4, 4, 4))
    _both(_Cam(w, h, odd), {"annotation": a3}, "odd palette values")
    # Empty / None palette, no palette attribute.
    _both(_Cam(w, h, {}), {"annotation": a}, "empty palette")
    _both(_Cam(w, h, None), {"annotation": a}, "None palette")
    # 3-channel, non-contiguous, transposed-strides, non-uint8 annotation arrays.
    _both(_Cam(w, h, odd), {"annotation": np.ascontiguousarray(a3[..., :3])}, "rgb 3ch")
    wide = np.zeros((h, w * 2, 4), np.uint8)
    wide[:, ::2] = a3
    _both(_Cam(w, h, odd), {"annotation": wide[:, ::2]}, "strided")
    _both(_Cam(w, h, odd), {"annotation": np.asfortranarray(a3)}, "fortran")
    _both(_Cam(w, h, odd), {"annotation": a3.astype(np.uint16) * 3}, "uint16 ann")
    _both(_Cam(w, h, odd), {"annotation": a3.astype(np.float32) + 0.7}, "float ann")
    # Short or missing planes, flags off, bad inputs.
    _both(_Cam(w, h, odd), {"depth": b"\x00" * 7, "annotation": b"\x00" * 9}, "short")
    _both(_Cam(w, h, odd, depth=False), {"depth": _depth(rng, w, h), "annotation": a}, "depth off")
    _both(_Cam(w, h, odd, ann=False), {"depth": _depth(rng, w, h), "annotation": a}, "ann off")
    _both(_Cam(w, h, odd), {}, "no planes")
    _both(_Cam(w, h, odd), None, "raw None")
    bad = _Cam(w, h, odd)
    bad.resolution = "bad"
    _both(bad, {"annotation": a}, "bad resolution")
    depth64 = _depth(rng, w, h).astype(np.float64)
    _both(_Cam(w, h, odd), {"depth": depth64}, "float64 depth")
    print("byte-identical vs main on duplicates, >255 classes, odd palettes, odd layouts, flags")


_REF_SHA = "91cc1fd"


def _depth_adversarial(rng: np.random.Generator, w: int, h: int) -> list[np.ndarray]:
    """Depth planes that hit every encoder branch (float32, (h, w))."""
    n = h * w
    one = np.float32
    specials = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, -1e-9, 1.0, 1.0000001, 1.5, 3.4e38,
                         -3.4e38, 0.0065535, 0.00655355, 5e-6, 0.375, 0.99999994], dtype=np.float32)
    out = []
    out.append(np.resize(specials, n).reshape(h, w))                      # every special, tiled
    out.append(np.full((h, w), np.nan, np.float32))                       # all NaN
    out.append(np.full((h, w), np.inf, np.float32))                       # all +inf
    out.append(np.full((h, w), -np.inf, np.float32))                      # all -inf
    out.append(np.full((h, w), -0.5, np.float32))                         # all negative
    out.append(np.zeros((h, w), np.float32))                              # all 0
    out.append(np.full((h, w), one(1.0), np.float32))                     # far-plane pixel
    out.append(np.full((h, w), one(2.0), np.float32))                     # > far
    out.append(rng.random((h, w), dtype=np.float32))                      # plain [0,1)
    out.append((rng.random((h, w), dtype=np.float32) * one(3.0) - one(1.0)))
    rnd = rng.random((h, w), dtype=np.float32)
    rnd.reshape(-1)[rng.integers(0, n, max(1, n // 7))] = np.nan
    rnd.reshape(-1)[rng.integers(0, n, max(1, n // 7))] = np.inf
    rnd.reshape(-1)[rng.integers(0, n, max(1, n // 7))] = -np.inf
    out.append(rnd)
    big = np.zeros((h, 2 * w), np.float32)                                # non-contiguous views
    big[:, ::2] = out[0]
    out.append(big[:, ::2])
    out.append(np.asfortranarray(out[-3]))
    out.append(out[0].T.copy().T)                                         # transposed strides
    return out


def _depth_cases(rng: np.random.Generator) -> list[tuple[str, int, int, float, Any]]:
    cases = []
    for far in (300.0, 800.0, 1000.0, 655.35, 100.0, 0.0, -300.0):        # main 300 m, narrow 800 m, ...
        for (w, h) in ((1, 1), (7, 5), (64, 48)):
            for i, d in enumerate(_depth_adversarial(rng, w, h)):
                cases.append((f"far={far} {w}x{h} adv{i}", w, h, far, d))
    return cases


def _encode_both(ref_fn: Any, label: str, cases: list) -> int:
    n = 0
    for what, w, h, far, d in cases:
        cam = _Cam(w, h, {}, far=far, ann=False)
        for form, raw_depth in (("array", d), ("bytes", np.ascontiguousarray(d).tobytes())):
            raw = {"depth": raw_depth}
            before = None if not isinstance(raw_depth, np.ndarray) else raw_depth.copy()
            got = train_gt_from_raw("main", cam, raw)
            ref = ref_fn("main", cam, raw)
            _same(got, ref, f"{label} {what} {form}")
            if before is not None:
                assert np.array_equal(before, raw_depth, equal_nan=True), ("input mutated", what)
            n += 1
    return n


def check_depth_equals_91cc1fd_reference() -> None:
    """Our in-place depth path == 91cc1fd's encoder (verbatim lines in ``_ref_train_gt``)."""
    rng = np.random.default_rng(91)
    cases = _depth_cases(rng)
    n = _encode_both(_ref_train_gt, "vendored 91cc1fd", cases)
    # Semantics the sentinel exists for, asserted directly (not only via the reference).
    for far in (300.0, 800.0):
        cam = _Cam(4, 1, {}, far=far, ann=False)
        d = np.array([[np.nan, np.inf, -np.inf, -0.25]], np.float32)
        got = train_gt_from_raw("main", cam, {"depth": d})["main_depth"]
        assert got.tolist() == [[0, 0, 0, 0]], (far, got)          # unknown, not 65535
        far_px = np.array([[1.0, 2.0, 0.0, 0.5]], np.float32)
        got = train_gt_from_raw("main", cam, {"depth": far_px})["main_depth"]
        exp_far = min(int(round(far * 100)), DEPTH_CM_MAX)
        assert got.tolist() == [[exp_far, DEPTH_CM_MAX if far * 200 >= DEPTH_CM_MAX else int(far * 200), 0,
                                 min(int(far * 50), DEPTH_CM_MAX)]], (far, got)
    print(f"depth == {_REF_SHA} vendored reference over {n} adversarial/random cases (main 300 m, narrow 800 m, ...)")


def _old_encoder(cam_id: str, cam: Any, raw: Any) -> dict[str, np.ndarray]:
    """Mutant: the pre-91cc1fd encoder (NaN/+inf -> 65535). Must NOT equal the reference."""
    far = float(cam.near_far_planes[1])
    depth = _plane(raw.get("depth"), np.float32, cam.resolution[::-1])
    cm = np.nan_to_num(depth.astype(np.float64) * far * 100.0, nan=DEPTH_CM_MAX, posinf=DEPTH_CM_MAX)
    return {f"{cam_id}_depth": np.clip(np.rint(cm), 0, DEPTH_CM_MAX).astype(np.uint16)}


def check_equivalence_catches_old_nan_encoding() -> None:
    cases = _depth_cases(np.random.default_rng(91))
    try:
        _encode_both(_old_encoder, "mutant", cases)
    except AssertionError:
        print("mutant (nan/posinf -> DEPTH_CM_MAX) is caught by the equivalence cases")
        return
    raise AssertionError("old NaN->65535 encoder passed the equivalence cases: they prove nothing")


def _git_reference_module() -> Any | None:
    """91cc1fd's raw_frames.py via ``git show``; None when git or the object is unavailable."""
    import importlib.util
    import subprocess
    try:
        src = subprocess.run(["git", "show", f"{_REF_SHA}:python/data/raw_frames.py"], cwd=str(ROOT),
                             capture_output=True, check=True, timeout=60).stdout.decode("utf-8")
    except Exception:
        return None
    spec = importlib.util.spec_from_loader("_raw_frames_ref_91cc1fd", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, f"<git:{_REF_SHA}:raw_frames.py>", "exec"), mod.__dict__)
    return mod


def check_depth_equals_git_show_module() -> None:
    mod = _git_reference_module()
    if mod is None:
        print(f"SKIP depth vs git show {_REF_SHA}: git or the object is not available (vendored reference ran)")
        return
    n = _encode_both(mod.train_gt_from_raw, f"git show {_REF_SHA}", _depth_cases(np.random.default_rng(92)))
    print(f"depth == git show {_REF_SHA}:python/data/raw_frames.py over {n} cases")


def check_bad_palette_raises_like_main() -> None:
    a = np.zeros((4, 4, 4), np.uint8)
    for pal in ({"short": (1, 2)}, {"text": ("r", "g", "b")}, {"none": None}):
        errs = []
        for fn in (_ref_train_gt, train_gt_from_raw):
            try:
                fn("main", _Cam(4, 4, pal), {"annotation": a})
            except Exception as exc:  # noqa: BLE001 - comparing classes
                errs.append(type(exc))
            else:
                errs.append(None)
        assert errs[0] is not None and errs[0] == errs[1], (pal, errs)
    print("bad palettes raise the same exception class as main")


def check_inputs_not_mutated() -> None:
    rng = np.random.default_rng(3)
    w, h = 64, 48
    pal = _palette(rng, 30)
    d, a = _depth(rng, w, h), _ann(rng, w, h, pal)
    d0, a0 = d.copy(), a.copy()
    pal0 = dict(pal)
    for _ in range(3):
        train_gt_from_raw("main", _Cam(w, h, pal), {"depth": d, "annotation": a})
        d64 = d.astype(np.float64)
        d640 = d64.copy()
        train_gt_from_raw("main", _Cam(w, h, pal), {"depth": d64, "annotation": a})
        assert d64.tobytes() == d640.tobytes()
    assert d.tobytes() == d0.tobytes() and a.tobytes() == a0.tobytes() and pal == pal0
    print("depth/annotation buffers and palette unchanged after decode")


def check_threads_match_serial() -> None:
    rng = np.random.default_rng(11)
    w, h = 160, 120
    pals = [_palette(rng, 30), _palette(rng, 5), _palette(rng, 30)]
    jobs = [(_Cam(w, h, pals[i % 3]), {"depth": _depth(rng, w, h), "annotation": _ann(rng, w, h, pals[i % 3])})
            for i in range(16)]
    want = [_ref_train_gt("main", c, r) for c, r in jobs]
    got: list[Any] = [None] * len(jobs)
    errors: list[BaseException] = []

    def run(i: int) -> None:
        try:
            for _ in range(5):
                got[i] = train_gt_from_raw("main", *jobs[i])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    for i in range(len(jobs)):
        _same(got[i], want[i], f"thread {i}")
    print("16 threads x 3 palettes == serial main")


class _Counted(np.ndarray):
    """Counts ufunc calls that touch a full annotation frame."""

    calls = 0
    min_size = 0

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if any(isinstance(x, np.ndarray) and x.size >= _Counted.min_size for x in inputs):
            _Counted.calls += 1
        args = [x.view(np.ndarray) if isinstance(x, _Counted) else x for x in inputs]
        if "out" in kwargs:
            kwargs["out"] = tuple(o.view(np.ndarray) if isinstance(o, _Counted) else o for o in kwargs["out"])
        res = getattr(ufunc, method)(*args, **kwargs)
        # Keep counting what is derived from the frame (main's ``key`` is).
        return res.view(_Counted) if isinstance(res, np.ndarray) and "out" not in kwargs else res


def _sem_passes(n_classes: int) -> int:
    rng = np.random.default_rng(5)
    w, h = 64, 48
    pal = _palette(rng, n_classes)
    a = _ann(rng, w, h, pal).view(_Counted)
    _Counted.min_size = w * h
    _Counted.calls = 0
    train_gt_from_raw("main", _Cam(w, h, pal, depth=False), {"annotation": a})
    return _Counted.calls


def check_sem_passes_do_not_grow_with_palette() -> None:
    few, many = _sem_passes(1), _sem_passes(200)
    assert many == few, f"full-frame sem passes grow with palette size: 1 class {few}, 200 classes {many}"
    print(f"sem full-frame passes: 1 class {few}, 200 classes {many} (palette-size independent)")


def check_depth_one_float64_working_copy() -> None:
    w, h = 320, 240
    d = _depth(np.random.default_rng(9), w, h)
    cam = _Cam(w, h, {}, ann=False)
    train_gt_from_raw("main", cam, {"depth": d})  # warm caches/imports
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        train_gt_from_raw("main", cam, {"depth": d})
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    f64 = w * h * 8
    out16 = w * h * 2
    # One float64 working copy + the uint16 output + nan_to_num's three bool
    # masks (nan / +inf / -inf, 1 B/px each) + slack. Main peaks near 3 float64 frames.
    limit = f64 + out16 + 3 * w * h + 64 * 1024
    assert peak <= limit, f"depth decode peak {peak} B > {limit} B (one float64 copy is {f64} B)"
    print(f"depth decode peak {peak} B <= {limit} B (single float64 working copy)")


def check_lut_cache_bounded() -> None:
    info = getattr(raw_frames, "_sem_lut", None)
    assert info is not None and hasattr(info, "cache_info"), "raw_frames._sem_lut (lru_cache) missing"
    maxsize = info.cache_info().maxsize
    assert maxsize is not None and maxsize <= 4, maxsize
    print(f"sem LUT cache bounded (maxsize {maxsize}, 16 MiB each at most)")



def check_inplace_palette_mutation_matches_main() -> None:
    """Mutating palette colours in place must not keep a stale LUT.

    The cache key is a freshly built tuple of (packed rgb, cid) ints, not the
    palette object. After an in-place write to a colour list or ndarray,
    decode must still match main's frozen algorithm.
    """
    w, h = 16, 8
    pal = {"car": [200, 10, 10], "road": [10, 20, 30]}
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3] = (10, 20, 30)
    a[0, :2, :3] = (200, 10, 10)
    cam = _Cam(w, h, pal, depth=False)
    got = _both(cam, {"annotation": a}, "list palette before inplace mutation")
    assert int(got["main_sem"][1, 0]) == sem_class_ids(pal)["road"]
    assert int(got["main_sem"][0, 0]) == sem_class_ids(pal)["car"]

    # Same dict, same list objects, new RGB. Old road colour is now unknown.
    pal["road"][:] = [1, 2, 3]
    a2 = a.copy()
    a2[2, :3, :3] = (1, 2, 3)
    got = _both(cam, {"annotation": a2}, "list palette after inplace mutation")
    assert int(got["main_sem"][1, 0]) == 0
    assert int(got["main_sem"][2, 0]) == sem_class_ids(pal)["road"]
    assert int(got["main_sem"][0, 0]) == sem_class_ids(pal)["car"]

    pal_np = {
        "car": np.array([200, 10, 10], dtype=np.int32),
        "road": np.array([10, 20, 30], dtype=np.int32),
    }
    cam_np = _Cam(w, h, pal_np, depth=False)
    _both(cam_np, {"annotation": a}, "ndarray palette before inplace mutation")
    pal_np["road"][...] = [1, 2, 3]
    _both(cam_np, {"annotation": a2}, "ndarray palette after inplace mutation")
    print("in-place palette mutation still matches main (list and ndarray values)")


def check_stale_key_mutant_is_caught() -> None:
    """The in-place mutation test fails if the LUT is cached without snapshotting colours.

    Mutant key: ``(sorted name, id(value))`` — stable under in-place writes to
    the value object. After mutating a colour list, the mutant reuses the
    stale LUT and diverges from main. That is the fail-first for the key.
    """
    w, h = 16, 8
    pal = {"car": [200, 10, 10], "road": [10, 20, 30]}
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3] = (10, 20, 30)
    a[0, :2, :3] = (200, 10, 10)
    cam = _Cam(w, h, pal, depth=False)
    ref_before = _ref_train_gt("main", cam, {"annotation": a})

    stale: dict[tuple[tuple[str, int], ...], np.ndarray] = {}

    def stale_sem_ids(arr: np.ndarray, palette: Mapping[str, Any]) -> np.ndarray:
        key = tuple((n, id(palette[n])) for n in sorted(palette))
        if key not in stale:
            stale[key] = raw_frames._sem_lut(raw_frames._palette_keys(palette))
        lut = stale[key]
        idx = arr.view("<u4")[..., 0] & np.uint32(0xFFFFFF)
        return np.take(lut, idx)

    got_before = stale_sem_ids(a, pal)
    assert got_before.tobytes() == ref_before["main_sem"].tobytes()

    pal["road"][:] = [1, 2, 3]
    a2 = a.copy()
    a2[2, :3, :3] = (1, 2, 3)
    ref_after = _ref_train_gt("main", cam, {"annotation": a2})
    got_after = stale_sem_ids(a2, pal)
    assert got_after.tobytes() != ref_after["main_sem"].tobytes(), (
        "stale-key mutant unexpectedly matched main; the mutation test would not catch it"
    )
    _same(train_gt_from_raw("main", cam, {"annotation": a2}), ref_after, "real path after mutation")
    print("stale-key mutant diverges from main after in-place palette mutation (test catches it)")


def check_lut_is_readonly_and_untorn_under_threads() -> None:
    """Cached LUTs are write=False; 8 threads never see a half-built LUT."""
    pal = {"a": (1, 2, 3), "b": (4, 5, 6), "c": (7, 8, 9)}
    keys = raw_frames._palette_keys(pal)
    raw_frames._sem_lut.cache_clear()

    ref = np.zeros(1 << 24, dtype=np.uint8)
    for key, cid in keys:
        if 0 <= key < (1 << 24):
            ref[((key >> 16) & 0xFF) | (key & 0xFF00) | ((key & 0xFF) << 16)] = cid

    n = 8
    luts: list[Any] = [None] * n
    errors: list[BaseException] = []
    barrier = threading.Barrier(n)

    def run(i: int) -> None:
        try:
            barrier.wait(timeout=5)
            lut = raw_frames._sem_lut(keys)
            luts[i] = lut
            if int(lut[0]) != 0:
                raise AssertionError("index 0 must be unknown=0")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    for i, lut in enumerate(luts):
        assert lut is not None
        assert lut.dtype == np.uint8 and lut.shape == (1 << 24,)
        assert not lut.flags.writeable, f"thread {i} LUT is writable"
        assert lut.tobytes() == ref.tobytes(), f"thread {i} LUT bytes differ from a fully built LUT"
        try:
            lut[0] = 1
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError(f"thread {i} cached LUT accepted a write")
    hit = raw_frames._sem_lut(keys)
    assert not hit.flags.writeable
    try:
        hit[0] = 1
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("cached LUT hit accepted a write")
    print("cached LUT is read-only; 8 threads all saw a fully built LUT")


def check_noncontiguous_fallback() -> None:
    """Non-contiguous / 3-channel annotations use the explicit packing path.

    Pass: those layouts are byte-identical to main on this branch.
    Fail-first: a mutant that drops the fallback and always takes the
    C-contiguous ``uint32`` view raises or mismatches on fortran and 3-channel
    inputs (the view is illegal there). Horizontal 4-channel stride can still
    view correctly, so the mutant is judged on fortran + 3ch layouts.
    """
    rng = np.random.default_rng(7)
    w, h = 32, 24
    pal = {"rgba": [5, 6, 7, 255], "list": [9, 9, 9], "other": [4, 4, 4]}
    a = _ann(rng, w, h, pal)
    wide = np.zeros((h, w * 2, 4), np.uint8)
    wide[:, ::2] = a
    layouts = {
        "strided": wide[:, ::2],
        "fortran": np.asfortranarray(a),
        "rgb 3ch": np.ascontiguousarray(a[..., :3]),
        "strided 3ch": wide[:, ::2, :3],
    }
    cam = _Cam(w, h, pal, depth=False)
    for name, arr in layouts.items():
        assert not (arr.shape[-1] == 4 and arr.flags.c_contiguous), (name, arr.shape, arr.flags.c_contiguous)
        _both(cam, {"annotation": arr}, name)

    def dropped_fallback(arr: np.ndarray, palette: Mapping[str, Any]) -> np.ndarray:
        # Mutant: no explicit packing path — always the contiguous uint32 view.
        keys = raw_frames._palette_keys(palette)
        idx = arr.view("<u4")[..., 0] & np.uint32(0xFFFFFF)
        return np.take(raw_frames._sem_lut(keys), idx)

    failed: list[tuple[str, str]] = []
    for name, arr in layouts.items():
        ref = _ref_train_gt("main", cam, {"annotation": arr})
        try:
            got = dropped_fallback(arr, pal)
        except Exception as exc:  # noqa: BLE001 - mutant is expected to blow up
            failed.append((name, type(exc).__name__))
            continue
        if got.tobytes() != ref["main_sem"].tobytes():
            failed.append((name, "mismatch"))
    must_fail = {"fortran", "rgb 3ch", "strided 3ch"}
    failed_names = {n for n, _ in failed}
    missing = must_fail - failed_names
    assert not missing, f"dropped-fallback mutant unexpectedly matched main on {sorted(missing)}"
    shown = ", ".join(f"{n} ({k})" for n, k in failed if n in must_fail)
    print(f"noncontiguous fallback matches main; dropped-fallback mutant fails on {shown}")


def main() -> None:
    check_byte_identical_random()
    check_byte_identical_edges()
    check_depth_equals_91cc1fd_reference()
    check_equivalence_catches_old_nan_encoding()
    check_depth_equals_git_show_module()
    check_bad_palette_raises_like_main()
    check_inputs_not_mutated()
    check_threads_match_serial()
    check_inplace_palette_mutation_matches_main()
    check_stale_key_mutant_is_caught()
    check_lut_is_readonly_and_untorn_under_threads()
    check_noncontiguous_fallback()
    failures = []
    for check in (check_sem_passes_do_not_grow_with_palette, check_depth_one_float64_working_copy, check_lut_cache_bounded):
        try:
            check()
        except AssertionError as exc:
            failures.append(f"FAIL {check.__name__}: {exc}")
            print(failures[-1])
    if failures:
        raise SystemExit(1)
    print("train_gt fast ok")


if __name__ == "__main__":
    main()
