#!/usr/bin/env python3
"""Breaker (swarm-4) adversarial props for --cam-fetch-threads / strided sig / fused BGR (#311).

Spec + gate: /workspace/shared-cache/gvd-cam-fetch-parallel.md. CPU only, stub frames.

    test_cam_fetch_props.py            # all strict checks; exit 1 if any FAIL
    test_cam_fetch_props.py --xfail    # also run the documented expected-fail checks (counterexamples)
    test_cam_fetch_props.py --harness --root R --spec JSON   # internal: dump one rig run of tree R

Env: CAMFETCH_SRC_ROOT (tree under test, default this repo), CAMFETCH_MAIN_TREE (old main tree for
the vs-main checks; default: `git archive` of merge-base(HEAD, origin/main) into a temp dir),
CAMFETCH_EXAMPLES (hypothesis max_examples scale, default 1.0), CAMFETCH_SKIP_MAIN=1 (skip vs-main).
Output lines: PASS/FAIL/XFAIL/XPASS <check>; last line `failed=N`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("CAMFETCH_SRC_ROOT") or HERE_ROOT).resolve()
PY = sys.executable


def _paths(root: Path) -> None:
    for p in (str(root / "scripts"), str(root)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


if "--harness" not in sys.argv:
    _paths(ROOT)

import numpy as np  # noqa: E402

CIDS = ("main", "narrow", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")
GT_CIDS = ("main", "rear")
_TL = threading.local()


# ------------------------------------------------------------------ rig (shared by harness + in-process)

class Clock:
    """perf_counter/monotonic/time depend only on (tick, cam index, call index inside that cam's fetch)."""

    def __init__(self) -> None:
        self.tick = 0

    def _v(self, kind: int) -> float:
        cid = getattr(_TL, "cid", None)
        if cid is None:
            return 5000.0 + self.tick + kind * 1e-5
        k = _TL.k
        _TL.k += 1
        return 5000.0 + self.tick + (CIDS.index(cid) + 1) * 0.01 + k * 1e-4 + kind * 1e-6

    def perf_counter(self) -> float:
        return self._v(1)

    def monotonic(self) -> float:
        return self._v(2)

    def time(self) -> float:
        return 1.8e9 + self._v(3)

    @staticmethod
    def sleep(s: float) -> None:
        time.sleep(s)


class Boom(RuntimeError):
    pass


class StubCam:
    def __init__(self, cid: str, idx: int, w: int, h: int, seed: int, mode: str) -> None:
        self.name = f"gvd_collect_{cid}"
        self.cid, self.idx = cid, idx
        self.resolution = (w, h)
        gt = cid in GT_CIDS
        self.is_render_depth = gt
        self.is_render_annotations = gt
        self.near_far_planes = (0.05, 300.0)
        self.gvd_sem_palette = {"road": (128, 64, 128), "car": (0, 0, 142)}
        self.seed, self.mode = seed, mode
        self.rgba = np.random.default_rng(seed * 101 + idx).integers(1, 256, size=(h, w, 4), dtype=np.uint8)
        self.tick = 0
        self.fail = None  # (kind, exc)
        self.delay = 0.0
        self.reads = 0

    def set_tick(self, t: int) -> None:
        self.tick = t
        rng = np.random.default_rng([self.seed, self.idx, t])
        h, w = self.rgba.shape[:2]
        self.delay = float(rng.uniform(0.0, 0.003))
        r = rng.random()
        if t == 0 or r < 0.35:
            return  # repeat
        if r < 0.6:
            self.rgba = rng.integers(1, 256, size=(h, w, 4), dtype=np.uint8)
            return
        if self.mode == "any" and r < 0.8 and h >= 4 and w >= 4:
            # 3x3 block strictly between the stride-4 samples (rows/cols 1..3 mod 4)
            y = 4 * int(rng.integers(0, h // 4)) + 1
            x = 4 * int(rng.integers(0, w // 4)) + 1
            bh, bw = min(3, h - y), min(3, w - x)
        else:
            bh = int(rng.integers(min(4, h), h + 1))
            bw = int(rng.integers(min(4, w), w + 1))
            y = int(rng.integers(0, h - bh + 1))
            x = int(rng.integers(0, w - bw + 1))
        c = int(rng.integers(0, 3))
        d = int(rng.integers(1, 256))
        blk = self.rgba[y:y + bh, x:x + bw, c].astype(np.int32)
        self.rgba = self.rgba.copy()
        self.rgba[y:y + bh, x:x + bw, c] = ((blk + d) % 256).astype(np.uint8)

    def stream_raw(self):
        self.reads += 1
        time.sleep(self.delay)
        if self.fail is not None and self.fail[0] == "read":
            raise self.fail[1]
        h, w = self.rgba.shape[:2]
        raw = {"colour": self.rgba.tobytes()}
        if self.is_render_depth:
            raw["depth"] = np.full((h, w), 0.01 * (1 + self.idx), dtype=np.float32).tobytes()
        if self.is_render_annotations:
            ann = np.zeros((h, w, 4), dtype=np.uint8)
            ann[..., :3] = (128, 64, 128)
            raw["annotation"] = ann.tobytes()
        return raw


def _h(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(repr((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()[:16]


def run_rig(collect, cameras_mod, spec: dict) -> list:
    """Run spec['ticks'] polls; per tick a comparable record (or ('exc', type, msg))."""
    n = int(spec.get("n_cams", 8))
    w, h = int(spec.get("w", 33)), int(spec.get("h", 21))
    seed, mode = int(spec.get("seed", 0)), str(spec.get("mode", "big"))
    threads = spec.get("threads", 0)
    fails = {(int(t), c): (k, e) for t, c, k, e in spec.get("fails", [])}
    cams = {cid: StubCam(cid, i, w, h, seed, mode) for i, cid in enumerate(CIDS[:n])}
    clock = Clock()
    real_time, real_fetch, real_c2b = collect.time, collect._fetch_camera, cameras_mod.colour_to_bgr
    post_fail: dict[str, BaseException] = {}

    def fetch(cid, cam):
        _TL.cid, _TL.k = cid, 0
        try:
            return real_fetch(cid, cam)
        finally:
            _TL.cid = None

    def c2b(*a, **k):
        cid = getattr(_TL, "cid", None)
        if cid in post_fail:
            raise post_fail[cid]
        return real_c2b(*a, **k)

    def mk(kind: str, name: str) -> BaseException:
        return {"Timeout": TimeoutError, "Runtime": RuntimeError, "Boom": Boom, "KI": KeyboardInterrupt}[name](
            f"{name} injected")

    collect.time = clock
    collect._fetch_camera = fetch
    cameras_mod.colour_to_bgr = c2b
    collect._CAP_PREV.clear()
    collect.take_train_gt()
    out = []
    try:
        for t in range(int(spec.get("ticks", 60))):
            clock.tick = t
            post_fail.clear()
            for cam in cams.values():
                cam.set_tick(t)
                f = fails.get((t, cam.cid))
                cam.fail = None
                if f is not None and f[0] == "read":
                    cam.fail = ("read", mk("read", f[1]))
                elif f is not None and f[0] == "post":
                    post_fail[cam.cid] = mk("post", f[1])
            try:
                if threads == "module":
                    frames, stamps, reasons = collect._poll_cameras(cams)
                elif threads == "parallel":
                    frames, stamps, reasons = collect._poll_cameras(cams, parallel=True)
                elif threads == "serial":
                    frames, stamps, reasons = collect._poll_cameras(cams, parallel=False)
                else:
                    frames, stamps, reasons = collect._poll_cameras(cams, threads=threads)
            except BaseException as exc:  # noqa: BLE001 — recorded, compared across modes
                gt = collect.take_train_gt()
                out.append(("exc", type(exc).__name__, str(exc),
                            sorted((k, sorted(v.items())) for k, v in collect._CAP_PREV.items())))
                continue
            gt = collect.take_train_gt()
            out.append((
                [(cid, _h(img), img.shape, bool(img.flags["C_CONTIGUOUS"])) for cid, img in frames.items()],
                [(cid, list(st.items())) for cid, st in stamps.items()],
                list(reasons.items()),
                sorted((k, _h(v)) for k, v in gt.items()),
            ))
    finally:
        collect.time = real_time
        collect._fetch_camera = real_fetch
        cameras_mod.colour_to_bgr = real_c2b
        collect._CAP_PREV.clear()
        collect.take_train_gt()
    return out


def _harness_main() -> int:
    argv = sys.argv
    root = Path(argv[argv.index("--root") + 1]).resolve()
    spec = json.loads(argv[argv.index("--spec") + 1])
    _paths(root)
    import scripts.collect_scene_lanes as collect
    import python.sensors.cameras as cameras_mod
    res = run_rig(collect, cameras_mod, spec)
    if hasattr(collect, "_FETCH_POOL") and collect._FETCH_POOL.get("pool") is not None:
        collect._FETCH_POOL["pool"].shutdown(wait=True)
    sys.stdout.write(base64.b64encode(pickle.dumps(res)).decode())
    return 0


_MAIN_TREE: list[Path] = []


def main_tree() -> Path:
    if _MAIN_TREE:
        return _MAIN_TREE[0]
    env = os.environ.get("CAMFETCH_MAIN_TREE")
    if env:
        _MAIN_TREE.append(Path(env))
        return _MAIN_TREE[0]
    base = subprocess.run(["git", "-C", str(HERE_ROOT), "merge-base", "HEAD", "origin/main"],
                          capture_output=True, text=True, check=True).stdout.strip()
    d = Path(tempfile.mkdtemp(prefix="camfetch-main-"))
    arch = subprocess.run(["git", "-C", str(HERE_ROOT), "archive", base, "python", "scripts", "config"],
                          capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(d)], input=arch, check=True)
    _MAIN_TREE.append(d)
    return d


def run_tree(root: Path, spec: dict) -> list:
    cache = os.environ.get("CAMFETCH_MAIN_CACHE")
    if cache and _MAIN_TREE and root == _MAIN_TREE[0]:
        key = Path(cache) / (hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20] + ".pkl")
        if key.exists():
            return pickle.loads(key.read_bytes())
        res = _run_tree(root, spec)
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_bytes(pickle.dumps(res))
        return res
    return _run_tree(root, spec)


def _run_tree(root: Path, spec: dict) -> list:
    p = subprocess.run([PY, str(Path(__file__).resolve()), "--harness", "--root", str(root), "--spec", json.dumps(spec)],
                       capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if p.returncode != 0:
        raise RuntimeError(f"harness {root} rc={p.returncode}: {p.stderr[-1500:]}")
    return pickle.loads(base64.b64decode(p.stdout.strip().splitlines()[-1]))


def _collect():
    import scripts.collect_scene_lanes as collect
    import python.sensors.cameras as cameras_mod
    return collect, cameras_mod


def _first_diff(a: list, b: list) -> str | None:
    if len(a) != len(b):
        return f"tick count {len(a)} vs {len(b)}"
    for t, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if x[0] != "exc" and y[0] != "exc":
            for part, name in ((0, "frames"), (2, "reasons"), (3, "gt")):
                if x[part] != y[part]:
                    return f"tick {t} {name}: {str(x[part])[:500]} != {str(y[part])[:500]}"
            if [c for c, _ in x[1]] != [c for c, _ in y[1]]:
                return f"tick {t} stamp order: {[c for c, _ in x[1]]} != {[c for c, _ in y[1]]}"
            for (cid, sa), (_c, sb) in zip(x[1], y[1]):
                if sa != sb:
                    da, db = dict(sa), dict(sb)
                    keys = [k for k in dict.fromkeys(list(da) + list(db)) if da.get(k) != db.get(k)]
                    return (f"tick {t} cam {cid} stamp fields {keys}: "
                            f"{ {k: da.get(k) for k in keys} } != { {k: db.get(k) for k in keys} }"
                            + ("" if list(da) == list(db) else f" key order {list(da)} != {list(db)}"))
        return f"tick {t}: {str(x)[:600]} != {str(y)[:600]}"
    return None


# ------------------------------------------------------------------ hypothesis setup

from hypothesis import HealthCheck, Phase, find, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

SCALE = float(os.environ.get("CAMFETCH_EXAMPLES", "1.0"))


def _st(n: int):
    return settings(max_examples=max(3, int(n * SCALE)), deadline=None, derandomize=True, database=None,
                    suppress_health_check=list(HealthCheck), phases=[Phase.explicit, Phase.generate, Phase.shrink])


STRIDE_BOUND = 4  # the stated AC3 bound (capture_stamp.SIG_STRIDE at 292b14e)


def _sig(img):
    from python.data import capture_stamp
    return capture_stamp.frame_sig_strided(img)


@st.composite
def frame_and_block(draw, min_block: int = STRIDE_BOUND):
    h = draw(st.integers(min_block, 41))
    w = draw(st.integers(min_block, 41))
    ch = draw(st.sampled_from([None, 1, 3, 4]))
    shape = (h, w) if ch is None else (h, w, ch)
    seed = draw(st.integers(0, 2**31 - 1))
    base = draw(st.sampled_from(["rand", "zero", "full"]))
    if base == "rand":
        img = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
    else:
        img = np.full(shape, 0 if base == "zero" else 255, dtype=np.uint8)
    bh = draw(st.integers(min_block, h))
    bw = draw(st.integers(min_block, w))
    y = draw(st.integers(0, h - bh))
    x = draw(st.integers(0, w - bw))
    c = None if ch is None else draw(st.integers(0, ch - 1))
    how = draw(st.sampled_from(["delta", "sum_keep", "invert"]))
    d = draw(st.integers(1, 255))
    return img, (y, x, bh, bw, c, how, d)


def apply_block(img, blk):
    y, x, bh, bw, c, how, d = blk
    out = img.copy()
    view = out[y:y + bh, x:x + bw] if c is None else out[y:y + bh, x:x + bw, c]
    v = view.astype(np.int32)
    if how == "delta":
        nv = (v + d) % 256
    elif how == "invert":
        nv = 255 - v
        nv = np.where(nv == v, (v + 1) % 256, nv)  # 127.5 never hits exactly; keep "every pixel changes"
    else:  # sum-keeping: +d / -d checkerboard (wrap-safe: choose per pixel so the value really changes)
        sign = np.indices(v.shape[:2]).sum(axis=0) % 2 * 2 - 1
        if v.ndim == 3:
            sign = sign[..., None]
        nv = v + sign * d
        nv = np.where((nv < 0) | (nv > 255), v - sign * d, nv)
        nv = np.where((nv < 0) | (nv > 255), (v + 128) % 256, nv)
    view[...] = nv.astype(np.uint8)
    # every pixel of the block must have changed (in the chosen channel / some channel)
    diff = out[y:y + bh, x:x + bw] != img[y:y + bh, x:x + bw]
    if diff.ndim == 3:
        diff = diff.any(axis=2)
    assert diff.all(), "generator: not every block pixel changed"
    return out


# ------------------------------------------------------------------ invariant 1: frame_sig_strided

def check_sig_identical_same() -> None:
    @_st(150)
    @given(frame_and_block(min_block=1))
    def prop(fb):
        img, _ = fb
        assert _sig(img) is not None
        assert _sig(img) == _sig(img.copy()) == _sig(np.ascontiguousarray(img))
    prop()


def check_sig_block_ge_bound_detected() -> None:
    @_st(600)
    @given(frame_and_block(min_block=STRIDE_BOUND))
    def prop(fb):
        img, blk = fb
        new = apply_block(img, blk)
        assert _sig(img) != _sig(new), f"missed change {blk} shape={img.shape}"
    prop()


def check_sig_bound_edges_exhaustive() -> None:
    """Every 4x4 block position (all offsets, frame edges) on odd frames, every channel."""
    from python.data import capture_stamp
    assert capture_stamp.SIG_STRIDE == STRIDE_BOUND, capture_stamp.SIG_STRIDE
    for h, w, ch in ((4, 4, 3), (5, 7, 4), (9, 13, 3), (11, 6, 1), (7, 9, None)):
        shape = (h, w) if ch is None else (h, w, ch)
        img = np.random.default_rng(h * w).integers(0, 256, size=shape, dtype=np.uint8)
        s0 = _sig(img)
        for y in range(h - 3):
            for x in range(w - 3):
                for c in ([None] if ch is None else range(ch)):
                    new = apply_block(img, (y, x, 4, 4, c, "delta", 1))
                    assert _sig(new) != s0, (shape, y, x, c)


def check_sig_tiny_and_shape() -> None:
    """Frames < 4 px: a whole-frame change is caught; same sample but different shape -> different sig."""
    @_st(150)
    @given(st.integers(1, 3), st.integers(1, 3), st.sampled_from([None, 1, 3, 4]), st.integers(1, 255),
           st.integers(0, 2**31 - 1))
    def prop(h, w, ch, d, seed):
        shape = (h, w) if ch is None else (h, w, ch)
        img = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
        new = ((img.astype(np.int32) + d) % 256).astype(np.uint8)
        assert _sig(img) is not None
        assert _sig(img) != _sig(new)
    prop()
    a = np.zeros((5, 5, 3), np.uint8)
    b = np.zeros((6, 6, 3), np.uint8)  # samples rows/cols 0,4 in both
    assert _sig(a) != _sig(b)
    assert _sig(np.zeros((8, 8, 3), np.uint8)) != _sig(np.zeros((8, 8, 3), np.float32))
    assert _sig(np.zeros((8, 8), np.uint8)) != _sig(np.zeros((8, 8, 1), np.uint8))
    # swapping two sampled pixels keeps every sum / histogram: a sum- or histogram-based sig would miss it
    img = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    sw = img.copy()
    sw[0, 0], sw[4, 4] = img[4, 4].copy(), img[0, 0].copy()
    assert sw.sum() == img.sum() and _sig(sw) != _sig(img)


def check_sig_depends_exactly_on_samples() -> None:
    """The documented design: the sig reads only rows/cols 0, 4, 8, ... (all channels) plus shape/dtype.
    Changing every NON-sampled pixel keeps the sig (bound is tight, sample is as cheap as stated);
    changing any ONE sampled pixel in any channel changes it."""
    @_st(200)
    @given(st.integers(1, 41), st.integers(1, 41), st.sampled_from([None, 1, 3, 4]), st.integers(0, 2**31 - 1),
           st.integers(1, 255), st.data())
    def prop(h, w, ch, seed, d, data):
        shape = (h, w) if ch is None else (h, w, ch)
        img = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
        mask = np.ones((h, w), bool)
        mask[::STRIDE_BOUND, ::STRIDE_BOUND] = False
        off = img.copy()
        off[mask] = ((off[mask].astype(np.int32) + d) % 256).astype(np.uint8)
        assert _sig(off) == _sig(img), "a non-sampled change altered the sig (sample is not the stated stride grid)"
        y = STRIDE_BOUND * data.draw(st.integers(0, (h - 1) // STRIDE_BOUND))
        x = STRIDE_BOUND * data.draw(st.integers(0, (w - 1) // STRIDE_BOUND))
        one = img.copy()
        if ch is None:
            one[y, x] = (int(one[y, x]) + d) % 256
        else:
            c = data.draw(st.integers(0, ch - 1))
            one[y, x, c] = (int(one[y, x, c]) + d) % 256
        assert _sig(one) != _sig(img), f"sampled pixel ({y},{x}) change missed"
    prop()


def check_sig_stride_arg_and_degenerate() -> None:
    from python.data import capture_stamp
    img = np.random.default_rng(1).integers(0, 256, size=(9, 7, 3), dtype=np.uint8)
    one = img.copy()
    one[5, 3, 1] ^= 1
    s1 = capture_stamp.frame_sig_strided(img, 1)
    assert s1 is not None and s1 != capture_stamp.frame_sig_strided(one, 1), "stride 1 must see every pixel"
    assert s1 != capture_stamp.frame_sig_strided(img, 4), "stride is part of the sig"
    for bad in (0, -1, -4):
        assert capture_stamp.frame_sig_strided(img, bad) is None, f"stride {bad} must give None"
    for arr in (np.zeros(16, np.uint8), np.array(3, np.uint8), None, "x", object()):
        assert capture_stamp.frame_sig_strided(arr) is None, repr(arr)[:40]
    assert capture_stamp.frame_sig_strided(np.zeros((0, 0, 3), np.uint8)) is not None
    assert capture_stamp.frame_sig_strided([[1, 2], [3, 4]]) == capture_stamp.frame_sig_strided(
        np.asarray([[1, 2], [3, 4]]))


def check_fresh_frame_never_stale() -> None:
    """capture_bracket: a frame changed by a >= bound block is 'changed', never 'repeat'; identical is 'repeat'."""
    from python.data import capture_stamp

    @_st(300)
    @given(frame_and_block(min_block=STRIDE_BOUND), st.floats(0, 1e5), st.floats(1e-4, 1.0))
    def prop(fb, t0, dt):
        img, blk = fb
        new = apply_block(img, blk)
        _f, keep = capture_stamp.capture_bracket(None, t0, t0 + dt, _sig(img))
        _f2, keep2 = capture_stamp.capture_bracket(keep, t0 + 2 * dt, t0 + 3 * dt, _sig(img))
        assert _f2["cap_how"] in ("changed", "repeat")
        f3, _ = capture_stamp.capture_bracket(keep2, t0 + 4 * dt, t0 + 5 * dt, _sig(new))
        assert f3["cap_how"] == "changed", f3
        assert f3["cap_lo"] is not None and f3["cap_hi"] >= f3["cap_lo"]
        f4, _ = capture_stamp.capture_bracket(keep2, t0 + 4 * dt, t0 + 5 * dt, _sig(img))
        assert f4["cap_how"] == "repeat", f4
    prop()


def xfail_sig_sub_bound_block_can_be_missed() -> str:
    """Documents the bound: shrink to the minimal missed changes (3x3 block; also a 3-row full-width strip)."""
    def missed(args):
        h, w, y, x, bh, bw = args
        if not (y + bh <= h and x + bw <= w):
            return False
        img = np.zeros((h, w, 3), np.uint8)
        new = img.copy()
        new[y:y + bh, x:x + bw] = 255
        return _sig(img) == _sig(new)

    lines = []
    for bh, bw in ((3, 3), (3, 64), (64, 3), (1, 1)):
        ex = find(st.tuples(st.integers(4, 64), st.integers(4, 64), st.integers(0, 60), st.integers(0, 60),
                            st.just(min(bh, 64)), st.just(min(bw, 64))),
                  lambda a, bh=bh, bw=bw: a[4] == bh and a[5] == bw and missed(a),
                  settings=settings(max_examples=5000, database=None, derandomize=True))
        h, w, y, x, _, _ = ex
        lines.append(f"{bh}x{bw} block missed: frame {h}x{w}x3 zeros, rows {y}..{y + bh - 1}, cols {x}..{x + bw - 1} set to 255 -> same sig")
    raise AssertionError("; ".join(lines))


# ------------------------------------------------------------------ invariant 2/6: thread equivalence

def _inproc(spec):
    collect, cameras_mod = _collect()
    return run_rig(collect, cameras_mod, spec)


def check_threads_equivalent_inprocess() -> None:
    @_st(6)
    @given(st.integers(0, 10**6), st.integers(2, 8), st.integers(4, 37), st.integers(4, 29))
    def prop(seed, n, w, h):
        base = dict(ticks=55, n_cams=n, w=w, h=h, seed=seed, mode="any")
        ref = _inproc({**base, "threads": 0})
        assert all(r[0] != "exc" for r in ref)
        for N in (1, 2, 8, 16):
            got = _inproc({**base, "threads": N})
            d = _first_diff(ref, got)
            assert d is None, f"threads={N} seed={seed} n={n} {w}x{h}: {d}"
        collect, _ = _collect()
        collect._shutdown_fetch_pool()
    prop()


def check_threads_env_mirror_and_module_state() -> None:
    collect, _ = _collect()
    parser = collect.build_parser()
    base = dict(ticks=50, n_cams=8, w=21, h=15, seed=7, mode="any")
    ref = _inproc({**base, "threads": 0})
    saved = dict(collect._CAM_FETCH)
    try:
        for env_val, cli, want in (("0", None, 0), ("1", None, 1), ("2", None, 2), ("8", None, 8),
                                   ("", None, None), ("8", "0", 0), ("0", "8", 8)):
            argv = [] if cli is None else ["--cam-fetch-threads", cli]
            args, _unk = parser.parse_known_args(argv)
            env = {collect.CAM_FETCH_THREADS_ENV: env_val} if env_val else {}
            n = collect.resolve_cam_fetch_threads(args, env, None)
            assert n == want, (env_val, cli, n, want)
            collect._CAM_FETCH["parallel"] = n != 0
            collect._CAM_FETCH["threads"] = n
            got = _inproc({**base, "threads": "module"})
            d = _first_diff(ref, got)
            assert d is None, f"env={env_val!r} cli={cli}: {d}"
        args, _ = parser.parse_known_args(["--cam-fetch", "serial", "--cam-fetch-threads", "8"])
        assert collect.resolve_cam_fetch_threads(args, {collect.CAM_FETCH_THREADS_ENV: "8"}, None) == 0
        for bad in ("-1", "x", "1.5", " 2a"):
            try:
                collect.resolve_cam_fetch_threads(parser.parse_known_args([])[0], {collect.CAM_FETCH_THREADS_ENV: bad}, None)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad env {bad!r} accepted")
    finally:
        collect._CAM_FETCH.clear()
        collect._CAM_FETCH.update(saved)
        collect._shutdown_fetch_pool()


def _vs_main(mode: str, seeds) -> None:
    if os.environ.get("CAMFETCH_SKIP_MAIN") == "1":
        print("  (vs-main skipped: CAMFETCH_SKIP_MAIN=1)")
        return
    mt = main_tree()
    for seed, n, w, h in seeds:
        base = dict(ticks=52, n_cams=n, w=w, h=h, seed=seed, mode=mode)
        old_serial = run_tree(mt, {**base, "threads": "serial"})
        old_par = run_tree(mt, {**base, "threads": "parallel"})
        assert _first_diff(old_serial, old_par) is None
        for label, spec in (("new t0", {**base, "threads": 0}), ("new t8", {**base, "threads": 8}),
                            ("new t2", {**base, "threads": 2}), ("new serial kw", {**base, "threads": "serial"})):
            got = run_tree(ROOT, spec)
            d = _first_diff(old_serial, got)
            assert d is None, f"{label} vs main serial (seed={seed} n={n} {w}x{h} mode={mode}): {d}"


def check_threads0_matches_main_serial_big_changes() -> None:
    """threads 0/2/8 == main's serial path: bytes, cap stamps, order. Frame changes >= the 4x4 bound."""
    _vs_main("big", [(3, 8, 33, 21), (11, 5, 17, 9), (29, 8, 64, 48)])


def xfail_stamps_vs_main_sub_bound_changes() -> str:
    """Same as above but some ticks change only a 3x3 block between samples: main says 'changed', new 'repeat'."""
    _vs_main("any", [(3, 8, 33, 21)])
    return "no diff"


# ------------------------------------------------------------------ invariant 3: faults

def check_fault_isolation_and_loud() -> None:
    @_st(25)
    @given(st.integers(0, 10**6), st.lists(st.tuples(st.integers(0, 49), st.integers(0, 7),
                                                     st.sampled_from([("read", "Timeout"), ("read", "Runtime"),
                                                                      ("post", "Boom"), ("post", "Timeout")])),
                                           min_size=1, max_size=12))
    def prop(seed, fl):
        fails = [(t, CIDS[c], k, e) for t, c, (k, e) in fl]
        base = dict(ticks=50, n_cams=8, w=19, h=13, seed=seed, mode="big", fails=fails)
        ref = _inproc({**base, "threads": 0})
        post_ticks = {t for t, _c, k, _e in fails if k == "post"}
        for t, rec in enumerate(ref):
            if t in post_ticks:
                assert rec[0] == "exc", f"serial swallowed a post-read exception at tick {t}"
        for N in (1, 2, 8):
            got = _inproc({**base, "threads": N})
            d = _first_diff(ref, got)
            assert d is None, f"threads={N} fails={fails}: {d}"
        # read failures: other cams keep order, failing cam is in reasons with its exception name
        for t, rec in enumerate(ref):
            if rec[0] == "exc":
                continue
            cids = [c for c, *_ in rec[0]]
            assert cids == [c for c in CIDS if c in cids]
            for tt, c, k, e in fails:
                if tt == t and k == "read":
                    assert c in dict(rec[2]), (t, c, rec[2])
                    assert ("TimeoutError" if e == "Timeout" else "RuntimeError") in dict(rec[2])[c]
        collect, _ = _collect()
        collect._shutdown_fetch_pool()
    prop()


def check_fault_slow_camera_no_reorder() -> None:
    """One camera 40 ms slow (others ~0) and one timing out: order and stamps == serial."""
    collect, cameras_mod = _collect()
    orig_set = StubCam.set_tick

    def slow_set(self, t):
        orig_set(self, t)
        if self.cid == "main":
            self.delay = 0.04
        elif self.cid == "wide" and t % 5 == 2:
            self.fail = None
            self.delay = 0.02
    StubCam.set_tick = slow_set
    try:
        base = dict(ticks=50, n_cams=8, w=17, h=11, seed=5, mode="big",
                    fails=[(t, "wide", "read", "Timeout") for t in range(2, 50, 5)])
        ref = _inproc({**base, "threads": 0})
        for N in (2, 8):
            got = _inproc({**base, "threads": N})
            d = _first_diff(ref, got)
            assert d is None, f"threads={N}: {d}"
    finally:
        StubCam.set_tick = orig_set
        collect._shutdown_fetch_pool()


# ------------------------------------------------------------------ invariant 4: pool lifecycle

def _fetch_threads():
    return [t for t in threading.enumerate() if t.name.startswith("gvd-cam-fetch") and t.is_alive()]


def _wait_no_threads(timeout=5.0):
    end = time.monotonic() + timeout
    while _fetch_threads() and time.monotonic() < end:
        time.sleep(0.01)
    return _fetch_threads()


def check_pool_once_bounded_shutdown() -> None:
    collect, _ = _collect()
    collect._shutdown_fetch_pool()
    assert not _wait_no_threads()
    cams = {cid: StubCam(cid, i, 9, 7, 1, "big") for i, cid in enumerate(CIDS)}
    for N in (1, 2, 8, 16, None):
        saved = dict(collect._CAM_FETCH)
        pools, peak = set(), 0
        try:
            for t in range(150):
                for cam in cams.values():
                    cam.set_tick(t)
                if N is None:
                    collect._CAM_FETCH.update(parallel=True, threads=None)
                    collect._poll_cameras(cams)
                else:
                    collect._poll_cameras(cams, threads=N)
                collect.take_train_gt()
                pools.add(id(collect._FETCH_POOL["pool"]))
                peak = max(peak, len(_fetch_threads()))
        finally:
            collect._CAM_FETCH.clear()
            collect._CAM_FETCH.update(saved)
        cap = len(cams) if N is None else N
        assert len(pools) == 1, f"N={N}: {len(pools)} pools over 150 ticks"
        assert 1 <= peak <= cap, f"N={N}: peak threads {peak} > {cap}"
        collect._shutdown_fetch_pool()
        left = _wait_no_threads()
        assert not left, f"N={N}: leaked {left}"
    # threads=0 never builds a pool
    for t in range(5):
        collect._poll_cameras(cams, threads=0)
    assert collect._FETCH_POOL["pool"] is None and not _fetch_threads()
    collect.take_train_gt()




def check_pool_contracts() -> None:
    """Pin the pool/default contracts the first pass left unguarded: resize on N change, 1 vs 2 cams,
    threads=0 / parallel=False / module-state 0 are serial, _fetch_pool clamps to >=1, shutdown leaves n=0,
    import-time defaults are serial and empty."""
    collect, _ = _collect()
    collect._shutdown_fetch_pool()
    assert collect._FETCH_POOL["n"] == 0 and collect._FETCH_POOL["pool"] is None
    cams8 = {cid: StubCam(cid, i, 9, 7, 3, "big") for i, cid in enumerate(CIDS)}
    cams2 = {c: cams8[c] for c in CIDS[:2]}
    cams1 = {c: cams8[c] for c in CIDS[:1]}

    def tick(cams, **kw):
        for cam in cams.values():
            cam.set_tick(0)
        collect._poll_cameras(cams, **kw)
        collect.take_train_gt()

    # 2 cams + threads=2 builds a 2-worker pool (the >1 bound is tight)
    tick(cams2, threads=2)
    assert collect._FETCH_POOL["pool"] is not None and collect._FETCH_POOL["n"] == 2, collect._FETCH_POOL
    # changing N without shutdown rebuilds (or, not and)
    tick(cams8, threads=8)
    assert collect._FETCH_POOL["n"] == 8, collect._FETCH_POOL
    tick(cams2, threads=2)
    assert collect._FETCH_POOL["n"] == 2, "pool did not shrink when N changed without shutdown"
    collect._shutdown_fetch_pool()
    assert collect._FETCH_POOL["n"] == 0 and collect._FETCH_POOL["pool"] is None

    # 1 cam stays serial even with threads=8
    tick(cams1, threads=8)
    assert collect._FETCH_POOL["pool"] is None, "single camera must not build a pool"

    # threads=0 and parallel=False never build a pool
    tick(cams8, threads=0)
    assert collect._FETCH_POOL["pool"] is None
    tick(cams8, parallel=False)
    assert collect._FETCH_POOL["pool"] is None

    # parallel=True is one worker per camera
    tick(cams8, parallel=True)
    assert collect._FETCH_POOL["n"] == 8, collect._FETCH_POOL
    collect._shutdown_fetch_pool()

    saved = dict(collect._CAM_FETCH)
    try:
        collect._CAM_FETCH.update(parallel=False, threads=0)
        tick(cams8)
        assert collect._FETCH_POOL["pool"] is None, "module-state threads=0 must stay serial"
        collect._CAM_FETCH.clear()
        collect._CAM_FETCH["parallel"] = False  # threads key missing: default 0
        tick(cams8)
        assert collect._FETCH_POOL["pool"] is None, "missing threads key must default to serial"
    finally:
        collect._CAM_FETCH.clear()
        collect._CAM_FETCH.update(saved)

    # _fetch_pool clamps n to >= 1
    collect._shutdown_fetch_pool()
    pool = collect._fetch_pool(0)
    assert pool is not None and collect._FETCH_POOL["n"] == 1, collect._FETCH_POOL
    collect._shutdown_fetch_pool()
    assert collect._FETCH_POOL["n"] == 0

    # import-time literals (fresh interpreter)
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/scripts')\n"
        "import scripts.collect_scene_lanes as c\n"
        "print(json.dumps({'n': c._FETCH_POOL['n'], 'last_n': c._FETCH_POOL['last_n'],"
        " 'parallel': c._CAM_FETCH['parallel'], 'threads': c._CAM_FETCH['threads']}))\n"
    )
    p = subprocess.run([PY, "-c", code, str(ROOT)], capture_output=True, text=True, timeout=60,
                       env={k: v for k, v in os.environ.items() if k != "GVD_CAM_FETCH_THREADS"})
    assert p.returncode == 0, p.stderr[-400:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got == {"n": 0, "last_n": 0, "parallel": False, "threads": 0}, got


def check_pool_ctrl_c_main_thread() -> None:
    """KeyboardInterrupt delivered to the main thread while it waits on the pool (real Ctrl-C shape),
    in a loop shaped like _main (try/finally: _shutdown_fetch_pool) -> surfaces, no worker survives."""
    import _thread
    collect, _ = _collect()
    cams = {cid: StubCam(cid, i, 9, 7, 2, "big") for i, cid in enumerate(CIDS)}

    class Interrupting(StubCam):
        def stream_raw(self):
            if self.tick == 7:
                _thread.interrupt_main()
                time.sleep(0.05)
            return super().stream_raw()
    cams["rear"] = Interrupting("rear", 7, 9, 7, 2, "big")
    got = None
    try:
        try:
            for t in range(20):
                for cam in cams.values():
                    cam.set_tick(t)
                collect._poll_cameras(cams, threads=8)
                collect.take_train_gt()
        finally:
            collect._shutdown_fetch_pool()
    except KeyboardInterrupt:
        got = "ki"
    assert got == "ki", "Ctrl-C swallowed"
    left = _wait_no_threads()
    assert not left, left
    assert collect._FETCH_POOL["pool"] is None
    collect.take_train_gt()


def check_main_wires_flag_and_env() -> None:
    """Run the real _main up to the camera config (stubbed to stop there): _CAM_FETCH + the startup line
    reflect --cam-fetch-threads / GVD_CAM_FETCH_THREADS / --cam-fetch serial; a bad env exits 2."""
    import shutil
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/scripts')\n"
        "import scripts.collect_scene_lanes as c, python.sensors.cameras as cam\n"
        "class Stop(BaseException): pass\n"
        "def boom(*a, **k): raise Stop()\n"
        "cam.load_camera_config = boom\n"
        "try:\n    c.main(json.loads(sys.argv[2]))\nexcept Stop:\n    print('STATE', json.dumps(c._CAM_FETCH))\n"
    )
    cases = [
        ([], None, {"parallel": True, "threads": None}, "fetch=parallel threads=per_camera"),
        ([], "5", {"parallel": True, "threads": 5}, "fetch=parallel threads=5"),
        ([], "0", {"parallel": False, "threads": 0}, "fetch=serial threads=0"),
        (["--cam-fetch-threads", "3"], "0", {"parallel": True, "threads": 3}, "fetch=parallel threads=3"),
        (["--cam-fetch-threads", "0"], "8", {"parallel": False, "threads": 0}, "fetch=serial threads=0"),
        (["--cam-fetch", "serial"], "8", {"parallel": False, "threads": 0}, "fetch=serial threads=0"),
    ]
    tmp = tempfile.mkdtemp(prefix="breaker-camfetch-main-")
    try:
        for i, (argv, env_val, want, line) in enumerate(cases):
            env = {k: v for k, v in os.environ.items() if k != "GVD_CAM_FETCH_THREADS"}
            if env_val is not None:
                env["GVD_CAM_FETCH_THREADS"] = env_val
            full = ["--data-dir", f"{tmp}/d{i}", "--out", f"{tmp}/o{i}", *argv]
            p = subprocess.run([PY, "-c", code, str(ROOT), json.dumps(full)], capture_output=True, text=True,
                               timeout=180, env=env, cwd=tmp)
            txt = p.stdout + p.stderr
            st_lines = [ln for ln in p.stdout.splitlines() if ln.startswith("STATE ")]
            assert st_lines, f"case {argv} env={env_val}: _main did not reach the camera config: {txt[-800:]}"
            got = json.loads(st_lines[-1][6:])
            assert got == want, f"case {argv} env={env_val}: _CAM_FETCH {got} != {want}"
            assert line in txt, f"case {argv} env={env_val}: startup line missing {line!r}"
        env = {**os.environ, "GVD_CAM_FETCH_THREADS": "x"}
        p = subprocess.run([PY, "-c", code, str(ROOT), json.dumps(["--data-dir", f"{tmp}/dx", "--out", f"{tmp}/ox"])],
                           capture_output=True, text=True, timeout=180, env=env, cwd=tmp)
        assert p.returncode == 2 and "GVD_CAM_FETCH_THREADS" in p.stderr, (p.returncode, p.stderr[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_main_finally_covers_poll_sites() -> None:
    """_main: every _poll_cameras call is inside a try whose finally calls _shutdown_fetch_pool."""
    src = (ROOT / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_main")
    guards = []
    for n in ast.walk(main_fn):
        if isinstance(n, ast.Try) and n.finalbody:
            names = {c.func.id for f in n.finalbody for c in ast.walk(f)
                     if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
            if "_shutdown_fetch_pool" in names:
                guards.append((n.body[0].lineno, n.body[-1].end_lineno))
    assert guards, "no finally in _main calls _shutdown_fetch_pool"
    polls = [c.lineno for c in ast.walk(main_fn) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id == "_poll_cameras"]
    assert polls, "no _poll_cameras in _main"
    for ln in polls:
        assert any(a <= ln <= b for a, b in guards), f"_poll_cameras at L{ln} outside the shutdown finally {guards}"
    # the pool is only ever built lazily inside _poll_cameras (no other _fetch_pool caller)
    callers = [c.lineno for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
               and c.func.id == "_fetch_pool"]
    pc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_poll_cameras")
    assert all(pc.lineno <= ln <= pc.end_lineno for ln in callers), callers


# ------------------------------------------------------------------ invariant 5: BGR consumers

def _ref_bgr(arr):
    import cv2
    code = cv2.COLOR_RGBA2BGR if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(np.ascontiguousarray(arr.astype(np.uint8)), code)


def check_bgr_consumers_pixel_identical() -> None:
    import python.sensors.cameras as cameras
    collect, _ = _collect()

    class PollCam:
        def __init__(self, raw, res):
            self.raw, self.resolution = raw, res

        def stream_raw(self):
            return self.raw

        def poll(self):
            return self.raw

    @_st(200)
    @given(st.integers(1, 67), st.integers(1, 53), st.sampled_from([3, 4]), st.integers(0, 2**31 - 1),
           st.sampled_from(["rand", "zero", "full", "gray"]))
    def prop(w, h, ch, seed, kind):
        if kind == "rand":
            arr = np.random.default_rng(seed).integers(0, 256, size=(h, w, ch), dtype=np.uint8)
        elif kind == "gray":
            g = np.random.default_rng(seed).integers(1, 256, size=(h, w, 1), dtype=np.uint8)
            arr = np.repeat(g, ch, axis=2)
        else:
            arr = np.full((h, w, ch), 0 if kind == "zero" else 255, np.uint8)
        if ch == 4 and kind != "zero":
            arr[..., 3] = np.random.default_rng(seed + 1).integers(0, 256, size=(h, w), dtype=np.uint8)
        ref = _ref_bgr(arr)
        res = (w, h)
        outs = {
            "colour_to_bgr(ndarray)": cameras.colour_to_bgr(arr, res),
            "colour_to_bgr(bytes,res)": cameras.colour_to_bgr(arr.tobytes(), res),
            "colour_to_bgr(memoryview,res)": cameras.colour_to_bgr(memoryview(arr.tobytes()), res),
            "colour_to_bgr(bytearray,res)": cameras.colour_to_bgr(bytearray(arr.tobytes()), res),
            "colour_to_bgr(readonly frombuffer)": cameras.colour_to_bgr(
                np.frombuffer(arr.tobytes(), np.uint8).reshape(arr.shape), res),
            "colour_to_bgr(noncontig view)": cameras.colour_to_bgr(_strided_view(arr), res),
            "_reading_colour(colour)": cameras._reading_colour({"colour": arr.tobytes()}, res),
            "_reading_colour(color)": cameras._reading_colour({"color": memoryview(arr.tobytes())}, res),
            "read_camera_colour(main stream_raw)": cameras.read_camera_colour(
                PollCam({"colour": arr.tobytes()}, res), cid="main", resolution=res),
            "collect._read_camera(dict)": collect._read_camera("narrow", PollCam({"colour": arr.tobytes()}, res), {})[0],
            "collect._read_camera(ndarray)": collect._read_camera("narrow", PollCam(arr.copy(), res), {})[0],
            "colour_to_bgr(float)": cameras.colour_to_bgr(arr.astype(np.float32), res),
        }
        if ch == 4 and w == h:  # square guess with no resolution (bytes path)
            if w * h * 4 >= 12:
                outs["colour_to_bgr(bytes, square guess)"] = cameras.colour_to_bgr(arr.tobytes())
        if not camera_poll_is_adhoc(cameras):
            outs["read_camera_colour(poll companion)"] = cameras.read_camera_colour(
                PollCam({"color": arr.tobytes()}, res), cid="narrow", resolution=res)
        unrendered = not ref.any()
        for name, out in outs.items():
            if name.startswith("collect._read_camera") and unrendered:
                assert out is None, (name, "all-zero frame must be dropped as unrendered")
                continue
            assert out is not None, (name, arr.shape)
            assert out.dtype == np.uint8 and out.shape == (h, w, 3), (name, out.shape, out.dtype)
            assert out.flags["C_CONTIGUOUS"] and not np.shares_memory(out, arr), (name, "not an owned contiguous copy")
            assert np.array_equal(out, ref), f"{name}: pixels differ from cv2 RGB(A)2BGR at {w}x{h}x{ch}"
        # writable owned copy: mutating it never touches the source
        o = cameras.colour_to_bgr(arr, res)
        if o is not None and o.size:
            before = arr.copy()
            o[...] = 7
            assert np.array_equal(arr, before)
    prop()


def _strided_view(arr):
    wide = np.zeros((arr.shape[0], arr.shape[1] * 2, arr.shape[2]), arr.dtype)
    wide[:, ::2] = arr
    v = wide[:, ::2]
    assert not v.flags["C_CONTIGUOUS"] or arr.shape[1] == 1
    return v


def camera_poll_is_adhoc(cameras) -> bool:
    class C:
        def poll(self):
            return None
    try:
        return bool(cameras.camera_uses_adhoc(C()))
    except Exception:
        return True


def check_bgr_fused_path_taken() -> None:
    """AC2 claim: C-contiguous uint8 RGB/RGBA goes through ONE fused cv2 pass (colour_to_bgr returns that array);
    anything else (float, non-contiguous, >4 ch) falls back to numpy with the same pixels."""
    import python.sensors.cameras as cameras
    real = cameras._rgb_to_bgr_fused
    seen = []

    def spy(arr):
        out = real(arr)
        seen.append(out)
        return out
    cameras._rgb_to_bgr_fused = spy
    try:
        @_st(120)
        @given(st.integers(1, 50), st.integers(1, 40), st.sampled_from([3, 4]), st.integers(0, 2**31 - 1))
        def prop(w, h, ch, seed):
            arr = np.random.default_rng(seed).integers(0, 256, size=(h, w, ch), dtype=np.uint8)
            for src in (arr, arr.tobytes()):
                seen.clear()
                out = cameras.colour_to_bgr(src, (w, h))
                assert len(seen) == 1 and seen[0] is not None, "fused cv2 path not taken for contiguous uint8"
                assert out is seen[0], "colour_to_bgr did not return the fused result (extra pass)"
                assert np.array_equal(out, _ref_bgr(arr))
            for odd in (arr.astype(np.float32), _strided_view(arr) if w > 1 else None):
                if odd is None:
                    continue
                seen.clear()
                out = cameras.colour_to_bgr(odd, (w, h))
                assert seen == [None], "fused path must decline non-uint8 / non-contiguous input"
                assert np.array_equal(out, _ref_bgr(arr))
            five = np.concatenate([arr, arr[..., :1]], axis=2) if ch == 4 else None
            if five is not None:
                assert real(five) is None
                assert np.array_equal(cameras.colour_to_bgr(five, (w, h)), five[:, :, :3][:, :, ::-1])
        prop()
    finally:
        cameras._rgb_to_bgr_fused = real


def check_bgr_tone_path_unchanged() -> None:
    import python.sensors.cameras as cameras

    @_st(60)
    @given(st.integers(1, 40), st.integers(1, 30), st.integers(0, 2**31 - 1))
    def prop(w, h, seed):
        arr = np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        old = np.ascontiguousarray(arr[:, :, :3][:, :, ::-1])
        assert np.array_equal(cameras.colour_to_bgr(arr, (w, h), tone=True), cameras.recover_viewport_tone(old))
    prop()


# ------------------------------------------------------------------ runner

CHECKS = [
    check_sig_identical_same, check_sig_block_ge_bound_detected, check_sig_bound_edges_exhaustive,
    check_sig_tiny_and_shape, check_sig_depends_exactly_on_samples, check_sig_stride_arg_and_degenerate,
    check_fresh_frame_never_stale,
    check_threads_equivalent_inprocess, check_threads_env_mirror_and_module_state,
    check_threads0_matches_main_serial_big_changes,
    check_fault_isolation_and_loud, check_fault_slow_camera_no_reorder,
    check_pool_once_bounded_shutdown, check_pool_contracts, check_pool_ctrl_c_main_thread, check_main_wires_flag_and_env,
    check_main_finally_covers_poll_sites,
    check_bgr_consumers_pixel_identical, check_bgr_fused_path_taken, check_bgr_tone_path_unchanged,
]
XFAILS = [xfail_sig_sub_bound_block_can_be_missed, xfail_stamps_vs_main_sub_bound_changes]


def main() -> int:
    only = os.environ.get("CAMFETCH_ONLY")
    failed = 0
    for fn in CHECKS:
        if only and fn.__name__ not in only.split(","):
            continue
        t0 = time.perf_counter()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.1f}s)", flush=True)
        except BaseException as exc:  # noqa: BLE001
            failed += 1
            msg = " ".join(str(exc).split())[:1500]
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {msg}", flush=True)
            if os.environ.get("CAMFETCH_TB"):
                traceback.print_exc()
    if "--xfail" in sys.argv:
        for fn in XFAILS:
            try:
                r = fn()
                print(f"XPASS {fn.__name__}: {r}", flush=True)
            except AssertionError as exc:
                print(f"XFAIL {fn.__name__}: {' '.join(str(exc).split())[:2500]}", flush=True)
    print(f"failed={failed}", flush=True)
    return 1 if failed else 0


# pytest entry points
def test_all_strict():
    assert main() == 0


if __name__ == "__main__":
    if "--harness" in sys.argv:
        sys.exit(_harness_main())
    sys.exit(main())
