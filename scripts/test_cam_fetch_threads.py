#!/usr/bin/env python3
"""Per-cam fetch speedup + --cam-fetch-threads N (spec: shared-cache gvd-cam-fetch-parallel.md).

* --cam-fetch-threads N (env GVD_CAM_FETCH_THREADS); 0 = serial. N in {0,1,2,8} gives the
  same frame bytes, the same capture stamps (cap_*) and the same camera order as serial over
  60 ticks with a jittered per-camera read delay, and threads=0 equals the old serial path
  (numpy RGBA->BGR + full-frame sha256 sig).
* one camera raising (TimeoutError in stream_raw) is dropped with its reason, the others keep
  their order; an exception after the read is raised, never swallowed, in every mode.
* the fetch pool is created once, never grows across ticks, and is shut down by
  _shutdown_fetch_pool (called from _main's finally: exit and Ctrl-C).
* colour_to_bgr: pixel-identical to the old numpy path and to cv2.cvtColor for every input
  kind its callers pass; RGBA/RGB uint8 goes through one fused cv2 pass.
* capture brackets use the full frame_sig (same definition as main / stale_frame_qc).
  CE2: one 4x4 cam, frames A, A, then A with pixel (0,1)=255, gives main's changed [10,21].
  serial-vs-N (N in 0,1,2,8,16) stays byte-identical — including 1x1, 3x3 and thin-strip
  changes — to serial and to main's capture_bracket(frame_sig) stamps.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

CIDS = ("main", "narrow", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")
GT_CIDS = ("main", "rear")


# ----------------------------------------------------------------- fakes

_LOCAL = threading.local()


class _Clock:
    """Deterministic clock: each value depends only on (tick, camera, call index in that fetch)."""

    def __init__(self) -> None:
        self.tick = 0

    def _v(self, kind: int) -> float:
        cid = getattr(_LOCAL, "cid", None)
        if cid is None:
            return 1000.0 + self.tick + kind * 1e-4
        k = _LOCAL.k
        _LOCAL.k += 1
        return 1000.0 + self.tick + CIDS.index(cid) * 0.01 + k * 1e-4 + kind * 1e-6

    def perf_counter(self) -> float:
        return self._v(1)

    def monotonic(self) -> float:
        return self._v(2)

    def time(self) -> float:
        return 1.7e9 + self._v(3)

    @staticmethod
    def sleep(s: float) -> None:
        time.sleep(s)


class _Cam:
    """stream_raw like BeamNGpy 1.36: RGBA bytes (+ depth/annotation), no GE request."""

    def __init__(self, cid: str, idx: int, w: int = 64, h: int = 48) -> None:
        self.name = f"gvd_collect_{cid}"
        self.cid = cid
        self.idx = idx
        self.resolution = (w, h)
        gt = cid in GT_CIDS
        self.is_render_depth = gt
        self.is_render_annotations = gt
        self.near_far_planes = (0.05, 300.0)
        self.gvd_sem_palette = {"road": (128, 64, 128), "car": (0, 0, 142)}
        self.tick = 0
        self.fail: BaseException | None = None
        self.reads = 0
        self.threads: set[str] = set()
        self._frame = self._make(0)

    def _make(self, t: int) -> bytes:
        w, h = self.resolution
        rng = np.random.default_rng(1000 * self.idx + t)
        return rng.integers(1, 256, size=(h, w, 4), dtype=np.uint8).tobytes()

    def set_tick(self, t: int) -> None:
        self.tick = t
        # Same picture on some ticks (repeat), a new one on others (changed).
        if (t * 7 + self.idx) % 3:
            self._frame = self._make(t)

    def stream_raw(self):
        self.threads.add(threading.current_thread().name)
        self.reads += 1
        jitter = np.random.default_rng(self.tick * 31 + self.idx).uniform(0.0, 0.002)
        time.sleep(jitter)
        if self.fail is not None:
            raise self.fail
        raw = {"colour": self._frame}
        w, h = self.resolution
        if self.is_render_depth:
            raw["depth"] = np.full((h, w), 0.01 * (1 + self.idx), dtype=np.float32).tobytes()
        if self.is_render_annotations:
            ann = np.zeros((h, w, 4), dtype=np.uint8)
            ann[..., :3] = (128, 64, 128)
            raw["annotation"] = ann.tobytes()
        return raw


def _rig() -> dict:
    return {cid: _Cam(cid, i) for i, cid in enumerate(CIDS)}


def _old_bgr(colour: bytes, res) -> np.ndarray:
    w, h = res
    arr = np.frombuffer(colour, dtype=np.uint8)[: w * h * 4].reshape(h, w, 4)
    return np.ascontiguousarray(arr[:, :, :3][:, :, ::-1])


def _run(collect, threads: int, ticks: int = 60, fail: dict | None = None):
    """Run ``ticks`` polls with the deterministic clock; return per-tick (frames, stamps, reasons, gt)."""
    clock = _Clock()
    cams = _rig()
    real_time, real_fetch = collect.time, collect._fetch_camera

    def fetch(cid, cam):
        _LOCAL.cid, _LOCAL.k = cid, 0
        try:
            return real_fetch(cid, cam)
        finally:
            _LOCAL.cid = None

    collect.time = clock  # type: ignore[assignment]
    collect._fetch_camera = fetch
    collect._CAP_PREV.clear()
    out = []
    try:
        for t in range(ticks):
            clock.tick = t
            for cam in cams.values():
                cam.set_tick(t)
                cam.fail = (fail or {}).get((t, cam.cid))
            frames, stamps, reasons = collect._poll_cameras(cams, threads=threads)
            out.append((frames, stamps, reasons, collect.take_train_gt()))
    finally:
        collect.time = real_time
        collect._fetch_camera = real_fetch
        collect._CAP_PREV.clear()
    return out, cams


# ----------------------------------------------------------------- AC1 flag

def check_threads_flag_env_and_precedence() -> None:
    import scripts.collect_scene_lanes as collect

    p = collect.build_parser()
    assert p.parse_args([]).cam_fetch_threads is None
    assert p.parse_args(["--cam-fetch-threads", "2"]).cam_fetch_threads == 2
    res = collect.resolve_cam_fetch_threads
    # default (no flag, no env): main's behaviour since 533be8f, one worker per camera
    assert res(p.parse_args([]), {}, 8) == 8
    assert res(p.parse_args(["--cam-fetch-threads", "0"]), {}, 8) == 0
    assert res(p.parse_args([]), {"GVD_CAM_FETCH_THREADS": "2"}, 8) == 2
    assert res(p.parse_args(["--cam-fetch-threads", "1"]), {"GVD_CAM_FETCH_THREADS": "2"}, 8) == 1  # CLI > env
    assert res(p.parse_args(["--cam-fetch", "serial"]), {"GVD_CAM_FETCH_THREADS": "8"}, 8) == 0  # serial wins
    assert res(p.parse_args(["--cam-fetch", "serial", "--cam-fetch-threads", "4"]), {}, 8) == 0
    for bad in ("-1", "x", "1.5"):
        try:
            res(p.parse_args([]), {"GVD_CAM_FETCH_THREADS": bad}, 8)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad env {bad!r} accepted")
    try:
        p.parse_args(["--cam-fetch-threads", "-1"])
    except SystemExit:
        pass
    else:
        raise AssertionError("--cam-fetch-threads -1 accepted")
    print("flag: --cam-fetch-threads N, env GVD_CAM_FETCH_THREADS, CLI > env > one per camera; --cam-fetch serial = 0")


# ----------------------------------------------------------------- AC1 identity

def _same(a, b, label: str) -> None:
    fa, sa, ra, ga = a
    fb, sb, rb, gb = b
    assert list(fa) == list(fb), (label, list(fa), list(fb))
    for cid in fa:
        assert fa[cid].dtype == fb[cid].dtype and fa[cid].shape == fb[cid].shape, (label, cid)
        assert fa[cid].tobytes() == fb[cid].tobytes(), (label, cid)
    assert list(sa) == list(sb) and sa == sb, (label, sa, sb)
    assert ra == rb, (label, ra, rb)
    assert list(ga) == list(gb), (label, list(ga), list(gb))
    for k in ga:
        assert ga[k].tobytes() == gb[k].tobytes(), (label, k)


def check_threads_identical_to_serial_and_old_path() -> None:
    import scripts.collect_scene_lanes as collect
    from python.data.capture_stamp import capture_bracket, frame_sig

    ref, ref_cams = _run(collect, 0)
    hows = {s.get("cap_how") for _f, st, _r, _g in ref for s in st.values()}
    assert {"first", "changed", "repeat"} <= hows, hows
    for n in (1, 2, 8):
        got, cams = _run(collect, n)
        assert len(got) == len(ref) == 60
        for t, (a, b) in enumerate(zip(ref, got)):
            _same(a, b, f"threads={n} tick={t}")
        if n > 1:
            assert all(any(x.startswith("gvd-cam-fetch") for x in c.threads) for c in cams.values())
    assert all(not any(x.startswith("gvd-cam-fetch") for x in c.threads) for c in ref_cams.values())
    # threads=0 is the old serial path: numpy RGBA->BGR frames, full-frame sha256 sig brackets.
    prev: dict = {}
    clock_cams = _rig()
    for t, (frames, stamps, _r, _g) in enumerate(ref):
        for cid, cam in clock_cams.items():
            cam.set_tick(t)
            want = _old_bgr(cam._frame, cam.resolution)
            assert frames[cid].tobytes() == want.tobytes(), (t, cid)
            st = stamps[cid]
            fields, prev[cid] = capture_bracket(prev.get(cid), st["pc_before"], st["pc_after"], frame_sig(want))
            for key, val in fields.items():
                assert st[key] == val, (t, cid, key, st[key], val)
    print("identity: threads 0/1/2/8 same bytes, stamps, cap_* and order over 60 jittered ticks; "
          "threads=0 == old serial path (numpy BGR + full sha256 sig)")


def check_failing_camera_isolated_and_loud() -> None:
    import scripts.collect_scene_lanes as collect

    fail = {(5, "pillarL"): TimeoutError("shm read timed out"), (9, "main"): TimeoutError("late")}
    ref, _ = _run(collect, 0, ticks=12, fail=fail)
    for n in (1, 2, 8):
        got, _ = _run(collect, n, ticks=12, fail=fail)
        for t, (a, b) in enumerate(zip(ref, got)):
            _same(a, b, f"fail threads={n} tick={t}")
    f5, s5, r5, _ = ref[5]
    assert "pillarL" not in f5 and r5 == {"pillarL": "stream_raw TimeoutError: shm read timed out"}, r5
    assert list(f5) == [c for c in CIDS if c != "pillarL"], list(f5)
    # pillarL's next good read brackets from its last good read (main's rule, unchanged here)
    assert ref[6][1]["pillarL"]["cap_lo"] == ref[4][1]["pillarL"]["pc_before"], ref[6][1]["pillarL"]

    # An exception after the read (decode) is raised in camera order and never swallowed.
    from python.sensors import cameras

    real = cameras.colour_to_bgr
    for n in (0, 1, 2, 8):
        cams = _rig()
        bad = cams["wide"]

        def boom(colour, resolution=None, *, tone=False, _real=real, _bad=bad):
            if resolution == _bad.resolution and colour is _bad._frame:
                raise RuntimeError("decode exploded")
            return _real(colour, resolution, tone=tone)

        cameras.colour_to_bgr = boom
        try:
            try:
                collect._poll_cameras(cams, threads=n)
            except RuntimeError as exc:
                assert "decode exploded" in str(exc), exc
            else:
                raise AssertionError(f"threads={n}: decode error swallowed")
        finally:
            cameras.colour_to_bgr = real
        if n:
            # every camera was still read once (no orphaned work left for the next tick)
            assert all(c.reads == 1 for c in cams.values()), {c.cid: c.reads for c in cams.values()}
        # the pool keeps working on the next tick
        frames, _s, reasons = collect._poll_cameras(cams, threads=n)
        assert list(frames) == list(CIDS) and not reasons, reasons
    collect.take_train_gt()
    print("failure: a timed-out camera is dropped with its reason, others keep order; a decode error "
          "is raised in every mode, the pool survives")


# ----------------------------------------------------------------- AC1 pool

def _fetch_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("gvd-cam-fetch")]


def check_pool_created_once_no_growth_and_shutdown() -> None:
    import scripts.collect_scene_lanes as collect

    collect._shutdown_fetch_pool()
    assert not _fetch_threads(), _fetch_threads()
    cams = _rig()
    pools = set()
    peak = 0
    for t in range(50):
        for cam in cams.values():
            cam.set_tick(t)
        collect._poll_cameras(cams, threads=8)
        pools.add(id(collect._FETCH_POOL["pool"]))
        peak = max(peak, len(_fetch_threads()))
    assert len(pools) == 1, pools
    assert 1 <= peak <= 8, peak
    # a smaller N on the same run does not build a second pool or grow it
    collect._poll_cameras(cams, threads=2)
    assert len(_fetch_threads()) <= 8
    collect._shutdown_fetch_pool()
    assert collect._FETCH_POOL["pool"] is None
    deadline = time.monotonic() + 5.0
    while _fetch_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _fetch_threads(), _fetch_threads()
    collect._shutdown_fetch_pool()  # idempotent
    # Ctrl-C mid-tick: KeyboardInterrupt from a camera propagates; shutdown still leaves no thread.
    cams["rear"].fail = KeyboardInterrupt()
    try:
        collect._poll_cameras(cams, threads=8)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("KeyboardInterrupt swallowed")
    collect._shutdown_fetch_pool()
    assert not _fetch_threads(), _fetch_threads()
    collect.take_train_gt()

    # _main's outer finally (exit, exception and Ctrl-C) shuts the pool down first.
    src = (ROOT / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_main")
    finals = [n for n in ast.walk(main_fn) if isinstance(n, ast.Try) and n.finalbody]
    calls = {
        c.func.id
        for f in finals
        for c in ast.walk(ast.Module(body=f.finalbody, type_ignores=[]))
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    }
    assert "_shutdown_fetch_pool" in calls, sorted(calls)
    assert "release_tech_beamngpy" in calls
    print("pool: created once, <= N threads over 50 ticks, shut down (idempotent, also after Ctrl-C); "
          "_main's finally calls _shutdown_fetch_pool")


# ----------------------------------------------------------------- AC2 BGR

def check_colour_to_bgr_pixel_identical() -> None:
    import cv2

    from python.sensors import cameras
    from python.sensors.cameras import colour_to_bgr

    rng = np.random.default_rng(7)
    w, h = 37, 23
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    want = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    assert np.array_equal(want, np.ascontiguousarray(rgba[:, :, :3][:, :, ::-1]))
    sq = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
    cases = {
        "rgba_bytes_res": (rgba.tobytes(), (w, h), want),
        "rgba_memoryview_res": (memoryview(rgba.tobytes()), (w, h), want),
        "rgba_bytearray_res": (bytearray(rgba.tobytes()), (w, h), want),
        "rgb_bytes_res": (rgb.tobytes(), (w, h), want),
        "rgba_bytes_square_guess": (sq.tobytes(), None, cv2.cvtColor(sq, cv2.COLOR_RGBA2BGR)),
        "rgba_ndarray": (rgba, None, want),
        "rgba_ndarray_readonly": (np.frombuffer(rgba.tobytes(), np.uint8).reshape(h, w, 4), None, want),
        "rgb_ndarray": (rgb, None, want),
        "rgba_noncontig_view": (np.ascontiguousarray(np.pad(rgba, ((0, 0), (0, 3), (0, 0))))[:, :w], None, want),
        "rgb_float": (rgb.astype(np.float32), None, want),
    }
    try:
        from PIL import Image

        cases["pil_rgb"] = (Image.fromarray(rgb, "RGB"), None, want)
        cases["pil_rgba"] = (Image.fromarray(rgba, "RGBA"), None, want)
    except Exception:  # noqa: BLE001 — PIL optional on some hosts
        pass
    for name, (src, res, exp) in cases.items():
        got = colour_to_bgr(src, res)
        assert got is not None and got.dtype == np.uint8 and got.shape == exp.shape, (name, None if got is None else got.shape)
        assert got.flags["C_CONTIGUOUS"] and got.flags["WRITEABLE"] and got.flags["OWNDATA"] or got.base is not None, name
        assert np.array_equal(got, exp), name
        # owned: never a view into the caller's (shared-memory) buffer
        if isinstance(src, np.ndarray):
            assert not np.shares_memory(got, src), name
    # tone=True: same curve on the same pixels
    assert np.array_equal(colour_to_bgr(rgba, tone=True), cameras.recover_viewport_tone(want))
    assert colour_to_bgr(None) is None and colour_to_bgr(b"") is None
    # hot path: RGBA/RGB uint8 is one fused cv2 pass (no numpy channel-reverse copy)
    calls = []
    real = cv2.cvtColor

    def spy(*a, **k):
        calls.append(a[1] if len(a) > 1 else k.get("code"))
        return real(*a, **k)

    cv2.cvtColor = spy
    try:
        colour_to_bgr(rgba.tobytes(), (w, h))
        colour_to_bgr(rgb)
    finally:
        cv2.cvtColor = real
    assert calls == [cv2.COLOR_RGBA2BGR, cv2.COLOR_RGB2BGR], calls
    print(f"bgr: colour_to_bgr pixel-identical to cv2/numpy for {len(cases)} input kinds + tone; fused cv2 pass")


def check_bgr_consumers_pixel_identical() -> None:
    """Every colour_to_bgr caller (notes bgr_consumers.md) vs cv2 RGBA->BGR, and the PNG the writer saves."""
    import cv2

    import scripts.collect_scene_lanes as collect
    from python.data.raw_frames import encode_cameras
    from python.sensors import cameras

    rng = np.random.default_rng(3)
    w, h = 40, 30
    rgba = rng.integers(1, 256, size=(h, w, 4), dtype=np.uint8)
    want = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    class Live:
        resolution = (w, h)

        def stream_raw(self):
            return {"colour": rgba.tobytes()}

        def poll(self):
            return {"color": rgba.tobytes()}

    got = {
        # python/sensors/cameras.py _reading_colour (live grab / stream / poll paths)
        "cameras._reading_colour colour": cameras._reading_colour({"colour": rgba.tobytes()}, (w, h)),
        "cameras._reading_colour color": cameras._reading_colour({"color": memoryview(rgba.tobytes())}, (w, h)),
        # python/sensors/cameras.py read_camera_colour (main stream_raw; legacy companion poll)
        "cameras.read_camera_colour main": cameras.read_camera_colour(Live(), cid="main", resolution=(w, h)),
        "cameras.read_camera_colour poll": cameras.read_camera_colour(Live(), cid="wide", resolution=(w, h)),
        # scripts/collect_scene_lanes.py _read_camera: dict (stream_raw) and ndarray replies
        "collect._read_camera dict": collect._read_camera("main", Live(), {})[0],
        "collect._read_camera ndarray": collect._read_camera(
            "main", type("A", (), {"resolution": (w, h), "stream_raw": lambda self: rgba.copy()})(), {})[0],
    }
    for name, img in got.items():
        assert img is not None and img.dtype == np.uint8 and np.array_equal(img, want), name
    # scripts/profile_collect_tick.py calls colour_to_bgr(collect._colour(raw)) — same function
    assert np.array_equal(cameras.colour_to_bgr(collect._colour({"colour": rgba.tobytes()}), (w, h)), want)
    # raw_frames.encode_cameras (writer): same PNG bytes as the old numpy frame
    old = np.ascontiguousarray(rgba[:, :, :3][:, :, ::-1])
    assert encode_cameras({"main": got["collect._read_camera dict"]}) == encode_cameras({"main": old})
    print(f"bgr consumers: {len(got) + 1} call sites pixel-identical to cv2 RGBA->BGR; writer PNG bytes unchanged")


# ----------------------------------------------------------------- AC4 / CE2: full-frame sig brackets

def check_ce2_sub_bound_change_matches_main_brackets() -> None:
    """One 4x4 cam, reads at [0,1], [10,11], [20,21] of A, A, A with pixel (0,1)=255.

    Main's full frame_sig gives changed [10, 21] on the third read. The recorder
    path must match that exactly (Skeptic: Major under AC4). Base A is filled
    with 1 so _read_camera does not drop an all-zero frame as unrendered; the
    sampled stride-4 grid still misses pixel (0,1), which is what 292b14e did.
    """
    import scripts.collect_scene_lanes as collect
    from python.data.capture_stamp import capture_bracket, frame_sig

    class _SeqClock:
        def __init__(self, perfs: list[float]) -> None:
            self.perfs = list(perfs)
            self.i = 0

        def perf_counter(self) -> float:
            v = self.perfs[self.i]
            self.i += 1
            return v

        def monotonic(self) -> float:
            return 100.0

        def time(self) -> float:
            return 1.7e9

        @staticmethod
        def sleep(s: float) -> None:
            return None

    class _Cam:
        def __init__(self) -> None:
            self.name = "gvd_collect_main"
            self.resolution = (4, 4)
            self.is_render_depth = False
            self.is_render_annotations = False
            self.gvd_transport = "shmem"
            self.rgba = np.ones((4, 4, 4), np.uint8)
            self.rgba[..., 3] = 255

        def set_third(self) -> None:
            self.rgba = self.rgba.copy()
            self.rgba[0, 1, :3] = 255

        def stream_raw(self):
            return {"colour": self.rgba.tobytes()}

    cam = _Cam()
    clock = _SeqClock([0.0, 1.0, 10.0, 11.0, 20.0, 21.0])
    real_time = collect.time
    collect.time = clock  # type: ignore[assignment]
    collect._CAP_PREV.clear()
    stamps = []
    frames = []
    try:
        for i in range(3):
            if i == 2:
                cam.set_third()
            fr, st, reasons = collect._poll_cameras({"main": cam}, threads=0)
            assert not reasons, reasons
            frames.append(fr["main"])
            s = st["main"]
            stamps.append((s.get("cap_how"), s.get("cap_lo"), s.get("cap_hi")))
    finally:
        collect.time = real_time
        collect._CAP_PREV.clear()

    want = [("first", None, 1.0), ("changed", 0.0, 11.0), ("changed", 10.0, 21.0)]
    assert stamps == want, stamps
    prev: dict = {}
    ref = []
    for i, img in enumerate(frames):
        f, prev = capture_bracket(prev, 10.0 * i, 10.0 * i + 1, frame_sig(img))
        ref.append((f["cap_how"], f["cap_lo"], f["cap_hi"]))
    assert ref == want, ref
    # The zero-base min repro (Breaker's script) is the same third bracket via frame_sig.
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[0, 1] = 255
    prev = {}
    zero_out = []
    for i, img in enumerate((a, a, b)):
        f, prev = capture_bracket(prev, 10.0 * i, 10.0 * i + 1, frame_sig(img))
        zero_out.append((f["cap_how"], f["cap_lo"], f["cap_hi"]))
    assert zero_out == want, zero_out
    print("CE2: 4x4 cam A, A, A-with-pixel-(0,1)=255 -> changed [10, 21] (matches main)")


def check_fetch_uses_full_frame_sig() -> None:
    import scripts.collect_scene_lanes as collect
    from python.data import capture_stamp
    from python.data.capture_stamp import frame_sig

    assert not hasattr(capture_stamp, "frame_sig_strided"), "strided sig must stay deleted"
    cams = _rig()
    seen = []
    real = capture_stamp.frame_sig

    def spy(img, *a, **k):
        seen.append(img.shape)
        return real(img, *a, **k)

    capture_stamp.frame_sig = spy
    try:
        frames, stamps, _r = collect._poll_cameras(cams, threads=0)
    finally:
        capture_stamp.frame_sig = real
    collect.take_train_gt()
    assert len(seen) == len(CIDS), seen
    for cid, img in frames.items():
        assert stamps[cid].get("cap_how") in {"first", "changed", "repeat"}
        # first tick: every cam is "first"; the window sig still equals full frame_sig
        fields, _ = capture_stamp.capture_bracket(None, stamps[cid]["pc_before"], stamps[cid]["pc_after"], frame_sig(img))
        for key, val in fields.items():
            assert stamps[cid][key] == val, (cid, key, stamps[cid][key], val)
    print("fetch: _fetch_camera signs with full frame_sig; frame_sig_strided is gone")


def check_threads_match_serial_and_main_with_sub_bound_changes() -> None:
    """N in {0,1,2,8,16}: bytes, cap stamps and row order match serial and main
    when some ticks change only a 1x1, a 3x3, or a thin strip (sub-bound).
    """
    import scripts.collect_scene_lanes as collect
    from python.data.capture_stamp import capture_bracket, frame_sig

    class _SubCam(_Cam):
        def _make(self, t: int) -> bytes:
            w, h = self.resolution
            rng = np.random.default_rng(1000 * self.idx)
            base = rng.integers(1, 256, size=(h, w, 4), dtype=np.uint8)
            # Apply t cumulative mutations so the picture is a function of t only.
            img = base
            for k in range(1, t + 1):
                img = img.copy()
                kind = (k + self.idx) % 6
                if kind == 0:
                    continue  # repeat previous
                if kind == 1:
                    img[0, 1, :3] ^= np.uint8(0xFF)  # 1x1, missed by stride 4
                elif kind == 2:
                    img[0:3, 1:4, :3] ^= np.uint8(0xFF)  # 3x3 between samples
                elif kind == 3:
                    img[1:4, :, :3] ^= np.uint8(0xFF)  # 3-row full-width strip
                elif kind == 4:
                    img[:, 1:4, :3] ^= np.uint8(0xFF)  # 3-col full-height strip
                else:
                    img[0:8, 0:8, :3] ^= np.uint8(0xFF)  # >=4x4
            return img.tobytes()

        def set_tick(self, t: int) -> None:
            self.tick = t
            self._frame = self._make(t)

    def run(threads: int, ticks: int = 36):
        clock = _Clock()
        cams = {cid: _SubCam(cid, i) for i, cid in enumerate(CIDS)}
        real_time, real_fetch = collect.time, collect._fetch_camera

        def fetch(cid, cam):
            _LOCAL.cid, _LOCAL.k = cid, 0
            try:
                return real_fetch(cid, cam)
            finally:
                _LOCAL.cid = None

        collect.time = clock  # type: ignore[assignment]
        collect._fetch_camera = fetch
        collect._CAP_PREV.clear()
        out = []
        try:
            for t in range(ticks):
                clock.tick = t
                for cam in cams.values():
                    cam.set_tick(t)
                frames, stamps, reasons = collect._poll_cameras(cams, threads=threads)
                out.append((frames, stamps, reasons, collect.take_train_gt()))
        finally:
            collect.time = real_time
            collect._fetch_camera = real_fetch
            collect._CAP_PREV.clear()
            collect._shutdown_fetch_pool()
        return out

    ref = run(0)
    hows = {s.get("cap_how") for _f, st, _r, _g in ref for s in st.values()}
    assert {"first", "changed", "repeat"} <= hows, hows
    for n in (1, 2, 8, 16):
        got = run(n)
        assert len(got) == len(ref)
        for t, (a, b) in enumerate(zip(ref, got)):
            _same(a, b, f"sub-bound threads={n} tick={t}")
    # threads=0 equals main: capture_bracket on the full frame_sig of each BGR frame
    prev: dict = {}
    clock_cams = {cid: _SubCam(cid, i) for i, cid in enumerate(CIDS)}
    for t, (frames, stamps, _r, _g) in enumerate(ref):
        for cid, cam in clock_cams.items():
            cam.set_tick(t)
            want = _old_bgr(cam._frame, cam.resolution)
            assert frames[cid].tobytes() == want.tobytes(), (t, cid)
            st = stamps[cid]
            fields, prev[cid] = capture_bracket(prev.get(cid), st["pc_before"], st["pc_after"], frame_sig(want))
            for key, val in fields.items():
                assert st[key] == val, (t, cid, key, st[key], val)
            assert list(stamps) == list(CIDS)
    print("identity (sub-bound): threads 0/1/2/8/16 same bytes, cap stamps and order over 36 ticks "
          "with 1x1, 3x3, 3-row, 3-col and 8x8 changes; threads=0 == main (full frame_sig brackets)")


# ----------------------------------------------------------------- pytest

def test_threads_flag_env_and_precedence() -> None:
    check_threads_flag_env_and_precedence()


def test_threads_identical_to_serial_and_old_path() -> None:
    check_threads_identical_to_serial_and_old_path()


def test_failing_camera_isolated_and_loud() -> None:
    check_failing_camera_isolated_and_loud()


def test_pool_created_once_no_growth_and_shutdown() -> None:
    check_pool_created_once_no_growth_and_shutdown()


def test_colour_to_bgr_pixel_identical() -> None:
    check_colour_to_bgr_pixel_identical()


def test_bgr_consumers_pixel_identical() -> None:
    check_bgr_consumers_pixel_identical()


def test_ce2_sub_bound_change_matches_main_brackets() -> None:
    check_ce2_sub_bound_change_matches_main_brackets()


def test_fetch_uses_full_frame_sig() -> None:
    check_fetch_uses_full_frame_sig()


def test_threads_match_serial_and_main_with_sub_bound_changes() -> None:
    check_threads_match_serial_and_main_with_sub_bound_changes()


CHECKS = (
    check_threads_flag_env_and_precedence,
    check_threads_identical_to_serial_and_old_path,
    check_failing_camera_isolated_and_loud,
    check_pool_created_once_no_growth_and_shutdown,
    check_colour_to_bgr_pixel_identical,
    check_bgr_consumers_pixel_identical,
    check_ce2_sub_bound_change_matches_main_brackets,
    check_fetch_uses_full_frame_sig,
    check_threads_match_serial_and_main_with_sub_bound_changes,
)


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    failed = 0
    for check in CHECKS:
        try:
            check()
        except Exception as exc:  # noqa: BLE001 — report every check, exit non-zero
            failed += 1
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {exc}"[:600])
    if failed:
        print(f"test_cam_fetch_threads: {failed}/{len(CHECKS)} FAIL")
        return 1
    print("test_cam_fetch_threads: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
