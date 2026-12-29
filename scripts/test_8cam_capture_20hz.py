#!/usr/bin/env python3
"""Adversarial, property, fuzz, and invariant tests for 8-cam 20Hz capture speedup."""

from __future__ import annotations

import copy
import math
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except Exception:
    HAS_HYPOTHESIS = False

import python.sensors.cameras as cam_mod
from python.data.strip_writer import (
    CANVAS_H,
    CANVAS_W,
    SECTORS,
    STRIP_ORDER,
    ReusableStripComposer,
    compose_strip,
    sector_width,
)
from python.sensors.cameras import (
    CAM_IDS,
    CAPTURE_PRESETS,
    BeamNGPyBackend,
    _IO_BUSY,
    _IO_TIMEOUT,
    _shadow_luma_blue,
    apply_capture_preset,
    colour_to_bgr,
    companion_frame_is_flash,
    frame_is_unrendered,
    frame_signature,
    list_capture_presets,
    load_camera_config,
    preset_pixel_budget,
)


def _oracle_shadow_luma_blue(bgr: np.ndarray) -> tuple[float, float] | None:
    """Reference np.percentile oracle matching original cameras.py semantics."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] < 3 or bgr.size == 0:
        return None
    img = bgr[:, :, :3]
    if int(img.shape[0]) >= 8:
        img = img[int(img.shape[0]) * 45 // 100 :]
    sample = img.astype(np.float32, copy=False)
    if not np.isfinite(sample).all():
        return None
    luma = 0.114 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.299 * sample[:, :, 2]
    blue = sample[:, :, 0] - sample[:, :, 2]
    if int(luma.size) < 8:
        return None
    cut = float(np.percentile(luma, 45))
    dark = luma <= cut
    if int(np.count_nonzero(dark)) < 8:
        dark = np.ones(luma.shape, dtype=bool)
    return float(luma[dark].mean()), float(blue[dark].mean())


def _oracle_is_flash(new_bgr: np.ndarray, held_bgr: np.ndarray | None) -> bool:
    if held_bgr is None or frame_is_unrendered(held_bgr) or frame_is_unrendered(new_bgr):
        return False
    if new_bgr.shape[:2] != held_bgr.shape[:2]:
        return False
    ns = _oracle_shadow_luma_blue(new_bgr)
    hs = _oracle_shadow_luma_blue(held_bgr)
    if ns is None or hs is None:
        return False
    return (ns[0] - hs[0]) >= 18.0 and (ns[1] - hs[1]) >= 18.0


def _make_road_frame(h: int, w: int, b: int, g: int, r: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.empty((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.clip(b + rng.integers(-6, 7, size=(h, w)), 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip(g + rng.integers(-6, 7, size=(h, w)), 0, 255).astype(np.uint8)
    base[:, :, 2] = np.clip(r + rng.integers(-6, 7, size=(h, w)), 0, 255).astype(np.uint8)
    # Bright sky in top 45% + white lane stripe in bottom 55%
    base[: max(1, h * 45 // 100), :, :] = (220, 200, 180)
    if w >= 12:
        base[h * 45 // 100 :, w // 2 - 2 : w // 2 + 2, :] = 250
    return base


def test_flash_oracle_small_exact_and_large_bounded() -> None:
    """Fast flash detector matches np.percentile oracle on small, large, and adversarial frames."""
    # 1. Exact agreement on small frames (< 32x32, no stride)
    rng = np.random.default_rng(1337)
    for h, w in ((8, 8), (12, 16), (24, 24), (31, 31)):
        for _ in range(12):
            arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            got = _shadow_luma_blue(arr)
            ref = _oracle_shadow_luma_blue(arr)
            assert got is not None and ref is not None
            assert abs(got[0] - ref[0]) < 1e-4, (got, ref)
            assert abs(got[1] - ref[1]) < 1e-4, (got, ref)

    # 2. Large-frame semantic equivalence across normal, flash, warm-bright, blue-dark, swapped
    for h, w in ((240, 320), (288, 384), (480, 640), (720, 960)):
        settled = _make_road_frame(h, w, b=70, g=70, r=70, seed=1)
        flash = _make_road_frame(h, w, b=150, g=110, r=80, seed=2)
        warm_bright = _make_road_frame(h, w, b=110, g=120, r=125, seed=3)
        blue_dark = _make_road_frame(h, w, b=95, g=65, r=55, seed=4)
        swapped = settled[:, :, ::-1].copy()
        assert companion_frame_is_flash(flash, settled) is True
        assert _oracle_is_flash(flash, settled) is True
        assert companion_frame_is_flash(warm_bright, settled) is False
        assert companion_frame_is_flash(blue_dark, settled) is False
        assert companion_frame_is_flash(swapped, settled) is False
        assert companion_frame_is_flash(settled, settled) is False
        # Cached held_stats parity
        hs = _shadow_luma_blue(settled)
        assert hs is not None
        assert companion_frame_is_flash(flash, settled, held_stats=hs) is True
        assert companion_frame_is_flash(warm_bright, settled, held_stats=hs) is False

    # 3. Adversarial / degenerate / NaN / Inf / flat / spike frames
    valid = _make_road_frame(32, 32, 70, 70, 70, seed=9)
    bad_inputs: list[Any] = [
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((1, 1, 3), dtype=np.uint8),
        np.full((4, 4, 3), 255, dtype=np.uint8),
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.full((32, 32, 3), 255, dtype=np.uint8),
        np.full((32, 32, 3), np.nan, dtype=np.float32),
        np.full((32, 32, 3), np.inf, dtype=np.float32),
        np.full((32, 32, 3), -np.inf, dtype=np.float32),
        np.full((16, 16, 3), 120, dtype=np.uint8),  # shape mismatch vs valid
    ]
    nan_mixed = valid.astype(np.float32)
    nan_mixed[20, 10, 0] = np.nan
    assert _shadow_luma_blue(nan_mixed) is None
    inf_mixed = valid.astype(np.float32)
    inf_mixed[20, 10, 0] = np.inf
    assert _shadow_luma_blue(inf_mixed) is None
    bad_inputs.append(nan_mixed)
    spike = np.zeros((64, 64, 3), dtype=np.uint8)
    spike[0, 0, 0] = 255
    bad_inputs.append(spike)
    for bad in bad_inputs:
        res1 = companion_frame_is_flash(bad, valid)
        res2 = companion_frame_is_flash(valid, bad)
        assert isinstance(res1, bool) and isinstance(res2, bool)
        if isinstance(bad, np.ndarray) and bad.ndim == 3 and bad.shape[:2] == valid.shape[:2]:
            if np.issubdtype(bad.dtype, np.floating) and not np.isfinite(bad).all():
                assert res1 is False and res2 is False

    # 4. Hypothesis / seeded property test on random uniform + shifted frames
    def _check_prop(b0: int, g0: int, r0: int, db: int, dg: int, dr: int) -> None:
        h, w = 24, 24
        held = np.empty((h, w, 3), dtype=np.uint8)
        held[:, :, 0] = b0
        held[:, :, 1] = g0
        held[:, :, 2] = r0
        new = np.empty((h, w, 3), dtype=np.uint8)
        new[:, :, 0] = max(0, min(255, b0 + db))
        new[:, :, 1] = max(0, min(255, g0 + dg))
        new[:, :, 2] = max(0, min(255, r0 + dr))
        assert companion_frame_is_flash(new, held) == _oracle_is_flash(new, held)

    if HAS_HYPOTHESIS:
        @settings(max_examples=80, deadline=None)
        @given(
            b0=st.integers(0, 255),
            g0=st.integers(0, 255),
            r0=st.integers(0, 255),
            db=st.integers(-120, 120),
            dg=st.integers(-120, 120),
            dr=st.integers(-120, 120),
        )
        def _hyp(b0: int, g0: int, r0: int, db: int, dg: int, dr: int) -> None:
            _check_prop(b0, g0, r0, db, dg, dr)

        _hyp()
    else:
        prng = np.random.default_rng(2026)
        for _ in range(80):
            vals = prng.integers(0, 256, size=3)
            deltas = prng.integers(-120, 121, size=3)
            _check_prop(
                int(vals[0]), int(vals[1]), int(vals[2]),
                int(deltas[0]), int(deltas[1]), int(deltas[2]),
            )

    # 4b. M01: same buffer compared against itself returns False, but in-place overwrite
    # with pre-overwrite held_stats MUST detect flash (no identity short-circuit bypass).
    buf = _make_road_frame(64, 64, 70, 70, 70, seed=21)
    assert companion_frame_is_flash(buf, buf) is False
    pre_stats = _shadow_luma_blue(buf)
    assert pre_stats is not None
    buf[:] = _make_road_frame(64, 64, 160, 115, 80, seed=22)
    assert companion_frame_is_flash(buf, buf, held_stats=pre_stats) is True

    # 4c. M02: caller-supplied held_stats is actually used (even when it disagrees with held_bgr)
    flash_f = _make_road_frame(64, 64, 160, 115, 80, seed=23)
    flash_f2 = flash_f.copy()
    dark_f = _make_road_frame(64, 64, 70, 70, 70, seed=24)
    assert companion_frame_is_flash(flash_f, flash_f2) is False
    assert companion_frame_is_flash(flash_f, flash_f2, held_stats=(50.0, 2.0)) is True
    flash_stats = _shadow_luma_blue(flash_f)
    assert flash_stats is not None
    assert companion_frame_is_flash(flash_f, dark_f) is True
    assert companion_frame_is_flash(flash_f, dark_f, held_stats=flash_stats) is False

    # 4d. M03: held frame replacement invalidates flash stats cache both via _store_frame
    # and via direct _cache_frames replacement (proving entry[0] == hid defense-in-depth).
    be_m03 = _make_stub_backend()
    try:
        be_m03._cache_frames["wide"] = dark_f
        assert be_m03._check_companion_flash("wide", flash_f) is True
        assert "wide" in be_m03._flash_ref_stats
        # Direct replacement bypassing _store_frame -> id() check must recompute!
        be_m03._cache_frames["wide"] = flash_f2
        assert be_m03._check_companion_flash("wide", flash_f) is False
        # Via _store_frame -> must pop stale cache entry and recompute
        be_m03._cache_frames["wide"] = dark_f
        be_m03._flash_ref_stats.clear()
        assert be_m03._check_companion_flash("wide", flash_f) is True
        assert "wide" in be_m03._flash_ref_stats
        be_m03._store_frame("wide", flash_f2, 2.0, {}, {}, {})
        assert "wide" not in be_m03._flash_ref_stats
        assert be_m03._check_companion_flash("wide", flash_f) is False
    finally:
        be_m03.close()

    # 4e. M05: non-square crops where only ONE dim >= 64 (or >= 32) must NOT over-stride
    # Input height=40 -> bottom 55% crop has h_crop=22 (<32), w_crop=80 (>=64).
    # Put bright stripe on every 4th row/col; unstrided dark mean is ~40, [::4, ::4] would be 200.
    ns1 = np.full((40, 80, 3), 40, dtype=np.uint8)
    ns1[18::4, ::4, :] = 200
    s_ns1 = _shadow_luma_blue(ns1)
    assert s_ns1 is not None and s_ns1[0] < 60.0, f"M05 wide-short crop over-strided: {s_ns1}"
    # Tall-narrow: input height=140 -> h_crop=77 (>=64), w_crop=20 (<32).
    ns2 = np.full((140, 20, 3), 40, dtype=np.uint8)
    ns2[63::4, ::4, :] = 200
    s_ns2 = _shadow_luma_blue(ns2)
    assert s_ns2 is not None and s_ns2[0] < 60.0, f"M05 tall-narrow crop over-strided: {s_ns2}"
    # Medium-tier elif check: h_crop=22 (<32), w_crop=40 (>=32); stripe on every 2nd row/col.
    ns3 = np.full((40, 40, 3), 40, dtype=np.uint8)
    ns3[18::2, ::2, :] = 200
    s_ns3 = _shadow_luma_blue(ns3)
    assert s_ns3 is not None and s_ns3[0] < 60.0, f"M05 elif non-square crop over-strided: {s_ns3}"

    # 4f. M06: small array with non-integral 0.45 * (n - 1) matches np.percentile(..., 45)
    # shape=(4, 5, 3) -> h=4 < 8 (no crop), n=20, pos=0.45*19=8.55, lo=8 (9 dark elems >= 8).
    # Distinct sorted values ensure lo=8 vs lo=9 (e.g. 0.45*n) produces distinct dark means.
    vals20 = np.array([10 + i * 10 for i in range(20)], dtype=np.uint8).reshape(4, 5)
    arr20 = np.stack([vals20, vals20, vals20], axis=2)
    s20 = _shadow_luma_blue(arr20)
    ref20 = _oracle_shadow_luma_blue(arr20)
    assert s20 is not None and ref20 is not None
    assert abs(s20[0] - ref20[0]) < 1e-4, (s20, ref20)
    assert abs(s20[0] - 50.0) < 1e-4, f"expected exact 9-elem dark mean 50.0, got {s20[0]}"

    # 4g. M07: non-finite held_stats (NaN, +Inf, -Inf) must safely return False
    # (-inf is critical because new_blue - (-inf) == +inf >= 18.0 without isfinite guard!)
    for bad_hs in (
        (50.0, float("nan")),
        (50.0, float("inf")),
        (50.0, float("-inf")),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (float("-inf"), 0.0),
    ):
        assert companion_frame_is_flash(flash_f, dark_f, held_stats=bad_hs) is False, bad_hs

    # 5. Speed invariant: 7 companions @ 640x480 with cached held_stats < 20 ms
    settled640 = _make_road_frame(480, 640, 70, 70, 70, seed=11)
    new640 = _make_road_frame(480, 640, 72, 71, 69, seed=12)
    hs640 = _shadow_luma_blue(settled640)
    assert hs640 is not None
    # warmup
    companion_frame_is_flash(new640, settled640, held_stats=hs640)
    t0 = time.perf_counter()
    for _ in range(7):
        assert companion_frame_is_flash(new640, settled640, held_stats=hs640) is False
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 20.0, f"7x flash check too slow: {dt_ms:.2f} ms"


def _make_stub_backend(capture_preset: str | None = None, long_side: int = 640) -> BeamNGPyBackend:
    be = BeamNGPyBackend(
        long_side=long_side,
        config=load_camera_config(),
        tech_config={"wait_vehicle_s": 0, "launch": False, "host": "127.0.0.1", "port": 1},
        capture_preset=capture_preset,
    )
    be._ok = True
    return be


def test_io_call_persistent_worker_zero_spawn_and_timeout() -> None:
    """_io_call reuses a persistent worker (zero per-tick thread spawn), bounds hangs, and cleans up."""
    be = _make_stub_backend()
    orig_init = threading.Thread.__init__
    created_names: list[str] = []

    def _counting_init(self_t: threading.Thread, *args: Any, **kwargs: Any) -> None:
        created_names.append(str(kwargs.get("name", "")))
        orig_init(self_t, *args, **kwargs)

    try:
        threading.Thread.__init__ = _counting_init  # type: ignore[method-assign]
        # First call may lazily start the 1 persistent worker thread
        assert be._io_call("main", "stream", lambda: 123) == 123
        after_first = len(created_names)
        assert after_first <= 1, f"expected <=1 worker thread, got {created_names}"

        # 80 more calls (10 full 8-cam ticks): ZERO new OS threads spawned!
        for i in range(80):
            assert be._io_call("main", "stream", lambda v=i: v * 2) == i * 2
        assert len(created_names) == after_first, f"spawned threads on steady state: {created_names}"

        # Exception inside fn() returns None and keeps worker healthy
        def _boom() -> Any:
            raise RuntimeError("boom")

        assert be._io_call("wide", "poll", _boom) is None
        assert be._io_call("wide", "poll", lambda: "alive") == "alive"
        assert len(created_names) == after_first

        # Timeout & busy semantics
        release = threading.Event()

        def _hang() -> str:
            release.wait(1.0)
            return "late_val"

        saved_budget = cam_mod.CAM_READ_BUDGET_S
        try:
            cam_mod.CAM_READ_BUDGET_S = 0.03
            got = be._io_call("wide", "poll", _hang)
            assert got is _IO_TIMEOUT
            assert be._read_blocked is True
            assert be._io_busy() is True
            assert be._socket_io_busy() is True
            # Concurrent call immediately returns _IO_BUSY without spawning another thread
            assert be._io_call("main", "stream", lambda: 99) is _IO_BUSY
            assert len(created_names) == after_first
        finally:
            cam_mod.CAM_READ_BUDGET_S = saved_budget
            release.set()

        # Join handle and reap
        if be._io_thread is not None:
            be._io_thread.join(1.0)
        assert be._io_busy() is False
        be._reap_if_done()
        assert be._io_call("main", "stream", lambda: "recovered") == "recovered"

        # Stream timeout must NOT mark _socket_io_busy()
        release2 = threading.Event()
        saved_budget2 = cam_mod.CAM_READ_BUDGET_S
        try:
            cam_mod.CAM_READ_BUDGET_S = 0.03
            got2 = be._io_call("main", "stream", lambda: (release2.wait(1.0), "ok")[1])
            assert got2 is _IO_TIMEOUT
            assert be._io_busy() is True
            assert be._socket_io_busy() is False
        finally:
            cam_mod.CAM_READ_BUDGET_S = saved_budget2
            release2.set()
        if be._io_thread is not None:
            be._io_thread.join(1.0)
        be._reap_if_done()
    finally:
        threading.Thread.__init__ = orig_init  # type: ignore[method-assign]
        be.close()

    # After close(), persistent worker is shut down (no leaked thread)
    assert be._io_busy() is False
    assert be._io_thread is None or not be._io_thread.is_alive()
    worker = getattr(be, "_io_worker", None)
    if worker is not None:
        assert not worker.is_running()

    # After close(), a subsequent _io_call cleanly restarts the worker
    be._ok = True
    try:
        assert be._io_call("main", "stream", lambda: "restarted") == "restarted"

        # Late result from a timed-out call is discarded and never returned to the next caller
        rel_late = threading.Event()
        saved_b = cam_mod.CAM_READ_BUDGET_S
        try:
            cam_mod.CAM_READ_BUDGET_S = 0.02
            assert be._io_call("wide", "poll", lambda: (rel_late.wait(1.0), "stale_late")[1]) is _IO_TIMEOUT
        finally:
            cam_mod.CAM_READ_BUDGET_S = saved_b
            rel_late.set()
        if be._io_thread is not None:
            be._io_thread.join(1.0)
        # Next _io_call reaps and discards the late string result; returns only "fresh_val"
        assert be._io_call("wide", "poll", lambda: "fresh_val") == "fresh_val"

        # Late colour frame from a timed-out stream is reaped by the next _io_call into _cache_frames
        late_img = _make_road_frame(64, 64, 85, 85, 85, seed=31)
        rel_late2 = threading.Event()
        be._cache_frames.pop("wide", None)
        saved_b2 = cam_mod.CAM_READ_BUDGET_S
        try:
            cam_mod.CAM_READ_BUDGET_S = 0.02
            assert be._io_call("wide", "stream", lambda: (rel_late2.wait(1.0), {"colour": late_img})[1]) is _IO_TIMEOUT
        finally:
            cam_mod.CAM_READ_BUDGET_S = saved_b2
            rel_late2.set()
        if be._io_thread is not None:
            be._io_thread.join(1.0)
        assert be._io_call("main", "stream", lambda: "next_ok") == "next_ok"
        assert "wide" in be._cache_frames, "next _io_call must reap late finished frame"

        # BaseException kills the worker thread without hanging done.wait; next call restarts it
        class _FatalProbe(BaseException):
            pass

        def _fatal() -> Any:
            raise _FatalProbe("fatal")

        seen_fatal: list[BaseException] = []
        orig_excepthook = threading.excepthook

        def _capture_hook(args: Any) -> None:
            if isinstance(args.exc_value, _FatalProbe):
                seen_fatal.append(args.exc_value)
                return
            orig_excepthook(args)

        threading.excepthook = _capture_hook
        try:
            old_t = be._io_worker._thread
            res_fatal = be._io_call("wide", "poll", _fatal)
            assert res_fatal is None
            # Worker must detach dying thread BEFORE unblocking caller (no submit race)
            assert be._io_worker._thread is not old_t
            assert be._io_call("wide", "poll", lambda: "after_fatal") == "after_fatal"
            if old_t is not None:
                old_t.join(1.0)
            assert len(seen_fatal) == 1
        finally:
            threading.excepthook = orig_excepthook

        # External _io_thread compatibility (if a caller sets _io_thread directly)
        ext_ev = threading.Event()
        ext_t = threading.Thread(target=lambda: ext_ev.wait(1.0), daemon=True)
        ext_t.start()
        be._io_thread = ext_t
        be._io_job = ("wide", "poll")
        try:
            assert be._io_busy() is True
            assert be._socket_io_busy() is True
            assert be._io_call("main", "stream", lambda: 1) is _IO_BUSY
        finally:
            ext_ev.set()
            ext_t.join(1.0)
        be._reap_if_done()
        assert be._io_busy() is False
    finally:
        be.close()


def test_zero_alloc_strip_composition_and_reusable_composer() -> None:
    """Zero-alloc compose_strip(..., out=...) and ReusableStripComposer match byte-for-byte."""
    rng = np.random.default_rng(77)
    res_map = {
        "main": (720, 960),
        "narrow": (720, 960),
        "wide": (360, 640),
        "pillarL": (288, 384),
        "pillarR": (288, 384),
        "repeatL": (240, 320),
        "repeatR": (240, 320),
        "rear": (252, 448),
    }
    frames = {
        cid: rng.integers(1, 255, size=(h, w, 3), dtype=np.uint8)
        for cid, (h, w) in res_map.items()
    }

    ref = compose_strip(frames)
    assert ref.shape == (CANVAS_H, CANVAS_W, 3)

    # 1. Pre-allocated out= buffer produces exact byte-identical canvas
    out = np.full((CANVAS_H, CANVAS_W, 3), 99, dtype=np.uint8)
    got = compose_strip(frames, out=out)
    assert got is out
    assert np.array_equal(got, ref)

    # 2. Incremental dirty_cams only updates named sectors and clears missing dirty sectors
    frames2 = dict(frames)
    frames2["main"] = rng.integers(1, 255, size=(720, 960, 3), dtype=np.uint8)
    frames2["rear"] = None
    ref2 = compose_strip(frames2)
    got2 = compose_strip(frames2, out=out, dirty_cams=("main", "rear"))
    assert got2 is out
    assert np.array_equal(got2, ref2)

    # 3. Invalid out buffers raise ValueError
    for bad_out in (
        np.zeros((CANVAS_H, CANVAS_W - 1, 3), dtype=np.uint8),
        np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float32),
    ):
        try:
            compose_strip(frames, out=bad_out)
            raise AssertionError("expected ValueError on invalid out")
        except ValueError:
            pass
    ro = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    ro.setflags(write=False)
    for dc in (None, ()):
        try:
            compose_strip(frames, out=ro, dirty_cams=dc)
            raise AssertionError("expected ValueError on read-only out")
        except ValueError:
            pass

    # 3b. Fortran-order and strided non-contiguous out raise ValueError (never cv2.error)
    f_out = np.asfortranarray(np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8))
    strided_out = np.zeros((CANVAS_H * 2, CANVAS_W, 3), dtype=np.uint8)[::2]
    assert not f_out.flags.c_contiguous and not strided_out.flags.c_contiguous
    for bad_nc in (f_out, strided_out):
        try:
            compose_strip(frames, out=bad_nc)
            raise AssertionError("expected ValueError on non-contiguous out")
        except ValueError:
            pass

    # 3c. Bare str / bytes dirty_cams rejected with ValueError
    for bad_dc in ("main", b"main"):
        for use_out in (None, out):
            try:
                compose_strip(frames, out=use_out, dirty_cams=bad_dc)  # type: ignore[arg-type]
                raise AssertionError(f"expected ValueError for dirty_cams={bad_dc!r}")
            except ValueError:
                pass
        try:
            ReusableStripComposer().compose(frames, dirty_cams=bad_dc)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError in composer for dirty_cams={bad_dc!r}")
        except ValueError:
            pass

    # 3d. Non-dirty sector preserved + cam_main alias works + canonical_warp parity
    sentinel_out = ref.copy()
    new_main = rng.integers(1, 255, size=(720, 960, 3), dtype=np.uint8)
    f_alias = dict(frames)
    f_alias["cam_main"] = new_main
    f_alias.pop("main", None)
    f_alias["wide"] = rng.integers(1, 255, size=(360, 640, 3), dtype=np.uint8)
    compose_strip(f_alias, out=sentinel_out, dirty_cams=("cam_main",))
    wide_sec = next(s for s in SECTORS if s.cam_id == "wide")
    main_sec = next(s for s in SECTORS if s.cam_id == "main")
    assert np.array_equal(sentinel_out[:, wide_sec.x0 : wide_sec.x1], ref[:, wide_sec.x0 : wide_sec.x1])
    assert not np.array_equal(sentinel_out[:, main_sec.x0 : main_sec.x1], ref[:, main_sec.x0 : main_sec.x1])

    ref_warp = compose_strip(frames, canonical_warp=True)
    out_warp = np.full((CANVAS_H, CANVAS_W, 3), 55, dtype=np.uint8)
    got_warp = compose_strip(frames, canonical_warp=True, out=out_warp)
    assert got_warp is out_warp and np.array_equal(got_warp, ref_warp)

    # 4. ReusableStripComposer byte parity, copy isolation, and steady-state zero-alloc
    composer = ReusableStripComposer()
    c1 = composer.compose(frames)
    assert np.array_equal(c1, ref)
    c1_copy = composer.compose(frames, copy=True)
    assert c1_copy is not c1 and c1_copy.flags.owndata
    c1_copy[0, 0, 0] ^= 0xFF
    assert np.array_equal(composer.canvas, ref)
    composer.reset()
    assert int(composer.canvas.max()) == 0
    composer.compose(frames)

    # Warmup then measure steady-state tracemalloc over 20 ticks
    dirty_even = ("main", "narrow", "wide", "pillarL", "repeatL")
    dirty_odd = ("main", "narrow", "wide", "pillarR", "repeatR", "rear")
    composer.compose(frames, dirty_cams=dirty_even)
    tracemalloc.start()
    try:
        _, peak_before = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        for i in range(20):
            composer.compose(frames, dirty_cams=dirty_even if i % 2 == 0 else dirty_odd)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 65536, f"ReusableStripComposer allocated {peak_bytes} B in steady state"


def test_capture_preset_tiers_c_and_d_invariants() -> None:
    """Tier C (10Hz Hi-Res) and Tier D (20Hz Staggered) match Breakthrough specs without mutating defaults."""
    base_cfg = load_camera_config()
    base_snapshot = copy.deepcopy(base_cfg)

    # 1. Existing defaults remain 100% untouched
    by_id_base = {c["id"]: c for c in base_cfg["cameras"]}
    assert tuple(by_id_base["main"]["live_res"]) == (640, 480)
    assert float(by_id_base["main"]["requested_update_time"]) == 0.067
    assert tuple(by_id_base["narrow"]["live_res"]) == (640, 480)
    assert float(by_id_base["repeatL"]["requested_update_time"]) == -1.0

    presets = list_capture_presets()
    assert "tier_c_10hz_hires" in presets
    assert "tier_d_20hz_stagger" in presets
    assert "tier_c_10hz_hires" in CAPTURE_PRESETS
    assert "tier_d_20hz_stagger" in CAPTURE_PRESETS

    # 2. Tier C exact specs & budget
    cfg_c = apply_capture_preset(base_cfg, "tier_c_10hz_hires")
    assert base_cfg == base_snapshot, "apply_capture_preset must not mutate input config"
    by_c = {c["id"]: c for c in cfg_c["cameras"]}
    expect_res = {
        "main": (960, 720),
        "narrow": (960, 720),
        "wide": (640, 360),
        "pillarL": (384, 288),
        "pillarR": (384, 288),
        "repeatL": (320, 240),
        "repeatR": (320, 240),
        "rear": (448, 252),
    }
    expect_far = {
        "narrow": 800,
        "main": 300,
        "wide": 300,
        "pillarL": 100,
        "pillarR": 100,
        "repeatL": 100,
        "repeatR": 100,
        "rear": 100,
    }
    expect_prio = {
        "main": 0.0,
        "narrow": 0.0,
        "wide": 0.25,
        "pillarL": 0.5,
        "pillarR": 0.5,
        "repeatL": 0.75,
        "repeatR": 0.75,
        "rear": 0.75,
    }
    for cid in CAM_IDS:
        assert tuple(by_c[cid]["live_res"]) == expect_res[cid], cid
        assert int(by_c[cid]["far_m"]) == expect_far[cid], cid
        assert abs(float(by_c[cid]["requested_update_time"]) - 0.10) < 1e-9, cid
        assert abs(float(by_c[cid]["update_priority"]) - expect_prio[cid]) < 1e-9, cid
        assert int(by_c[cid].get("stagger_phase", 0)) == 0, cid
        assert abs(float(by_c[cid].get("attach_delay_s", 0.0))) < 1e-9, cid
        # Surround resolution >= 1.25x strip sector
        sw = sector_width(cid)
        assert expect_res[cid][0] >= int(round(sw * 1.25)) - 1, (cid, expect_res[cid], sw)
        assert expect_res[cid][1] >= int(round(CANVAS_H * 1.25)) - 1, (cid, expect_res[cid], CANVAS_H)

    bud_c = preset_pixel_budget(cfg_c)
    assert abs(bud_c["avg_mpx_per_s"] - 21.00) < 0.05, bud_c
    assert abs(bud_c["peak_tick_mpx"] - 2.10) < 0.05, bud_c
    assert bud_c["shmem_mb"] < 8.5, bud_c

    # 3. Tier D exact specs, staggering, & budget
    cfg_d = apply_capture_preset(base_cfg, "tier_d_20hz_stagger")
    assert base_cfg == base_snapshot
    by_d = {c["id"]: c for c in cfg_d["cameras"]}
    for cid in ("main", "narrow", "wide"):
        assert abs(float(by_d[cid]["requested_update_time"]) - 0.05) < 1e-9, cid
        assert int(by_d[cid]["stagger_phase"]) == 0, cid
        assert abs(float(by_d[cid]["attach_delay_s"])) < 1e-9, cid
    for cid in ("pillarL", "repeatL"):
        assert abs(float(by_d[cid]["requested_update_time"]) - 0.10) < 1e-9, cid
        assert int(by_d[cid]["stagger_phase"]) == 0, cid
        assert abs(float(by_d[cid]["attach_delay_s"])) < 1e-9, cid
    for cid in ("pillarR", "repeatR", "rear"):
        assert abs(float(by_d[cid]["requested_update_time"]) - 0.10) < 1e-9, cid
        assert int(by_d[cid]["stagger_phase"]) == 1, cid
        assert abs(float(by_d[cid]["attach_delay_s"]) - 0.05) < 1e-9, cid

    bud_d = preset_pixel_budget(cfg_d)
    assert abs(bud_d["avg_mpx_per_s"] - 37.13) < 0.05, bud_d
    assert abs(bud_d["peak_tick_mpx"] - 1.91) < 0.05, bud_d
    assert bud_d["peak_tick_mpx"] < 2.30, "Tier D peak tick Mpx must stay below baseline 2.30"

    # 4. Invalid preset names rejected cleanly
    for bad_name in ("", "tier_z", "  ", None, 42):
        try:
            apply_capture_preset(base_cfg, bad_name)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for preset {bad_name!r}")
        except ValueError:
            pass

    # 5. BeamNGPyBackend with Tier D preserves 960x720 on main/narrow (no 640 clamp!)
    be = _make_stub_backend(capture_preset="tier_d_20hz_stagger", long_side=640)
    try:
        hi = _make_road_frame(720, 960, 70, 70, 70, seed=5)
        frames_out: dict[str, Any] = {}
        ts_out: dict[str, float] = {}
        health_out: dict[str, Any] = {}
        uniq: list[str] = []
        be._publish_read("main", hi, 1.0, frames_out, ts_out, health_out, uniq)
        assert frames_out["main"].shape == (720, 960, 3), frames_out["main"].shape
        assert "main" in uniq

        # 6. _cam_long_side rejects bool (True/False) and <= 0 (0, -5) in BOTH spec and cached dict
        for bad_mls in (True, False, 0, -5):
            assert be._cam_long_side("main", {"max_long_side": bad_mls}) == 960
            be._cam_max_long_side["wide"] = bad_mls  # type: ignore[assignment]
            assert be._cam_long_side("wide") == 640
            assert be._cam_long_side("wide", {"max_long_side": bad_mls}) == 640
            # Verify 960x720 frame is NOT shrunk to 1x1 when max_long_side is True/0/-5
            f_bad: dict[str, Any] = {}
            be._publish_read("wide", hi, 2.0, f_bad, {}, {}, [])
            assert max(f_bad["wide"].shape[:2]) == 640, f_bad["wide"].shape

        # 7. apply_capture_preset rejects invalid max_long_side / live_res with ValueError
        for bad_mls in (True, False, 0, -5):
            bad_cfg = copy.deepcopy(base_cfg)
            bad_cfg["capture_presets"] = {
                "bad_mls": {"cameras": {"main": {"max_long_side": bad_mls}}}
            }
            try:
                apply_capture_preset(bad_cfg, "bad_mls")
                raise AssertionError(f"expected ValueError for max_long_side={bad_mls!r}")
            except ValueError:
                pass
        for bad_res in ([0, 720], [-10, 720], [True, 720], [960, False]):
            bad_cfg2 = copy.deepcopy(base_cfg)
            bad_cfg2["capture_presets"] = {
                "bad_res": {"cameras": {"main": {"live_res": bad_res}}}
            }
            try:
                apply_capture_preset(bad_cfg2, "bad_res")
                raise AssertionError(f"expected ValueError for live_res={bad_res!r}")
            except ValueError:
                pass
    finally:
        be.close()


def test_colour_to_bgr_dst_and_frame_is_unrendered_edge_cases() -> None:
    """colour_to_bgr(dst=...) matches byte-for-byte; frame_is_unrendered handles all edges."""
    rng = np.random.default_rng(99)
    rgba = rng.integers(0, 256, size=(240, 320, 4), dtype=np.uint8)
    mv = memoryview(rgba.tobytes())
    ref = colour_to_bgr(mv, (320, 240))
    assert ref is not None and ref.shape == (240, 320, 3)

    dst = np.empty((240, 320, 3), dtype=np.uint8)
    got = colour_to_bgr(mv, (320, 240), dst=dst)
    assert got is dst
    assert np.array_equal(got, ref)

    # Explicit RGBA -> BGR channel order check (R=10, G=20, B=30, A=255 -> B=30, G=20, R=10)
    solid_rgba = np.empty((8, 8, 4), dtype=np.uint8)
    solid_rgba[:, :, 0] = 10
    solid_rgba[:, :, 1] = 20
    solid_rgba[:, :, 2] = 30
    solid_rgba[:, :, 3] = 255
    solid_bgr = colour_to_bgr(solid_rgba, (8, 8))
    assert solid_bgr is not None and tuple(int(x) for x in solid_bgr[0, 0]) == (30, 20, 10)

    # 3-channel RGB array with dst
    rgb = rgba[:, :, :3].copy()
    dst2 = np.empty((240, 320, 3), dtype=np.uint8)
    got2 = colour_to_bgr(rgb, (320, 240), dst=dst2)
    assert got2 is dst2
    assert np.array_equal(got2, ref)

    # Fortran-order dst gracefully falls back to allocating C-contiguous BGR (never crashes)
    f_dst = np.asfortranarray(np.empty((240, 320, 3), dtype=np.uint8))
    got_f = colour_to_bgr(mv, (320, 240), dst=f_dst)
    assert got_f is not None and got_f is not f_dst and got_f.flags.c_contiguous
    assert np.array_equal(got_f, ref)

    # frame_signature detects content changes and is stable for identical frames
    f_a = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    f_b = f_a.copy()
    assert frame_signature(f_a) == frame_signature(f_b)
    f_b[32, 32, 1] ^= 0x55
    assert frame_signature(f_a) != frame_signature(f_b)

    # frame_is_unrendered edge cases
    assert frame_is_unrendered(None) is True
    assert frame_is_unrendered(np.zeros((0, 0, 3), dtype=np.uint8)) is True
    assert frame_is_unrendered(np.zeros((16, 16, 3), dtype=np.uint8)) is True
    one_first = np.zeros((16, 16, 3), dtype=np.uint8)
    one_first[0, 0, 0] = 1
    assert frame_is_unrendered(one_first) is False
    one_last = np.zeros((16, 16, 3), dtype=np.uint8)
    one_last[-1, -1, -1] = 1
    assert frame_is_unrendered(one_last) is False
    nan_arr = np.full((8, 8, 3), np.nan, dtype=np.float32)
    assert frame_is_unrendered(nan_arr) is True
    nan_mixed = np.zeros((8, 8, 3), dtype=np.float32)
    nan_mixed[0, 0, 0] = 1.0
    nan_mixed[1, 1, 1] = np.nan
    assert frame_is_unrendered(nan_mixed) is True
    nz_f = np.zeros((8, 8, 3), dtype=np.float32)
    nz_f[3, 3, 2] = 0.5
    assert frame_is_unrendered(nz_f) is False


def main() -> int:
    tests = [
        test_flash_oracle_small_exact_and_large_bounded,
        test_io_call_persistent_worker_zero_spawn_and_timeout,
        test_zero_alloc_strip_composition_and_reusable_composer,
        test_capture_preset_tiers_c_and_d_invariants,
        test_colour_to_bgr_dst_and_frame_is_unrendered_edge_cases,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"test_8cam_capture_20hz: {len(tests)} passed (hypothesis={HAS_HYPOTHESIS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
