#!/usr/bin/env python3
"""Per-camera read time (``call_s``) and capture window cover the real shared-memory read.

BeamNGpy 1.36 ``stream_raw`` returns ``ShmemHandle.read()``: a ``memoryview``
slice of the live buffer, no copy. The recorder used to time only that call
(~4 us, logged as 0.0 in every row of the 2026-12-02 baseline) and read the
pixels afterwards, in ``colour_to_bgr``, outside the window. These checks use
stubs shaped like that: a view over a buffer, with the cost of reading it
paid when the bytes are first touched.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.collect_scene_lanes as collect  # noqa: E402

TICK_S = 0.1  # the 10 Hz recorder period a per-camera read must fit in
DELAY_S = 0.020  # injected, known read cost


class _SlowShm:
    """Buffer exporter whose bytes cost ``DELAY_S`` the first time they are read (PEP 688).

    Taking a ``memoryview`` of the *array* (as ``stream_raw`` does) is free;
    reading the exporter's bytes sleeps, like paging in a busy shared buffer.
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.read_start = self.read_done = None  # perf_counter instants of the read

    def __buffer__(self, flags: int) -> memoryview:
        self.read_start = time.perf_counter()
        time.sleep(DELAY_S)
        self.read_done = time.perf_counter()  # the bytes are handed over right after this
        return memoryview(self._data)


class _ViewCam:
    """``stream_raw`` hands back a view of a shared buffer, as BeamNGpy does."""

    resolution = (640, 480)

    def __init__(self, view: object) -> None:
        self.view = view
        self.reads = 0

    def stream_raw(self) -> dict:
        self.reads += 1
        return {"colour": self.view}


def check_real_memoryview_read_is_inside_window() -> None:
    w, h = 1280, 960
    shm = bytearray(w * h * 4)
    shm[:] = b"\x20" * len(shm)
    copies = []
    for _ in range(7):
        t0 = time.perf_counter()
        bytes(memoryview(shm))
        copies.append(time.perf_counter() - t0)
    cam = _ViewCam(memoryview(shm))
    cam.resolution = (w, h)
    _, stamps, reasons = collect._poll_cameras({"main": cam})
    assert reasons == {}, reasons
    st = stamps["main"]
    # The window must contain at least the buffer copy that read the pixels.
    assert st["call_s"] >= 0.5 * min(copies), (st["call_s"], min(copies))
    assert st["call_s"] < TICK_S, st
    print(f"memoryview shm 4.9 MB: call_s {st['call_s'] * 1e3:.3f} ms (independent copy min {min(copies) * 1e3:.3f} ms)")


def check_injected_delay_is_measured() -> None:
    data = np.full((480, 640, 4), 7, np.uint8).tobytes()
    cam = _ViewCam(_SlowShm(data))
    _, stamps, reasons = collect._poll_cameras({"main": cam})
    assert reasons == {}, reasons
    st = stamps["main"]
    assert 0.75 * DELAY_S <= st["call_s"] < 3 * DELAY_S, st  # 15-60 ms for a 20 ms read
    assert st["call_s"] < TICK_S, st
    print(f"injected {DELAY_S * 1e3:.0f} ms read: call_s {st['call_s'] * 1e3:.3f} ms")


def check_stamps_are_taken_after_the_read() -> None:
    """Ordering lock: ``pc_after`` / ``cap_hi`` (#299 stamps) are taken after the bytes were read.

    A stamp taken before the copy would say "the pixels existed by then" while
    they were still being read. The slow exporter logs when it handed its bytes
    over; both stamps must be at or after that instant, and ``pc_before`` before the read began.
    """
    data = np.full((480, 640, 4), 7, np.uint8).tobytes()
    collect._CAP_PREV.clear()
    for tick in range(3):  # tick 0 = first read (cap_hi = pc_after); later ticks = changed/repeat brackets
        shm = _SlowShm(bytes([tick + 1]) + data[1:])  # a different picture each tick (byte 0 is a colour byte)
        cam = _ViewCam(shm)
        _, stamps, reasons = collect._poll_cameras({"main": cam})
        assert reasons == {}, reasons
        st = stamps["main"]
        assert shm.read_done is not None
        assert st["pc_before"] <= shm.read_start, (tick, st, shm.read_start)
        assert st["pc_after"] >= shm.read_done, (tick, "pc_after taken before the read finished", st, shm.read_done)
        assert st["cap_hi"] >= shm.read_done, (tick, "cap_hi taken before the read finished", st, shm.read_done)
        assert st["pc_after"] - st["pc_before"] >= 0.75 * DELAY_S, (tick, st)
        assert abs((st["pc_after"] - st["pc_before"]) - st["call_s"]) < 1e-5, st


def check_raw_is_a_snapshot() -> None:
    """The reading handed on (GT depth/annotation) is a copy as of the read: a later write to the shared buffer cannot change it.

    This is a snapshot, not a lock: a write DURING the copy is not prevented
    (beamngpy's shared memory has no lock), so the window is narrowed, not closed.
    """
    n = 64 * 48
    colour, depth = bytearray(b"\x10" * (n * 4)), bytearray(b"\x01" * (n * 4))

    class _Cam3(_ViewCam):
        def stream_raw(self) -> dict:
            return {"colour": memoryview(colour), "depth": memoryview(depth)}

    cam = _Cam3(None)
    cam.resolution = (64, 48)
    image, reason, raw = collect._read_camera("main", cam, {})
    assert reason == "" and image is not None, reason
    depth[:] = b"\x77" * len(depth)  # the game renders the next frame
    colour[:] = b"\x90" * len(colour)
    assert bytes(raw["depth"]) == b"\x01" * len(depth), "raw reading changed after the read returned"
    assert int(image[0, 0, 0]) == 0x10, "image changed after the read returned"
    got = collect._fetch_camera("main", _Cam3(None))
    assert "colour" not in got["raw"] and "depth" in got["raw"], sorted(got["raw"])  # no second pixel copy kept to the end of the tick


def check_non_buffers_pass_through() -> None:
    raw = {"colour": np.zeros((4, 4, 3), np.uint8), "timestamp": np.float64(2.5), "depth": None, "n": 3, "k": "x"}
    got = collect._own_buffers(raw)
    assert got["timestamp"] == 2.5 and isinstance(got["timestamp"], np.float64)
    assert got["depth"] is None and got["n"] == 3 and got["k"] == "x"
    assert got["colour"].shape == (4, 4, 3)


def _with_mode(on: bool):
    class _Ctx:
        def __enter__(self):
            self.old = collect._CAM_OWN["on"]
            collect._CAM_OWN["on"] = on

        def __exit__(self, *exc):
            collect._CAM_OWN["on"] = self.old

    return _Ctx()


def check_flag_on_labels_and_copies() -> None:
    import tempfile

    from python.data.raw_frames import RawFrameWriter

    shm = bytearray(b"\x10" * (64 * 48 * 4))
    cam = _ViewCam(memoryview(shm))
    cam.resolution = (64, 48)
    with _with_mode(True), tempfile.TemporaryDirectory() as d:
        frames, stamps, reasons = collect._poll_cameras({"main": cam})
        assert reasons == {} and stamps["main"]["cam_read_mode"] == "copy", stamps
        row = RawFrameWriter(d, []).write(frames, t=time.time(), timestamps=stamps)
        assert row["cams"]["main"]["cam_read_mode"] == "copy", row["cams"]["main"]


def check_flag_off_is_slice_only_and_labelled() -> None:
    """OFF = main's behaviour: a view, no copy. call_s is then the ~4 us slice and says so (``cam_read_mode``)."""
    import tempfile

    from python.data.raw_frames import RawFrameWriter

    w, h = 1280, 960
    shm = bytearray(b"\x20" * (w * h * 4))
    cam = _ViewCam(memoryview(shm))
    cam.resolution = (w, h)
    copies = []
    for _ in range(7):
        t0 = time.perf_counter()
        bytes(memoryview(shm))
        copies.append(time.perf_counter() - t0)
    with _with_mode(False), tempfile.TemporaryDirectory() as d:
        frames, stamps, reasons = collect._poll_cameras({"main": cam})
        assert reasons == {} and "main" in frames, reasons
        st = stamps["main"]
        assert st["cam_read_mode"] == "slice", st
        assert st["call_s"] < 0.5 * min(copies), ("slice-only call_s should be the view, not the copy", st["call_s"], min(copies))
        row = RawFrameWriter(d, []).write(frames, t=time.time(), timestamps=stamps)
        assert row["cams"]["main"]["cam_read_mode"] == "slice", row["cams"]["main"]
        # no copy was made: the reading is still the live view, and the colour key is not dropped
        image, reason, raw = collect._read_camera("main", cam, {})
        assert isinstance(raw["colour"], memoryview), type(raw["colour"])
        got = collect._fetch_camera("main", cam)
        assert "colour" in got["raw"], sorted(got["raw"])
        assert got["window"]["read_mode"] == "slice"


def check_poll_branch_is_labelled_poll() -> None:
    class _PollOnly:
        resolution = (8, 6)

        def poll(self) -> object:
            return {"colour": np.full((6, 8, 3), 40, np.uint8)}

    for on in (True, False):
        with _with_mode(on):
            _, stamps, reasons = collect._poll_cameras({"main": _PollOnly()})
            assert reasons == {} and stamps["main"]["cam_read_mode"] == "poll", stamps


def check_flag_resolution() -> None:
    f = collect.own_buffers_setting
    env = collect.OWN_BUFFERS_ENV
    assert f(None, {}) is True  # default ON
    assert f(None, {env: "off"}) is False and f(None, {env: "0"}) is False and f(None, {env: "FALSE"}) is False
    assert f(None, {env: "on"}) is True and f(None, {env: "1"}) is True
    assert f("off", {env: "on"}) is False and f("on", {env: "off"}) is True  # CLI beats env
    assert f(None, {env: "banana"}) is True  # unreadable env: default, with a warning
    ns = collect.build_parser().parse_args([])
    assert ns.cam_own_buffers is None
    assert collect.build_parser().parse_args(["--cam-own-buffers", "off"]).cam_own_buffers == "off"
    import contextlib
    import io

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            collect.build_parser().parse_args(["--cam-own-buffers", "maybe"])
    except SystemExit:
        pass
    else:
        raise AssertionError("bad --cam-own-buffers value accepted")


def main() -> None:
    check_real_memoryview_read_is_inside_window()
    check_injected_delay_is_measured()
    check_stamps_are_taken_after_the_read()
    check_raw_is_a_snapshot()
    check_non_buffers_pass_through()
    check_flag_on_labels_and_copies()
    check_flag_off_is_slice_only_and_labelled()
    check_poll_branch_is_labelled_poll()
    check_flag_resolution()
    print("test_cam_read_time OK")


if __name__ == "__main__":
    main()
