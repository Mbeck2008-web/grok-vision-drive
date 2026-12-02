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

    def __buffer__(self, flags: int) -> memoryview:
        time.sleep(DELAY_S)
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


def check_pixels_are_the_pixels_read_in_the_window() -> None:
    """The frame returned is a copy taken inside the window: a later write to the shared buffer cannot change it."""
    shm = bytearray(b"\x10" * (64 * 48 * 4))
    cam = _ViewCam(memoryview(shm))
    cam.resolution = (64, 48)
    frames, _, reasons = collect._poll_cameras({"main": cam})
    assert reasons == {}, reasons
    first = frames["main"].copy()
    shm[:] = b"\x90" * len(shm)  # the game renders the next frame
    assert np.array_equal(frames["main"], first)
    assert int(frames["main"][0, 0, 0]) == 0x10


def check_non_buffers_pass_through() -> None:
    raw = {"colour": np.zeros((4, 4, 3), np.uint8), "timestamp": np.float64(2.5), "depth": None, "n": 3, "k": "x"}
    got = collect._own_buffers(raw)
    assert got["timestamp"] == 2.5 and isinstance(got["timestamp"], np.float64)
    assert got["depth"] is None and got["n"] == 3 and got["k"] == "x"
    assert got["colour"].shape == (4, 4, 3)


def main() -> None:
    check_real_memoryview_read_is_inside_window()
    check_injected_delay_is_measured()
    check_pixels_are_the_pixels_read_in_the_window()
    check_non_buffers_pass_through()
    print("test_cam_read_time OK")


if __name__ == "__main__":
    main()
