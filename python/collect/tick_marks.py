"""PROBE-ONLY (branch gvd/swarm2-otherprobe, never merged): per-tick sub-block timers for ``other_s``.

``other_s`` in ``ticks.jsonl`` is ``dt - (top_s + poll_s + veh_s + submit_s + sleep_s)``: everything
the loop does between the timed stages. This module splits it. ``mark(name)`` adds the time since the
previous mark (or since ``skip()``/``begin()``) to block ``name``, so a block is "the code that ran
since the last mark". ``skip()`` restarts the clock at the end of a timed stage so that stage is not
counted twice. Blocks therefore sum to ``other_s`` except for the probe's own overhead, which the
emitter reports as ``ob_resid_s``.

Also records, per tick: GC pause time (``gc.callbacks``; any thread and loop thread only), the loop
thread's CPU time over the marked spans (``ob_cpu_s``; wall minus cpu is wait: GIL, I/O, game), and
optionally the oversleep of a 1 ms watchdog thread (``ob_gil_*``, env GVD_OTHERPROBE_GIL=1), a GIL
contention gauge. Nothing here changes what the loop records or sends.

Fields written by ``fields()`` (all seconds unless noted):
  ob_<block>_s   per block; ``ob_sum_s`` their sum; ``ob_cpu_s`` loop-thread CPU in the marked spans
  ob_gc_s / ob_gc_loop_s / ob_gc_n / ob_gc_g2   GC (overlaps the blocks, not additive)
  ob_gil_mean_s / ob_gil_max_s / ob_gil_n        watchdog lateness (only with the GIL gauge)
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any


class TickMarks:
    def __init__(self) -> None:
        self.on = False
        self._acc: dict[str, float] = {}
        self._last = 0.0
        self._cpu_last = 0.0
        self._cpu = 0.0
        self._loop_ident = threading.get_ident()
        self._gc_t0 = 0.0
        self._gc_all = 0.0
        self._gc_loop = 0.0
        self._gc_n = 0
        self._gc_g2 = 0
        self._gil: list[float] = []
        self._gil_thread: threading.Thread | None = None
        self._gil_stop = False

    # -- lifecycle -----------------------------------------------------------------
    def enable(self, gil_gauge: bool = False) -> None:
        if self.on:
            return
        self.on = True
        self._loop_ident = threading.get_ident()
        gc.callbacks.append(self._gc_cb)
        if gil_gauge:
            self._gil_thread = threading.Thread(target=self._gil_loop, name="otherprobe-gil", daemon=True)
            self._gil_thread.start()

    def _gc_cb(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
            return
        dt = time.perf_counter() - self._gc_t0
        self._gc_all += dt
        self._gc_n += 1
        if info.get("generation") == 2:
            self._gc_g2 += 1
        if threading.get_ident() == self._loop_ident:
            self._gc_loop += dt

    def _gil_loop(self) -> None:
        while not self._gil_stop:
            t0 = time.perf_counter()
            time.sleep(0.001)
            self._gil.append(time.perf_counter() - t0 - 0.001)

    # -- per tick ------------------------------------------------------------------
    def begin(self, t: float) -> None:
        if not self.on:
            return
        self._acc = {}
        self._cpu = 0.0
        self._gc_all = self._gc_loop = 0.0
        self._gc_n = self._gc_g2 = 0
        self._gil = []
        self._last = float(t)
        self._cpu_last = time.thread_time()

    def skip(self) -> None:
        if self.on:
            self._last = time.perf_counter()
            self._cpu_last = time.thread_time()

    def mark(self, name: str) -> None:
        if not self.on:
            return
        t = time.perf_counter()
        c = time.thread_time()
        self._acc[name] = self._acc.get(name, 0.0) + (t - self._last)
        self._cpu += c - self._cpu_last
        self._last = t
        self._cpu_last = c

    def fields(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        total = 0.0
        for name, value in self._acc.items():
            out[f"ob_{name}_s"] = round(value, 6)
            total += value
        out["ob_sum_s"] = round(total, 6)
        out["ob_cpu_s"] = round(self._cpu, 6)
        out["ob_gc_s"] = round(self._gc_all, 6)
        out["ob_gc_loop_s"] = round(self._gc_loop, 6)
        out["ob_gc_n"] = self._gc_n
        out["ob_gc_g2"] = self._gc_g2
        if self._gil_thread is not None:
            lag = self._gil
            out["ob_gil_n"] = len(lag)
            out["ob_gil_mean_s"] = round(sum(lag) / len(lag), 6) if lag else 0.0
            out["ob_gil_max_s"] = round(max(lag), 6) if lag else 0.0
        return out
