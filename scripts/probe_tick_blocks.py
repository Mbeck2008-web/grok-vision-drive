#!/usr/bin/env python3
"""PROBE ONLY (branch gvd/hist-tick-probes, never merged). Split the recorder tick's ``other_s`` into measured blocks.

Question (Historian B ranking, RANKING.md #1 and #3): on IQU45 at 8 cams all-10 Hz, ``other_s`` was 37.8 ms of a
175.7 ms tick: ``signals_s`` 25.8 ms (is it a game-frame wait, msgpack decode, json.dumps or the file append?) and
~11.6 ms nobody can attribute. This script wraps the collector from the OUTSIDE (monkeypatch, no source edit) with
``perf_counter`` blocks, and reconciles them against ``TickLog``'s own windows so the residual is reported, not hidden.

What it measures (main thread only; worker-thread blocks are listed separately):
* Tick windows from TickLog hooks: poll (includes ticks.jsonl write: TickLog.start emits the previous line),
  gapA (poll->vehicle), veh, gapB (veh->submit: labels, impact, row build), submit, gapC (submit->sleep:
  signals, impacts, note_row, yield guard), sleep, top. other_s ~= gapA + gapB + gapC.
* Every function reachable from the collector's ``from python... import`` lines plus all functions of
  scripts.collect_scene_lanes and all classes of python.collect.*: exclusive (self) time per window.
* signals_s: an instrumented replica of recorder_v4.append_signal_tick (byte-identical output, selftested) split into
  read (send / socket wait+transfer / msgpack unpack, via beamngpy Connection hooks) | json.dumps | mkdir | open | write | close.
* Every beamngpy GE round trip by calling block (send, socket recv, unpack) when beamngpy is importable.
* FS primitives on the main thread (open/stat/replace/fsync/mkdir) by file class (signals.jsonl, ticks.jsonl, STOP, ...).
* gc pauses, wall vs thread-CPU per window (off-CPU = GIL wait / socket / disk), a 2 ms stack sampler for the lines of
  ``_main`` that are in no wrapped block (the residual), probe overhead calibration.

Modes
* default (no args) = STUB, safe for ``run_job.ps1 -Job scripts:probe_tick_blocks.py`` (no args allowed there, 300 s
  limit): the real collector against a fake BeamNG session, 8 stub cams at yaml live_res, depth+sem on all, rates all
  10 Hz, real clock, CPU only. On IQU45 this gives REAL Windows file-system cost for the disk blocks; GE waits are
  fake (``--fake-ge-ms``, default 0), so stub GE numbers say nothing about the game.
* ``--live``: attach to an ALREADY RUNNING BeamNG on --port and run the collector with the 7f3a58e command line
  (see --help). Never launches, kills or restarts BeamNG (tripwires below). Not for run_job.ps1 (300 s limit).

Exit codes: 0 ok, 2 selftest/consistency failure, 3 usage, 4 live refused (no BeamNG listening / wrong yaml / guard), or the
collector's own exit code in --live.
"""
from __future__ import annotations

import argparse
import builtins
import collections
import functools
import gc
import hashlib
import importlib
import inspect
import io
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PC = time.perf_counter
CAMS8 = ["narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear"]
ALL10 = ",".join(f"{c}=10" for c in CAMS8)
ALL10_YAML_SHA = "0ACE89FE300C3424BD63F38BC7E79A8AAA10CE064580FF335BFA580A2AA62680"
WINDOWS = ["poll", "gapA", "veh", "gapB", "submit", "gapC", "sleep", "top"]
HEAVY_PREFIXES = ("python.train", "python.perception", "python.viz", "python.models", "python.eval")
POOL_NAMES = {"train_gt_from_raw", "colour_to_bgr", "frame_sig", "_read_camera", "_fetch_camera"}


# ------------------------------------------------------------------ probe core
class Probe:
    def __init__(self) -> None:
        self.main_tid = threading.get_ident()
        self.active = False
        self.window = "pre"
        self.win_t0 = 0.0
        self.win_c0 = 0
        self.stack: list[list[Any]] = []
        self.tick: dict[str, Any] | None = None
        self.ticks: list[dict[str, Any]] = []
        self.n_started = 0
        self.product_lines: dict[int, dict[str, Any]] = {}
        self.samples: collections.Counter = collections.Counter()
        self.n_samples = 0
        self.pool_lock = threading.Lock()
        self.wrapped_names: list[str] = []
        self.missing: list[str] = []
        self.calls_total = 0

    # -- windows
    def set_window(self, w: str) -> None:
        now, cpu = PC(), time.thread_time_ns()
        t = self.tick
        if t is not None:
            t["win"][self.window] += now - self.win_t0
            t["cpu"][self.window] += (cpu - self.win_c0) / 1e9
        self.window, self.win_t0, self.win_c0 = w, now, cpu

    def new_tick(self) -> None:
        now, cpu = PC(), time.thread_time_ns()
        old = self.tick
        if old is not None:
            old["win"][self.window] += now - self.win_t0
            old["cpu"][self.window] += (cpu - self.win_c0) / 1e9
            old["t_end"] = now
            old["dt"] = now - old["t0"]
            self.ticks.append(old)
        self.tick = {
            "k": self.n_started, "t0": now, "win": collections.defaultdict(float), "cpu": collections.defaultdict(float),
            "blk": collections.defaultdict(float), "calls": collections.Counter(), "ge": collections.defaultdict(float),
            "ge_n": collections.Counter(), "pool": collections.defaultdict(list), "gc": 0.0, "gc_n": 0,
        }
        self.n_started += 1
        self.window, self.win_t0, self.win_c0 = "poll", now, cpu

    # -- block recording
    def rec(self, name: str, window: str, excl: float, depth: int) -> None:
        t = self.tick
        if t is None:
            return
        t["blk"][(window, name)] += excl
        t["calls"][name] += 1
        self.calls_total += 1

    def ge(self, kind: str, secs: float) -> None:
        t = self.tick
        if t is None:
            return
        caller = self.stack[-1][0] if self.stack else "(inline in _main)"
        t["ge"][(caller, kind)] += secs
        t["ge_n"][(caller, kind)] += 1

    def pool(self, name: str, secs: float) -> None:
        t = self.tick
        if t is None:
            return
        with self.pool_lock:
            t["pool"][name].append(secs)

    def enter(self, name: str) -> list[Any]:
        fr = [name, PC(), 0.0, self.window]
        self.stack.append(fr)
        return fr

    def exit(self, fr: list[Any]) -> None:
        t1 = PC()
        self.stack.pop()
        dur = t1 - fr[1]
        if self.stack:
            self.stack[-1][2] += dur
        self.rec(fr[0], fr[3], dur - fr[2], len(self.stack))


class Blk:
    """``with P.blk(name)``: an explicit block that joins the same exclusive-time stack."""

    def __init__(self, P: Probe, name: str) -> None:
        self.P, self.name, self.fr = P, name, None

    def __enter__(self) -> "Blk":
        if self.P.active and threading.get_ident() == self.P.main_tid:
            self.fr = self.P.enter(self.name)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.fr is not None:
            self.P.exit(self.fr)


def wrap(P: Probe, name: str, fn: Callable, pre: Callable | None = None, post: Callable | None = None) -> Callable:
    main = P.main_tid
    get_ident = threading.get_ident

    @functools.wraps(fn)
    def w(*a: Any, **k: Any) -> Any:
        if not P.active or get_ident() != main:
            return fn(*a, **k)
        if pre is not None:
            pre(a, k)
        fr = P.enter(name)
        try:
            res = fn(*a, **k)
        finally:
            P.exit(fr)
        if post is not None:
            post(res, a, k)
        return res

    w.__gvd_probe__ = True  # type: ignore[attr-defined]
    return w


def wrap_pool(P: Probe, name: str, fn: Callable) -> Callable:
    @functools.wraps(fn)
    def w(*a: Any, **k: Any) -> Any:
        if not P.active:
            return fn(*a, **k)
        t0 = PC()
        try:
            return fn(*a, **k)
        finally:
            P.pool(name, PC() - t0)

    w.__gvd_probe__ = True  # type: ignore[attr-defined]
    return w


def _wrappable(fn: Any) -> bool:
    return (
        isinstance(fn, types.FunctionType)
        and not getattr(fn, "__gvd_probe__", False)
        and not inspect.isgeneratorfunction(fn)
        and not inspect.iscoroutinefunction(fn)
    )


# ------------------------------------------------------------------ installing wrappers
def install_wrappers(P: Probe, collect: types.ModuleType) -> None:
    import ast

    hooks_fn = {
        "TickLog.start": (lambda a, k: P.new_tick(), lambda res, a, k: _product_line(P, res)),
        "TickLog.add": (lambda a, k: _on_add(P, a, k), None),
        "TickLog.end": (None, lambda res, a, k: P.set_window("top")),
        "RawWriteQueue.submit": (lambda a, k: P.set_window("submit"), None),
        "_read_vehicle_ctl": (lambda a, k: P.set_window("veh"), None),
    }

    def do(owner: Any, attr: str, label: str) -> None:
        fn = getattr(owner, attr, None)
        if not _wrappable(fn):
            return
        base = label.split(".")[-1]
        if base in POOL_NAMES:
            new = wrap_pool(P, base, fn)
        else:
            pre, post = hooks_fn.get(label, (None, None))
            new = wrap(P, label, fn, pre, post)
        setattr(owner, attr, new)
        P.wrapped_names.append(label)

    def do_class(mod: types.ModuleType, cname: str) -> None:
        cls = getattr(mod, cname, None)
        if not isinstance(cls, type):
            return
        for attr, val in list(vars(cls).items()):
            if attr.startswith("__") and attr != "__call__":
                continue
            if _wrappable(val):
                do(cls, attr, f"{cname}.{attr}")

    src = Path(collect.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted: dict[str, set[str]] = collections.defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("python."):
            if node.module.startswith(HEAVY_PREFIXES):
                continue
            for n in node.names:
                wanted[node.module].add(n.name)
    # whole python.collect package: classes and functions
    for p in sorted((ROOT / "python" / "collect").glob("*.py")):
        if p.stem not in ("__init__", "tech_watchdog"):
            wanted[f"python.collect.{p.stem}"]  # touch
    mods: dict[str, types.ModuleType] = {}
    for name in sorted(wanted):
        try:
            mods[name] = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            P.missing.append(f"import {name}: {type(exc).__name__}")
    for mname, mod in mods.items():
        names = set(wanted[mname])
        if mname.startswith("python.collect."):
            names |= {n for n, v in vars(mod).items() if (_wrappable(v) or isinstance(v, type)) and getattr(v, "__module__", "") == mname}
        for n in sorted(names):
            val = getattr(mod, n, None)
            if isinstance(val, type):
                do_class(mod, n)
            elif _wrappable(val):
                do(mod, n, n)
                new = getattr(mod, n)
                if getattr(collect, n, None) is val:  # module-level `from x import n` binding in the collector
                    setattr(collect, n, new)
    # the collector's own module-level functions (deny: the loop body itself)
    for n, val in list(vars(collect).items()):
        if _wrappable(val) and val.__module__ == collect.__name__ and n not in ("main", "_main"):
            do(collect, n, n)
    # classes defined in the collector or its helpers that carry per-tick methods
    for cname in ("TickLog",):
        do_class(importlib.import_module("python.collect.tick_log"), cname)
    for modname, cname in (
        ("python.data.raw_queue", "RawWriteQueue"), ("python.data.raw_frames", "CameraSchedule"),
        ("python.data.raw_frames", "TrainGtGate"),
    ):
        try:
            do_class(importlib.import_module(modname), cname)
        except Exception as exc:  # noqa: BLE001
            P.missing.append(f"{modname}.{cname}: {type(exc).__name__}")
    for modname, fname in (("python.data.raw_frames", "train_gt_from_raw"), ("python.sensors.cameras", "colour_to_bgr"),
                           ("python.data.capture_stamp", "frame_sig")):
        try:
            m = importlib.import_module(modname)
            do(m, fname, fname)
            new = getattr(m, fname)
            if getattr(collect, fname, None) is not None:
                setattr(collect, fname, new)
        except Exception as exc:  # noqa: BLE001
            P.missing.append(f"{modname}.{fname}: {type(exc).__name__}")
    for fname in ("_read_camera", "_fetch_camera"):
        do(collect, fname, fname)
    # time.sleep on the main thread marks the sleep window (the sleep itself lives in a closure we cannot wrap)
    real_sleep = time.sleep

    def sleep_hook(secs: float) -> None:
        if P.active and threading.get_ident() == P.main_tid and P.tick is not None:
            P.set_window("sleep")
            fr = P.enter("time.sleep")
            try:
                return real_sleep(secs)
            finally:
                P.exit(fr)
        return real_sleep(secs)

    time.sleep = sleep_hook  # type: ignore[assignment]
    P.real_sleep = real_sleep  # type: ignore[attr-defined]


def _product_line(P: Probe, line: Any) -> None:
    if isinstance(line, dict) and "k" in line:
        P.product_lines[int(line["k"])] = line


def _on_add(P: Probe, a: tuple, k: dict) -> None:
    part = a[1] if len(a) > 1 else k.get("part")
    nxt = {"poll_s": "gapA", "veh_s": "gapB", "submit_s": "gapC"}.get(part)
    if nxt:
        P.set_window(nxt)


# ------------------------------------------------------------------ file-system primitives (main thread only)
def _fs_label(op: str, path: Any) -> str:
    try:
        b = os.path.basename(os.fspath(path)) if not isinstance(path, int) else "fd"
    except Exception:  # noqa: BLE001
        b = "?"
    if b.endswith(".tmp"):
        b = "*.tmp"
    elif b.endswith(".png"):
        b = "*.png"
    return f"{op}:{b}"


def install_fs(P: Probe) -> None:
    def mk(op: str, mod: Any, attr: str) -> None:
        real = getattr(mod, attr)

        @functools.wraps(real)
        def w(*a: Any, **k: Any) -> Any:
            if not P.active or threading.get_ident() != P.main_tid or P.tick is None:
                return real(*a, **k)
            fr = P.enter("fs." + _fs_label(op, a[0] if a else k.get("file", k.get("path"))))
            try:
                return real(*a, **k)
            finally:
                P.exit(fr)

        setattr(mod, attr, w)

    mk("open", builtins, "open")
    mk("open", io, "open")
    for op in ("stat", "replace", "fsync", "mkdir", "rename", "unlink"):
        if hasattr(os, op):
            mk(op, os, op)


def install_gc(P: Probe) -> None:
    state = {"t": 0.0}

    def cb(phase: str, info: dict) -> None:
        if phase == "start":
            state["t"] = PC()
        elif P.tick is not None:
            d = PC() - state["t"]
            P.tick["gc"] += d
            P.tick["gc_n"] += 1

    gc.callbacks.append(cb)


def install_ge(P: Probe, conn_cls: Any, skt_cls: Any) -> None:
    def mk(cls: Any, attr: str, kind: str) -> None:
        real = getattr(cls, attr)

        @functools.wraps(real)
        def w(*a: Any, **k: Any) -> Any:
            if not P.active or threading.get_ident() != P.main_tid or P.tick is None:
                return real(*a, **k)
            t0 = PC()
            try:
                return real(*a, **k)
            finally:
                P.ge(kind, PC() - t0)

        setattr(cls, attr, w)

    mk(conn_cls, "send", "send")
    mk(conn_cls, "recv", "recv_total")
    mk(conn_cls, "_unpack_data", "unpack")
    mk(skt_cls, "recv", "skt_recv")


class Sampler(threading.Thread):
    def __init__(self, P: Probe, hz: float) -> None:
        super().__init__(daemon=True, name="probe-sampler")
        self.P, self.period, self.stop = P, 1.0 / max(1.0, hz), threading.Event()
        self.real_sleep = time.sleep

    def run(self) -> None:
        P = self.P
        while not self.stop.is_set():
            self.real_sleep(self.period)
            if not P.active or P.tick is None or P.stack:
                continue
            f = sys._current_frames().get(P.main_tid)
            if f is None:
                continue
            top = f.f_code.co_name
            g = f
            line = None
            while g is not None:
                if g.f_code.co_name == "_main" and g.f_code.co_filename.endswith("collect_scene_lanes.py"):
                    line = g.f_lineno
                    break
                g = g.f_back
            if line is not None:
                P.samples[(P.window, line, top)] += 1
                P.n_samples += 1


# ------------------------------------------------------------------ signals replica
def make_replica(P: Probe) -> Callable:
    from python.collect.recorder_v4 import signal_tick_row
    from python.collect.signal_labels import read_map_node_signals as _wrapped_read

    read_map_node_signals = getattr(_wrapped_read, "__wrapped__", _wrapped_read)  # time it as sig.read, not twice

    def append_signal_tick(path: Any, bng: Any, t: Any) -> None:
        """Same behaviour and bytes as recorder_v4.append_signal_tick @6bbddf0, with timed sub-blocks."""
        try:
            with Blk(P, "sig.read(GE request+wait+unpack)"):
                raw, err = read_map_node_signals(bng)
            with Blk(P, "sig.json_dumps"):
                text = json.dumps(signal_tick_row(t, raw, err), sort_keys=True)
        except Exception as exc:  # noqa: BLE001
            try:
                text = json.dumps({"err": f"signals tick failed: {exc}", "t": t}, sort_keys=True)
            except Exception:
                return
        try:
            dest = Path(path)
            with Blk(P, "sig.mkdir"):
                dest.parent.mkdir(parents=True, exist_ok=True)
            with Blk(P, "sig.open"):
                handle = dest.open("a", encoding="utf-8")
            try:
                with Blk(P, "sig.write"):
                    handle.write(text + "\n")
            finally:
                with Blk(P, "sig.close"):
                    handle.close()
        except Exception:
            return

    return append_signal_tick


# ------------------------------------------------------------------ fake session for the stub
def fake_payload(kb: float) -> dict[str, Any]:
    """Same shape as get_map_node_signals (node -> outgoing node -> [instances]); ~kb KB as JSON."""
    out: dict[str, Any] = {}
    i = 0
    while len(json.dumps(out)) < kb * 1024:
        out[f"Node{i}_A"] = {f"junction_{i}": [{"action": float(i % 4), "instance": f"trafficLight {i}",
                                               "pos": {"x": -897.5012207 + i, "y": -402.2258606, "z": 101.1300812},
                                               "state": "redTrafficLight" if i % 3 else "greenTrafficLight"}]}
        i += 1
    return out


def build_stub_bng(T: Any, payload: dict[str, Any], ge_ms: float) -> tuple[Any, Any, Any]:
    blob = json.dumps(payload).encode()

    class FakeSkt:
        def recv(self) -> bytes:
            if ge_ms > 0:
                time.sleep(ge_ms / 1000.0)
            return blob

    class FakeConn:
        PROTOCOL_VERSION = "fake"

        def __init__(self) -> None:
            self.skt = FakeSkt()

        def send(self, data: dict) -> Any:
            conn = self

            class R:
                def recv(self, type: str | None = None) -> dict:  # noqa: A002
                    return conn.recv(1)

            return R()

        def _unpack_data(self, data: bytes) -> dict:
            return json.loads(data)

        def recv(self, req_id: int) -> dict:
            return {"data": self._unpack_data(self.skt.recv())}

    class SigApi:
        def __init__(self) -> None:
            self.connection = FakeConn()

        def get_map_node_signals(self) -> dict:
            return self.connection.send({"type": "GetTrafficSignalMapNodes"}).recv("TrafficSignalMapNodes")["data"]

    return SigApi, FakeConn, FakeSkt


# ------------------------------------------------------------------ summaries
def stats(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan")}
    s = sorted(xs)
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]}


def ms(x: float) -> str:
    return f"{x * 1000:8.2f}"


def summarize(P: Probe, trim_s: float, warmup: int, sampler_hz: float, overhead: dict[str, float]) -> dict[str, Any]:
    ticks = [t for t in P.ticks if t["k"] >= warmup]
    kept = [t for t in ticks if t["dt"] <= trim_s]
    excl = len(ticks) - len(kept)
    out: dict[str, Any] = {"ticks_total": len(P.ticks), "ticks_used": len(kept), "ticks_excluded_over_trim": excl, "trim_s": trim_s,
                           "warmup_ticks": warmup}
    n = max(1, len(kept))
    out["dt"] = stats([t["dt"] for t in kept])
    win = {w: stats([t["win"].get(w, 0.0) for t in kept]) for w in WINDOWS}
    cpu = {w: statistics.fmean([t["cpu"].get(w, 0.0) for t in kept]) if kept else float("nan") for w in WINDOWS}
    out["windows"] = win
    out["windows_thread_cpu_mean"] = cpu
    # block table: (window, name) -> per-tick sums
    keys = sorted({k for t in kept for k in t["blk"]})
    blocks: dict[str, Any] = {}
    for key in keys:
        vals = [t["blk"].get(key, 0.0) for t in kept]
        calls = statistics.fmean([t["calls"].get(key[1], 0) for t in kept])
        s = stats(vals)
        s["calls_per_tick"] = calls
        s["ticks_with_block"] = sum(1 for v in vals if v > 0)
        s["mean_when_present"] = statistics.fmean([v for v in vals if v > 0]) if any(v > 0 for v in vals) else 0.0
        blocks[f"{key[0]}|{key[1]}"] = s
    out["blocks"] = blocks
    # residual per window = wall - sum(exclusive in window)
    res = {}
    for w in WINDOWS:
        vals = [t["win"].get(w, 0.0) - sum(v for (ww, _n), v in t["blk"].items() if ww == w) for t in kept]
        res[w] = stats(vals)
    out["residual"] = res
    other_probe = [sum(t["win"].get(w, 0.0) for w in ("gapA", "gapB", "gapC")) for t in kept]
    out["other_probe"] = stats(other_probe)
    other_res = [sum(res_i for res_i in (t["win"].get(w, 0.0) - sum(v for (ww, _n), v in t["blk"].items() if ww == w) for w in ("gapA", "gapB", "gapC"))) for t in kept]
    out["other_residual_unaccounted"] = stats(other_res)
    prod = [P.product_lines[t["k"]] for t in kept if t["k"] in P.product_lines]
    out["product_ticklog"] = {k: stats([p[k] for p in prod if isinstance(p.get(k), (int, float))]) for k in ("dt", "top_s", "poll_s", "veh_s", "submit_s", "sleep_s", "other_s")}
    # GE by caller
    ge: dict[str, Any] = {}
    gkeys = sorted({k for t in kept for k in t["ge"]})
    for key in gkeys:
        vals = [t["ge"].get(key, 0.0) for t in kept]
        cnt = statistics.fmean([t["ge_n"].get(key, 0) for t in kept])
        s = stats(vals)
        s["calls_per_tick"] = cnt
        ge[f"{key[0]}|{key[1]}"] = s
    out["ge_by_caller"] = ge
    # pool-thread blocks: per tick sum and max over cams
    pool: dict[str, Any] = {}
    for name in sorted({k for t in kept for k in t["pool"]}):
        sums = [sum(t["pool"].get(name, [])) for t in kept]
        mx = [max(t["pool"].get(name, [0.0])) for t in kept]
        pool[name] = {"sum": stats(sums), "max_per_tick": stats(mx), "calls_per_tick": statistics.fmean([len(t["pool"].get(name, [])) for t in kept])}
    out["pool_threads"] = pool
    out["gc"] = {"pause_ms_per_tick_mean": 1000 * statistics.fmean([t["gc"] for t in kept]) if kept else 0.0,
                 "collections_per_tick": statistics.fmean([t["gc_n"] for t in kept]) if kept else 0.0}
    # residual lines
    tot_resid = {w: res[w]["mean"] for w in WINDOWS}
    by_w: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for (w, line, top), c in P.samples.items():
        by_w[w][(line, top)] += c
    lines: dict[str, Any] = {}
    for w, cnt in by_w.items():
        total = sum(cnt.values())
        rows = []
        for (line, top), c in cnt.most_common(12):
            rows.append({"line": line, "innermost_fn": top, "samples": c, "share": c / total,
                         "est_ms_per_tick": 1000 * tot_resid.get(w, 0.0) * c / total})
        lines[w] = {"samples": total, "rows": rows}
    out["residual_lines"] = lines
    out["sampler"] = {"hz": sampler_hz, "samples": P.n_samples}
    out["overhead"] = overhead
    out["wrapped_count"] = len(P.wrapped_names)
    out["calls_per_tick_main_thread"] = P.calls_total / max(1, len(P.ticks))
    out["missing"] = P.missing
    return out


def print_summary(S: dict[str, Any]) -> None:
    p = print
    p(f"== probe_tick_blocks summary: ticks used {S['ticks_used']} of {S['ticks_total']} (excluded >{S['trim_s']}s: {S['ticks_excluded_over_trim']}, warmup {S['warmup_ticks']})")
    d = S["dt"]
    p(f"tick dt (perf_counter)        mean {ms(d['mean'])}  p50 {ms(d['p50'])}  p95 {ms(d['p95'])} ms  n={d['n']}")
    pl = S["product_ticklog"]
    p("product ticks.jsonl (time.monotonic, 15.6 ms steps on Windows): " + "  ".join(f"{k} {1000 * v['mean']:.1f}" for k, v in pl.items() if v["n"]))
    p("\n-- windows (mean/p50/p95 ms per tick) | thread-CPU mean | off-CPU mean | wrapped excl | RESIDUAL (inline code, unwrapped) mean/p50/p95")
    for w in WINDOWS:
        s = S["windows"][w]
        cpu = S["windows_thread_cpu_mean"][w]
        r = S["residual"][w]
        wrapped = s["mean"] - r["mean"]
        p(f"{w:7} {ms(s['mean'])} {ms(s['p50'])} {ms(s['p95'])} | cpu {ms(cpu)} | off-cpu {ms(s['mean'] - cpu)} | wrapped {ms(wrapped)} | resid {ms(r['mean'])} {ms(r['p50'])} {ms(r['p95'])}")
    o = S["other_probe"]
    u = S["other_residual_unaccounted"]
    p(f"other_s analogue (gapA+gapB+gapC): mean {ms(o['mean'])} p50 {ms(o['p50'])} p95 {ms(o['p95'])} | of which UNACCOUNTED residual mean {ms(u['mean'])} p50 {ms(u['p50'])} p95 {ms(u['p95'])}")
    p("\n-- blocks, exclusive time per tick, sorted by mean (window|name  mean p50 p95 ms; calls/tick; ticks present)")
    rows = sorted(S["blocks"].items(), key=lambda kv: -kv[1]["mean"])
    for k, s in rows[:45]:
        if s["mean"] < 2e-5 and "sig." not in k:
            continue
        p(f"{k:62} {ms(s['mean'])} {ms(s['p50'])} {ms(s['p95'])} | calls {s['calls_per_tick']:6.2f} | n_present {s['ticks_with_block']}/{s['n']} | when present {ms(s['mean_when_present'])}")
    p("\n-- signals_s split (blocks starting sig. / append_signal_tick; window gapC)")
    for k, s in sorted(S["blocks"].items()):
        if "|sig." in k or "|append_signal_tick" in k:
            p(f"{k:62} {ms(s['mean'])} {ms(s['p50'])} {ms(s['p95'])}")
    p("\n-- GE round trips by calling block (beamngpy Connection hooks): mean ms/tick, calls/tick")
    if not S["ge_by_caller"]:
        p("(none recorded: beamngpy hooks not active or no GE calls)")
    for k, s in sorted(S["ge_by_caller"].items(), key=lambda kv: -kv[1]["mean"]):
        p(f"{k:62} {ms(s['mean'])} {ms(s['p50'])} {ms(s['p95'])} | calls {s['calls_per_tick']:.2f}")
    p("\n-- worker-thread blocks (not part of the main-thread partition): per tick sum / max-over-cams")
    for k, s in S["pool_threads"].items():
        p(f"{k:26} sum {ms(s['sum']['mean'])} (p50 {ms(s['sum']['p50'])})  max {ms(s['max_per_tick']['mean'])} (p50 {ms(s['max_per_tick']['p50'])})  calls/tick {s['calls_per_tick']:.1f}")
    g = S["gc"]
    p(f"\ngc pauses: {g['pause_ms_per_tick_mean']:.3f} ms/tick, {g['collections_per_tick']:.2f} collections/tick (all threads that triggered gc)")
    p("\n-- residual lines of _main (sampler; shares are of that window's residual, biased towards moments the main thread releases the GIL)")
    for w, v in S["residual_lines"].items():
        p(f"[{w}] samples {v['samples']}")
        for r in v["rows"][:6]:
            p(f"    line {r['line']:5d} in {r['innermost_fn']:28} share {r['share']:.2f} ~{r['est_ms_per_tick']:.2f} ms/tick")
    oh = S["overhead"]
    p(f"\nprobe overhead: wrapper ~{oh.get('wrapper_ns_per_call', 0):.0f} ns/call x {S['calls_per_tick_main_thread']:.0f} wrapped main-thread calls/tick = ~{oh.get('wrapper_ns_per_call', 0) * S['calls_per_tick_main_thread'] / 1e6:.2f} ms/tick; wrapped functions {S['wrapped_count']}; not-found: {S['missing'][:6]}")


def calibrate(P: Probe) -> dict[str, float]:
    def f() -> None:
        return None

    w = wrap(P, "calib", f)
    n = 100000
    t0 = PC()
    for _ in range(n):
        f()
    base = PC() - t0
    P.active = True
    P.tick = {"win": collections.defaultdict(float), "cpu": collections.defaultdict(float), "blk": collections.defaultdict(float),
              "calls": collections.Counter(), "ge": collections.defaultdict(float), "ge_n": collections.Counter(), "pool": {}, "gc": 0.0, "gc_n": 0}
    t0 = PC()
    for _ in range(n):
        w()
    wrapped = PC() - t0
    P.active = False
    P.tick = None
    P.calls_total = 0
    return {"wrapper_ns_per_call": (wrapped - base) / n * 1e9, "bare_ns_per_call": base / n * 1e9}


def selftest_replica(P: Probe, SigApi: Any) -> None:
    import tempfile

    from python.collect.recorder_v4 import append_signal_tick as orig  # unwrapped original

    class B:
        pass

    bng = B()
    bng.traffic_signals = SigApi()
    rep = make_replica(P)
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
        orig(a, bng, 1.5)
        rep(b, bng, 1.5)
        if a.read_bytes() != b.read_bytes() or not a.read_bytes():
            print("FAIL probe selftest: replica append_signal_tick bytes differ from recorder_v4", flush=True)
            raise SystemExit(2)
    print("probe selftest: replica append_signal_tick output is byte-identical to recorder_v4", flush=True)


# ------------------------------------------------------------------ live guards
def install_live_guards() -> None:
    """Best-effort tripwires: this probe never launches, kills or closes BeamNG. A hit raises inside the collector."""
    def deny(what: str) -> Any:
        def f(*a: Any, **k: Any) -> Any:
            raise RuntimeError(f"probe_tick_blocks: refused {what} (the probe never launches or kills BeamNG)")
        return f

    real_popen = subprocess.Popen

    class GuardPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, args: Any, *a: Any, **k: Any) -> None:
            text = " ".join(map(str, args)) if isinstance(args, (list, tuple)) else str(args)
            low = text.lower()
            if any(s in low for s in ("beamng", "taskkill", "stop-process", "wmic", "pkill", "killall")):
                raise RuntimeError(f"probe_tick_blocks: refused subprocess {text[:120]!r}")
            super().__init__(args, *a, **k)

    subprocess.Popen = GuardPopen  # type: ignore[misc]
    me = os.getpid()
    real_kill = os.kill

    def guard_kill(pid: int, sig: int) -> None:
        if int(pid) != me:
            raise RuntimeError(f"probe_tick_blocks: refused os.kill({pid})")
        return real_kill(pid, sig)

    os.kill = guard_kill  # type: ignore[assignment]
    try:
        import psutil  # type: ignore

        for meth in ("kill", "terminate", "send_signal"):
            real = getattr(psutil.Process, meth)

            def mk(real: Callable = real, meth: str = meth) -> Callable:
                def g(self: Any, *a: Any, **k: Any) -> Any:
                    if self.pid != me:
                        raise RuntimeError(f"probe_tick_blocks: refused psutil {meth} on pid {self.pid}")
                    return real(self, *a, **k)
                return g

            setattr(psutil.Process, meth, mk())
    except ImportError:
        pass
    try:
        from beamngpy import BeamNGpy  # type: ignore

        BeamNGpy.close = lambda self, *a, **k: print("probe_tick_blocks: BeamNGpy.close() suppressed", flush=True)  # type: ignore[method-assign]
        if hasattr(BeamNGpy, "kill_beamng"):
            BeamNGpy.kill_beamng = deny("BeamNGpy.kill_beamng")  # type: ignore[method-assign]
    except ImportError:
        pass
    try:
        import python.collect.tech_watchdog as tw

        for n in ("kill_tech", "kill_tech_processes", "relaunch_tech", "launch_tech"):
            if hasattr(tw, n):
                setattr(tw, n, deny(n))
    except Exception:  # noqa: BLE001
        pass


def port_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


# ------------------------------------------------------------------ main
def default_out(tag: str) -> Path:
    env = os.environ.get("GVD_PROBE_OUT", "").strip()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if env:
        return Path(env) / f"{tag}_{stamp}"
    if sys.platform == "win32" and Path("E:/GVD_data").is_dir():
        return Path("E:/GVD_data/probes") / f"{tag}_{stamp}"
    return ROOT / "probe_out" / f"{tag}_{stamp}"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="attach to a RUNNING BeamNG (never launches/kills) and run the 7f3a58e scenario")
    ap.add_argument("--port", type=int, default=25252)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--minutes", type=float, default=10.0, help="live: collector --minutes (7f3a58e used 10)")
    ap.add_argument("--ticks", type=int, default=400, help="stub: stop after this many vehicle polls")
    ap.add_argument("--out", default="", help="output dir for probe_tick_blocks.json + ticks_probe.jsonl (default: E:/GVD_data/probes/... on IQU45, <repo>/probe_out/ elsewhere)")
    ap.add_argument("--run-dir", default="", help="live: collector --out dir (default <data-dir>/bench/hist_tickblocks_<stamp>)")
    ap.add_argument("--data-dir", default="E:\\GVD_data", help="live: collector --data-dir")
    ap.add_argument("--install-yaml", default="", help="live: copy this all-10 Hz yaml over THIS repo's config/cameras.yaml (sha256 must match --yaml-sha)")
    ap.add_argument("--yaml-sha", default=ALL10_YAML_SHA)
    ap.add_argument("--allow-yaml-mismatch", action="store_true")
    ap.add_argument("--collector-args", default="", help="live: replace the default 7f3a58e argv tail (space separated)")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="live: touch the collector STOP file (graceful) after this many seconds; 0 = minutes*60+300")
    ap.add_argument("--fake-ge-ms", type=float, default=0.0, help="stub only: fake game-frame wait per GE call")
    ap.add_argument("--signals-kb", type=float, default=53.6, help="stub only: fake signal payload size (real row was 53.6 KB)")
    ap.add_argument("--sample-hz", type=float, default=500.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--trim-s", type=float, default=1.0, help="exclude ticks longer than this from the means (respawn/load events); counted and reported")
    ap.add_argument("--max-wall-stub-s", type=float, default=200.0, help="stub safety: stop the stub after this many seconds (lane scripts jobs are killed at 300 s)")
    args = ap.parse_args(argv)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1") if not args.live else None
    P = Probe()
    out_dir = Path(args.out) if args.out else default_out("tickblocks_live" if args.live else "tickblocks_stub")
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    print(f"probe_tick_blocks mode={'LIVE' if args.live else 'STUB'} sha={sha} host={platform.node()} python={sys.version.split()[0]} out={out_dir}", flush=True)

    if args.live:
        if not port_listening(args.host, args.port):
            print(f"REFUSED: nothing is listening on {args.host}:{args.port}. This probe attaches to a running BeamNG and never launches one.", flush=True)
            return 4
        install_live_guards()
        cfg = ROOT / "config" / "cameras.yaml"
        if args.install_yaml:
            src = Path(args.install_yaml)
            sha_src = hashlib.sha256(src.read_bytes()).hexdigest().upper()
            if sha_src != args.yaml_sha.upper():
                print(f"REFUSED: {src} sha256 {sha_src} != expected {args.yaml_sha}", flush=True)
                return 4
            cfg.write_bytes(src.read_bytes())
            print(f"installed {src} -> {cfg} (sha256 {sha_src}); restore with: git checkout config/cameras.yaml", flush=True)
        import yaml

        cams_cfg = yaml.safe_load(cfg.read_text(encoding="utf-8")).get("cameras") or []
        rut = {str(c.get("id")): c.get("requested_update_time") for c in cams_cfg}
        if not args.allow_yaml_mismatch and not all(abs(float(rut.get(c, -9)) - 0.1) < 1e-9 for c in CAMS8):
            print(f"REFUSED: config/cameras.yaml is not the all-10 Hz bench yaml (requested_update_time {rut}). Use --install-yaml E:\\GVD_data\\bench\\cameras_all10hz.yaml", flush=True)
            return 4
        print(f"cameras.yaml sha256 {hashlib.sha256(cfg.read_bytes()).hexdigest().upper()}", flush=True)

    import scripts.collect_scene_lanes as collect

    install_wrappers(P, collect)
    install_fs(P)
    install_gc(P)
    SigApi = None
    if args.live:
        try:
            from beamngpy.connection.connection import Connection
            from beamngpy.connection.prefixed_length_socket import PrefixedLengthSocket

            install_ge(P, Connection, PrefixedLengthSocket)
            import beamngpy

            print(f"beamngpy {getattr(beamngpy, '__version__', '?')} GE hooks installed", flush=True)
        except Exception as exc:  # noqa: BLE001
            P.missing.append(f"beamngpy GE hooks: {type(exc).__name__}: {exc}")
    else:
        import scripts.test_collect_tick as T

        payload = fake_payload(args.signals_kb)
        SigApi, FakeConn, FakeSkt = build_stub_bng(T, payload, args.fake_ge_ms)
        install_ge(P, FakeConn, FakeSkt)
        print(f"stub signals payload {len(json.dumps(payload)) / 1024:.1f} KB, fake GE wait {args.fake_ge_ms} ms", flush=True)
        selftest_replica(P, SigApi)

    import python.collect.recorder_v4 as rv4

    rv4.append_signal_tick = wrap(P, "append_signal_tick", make_replica(P))
    overhead = calibrate(P)
    print(f"probe overhead calibration: {overhead['wrapper_ns_per_call']:.0f} ns per wrapped call", flush=True)
    sampler = Sampler(P, args.sample_hz)
    sampler.start()

    code = 0
    run_dir = None
    if args.live:
        run_dir = Path(args.run_dir) if args.run_dir else Path(args.data_dir) / "bench" / f"hist_tickblocks_{time.strftime('%Y%m%d_%H%M')}"
        tail = args.collector_args.split() if args.collector_args else [
            "--map", "west_coast_usa", "--ego-model", "sbr", "--no-vary-env", "--weave-guard", "--no-excursions", "--traffic", "2",
            "--minutes", f"{args.minutes:g}", "--smoke-s", "60",
            "--cam-fetch", "parallel", "--cameras", ",".join(CAMS8), "--rates", ALL10,
        ]
        cargv = tail + ["--data-dir", args.data_dir, "--out", str(run_dir), "--host", args.host, "--port", str(args.port)]
        print("collector argv:", json.dumps(cargv), flush=True)
        max_wall = args.max_wall_s or (args.minutes * 60 + 300)

        def graceful_stop() -> None:
            from python.collect.auto_mode import stop_file

            time.sleep(max_wall)  # real_sleep is the hooked one; this thread is not main so it passes through
            print(f"probe_tick_blocks: --max-wall-s {max_wall:.0f} reached; touching STOP (graceful), no kill", flush=True)
            try:
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                stop_file(run_dir).write_text("stop", encoding="utf-8")
            except OSError as exc:
                print(f"STOP write failed: {exc}", flush=True)

        threading.Thread(target=graceful_stop, daemon=True, name="probe-stop").start()
        P.active = True
        try:
            code = int(collect.main(cargv) or 0)
        finally:
            P.active = False
    else:
        import contextlib

        from gvd_test_env import collect_root
        from python.collect.auto_mode import stop_file
        from python.debug.gt_geom import RoadPoly
        import python.debug.gt_logger as gt_logger
        import python.sensors.tech as tech
        from scripts.profile_collect_tick import build_rig

        cams = build_rig(1.0, 0.0)
        import numpy as np

        for c in cams.values():
            raw = {"colour": memoryview(c._colour), "depth": memoryview(c._depth), "annotation": memoryview(c._ann)}
            c.stream_raw = (lambda raw=raw: raw)  # shared-memory slice analogue, no per-call copy
            c.gvd_transport = "shmem"
        with collect_root() as root:
            run_dir = root / "scene"
            vehicle = T._Vehicle(stop_file(run_dir), stop_after=args.ticks)
            bng = T._Bng(vehicle)
            bng.traffic_signals = SigApi()
            tech.open_tech_beamngpy = lambda *a, **k: bng
            tech.widen_socket_timeout = lambda *a, **k: None
            tech.release_tech_beamngpy = lambda *a, **k: None
            gt_logger.load_road_polys = lambda s: ([RoadPoly("r", [(0.0, 0.0), (0.0, 80.0)], 7.0)], "")
            collect._attach_cameras = lambda s, v, c: cams
            cargv = ["--minutes", "10", "--data-dir", str(root), "--out", str(run_dir), "--host", "127.0.0.1", "--port", "1",
                     "--no-excursions", "--smoke-s", "0", "--cam-fetch", "parallel", "--cameras", ",".join(CAMS8), "--rates", ALL10]

            def graceful_stop() -> None:
                time.sleep(args.max_wall_stub_s)
                try:
                    stop_file(run_dir).parent.mkdir(parents=True, exist_ok=True)
                    stop_file(run_dir).write_text("stop", encoding="utf-8")
                except OSError:
                    pass

            threading.Thread(target=graceful_stop, daemon=True, name="probe-stop").start()
            buf = io.StringIO()
            P.active = True
            try:
                with contextlib.redirect_stdout(buf):
                    code = int(collect.main(cargv) or 0)
            finally:
                P.active = False
            tail_txt = buf.getvalue().splitlines()[-6:]
            print(f"stub collector exit={code}; last lines: {tail_txt}", flush=True)
    sampler.stop.set()

    S = summarize(P, args.trim_s, args.warmup, args.sample_hz, overhead)
    S["meta"] = {"mode": "live" if args.live else "stub", "sha": sha, "host": platform.node(), "python": sys.version.split()[0],
                 "platform": platform.platform(), "collector_exit": code, "run_dir": str(run_dir), "argv": sys.argv,
                 "note": "stub GE numbers are fake; stub FS numbers are real for the machine it ran on" if not args.live else "live attach to existing BeamNG"}
    print_summary(S)
    (out_dir / "probe_tick_blocks.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out_dir / "ticks_probe.jsonl").open("w", encoding="utf-8") as fh:
        for t in P.ticks:
            fh.write(json.dumps({"k": t["k"], "dt": round(t["dt"], 6), "win": {k: round(v, 6) for k, v in t["win"].items()},
                                 "cpu": {k: round(v, 6) for k, v in t["cpu"].items()},
                                 "blk": {f"{a}|{b}": round(v, 6) for (a, b), v in t["blk"].items() if v > 5e-6},
                                 "gc_ms": round(1000 * t["gc"], 4)}) + "\n")
    print(f"wrote {out_dir / 'probe_tick_blocks.json'} and ticks_probe.jsonl", flush=True)
    print("PROBE_JSON_BEGIN", flush=True)
    compact = {k: S[k] for k in ("ticks_used", "dt", "windows", "residual", "other_probe", "other_residual_unaccounted", "product_ticklog", "meta")}
    compact["top_blocks"] = dict(sorted(S["blocks"].items(), key=lambda kv: -kv[1]["mean"])[:30])
    compact["signals"] = {k: v for k, v in S["blocks"].items() if "sig." in k or "append_signal_tick" in k}
    compact["ge_by_caller"] = S["ge_by_caller"]
    compact["pool_threads"] = S["pool_threads"]
    print(json.dumps(compact, default=str), flush=True)
    print("PROBE_JSON_END", flush=True)
    if S["ticks_used"] < 20:
        print(f"FAIL probe_tick_blocks: only {S['ticks_used']} usable ticks recorded (need >= 20)", flush=True)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
