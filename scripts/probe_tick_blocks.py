#!/usr/bin/env python3
"""PROBE ONLY (branch gvd/hist-tick-probes, never merged). signals_s split + signal/camera stamp pairing + commit_s/queue depth.

Scope (after the room's re-split): the generic ``other_s`` block split belongs to Tracer's ob_* timers
(gvd/swarm2-otherprobe) and is NOT done here. This probe keeps only what spec C (signals prefetch) needs:

1. signals_s split. An instrumented replica of recorder_v4.append_signal_tick (byte-identical output, selftested) times, with
   local ``time.perf_counter()`` only: GE request send | GE wait (socket recv: the game-frame wait + 54 KB transfer) |
   decode (msgpack + beamngpy ``_string_cleanup``) | beamngpy glue | json.dumps(sort_keys) | mkdir | open | write | close | glue.
   Counts socket reads/unpacks per call (a pipelined reply for another request would show up as >1).
2. Stamp pairing. For every tick, the signals snapshot's host stamps (perf_counter at request start / send done / reply
   received, and the reply's own non-payload fields, which is where a game frame or sim time would show up) are logged next to
   each camera's capture stamp of the SAME tick (pc_before, pc_after, cap_lo, cap_hi, cap_est, cap_unc_s, cap_how,
   cap_clock, taken from the ``timestamps`` the collector passes to RawWriteQueue.submit) and ego.pc_before/pc_after/sim_t.
   Reported: signals-minus-camera deltas per camera (ms), and whether the signals bracket is after every camera's cap_hi.
   FINDING TO CHECK FROM THE LOG: a get_map_node_signals reply carries no game frame/time on beamngpy 1.36 (see ``reply_keys``);
   if so the only stamp the snapshot can have is the host bracket [request start, reply received], with the game-side sample
   time somewhere in (send done, reply received]. Spec C must pin THAT relation.
3. Writer: every commit (RawFrameWriter.write_encoded, commit thread): n, mean, p50, p95, max of commit_s, and the writer
   queue depth (RawWriteQueue.stats()) at every tick start and at every commit end, with a first-third vs last-third trend and a
   growing/flat verdict (growing = the writer is the cap).

Clocks: the tick loop's time.monotonic is NOT touched (recorder tests fake it). All timing here is local perf_counter.

Modes
* default (no args) = STUB, lane-safe for ``run_job.ps1 -Job scripts:probe_tick_blocks.py`` (no args, 300 s limit): the real
  collector against a fake BeamNG session, 8 stub cams, all-10 Hz rates, real clock, CPU only. Real Windows file-system cost for
  the disk blocks; GE is fake (``--fake-ge-ms``), so GE numbers there say nothing about the game.
* ``--live``: attach to an ALREADY RUNNING BeamNG on --port and run the 7f3a58e scenario (--profile-stages omitted: not on
  main). Never launches, kills or restarts BeamNG (tripwires). Launch it directly, not via run_job.ps1 (300 s limit).

Exit codes: 0 ok, 2 selftest/consistency failure (<20 usable ticks), 4 live refused, else the collector's own exit code.
"""
from __future__ import annotations

import argparse
import builtins
import collections
import functools
import hashlib
import importlib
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
STAMP_FIELDS = ("pc_before", "pc_after", "cap_lo", "cap_hi", "cap_est", "cap_unc_s", "cap_how", "cap_clock", "wall", "sensor_t")
SIG_BLOCKS = ["send", "ge_wait", "decode", "ge_glue", "json_dumps", "mkdir", "open", "write", "close", "glue", "total"]


# ------------------------------------------------------------------ probe core
class Probe:
    def __init__(self) -> None:
        self.main_tid = threading.get_ident()
        self.active = False
        self.tick: dict[str, Any] | None = None
        self.ticks: list[dict[str, Any]] = []
        self.n_started = 0
        self.product_lines: dict[int, dict[str, Any]] = {}
        self.in_sig: dict[str, Any] | None = None
        self.last_submit: dict[str, Any] | None = None
        self.queue: Any = None
        self.commits: list[dict[str, Any]] = []
        self.commit_lock = threading.Lock()
        self.reply_keys: collections.Counter = collections.Counter()
        self.missing: list[str] = []

    def new_tick(self) -> None:
        old = self.tick
        now = PC()
        if old is not None:
            old["dt"] = now - old["t0"]
            self.ticks.append(old)
        q = self.queue_stats()
        self.tick = {"k": self.n_started, "t0": now, "sig": None, "queue_at_start": q}
        self.n_started += 1

    def queue_stats(self) -> dict[str, Any] | None:
        q = self.queue
        if q is None:
            return None
        try:
            s = q.stats()
            out = {k: s.get(k) for k in ("queue_depth", "queue_bytes", "queue_peak", "dropped_frames", "enqueued", "written", "failed")}
            with q._lock:  # read-only peek: ready = encoded and waiting for the single commit thread, queued = waiting for an encode worker
                out["ready"] = int(q._ready_n)
                out["queued"] = int(q._queued)
            return out
        except Exception:  # noqa: BLE001
            return None


def patch(owner: Any, attr: str, make: Callable[[Callable], Callable]) -> bool:
    fn = getattr(owner, attr, None)
    if fn is None:
        return False
    setattr(owner, attr, functools.wraps(fn)(make(fn)))
    return True


def install_hooks(P: Probe, collect: types.ModuleType) -> None:
    """Tick boundary, submit stamps, writer commits and queue handle. No product behaviour changes."""
    from python.collect.tick_log import TickLog
    from python.data.raw_frames import RawFrameWriter
    from python.data.raw_queue import RawWriteQueue

    def mk_start(fn: Callable) -> Callable:
        def w(self: Any, *a: Any, **k: Any) -> Any:
            if P.active and threading.get_ident() == P.main_tid:
                P.new_tick()
            res = fn(self, *a, **k)
            if P.active and isinstance(res, dict) and "k" in res:
                P.product_lines[int(res["k"])] = res
            return res
        return w

    patch(TickLog, "start", mk_start)

    def mk_submit(fn: Callable) -> Callable:
        def w(self: Any, frames: Any, **kw: Any) -> Any:
            if P.active and threading.get_ident() == P.main_tid and P.tick is not None:
                ts = kw.get("timestamps") or {}
                cams: dict[str, dict[str, Any]] = {}
                for cid, st in dict(ts).items():
                    if isinstance(st, dict):
                        cams[str(cid)] = {f: st.get(f) for f in STAMP_FIELDS if f in st}
                    elif isinstance(st, (int, float)):
                        cams[str(cid)] = {"wall": float(st)}
                ego = {f: (kw.get("ego") or {}).get(f) for f in ("pc_before", "pc_after", "sim_t", "t") if isinstance(kw.get("ego"), dict)}
                P.last_submit = {"k": P.tick["k"], "cams": cams, "ego": ego, "frames": sorted(str(c) for c in dict(frames or {}))}
            return fn(self, frames, **kw)
        return w

    patch(RawWriteQueue, "submit", mk_submit)

    def mk_init(fn: Callable) -> Callable:
        def w(self: Any, *a: Any, **k: Any) -> Any:
            fn(self, *a, **k)
            P.queue = self
        return w

    patch(RawWriteQueue, "__init__", mk_init)

    def mk_commit(fn: Callable) -> Callable:
        def w(self: Any, encoded: Any, *a: Any, **k: Any) -> Any:
            t0 = PC()
            try:
                return fn(self, encoded, *a, **k)
            finally:
                t1 = PC()
                if P.active:
                    qs = P.queue_stats() or {}
                    rec = {"t": t1, "commit_s": t1 - t0, "planes": len(encoded or []),
                           "bytes": sum(len(p[1]) for p in (encoded or [])), "queue_depth": qs.get("queue_depth"),
                           "queue_bytes": qs.get("queue_bytes"), "ready": qs.get("ready"), "queued": qs.get("queued")}
                    with P.commit_lock:
                        P.commits.append(rec)
        return w

    patch(RawFrameWriter, "write_encoded", mk_commit)


def install_ge(P: Probe, conn_cls: Any, skt_cls: Any) -> None:
    """beamngpy (or the stub's fakes): time the pieces of a request that happens INSIDE the signals replica only."""
    def mk(kind: str, post: Callable | None = None) -> Callable[[Callable], Callable]:
        def make(real: Callable) -> Callable:
            def w(*a: Any, **k: Any) -> Any:
                rec = P.in_sig
                if rec is None or threading.get_ident() != P.main_tid:
                    return real(*a, **k)
                t0 = PC()
                try:
                    res = real(*a, **k)
                finally:
                    t1 = PC()
                    rec[kind] = rec.get(kind, 0.0) + (t1 - t0)
                    rec[kind + "_n"] = rec.get(kind + "_n", 0) + 1
                    rec.setdefault(kind + "_t0", t0)
                    rec[kind + "_t1"] = t1
                if post is not None:
                    post(res, rec)
                return res
            return w
        return make

    def note_reply(res: Any, rec: dict[str, Any]) -> None:
        if isinstance(res, dict):
            extra = {k: v for k, v in res.items() if k not in ("data", "_id", "type") and isinstance(v, (int, float, str, bool))}
            keys = tuple(sorted(res.keys()))
            P.reply_keys[keys] += 1
            if extra:
                rec.setdefault("reply_extra", {}).update(extra)

    patch(conn_cls, "send", mk("send"))
    patch(conn_cls, "recv", mk("recv_total"))
    patch(conn_cls, "_unpack_data", mk("unpack", note_reply))
    patch(skt_cls, "recv", mk("skt_recv"))


# ------------------------------------------------------------------ signals replica
def make_replica(P: Probe) -> Callable:
    from python.collect.recorder_v4 import signal_tick_row
    from python.collect.signal_labels import read_map_node_signals

    def append_signal_tick(path: Any, bng: Any, t: Any) -> None:
        """Same behaviour and bytes as recorder_v4.append_signal_tick @6bbddf0, with perf_counter-timed sub-blocks."""
        rec: dict[str, Any] = {"t_row": t}
        on = P.active and threading.get_ident() == P.main_tid and P.tick is not None
        rec["pc0"] = PC()
        try:
            if on:
                P.in_sig = rec
            r0 = PC()
            try:
                raw, err = read_map_node_signals(bng)
            finally:
                P.in_sig = None
            rec["read_s"] = PC() - r0
            d0 = PC()
            text = json.dumps(signal_tick_row(t, raw, err), sort_keys=True)
            rec["json_dumps"] = PC() - d0
            rec["err"] = err
            rec["row_bytes"] = len(text)
        except Exception as exc:  # noqa: BLE001
            P.in_sig = None
            try:
                text = json.dumps({"err": f"signals tick failed: {exc}", "t": t}, sort_keys=True)
            except Exception:
                return
        try:
            dest = Path(path)
            m0 = PC()
            dest.parent.mkdir(parents=True, exist_ok=True)
            rec["mkdir"] = PC() - m0
            o0 = PC()
            handle = dest.open("a", encoding="utf-8")
            rec["open"] = PC() - o0
            try:
                w0 = PC()
                handle.write(text + "\n")
                rec["write"] = PC() - w0
            finally:
                c0 = PC()
                handle.close()
                rec["close"] = PC() - c0
        except Exception:
            pass
        rec["pc1"] = PC()
        if on:
            _finish_sig(P, rec)

    return append_signal_tick


def _finish_sig(P: Probe, rec: dict[str, Any]) -> None:
    tick = P.tick
    assert tick is not None
    total = rec["pc1"] - rec["pc0"]
    ge_wait = rec.get("skt_recv", 0.0)
    send = rec.get("send", 0.0)
    decode = rec.get("unpack", 0.0)
    ge_glue = max(0.0, rec.get("read_s", 0.0) - send - ge_wait - decode)
    parts = {"send": send, "ge_wait": ge_wait, "decode": decode, "ge_glue": ge_glue, "json_dumps": rec.get("json_dumps", 0.0),
             "mkdir": rec.get("mkdir", 0.0), "open": rec.get("open", 0.0), "write": rec.get("write", 0.0), "close": rec.get("close", 0.0)}
    parts["glue"] = max(0.0, total - sum(parts.values()))
    parts["total"] = total
    sig: dict[str, Any] = {"blocks": parts, "row_bytes": rec.get("row_bytes"), "err": rec.get("err"),
                           "socket_reads": rec.get("skt_recv_n", 0), "unpacks": rec.get("unpack_n", 0), "sends": rec.get("send_n", 0),
                           "pc_request": rec["pc0"], "pc_send_done": rec.get("send_t1"), "pc_reply": rec.get("read_s", 0.0) + rec["pc0"],
                           "pc_skt_recv_t0": rec.get("skt_recv_t0"), "pc_skt_recv_t1": rec.get("skt_recv_t1"), "reply_extra": rec.get("reply_extra"),
                           "tick_t0": tick["t0"]}
    sub = P.last_submit
    if sub is not None and sub["k"] == tick["k"]:
        sig["cams"] = sub["cams"]
        sig["ego"] = sub["ego"]
        sig["submitted_planes"] = sub["frames"]
    tick["sig"] = sig


# ------------------------------------------------------------------ summaries
def stats(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    s = sorted(xs)
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * (len(s) - 1)))], "max": s[-1]}


def trend(ts: list[float], vs: list[float]) -> dict[str, Any]:
    """Growing vs flat: least-squares slope and the first-third vs last-third mean. Growing = last third higher by >2 items and 25%."""
    n = len(vs)
    if n < 9:
        return {"n": n, "verdict": "too few samples"}
    third = n // 3
    first, last = statistics.fmean(vs[:third]), statistics.fmean(vs[-third:])
    mt, mv = statistics.fmean(ts), statistics.fmean(vs)
    den = sum((t - mt) ** 2 for t in ts) or 1e-12
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den
    growing = (last - first) > max(2.0, 0.25 * max(vs)) and slope > 0
    span = ts[-1] - ts[0]
    verdict = "GROWING" if growing else "flat/bounded"
    if span < 60.0:
        verdict += f" [span {span:.0f} s < 60 s: indicative only]"
    return {"n": n, "span_s": span, "first_third_mean": first, "last_third_mean": last, "slope_per_min": slope * 60.0, "max": max(vs), "verdict": verdict}


def ms(x: float | None) -> str:
    return "     n/a" if x is None else f"{x * 1000:8.2f}"


def summarize(P: Probe, trim_s: float, warmup: int) -> dict[str, Any]:
    ticks = [t for t in P.ticks if t["k"] >= warmup]
    kept = [t for t in ticks if t["dt"] <= trim_s]
    S: dict[str, Any] = {"ticks_total": len(P.ticks), "ticks_used": len(kept), "ticks_excluded_over_trim": len(ticks) - len(kept),
                         "trim_s": trim_s, "warmup_ticks": warmup, "dt": stats([t["dt"] for t in kept])}
    sigs = [t["sig"] for t in kept if t["sig"]]
    S["signals_ticks"] = len(sigs)
    S["signals_blocks"] = {b: stats([s["blocks"][b] for s in sigs]) for b in SIG_BLOCKS}
    S["signals_counts"] = {"socket_reads_per_call": stats([float(s["socket_reads"]) for s in sigs]),
                           "unpacks_per_call": stats([float(s["unpacks"]) for s in sigs]),
                           "row_bytes": stats([float(s["row_bytes"] or 0) for s in sigs]),
                           "errors": sum(1 for s in sigs if s.get("err"))}
    S["reply_keys"] = {",".join(k): v for k, v in P.reply_keys.items()}
    S["reply_extra_seen"] = sorted({k for s in sigs for k in (s.get("reply_extra") or {})})
    prod = [P.product_lines[t["k"]] for t in kept if t["k"] in P.product_lines]
    S["product_ticklog"] = {k: stats([p[k] for p in prod if isinstance(p.get(k), (int, float))]) for k in ("dt", "poll_s", "veh_s", "submit_s", "sleep_s", "other_s", "signals_s")}
    # stamp pairing: ms of signals minus camera stamps, same tick, same perf_counter clock
    pair: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    clocks: collections.Counter = collections.Counter()
    hows: collections.Counter = collections.Counter()
    cam_ticks = 0
    after_all = 0
    repeats = 0
    for s in sigs:
        cams = s.get("cams")
        if not cams:
            continue
        cam_ticks += 1
        mid = 0.5 * (s["pc_request"] + s["pc_reply"])
        every_after = True
        for cid, st in cams.items():
            if cid.endswith(("_depth", "_sem")):  # train planes share their camera's stamp
                continue
            clocks[str(st.get("cap_clock"))] += 1
            hows[str(st.get("cap_how"))] += 1
            if st.get("cap_how") == "repeat":  # a repeat keeps an old bracket: not this tick's frame, excluded from the deltas
                repeats += 1
                continue
            if isinstance(st.get("cap_est"), (int, float)) and str(st.get("cap_clock")) == "perf":
                pair[cid]["sig_request_minus_cap_est"].append(s["pc_request"] - st["cap_est"])
                pair[cid]["sig_mid_minus_cap_est"].append(mid - st["cap_est"])
                pair[cid]["sig_reply_minus_cap_hi"].append(s["pc_reply"] - st["cap_hi"])
                pair[cid]["cap_unc_s"].append(st.get("cap_unc_s") or 0.0)
                if s["pc_request"] < st["cap_hi"]:
                    every_after = False
            if isinstance(st.get("pc_after"), (int, float)):
                pair[cid]["sig_request_minus_cam_pc_after"].append(s["pc_request"] - st["pc_after"])
        after_all += 1 if every_after else 0
        ego = s.get("ego") or {}
        if isinstance(ego.get("pc_after"), (int, float)):
            pair["ego"]["sig_request_minus_ego_pc_after"].append(s["pc_request"] - ego["pc_after"])
            pair["ego"]["ego_pc_after_minus_before"].append(ego["pc_after"] - (ego.get("pc_before") or ego["pc_after"]))
    S["stamps"] = {"ticks_with_cam_stamps": cam_ticks, "ticks_signals_request_after_every_cap_hi": after_all, "cap_clock_counts": dict(clocks),
                   "cap_how_counts": dict(hows), "repeat_stamps_excluded_from_deltas": repeats,
                   "by_cam": {cid: {k: stats(v) for k, v in d.items()} for cid, d in sorted(pair.items())},
                   "ego_sim_t_present_ticks": sum(1 for s in sigs if isinstance((s.get("ego") or {}).get("sim_t"), (int, float)))}
    # writer: every commit, queue depth
    commits = [c for c in P.commits]
    t_start = P.ticks[0]["t0"] if P.ticks else 0.0
    cs = [c["commit_s"] for c in commits]
    S["commits"] = {"n_all_commits": len(commits), "commit_s": stats(cs), "planes_per_commit": stats([float(c["planes"]) for c in commits]),
                    "MB_per_commit": statistics.fmean([c["bytes"] for c in commits]) / 1e6 if commits else 0.0,
                    "sustained_ticks_per_s_if_back_to_back": (1.0 / statistics.fmean(cs)) if cs else 0.0}
    qd: dict[str, Any] = {}
    for key, ck, tk in (("depth", "queue_depth", "queue_depth"), ("ready", "ready", "ready"), ("queued", "queued", "queued")):
        at_c = [(c["t"] - t_start, float(c[ck])) for c in commits if c.get(ck) is not None]
        at_t = [(t["t0"] - t_start, float(t["queue_at_start"][tk])) for t in P.ticks if t.get("queue_at_start") and t["queue_at_start"].get(tk) is not None]
        qd[key] = {"at_commit_end": {"stats": stats([d for _t, d in at_c]), "trend": trend([t for t, _d in at_c], [d for _t, d in at_c])},
                   "at_tick_start": {"stats": stats([d for _t, d in at_t]), "trend": trend([t for t, _d in at_t], [d for _t, d in at_t])}}
    S["queue"] = qd
    last_q = P.queue_stats()
    S["queue_final"] = last_q
    S["commit_s_per_commit_trend"] = trend([c["t"] - t_start for c in commits], [c["commit_s"] * 1000 for c in commits]) if commits else {}
    S["missing"] = P.missing
    return S


def print_summary(S: dict[str, Any]) -> None:
    p = print
    d = S["dt"]
    p(f"== probe_tick_blocks summary: ticks used {S['ticks_used']} of {S['ticks_total']} (excluded >{S['trim_s']}s: {S['ticks_excluded_over_trim']}, warmup {S['warmup_ticks']}); signals calls timed {S['signals_ticks']}")
    p(f"tick dt (perf_counter)   mean {ms(d['mean'])}  p50 {ms(d['p50'])}  p95 {ms(d['p95'])} ms  n={d['n']}")
    pl = S["product_ticklog"]
    p("product ticks.jsonl (time.monotonic, untouched; 15.6 ms steps on Windows): " + "  ".join(f"{k} {1000 * v['mean']:.1f}" for k, v in pl.items() if v["n"]))
    p("\n-- signals_s split, per call (ms): mean / p50 / p95 | share of total")
    tot = S["signals_blocks"]["total"]["mean"] or 1e-12
    for b in SIG_BLOCKS:
        s = S["signals_blocks"][b]
        note = {"send": "GE request: pack + socket send", "ge_wait": "GE wait: socket recv (game-frame wait + transfer)", "decode": "msgpack unpack + _string_cleanup",
                "ge_glue": "beamngpy Connection/Response glue", "json_dumps": "json.dumps(sort_keys=True)", "mkdir": "parent.mkdir(exist_ok)", "open": "open('a')",
                "write": "text write (buffered)", "close": "close (flush to OS)", "glue": "everything else in the replica", "total": "append_signal_tick total"}[b]
        p(f"{b:11} {ms(s['mean'])} {ms(s['p50'])} {ms(s['p95'])} | {100 * s['mean'] / tot:5.1f}%  {note}")
    c = S["signals_counts"]
    p(f"socket reads/call mean {c['socket_reads_per_call']['mean']:.2f} (max {c['socket_reads_per_call']['max']:.0f}); unpacks/call mean {c['unpacks_per_call']['mean']:.2f}; row {c['row_bytes']['mean'] / 1024:.1f} KB; errors {c['errors']}")
    p(f"reply message keys seen: {S['reply_keys'] or 'none (no GE hooks?)'}; non-payload reply scalars (game frame/time would appear here): {S['reply_extra_seen'] or 'NONE'}")
    st = S["stamps"]
    p(f"\n-- stamp pairing (same tick, host perf_counter clock): ticks with cam stamps {st['ticks_with_cam_stamps']}; signals request after EVERY cam cap_hi in {st['ticks_signals_request_after_every_cap_hi']}")
    p(f"cap_clock {st['cap_clock_counts']}  cap_how {st['cap_how_counts']} (repeats excluded from deltas: {st['repeat_stamps_excluded_from_deltas']}; sim_state clock stamps cannot be subtracted from the host bracket: they are only counted)  ego.sim_t present on {st['ego_sim_t_present_ticks']} ticks")
    for cid, dd in st["by_cam"].items():
        for k, s in dd.items():
            if k in ("cap_unc_s",):
                p(f"  {cid:9} {k:34} mean {1000 * s['mean']:8.2f} ms (declared half-width) n={s['n']}")
            else:
                p(f"  {cid:9} {k:34} mean {ms(s['mean'])} p50 {ms(s['p50'])} p95 {ms(s['p95'])} ms  n={s['n']}")
    cm = S["commits"]
    cs = cm["commit_s"]
    p(f"\n-- writer commits (EVERY commit, commit thread): n={cm['n_all_commits']}  commit_s mean {ms(cs['mean'])}  p50 {ms(cs['p50'])}  p95 {ms(cs['p95'])}  max {ms(cs['max'])} ms; {cm['planes_per_commit']['mean']:.1f} planes, {cm['MB_per_commit']:.2f} MB per commit; back-to-back ceiling {cm['sustained_ticks_per_s_if_back_to_back']:.2f} ticks/s")
    what = {"depth": "total in flight", "ready": "ENCODED, waiting for the commit thread (growing = writer is the cap)",
            "queued": "waiting for an encode worker (growing = encode is the cap)"}
    for key in ("depth", "ready", "queued"):
        for when in ("at_commit_end", "at_tick_start"):
            q = S["queue"][key][when]
            t = q["trend"]
            if t.get("verdict") == "too few samples":
                p(f"queue {key} {when} ({what[key]}): too few samples")
                continue
            p(f"queue {key:6} {when:14} ({what[key]}): mean {q['stats']['mean']:.2f} p95 {q['stats']['p95']:.0f} max {q['stats']['max']:.0f}; thirds {t['first_third_mean']:.2f} -> {t['last_third_mean']:.2f}; slope {t['slope_per_min']:+.2f}/min => {t['verdict']}")
    p(f"queue final: {S['queue_final']}")


def selftest_replica(P: Probe, SigApi: Any) -> None:
    import tempfile

    from python.collect.recorder_v4 import append_signal_tick as orig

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
            return {"type": "TrafficSignalMapNodes", "data": json.loads(data), "_id": 1}

        def recv(self, req_id: int) -> dict:
            msg = self._unpack_data(self.skt.recv())
            return {"data": msg["data"]}

    class SigApi:
        def __init__(self) -> None:
            self.connection = FakeConn()

        def get_map_node_signals(self) -> dict:
            return self.connection.send({"type": "GetTrafficSignalMapNodes"}).recv("TrafficSignalMapNodes")["data"]

    return SigApi, FakeConn, FakeSkt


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


# ------------------------------------------------------------------ main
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
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--trim-s", type=float, default=1.0, help="exclude ticks longer than this from the means (respawn/load events); counted and reported")
    ap.add_argument("--max-wall-stub-s", type=float, default=200.0, help="stub safety: stop the stub after this many seconds (lane scripts jobs are killed at 300 s)")
    args = ap.parse_args(argv)

    if not args.live:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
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

    install_hooks(P, collect)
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

    rv4.append_signal_tick = make_replica(P)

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

            time.sleep(max_wall)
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
        for c in cams.values():
            # changing pixels each read, so capture_stamp sees a fresh frame (cap_how != "repeat"), as live does
            buf = bytearray(c._colour)
            raw = {"colour": memoryview(buf), "depth": memoryview(c._depth), "annotation": memoryview(c._ann)}
            ctr = [0]

            def stream_raw(raw: dict = raw, buf: bytearray = buf, ctr: list = ctr) -> dict:
                ctr[0] += 1
                buf[0], buf[1] = ctr[0] & 255, (ctr[0] >> 8) & 255
                return raw

            c.stream_raw = stream_raw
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
            print(f"stub collector exit={code}; last line: {buf.getvalue().splitlines()[-1][:200] if buf.getvalue() else ''}", flush=True)

    S = summarize(P, args.trim_s, args.warmup)
    S["meta"] = {"mode": "live" if args.live else "stub", "sha": sha, "host": platform.node(), "python": sys.version.split()[0],
                 "platform": platform.platform(), "collector_exit": code, "run_dir": str(run_dir), "argv": sys.argv,
                 "note": "stub GE numbers are fake; stub FS numbers are real for the machine it ran on; box numbers are smoke only" if not args.live else "live attach to existing BeamNG"}
    print_summary(S)
    (out_dir / "probe_tick_blocks.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out_dir / "ticks_probe.jsonl").open("w", encoding="utf-8") as fh:
        for t in P.ticks:
            fh.write(json.dumps({"k": t["k"], "dt": round(t["dt"], 6), "queue_at_start": t.get("queue_at_start"), "sig": t.get("sig")}, default=str) + "\n")
    with (out_dir / "commits_probe.jsonl").open("w", encoding="utf-8") as fh:
        for c in P.commits:
            fh.write(json.dumps(c) + "\n")
    print(f"wrote {out_dir / 'probe_tick_blocks.json'}, ticks_probe.jsonl (per tick: signals split + stamps) and commits_probe.jsonl (every commit)", flush=True)
    print("PROBE_JSON_BEGIN", flush=True)
    print(json.dumps({k: S[k] for k in ("ticks_used", "dt", "signals_blocks", "signals_counts", "reply_keys", "reply_extra_seen", "product_ticklog", "stamps",
                                         "commits", "queue", "queue_final", "meta")}, default=str), flush=True)
    print("PROBE_JSON_END", flush=True)
    if S["ticks_used"] < 20 or S["signals_ticks"] < 10:
        print(f"FAIL probe_tick_blocks: usable ticks {S['ticks_used']}, signals calls {S['signals_ticks']} (need >= 20 / 10)", flush=True)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
