#!/usr/bin/env python3
"""PROBE ONLY (branch gvd/hist-tick-probes, never merged). Writer commit benchmark for the 8-cam recorder.

Question (Historian B ranking #2): IQU45 ``commit_s`` ~122 ms per 8-cam tick makes the ONE commit thread a ~8.2 ticks/s
ceiling (below the 10 Hz tick). Where do those ms go (plane files: exists/mkdir/create/write/close/verify-read/replace;
or the state.jsonl append), and what would 4 plane writers buy?

It uses the product writer UNCHANGED: ``RawFrameWriter.write_encoded`` (+ ``RawWriteQueue`` for the end-to-end phases)
on synthetic 8-cam ticks (PNG-level-1 planes at the yaml live_res: 8 colour + depth/sem planes, alternating the 20- and
12-plane ticks seen in the 7f3a58e first-tick lines; ``--mix A`` = always 20 planes).

Phases (each in its own dir under <out>/bwc_<stamp>/, removed afterwards unless --keep):
  P0 payloads: build K synthetic ticks, report encode ms/tick (1 thread), planes and MB per tick.
  P1 commit-only: N serial ``write_encoded`` calls == exactly what the commit thread does. commit_s mean/p50/p95/max and the
     max sustained ticks/s (1/mean). Then a short TRACED pass: ms/tick by file-system op (stat, mkdir, create, write, close,
     verify read, replace) and by stage (plane files vs jsonl appends vs rest).
  P2 plane-writer what-if (NOT a product path; the writer has ONE commit thread and no plane-writer setting): the same plane
     files written with W = 1 and 4 threads (``binary_io.write_atomic`` per plane via the writer's own ``_write_bytes``),
     tick by tick. Shows what parallel plane writes would buy on this disk.
  P3 product queue: ``RawWriteQueue`` with 1 and 4 ENCODE workers: (a) flood with back-pressure -> max sustained
     end-to-end ticks/s; (b) paced at --feed-hz (default 10) -> drops, queue peak, commit_s under encode contention.
     Every commit is timed (n == written is checked). Queue depth is sampled every 50 ms over the WHOLE run (feed + drain) and
     at every commit end, split into ready (encoded, waiting for the single commit thread: growing = the WRITER is the cap) and
     queued (waiting for an encode worker: growing = ENCODE is the cap); thirds + slope + growing/flat verdict (a verdict on
     a span < 60 s is marked indicative; use --paced-n 900 for 90 s).

Default (no args) is lane-safe for ``run_job.ps1 -Job scripts:bench_writer_commit.py`` (300 s limit, no args): it fits a
200 s budget by shrinking each phase. Larger runs: --n 500 --p2-n 150 --p3-n 200 --budget-s 900 --out E:\\GVD_data\\probes.
Output dir must be on a non-system drive with >= 20 GB free (``data_root.check_data_path``).
Exit codes: 0 ok, 2 too few commits measured / write failure, 3 usage or unsafe output dir.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402

PC = time.perf_counter
CAMS = [("narrow", 640, 480), ("main", 640, 480), ("wide", 640, 360), ("pillarL", 640, 480), ("pillarR", 640, 480),
        ("repeatL", 640, 480), ("repeatR", 640, 480), ("rear", 640, 360)]
GT_A = {"narrow", "main", "wide", "pillarL", "repeatL", "repeatR"}   # 20-plane tick (7f3a58e line: 6 cams with depth+sem)
GT_B = {"pillarR", "rear"}                                         # 12-plane tick (2 cams with depth+sem)


def stats(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    s = sorted(xs)
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * (len(s) - 1)))], "max": s[-1]}


def trend(ts: list[float], vs: list[float]) -> dict[str, Any]:
    """Growing vs flat: least-squares slope and first-third vs last-third mean. Growing = last third higher by >2 items and 25% of max."""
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


def peek(q: Any) -> dict[str, int]:
    """Read-only look at RawWriteQueue's counters (under its own lock): depth = queued + encoding + ready + committing.
    ``ready`` = encoded, waiting for the single commit thread => growing means the WRITER is the cap;
    ``queued`` = still waiting for an encode worker => growing means ENCODE is the cap."""
    with q._lock:
        return {"depth": int(q._inflight()), "queued": int(q._queued), "encoding": int(q._encoding), "ready": int(q._ready_n), "committing": int(q._committing)}


def f_ms(x: float) -> str:
    return f"{x * 1000:8.2f}"


def row(label: str, s: dict[str, float]) -> str:
    return f"{label:44} mean {f_ms(s['mean'])}  p50 {f_ms(s['p50'])}  p95 {f_ms(s['p95'])}  max {f_ms(s['max'])} ms  n={s['n']}"


# ------------------------------------------------------------------ synthetic ticks
def _noisy_colour(rng: np.random.Generator, w: int, h: int, amp: int) -> np.ndarray:
    base = (np.linspace(0, 255, w, dtype=np.float32)[None, :, None] * np.ones((h, 1, 3), np.float32)) * np.array([1.0, 0.8, 0.6], np.float32)
    noise = rng.integers(-amp, amp + 1, size=(h, w, 3)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def calibrate_amp(rng: np.random.Generator) -> int:
    """Noise amplitude giving the PNG ratio the repo measured (raw_frames.PNG_RATIO_MEAN 0.507, level 1)."""
    import cv2
    from python.data.raw_frames import PNG_RATIO_MEAN

    best, best_d = 4, 9.0
    for amp in (2, 4, 6, 8, 12, 16, 24, 32, 48):
        img = _noisy_colour(rng, 640, 480, amp)
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        r = len(buf) / img.nbytes
        if abs(r - PNG_RATIO_MEAN) < best_d:
            best, best_d = amp, abs(r - PNG_RATIO_MEAN)
    return best


def make_raw_tick(rng: np.random.Generator, amp: int, kind: str) -> dict[str, np.ndarray]:
    gt = GT_A if kind == "A" else GT_B
    frames: dict[str, np.ndarray] = {}
    for cid, w, h in CAMS:
        frames[cid] = _noisy_colour(rng, w, h, amp)
        if cid in gt:
            depth = (np.linspace(300, 9000, w, dtype=np.float32)[None, :] + rng.integers(0, 40, size=(h, 1))).astype(np.uint16)
            depth = np.broadcast_to(depth, (h, w)).copy()
            frames[f"{cid}_depth"] = depth
            sem = np.zeros((h, w), np.uint8)
            sem[h // 2:, :] = 7
            sem[h // 3: h // 2, w // 3: w // 2] = 9
            frames[f"{cid}_sem"] = sem
    return frames


def build_payloads(k: int, mix: str) -> tuple[list[dict[str, np.ndarray]], list[list[tuple]], dict[str, Any]]:
    from python.data.raw_frames import encode_cameras

    rng = np.random.default_rng(1736)
    amp = calibrate_amp(rng)
    raws, encs, enc_s = [], [], []
    for i in range(k):
        kind = "A" if mix == "A" else ("A" if i % 2 == 0 else "B")
        raw = make_raw_tick(rng, amp, kind)
        t0 = PC()
        enc = encode_cameras(raw)
        enc_s.append(PC() - t0)
        raws.append(raw)
        encs.append(enc)
    planes = [len(e) for e in encs]
    nbytes = [sum(len(p[1]) for p in e) for e in encs]
    info = {"noise_amp": amp, "unique_ticks": k, "mix": mix, "planes_per_tick_mean": statistics.fmean(planes),
            "planes_min_max": [min(planes), max(planes)], "png_MB_per_tick_mean": statistics.fmean(nbytes) / 1e6,
            "raw_MB_per_tick_mean": statistics.fmean(sum(a.nbytes for a in r.values()) for r in raws) / 1e6,
            "encode_ms_per_tick_1thread": stats([x * 1000 for x in enc_s])}
    return raws, encs, info


def fake_tick_kwargs(i: int) -> dict[str, Any]:
    return {"t": 100.0 + 0.1 * i, "timestamps": None, "ego": {"speed_mps": 12.3, "pos": [1.0, 2.0, 3.0], "dir": [0.0, 1.0, 0.0]},
            "wheel": {"steer": 0.01}, "pedals": {"throttle": 0.3, "brake": 0.0}, "driver": "ai",
            "tech": {"lane": {"offset_m": 0.1}}, "tags": {"seg": 1}}


def new_writer(root: Path) -> Any:
    from python.data.raw_frames import RawFrameWriter

    return RawFrameWriter(root, [{"id": c} for c, _w, _h in CAMS])


# ------------------------------------------------------------------ fs op tracing (commit thread == calling thread)
class FsTrace:
    def __init__(self) -> None:
        self.t: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.tid = threading.get_ident()
        self.saved: list[tuple[Any, str, Any]] = []

    def _wrap(self, mod: Any, attr: str, label: str) -> None:
        real = getattr(mod, attr)
        me = self

        def w(*a: Any, **k: Any) -> Any:
            if threading.get_ident() != me.tid:
                return real(*a, **k)
            t0 = PC()
            try:
                return real(*a, **k)
            finally:
                d = PC() - t0
                me.t[label] = me.t.get(label, 0.0) + d
                me.n[label] = me.n.get(label, 0) + 1

        setattr(mod, attr, w)
        self.saved.append((mod, attr, real))

    def __enter__(self) -> "FsTrace":
        for op in ("stat", "mkdir", "open", "close", "write", "read", "lseek", "replace", "fsync", "unlink", "rename"):
            if hasattr(os, op):
                self._wrap(os, op, f"os.{op}")
        import python.data.raw_frames as rf

        self._wrap(rf, "_write_bytes", "STAGE plane_files(_write_bytes total)")
        return self

    def hook_writer(self, writer: Any) -> None:
        for name in ("_state_log", "_gt_log"):
            obj = getattr(writer, name)
            self._wrap(obj, "append", f"STAGE {name[1:]}.append")

    def __exit__(self, *exc: Any) -> None:
        for mod, attr, real in reversed(self.saved):
            setattr(mod, attr, real)


# ------------------------------------------------------------------ phases
def phase_commit_only(root: Path, encs: list, n: int, deadline: float) -> dict[str, Any]:
    w = new_writer(root)
    commit_s: list[float] = []
    nb: list[int] = []
    t_start = PC()
    for i in range(n):
        if PC() > deadline and len(commit_s) >= 40:
            break
        enc = encs[i % len(encs)]
        t0 = PC()
        w.write_encoded(enc, **fake_tick_kwargs(i))
        commit_s.append(PC() - t0)
        nb.append(sum(len(p[1]) for p in enc))
    total = PC() - t_start
    w.close()
    s = stats(commit_s)
    first = stats(commit_s[: len(commit_s) // 2])
    last = stats(commit_s[len(commit_s) // 2:])
    return {"commit_s": s, "ticks": len(commit_s), "wall_s": total, "sustained_ticks_per_s_mean": 1.0 / s["mean"] if s["mean"] else 0.0,
            "sustained_ticks_per_s_p95": 1.0 / s["p95"] if s["p95"] else 0.0, "MB_per_s": sum(nb) / 1e6 / max(1e-9, sum(commit_s)),
            "first_half": first, "second_half": last}


def phase_traced(root: Path, encs: list, n: int) -> dict[str, Any]:
    w = new_writer(root)
    with FsTrace() as tr:
        tr.hook_writer(w)
        commit_s = []
        for i in range(n):
            t0 = PC()
            w.write_encoded(encs[i % len(encs)], **fake_tick_kwargs(i))
            commit_s.append(PC() - t0)
    w.close()
    total = sum(commit_s)
    planes = statistics.fmean(len(e) for e in encs)
    ops = {k: {"ms_per_tick": 1000 * v / n, "calls_per_tick": tr.n[k] / n, "us_per_call": 1e6 * v / max(1, tr.n[k])} for k, v in sorted(tr.t.items(), key=lambda kv: -kv[1])}
    stage_sum = sum(v for k, v in tr.t.items() if k.startswith("STAGE"))
    return {"ticks": n, "commit_s_traced": stats(commit_s), "ops": ops, "planes_per_tick": planes,
            "rest_ms_per_tick": 1000 * (total - stage_sum) / n,
            "note": "fs ops are nested inside STAGE rows (do not add); trace wrapper adds ~1-2 us per op"}


def phase_plane_whatif(root: Path, encs: list, n: int, nworkers: int, deadline: float) -> dict[str, Any]:
    import python.data.raw_frames as rf

    w = new_writer(root)
    pool = ThreadPoolExecutor(max_workers=nworkers, thread_name_prefix="bwc-plane") if nworkers > 1 else None
    tick_s: list[float] = []
    idx = w._n
    for i in range(n):
        if PC() > deadline and len(tick_s) >= 30:
            break
        enc = encs[i % len(encs)]
        jobs = []
        for cam_id, payload, suffix, _shape, _dt in enc:
            folder = w.raw / str(cam_id) / rf.raw_subdir_name(idx, w.per_dir)
            jobs.append((folder / f"{idx:06d}{suffix}", payload))
        t0 = PC()
        if pool is None:
            for p, b in jobs:
                rf._write_bytes(p, b)
        else:
            list(pool.map(lambda pb: rf._write_bytes(pb[0], pb[1]), jobs))
        tick_s.append(PC() - t0)
        idx += 1
    if pool:
        pool.shutdown()
    w.close()
    s = stats(tick_s)
    return {"plane_writers": nworkers, "planes_only_tick_s": s, "ticks": len(tick_s), "ticks_per_s_mean": 1.0 / s["mean"] if s["mean"] else 0.0,
            "note": "plane files only (state/gt jsonl append not included); bench-local, not a product path"}


class TimedWriter:
    """Delegates to the real writer; records per-commit seconds. Product code is untouched."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.commit_s: list[float] = []
        self.done_t: list[float] = []
        self.depth: list[dict[str, int]] = []
        self.q: Any = None

    def write_encoded(self, enc: Any, **kw: Any) -> Any:
        t0 = PC()
        try:
            return self._inner.write_encoded(enc, **kw)
        finally:
            t1 = PC()
            self.commit_s.append(t1 - t0)
            self.done_t.append(t1)
            self.depth.append(peek(self.q) if self.q is not None else {"depth": -1, "queued": -1, "ready": -1})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def phase_queue(root: Path, raws: list, n: int, workers: int, feed_hz: float, deadline: float) -> dict[str, Any]:
    from python.data.raw_queue import RawWriteQueue

    tw = TimedWriter(new_writer(root))
    q = RawWriteQueue(tw, max_depth=64, workers=workers)
    tw.q = q
    submitted = 0
    t_start = PC()
    samples: list[tuple[float, dict[str, int]]] = []
    stop_s = threading.Event()

    def sampler() -> None:  # queue depth over the WHOLE run (feed + drain), every 50 ms
        while not stop_s.is_set():
            samples.append((PC() - t_start, peek(q)))
            stop_s.wait(0.05)

    sth = threading.Thread(target=sampler, name="bwc-qdepth", daemon=True)
    sth.start()
    period = 1.0 / feed_hz if feed_hz > 0 else 0.0
    nxt = t_start
    sub_t: list[float] = []
    for i in range(n):
        if PC() > deadline and submitted >= 30:
            break
        if period:
            now = PC()
            if nxt > now:
                time.sleep(nxt - now)
            nxt += period
        else:
            tick_raw = sum(a.nbytes for a in raws[i % len(raws)].values())
            while True:  # back-pressure on BOTH queue limits (64 items, 512 MB of raw arrays), so the flood never drops
                qs = q.stats()
                if qs["queue_depth"] < 60 and qs["queue_bytes"] + 2 * tick_raw < qs["queue_max_bytes"]:
                    break
                time.sleep(0.001)
        sub_t.append(PC())
        if q.submit(raws[i % len(raws)], **fake_tick_kwargs(i)):
            submitted += 1
    t_sub_end = PC()
    t_feed_end = PC()
    drained = q.wait_empty(timeout_s=120.0)
    t_done = PC()
    stop_s.set()
    sth.join(timeout=1.0)
    st = q.stats()
    rep = q.close(timeout_s=60.0)
    total = t_done - t_start
    s = stats(tw.commit_s)
    out = {"encode_workers": workers, "feed": f"paced {feed_hz:g} Hz" if period else "flood (back-pressure at depth 60 / queue bytes)", "submitted_ok": submitted,
           "dropped": st["dropped_frames"], "written": st["written"], "queue_peak": st["queue_peak"], "drained": drained,
           "flush_ok": rep["ok"], "commit_s": s, "wall_s": total, "end_to_end_ticks_per_s": st["written"] / total if total else 0.0,
           "feed_wall_s": t_sub_end - t_start,
           "commit_s_all": {"n": len(tw.commit_s), "mean": s["mean"], "p95": s["p95"], "p50": s["p50"], "max": s["max"], "equals_written": len(tw.commit_s) == st["written"]},
           "queue_depth_run": {"samples": len(samples), "at_commit": stats([float(d["depth"]) for d in tw.depth]),
                               **{f"{key}": {"stats": stats([float(v[key]) for _t, v in samples]),
                                             "trend_feed_phase": trend([t for t, _v in samples if t <= t_feed_end - t_start], [float(v[key]) for t, v in samples if t <= t_feed_end - t_start]),
                                             "trend_whole_run": trend([t for t, _v in samples], [float(v[key]) for _t, v in samples])}
                                  for key in ("depth", "ready", "queued")}},
           "queue_depth_series_50ms": [[round(t, 3), v["depth"], v["ready"], v["queued"]] for t, v in samples][:4000]}
    if tw.done_t and len(tw.done_t) > 10:
        span = tw.done_t[-1] - tw.done_t[len(tw.done_t) // 4]
        out["steady_ticks_per_s"] = (len(tw.done_t) - len(tw.done_t) // 4 - 1) / span if span > 0 else 0.0
    return out


def print_q(r: dict[str, Any]) -> None:
    c = r["commit_s_all"]
    print(f"   commit_s over EVERY commit: n={c['n']} (== written: {c['equals_written']}) mean {f_ms(c['mean'])} p95 {f_ms(c['p95'])} ms", flush=True)
    q = r["queue_depth_run"]
    for key, what in (("depth", "total in flight"), ("ready", "ENCODED, waiting for the commit thread (growing = writer is the cap)"),
                      ("queued", "waiting for an encode worker (growing = encode is the cap)")):
        t = q[key]["trend_feed_phase"]
        w = q[key]["trend_whole_run"]
        if t.get("verdict") == "too few samples":
            print(f"   queue {key} ({what}): too few samples", flush=True)
            continue
        print(f"   queue {key:6} ({what}): feed phase thirds {t['first_third_mean']:.1f} -> {t['last_third_mean']:.1f}, max {t['max']:.0f}, slope {t['slope_per_min']:+.1f}/min => {t['verdict']}; whole run incl. drain slope {w.get('slope_per_min', float('nan')):+.1f}/min", flush=True)
    a = q["at_commit"]
    print(f"   queue depth at every commit end: mean {a['mean']:.1f} p95 {a['p95']:.0f} max {a['max']:.0f}; sampled {q['samples']}x @50 ms (series [t_s, depth, ready, queued] in the json). Flood runs saturate the queue by design: read the PACED runs.", flush=True)


def rm_tree(p: Path, marker: Path) -> None:
    if marker.exists() and p.exists():
        shutil.rmtree(p, ignore_errors=True)


# ------------------------------------------------------------------ main
def default_out() -> Path:
    env = os.environ.get("GVD_PROBE_OUT", "").strip()
    if env:
        return Path(env)
    if sys.platform == "win32" and Path("E:/GVD_data").is_dir():
        return Path("E:/GVD_data/probes")
    return ROOT / "probe_out"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="", help="parent dir for the replay dirs (default E:/GVD_data/probes on IQU45)")
    ap.add_argument("--n", type=int, default=300, help="P1 commit-only ticks (lane default 300; the brief asked for ~500)")
    ap.add_argument("--traced-n", type=int, default=60)
    ap.add_argument("--p2-n", type=int, default=80)
    ap.add_argument("--p3-n", type=int, default=120, help="P3 ticks per config (flood); paced run uses --paced-n")
    ap.add_argument("--paced-n", type=int, default=100)
    ap.add_argument("--feed-hz", type=float, default=10.0)
    ap.add_argument("--unique", type=int, default=12, help="distinct synthetic ticks cycled (even number)")
    ap.add_argument("--mix", choices=("AB", "A"), default="AB", help="AB alternates 20/12-plane ticks (as in 7f3a58e); A = always 20 planes")
    ap.add_argument("--budget-s", type=float, default=200.0, help="stop early (phases shrink) to stay under this wall time; lane kills at 300 s")
    ap.add_argument("--skip", default="", help="comma list of phases to skip: p1,traced,p2,p3flood,p3paced")
    ap.add_argument("--min-free-gb", type=float, default=20.0, help="free-space floor after the biggest phase; 20 = the product data-drive floor (box smoke only: lower it)")
    ap.add_argument("--keep", action="store_true", help="keep the replay dirs (they are large: ~5 MB/tick)")
    args = ap.parse_args(argv)
    t_all = PC()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    parent = Path(args.out) if args.out else default_out()
    from python.data.data_root import free_bytes, refuse_system_drive

    try:
        parent.mkdir(parents=True, exist_ok=True)
        refuse_system_drive(parent)  # C:/D: refused, as the collector does
        free = free_bytes(parent)
        if free < args.min_free_gb * 1e9:
            raise OSError(f"only {free / 1e9:.1f} GB free, floor {args.min_free_gb:g} GB")
    except Exception as exc:  # noqa: BLE001
        print(f"REFUSED output dir {parent}: {type(exc).__name__}: {exc}", flush=True)
        return 3
    unique = max(2, args.unique + (args.unique % 2))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip() or "unknown"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_root = parent / f"bwc_{stamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    marker = run_root / ".bwc_marker"
    marker.write_text("bench_writer_commit scratch", encoding="utf-8")
    print(f"bench_writer_commit sha={sha} host={platform.node()} python={sys.version.split()[0]} out={run_root} free_GB={free / 1e9:.0f}", flush=True)
    res: dict[str, Any] = {"meta": {"sha": sha, "host": platform.node(), "platform": platform.platform(), "python": sys.version.split()[0],
                                    "out": str(run_root), "argv": sys.argv, "cpu_count": os.cpu_count(), "free_GB": free / 1e9}}

    def left() -> float:
        return args.budget_s - (PC() - t_all)

    raws, encs, info = build_payloads(unique, args.mix)
    res["payloads"] = info
    print(f"P0 payloads: {info['planes_per_tick_mean']:.1f} planes/tick (min/max {info['planes_min_max']}), {info['png_MB_per_tick_mean']:.2f} MB PNG/tick "
          f"(raw {info['raw_MB_per_tick_mean']:.1f} MB), encode 1 thread: {info['encode_ms_per_tick_1thread']['mean']:.1f} ms/tick", flush=True)
    need = int(info["png_MB_per_tick_mean"] * 1e6 * max(args.n, args.p3_n, args.paced_n, 60) * 1.2)
    if free - need < args.min_free_gb * 1e9:
        print(f"REFUSED: biggest phase needs ~{need / 1e9:.1f} GB, only {free / 1e9:.0f} GB free ({args.min_free_gb:g} GB floor)", flush=True)
        return 3

    def sub(name: str) -> Path:
        d = run_root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    # budget split: p1 30%, p3flood 25%, p3paced 15% (fixed ~ n/hz), traced 8%, p2 20%
    if "p1" not in skip:
        d = sub("p1_commit_only")
        res["p1_commit_only"] = r = phase_commit_only(d, encs, args.n, PC() + 0.32 * left())
        print("\nP1 commit-only (serial write_encoded == the commit thread):", flush=True)
        print(row("commit_s", r["commit_s"]), flush=True)
        print(f"   first half p50 {f_ms(r['first_half']['p50'])} / second half p50 {f_ms(r['second_half']['p50'])} ms (drift check); {r['ticks']} ticks in {r['wall_s']:.1f} s", flush=True)
        print(f"   max sustained commit-only rate: {r['sustained_ticks_per_s_mean']:.2f} ticks/s (1/mean), {r['sustained_ticks_per_s_p95']:.2f} (1/p95); {r['MB_per_s']:.0f} MB/s of PNG", flush=True)
        if not args.keep:
            rm_tree(d, marker)
    if "p3flood" not in skip:
        for wk in (1, 4):
            d = sub(f"p3_flood_w{wk}")
            res.setdefault("p3_flood", {})[f"encode_workers_{wk}"] = r = phase_queue(d, raws, args.p3_n, wk, 0.0, PC() + 0.4 * max(10.0, left() / 2))
            print(f"\nP3a RawWriteQueue flood, {wk} encode worker(s): written {r['written']} dropped {r['dropped']} flush_ok {r['flush_ok']} peak depth {r['queue_peak']}", flush=True)
            print(row("commit_s (under encode contention)", r["commit_s"]), flush=True)
            print_q(r)
            print(f"   end-to-end {r['end_to_end_ticks_per_s']:.2f} ticks/s over {r['wall_s']:.1f} s; steady (after first 25%) {r.get('steady_ticks_per_s', 0):.2f} ticks/s", flush=True)
            if not args.keep:
                rm_tree(d, marker)
    if "p3paced" not in skip:
        for wk in (1, 4):
            d = sub(f"p3_paced_w{wk}")
            n = min(args.paced_n, max(30, int(max(0.0, left() - 20) / 2 * args.feed_hz * 0.6)))
            res.setdefault("p3_paced", {})[f"encode_workers_{wk}"] = r = phase_queue(d, raws, n, wk, args.feed_hz, PC() + max(15.0, left() / 2))
            print(f"\nP3b RawWriteQueue paced {args.feed_hz:g} Hz, {wk} encode worker(s): submitted {r['submitted_ok']} DROPPED {r['dropped']} written {r['written']} peak depth {r['queue_peak']} flush_ok {r['flush_ok']}", flush=True)
            print(row("commit_s", r["commit_s"]), flush=True)
            print_q(r)
            if not args.keep:
                rm_tree(d, marker)
    if "traced" not in skip and left() > 15:
        d = sub("traced")
        res["traced"] = r = phase_traced(d, encs, min(args.traced_n, max(20, int(left() / 0.3 / 4))))
        print(f"\nP1t traced commit ({r['ticks']} ticks, {r['planes_per_tick']:.1f} planes/tick): commit_s mean {f_ms(r['commit_s_traced']['mean'])} p50 {f_ms(r['commit_s_traced']['p50'])} ms", flush=True)
        print(f"{'op / stage':46} {'ms/tick':>9} {'calls/tick':>11} {'us/call':>9}", flush=True)
        for k, v in r["ops"].items():
            print(f"{k:46} {v['ms_per_tick']:9.2f} {v['calls_per_tick']:11.1f} {v['us_per_call']:9.1f}", flush=True)
        print(f"{'rest (python glue, json line build)':46} {r['rest_ms_per_tick']:9.2f}", flush=True)
        if not args.keep:
            rm_tree(d, marker)
    if "p2" not in skip:
        for wk in (1, 4):
            if left() < 12:
                print(f"\nP2 W={wk}: skipped, budget exhausted", flush=True)
                continue
            d = sub(f"p2_planes_w{wk}")
            res.setdefault("p2_plane_whatif", {})[f"plane_writers_{wk}"] = r = phase_plane_whatif(d, encs, args.p2_n, wk, PC() + max(8.0, left() / (3 - wk // 4 * 1)))
            print(f"\nP2 plane files only, {wk} plane writer thread(s) (bench-local what-if): " + row("tick", r["planes_only_tick_s"]), flush=True)
            print(f"   {r['ticks_per_s_mean']:.2f} ticks/s plane-phase ceiling", flush=True)
            if not args.keep:
                rm_tree(d, marker)
    if not args.keep:
        shutil.rmtree(run_root, ignore_errors=True) if marker.exists() else None
    res["meta"]["wall_s"] = PC() - t_all
    out_json = parent / f"bench_writer_commit_{stamp}.json"
    try:
        out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"\nwrote {out_json}", flush=True)
    except OSError as exc:
        print(f"could not write json: {exc}", flush=True)
    print("PROBE_JSON_BEGIN", flush=True)
    print(json.dumps(res, default=str), flush=True)
    print("PROBE_JSON_END", flush=True)
    print(f"total wall {PC() - t_all:.1f} s", flush=True)
    if "p1" not in skip and res.get("p1_commit_only", {}).get("ticks", 0) < 40:
        print("FAIL: fewer than 40 commits measured", flush=True)
        return 2
    for grp in ("p3_flood", "p3_paced"):
        for k, v in res.get(grp, {}).items():
            if not v.get("flush_ok"):
                print(f"FAIL: {grp}/{k} did not flush ok", flush=True)
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
