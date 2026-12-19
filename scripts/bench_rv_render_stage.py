#!/usr/bin/env python3
"""rv-render-speed A/B bench (prereg: docs/rv_render_speed_prereg.md): render_splats on dumped real render-stage inputs.

Each arm is an rv_far_view.py file loaded as its own module (same process, same inputs). Per tick: one untimed warm-up
call per arm, then --reps repetitions in ABBA order (rep r even: A then B, odd: B then A). Every call runs with the arm's
stage timers on when it has them (RENDER_STAGE_TIMERS dict or RENDER_STAGE_TIMER hook) (total wall time is the outer perf_counter either way) and is hashed
field by field (sha256 of dtype + shape + bytes of rgb, depth_m, observed, label, height_m and point_count).
loadavg is read before and after every repetition. Output: one JSON per run (--out), nothing is overwritten.

Usage: bench_rv_render_stage.py --inputs DIR --arm base=PATH --arm new=PATH --ticks main_0160 [...] --reps 7 --out FILE
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

FIELDS = ("rgb", "depth_m", "observed", "label", "height_m", "point_count")


def load_arm(name: str, path: str):
    spec = importlib.util.spec_from_file_location(f"rv_far_view_arm_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def hashes(sc) -> dict:
    out = {}
    for f in FIELDS:
        x = getattr(sc, f)
        if isinstance(x, np.ndarray):
            h = hashlib.sha256(f"{x.dtype}|{x.shape}|".encode()); h.update(np.ascontiguousarray(x).tobytes())
        else:
            h = hashlib.sha256(repr(x).encode())
        out[f] = h.hexdigest()
    return out


def call(mod, z, cam) -> tuple[float, dict | None, dict]:
    """One timed call; stage timers on when the arm has them (dict RENDER_STAGE_TIMERS of 39f9235, or the callable
    RENDER_STAGE_TIMER hook of the final head), restored to off after the call."""
    from python.viz.rv_stage_timer import StageTimer
    kind = "dict" if hasattr(mod, "RENDER_STAGE_TIMERS") else "hook" if hasattr(mod, "RENDER_STAGE_TIMER") else None
    st_obj = StageTimer() if kind == "hook" else None
    if kind == "dict":
        mod.RENDER_STAGE_TIMERS = {}
    elif kind == "hook":
        mod.RENDER_STAGE_TIMER = st_obj
    t0 = time.perf_counter()
    sc = mod.render_splats(z["pts"], z["cols"], z["foot"], cam, labels=z["labels"])
    dt = time.perf_counter() - t0
    st = dict(mod.RENDER_STAGE_TIMERS) if kind == "dict" else dict(st_obj.stages) if kind == "hook" else None
    if kind == "dict":
        mod.RENDER_STAGE_TIMERS = None
    elif kind == "hook":
        mod.RENDER_STAGE_TIMER = None
    return dt, st, hashes(sc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/rv_far_view.py (exactly two)")
    ap.add_argument("--ticks", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    arms = [s.split("=", 1) for s in a.arm]
    assert len(arms) == 2, "exactly two arms"
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    mods = {n: load_arm(n, p) for n, p in arms}
    rep = {"arms": {n: p for n, p in arms}, "ticks": a.ticks, "reps": a.reps, "warmup": a.warmup, "order": "ABBA",
           "nproc": os.cpu_count(), "numpy": np.__version__, "python": platform.python_version(),
           "start_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "load_start": os.getloadavg(), "rows": []}
    names = [n for n, _ in arms]
    for stem in a.ticks:
        z = dict(np.load(Path(a.inputs) / f"{stem}_on.npz"))
        cam = pickle.loads((Path(a.inputs) / f"{stem}_cam.pkl").read_bytes())
        for n in names:
            for _ in range(a.warmup):
                call(mods[n], z, cam)
        for r in range(a.reps):
            order = names if r % 2 == 0 else names[::-1]
            l0 = os.getloadavg()
            res = {}
            for n in order:
                dt, st, hs = call(mods[n], z, cam)
                res[n] = {"total_s": dt, "stage_s": st, "hash": hs}
            l1 = os.getloadavg()
            same = all(res[names[0]]["hash"][f] == res[names[1]]["hash"][f] for f in FIELDS)
            rep["rows"].append({"tick": stem, "rep": r, "order": order, "load_before": l0, "load_after": l1, "identical": same, **res})
            print(stem, r, " ".join(f"{n} {res[n]['total_s']:.3f}s" for n in names), "identical" if same else "DIFFERENT",
                  f"load1 {l0[0]:.1f}->{l1[0]:.1f}", flush=True)
    rep["load_end"] = os.getloadavg()
    rep["end_local"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    rep["all_identical"] = all(row["identical"] for row in rep["rows"])
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("all_identical", rep["all_identical"], "->", a.out)
    return 0 if rep["all_identical"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
