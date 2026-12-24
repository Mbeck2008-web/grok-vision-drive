#!/usr/bin/env python3
"""Throughput bench for python/raster/sim.py (spec metric: >= 1k env-steps/s on box CPU).

Single process, BLAS/OpenMP pinned to one thread. Random actions, auto-reset of finished
slots from a pool of clip scenarios (or synthetic ones if the clips are not on this host).
Prints measured env-steps/s; reset time is inside the timed loop.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.raster import sim as S  # noqa: E402

CLIPS = Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1")


def pool(params: S.SimParams, every: int) -> list:
    out = []
    if CLIPS.is_dir():
        for d in sorted(CLIPS.glob("clip_*")):
            c = S.load_clip(d)
            for seg in c["segments"]:
                for r in seg[:-20:every]:
                    try:
                        out.append(S.scenario_from_clip(c, r["i"], seed=len(out), params=params))
                    except ValueError:
                        pass
    if not out:
        for k in range(32):
            out.append(S.Scenario(ego=(-200.0 + k, 0.0, 0.0, 0.0, 10.0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=25, help="spawn every Nth row")
    ap.add_argument("--width-margin", type=float, default=0.0)
    a = ap.parse_args()
    p = S.SimParams()
    t = time.perf_counter()
    road = S.RoadIndex.from_fixture(ROOT / "tests/fixtures/roads/west_coast_usa.json.gz", width_margin=a.width_margin)
    t_road = time.perf_counter() - t
    t = time.perf_counter()
    scs = pool(p, a.every)
    for sc in scs:
        sc.traffic_grid(p)
    t_pool = time.perf_counter() - t
    print(f"road index {t_road:.2f}s ({road.n_seg} segments, cell {road.cell:.1f} m, K {road.table.shape[1]}); "
          f"{len(scs)} scenarios prepared in {t_pool:.2f}s; width_margin {a.width_margin}")
    for n in a.n:
        rng = np.random.default_rng(0)
        env = S.BatchSim(road, n, p)
        for k in range(n):
            env.reset_env(k, scs[k % len(scs)])
        nxt = n
        ev = {k: 0 for k in S.EVENT_NAMES}
        trunc_n = resets = 0
        t = time.perf_counter()
        for _ in range(a.steps):
            obs, r, te, tr, info = env.step(rng.integers(0, S.N_ACTIONS, n))
            for k in ev:
                ev[k] += int(info["events"][k].sum())
            trunc_n += int(tr.sum())
            for k in np.flatnonzero(te | tr):
                env.reset_env(int(k), scs[nxt % len(scs)])
                nxt += 1
                resets += 1
            assert np.all(np.isfinite(r))
        dt = time.perf_counter() - t
        print(f"n={n:4d}  {n * a.steps / dt:10.0f} env-steps/s  ({a.steps} steps x {n} envs in {dt:.2f}s; "
              f"resets {resets}, truncated {trunc_n}, events {ev})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
