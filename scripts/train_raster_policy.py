#!/usr/bin/env python3
"""Train + evaluate the tiny Argus raster policy (spec phase 1 piece 4) on box CPU.

Scenarios: spawns every ``--every`` rows of the recorded west_coast_usa clips (``--clips``), road
index with ``--width-margin`` (2.5 m: nav corridor is narrower than the road, see
/workspace/shared-cache/argus-sim.md). Every spawn is used (off-road, wrong-way and goal-less ones are
counted in the output, not dropped). Train/eval split is spatial: whole 250 m cells are held out (fixed hash order, >= 20% of spawns).
Without clips, the synthetic
curvy-road world from ``policy.synthetic_world`` is used.

Prints one JSON line per eval (random, scripted, expert, bc) plus the training log; writes the
checkpoint (npz, ~50 KB) only where ``--out`` says (keep it outside the repo).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.raster import policy as P  # noqa: E402
from python.raster import sim as S  # noqa: E402

CLIPS = Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1")


class ScriptedActor(P._Actor):
    def __call__(self, env, obs):
        return P.scripted_controller(obs, dt=env.p.dt)


def cell_of(x: float, y: float, cell: float = 250.0) -> tuple:
    return int(math.floor(x / cell)), int(math.floor(y / cell))


def holdout_cells(cells: list, frac: float = 0.2) -> set:
    """Whole 250 m cells, picked in a fixed hash order until >= frac of the spawns are held out."""
    from collections import Counter
    cnt = Counter(cells)
    order = sorted(cnt, key=lambda c: (((c[0] * 73856093) ^ (c[1] * 19349663)) % 1000003, c))
    out, n = set(), 0
    for c in order:
        if n >= frac * len(cells):
            break
        out.add(c)
        n += cnt[c]
    return out


def clip_world(clips: Path, every: int, width_margin: float, max_steps: int):
    params = S.SimParams(max_steps=max_steps)
    road = S.RoadIndex.from_fixture(ROOT / "tests/fixtures/roads/west_coast_usa.json.gz", width_margin=width_margin)
    scs = []
    for d in sorted(clips.glob("clip_*")):
        c = S.load_clip(d)
        for seg in c["segments"]:
            for r in seg[:-20:every]:
                try:
                    scs.append(S.scenario_from_clip(c, r["i"], seed=len(scs), params=params))
                except ValueError:
                    pass
    env = S.BatchSim(road, len(scs), params)
    obs = env.reset_all(scs)
    on = obs["ego"][:, 6] > 0.5
    wrong = on & (np.abs(obs["ego"][:, 5]) > math.pi / 2)
    nog = env.n_goals == 0
    # EVERY spawn is used (train and eval): off-road, wrong-way and goal-less spawns are counted, not dropped.
    cx, cy = env._center()
    cells = [cell_of(cx[k], cy[k]) for k in range(len(scs))]
    held = holdout_cells(cells)
    tr, ev = [], []
    for k, c in enumerate(cells):
        (ev if c in held else tr).append(scs[k])
    stats = {"spawns": len(scs), "offroad_at_spawn": int((~on).sum()), "wrongway_at_spawn": int(wrong.sum()),
             "no_goal": int(nog.sum()), "train": len(tr), "eval": len(ev),
             "cells": len(set(cells)), "eval_cells": len(held)}
    return road, tr, ev, params, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=CLIPS)
    ap.add_argument("--synthetic", action="store_true", help="force the synthetic world")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--width-margin", type=float, default=2.5)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dagger-iters", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--out", type=Path, default=None, help="checkpoint path (npz); not written if omitted")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.synthetic or not a.clips.is_dir():
        road, tr, ev, params = P.synthetic_world(seed=a.seed, n_train=200, n_eval=80, max_steps=a.max_steps)
        stats = {"world": "synthetic", "train": len(tr), "eval": len(ev)}
    else:
        road, tr, ev, params, stats = clip_world(a.clips, a.every, a.width_margin, a.max_steps)
        stats["world"] = f"clips every {a.every} rows, width_margin {a.width_margin}"
    stats["setup_s"] = round(time.perf_counter() - t0, 2)
    print("data", json.dumps(stats), flush=True)
    t = time.perf_counter()
    res = P.train_bc_dagger(road, tr, params, seed=a.seed, dagger_iters=a.dagger_iters, epochs=a.epochs,
                            horizon=a.horizon, hidden=tuple(a.hidden))
    t_train = time.perf_counter() - t
    for row in res["log"]:
        print("train", json.dumps(row), flush=True)
    print("train_wall_s", round(t_train, 1), "params", res["policy"].n_params, flush=True)
    if a.out is not None:
        res["policy"].save(a.out)
        print("checkpoint", a.out, a.out.stat().st_size, "bytes", flush=True)
    for split, scs in (("eval", ev), ("train", tr)):
        for name, actor in (("random", P.random_actor(seed=a.seed)), ("scripted", ScriptedActor()),
                            ("expert", P.expert_actor(road, params, horizon=a.horizon)),
                            ("bc", P.policy_actor(res["policy"]))):
            t = time.perf_counter()
            m = P.evaluate(actor, road, scs, params)
            m["wall_s"] = round(time.perf_counter() - t, 1)
            print("eval", split, name, json.dumps(m), flush=True)
    print("total_wall_s", round(time.perf_counter() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
