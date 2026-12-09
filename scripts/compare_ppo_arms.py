#!/usr/bin/env python3
"""Stochastic vs greedy actions for BC / PPO actors on the clip world (every spawn, same splits as training)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_raster_policy import clip_world  # noqa: E402

from python.raster import policy as P  # noqa: E402
from python.raster import ppo as Q  # noqa: E402


class StochActor(P._Actor):
    def __init__(self, pol, seed):
        self.pol, self.seed = pol, seed
        self.reset()

    def reset(self):
        self.rng = P.np.random.default_rng(self.seed) if hasattr(P, "np") else __import__("numpy").random.default_rng(self.seed)

    def __call__(self, env, obs):
        return self.pol.act(P.env_features(env, obs), greedy=False, rng=self.rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", type=Path, required=True)
    ap.add_argument("--ppo", type=Path, nargs="*", default=[])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    road, tr, ev, params, st = clip_world(Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1"), 10, 2.5, 80)
    actors = {"bc": P.MLPPolicy.load(a.bc)}
    for p in a.ppo:
        actors[f"ppo:{p.parent.name}/{p.stem}"] = Q.ActorCritic.load(p).policy_view()
    for name, pol in actors.items():
        for split, scs in (("eval", ev), ("train", tr)):
            g = P.evaluate(P.policy_actor(pol), road, scs, params)
            sto = [P.evaluate(StochActor(pol, s), road, scs, params) for s in range(a.seeds)]
            keys = ("return", "offroad", "collision", "goals", "route_done")
            print(name, split, "greedy", json.dumps({k: round(g[k], 3) for k in keys}),
                  "stochastic(mean of %d seeds)" % a.seeds,
                  json.dumps({k: round(sum(m[k] for m in sto) / len(sto), 3) for k in keys}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
