#!/usr/bin/env python3
"""PPO fine-tune of the Argus raster policy from a BC checkpoint, then eval (random/scripted/expert/BC/PPO).

Same worlds / splits as scripts/train_raster_policy.py (clip spawns every --every rows, every spawn
used, 250 m cell hold-out; synthetic fallback). Writes PPO checkpoints only under --out-dir
(outside the repo). Prints one JSON line per eval and per PPO iteration.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_raster_policy import ScriptedActor, clip_world  # noqa: E402

from python.raster import policy as P  # noqa: E402
from python.raster import ppo as Q  # noqa: E402


def _row(m: dict) -> dict:
    return {k: round(m[k], 4) for k in ("return", "goals", "progress_m", "collision", "offroad", "route_done")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--width-margin", type=float, default=2.5)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0, help="PPO seed (rollout sampling, minibatch order, value init)")
    ap.add_argument("--world-seed", type=int, default=0, help="synthetic world seed (same world for every PPO seed)")
    ap.add_argument("--horizon-expert", type=int, default=10)
    ap.add_argument("--bc", type=Path, default=None, help="BC checkpoint (MLPPolicy npz); needed unless --resume")
    ap.add_argument("--iters", type=int, default=60, help="iterations in THIS segment")
    ap.add_argument("--rollout", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--bc-coef", type=float, default=0.0)
    ap.add_argument("--value-warmup", type=int, default=0)
    ap.add_argument("--shape-progress", type=float, default=0.0,
                    help="TRAINING-only reward: + this per metre driven (evaluation is never shaped)")
    ap.add_argument("--shape-goal", type=float, default=0.0,
                    help="TRAINING-only reward: + this per goal reached (evaluation is never shaped)")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=10, help="held-out eval every N global iterations (0 = off)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None, help="train-state npz: written at the end of the segment")
    ap.add_argument("--resume", action="store_true", help="continue from --state (must exist)")
    ap.add_argument("--table", type=Path, default=None, help="append one JSON line per segment/eval split here")
    a = ap.parse_args()
    if a.resume and (a.state is None or not a.state.is_file()):
        print(f"error: --resume needs an existing --state file (got {a.state})", file=sys.stderr)
        return 2
    if a.bc is None and (not a.resume or not a.skip_baselines):
        print("error: --bc is required unless --resume with --skip-baselines", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    if a.synthetic or not a.clips.is_dir():
        road, tr, ev, params = P.synthetic_world(seed=a.world_seed, n_train=200, n_eval=80, max_steps=a.max_steps)
        stats = {"world": "synthetic", "world_seed": a.world_seed, "train": len(tr), "eval": len(ev)}
    else:
        road, tr, ev, params, stats = clip_world(a.clips, a.every, a.width_margin, a.max_steps)
        stats["world"] = f"clips every {a.every} rows, width_margin {a.width_margin}"
    stats["setup_s"] = round(time.perf_counter() - t0, 2)
    print("data", json.dumps(stats), flush=True)
    split_scs = {"eval": ev, "train": tr}

    def ev_line(tag, split, name, actor):
        t = time.perf_counter()
        m = P.evaluate(actor, road, split_scs[split], params)
        m["wall_s"] = round(time.perf_counter() - t, 1)
        print(tag, split, name, json.dumps(m), flush=True)
        return m

    if not a.skip_baselines:
        bc = P.MLPPolicy.load(a.bc)
        ex = P.expert_actor(road, params, horizon=a.horizon_expert)
        for split in ("eval", "train"):
            for name, actor in (("random", P.random_actor(seed=a.seed)), ("scripted", ScriptedActor()),
                                ("expert", ex), ("bc", P.policy_actor(bc))):
                ev_line("eval", split, name, actor)
    if a.out_dir is not None:
        a.out_dir.mkdir(parents=True, exist_ok=True)

    def table(obj):
        if a.table is not None:
            with open(a.table, "a") as fh:
                fh.write(json.dumps(obj) + "\n")

    def cb(it, ac, row):
        if a.eval_every and ((it + 1) % a.eval_every == 0):
            m = P.evaluate(P.policy_actor(ac.policy_view()), road, ev, params)
            rec = {"iter_total": it + 1, "split": "eval", **_row(m), "rollout_return": round(row["mean_return"], 3)}
            print("heldout", json.dumps(rec), flush=True)
            table({"kind": "heldout", "seed": a.seed, **rec})
            if a.out_dir is not None:
                ac.save(a.out_dir / f"ppo_it{it + 1:04d}.npz")
        print("ppo", json.dumps(row), flush=True)

    resume = Q.load_train_state(a.state) if a.resume else None
    if resume is not None:
        print("resume", json.dumps({"from_iter": resume["iter"], "state": str(a.state)}), flush=True)
    if a.shape_progress or a.shape_goal:
        print("shaping", json.dumps({"progress_per_m": a.shape_progress, "per_goal": a.shape_goal,
                                     "training_only": True}), flush=True)
    t = time.perf_counter()
    res = Q.train_ppo(road, tr, params, init_policy=None if resume is not None else P.MLPPolicy.load(a.bc),
                      seed=a.seed, iters=a.iters, horizon=a.rollout, epochs=a.epochs, batch=a.batch, lr=a.lr,
                      ent_coef=a.ent, bc_coef=a.bc_coef, value_warmup=a.value_warmup, target_kl=a.target_kl,
                      callback=cb, resume=resume, shape_progress_w=a.shape_progress, shape_goal_w=a.shape_goal)
    wall = round(time.perf_counter() - t, 1)
    print("ppo_train_wall_s", wall, flush=True)
    ac = res["ac"]
    total = res["state"]["iter"]
    if a.state is not None:
        Q.save_train_state(a.state, res["state"])
        print("state", a.state, a.state.stat().st_size, "bytes", "iter_total", total, flush=True)
    if a.out_dir is not None:
        ac.save(a.out_dir / "ppo_final.npz")
        ac.policy_view().save(a.out_dir / "ppo_final_actor.npz")
        print("checkpoint", a.out_dir / "ppo_final.npz", (a.out_dir / "ppo_final.npz").stat().st_size, "bytes")
    for split in ("eval", "train"):
        m = ev_line("eval", split, "ppo", P.policy_actor(ac.policy_view()))
        rec = {"iter_total": total, "split": split, "segment_train_wall_s": wall, **_row(m)}
        print("segment", json.dumps(rec), flush=True)
        table({"kind": "segment", "seed": a.seed, **rec})
    print("total_wall_s", round(time.perf_counter() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
