#!/usr/bin/env python3
"""Tests for the numpy PPO fine-tune of the Argus raster policy (python/raster/ppo.py).

  Q1 deterministic seed: same seed -> bit-identical PPO result (weights, log); different seed differs
  Q2 fuzzed obs: actions / values / log-probs finite on NaN/inf/huge obs; PPO updates with fuzzed
     rewards and fuzzed features stay finite (no crash, no divergence)
  Q3 GAE oracle: hand-computed advantages/returns
  Q4 clipped surrogate + value + entropy gradient vs finite differences
  Q5 value bootstrap: truncation bootstraps V(next), termination does not
  Q6 warm start: actor == BC weights at start; value head separate; checkpoint round-trip
  Q7 PPO learns on the synthetic world (return improves over the random-init actor)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.raster import policy as P  # noqa: E402
from python.raster import ppo as Q  # noqa: E402
from python.raster import sim as S  # noqa: E402


def _same_sd(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def _small_world():
    return P.synthetic_world(seed=0, n_train=8, n_eval=4, max_steps=30, n_roads_train=3, n_roads_eval=2)


# ----------------------------------------------------------------------------- Q1
def check_deterministic_seed() -> None:
    road, tr, ev, params = _small_world()
    bc = P.MLPPolicy(seed=5)
    r1 = Q.train_ppo(road, tr, params, init_policy=bc, seed=0, iters=3, horizon=16, epochs=2)
    r2 = Q.train_ppo(road, tr, params, init_policy=bc, seed=0, iters=3, horizon=16, epochs=2)
    r3 = Q.train_ppo(road, tr, params, init_policy=bc, seed=1, iters=3, horizon=16, epochs=2)
    assert _same_sd(r1["ac"].state_dict(), r2["ac"].state_dict()), "same seed gave different weights"
    assert [x["mean_return"] for x in r1["log"]] == [x["mean_return"] for x in r2["log"]]
    assert not _same_sd(r1["ac"].state_dict(), r3["ac"].state_dict()), "different seeds gave identical weights"
    # the caller's BC policy is not modified in place
    ref = P.MLPPolicy(seed=5)
    assert _same_sd(bc.state_dict(), ref.state_dict()), "train_ppo modified the init policy"
    print("  Q1 deterministic seed: same seed bit-identical, other seed differs, init policy untouched")


# ----------------------------------------------------------------------------- Q2
def check_fuzzed_obs() -> None:
    from hypothesis import HealthCheck, given, settings, strategies as st
    from hypothesis.extra.numpy import arrays

    ac = Q.ActorCritic(P.MLPPolicy(seed=2), seed=3)
    vals = st.one_of(st.floats(allow_nan=True, allow_infinity=True, width=64),
                     st.sampled_from([0.0, -0.0, 1e300, -1e300, np.nan, np.inf, -np.inf, 5e-324]))

    @settings(max_examples=300, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(arrays(np.float64, st.tuples(st.integers(1, 6), st.just(P.FEAT_DIM)), elements=vals))
    def prop(Xf):
        lg = ac.logits(Xf)
        v = ac.value(Xf)
        a, lp, v2 = ac.sample(Xf, np.random.default_rng(0))
        assert lg.shape == (len(Xf), P.N_ACTIONS) and np.all(np.isfinite(lg)), lg
        assert v.shape == (len(Xf),) and np.all(np.isfinite(v)), v
        assert np.all(np.isfinite(lp)) and np.all(np.isfinite(v2))
        assert a.dtype == np.int64 and np.all((a >= 0) & (a < P.N_ACTIONS)), a
        g = ac.act(Xf)
        assert np.all((g >= 0) & (g < P.N_ACTIONS))

    prop()
    # PPO update on a batch whose features / rewards / advantages are fuzzed: weights stay finite
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, P.FEAT_DIM))
    X[::7, 3] = np.nan
    X[1::7, 5] = np.inf
    X[2::7, 8] = -1e300
    a = rng.integers(0, P.N_ACTIONS, 200)
    _, lp, _ = ac.logp_value(X, a)
    adv = rng.normal(size=200)
    ret = rng.normal(size=200)
    adv[::11] = np.nan
    adv[1::11] = np.inf
    ret[2::11] = -np.inf
    for _ in range(20):
        Q.ppo_update(ac, X, a, lp, adv, ret, epochs=2, batch=64, rng=rng, lr=1e-3)
    sd = ac.state_dict()
    assert all(np.all(np.isfinite(v)) for k, v in sd.items() if k != "meta"), "PPO update diverged on fuzzed batch"
    lg = ac.logits(rng.normal(size=(10, P.FEAT_DIM)))
    assert np.all(np.isfinite(lg))
    print("  Q2 fuzzed obs: actions/logp/values finite on 300 hypothesis cases; 20 updates on fuzzed batch finite")


# ----------------------------------------------------------------------------- Q3
def check_gae_oracle() -> None:
    # one env, 4 steps: rewards 1, 2, 3, 4; values 0.5, 0.5, 0.5, 0.5; last step truncated with V_next = 1
    gamma, lam = 0.9, 0.8
    r = np.array([[1.0], [2.0], [3.0], [4.0]])
    v = np.full((4, 1), 0.5)
    term = np.zeros((4, 1), bool)
    trunc = np.zeros((4, 1), bool)
    trunc[3, 0] = True
    vnext = np.array([[0.5], [0.5], [0.5], [1.0]])
    adv, ret = Q.gae(r, v, vnext, term, trunc, gamma, lam)
    # hand: delta_t = r_t + gamma * V_next_t * (1 - term_t) - V_t ; A_t = delta_t + gamma*lam*(1-done_t) A_{t+1}
    d = [1 + 0.9 * 0.5 - 0.5, 2 + 0.9 * 0.5 - 0.5, 3 + 0.9 * 0.5 - 0.5, 4 + 0.9 * 1.0 - 0.5]
    A = [0.0] * 4
    A[3] = d[3]
    for t in (2, 1, 0):
        A[t] = d[t] + gamma * lam * A[t + 1]
    assert np.allclose(adv[:, 0], A, atol=1e-12), (adv[:, 0], A)
    assert np.allclose(ret[:, 0], np.array(A) + 0.5, atol=1e-12)
    # termination: V_next ignored
    term2 = term.copy()
    term2[1, 0] = True
    adv2, _ = Q.gae(r, v, vnext, term2, term2 | trunc, gamma, lam)
    d2 = list(d)
    d2[1] = 2 - 0.5
    A2 = [0.0] * 4
    A2[3] = d2[3]
    for t in (2, 1, 0):
        A2[t] = d2[t] + (0.0 if (term2[t, 0] or trunc[t, 0]) else gamma * lam) * A2[t + 1]
    assert np.allclose(adv2[:, 0], A2, atol=1e-12), (adv2[:, 0], A2)
    tr3 = np.zeros((4, 1), bool)
    tr3[1, 0] = True                                   # truncation at t=1: bootstrap kept, recursion cut
    adv4, _ = Q.gae(r, v, vnext, term, tr3, gamma, lam)
    assert abs(adv4[1, 0] - d[1]) < 1e-12, (adv4[1, 0], d[1])
    assert abs(adv4[0, 0] - (d[0] + gamma * lam * d[1])) < 1e-12
    # two envs independent
    adv3, _ = Q.gae(np.concatenate([r, 2 * r], 1), np.concatenate([v, v], 1), np.concatenate([vnext, vnext], 1),
                    np.concatenate([term, term], 1),
                    np.concatenate([trunc, trunc], 1), gamma, lam)
    assert np.allclose(adv3[:, 0], A)
    print("  Q3 GAE matches hand-computed advantages (truncation bootstrap, termination cut, 2 envs)")


# ----------------------------------------------------------------------------- Q4
def check_loss_gradient() -> None:
    rng = np.random.default_rng(1)
    ac = Q.ActorCritic(P.MLPPolicy(hidden=(8, 8), seed=4), seed=4)
    X = rng.normal(size=(32, P.FEAT_DIM))
    a = rng.integers(0, P.N_ACTIONS, 32)
    _, old_lp, _ = ac.logp_value(X, a)
    old_lp = old_lp + rng.normal(0, 0.3, 32)          # make ratios differ from 1 so the clip is exercised
    adv = rng.normal(size=32)
    ret = rng.normal(size=32)
    kw = dict(clip=0.2, vf_coef=0.5, ent_coef=0.01)
    loss, g = Q.ppo_loss_and_grads(ac, X, a, old_lp, adv, ret, **kw)
    eps = 1e-6
    sd = ac.state_dict()
    worst = 0.0
    for k in g:
        arr = sd[k]
        for idx in np.ndindex(arr.shape):
            o = arr[idx]
            arr[idx] = o + eps
            ac.load_state_dict(sd)
            lp_, _ = Q.ppo_loss_and_grads(ac, X, a, old_lp, adv, ret, **kw)
            arr[idx] = o - eps
            ac.load_state_dict(sd)
            lm_, _ = Q.ppo_loss_and_grads(ac, X, a, old_lp, adv, ret, **kw)
            arr[idx] = o
            ac.load_state_dict(sd)
            num = (lp_ - lm_) / (2 * eps)
            worst = max(worst, abs(num - g[k][idx]) / max(1.0, abs(num)))
    assert worst < 1e-5, worst
    print(f"  Q4 PPO loss gradient vs finite differences: worst rel err {worst:.2e}")


# ----------------------------------------------------------------------------- Q6
def check_warm_start_and_checkpoint(tmp: Path) -> None:
    bc = P.MLPPolicy(seed=7)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, P.FEAT_DIM))
    P.fit_bc(bc, X, rng.integers(0, 12, 50), epochs=2)
    ac = Q.ActorCritic(bc, seed=1)
    assert np.array_equal(ac.logits(X), bc.logits(X)), "actor does not start from the BC weights"
    assert np.array_equal(ac.act(X), bc.act(X))
    # value head is separate: changing value params leaves logits unchanged
    ac2 = Q.ActorCritic(bc, seed=1)
    for w in ac2.value_net.W:
        w += 1.0
    assert np.array_equal(ac2.logits(X), bc.logits(X)), "value head shares weights with the actor"
    path = tmp / "ac.npz"
    ac.save(path)
    ld = Q.ActorCritic.load(path)
    assert _same_sd(ld.state_dict(), ac.state_dict())
    assert path.stat().st_size < 50 * 2**20
    # greedy actor from the AC works with policy.evaluate
    road, tr, ev, params = _small_world()
    m = P.evaluate(P.policy_actor(ac.policy_view()), road, ev, params)
    assert np.isfinite(m["return"])
    print(f"  Q6 warm start = BC logits; separate value head; checkpoint round-trip ({path.stat().st_size} B)")


# ----------------------------------------------------------------------------- Q7
def check_ppo_learns_synthetic() -> None:
    road, tr, ev, params = P.synthetic_world(seed=0, n_train=24, n_eval=16, max_steps=60)
    init = P.MLPPolicy(seed=0)
    before = P.evaluate(P.policy_actor(init), road, ev, params)["return"]
    res = Q.train_ppo(road, tr, params, init_policy=init, seed=0, iters=40, horizon=64, epochs=4, lr=1e-3)
    after = P.evaluate(P.policy_actor(res["ac"].policy_view()), road, ev, params)["return"]
    assert after > before + 2.0, (before, after)
    print(f"  Q7 PPO improves synthetic eval return: {before:.2f} -> {after:.2f}")


def main() -> int:
    import tempfile
    t = time.perf_counter()
    check_deterministic_seed()
    check_fuzzed_obs()
    check_gae_oracle()
    check_loss_gradient()
    with tempfile.TemporaryDirectory() as d:
        check_warm_start_and_checkpoint(Path(d))
    check_ppo_learns_synthetic()
    print(f"test_raster_ppo: OK ({time.perf_counter() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
