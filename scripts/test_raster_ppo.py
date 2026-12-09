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

import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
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
    # actor-critic checkpoint: round trip with a non-default architecture; bad files rejected
    ac = Q.ActorCritic(P.MLPPolicy(hidden=(8,), seed=1), value_hidden=(5, 6), seed=2)
    with tempfile.TemporaryDirectory() as d:
        pth = Path(d) / "ac.npz"
        ac.save(pth)
        ld = Q.ActorCritic.load(pth)
        assert _same_sd(ld.state_dict(), ac.state_dict())
        assert tuple(ld.actor.hidden) == (8,) and tuple(ld.value_net.hidden) == (5, 6)
        sd = ac.state_dict()
        bad = dict(sd); bad["vW0"] = bad["vW0"].copy(); bad["vW0"][0, 0] = np.nan
        np.savez(Path(d) / "nan.npz", **bad)
        bad2 = dict(sd); bad2["junk"] = np.zeros(1)
        np.savez(Path(d) / "extra.npz", **bad2)
        (Path(d) / "garbage.npz").write_bytes(b"not a zip")
        for f in ("nan.npz", "extra.npz", "garbage.npz"):
            try:
                Q.ActorCritic.load(Path(d) / f)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad checkpoint {f} accepted")
    print("  Q1 deterministic seed: same seed bit-identical, other seed differs, init policy untouched; "
          "actor-critic checkpoint round trip; NaN/extra-key/garbage checkpoints rejected")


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
    # fuzzed advantages / returns / old log-probs straight into the loss (no update-level sanitising)
    Xd = rng.normal(size=(64, P.FEAT_DIM))
    ad = rng.integers(0, P.N_ACTIONS, 64)
    _, lpd, _ = ac.logp_value(Xd, ad)
    advd, retd = rng.normal(size=64), rng.normal(size=64)
    l0, g0 = Q.ppo_loss_and_grads(ac, Xd, ad, lpd, advd, retd, ent_coef=0.01)
    for arr in (advd, retd, lpd):
        arr[::5] = np.nan
        arr[1::5] = np.inf
        arr[2::5] = -np.inf
    l1, g1 = Q.ppo_loss_and_grads(ac, Xd, ad, lpd, advd, retd, ent_coef=0.01)
    clean = lambda z: np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)  # noqa: E731
    l2, g2 = Q.ppo_loss_and_grads(ac, Xd, ad, clean(lpd), clean(advd), clean(retd), ent_coef=0.01)
    assert np.isfinite(l1) and all(np.all(np.isfinite(v)) for v in g1.values()), "loss/grads non-finite on fuzzed inputs"
    assert l1 == l2 and all(np.array_equal(g1[k], g2[k]) for k in g1), "fuzzed inputs != same inputs with NaN/inf -> 0"
    # non-finite gradients handed straight to Adam leave the parameters finite
    ac3 = Q.ActorCritic(P.MLPPolicy(hidden=(8,), seed=0), value_hidden=(8,), seed=0)
    prm = ac3._params()
    opt = Q._Adam(prm, 1e-3, 0.5)
    for bad in (np.nan, np.inf, -np.inf):
        g = {k: np.full_like(v, bad) for k, v in prm.items()}
        opt.step(prm, g)
        assert all(np.all(np.isfinite(v)) for v in prm.values()), f"Adam step with {bad} grads diverged"
    print("  Q2 fuzzed obs: actions/logp/values finite on 300 hypothesis cases; 20 updates on fuzzed batch finite; "
          "Adam with NaN/inf grads keeps params finite")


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


# ----------------------------------------------------------------------------- Q8
def check_rollout_accounting() -> None:
    pts = [(float(x), 0.0, 0.0) for x in np.linspace(-50.0, 600.0, 66)]
    road = S.RoadIndex([S.road_from_centerline(pts, 4.0)])
    params = S.SimParams(max_steps=5)
    sc = S.Scenario(ego=(0.0, -2.0, 0.0, 0.0, 8.0), goals=np.array([[400.0, -2.0, 0.0]]))
    ac = Q.ActorCritic(seed=0)
    ac.value_net.W[-1][...] = 0.0
    ac.value_net.b[-1][...] = 2.0                      # constant value 2
    env = S.BatchSim(road, 1, params)
    env.reset_all([sc])
    ro = Q.collect_rollout(ac, env, [sc], 5, np.random.default_rng(0))
    assert len(ro["ep_returns"]) == 1, ro["ep_returns"]
    first_end = int(np.argmax(ro["END"][:, 0]))
    assert ro["END"][first_end, 0] and first_end >= 1
    assert abs(ro["ep_returns"][0] - float(ro["R"][: first_end + 1, 0].sum())) < 1e-9, \
        (ro["ep_returns"], ro["R"][:, 0])
    # the sim's post-done observation of the finished episode is the state PPO bootstraps from
    assert np.allclose(ro["VN"], 2.0)
    # several slots with different episode lengths: oracle count of newly ended episodes
    road, tr, ev, params = _small_world()
    env = S.BatchSim(road, len(tr), params)
    env.reset_all(tr)
    ro = Q.collect_rollout(ac, env, tr, 80, np.random.default_rng(1))
    ended = ro["END"]
    T, N = ended.shape
    done_since = np.zeros(N, bool)
    n_expect = 0
    for t in range(T):
        if t > 0 and np.logical_or.accumulate(ended[:t], axis=0)[-1].all():
            done_since[:] = False                      # whole batch was reset before step t
        n_expect += int((ended[t] & ~done_since).sum())
        done_since |= ended[t]
    assert len(ro["ep_returns"]) == n_expect, (len(ro["ep_returns"]), n_expect)
    assert n_expect >= len(tr)
    print(f"  Q8 rollout accounting: episode return = sum of step rewards; {n_expect} episodes counted "
          "only on newly ended slots")


# ----------------------------------------------------------------------------- Q9
def _logsm(lg):
    z = lg - lg.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def check_update_options() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, P.FEAT_DIM))
    base = Q.ActorCritic(P.MLPPolicy(hidden=(16, 16), seed=1), seed=1)
    a, lp, _ = base.sample(X, rng)
    adv, ret = rng.normal(size=300), rng.normal(size=300)

    def fresh():
        return Q.ActorCritic(P.MLPPolicy(hidden=(16, 16), seed=1), seed=1)

    big, one, five = fresh(), fresh(), fresh()
    r1 = Q.ppo_update(big, X, a, lp, adv, ret, epochs=5, batch=300, rng=np.random.default_rng(0), lr=0.5,
                      target_kl=1e-4)
    Q.ppo_update(one, X, a, lp, adv, ret, epochs=1, batch=300, rng=np.random.default_rng(0), lr=0.5)
    Q.ppo_update(five, X, a, lp, adv, ret, epochs=5, batch=300, rng=np.random.default_rng(0), lr=0.5)
    _, lp1, _ = big.logp_value(X, a)
    assert abs(r1["kl"] - float(np.mean(lp - lp1))) < 1e-12, "kl != mean(old_logp - new_logp)"
    assert r1["kl"] > 1e-4, "setup: lr too small to exceed target_kl"
    assert _same_sd(big.state_dict(), one.state_dict()), "target_kl did not stop after the first epoch"
    assert not _same_sd(big.state_dict(), five.state_dict())
    # fuzzed advantages: one NaN/inf must act exactly like a 0 *before* advantage normalisation
    # (without sanitising, a single NaN would make every normalised advantage NaN)
    clean = lambda z: np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)  # noqa: E731
    advf = adv.copy()
    advf[::9] = np.nan
    advf[1::9] = np.inf
    fa, fb = fresh(), fresh()
    Q.ppo_update(fa, X, a, lp, advf, ret, epochs=2, batch=100, rng=np.random.default_rng(0))
    Q.ppo_update(fb, X, a, lp, clean(advf), ret, epochs=2, batch=100, rng=np.random.default_rng(0))
    assert _same_sd(fa.state_dict(), fb.state_dict()), "fuzzed advantages changed the update"
    fc = fresh()
    Q.ppo_update(fc, X, a, lp, adv, ret, epochs=2, batch=100, rng=np.random.default_rng(0))
    assert not _same_sd(fb.state_dict(), fc.state_dict()), "setup: fuzz positions carry signal"
    # BC anchor: gradient vs finite differences
    ac = fresh()
    lab = rng.integers(0, P.N_ACTIONS, 300)
    kw = dict(clip=0.2, vf_coef=0.5, ent_coef=0.01, bc_coef=0.7, bc_labels=lab)
    _, g = Q.ppo_loss_and_grads(ac, X, a, lp, adv, ret, **kw)
    eps, worst = 1e-6, 0.0
    sd = ac.state_dict()
    for k in [k for k in g if k[0] == "p"]:
        arr = sd[k]
        for idx in np.ndindex(arr.shape):
            o = arr[idx]
            arr[idx] = o + eps
            ac.load_state_dict(sd)
            lpp, _ = Q.ppo_loss_and_grads(ac, X, a, lp, adv, ret, **kw)
            arr[idx] = o - eps
            ac.load_state_dict(sd)
            lmm, _ = Q.ppo_loss_and_grads(ac, X, a, lp, adv, ret, **kw)
            arr[idx] = o
            ac.load_state_dict(sd)
            num = (lpp - lmm) / (2 * eps)
            worst = max(worst, abs(num - g[k][idx]) / max(1.0, abs(num)))
    assert worst < 1e-5, worst
    ce0 = float(np.mean(-_logsm(ac.logits(X))[np.arange(300), lab]))
    an = fresh()
    Q.ppo_update(an, X, a, lp, np.zeros(300), np.zeros(300), epochs=20, batch=300, rng=np.random.default_rng(0),
                 lr=1e-2, bc_coef=1.0, bc_labels=lab, vf_coef=0.0)
    ce1 = float(np.mean(-_logsm(an.logits(X))[np.arange(300), lab]))
    assert ce1 < ce0 - 0.2, (ce0, ce1)
    print(f"  Q9 update options: target_kl stops after one epoch; kl = mean(old_logp - new_logp); "
          f"BC anchor grad ok ({worst:.1e}), anchored CE {ce0:.2f} -> {ce1:.2f}")


# ----------------------------------------------------------------------------- Q10
def check_value_warmup() -> None:
    road, tr, ev, params = _small_world()
    r3 = Q.train_ppo(road, tr, params, seed=0, iters=3, horizon=16, epochs=1, value_warmup=3)
    r0 = Q.train_ppo(road, tr, params, seed=0, iters=3, horizon=16, epochs=1, value_warmup=0)
    assert len(r3["log"]) == 4 and sum(bool(x.get("value_warmup")) for x in r3["log"]) == 1, len(r3["log"])
    assert len(r0["log"]) == 3 and not any(x.get("value_warmup") for x in r0["log"])
    env = S.BatchSim(road, len(tr), params)
    env.reset_all(tr)
    ac0 = Q.ActorCritic(seed=0)
    ro = Q.collect_rollout(ac0, env, tr, 16, np.random.default_rng(0))
    adv, ret = Q.gae(ro["R"], ro["V"], ro["VN"], ro["TERM"], ro["END"], 0.99, 0.95)
    X = ro["X"].reshape(-1, P.FEAT_DIM)
    e0 = float(np.mean((ac0.value(X) - ret.reshape(-1)) ** 2))
    Q._fit_value(ac0, X, ret.reshape(-1), 30, 1e-2, 0)
    e1 = float(np.mean((ac0.value(X) - ret.reshape(-1)) ** 2))
    assert e1 < 0.8 * e0, (e0, e1)
    print(f"  Q10 value warmup: one extra warm-up iteration, 3 PPO iterations kept; critic MSE {e0:.2f} -> {e1:.2f}")


# ----------------------------------------------------------------------------- R1-R4 (resume)
_KW = dict(horizon=16, epochs=2, batch=256, lr=1e-3)


def _train_state_equal(a: dict, b: dict) -> bool:
    if a["iter"] != b["iter"] or a["opt"]["t"] != b["opt"]["t"] or a["rng"] != b["rng"]:
        return False
    if not _same_sd(a["ac"], b["ac"]):
        return False
    if not all(np.array_equal(a["opt"]["m"][k], b["opt"]["m"][k]) and np.array_equal(a["opt"]["v"][k], b["opt"]["v"][k])
               for k in a["opt"]["m"]):
        return False
    return all(np.array_equal(a["env"][k], b["env"][k]) for k in a["env"])


def check_resume_matches_continuous() -> None:
    road, tr, ev, params = _small_world()
    bc = P.MLPPolicy(seed=5)
    full = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=4, **_KW)
    with tempfile.TemporaryDirectory() as d:
        a = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=2, **_KW)
        pth = Path(d) / "state.npz"
        Q.save_train_state(pth, a["state"])
        assert pth.stat().st_size < 50 * 2**20
        st = Q.load_train_state(pth)
        # chained segment: seed argument is ignored on resume (the saved rng stream continues)
        b = Q.train_ppo(road, tr, params, init_policy=None, seed=99, iters=2, resume=st, **_KW)
        # a second hop through the file must also stay on the continuous trajectory
        c0 = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=3, **_KW)
        c1 = Q.train_ppo(road, tr, params, init_policy=None, iters=1, resume=c0["state"], **_KW)
    assert _same_sd(full["ac"].state_dict(), b["ac"].state_dict()), "2+2 resumed != 4 continuous (weights)"
    assert _same_sd(full["ac"].state_dict(), c1["ac"].state_dict()), "3+1 resumed != 4 continuous (weights)"
    assert _train_state_equal(full["state"], b["state"]), "2+2 resumed != 4 continuous (optimizer/rng/env state)"
    assert [r["iter"] for r in b["log"]] == [2, 3], [r["iter"] for r in b["log"]]
    assert [r["mean_return"] for r in full["log"][2:]] == [r["mean_return"] for r in b["log"]], "rollout stats differ"
    assert full["state"]["iter"] == 4 and a["state"]["iter"] == 2
    # the loaded state was not modified in place by the resumed run
    assert st["iter"] == 2 and a["state"]["iter"] == 2 and c0["state"]["iter"] == 3
    # BC anchor (frozen BC policy) travels with the state; value_warmup is ignored on resume
    kw2 = dict(_KW, bc_coef=0.5)
    fa = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=3, **kw2)
    pa = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=1, **kw2)
    with tempfile.TemporaryDirectory() as d:
        Q.save_train_state(Path(d) / "a.npz", pa["state"])
        sa = Q.load_train_state(Path(d) / "a.npz")
    assert sa["anchor"] is not None
    ra = Q.train_ppo(road, tr, params, init_policy=None, iters=2, resume=sa, value_warmup=3, **kw2)
    assert _same_sd(fa["ac"].state_dict(), ra["ac"].state_dict()), "resume with BC anchor != continuous"
    assert [r["iter"] for r in ra["log"]] == [1, 2] and not any(r.get("value_warmup") for r in ra["log"]), ra["log"]
    print("  R1 resume: 2+2 and 3+1 segments are bit-identical to 4 continuous iterations "
          "(weights, Adam moments, rng, env state, log iters); BC anchor resumes; value_warmup ignored on resume")


def check_resume_guards() -> None:
    road, tr, ev, params = _small_world()
    bc = P.MLPPolicy(seed=5)
    a = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=1, **_KW)
    st = a["state"]
    # hyper-parameters must match the saved config
    for kw in (dict(lr=2e-3), dict(horizon=8), dict(gamma=0.9), dict(clip=0.3), dict(epochs=3)):
        args = dict(_KW)
        args.update(kw)
        try:
            Q.train_ppo(road, tr, params, init_policy=None, iters=1, resume=st, **args)
        except ValueError as e:
            assert "config" in str(e), e
        else:
            raise AssertionError(f"resume accepted changed config {kw}")
    # scenario count must match
    try:
        Q.train_ppo(road, tr[:5], params, init_policy=None, iters=1, resume=st, **_KW)
    except ValueError:
        pass
    else:
        raise AssertionError("resume accepted a different number of scenarios")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        good = d / "good.npz"
        Q.save_train_state(good, st)
        with np.load(good, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}

        def bad(name, mod):
            m = dict(arrs)
            mod(m)
            np.savez(d / name, **m)
            try:
                Q.load_train_state(d / name)
            except ValueError:
                return
            raise AssertionError(f"bad train state {name} accepted")

        def nan_w(m):
            k = next(k for k in m if k.startswith("ac.pW0"))
            m[k] = m[k].copy()
            m[k][0, 0] = np.nan

        def nan_adam(m):
            k = next(k for k in m if k.startswith("optm."))
            m[k] = m[k].copy()
            m[k].flat[0] = np.inf

        bad("nan_w.npz", nan_w)
        bad("nan_adam.npz", nan_adam)
        bad("no_rng.npz", lambda m: m.pop("rng"))
        bad("bad_rng.npz", lambda m: m.__setitem__("rng", np.array("{not json")))
        bad("no_env.npz", lambda m: m.pop("env.x"))
        bad("extra.npz", lambda m: m.__setitem__("junk", np.zeros(1)))
        bad("neg_iter.npz", lambda m: m.__setitem__("iter", np.array(-1)))
        bad("neg_opt_t.npz", lambda m: m.__setitem__("opt_t", np.array(-1)))
        bad("cfg_missing_key.npz", lambda m: m.__setitem__("config", np.array(json.dumps(
            {k: v for k, v in st["config"].items() if k != "lr"}))))
        bad("cfg_extra_key.npz", lambda m: m.__setitem__("config", np.array(json.dumps(dict(st["config"], junk=1)))))
        bad("optv_missing.npz", lambda m: m.pop(next(k for k in m if k.startswith("optv."))))
        bad("optm_shape.npz", lambda m: m.__setitem__("optm.pW0", m["optm.pW0"][:2]))

        def nan_env(m):
            m["env.x"] = m["env.x"].copy()
            m["env.x"][0] = np.nan

        bad("nan_env.npz", nan_env)
        bad("env_shape.npz", lambda m: m.__setitem__("env.psi", m["env.psi"][:-1]))
        bad("bad_anchor.npz", lambda m: m.__setitem__("anchor.W0", np.zeros((2, 2))))
        bad("bad_cfg.npz", lambda m: m.__setitem__("config", np.array("[1, 2]")))
        (d / "garbage.npz").write_bytes(b"not a zip")
        try:
            Q.load_train_state(d / "garbage.npz")
        except ValueError:
            pass
        else:
            raise AssertionError("garbage train state accepted")
        try:
            Q.load_train_state(d / "missing.npz")
        except ValueError:
            pass
        else:
            raise AssertionError("missing train state accepted")
    print("  R2 resume guards: changed hyper-parameters / scenario count / NaN weights / NaN Adam / bad rng, "
          "env, iter, config / garbage file all rejected")


def check_resume_script() -> None:
    """End to end: scripts/train_raster_ppo.py --state / --resume, 2+2 iterations == 4 iterations."""
    import subprocess
    bc = P.MLPPolicy(seed=3)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        bc.save(d / "bc.npz")
        base = [sys.executable, str(ROOT / "scripts" / "train_raster_ppo.py"), "--synthetic", "--world-seed", "0",
                "--bc", str(d / "bc.npz"), "--rollout", "16", "--epochs", "2", "--batch", "256", "--lr", "1e-3",
                "--skip-baselines", "--eval-every", "0", "--max-steps", "40"]
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")

        def run(args, out):
            r = subprocess.run(base + args + ["--out-dir", str(d / out)], capture_output=True, text=True, env=env,
                               timeout=300, cwd=str(ROOT))
            assert r.returncode == 0, (args, r.stdout[-800:], r.stderr[-1500:])
            return r.stdout

        run(["--iters", "4", "--seed", "7", "--state", str(d / "full_state.npz")], "full")
        run(["--iters", "2", "--seed", "7", "--state", str(d / "seg.npz")], "seg1")
        o2 = run(["--iters", "2", "--seed", "7", "--state", str(d / "seg.npz"), "--resume"], "seg2")
        full = Q.ActorCritic.load(d / "full" / "ppo_final.npz")
        seg = Q.ActorCritic.load(d / "seg2" / "ppo_final.npz")
        assert _same_sd(full.state_dict(), seg.state_dict()), "script 2+2 != 4 continuous"
        assert "segment" in o2 and '"iter_total": 4' in o2, o2[-600:]
        # --table: one line per segment split (+ held-out evals at --eval-every), snapshots next to them
        tb = d / "tab.jsonl"
        run(["--iters", "2", "--seed", "7", "--state", str(d / "t.npz"), "--table", str(tb), "--eval-every", "2"],
            "tab1")
        lines = [json.loads(x) for x in tb.read_text().splitlines()]
        kinds = [(x["kind"], x["split"], x["iter_total"]) for x in lines]
        assert kinds == [("heldout", "eval", 2), ("segment", "eval", 2), ("segment", "train", 2)], kinds
        assert all(x["seed"] == 7 for x in lines) and (d / "tab1" / "ppo_it0002.npz").is_file()
        for k in ("return", "goals", "progress_m", "collision", "offroad"):
            assert k in lines[1], k
        # --world-seed picks the world, --seed does not: iters 0 evaluates the BC copy on the held-out world
        def ev0(world, seed):
            out = run(["--iters", "0", "--seed", str(seed), "--world-seed", str(world)], f"w{world}_{seed}")
            seg = [json.loads(x[len("segment "):]) for x in out.splitlines() if x.startswith("segment ")]
            return [x["return"] for x in seg]
        assert ev0(0, 1) == ev0(0, 2), "PPO seed changed the world"
        assert ev0(0, 1) != ev0(1, 1), "world seed did not change the world"
        # --shape-progress / --shape-goal reach the trainer (training-only), and are part of the resume config
        sh = ["--shape-progress", "0.05", "--shape-goal", "1.0"]
        o_sh = run(["--iters", "2", "--seed", "7", "--state", str(d / "sh.npz")] + sh, "sh1")
        assert '"training_only": true' in o_sh, o_sh[-500:]
        a_sh = Q.ActorCritic.load(d / "sh1" / "ppo_final.npz")
        a_pl = Q.ActorCritic.load(d / "seg1" / "ppo_final.npz")           # same seed, 2 iterations, unshaped
        assert not _same_sd(a_sh.state_dict(), a_pl.state_dict()), "script shaping flags had no effect"
        r = subprocess.run(base + ["--iters", "1", "--seed", "7", "--state", str(d / "sh.npz"), "--resume"],
                           capture_output=True, text=True, env=env, timeout=120, cwd=str(ROOT))
        assert r.returncode != 0 and "config" in r.stderr, (r.returncode, r.stderr[-400:])
        run(["--iters", "1", "--seed", "7", "--state", str(d / "sh.npz"), "--resume"] + sh, "sh2")
        # --resume without a state file must fail loudly instead of silently starting over
        r = subprocess.run(base + ["--iters", "1", "--state", str(d / "nope.npz"), "--resume"], capture_output=True,
                           text=True, env=env, timeout=120, cwd=str(ROOT))
        assert r.returncode == 2 and "--resume needs an existing --state" in r.stderr, (r.returncode, r.stderr[-300:])
    print("  R3 script: --state/--resume 2+2 iterations == 4 continuous; --resume without a state file fails")


# ----------------------------------------------------------------------------- T1-T4 (training-only shaping)
def _rec_env_class():
    class RecEnv(S.BatchSim):
        def step(self, a):
            before = self.odo.copy()
            out = super().step(a)
            self.rec.append((before, self.odo.copy(), out[4]["goals_reached"].copy(), out[1].copy()))
            return out
    return RecEnv


def check_shaping_reward_oracle() -> None:
    pts = [(float(x), 0.0, 0.0) for x in np.linspace(-50.0, 900.0, 96)]
    road = S.RoadIndex([S.road_from_centerline(pts, 4.0)])
    params = S.SimParams(max_steps=40)
    goals = np.array([[12.0 * (i + 1), -2.0, 0.0] for i in range(10)])
    scs = [S.Scenario(ego=(0.0, -2.0, 0.0, 0.0, 12.0), goals=goals),
           S.Scenario(ego=(0.0, -2.0, 0.0, 0.0, 3.0), goals=goals)]
    ac = Q.ActorCritic(seed=0)
    RecEnv = _rec_env_class()
    for wp, wg in ((0.0, 0.0), (0.02, 0.0), (0.0, 0.5), (0.05, 1.5)):
        env = RecEnv(road, 2, params)
        env.rec = []
        env.reset_all(scs)
        ro = Q.collect_rollout(ac, env, scs, 12, np.random.default_rng(0), shape_progress_w=wp, shape_goal_w=wg)
        assert "RS" in ro and ro["RS"].shape == ro["R"].shape
        assert len(env.rec) == 12
        tot_goals = 0
        for t, (o0, o1, gr, r) in enumerate(env.rec):
            exp = r + wp * (o1 - o0) + wg * gr
            assert np.allclose(ro["RS"][t], exp, atol=1e-12), (wp, wg, t, ro["RS"][t], exp)
            assert np.array_equal(ro["R"][t], r), "unshaped reward column changed"
            tot_goals += int(gr.sum())
        if wg:
            assert tot_goals >= 1, "setup: no goal reached, goal term untested"
        if wp == 0.0 and wg == 0.0:
            assert np.array_equal(ro["RS"], ro["R"]), "zero weights must leave the reward identical"
    print("  T1 shaping oracle: RS = R + w_progress * metres driven + w_goal * goals reached each step; "
          "R (the sim reward) untouched; zero weights -> RS == R")


def check_shaping_training_only() -> None:
    road, tr, ev, params = _small_world()
    bc = P.MLPPolicy(seed=5)
    kw = dict(horizon=16, epochs=2, batch=256, lr=1e-3)
    plain = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=3, **kw)
    zero = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=3, shape_progress_w=0.0, shape_goal_w=0.0, **kw)
    shaped = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=3, shape_progress_w=0.05, shape_goal_w=1.0, **kw)
    assert _same_sd(plain["ac"].state_dict(), zero["ac"].state_dict()), "zero shaping changed training"
    assert not _same_sd(plain["ac"].state_dict(), shaped["ac"].state_dict()), "shaping had no effect on training"
    # logged rollout return is the unshaped sim return: iteration 0 acts with the same (BC) actor and the same
    # rng, so it must be identical with or without shaping
    assert plain["log"][0]["mean_return"] == shaped["log"][0]["mean_return"], "logged return includes shaping"
    # shaping weights are part of the resume config
    try:
        Q.train_ppo(road, tr, params, init_policy=None, iters=1, resume=shaped["state"], **kw)
    except ValueError as e:
        assert "config" in str(e)
    else:
        raise AssertionError("resume accepted a run without the saved shaping weights")
    # each weight is checked on its own: goal-only and progress-only shaped states
    for wp, wg in ((0.0, 1.0), (0.05, 0.0)):
        one = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=1, shape_progress_w=wp, shape_goal_w=wg, **kw)
        for wp2, wg2 in ((0.0, 0.0), (wp, wg + 0.5), (wp + 0.01, wg)):
            try:
                Q.train_ppo(road, tr, params, init_policy=None, iters=1, resume=one["state"], shape_progress_w=wp2,
                            shape_goal_w=wg2, **kw)
            except ValueError as e:
                assert "config" in str(e)
            else:
                raise AssertionError(f"resume accepted shaping ({wp2}, {wg2}) on a ({wp}, {wg}) state")
    again = Q.train_ppo(road, tr, params, init_policy=None, iters=1, resume=shaped["state"],
                        shape_progress_w=0.05, shape_goal_w=1.0, **kw)
    full = Q.train_ppo(road, tr, params, init_policy=bc, seed=3, iters=4, shape_progress_w=0.05, shape_goal_w=1.0, **kw)
    assert _same_sd(again["ac"].state_dict(), full["ac"].state_dict()), "shaped 3+1 resume != 4 continuous"
    print("  T2 shaping is training-only: zero weights == unshaped training bit for bit; logged return unshaped; "
          "weights in the resume config; shaped 3+1 == 4")


def check_env_state_covers_step() -> None:
    """The resumable env state must name every per-slot array BatchSim.step assigns (drift guard)."""
    import inspect
    import re
    assigned = set()
    for line in inspect.getsource(S.BatchSim.step).splitlines():
        m = re.match(r"\s*((?:self\.\w+(?:,\s*)?)+)\s*=[^=]", line)
        if m:
            assigned |= set(re.findall(r"self\.(\w+)", m.group(1)))
    expect = {"x", "y", "z", "psi", "v", "al", "at", "de", "k", "done", "gi", "odo", "odo_stop"}
    assert assigned == expect, (sorted(assigned ^ expect))
    assert set(Q._ENV_DYN) == expect, sorted(set(Q._ENV_DYN) ^ expect)
    road, tr, ev, params = _small_world()
    env = S.BatchSim(road, len(tr), params)
    env.reset_all(tr)
    env.odo_stop[:] = np.arange(len(tr)) + 0.5
    env.gi[:] = 1
    st = Q._env_state(env)
    env2 = S.BatchSim(road, len(tr), params)
    env2.reset_all(tr)
    Q._set_env_state(env2, st)
    for a in expect:
        assert np.array_equal(getattr(env, a), getattr(env2, a)), a
    print("  T3 env state names every array BatchSim.step assigns; round trip restores them (odo_stop, gi, ...)")


# pins of the eval metric code (policy.evaluate / policy._run / sim reward step), taken at head 9d21b62
_EVAL_PINS = {"evaluate": "fa437aee95d3fb04", "_run": "a69542d7823a4c2f", "BatchSim.step": "3847226ab97e78ad",
              "random_actor": "5e25513fe51c1535", "policy_actor": "9cdb8e30ba742fed", "_Actor": "89c5336bc08ae3e5"}
_EVAL_PIN_METRICS = {"episodes": 8, "return": -15.618599953, "offroad": 0.875, "collision": 0.0, "goals": 0.0,
                     "route_done": 0.0, "steps": 11.75, "progress_m": 18.954153773, "r_goal": 0.0, "r_event": -2.625,
                     "r_lane": -12.721394366, "r_comfort": -0.275, "r_motion": 0.002794412}


def check_eval_metric_unchanged() -> None:
    """The eval metric must stay as it was: source pins of evaluate/_run/reward step/actors and a pinned
    numeric result of evaluate() (random actor, fixed small world). Shaping lives in ppo.py only."""
    import hashlib
    import inspect
    objs = {"evaluate": P.evaluate, "_run": P._run, "BatchSim.step": S.BatchSim.step,
            "random_actor": P.random_actor, "policy_actor": P.policy_actor, "_Actor": P._Actor}
    got = {k: hashlib.sha256(inspect.getsource(v).encode()).hexdigest()[:16] for k, v in objs.items()}
    assert got == _EVAL_PINS, {k: (got[k], _EVAL_PINS[k]) for k in got if got[k] != _EVAL_PINS[k]}
    road, tr, ev, params = _small_world()
    m = P.evaluate(P.random_actor(seed=1), road, tr, params)
    assert set(m) == set(_EVAL_PIN_METRICS), sorted(set(m) ^ set(_EVAL_PIN_METRICS))
    for k, v in _EVAL_PIN_METRICS.items():
        assert abs(m[k] - v) < 1e-6, (k, m[k], v)
    # evaluate's return is the plain sum of the sim reward terms (no shaping term can hide in it)
    assert abs(m["return"] - sum(m[f"r_{t}"] for t in S.TERM_NAMES)) < 1e-9
    # ppo.py never writes into the eval path: no assignment to P.evaluate / P._run / S.BatchSim.step
    src = Path(Q.__file__).read_text()
    for bad in ("P.evaluate =", "P._run =", "S.BatchSim.step =", "monkeypatch"):
        assert bad not in src, bad
    print("  T4 eval metric unchanged: source pins of evaluate/_run/BatchSim.step/actors match; evaluate() on the "
          "pinned world gives the pinned numbers; return == sum of sim reward terms")


def main() -> int:
    t = time.perf_counter()
    check_deterministic_seed()
    check_fuzzed_obs()
    check_gae_oracle()
    check_loss_gradient()
    with tempfile.TemporaryDirectory() as d:
        check_warm_start_and_checkpoint(Path(d))
    check_ppo_learns_synthetic()
    check_rollout_accounting()
    check_update_options()
    check_value_warmup()
    check_resume_matches_continuous()
    check_resume_guards()
    check_resume_script()
    check_shaping_reward_oracle()
    check_shaping_training_only()
    check_env_state_covers_step()
    check_eval_metric_unchanged()
    print(f"test_raster_ppo: OK ({time.perf_counter() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
