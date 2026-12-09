#!/usr/bin/env python3
"""Offline CPU checks for ``python/raster/policy.py`` (Argus raster spec, phase 1 piece 4: tiny policy).

Invariants (written before the code):
P1  Features: ``obs_features`` maps a sim observation (batch or scalar env) to a finite
    (N, OBS_DIM) float64 array for ANY ego/goal values (NaN, +-inf, 1e300, zeros);
    wrong shapes raise ValueError.
P2  Actions: a policy returns int64 indices in [0, 12) for any input, logits are finite
    (hypothesis fuzz on raw feature rows incl. NaN/inf/huge/zero, untrained and trained).
P3  Determinism: same seed -> bitwise identical initial weights, identical BC training and
    identical eval metrics; a different seed gives different weights.
P4  Checkpoint: save -> load is bitwise lossless (weights and logits), the file is a plain
    npz (no pickle) under 50 MB; a corrupt / mismatched checkpoint raises ValueError.
P5  Backprop: the analytic cross-entropy gradient equals a finite-difference gradient.
P6  BC fits: a separable toy dataset is learned to 100% train accuracy; loss decreases.
P7  Expert: the lookahead expert never mutates the env it plans for, is deterministic,
    and returns valid actions for every slot (finished slots included).
P8  Eval: every metric is finite, rates lie in [0, 1]; same inputs -> same metrics.
P9  Learning (synthetic curvy roads, no /data needed): expert >> random, and BC+DAgger
    beats random on return, off-road rate and goals, and gets close to the expert.
P10 Road preview (policy input beyond the sim obs): on-road / lane-direction samples along the
    route and straight ahead match hand geometry; read-only on the env.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.raster import policy as P  # noqa: E402
from python.raster import sim as S  # noqa: E402


def _state(env: S.BatchSim) -> dict:
    return {k: np.array(v, copy=True) for k, v in vars(env).items() if isinstance(v, np.ndarray)}


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def _obs(n=4, rng=None):
    rng = rng or np.random.default_rng(0)
    return {"ego": rng.normal(size=(n, 8)), "goals": rng.normal(size=(n, 3, 3)) * 30,
            "goal_mask": (rng.random((n, 3)) > 0.3).astype(float), "pose": np.zeros((n, 4)),
            "step": np.zeros(n, np.int64)}


# ----------------------------------------------------------------------------- P1
def check_features() -> None:
    assert P.OBS_DIM == 27 and P.N_ACTIONS == S.N_ACTIONS == 12
    o = _obs(5)
    X = P.obs_features(o)
    assert X.shape == (5, P.OBS_DIM) and X.dtype == np.float64 and np.all(np.isfinite(X))
    # scalar env observation (RasterSim) -> one row, same numbers as the batch row
    o1 = {k: v[2] for k, v in o.items()}
    X1 = P.obs_features(o1)
    assert X1.shape == (1, P.OBS_DIM) and np.array_equal(X1[0], X[2])
    # masked goals carry no information: changing a masked goal leaves the features unchanged
    o2 = {k: np.array(v, copy=True) for k, v in o.items()}
    o2["goal_mask"][:, 2] = 0.0
    a = P.obs_features(o2)
    o2["goals"][:, 2] = 1e9
    assert np.array_equal(a, P.obs_features(o2))
    # garbage values stay finite and bounded
    for bad in (np.nan, np.inf, -np.inf, 1e300, -1e300, 0.0):
        ob = {k: np.array(v, copy=True) for k, v in o.items()}
        ob["ego"][:] = bad
        ob["goals"][:] = bad
        Y = P.obs_features(ob)
        assert np.all(np.isfinite(Y)) and np.all(np.abs(Y) <= P.FEATURE_CLIP), (bad, Y)
    # a sign-carrying feature keeps its sign under clipping (+inf -> +clip, -inf -> -clip)
    ob = {k: np.array(v, copy=True) for k, v in o.items()}
    ob["ego"][:, 0] = np.inf
    ob["ego"][:, 4] = -np.inf
    Y = P.obs_features(ob)
    assert np.all(Y[:, 0] == P.FEATURE_CLIP) and np.all(Y[:, 4] == -P.FEATURE_CLIP), Y[:, [0, 4]]
    # shape guards
    for bad in ({"ego": np.zeros((3, 7)), "goals": np.zeros((3, 3, 3)), "goal_mask": np.zeros((3, 3))},
                {"ego": np.zeros((3, 8)), "goals": np.zeros((3, 2, 3)), "goal_mask": np.zeros((3, 3))},
                {"ego": np.zeros((3, 8)), "goals": np.zeros((3, 3, 3)), "goal_mask": np.zeros((2, 3))},
                {"ego": np.zeros((3, 8)), "goals": np.zeros((3, 3, 3))}):
        try:
            P.obs_features(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad obs accepted: { {k: v.shape for k, v in bad.items()} }")
    pol = P.MLPPolicy(seed=0)
    for bad in (np.zeros((3, P.FEAT_DIM + 1)), np.zeros((2, 3, P.FEAT_DIM)), np.zeros(P.FEAT_DIM - 1)):
        try:
            pol.act(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad feature shape accepted: {bad.shape}")
    assert pol.act(np.zeros(P.FEAT_DIM)).shape == (1,)
    print("  P1 features: finite, bounded, sign-kept, mask honoured, scalar==batch row, shape guards")


# ----------------------------------------------------------------------------- P2
def check_action_validity_fuzz() -> None:
    from hypothesis import HealthCheck, given, settings, strategies as st
    from hypothesis.extra.numpy import arrays

    untrained = P.MLPPolicy(seed=1)
    trained = P.MLPPolicy(seed=2)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, P.FEAT_DIM))
    y = rng.integers(0, P.N_ACTIONS, 256)
    P.fit_bc(trained, X, y, epochs=3, seed=0)
    vals = st.one_of(st.floats(allow_nan=True, allow_infinity=True, width=64),
                     st.sampled_from([0.0, -0.0, 1e300, -1e300, np.nan, np.inf, -np.inf, 5e-324]))

    @settings(max_examples=300, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(arrays(np.float64, st.tuples(st.integers(1, 6), st.just(P.FEAT_DIM)), elements=vals))
    def prop(Xf):
        for pol in (untrained, trained):
            lg = pol.logits(Xf)
            assert lg.shape == (len(Xf), P.N_ACTIONS) and np.all(np.isfinite(lg)), lg
            a = pol.act(Xf)
            assert a.dtype == np.int64 and a.shape == (len(Xf),), a
            assert np.all((a >= 0) & (a < P.N_ACTIONS)), a

    prop()

    @settings(max_examples=150, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
    @given(arrays(np.float64, (3, 8), elements=vals), arrays(np.float64, (3, 3, 3), elements=vals),
           arrays(np.float64, (3, 3), elements=vals))
    def prop_obs(ego, goals, mask):
        X = P.obs_features({"ego": ego, "goals": goals, "goal_mask": mask})
        a = trained.act(np.concatenate([X, np.zeros((3, P.PREVIEW_DIM))], 1))
        assert a.shape == (3,) and np.all((a >= 0) & (a < P.N_ACTIONS))

    prop_obs()
    # sampling mode is valid too and seeded
    s1 = trained.act(X[:50], greedy=False, rng=np.random.default_rng(3))
    s2 = trained.act(X[:50], greedy=False, rng=np.random.default_rng(3))
    assert np.array_equal(s1, s2) and np.all((s1 >= 0) & (s1 < 12))
    print("  P2 actions valid on 300 + 150 hypothesis cases (NaN/inf/huge/zero), sampling seeded")


# ----------------------------------------------------------------------------- P3
def check_determinism() -> None:
    a, b, c = P.MLPPolicy(seed=7), P.MLPPolicy(seed=7), P.MLPPolicy(seed=8)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    assert any(not np.array_equal(sa[k], sc[k]) for k in sa if k.startswith("W"))
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, P.FEAT_DIM))
    y = (X[:, 0] > 0).astype(np.int64) * 5
    la = P.fit_bc(a, X, y, epochs=4, seed=3)
    lb = P.fit_bc(b, X, y, epochs=4, seed=3)
    assert la == lb
    sa, sb = a.state_dict(), b.state_dict()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    # different shuffle seed -> different trained weights
    d = P.MLPPolicy(seed=7)
    P.fit_bc(d, X, y, epochs=4, seed=4)
    assert any(not np.array_equal(sa[k], d.state_dict()[k]) for k in sa)
    # full pipeline determinism (synthetic world): train + eval twice with one seed
    road, train_s, eval_s, params = P.synthetic_world(seed=0, n_train=6, n_eval=4, max_steps=25)
    r1 = P.train_bc_dagger(road, train_s, params, seed=11, dagger_iters=1, epochs=3, horizon=3)
    r2 = P.train_bc_dagger(road, train_s, params, seed=11, dagger_iters=1, epochs=3, horizon=3)
    s1, s2 = r1["policy"].state_dict(), r2["policy"].state_dict()
    assert all(np.array_equal(s1[k], s2[k]) for k in s1)
    assert r1["log"] == r2["log"]
    e1 = P.evaluate(P.policy_actor(r1["policy"]), road, eval_s, params)
    e2 = P.evaluate(P.policy_actor(r2["policy"]), road, eval_s, params)
    assert e1 == e2, (e1, e2)
    print("  P3 seed -> identical init, BC, BC+DAgger weights and eval; other seed differs")


# ----------------------------------------------------------------------------- P4
def check_checkpoint() -> None:
    pol = P.MLPPolicy(seed=3, hidden=(32, 16))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(128, P.FEAT_DIM))
    P.fit_bc(pol, X, rng.integers(0, 12, 128), epochs=2, seed=0)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ckpt.npz"
        pol.save(f)
        assert f.is_file() and f.stat().st_size < 50 * 1024 * 1024, f.stat().st_size
        q = P.MLPPolicy.load(f)
        assert q.hidden == pol.hidden
        sa, sb = pol.state_dict(), q.state_dict()
        assert sa.keys() == sb.keys() and all(np.array_equal(sa[k], sb[k]) and sa[k].dtype == sb[k].dtype for k in sa)
        Z = np.vstack([X, np.full((1, P.FEAT_DIM), np.nan), np.full((1, P.FEAT_DIM), 1e300)])
        assert np.array_equal(pol.logits(Z), q.logits(Z))
        with np.load(f, allow_pickle=False) as z:   # plain arrays only
            assert set(z.files) >= {"W0", "b0", "meta"}
        # the default (deployed-size) policy checkpoint is far below 50 MB
        big = P.MLPPolicy(seed=0)
        big.save(Path(td) / "d.npz")
        assert (Path(td) / "d.npz").stat().st_size < 50 * 1024 * 1024
        assert big.n_params < 100_000, big.n_params
        # corrupt / mismatched checkpoints are refused
        sd = pol.state_dict()
        bad1 = {k: v for k, v in sd.items() if k != "W1"}
        bad2 = dict(sd, W0=sd["W0"][:, :-1])
        bad3 = dict(sd, W1=np.full_like(sd["W1"], np.nan))
        bad4 = dict(sd, meta=np.array([P.FEAT_DIM + 1, P.N_ACTIONS, 32, 16], np.int64))
        for i, bad in enumerate((bad1, bad2, bad3, bad4)):
            g = Path(td) / f"bad{i}.npz"
            np.savez(g, **bad)
            try:
                P.MLPPolicy.load(g)
            except ValueError:
                pass
            else:
                raise AssertionError(f"corrupt checkpoint {i} accepted")
    print(f"  P4 checkpoint round-trip bitwise, npz no-pickle, default policy {big.n_params} params; corrupt -> ValueError")


# ----------------------------------------------------------------------------- P5 / P6
def check_gradient() -> None:
    pol = P.MLPPolicy(seed=5, hidden=(7, 5))
    rng = np.random.default_rng(2)
    X = rng.normal(size=(9, P.FEAT_DIM))
    y = rng.integers(0, 12, 9)
    # random non-zero biases: with zero biases a row whose layer-1 units are all dead sits exactly
    # on a ReLU kink (pre-activation == 0.0), where finite differences are not a gradient
    sd = pol.state_dict()
    for k in sd:
        if k.startswith("b"):
            sd[k] = rng.normal(0.0, 0.3, sd[k].shape)
    pol.load_state_dict(sd)
    loss, grads = pol.loss_and_grads(X, y)
    sd = pol.state_dict()
    eps = 1e-6
    worst = 0.0
    for k in sorted(grads):
        W = sd[k]
        for idx in [tuple(rng.integers(0, s) for s in W.shape) for _ in range(6)]:
            old = W[idx]
            W[idx] = old + eps
            pol.load_state_dict(sd)
            lp, _ = pol.loss_and_grads(X, y)
            W[idx] = old - eps
            pol.load_state_dict(sd)
            lm, _ = pol.loss_and_grads(X, y)
            W[idx] = old
            pol.load_state_dict(sd)
            num = (lp - lm) / (2 * eps)
            err = abs(num - grads[k][idx]) / max(1e-6, abs(num) + abs(grads[k][idx]))
            worst = max(worst, err)
            assert err < 1e-5, (k, idx, num, grads[k][idx])
    # loss is mean cross-entropy: uniform logits -> log(12)
    z = P.MLPPolicy(seed=0, hidden=(4,))
    zd = {k: np.zeros_like(v) if k[0] in "Wb" else v for k, v in z.state_dict().items()}
    z.load_state_dict(zd)
    l0, _ = z.loss_and_grads(X, y)
    assert abs(l0 - math.log(12)) < 1e-12, l0
    print(f"  P5 backprop == finite differences (worst rel err {worst:.1e}); uniform loss == log 12")


def check_bc_fits() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, P.FEAT_DIM))
    y = (3 * (X[:, 0] > 0) + (X[:, 1] > 0.5) + (X[:, 1] > -0.5)).astype(np.int64)  # 6 classes, axis cuts
    pol = P.MLPPolicy(seed=0)
    acc0 = float(np.mean(pol.act(X) == y))
    losses = P.fit_bc(pol, X, y, epochs=60, seed=0)
    acc = float(np.mean(pol.act(X) == y))
    assert all(np.isfinite(losses)) and losses[-1] < 0.5 * losses[0], losses[::10]
    assert acc >= 0.98, (acc0, acc)
    # labels outside [0,12) or mismatched lengths are refused
    for Xb, yb in ((X, np.full(600, 12)), (X, np.full(600, -1)), (X, y[:-1]), (X[:, :-1], y)):
        try:
            P.fit_bc(pol, Xb, yb, epochs=1)
        except ValueError:
            pass
        else:
            raise AssertionError("bad BC data accepted")
    print(f"  P6 BC: toy 6-class accuracy {acc0:.2f} -> {acc:.3f}, loss {losses[0]:.3f} -> {losses[-1]:.3f}")


# ----------------------------------------------------------------------------- P7
def check_expert() -> None:
    road, train_s, _, params = P.synthetic_world(seed=1, n_train=5, n_eval=1, max_steps=40)
    env = S.BatchSim(road, len(train_s), params)
    obs = env.reset_all(train_s)
    ex = P.LookaheadExpert(road, params, horizon=4)
    for _ in range(6):
        before = _state(env)
        a1 = ex(env)
        assert _same(before, _state(env)), "expert mutated the env"
        a2 = ex(env)
        assert np.array_equal(a1, a2)
        assert a1.dtype == np.int64 and a1.shape == (env.n,) and np.all((a1 >= 0) & (a1 < 12))
        obs, *_ = env.step(a1)
    # a finished slot still gets a valid action and nothing changes
    env.done[0] = True
    before = _state(env)
    a = ex(env)
    assert _same(before, _state(env)) and np.all((a >= 0) & (a < 12))
    # the scripted (obs-only) controller is valid on garbage too
    o = _obs(4)
    o["ego"][0] = np.nan
    o["goals"][1] = np.inf
    s = P.scripted_controller(o)
    assert s.dtype == np.int64 and np.all((s >= 0) & (s < 12))
    # planner picks the best first action: on a straight road at speed, never a hard swerve off it
    straight = S.RoadIndex([S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 600, 66)], 4.0)])
    sc = S.Scenario(ego=(0.0, -2.0, 0.0, 0.0, 15.0), goals=np.array([[60.0 + 40 * k, -2.0, 0.0] for k in range(10)]))
    e2 = S.BatchSim(straight, 1, params)
    e2.reset_all([sc])
    exp2 = P.LookaheadExpert(straight, params, horizon=6)
    off = False
    for _ in range(40):
        o, r, te, tr, info = e2.step(exp2(e2))
        off |= bool(info["events"]["offroad"][0])
        if te[0] or tr[0]:
            break
    assert not off and abs(e2.y[0] + 2.0) < 1.5, e2.y
    print("  P7 expert: no env mutation, deterministic, valid on finished slots; straight road kept in lane")


# ----------------------------------------------------------------------------- P8 / P9
def check_eval_and_learning() -> None:
    t0 = time.perf_counter()
    # 96 train spawns: with the 38-wide input (road preview), 24 spawns on 6 roads overfit (measured:
    # BC closed 45% of the gap at 24, 85% at 96; research/argus-policy/exp_syn2.log)
    road, train_s, eval_s, params = P.synthetic_world(seed=0, n_train=96, n_eval=16, max_steps=60)
    rnd = P.evaluate(P.random_actor(seed=0), road, eval_s, params)
    rnd2 = P.evaluate(P.random_actor(seed=0), road, eval_s, params)
    assert rnd == rnd2
    ex = P.evaluate(P.expert_actor(road, params, horizon=6), road, eval_s, params)
    res = P.train_bc_dagger(road, train_s, params, seed=0, dagger_iters=2, epochs=25, horizon=6)
    bc = P.evaluate(P.policy_actor(res["policy"]), road, eval_s, params)
    for m in (rnd, ex, bc):
        assert set(m) >= {"episodes", "return", "offroad", "collision", "goals", "route_done", "steps", "progress_m"}
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in m.values()), m
        for k in ("offroad", "collision", "route_done"):
            assert 0.0 <= m[k] <= 1.0, (k, m)
        assert m["episodes"] == len(eval_s)
    print(f"  random {rnd}\n  expert {ex}\n  bc     {bc}")
    # expert >> random; BC beats random on return, off-road and goals; BC near expert
    assert ex["return"] > rnd["return"] + 1.0 and ex["offroad"] < rnd["offroad"] and ex["goals"] > rnd["goals"] + 1.0
    assert bc["return"] > rnd["return"] and bc["offroad"] < rnd["offroad"] and bc["goals"] > rnd["goals"]
    gap = (ex["return"] - bc["return"]) / max(1e-9, ex["return"] - rnd["return"])
    assert gap <= 0.5, f"BC closes only {1 - gap:.0%} of the random->expert return gap"
    assert len(res["log"]) == 3 and all(math.isfinite(r["loss"]) for r in res["log"]), res["log"]
    assert res["log"][-1]["n_samples"] > res["log"][0]["n_samples"]   # DAgger aggregates
    print(f"  P8/P9 eval finite + learning: BC closes {1 - gap:.0%} of random->expert return gap "
          f"({time.perf_counter() - t0:.1f}s)")



# ----------------------------------------------------------------------------- P10
def check_preview() -> None:
    p = S.SimParams(max_steps=30)
    road = S.RoadIndex([S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 350, 41)], 4.0)])
    co = p.center_offset
    fwd_goals = np.array([[40.0 + 25 * k, -2.0, 0.0] for k in range(6)])
    back_goals = np.array([[-25.0 * k, -2.0, 0.0] for k in range(1, 3)])
    scs = [S.Scenario(ego=(0.0 - co, -2.0, 0.0, 0.0, 10.0), goals=fwd_goals),            # 0 right lane, along
           S.Scenario(ego=(30.0 + co, -2.0, 0.0, math.pi, 10.0), goals=back_goals),      # 1 right lane, against
           S.Scenario(ego=(335.0 - co, -2.0, 0.0, 0.0, 10.0)),                            # 2 near the road end, no goals
           S.Scenario(ego=(100.0 - co, 2.0, 0.0, 0.0, 10.0)),                             # 3 oncoming lane, along +x
           S.Scenario(ego=(0.0 - co, -2.0, 0.0, 0.0, 10.0), goals=np.array([[0.5, 30.0, 0.0]]))]  # 4 goal 30 m to the left, off the road
    env = S.BatchSim(road, len(scs), p)
    obs = env.reset_all(scs)
    before = _state(env)
    F = P.preview_features(env)
    assert _same(before, _state(env)), "preview mutated the env"
    m = len(P.PREVIEW_S)
    assert F.shape == (5, P.PREVIEW_DIM) and np.all(np.isfinite(F))
    on, cs, ahead = F[:, :m], F[:, m:2 * m], F[:, 2 * m:]
    assert np.all(on[0] == 1) and np.allclose(cs[0], 1.0) and np.all(ahead[0] == 1), F[0]
    assert np.all(on[1] == 1) and np.allclose(cs[1], -1.0) and np.all(ahead[1] == 1), F[1]
    # no goals -> route preview runs straight ahead: on-road until the end (x=350), off past it
    assert on[2].tolist() == [1.0, 1.0, 0.0, 0.0] and ahead[2].tolist() == [1.0, 1.0, 0.0], F[2]
    assert cs[2].tolist()[2:] == [0.0, 0.0] and cs[2][0] > 0.99
    # oncoming lane: every route point straight ahead is wrong-way
    assert np.allclose(cs[3], -1.0) and np.all(on[3] == 1), F[3]
    # route bends to a goal 30 m to the left: the 20 m and 35 m points leave the 8 m road
    assert on[4].tolist() == [1.0, 0.0, 0.0, 0.0] and ahead[4].tolist() == [1.0, 1.0, 1.0], F[4]
    X = P.env_features(env, obs)
    assert X.shape == (5, P.FEAT_DIM) and np.array_equal(X[:, :P.OBS_DIM], P.obs_features(obs))
    assert np.array_equal(X[:, P.OBS_DIM:], F)
    # after the first goal is reached the preview follows the next ones
    for _ in range(16):
        obs, *_ = env.step(np.full(5, 7))
    assert int(env.gi[0]) >= 1 and np.allclose(P.preview_features(env)[0, m:2 * m], 1.0)
    print("  P10 preview: along=+1, against/oncoming=-1, road end and off-route bends off-road, no env mutation")



# ----------------------------------------------------------------------------- r2 (mutation survivors)
def check_feature_values() -> None:
    """Every one of the 27 obs features against a hand computation."""
    ego = np.array([[12.0, -1.5, 2.0, 0.1, -0.8, 0.4, 1.0, 25.0], [3.0, 0.0, 0.0, 0.0, 0.0, -2.9, 0.0, 13.0]])
    goals = np.array([[[30.0, 8.0, 0.5], [60.0, 10.0, 0.0], [90.0, -4.0, 1.0]],
                      [[-5.0, -20.0, 0.0], [7.0, 7.0, 7.0], [1.0, 1.0, 1.0]]])
    mask = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    X = P.obs_features({"ego": ego, "goals": goals, "goal_mask": mask})
    for r in range(2):
        e, g, m = ego[r], goals[r], mask[r] > 0.5
        want = [e[0] / 20, e[1] / 5, e[2] / 4, e[3] / 0.55, e[4] / 5, e[5] / math.pi, e[6], e[7] / 30]
        for j in range(3):
            want += [g[j, c] / 50 if m[j] else 0.0 for c in range(3)]
        want += [float(v) for v in m]
        gx, gy = g[0, 0], g[0, 1]
        d = math.hypot(gx, gy)
        kap = 2 * gy / max(d * d, 4.0)
        want += [math.cos(e[5]), math.sin(e[5]), d / 50, math.cos(math.atan2(gy, gx)), math.sin(math.atan2(gy, gx)),
                 20 * kap, e[0] ** 2 * kap / 4]
        want = np.clip(want, -10, 10)
        assert np.allclose(X[r], want, rtol=0, atol=1e-12), (r, X[r] - want)
    mask0 = mask.copy(); mask0[:, 0] = 0.0
    X0 = P.obs_features({"ego": ego, "goals": goals, "goal_mask": mask0})
    assert np.all(X0[:, P.OBS_DIM - 5:] == 0.0) and np.all(X0[:, 8:11] == 0.0)   # no goal 0 -> no goal-0 features
    for bad_mask in (np.zeros((2, 1)), np.zeros((2, 3, 1))):
        try:
            P.obs_features({"ego": ego, "goals": goals, "goal_mask": bad_mask})
        except ValueError:
            pass
        else:
            raise AssertionError(f"mask shape {bad_mask.shape} accepted")
    print("  r2 feature values == hand computation (27 columns, 2 rows); mask (N,1) refused")


def check_scripted_controller() -> None:
    def obs(v, gx, gy, al=0.0, at=0.0, lim=30.0):
        return {"ego": np.array([[v, al, at, 0.0, 0.0, 0.0, 1.0, lim]]), "goals": np.array([[[gx, gy, 0.0]] * 3]),
                "goal_mask": np.array([[1.0, 1.0, 1.0]])}
    a = lambda o: int(P.scripted_controller(o)[0])  # noqa: E731
    assert a(obs(10.0, 20.0, 5.0)) % 3 == 2, "goal left -> +lat jerk"
    assert a(obs(10.0, 20.0, -5.0)) % 3 == 0, "goal right -> -lat jerk"
    assert a(obs(10.0, 40.0, 0.0)) % 3 == 1, "goal ahead -> no lat jerk"
    assert a(obs(0.0, 40.0, 0.0)) // 3 == 3, "standing, goal ahead -> accelerate"
    assert a(obs(30.0, 200.0, 0.0)) // 3 == 0, "30 m/s over the 20 m/s cap -> hard brake"
    assert a(obs(15.0, 200.0, 0.0, lim=15.0)) // 3 == 2, "at the limit -> hold"
    print("  r2 scripted controller: steer left/right/straight, accelerate, brake, hold")


def check_mlp_edges() -> None:
    pol = P.MLPPolicy(seed=0, hidden=(8,))
    sd = pol.state_dict()
    big = {k: (v * 1e3 if k.startswith("W") else v) for k, v in sd.items()}
    pol.load_state_dict(big)
    X = np.random.default_rng(0).normal(size=(20, P.FEAT_DIM)) * 5
    loss, grads = pol.loss_and_grads(X, np.zeros(20, np.int64))
    assert math.isfinite(loss) and all(np.all(np.isfinite(g)) for g in grads.values()), loss
    s = pol.act(X, greedy=False, rng=np.random.default_rng(0))
    assert np.all((s >= 0) & (s < 12))

    class One:
        def random(self, n):
            return np.ones(n)
    s = P.MLPPolicy(seed=0).act(X, greedy=False, rng=One())
    assert np.all((s >= 0) & (s < 12)), s
    # meta must match the policy even when every array shape does
    sd = P.MLPPolicy(seed=0, hidden=(8,)).state_dict()
    for meta in ([P.FEAT_DIM, 12, 9], [P.FEAT_DIM, 13, 8], [P.FEAT_DIM + 1, 12, 8]):
        try:
            P.MLPPolicy(seed=0, hidden=(8,)).load_state_dict(dict(sd, meta=np.array(meta, np.int64)))
        except ValueError:
            pass
        else:
            raise AssertionError(f"meta {meta} accepted")
    print("  r2 MLP: 1e3-scaled weights keep loss/grads/sampling finite; u=1 sampling stays < 12; meta checked")


def _oracle_expert(env, H, penalty=10.0, prog=0.02, pref=0.2):
    import copy
    base = P.scripted_controller(env.observe(), dt=env.p.dt)
    out = np.full(env.n, P.ZERO_ACTION, np.int64)
    for k in np.flatnonzero(~env.done):
        sc = []
        for a in range(P.N_ACTIONS):
            e = copy.deepcopy(env, memo={id(env.road): env.road})
            odo0 = float(e.odo[k])
            acts = np.full(e.n, P.ZERO_ACTION); acts[k] = a
            score, bad = 0.0, False
            obs, r, te, tr, info = e.step(acts)
            score += r[k]; bad |= bool(info["events"]["offroad"][k] or info["events"]["collision"][k])
            for _ in range(H - 1):
                if e.done[k]:
                    break
                obs, r, te, tr, info = e.step(P.scripted_controller(obs, dt=e.p.dt))
                score += r[k]; bad |= bool(info["events"]["offroad"][k] or info["events"]["collision"][k])
            sc.append(score + prog * (float(e.odo[k]) - odo0) - penalty * bad + (pref if a == base[k] else 0.0))
        out[k] = int(np.argmax(sc))
    return out


def check_expert_oracle() -> None:
    """LookaheadExpert == brute force (deepcopy the env, try all 12 actions) with moving traffic."""
    p = S.SimParams(max_steps=200)
    road = S.RoadIndex([S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 400, 46)], 4.0)])
    co = p.center_offset
    crossing = {1: [(0.3 * i, 22.0, 9.0 - 3.0 * i * 0.3 * 2.0, 0.0, -math.pi / 2, 4.6, 1.9) for i in range(30)],
                2: [(0.3 * i, 60.0 - 4.0 * i * 0.3, -2.0, 0.0, math.pi, 4.6, 1.9) for i in range(30)]}
    tl = S.TrafficLog(crossing)
    scs = [S.Scenario(ego=(0.0 - co, -2.0, 0.0, 0.0, 12.0), goals=np.array([[60.0, -2.0, 0.0], [120.0, -2.0, 0.0]]), traffic=tl),
           S.Scenario(ego=(10.0 - co, -3.2, 0.0, -0.15, 14.0), goals=np.array([[80.0, -2.0, 0.0]]), traffic=tl),
           S.Scenario(ego=(380.0 - co, -2.0, 0.0, 0.0, 15.0), traffic=tl),
           S.Scenario(ego=(30.0 - co, 2.0, 0.0, 0.0, 6.0), goals=np.array([[90.0, -2.0, 0.0]]))]
    # wrong-way in the oncoming lane near the edge, slow: ending off-road is cheap unless penalised
    scs += [S.Scenario(ego=(150.0 + 20 * i - co, 3.0, 0.0, 0.1, v)) for i, v in enumerate((1.0, 2.0, 3.0, 5.0))]
    env = S.BatchSim(road, len(scs), p)
    env.reset_all(scs)
    ex = P.LookaheadExpert(road, p, horizon=6, chunk=3)     # chunk 3 < 4 slots: two chunks, padded la slots
    n_cmp = 0
    for _ in range(10):
        if env.done.all():
            break
        a = ex(env)
        assert np.array_equal(a, _oracle_expert(env, 6)), (a, _oracle_expert(env, 6), env.k)
        n_cmp += int((~env.done).sum())
        env.step(a)
    print(f"  r2 expert == brute-force deepcopy planner on {n_cmp} slot-steps (moving traffic, road end, 2 chunks)")


def check_eval_oracle() -> None:
    road, train_s, eval_s, params = P.synthetic_world(seed=3, n_train=4, n_eval=6, max_steps=40)
    # the expert plans each slot on its own, so a one-slot env must give the same episode
    ex = P.LookaheadExpert(road, params, horizon=3)
    actor = P.expert_actor(road, params, horizon=3)
    m = P.evaluate(actor, road, eval_s, params)
    per = []
    for sc in eval_s:      # one-slot envs, by hand
        env = S.BatchSim(road, 1, params)
        obs = env.reset_all([sc])
        ret = goals = steps = 0.0
        off = coll = done = False
        while not env.done[0]:
            obs, r, te, tr, info = env.step(ex(env))
            ret += r[0]; goals += info["goals_reached"][0]; steps += 1
            off |= bool(info["events"]["offroad"][0]); coll |= bool(info["events"]["collision"][0])
            done |= bool(info["events"]["route_done"][0])
        per.append((ret, off, coll, goals, done, steps, float(env.odo[0])))
    per = np.array(per, float)
    want = dict(zip(("return", "offroad", "collision", "goals", "route_done", "steps", "progress_m"), per.mean(0)))
    for k, v in want.items():
        assert abs(m[k] - v) < 1e-9, (k, m[k], v)
    assert 0 < want["offroad"] < 1, want     # both kinds of episode present
    ra = P.random_actor(seed=5)
    assert P.evaluate(ra, road, eval_s, params) == P.evaluate(ra, road, eval_s, params)   # actor is reset
    st, (X, y) = P._run(P.random_actor(seed=2), road, eval_s, params, labeler=P.random_actor(seed=9))
    assert len(X) == len(y) == int(st["steps"].sum()), (len(X), st["steps"].sum())
    print(f"  r2 evaluate == per-episode hand loop ({len(eval_s)} episodes); reused actor reset; data rows == live steps")


def check_train_pipeline_seed() -> None:
    road, train_s, _, params = P.synthetic_world(seed=4, n_train=4, n_eval=1, max_steps=20)
    res = P.train_bc_dagger(road, train_s, params, seed=13, dagger_iters=0, epochs=2, horizon=3)
    ex = P.expert_actor(road, params, horizon=3)
    _, (X, y) = P._run(ex, road, train_s, params, labeler=ex)
    pol = P.MLPPolicy(seed=13)
    P.fit_bc(pol, X, y, epochs=2, seed=13 * 1000)
    a, b = res["policy"].state_dict(), pol.state_dict()
    assert all(np.array_equal(a[k], b[k]) for k in a)
    print("  r2 train_bc_dagger(seed) == MLPPolicy(seed) + fit_bc on expert rollouts")


def check_preview_more() -> None:
    p = S.SimParams(max_steps=30)
    roads = [S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 350, 41)], 4.0),
             S.road_from_centerline([(1000.0 + d, d, 0.0) for d in np.linspace(-50, 350, 41)], 4.0)]
    road = S.RoadIndex(roads)
    co = p.center_offset
    m = len(P.PREVIEW_S)
    scs = [S.Scenario(ego=(320.0 - co, -2.0, 0.0, 0.0, 5.0), goals=np.array([[328.0, -2.0, 0.0]])),  # 1 goal, route runs out
           S.Scenario(ego=(1000.0 - co * math.sqrt(0.5), -co * math.sqrt(0.5), 0.0, math.pi / 4, 5.0)),  # road at 45 deg
           S.Scenario(ego=(100.0 - co, 0.0, 0.0, 0.0, 5.0))]                                           # exactly on the centre line
    env = S.BatchSim(road, len(scs), p)
    env.reset_all(scs)
    F = P.preview_features(env)
    on, cs, ahead = F[:, :m], F[:, m:2 * m], F[:, 2 * m:]
    # route past the only goal continues straight (along the last heading) and leaves the road end at x=350
    assert on[0].tolist() == [1.0, 1.0, 1.0, 0.0], F[0]
    assert np.all(ahead[1] == 1) and np.all(on[1] == 1) and np.allclose(cs[1], 1.0), F[1]
    # centre-line tie resolved by the route heading -> own lane, not oncoming
    assert np.allclose(cs[2], 1.0), F[2]
    print("  r2 preview: route extends past the last goal, 45-deg heading ahead points, centre-line tie by heading")


def check_clip_world_keeps_every_spawn() -> None:
    """The clip train/eval split drops nothing: off-road, wrong-way and goal-less spawns stay in."""
    from gvd_test_env import skip_check
    import train_raster_policy as T
    if not T.CLIPS.is_dir():
        skip_check("check_clip_world_keeps_every_spawn", f"{T.CLIPS} not on this host")
        return
    road, tr, ev, params, st = T.clip_world(T.CLIPS, 40, 2.5, 20)
    assert st["train"] + st["eval"] == st["spawns"] and len(tr) + len(ev) == st["spawns"], st
    assert st["wrongway_at_spawn"] + st["offroad_at_spawn"] + st["no_goal"] > 0 and len(ev) > 0 and len(tr) > 0, st
    cells = lambda scs: {T.cell_of(sc.ego[0] + params.center_offset * math.cos(sc.ego[3]),    # noqa: E731
                                    sc.ego[1] + params.center_offset * math.sin(sc.ego[3])) for sc in scs}
    assert not (cells(tr) & cells(ev)), "a 250 m cell is in both train and eval"
    print(f"  clip world keeps all {st['spawns']} spawns ({st['wrongway_at_spawn']} wrong-way, {st['offroad_at_spawn']} off-road, "
          f"{st['no_goal']} goal-less); train/eval cells disjoint")


def main() -> int:
    t = time.perf_counter()
    check_features()
    check_action_validity_fuzz()
    check_determinism()
    check_checkpoint()
    check_gradient()
    check_bc_fits()
    check_expert()
    check_preview()
    check_eval_and_learning()
    check_feature_values()
    check_scripted_controller()
    check_mlp_edges()
    check_expert_oracle()
    check_eval_oracle()
    check_train_pipeline_seed()
    check_preview_more()
    check_clip_world_keeps_every_spawn()
    print(f"test_raster_policy: OK ({time.perf_counter() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
