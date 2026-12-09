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
    print(f"test_raster_policy: OK ({time.perf_counter() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
