#!/usr/bin/env python3
"""Offline CPU checks for ``python/raster/sim.py`` (Argus-style raster sim, spec phase 1 item 2).

Invariants (Argus A.1/A.2, defaults = Eval column of Tab. 6):
I1  12 actions = long {-15,-4,0,4} x lat {-4,0,4} m/s^3, index = 3*i_long + i_lat.
I2  Dynamics equal a pure-python oracle written from the paper equations.
I3  Any action sequence keeps the state finite and inside its bounds: |delta|<=0.55,
    |d delta| <= 0.6*dt, a_long in [-5,2.5], a_lat in [-4,4], v in [0,vmax];
    speed and accelerations never flip sign within one step.
I4  Zero jerk at rest stays at rest (exactly); braking at rest stays at rest, accels reset.
I5  Straight road, zero lateral jerk from zero steer keeps the heading exactly.
I6  Determinism: same scenario + seed + actions -> identical trajectory.
I7  Reset is clean: an episode after any other episode equals a fresh one.
I8  Terminal events (collision / off-road / red-stop / route done) end the episode;
    a scalar env refuses to step after it, a batch env freezes that slot (reward 0).
I9  Reward is finite and equals the sum of the reported terms.
I10 BatchSim slot k equals a scalar env on the same scenario, step for step.
I11 Off-road test agrees with hand-made geometry (edges, bend joints, road ends,
    zero-length edges).
I12 Deck z-gate: a road 3 m above/below does not count.
I13 Replayed traffic equals the recorded rows at their own times; gaps and NaN rows drop.
I14 Respawn split at big pose jumps / time gaps.
I15 Collision penalty = -(a_coll + 0.1|v|); traffic on another deck never collides.
I16 Signals hook: inactive by default; when active, red/stop crossing ends the episode.
I17 Guards: bad dt, bad action index raise; NaN spawn raises.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from python.raster import sim as S  # noqa: E402

CLIPS = Path(os.environ.get("GVD_ARGUS_CLIPS", "/data/gvd_iqu45_copy/clips/clips_20261203_211923_1"))
ROADS = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
ZERO = 3 * 2 + 1  # long 0, lat 0


# ----------------------------------------------------------------------------- helpers
def straight_road(length=400.0, hw=4.0, z=0.0, lanes_left=1, lanes_right=1, y=0.0, x0=-50.0, **kw):
    pts = [(x0 + s, y, z) for s in np.linspace(0.0, length, 41)]
    return S.road_from_centerline(pts, hw, lanes_left=lanes_left, lanes_right=lanes_right, **kw)


def scen(x=0.0, y=0.0, z=0.0, psi=0.0, v=0.0, goals=None, traffic=None, signals=None, limit=None):
    g = np.zeros((0, 3)) if goals is None else np.asarray(goals, float)
    return S.Scenario(ego=(x, y, z, psi, v), goals=g, traffic=traffic, signals=signals, speed_limit=limit)


def run(env, scenario, actions, seed=0):
    obs = env.reset(scenario=scenario, seed=seed)
    traj = [obs["pose"].copy()]
    rews = []
    for a in actions:
        obs, r, term, trunc, info = env.step(int(a))
        traj.append(np.concatenate([obs["pose"], obs["ego"]]))
        rews.append(r)
        if term or trunc:
            break
    return traj, rews


def oracle(state, jl, jt, p):
    """Argus A.1 written out longhand, scalar floats (no numpy)."""
    x, y, psi, v, al, at, de = state
    dt = p.dt
    L = 0.6 * p.length
    al1 = min(max(al + p.c_throttle * jl * dt, -5.0 * p.c_acc), 2.5 * p.c_acc)
    if al * al1 < 0:
        al1 = 0.0
    at1 = min(max(at + p.c_steer * jt * dt, -4.0), 4.0)
    if at * at1 < 0:
        at1 = 0.0
    v1 = min(max(v + 0.5 * (al + al1) * dt, 0.0), p.vmax)
    if v1 <= 0.0:
        v1 = 0.0
        al1 = 0.0
        at1 = 0.0
    dstar = math.atan(at1 * L / max(abs(v1), 1.0) ** 2)
    step = min(max(dstar - de, -0.6 * dt), 0.6 * dt)
    de1 = min(max(de + step, -0.55), 0.55)
    k = math.tan(de1) / L
    ell = 0.5 * (v + v1) * dt
    dpsi = k * ell
    if abs(dpsi) < 1e-12:
        dxl, dyl = ell, 0.0
    else:
        dxl, dyl = math.sin(dpsi) / k, (1 - math.cos(dpsi)) / k
    x1 = x + dxl * math.cos(psi) - dyl * math.sin(psi)
    y1 = y + dxl * math.sin(psi) + dyl * math.cos(psi)
    psi1 = math.atan2(math.sin(psi + dpsi), math.cos(psi + dpsi))
    return (x1, y1, psi1, v1, al1, at1, de1)


# ----------------------------------------------------------------------------- checks
def check_actions() -> None:
    A = np.asarray(S.ACTIONS)
    assert A.shape == (12, 2) and S.N_ACTIONS == 12
    want = [(l, t) for l in (-15.0, -4.0, 0.0, 4.0) for t in (-4.0, 0.0, 4.0)]
    assert [tuple(map(float, r)) for r in A] == want, A
    assert tuple(A[ZERO]) == (0.0, 0.0)
    p = S.SimParams()
    assert (p.dt, p.vmax, p.goal_radius, p.a_coll, p.a_off, p.a_stop) == (0.3, 40.0, 2.0, 3.0, 3.0, 1.0)
    assert (p.a_align, p.a_wrong, p.a_center, p.a_comf, p.a_over, p.a_rev, p.a_prog, p.a_time) == (
        2.5e-2, 1.0, 3.8e-3, 5e-2, 5e-2, 5e-3, 2.5e-3, 2.5e-5)
    assert (p.delta_rate_max, p.delta_max) == (0.6, 0.55)
    print("  actions + Tab. 6 eval defaults")


def check_dynamics_oracle() -> None:
    from hypothesis import given, settings, strategies as st, HealthCheck

    p = S.SimParams()
    fin = lambda lo, hi: st.floats(lo, hi, allow_nan=False, allow_infinity=False)  # noqa: E731

    @settings(max_examples=400, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(fin(-1e3, 1e3), fin(-1e3, 1e3), fin(-math.pi, math.pi), fin(0, 40), fin(-5, 2.5), fin(-4, 4),
           fin(-0.55, 0.55), st.integers(0, 11))
    def prop(x, y, psi, v, al, at, de, a):
        jl, jt = S.ACTIONS[a]
        want = oracle((x, y, psi, v, al, at, de), float(jl), float(jt), p)
        arr = lambda q: np.array([q], dtype=np.float64)  # noqa: E731
        got = S.bicycle_step(arr(x), arr(y), arr(psi), arr(v), arr(al), arr(at), arr(de), arr(jl), arr(jt), p)
        got = tuple(float(g[0]) for g in got)
        for name, g, w in zip(("x", "y", "psi", "v", "al", "at", "de"), got, want):
            assert math.isclose(g, w, rel_tol=1e-9, abs_tol=1e-9), (name, g, w, x, y, psi, v, al, at, de, a)

    prop()
    print("  bicycle_step == paper oracle (400 hypothesis cases)")


def check_bounds_property() -> None:
    from hypothesis import given, settings, strategies as st, HealthCheck

    road = S.RoadIndex([straight_road(length=4000.0, hw=2000.0, x0=-2000.0)])
    p = S.SimParams(max_steps=10_000)

    @settings(max_examples=120, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(st.lists(st.integers(0, 11), min_size=1, max_size=80), st.floats(0, 40), st.floats(-math.pi, math.pi))
    def prop(acts, v0, psi0):
        env = S.RasterSim(road, p)
        env.reset(scenario=scen(v=v0, psi=psi0), seed=1)
        prev = env.state()
        for a in acts:
            obs, r, term, trunc, info = env.step(a)
            s = env.state()
            vals = np.array(list(s.values()), dtype=float)
            assert np.all(np.isfinite(vals)), s
            assert math.isfinite(r)
            assert abs(s["delta"]) <= 0.55 + 1e-12
            assert abs(s["delta"] - prev["delta"]) <= 0.6 * p.dt + 1e-12
            assert -5.0 - 1e-12 <= s["along"] <= 2.5 + 1e-12
            assert -4.0 - 1e-12 <= s["alat"] <= 4.0 + 1e-12
            assert 0.0 <= s["v"] <= p.vmax
            assert not (prev["along"] * s["along"] < 0), (prev, s)
            assert not (prev["alat"] * s["alat"] < 0), (prev, s)
            assert -math.pi <= s["psi"] <= math.pi
            prev = s
            if term or trunc:
                break

    prop()
    print("  bounds/finite/no sign flip over 120 random action sequences")


def check_rest_and_straight() -> None:
    road = S.RoadIndex([straight_road()])
    env = S.RasterSim(road)
    env.reset(scenario=scen(), seed=0)
    for _ in range(30):
        env.step(ZERO)
    s = env.state()
    assert (s["x"], s["y"], s["v"], s["along"], s["alat"], s["delta"]) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), s
    env.reset(scenario=scen(), seed=0)
    for _ in range(10):
        env.step(0)  # hardest brake + left jerk at rest
    s = env.state()
    assert s["v"] == 0.0 and s["along"] == 0.0 and s["alat"] == 0.0 and (s["x"], s["y"]) == (0.0, 0.0), s
    # straight: full throttle, zero lateral jerk keeps heading and y exactly
    env.reset(scenario=scen(v=5.0), seed=0)
    for _ in range(40):
        _, _, term, trunc, _ = env.step(3 * 3 + 1)
        s = env.state()
        assert s["psi"] == 0.0 and s["y"] == 0.0 and s["delta"] == 0.0, s
        if term or trunc:
            break
    assert s["x"] > 50.0, s
    # a moving car under max brake stops and stays stopped
    env.reset(scenario=scen(v=20.0), seed=0)
    for _ in range(40):
        env.step(1)
    assert env.state()["v"] == 0.0
    print("  rest stays at rest, straight keeps heading, brake to stop")


def check_determinism_and_reset() -> None:
    road = S.RoadIndex([straight_road(hw=8.0)])
    rng = np.random.default_rng(7)
    acts = rng.integers(0, 12, 120)
    sc = scen(v=8.0, goals=[(30.0, 0.0, 0.0), (70.0, 2.0, 0.0)])
    a = run(S.RasterSim(road), sc, acts)
    b = run(S.RasterSim(road), sc, acts)
    env = S.RasterSim(road)
    run(env, scen(v=30.0, psi=1.0), rng.integers(0, 12, 50))  # dirty episode first
    lead = S.TrafficLog.from_rows([{"t": t, "traffic": [{"id": 1, "pos": [12.0, 0.0, 0.0], "heading_rad": 0.0,
                                                         "length_m": 4.6, "width_m": 2.0}]} for t in np.arange(0.0, 70.0, 0.4)])
    run(env, scen(v=10.0, traffic=lead), [ZERO] * 5)  # dirty episode with traffic in the way
    env.reset(scenario=scen(v=10.0), seed=0)  # same spot, no traffic: the old car must be gone
    for _ in range(6):
        _, _, term, _, info = env.step(ZERO)
        assert not info["events"]["collision"], info
    run(env, scen(v=10.0, traffic=lead), [ZERO] * 5)
    c = run(env, sc, acts)
    for t1, t2 in ((a, b), (a, c)):
        assert len(t1[0]) == len(t2[0]) and all(np.array_equal(u, w) for u, w in zip(t1[0], t2[0]))
        assert t1[1] == t2[1]
    print(f"  deterministic + clean reset ({len(a[1])} steps)")


def check_reward_sum_and_terms() -> None:
    road = S.RoadIndex([straight_road(hw=4.0)])
    env = S.RasterSim(road)
    env.reset(scenario=scen(v=10.0, goals=[(20.0, 0.0, 0.0), (45.0, 0.0, 0.0)]), seed=0)
    rng = np.random.default_rng(3)
    names = set()
    for _ in range(60):
        obs, r, term, trunc, info = env.step(int(rng.integers(0, 12)))
        terms = info["terms"]
        names = set(terms)
        assert math.isfinite(r)
        assert math.isclose(r, sum(terms.values()), rel_tol=0, abs_tol=1e-12), (r, terms)
        if term or trunc:
            break
    assert names == {"goal", "event", "lane", "comfort", "motion"}, names
    # explicit term values: on lane centre, aligned, cruising below limit, zero jerk
    env.reset(scenario=scen(y=-2.0, v=10.0, limit=20.0), seed=0)
    _, r, _, _, info = env.step(ZERO)
    t = info["terms"]
    p = env.params
    assert t["goal"] == 0.0 and t["event"] == 0.0 and t["comfort"] == 0.0, t
    assert math.isclose(t["lane"], 0.0025 + p.a_center * p.dt * 0.05 * math.exp(0.5), abs_tol=1e-12), t
    assert math.isclose(t["motion"], p.a_prog * p.dt - p.a_time * p.dt, abs_tol=1e-15), t
    # overspeed: 25 m/s on a 20 m/s road
    env.reset(scenario=scen(y=-2.0, v=25.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert math.isclose(info["terms"]["comfort"], -p.a_over, abs_tol=1e-15), info["terms"]
    # comfort: hard brake jerk (-15*0.3 = -4.5 -> |a|>3 and |j|>5)
    env.reset(scenario=scen(y=-2.0, v=15.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(1)
    assert math.isclose(info["terms"]["comfort"], -p.a_comf * 2, abs_tol=1e-15), info["terms"]
    # wrong way in the left (oncoming) lane: theta = pi, not aligned -> no centring term
    env.reset(scenario=scen(y=2.0, v=10.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    want = -p.a_align * p.dt - p.a_wrong * 10.0 - 0.0025
    assert math.isclose(info["terms"]["lane"], want, abs_tol=1e-12), (info["terms"], want)
    assert math.isclose(info["terms"]["motion"], -p.a_time * p.dt, abs_tol=1e-15), info["terms"]
    # 0.5 rad off the lane heading at 12 m/s: progress scales with cos(theta)
    env.reset(scenario=scen(x=10.0, y=-2.0 - 0.3 * p.length * math.sin(0.5), psi=0.5, v=12.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    th = env.state()["psi"]
    assert math.isclose(info["terms"]["motion"], p.a_prog * p.dt * math.cos(th) - p.a_time * p.dt, abs_tol=1e-15), (info["terms"], th)
    # 1.0 rad off: still on the road, |theta| > 45 deg -> no centring term
    env.reset(scenario=scen(x=10.0, y=-2.0, psi=1.0, v=3.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    th = env.state()["psi"]
    want = 0.0025 * (1 - 2 * abs(th) / math.pi)
    assert math.isclose(info["terms"]["lane"], want, abs_tol=1e-12), (info["terms"], want)
    # within the 2 m/s overspeed margin: no penalty
    env.reset(scenario=scen(y=-2.0, v=21.5, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["comfort"] == 0.0, info["terms"]
    # driving backwards along the right lane is wrong-way too
    env.reset(scenario=scen(x=100.0, y=-2.0, psi=math.pi, v=10.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["lane"] < -1.0, info["terms"]
    print("  reward == sum(terms); lane/comfort/overspeed/motion values match Tab. 6")


def check_goals() -> None:
    road = S.RoadIndex([straight_road(hw=4.0)])
    p = S.SimParams()
    env = S.RasterSim(road, p)
    g = [(22.0, -2.0, 0.0), (40.0, -2.0, 0.0)]
    obs = env.reset(scenario=scen(y=-2.0, v=12.0, goals=g), seed=0)
    c = 0.3 * p.length  # box centre ahead of rear axle
    assert obs["goal_mask"].tolist() == [1.0, 1.0, 0.0], obs["goal_mask"]
    assert np.allclose(obs["goals"][0], [22.0 - c, 0.0, 0.0]) and np.allclose(obs["goals"][2], 0.0)
    total, got_done = 0.0, False
    for _ in range(30):
        obs, r, term, trunc, info = env.step(ZERO)
        total += info["terms"]["goal"]
        if term:
            got_done = info["events"]["route_done"]
            break
    assert total == 2.0 and got_done, (total, info)
    # goal to the left shows up with dy > 0 in the ego frame
    obs = env.reset(scenario=scen(y=-2.0, psi=math.pi / 2, v=0.0, goals=[(-10.0, -2.0 + c, 0.0)]), seed=0)
    assert obs["goals"][0][1] > 9.9 and abs(obs["goals"][0][0]) < 1e-9, obs["goals"][0]
    # a goal passed between two samples still counts (swept segment); 12 m/step at 40 m/s
    env.reset(scenario=scen(y=-2.0, v=40.0, goals=[(6.0 + c, -2.0, 0.0), (300.0, -2.0, 0.0)], limit=50.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["goal"] == 1.0, info
    # a goal on a deck 6 m above does not count
    env.reset(scenario=scen(y=-2.0, v=10.0, goals=[(6.0, -2.0, 6.0), (300.0, -2.0, 0.0)]), seed=0)
    s = 0.0
    for _ in range(3):
        _, _, _, _, info = env.step(ZERO)
        s += info["terms"]["goal"]
    assert s == 0.0
    print("  goals: ego-frame vectors, swept reach, route_done terminates, z-gated")


def check_offroad_geometry() -> None:
    hw = 4.0
    r = S.RoadIndex([straight_road(length=100.0, hw=hw, x0=0.0)])
    pts = np.array([[50, 3.9], [50, -3.9], [50, 4.1], [50, -4.1], [-0.5, 0.0], [100.5, 0.0], [0.5, 0.0], [99.5, 0.0]], float)
    q = r.query(pts, np.zeros(len(pts)))
    assert q["on_road"].tolist() == [True, True, False, False, False, False, True, True], q["on_road"]
    assert np.allclose(q["d"][:2], [3.9, -3.9]), q["d"]
    # L bend: (0,0)->(50,0)->(50,50); the outer corner wedge is covered by the joint, the far corner is not
    bend = S.RoadIndex([S.road_from_centerline([(0, 0, 0), (50, 0, 0), (50, 50, 0)], hw)])
    pts = np.array([[52.5, -2.5], [53.9, -3.9], [25, 0], [50, 25], [55, 0], [30, 30]], float)
    q = bend.query(pts, np.zeros(len(pts)))
    assert q["on_road"].tolist() == [True, False, True, True, False, False], q["on_road"]
    # zero-length and duplicate edges: no crash, no NaN, still a road
    dup = S.RoadIndex([S.road_from_centerline([(0, 0, 0), (0, 0, 0), (10, 0, 0), (10, 0, 0), (20, 0, 0)], hw)])
    q = dup.query(np.array([[5.0, 1.0], [15.0, -1.0], [10.0, 0.0], [25.0, 0.0]]), np.zeros(4))
    assert q["on_road"].tolist() == [True, True, True, False], q["on_road"]
    for k in ("d", "theta_lane", "z_road", "lane_off", "lane_head"):
        assert np.all(np.isfinite(q[k])), (k, q[k])
    # a road that is a single point has no area
    pt = S.RoadIndex([S.road_from_centerline([(0, 0, 0), (0, 0, 0)], hw)])
    assert pt.query(np.array([[0.0, 0.0]]), np.zeros(1))["on_road"].tolist() == [False]
    # sim: steering hard left leaves a 4 m road and terminates with -a_off
    env = S.RasterSim(S.RoadIndex([straight_road(hw=hw)]))
    env.reset(scenario=scen(v=15.0), seed=0)
    for k in range(60):
        _, r, term, trunc, info = env.step(3 * 3 + 2)
        if term:
            break
    assert term and info["events"]["offroad"] and not info["events"]["collision"], info
    assert math.isclose(info["terms"]["event"], -env.params.a_off), info["terms"]
    print(f"  off-road geometry on hand fixtures; sim off-road after {k + 1} steps")


def check_deck_zgate() -> None:
    lo = straight_road(length=100.0, hw=4.0, x0=0.0, z=0.0)
    hi = straight_road(length=100.0, hw=4.0, x0=0.0, z=3.0)
    r = S.RoadIndex([lo, hi])
    q = r.query(np.array([[50.0, 0.0]] * 4), np.array([0.2, 3.1, 1.4, 1.6]))
    assert q["on_road"].all()
    assert q["z_road"].tolist() == [0.0, 3.0, 0.0, 3.0], q["z_road"]
    near = S.RoadIndex([straight_road(length=100.0, hw=4.0, x0=0.0, z=0.0), straight_road(length=100.0, hw=2.0, x0=0.0, z=1.0)])
    q = near.query(np.array([[50.0, 0.5], [50.0, 0.5]]), np.array([0.9, 0.1]))
    assert q["z_road"].tolist() == [1.0, 0.0], q["z_road"]  # nearest deck in z wins, not the nearest centreline
    only_hi = S.RoadIndex([straight_road(length=100.0, hw=4.0, x0=0.0, z=10.0)])
    q = only_hi.query(np.array([[50.0, 0.0], [50.0, 0.0]]), np.array([0.0, 9.0]))
    assert q["on_road"].tolist() == [False, True], q["on_road"]
    # sim: an upper deck above a ground road with nothing under the spawn is off-road
    env = S.RasterSim(only_hi)
    env.reset(scenario=scen(x=40.0, v=5.0), seed=0)
    _, _, term, _, info = env.step(ZERO)
    assert term and info["events"]["offroad"]
    # ego follows the deck it is on (z tracks the road under it)
    ramp = S.RoadIndex([S.road_from_centerline([(x, 0.0, x * 0.05) for x in np.linspace(-10, 200, 30)], 4.0, lanes_left=0, lanes_right=1)])
    env = S.RasterSim(ramp)
    env.reset(scenario=scen(v=10.0), seed=0)
    for _ in range(20):
        _, _, term, _, _ = env.step(ZERO)
        assert not term
    s = env.state()
    cx = s["x"] + 0.3 * env.params.length
    assert abs(s["z"] - cx * 0.05) < 0.05, (s, cx * 0.05)
    print("  deck z-gate (3 m decks), ramp z tracking")


def _rows():
    rows = []
    for i in range(12):
        t = 100.0 + 0.4 * i
        tr = None
        if i % 2 == 0:
            tr = [{"id": 7, "pos": [10.0 + 4.0 * i, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.0, "width_m": 2.0}]
            if i == 4:
                tr.append({"id": 9, "pos": [float("nan"), 0.0, 0.0], "heading_rad": 0.0, "length_m": 4.0, "width_m": 2.0})
            if i in (2, 10):
                tr.append({"id": 9, "pos": [0.0, 30.0, 0.0], "heading_rad": 3.0, "length_m": float("nan"), "width_m": 2.0})
            if i == 6:
                tr = []
        rows.append({"i": i, "t": t, "ego": {"pos": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "speed_mps": 0.0}, "traffic": tr})
    return rows


def check_traffic_replay() -> None:
    log = S.TrafficLog.from_rows(_rows(), max_gap_s=1.0)
    # exact at recorded times
    for i in (0, 2, 4, 8, 10):
        a = log.at(100.0 + 0.4 * i)
        assert 7 in a and a[7][:3] == (10.0 + 4.0 * i, -2.0, 0.0), (i, a)
    # interpolated half way (0.8 s apart samples)
    a = log.at(100.0 + 0.4)
    assert np.allclose(a[7][:3], (14.0, -2.0, 0.0)), a
    # the sampled-empty row i=6 is a real gap: 4 -> 8 is 1.6 s > max_gap -> absent at i=6
    assert 7 not in log.at(100.0 + 0.4 * 6)
    # id 9: NaN sample dropped; samples 2 and 10 are 3.2 s apart -> absent between
    assert 9 in log.at(100.8) and 9 not in log.at(102.0) and 9 in log.at(104.0)
    assert log.at(100.8)[9][4:] == (S.DEFAULT_LENGTH, 2.0)  # NaN length -> default
    # nothing before the first or after the last sample
    assert log.at(99.0) == {} and log.at(110.0) == {}
    # offset shifts the replay clock
    sh = S.TrafficLog.from_rows(_rows(), max_gap_s=1.0, offset_s=0.4)
    assert np.allclose(sh.at(100.4)[7][:3], (10.0, -2.0, 0.0))
    # sim grid equals log.at on the step clock
    p = S.SimParams(max_steps=12)
    g = log.grid(100.0, p.dt, p.max_steps, p.max_agents)
    for k in range(p.max_steps + 1):
        a = log.at(100.0 + k * p.dt)
        for j, aid in enumerate(g["ids"]):
            if aid in a:
                assert g["valid"][k, j] and np.allclose(g["pos"][k, j], a[aid][:3]), (k, aid)
            else:
                assert not g["valid"][k, j]
    # empty traffic
    e = S.TrafficLog.from_rows([{"t": 0.0, "traffic": None}, {"t": 1.0, "traffic": []}])
    assert e.at(0.5) == {} and e.grid(0.0, 0.3, 5, 8)["valid"].sum() == 0
    print("  traffic replay exact at stamps, interp, gaps, NaN, offset, grid == at()")


def check_collision() -> None:
    road = S.RoadIndex([straight_road(hw=4.0)])
    p = S.SimParams()

    def lead(z):
        rows = [{"t": t, "traffic": [{"id": 1, "pos": [10.0, -2.0, z], "heading_rad": 0.0, "length_m": 4.67, "width_m": 2.02}]}
                for t in np.arange(0.0, 70.0, 0.4)]
        return S.TrafficLog.from_rows(rows)

    env = S.RasterSim(road, p)
    env.reset(scenario=scen(y=-2.0, v=10.0, traffic=lead(0.0)), seed=0)
    for k in range(10):
        _, r, term, _, info = env.step(ZERO)
        if term:
            break
    assert term and info["events"]["collision"] and k == 1, (k, info)
    v = env.state()["v"]
    assert math.isclose(info["terms"]["event"], -(p.a_coll + 0.1 * v)), (info["terms"], v)
    # a car that only exists from t=0.6 s on, parked over the stopped ego: hit at step 2 (t=0.6), not later
    rows = [{"t": t, "traffic": ([{"id": 2, "pos": [1.4, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0}]
                                 if t >= 0.59 else [])} for t in np.arange(0.0, 9.0, 0.3)]
    env.reset(scenario=scen(y=-2.0, v=0.0, traffic=S.TrafficLog.from_rows(rows)), seed=0)
    for k in range(5):
        _, _, term, _, info = env.step(ZERO)
        if term:
            break
    assert term and info["events"]["collision"] and k == 1, (k, info)
    # same car 3.5 m up (other deck): no collision
    env.reset(scenario=scen(y=-2.0, v=10.0, traffic=lead(3.5)), seed=0)
    for _ in range(5):
        _, _, term, _, info = env.step(ZERO)
        assert not info["events"]["collision"]
    # a car one lane over (y=+2) is passed without collision
    rows = [{"t": t, "traffic": [{"id": 1, "pos": [10.0, 2.0, 0.0], "heading_rad": 0.0, "length_m": 4.67, "width_m": 2.02}]}
            for t in np.arange(0.0, 70.0, 0.4)]
    env.reset(scenario=scen(y=-2.0, v=10.0, traffic=S.TrafficLog.from_rows(rows)), seed=0)
    for _ in range(5):
        _, _, term, _, info = env.step(ZERO)
        assert not term, info
    # rotated box: a car at 45 deg whose corner reaches into the ego lane
    rows = [{"t": t, "traffic": [{"id": 1, "pos": [12.0, 1.0, 0.0], "heading_rad": math.pi / 4, "length_m": 6.0, "width_m": 2.0}]}
            for t in np.arange(0.0, 70.0, 0.4)]
    env.reset(scenario=scen(y=-2.0, v=10.0, traffic=S.TrafficLog.from_rows(rows)), seed=0)
    hit = False
    for _ in range(4):
        _, _, term, _, info = env.step(ZERO)
        hit |= info["events"]["collision"]
        if term:
            break
    assert hit
    print("  collision: OOBB SAT, -(a_coll+0.1|v|), deck-gated, adjacent lane clear")


def _cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _poly_overlap(A, B):
    """Independent oracle: convex quads overlap iff an edge pair crosses or a corner is inside."""
    def inside(p, Q):
        sg = [_cross2(Q[(i + 1) % 4] - Q[i], p - Q[i]) for i in range(4)]
        return all(v >= -1e-9 for v in sg) or all(v <= 1e-9 for v in sg)

    def cross(p1, p2, q1, q2):
        d1, d2 = _cross2(p2 - p1, q1 - p1), _cross2(p2 - p1, q2 - p1)
        d3, d4 = _cross2(q2 - q1, p1 - q1), _cross2(q2 - q1, p2 - q1)
        return d1 * d2 < 0 and d3 * d4 < 0

    if any(inside(p, B) for p in A) or any(inside(q, A) for q in B):
        return True
    return any(cross(A[i], A[(i + 1) % 4], B[j], B[(j + 1) % 4]) for i in range(4) for j in range(4))


def _corners(x, y, h, hl, hw):
    c, s = math.cos(h), math.sin(h)
    return np.array([[x + c * a - s * b, y + s * a + c * b] for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))])


def check_obb_overlap_oracle() -> None:
    from hypothesis import given, settings, strategies as st, HealthCheck

    fin = lambda lo, hi: st.floats(lo, hi, allow_nan=False, allow_infinity=False)  # noqa: E731
    n = [0, 0]

    @settings(max_examples=600, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(fin(-8, 8), fin(-8, 8), fin(-math.pi, math.pi), fin(-math.pi, math.pi), fin(0.3, 4), fin(0.3, 2), fin(0.3, 4), fin(0.3, 2))
    def prop(bx, by, ha, hb, ahl, ahw, bhl, bhw):
        A, B = _corners(0.0, 0.0, ha, ahl, ahw), _corners(bx, by, hb, bhl, bhw)
        want = _poly_overlap(A, B)
        got = bool(S.obb_overlap(0.0, 0.0, math.cos(ha), math.sin(ha), ahl, ahw, bx, by, math.cos(hb), math.sin(hb), bhl, bhw))
        if got != want:  # tolerate exact-touch cases only
            gap = min(np.min(np.abs([_cross2(B[(j + 1) % 4] - B[j], p - B[j]) / np.linalg.norm(B[(j + 1) % 4] - B[j])
                                     for j in range(4)])) for p in A)
            assert gap < 1e-6, (bx, by, ha, hb, ahl, ahw, bhl, bhw, got, want)
        n[want] += 1

    prop()
    # hand case where only box B's own axis separates: a slim bar at 45 deg off A's corner
    c = math.cos(math.pi / 4)
    assert not S.obb_overlap(0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0 + 0.8, 1.0 + 0.8, c, -c, 3.0, 0.2)
    assert S.obb_overlap(0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0 + 0.1, 1.0 + 0.1, c, -c, 3.0, 0.2)
    print(f"  obb_overlap == polygon oracle (600 cases: {n[1]} overlap, {n[0]} apart)")


def check_signals_hook() -> None:
    road = S.RoadIndex([straight_road(hw=4.0)])
    red = S.Signals(pos=np.array([[20.0, -2.0, 0.0]]), heading=np.array([0.0]), states=np.array([[S.SIG_RED]]),
                    times=np.array([0.0]))
    env = S.RasterSim(road)
    env.reset(scenario=scen(y=-2.0, v=10.0, signals=red), seed=0)
    for _ in range(8):
        _, _, term, _, info = env.step(ZERO)
        assert not info["events"]["stop"] and not term
    assert env.params.signals_active is False
    act = S.RasterSim(road, S.SimParams(signals_active=True))
    act.reset(scenario=scen(y=-2.0, v=10.0, signals=red), seed=0)
    for _ in range(8):
        _, _, term, _, info = act.step(ZERO)
        if term:
            break
    assert term and info["events"]["stop"] and math.isclose(info["terms"]["event"], -1.0), info
    # green: pass; red for the opposite approach: pass
    for st, hd in ((S.SIG_GREEN, 0.0), (S.SIG_RED, math.pi)):
        sg = S.Signals(pos=red.pos, heading=np.array([hd]), states=np.array([[st]]), times=np.array([0.0]))
        act.reset(scenario=scen(y=-2.0, v=10.0, signals=sg), seed=0)
        for _ in range(8):
            _, _, term, _, info = act.step(ZERO)
            assert not term, (st, hd, info)
    # stop sign: rolling through is a violation, a full stop before it is not
    stop = S.Signals(pos=red.pos, heading=np.array([0.0]), states=np.array([[S.SIG_STOP]]), times=np.array([0.0]))
    act.reset(scenario=scen(y=-2.0, v=10.0, signals=stop), seed=0)
    for _ in range(8):
        _, _, term, _, info = act.step(ZERO)
        if term:
            break
    assert term and info["events"]["stop"]
    # brake to a full stop mid-episode, then go: the sign 8 m past the stop point is not a violation
    probe = S.RasterSim(road)
    probe.reset(scenario=scen(y=-2.0, v=10.0), seed=0)
    while probe.state()["v"] > 0.0:
        probe.step(1)
    xs = probe.state()["x"] + 0.3 * probe.params.length
    stop2 = S.Signals(pos=np.array([[xs + 8.0, -2.0, 0.0]]), heading=np.array([0.0]), states=np.array([[S.SIG_STOP]]),
                      times=np.array([0.0]))
    act.reset(scenario=scen(y=-2.0, v=10.0, signals=stop2), seed=0)
    while act.state()["v"] > 0.0:
        _, _, term, _, info = act.step(1)
        assert not term
    for _ in range(25):
        _, _, term, _, info = act.step(10)
        assert not info["events"]["stop"], info
    act.reset(scenario=scen(x=14.0, y=-2.0, v=0.0, signals=stop), seed=0)
    for _ in range(25):
        _, _, term, _, info = act.step(10)  # throttle from rest past the sign
        assert not info["events"]["stop"], info
    print("  signals hook: off by default; red/stop end episode when on; green/opposite/full-stop pass")


def check_batch_equals_scalar() -> None:
    road = S.RoadIndex([straight_road(hw=6.0), straight_road(hw=4.0, y=40.0, z=3.0)])
    trows = [{"t": t, "traffic": [{"id": 1, "pos": [20.0 + 6.0 * t, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0}]}
             for t in np.arange(0.0, 70.0, 0.45)]
    tl = S.TrafficLog.from_rows(trows)
    scs = [scen(y=-2.0, v=10.0, goals=[(40.0, -2.0, 0.0), (90.0, -2.0, 0.0)], traffic=tl),
           scen(y=40.0, z=3.0, v=5.0), scen(v=0.0), scen(x=100.0, psi=math.pi, v=20.0), scen(y=-2.0, v=12.0, traffic=tl)]
    n = len(scs)
    rng = np.random.default_rng(11)
    acts = rng.integers(0, 12, size=(70, n))
    p = S.SimParams(max_steps=60)
    b = S.BatchSim(road, n, p)
    for k, s in enumerate(scs):
        b.reset_env(k, s, seed=k)
    singles = [S.RasterSim(road, p) for _ in scs]
    for k, s in enumerate(scs):
        singles[k].reset(scenario=s, seed=k)
    done = [False] * n
    for t in range(70):
        obs, r, term, trunc, info = b.step(acts[t])
        for k in range(n):
            if done[k]:
                assert not info["active"][k] and r[k] == 0.0
                continue
            o1, r1, te1, tr1, i1 = singles[k].step(int(acts[t, k]))
            assert np.array_equal(obs["pose"][k], o1["pose"]) and np.array_equal(obs["ego"][k], o1["ego"]), (t, k)
            assert r[k] == r1 and term[k] == te1 and trunc[k] == tr1, (t, k, r[k], r1)
            assert np.array_equal(obs["goals"][k], o1["goals"])
            done[k] = te1 or tr1
        if all(done):
            break
    assert any(done), "nothing terminated in 70 steps"
    # scalar env refuses to step after the end
    try:
        singles[[i for i in range(n) if done[i]][0]].step(ZERO)
    except RuntimeError:
        pass
    else:
        raise AssertionError("stepping a finished episode must raise")
    print(f"  BatchSim == {n} scalar envs step for step (done {sum(done)}/{n})")


def check_truncation() -> None:
    env = S.RasterSim(S.RoadIndex([straight_road()]), S.SimParams(max_steps=7))
    env.reset(scenario=scen(), seed=0)
    for k in range(7):
        _, _, term, trunc, _ = env.step(ZERO)
        assert not term and trunc == (k == 6), (k, trunc)
    print("  truncated exactly at max_steps")


def check_split_segments() -> None:
    rows = []
    x = 0.0
    for i in range(30):
        t = i * 0.13
        if i == 10:
            x += 600.0
        if i == 20:
            t += 60.0
        x += 1.0
        rows.append({"i": i, "t": t + (60.0 if i > 20 else 0.0), "ego": {"pos": [x, 0.0, 0.0]}})
    segs = S.split_segments(rows)
    assert [len(s) for s in segs] == [10, 10, 10], [len(s) for s in segs]
    assert [s[0]["i"] for s in segs] == [0, 10, 20]
    assert S.split_segments([]) == []
    print("  respawn split by pose jump and time gap")


def check_guards_and_fuzz() -> None:
    for bad in (dict(dt=0.0), dict(dt=-0.3), dict(dt=5.0), dict(dt=float("nan")), dict(vmax=-1.0), dict(max_steps=0)):
        try:
            S.SimParams(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"SimParams({bad}) must raise")
    road = S.RoadIndex([straight_road(hw=1000.0, length=3000.0, x0=-1500.0)])
    env = S.RasterSim(road, S.SimParams(max_steps=100_000))
    env.reset(scenario=scen(v=40.0), seed=0)
    for bad in (-1, 12, 3.5, float("nan"), None):
        try:
            env.step(bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"action {bad!r} must raise")
    b = S.BatchSim(road, 2)
    b.reset_env(0, scen()); b.reset_env(1, scen())
    try:
        b.step(np.array([0, 12]))
    except ValueError:
        pass
    else:
        raise AssertionError("batch action 12 must raise")
    try:
        S.RasterSim(road).reset(scenario=scen(x=float("nan")))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN spawn must raise")
    # action spam: every action for 50 steps each, then random; state stays finite
    rng = np.random.default_rng(0)
    seq = [a for a in range(12) for _ in range(50)] + list(rng.integers(0, 12, 1500))
    for a in seq:
        obs, r, term, trunc, info = env.step(int(a))
        assert math.isfinite(r) and np.all(np.isfinite(obs["ego"])) and np.all(np.isfinite(obs["pose"]))
        if term or trunc:
            env.reset(scenario=scen(v=float(rng.uniform(0, 40))), seed=0)
    print(f"  guards raise; {len(seq)}-step action spam stays finite")


def check_render_hook() -> None:
    seen = []
    env = S.RasterSim(S.RoadIndex([straight_road()]), render_fn=lambda pose, traffic: seen.append(pose) or np.zeros((2, 2)))
    obs = env.reset(scenario=scen(v=3.0), seed=0)
    assert "raster" in obs and len(seen) == 1
    obs, *_ = env.step(ZERO)
    assert len(seen) == 2 and seen[1]["x"] > 0.0
    obs = S.RasterSim(S.RoadIndex([straight_road()])).reset(scenario=scen())
    assert "raster" not in obs
    print("  optional render hook")


def check_real_fixture_and_clips() -> None:
    road = S.RoadIndex.from_fixture(ROADS)
    assert road.n_roads == 1467 - 6, road.n_roads  # 6 bank_erosion decals are not drivable
    assert S.RoadIndex.from_fixture(ROADS, materials_exclude=()).n_roads == 1467
    if not CLIPS.is_dir():
        skip_check("check_real_clips", f"{CLIPS} not on this host")
        return
    c26 = CLIPS / "clip_026_long_west_coast_usa"
    clip = S.load_clip(c26)
    segs = clip["segments"]
    assert [s[0]["i"] for s in segs[1:]] == [981, 1247], [s[0]["i"] for s in segs]
    c8 = CLIPS / "clip_008_heavy_traffic_west_coast_usa"
    sc = S.scenario_from_clip(c8, row=10, seed=3)
    assert sc.goals.shape[0] >= 2 and np.all(np.isfinite(sc.goals))
    d = np.linalg.norm(np.diff(np.vstack([np.asarray(sc.ego[:3])[None], sc.goals]), axis=0)[1:, :2], axis=1)
    assert np.all(d >= 15.0) and np.all(d <= 60.0 + 1.0), d  # chord <= arc spacing U(20,60)
    env = S.RasterSim(road)
    env.reset(clip=c8, row=10, seed=3)
    rec = S.load_clip(c8)
    log = rec["traffic"]
    t0 = sc.t0
    for k in range(0, 30):
        obs, r, term, trunc, info = env.step(ZERO if k % 3 else 10)
        assert math.isfinite(r)
        if term or trunc:
            break
    # replay matches the recorded row at a recorded stamp
    tr_rows = [x for x in rec["rows"] if x.get("traffic")]
    row = tr_rows[5]
    a = log.at(row["t"])
    for ag in row["traffic"]:
        assert np.allclose(a[ag["id"]][:3], ag["pos"]), ag["id"]
    print(f"  real: 1461 drivable roads; clip_026 splits at 981/1247; clip_008 replay matches rows (t0={t0:.1f})")


# ----------------------------------------------------------------------------- Skeptic rework (r2)
def _road_state(road) -> dict:
    """Snapshot of a RoadIndex: every array and scalar attribute, for 'index unchanged' checks."""
    out = {}
    for k, v in vars(road).items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    return out


def _same_road_state(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape and x.dtype == y.dtype
                    and np.array_equal(x, y)):
                return False
        elif x != y:
            return False
    return True


def _stacked(z_lo=0.0, z_hi=3.0):
    return [straight_road(length=400.0, hw=4.0, z=z_lo), straight_road(length=400.0, hw=4.0, z=z_hi)]


def check_zgate_per_env_no_shared_mutation() -> None:
    road = S.RoadIndex(_stacked())
    before = _road_state(road)
    # ego at z=1.5: 1.5 m from both decks; gate 1.0 -> neither deck (off-road), gate 2.0 -> on road
    cases = [(1.0, False), (2.0, True)]
    acts = [ZERO, 10, 7, ZERO, 8]
    for gate, want_on in cases:
        ref_road = S.RoadIndex(_stacked())
        ref = S.RasterSim(ref_road, S.SimParams(z_gate=gate))
        shared = S.RasterSim(road, S.SimParams(z_gate=gate))
        out = []
        for env in (ref, shared):
            env.reset(scenario=scen(y=-2.0, z=1.5, v=5.0), seed=0)
            seq = []
            for a in acts:
                obs, r, term, trunc, info = env.step(a)
                seq.append((r, term, trunc, info["events"]["offroad"], obs["ego"].copy()))
                if term or trunc:
                    break
            out.append(seq)
        assert len(out[0]) == len(out[1])
        for (r0, t0, u0, o0, e0), (r1, t1, u1, o1, e1) in zip(*out):
            assert r0 == r1 and t0 == t1 and u0 == u1 and o0 == o1 and np.array_equal(e0, e1), (gate, out)
        assert out[1][0][3] == (not want_on), (gate, out[1][0])
        # the reset observation (observe() query) uses the env's gate too: ego[6] = on_road
        obs_reset = shared.reset(scenario=scen(y=-2.0, z=1.5, v=5.0), seed=0)
        assert bool(obs_reset["ego"][6]) == want_on, (gate, obs_reset["ego"])
    # two batch envs with different gates on one index, interleaved with scalar envs
    b_small = S.BatchSim(road, 2, S.SimParams(z_gate=1.0))
    b_big = S.BatchSim(road, 2, S.SimParams(z_gate=2.0))
    for b in (b_small, b_big):
        b.reset_env(0, scen(y=-2.0, z=1.5, v=5.0))
        b.reset_env(1, scen(y=-2.0, z=0.0, v=5.0))
    _, _, te_s, _, _ = b_small.step(np.array([ZERO, ZERO]))
    _, _, te_b, _, _ = b_big.step(np.array([ZERO, ZERO]))
    assert te_s.tolist() == [True, False] and te_b.tolist() == [False, False], (te_s, te_b)
    assert _same_road_state(before, _road_state(road)), "shared RoadIndex was mutated"
    # direct query: explicit gate vs index default
    q1 = road.query(np.array([[10.0, 0.0]]), np.array([1.5]), 1.0)
    q2 = road.query(np.array([[10.0, 0.0]]), np.array([1.5]), 2.0)
    assert q1["on_road"].tolist() == [False] and q2["on_road"].tolist() == [True]
    assert _same_road_state(before, _road_state(road))
    print("  z-gate per env: shared index == own index for gates 1.0/2.0 (scalar + batch), index unchanged")


def check_centerline_tie() -> None:
    from hypothesis import given, settings, strategies as st, HealthCheck

    road = S.RoadIndex([straight_road(hw=4.0)])  # two-way, 1 lane each side, 4 m lanes
    p = S.SimParams()
    co = p.center_offset
    # right lane centre, aligned: reference lane term
    env = S.RasterSim(road)
    env.reset(scenario=scen(y=-2.0, v=10.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    ref = info["terms"]["lane"]
    for y in (0.0, 1e-9, -1e-9):
        env.reset(scenario=scen(y=y, v=10.0, limit=20.0), seed=0)  # box centre exactly on the centre line
        obs, _, _, _, info = env.step(ZERO)
        assert info["terms"]["lane"] > -1.0, (y, info["terms"])
        assert obs["ego"][5] == 0.0, (y, obs["ego"][5])  # theta to lane
    # driving backwards on the centre line: the oncoming-direction lane is the aligned one
    env.reset(scenario=scen(x=100.0, y=0.0, psi=math.pi, v=10.0, limit=20.0), seed=0)
    obs, _, _, _, info = env.step(ZERO)
    assert info["terms"]["lane"] > -1.0, info["terms"]
    # clearly inside the oncoming lane and going the road's +x way: still wrong-way
    env.reset(scenario=scen(y=2.0, v=10.0, limit=20.0), seed=0)
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["lane"] < -1.0, info["terms"]

    fin = lambda lo, hi: st.floats(lo, hi, allow_nan=False, allow_infinity=False)  # noqa: E731

    @settings(max_examples=300, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(fin(-1e-6, 1e-6), fin(-0.3, 0.3), st.just(0.0))
    def prop(dy, dpsi, v):
        # rear-axle y chosen so the box centre (0.3*length ahead) sits dy from the centre line
        obs = env.reset(scenario=scen(y=dy - co * math.sin(dpsi), psi=dpsi, v=v, limit=20.0), seed=0)
        obs1, r, _, _, info = env.step(ZERO)
        # zero jerk, at rest: nothing moves, so the step's reward sees the same lane as the reset obs
        assert np.allclose(obs["ego"], obs1["ego"], rtol=0, atol=1e-12) and np.allclose(obs["pose"], obs1["pose"], rtol=0, atol=1e-12)
        assert info["terms"]["lane"] > -1.0, (dy, dpsi, v, info["terms"])
        assert abs(obs["ego"][5]) <= 0.3 + 1e-9, (dy, dpsi, obs["ego"][5])

    prop()
    # query-level: on the centre line, heading decides; 1 cm off, geometry decides
    hd = np.array([0.0, math.pi, math.pi, 0.0, 0.3])
    q = road.query(np.array([[5.0, 0.0], [5.0, 0.0], [5.0, -0.01], [5.0, 0.01], [5.0, 0.0]]), np.zeros(5), heading=hd)
    th = _wrap_np(hd - q["lane_head"])
    # [on line, +x] [on line, -x] [1 cm right, -x] [1 cm left, +x] [on line, 0.3 rad]
    assert np.allclose(np.cos(th), [1.0, 1.0, -1.0, -1.0, math.cos(0.3)]), th
    # without a heading the query keeps the geometric lane (left of centre line = oncoming)
    q = road.query(np.array([[5.0, 0.0]]), np.zeros(1))
    assert np.allclose(np.abs(_wrap_np(q["lane_head"])), math.pi), q["lane_head"]
    # a boundary between two lanes of the SAME direction is not a tie: the geometric lane is kept
    # (floor -> the left lane, lane_off = -2 m from its centre), whatever the ego heading
    for lanes in (dict(lanes_left=0, lanes_right=2, one_way=True), dict(lanes_left=2, lanes_right=2)):
        same = S.RoadIndex([S.road_from_centerline([(x, 0, 0) for x in np.linspace(-50, 350, 41)], 4.0, **lanes)])
        yb, half_lw = (0.0, 2.0) if lanes["lanes_left"] == 0 else (-2.0, 1.0)  # boundary between two +x lanes
        for h in (0.0, math.pi):
            q = same.query(np.array([[5.0, yb]]), np.zeros(1), heading=np.array([h]))
            assert np.allclose(q["lane_off"], -half_lw) and np.allclose(q["lane_head"], 0.0), (lanes, h, q["lane_off"], q["lane_head"])
    print("  centre-line tie: ego on the centre line is not wrong-way (heading-aligned lane), 300 prop cases")


def _wrap_np(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _many_agents(n_far=20, n_near=20):
    rows = []
    for t in np.arange(0.0, 61.0, 0.5):
        tr = []
        for j in range(n_far):
            tr.append({"id": j, "pos": [300.0 + 5.0 * j, 50.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0})
        for j in range(n_near):
            tr.append({"id": 1000 + j, "pos": [15.0 + 2.0 * j, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0})
        rows.append({"t": float(t), "traffic": tr})
    return S.TrafficLog.from_rows(rows)


def check_traffic_cap_nearest() -> None:
    road = S.RoadIndex([straight_road(hw=4.0)])
    log = _many_agents()
    p = S.SimParams(max_agents=8)
    sc = scen(y=-2.0, v=5.0, traffic=log)
    g = sc.traffic_grid(p)
    co = p.center_offset
    ego = np.array([co, -2.0])
    # expected: the 8 agents with the smallest closest approach to the ego spawn
    best = {}
    for aid, tr in log.tracks.items():
        best[aid] = float(np.hypot(*(tr[:, 1:3] - ego).T).min())
    want = sorted(best, key=lambda a: (best[a], str(a)))[:8]
    assert sorted(g["ids"]) == sorted(want), (sorted(g["ids"]), sorted(want))
    assert all(a >= 1000 for a in g["ids"]), g["ids"]
    # collision with a near high-id car still happens through the capped grid
    env = S.RasterSim(road, S.SimParams(max_agents=8, max_steps=40))
    env.reset(scenario=scen(y=-2.0, v=10.0, traffic=log), seed=0)
    hit = False
    for _ in range(20):
        _, _, term, _, info = env.step(ZERO)
        hit |= info["events"]["collision"]
        if term:
            break
    assert hit
    # under budget: nothing dropped
    g2 = sc.traffic_grid(S.SimParams(max_agents=64))
    assert len(g2["ids"]) == 40
    # spawn far from the world origin (so "distance to origin" is not "distance to ego")
    sc_far = scen(x=150.0, y=-2.0, v=5.0, traffic=log)
    g3 = sc_far.traffic_grid(p)
    ego_far = np.array([150.0 + co, -2.0])
    best = {aid: float(np.hypot(*(tr[:, 1:3] - ego_far).T).min()) for aid, tr in log.tracks.items()}
    want = sorted(best, key=lambda a_: (best[a_], str(a_)))[:8]
    assert sorted(g3["ids"]) == sorted(want), (sorted(g3["ids"]), sorted(want))
    # closest approach over the episode, not the distance at t0: id 50 starts 200 m ahead and drives
    # past the ego; ids 1000+ sit ~15-50 m ahead; id 51 sits 60 m behind
    rows = []
    for t in np.arange(0.0, 61.0, 0.5):
        tr = [{"id": 50, "pos": [200.0 - 5.0 * t, -2.0, 0.0], "heading_rad": math.pi, "length_m": 4.6, "width_m": 2.0},
              {"id": 51, "pos": [-60.0, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0}]
        for j in range(6):
            tr.append({"id": 1000 + j, "pos": [15.0 + 7.0 * j, -2.0, 0.0], "heading_rad": 0.0, "length_m": 4.6, "width_m": 2.0})
        rows.append({"t": float(t), "traffic": tr})
    g4 = scen(y=-2.0, v=0.0, traffic=S.TrafficLog.from_rows(rows)).traffic_grid(S.SimParams(max_agents=7))
    assert 50 in g4["ids"] and 51 not in g4["ids"] and len(g4["ids"]) == 7, g4["ids"]
    print("  traffic cap keeps the 8 agents nearest the ego spawn (far low ids dropped)")


def _excess(road, P):
    """Distance from points P (N,3) to the nearest road corridor edge on the same deck (brute force)."""
    p = P[:, :2]
    rel = p[:, None, :] - road.a[None]
    t = np.clip((rel * road.u[None]).sum(2) / road.len[None], 0.0, 1.0)
    cp = road.a[None] + (road.b - road.a)[None] * t[..., None]
    d = np.hypot(*(p[:, None, :] - cp).transpose(2, 0, 1))
    hw = road.wa[None] + t * (road.wb - road.wa)[None]
    z = road.za[None] + t * (road.zb - road.za)[None]
    return np.where(np.abs(z - P[:, 2][:, None]) < 3.0, d - hw, np.inf).min(1)


def check_width_margin_synthetic() -> None:
    # two corridors of half-width 4 m with a 20 m gap between them: a true map gap
    roads = [straight_road(length=200.0, hw=4.0, x0=0.0, y=0.0), straight_road(length=200.0, hw=4.0, x0=0.0, y=28.0)]
    pts = np.array([[100.0, 5.0], [100.0, 6.0], [100.0, 14.0], [100.0, 22.0]])
    z = np.zeros(4)
    r0 = S.RoadIndex(roads)
    r25 = S.RoadIndex(roads, width_margin=2.5)
    assert r0.query(pts, z)["on_road"].tolist() == [False, False, False, False]
    assert r25.query(pts, z)["on_road"].tolist() == [True, True, False, True]  # gap middle stays off-road
    ex = _excess(r0, np.column_stack([pts, z]))
    assert np.allclose(ex, [1.0, 2.0, 10.0, 2.0]), ex
    assert np.all(ex[~r25.query(pts, z)["on_road"]] > 2.5)
    print("  width_margin 2.5: covers a 2 m corridor shortfall, not a 10 m map gap (synthetic)")


def check_width_margin_real() -> None:
    if not CLIPS.is_dir():
        skip_check("check_width_margin_real", f"{CLIPS} not on this host")
        return
    clip = CLIPS / "clip_008_heavy_traffic_west_coast_usa"
    rows = [json.loads(l) for l in open(clip / "state.jsonl")]
    sel = [x for x in rows if 247 <= x["i"] <= 270]
    P = np.array([x["ego"]["pos"] for x in sel])
    res = {}
    for wm in (0.0, 2.5):
        road = S.RoadIndex.from_fixture(ROADS, width_margin=wm)
        res[wm] = road.query(P[:, :2], P[:, 2])["on_road"]
        ex = _excess(road, P)
    assert len(sel) == 24
    assert not res[0.0].any() and not res[2.5].any(), (res[0.0].sum(), res[2.5].sum())
    far = ex > 2.5
    assert far.sum() == 22, far.sum()
    assert np.all(~res[2.5][far])
    tot = on = 0
    road = S.RoadIndex.from_fixture(ROADS, width_margin=2.5)
    for d in sorted(CLIPS.glob("clip_*")):
        rr = [json.loads(l) for l in open(d / "state.jsonl")]
        Q = np.array([x["ego"]["pos"] for x in rr])
        on += int(road.query(Q[:, :2], Q[:, 2])["on_road"].sum())
        tot += len(rr)
    assert tot == 3580 and on == 3430, (on, tot)
    print(f"  width_margin 2.5 real: clip_008 i=247-270 all off-road (22/24 > 2.5 m outside the corridor, "
          f"max {ex.max():.1f} m); all clips on-road {on}/{tot}")



# ----------------------------------------------------------------------------- one-way lane direction (BeamNG ground truth)
def check_oneway_lane_direction() -> None:
    """On a oneWay DecalRoad every lane runs along node order (reversed when flipDirection=1),
    whatever lanesLeft/lanesRight say. Two-way roads keep: lanesRight along, lanesLeft against,
    flipDirection swaps them. (Recorded traffic: 99.7% of 3,923 samples on flip=0 one-way roads
    drive along node order, also on lanesLeft-only roads; see check_oneway_real_traffic.)"""
    from hypothesis import given, settings, strategies as st, HealthCheck

    def rd(ll, lr, one_way, flip, hw=4.0):
        return S.RoadIndex([S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 350, 41)], hw,
                                                   lanes_left=ll, lanes_right=lr, one_way=one_way, flip=flip)])

    ys = np.array([-3.9, -2.0, -0.3, 0.3, 2.0, 3.9])
    xy = np.stack([np.full(6, 10.0), ys], 1)
    for ll, lr in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (2, 1), (3, 0), (2, 2)):
        for flip in (False, True):
            q = rd(ll, lr, True, flip).query(xy, np.zeros(6))
            want = math.pi if flip else 0.0
            assert np.allclose(np.abs(_wrap_np(q["lane_head"] - want)), 0.0, atol=1e-12), (ll, lr, flip, q["lane_head"])
            assert np.allclose(q["lane_off"], q["lane_off"]) and np.all(q["on_road"])
    # lane_off on a lanesLeft-only one-way road is measured from the lane centre in the travel direction
    q = rd(2, 0, True, False).query(np.array([[10.0, -2.0], [10.0, 2.0]]), np.zeros(2))
    assert np.allclose(q["lane_off"], [0.0, 0.0]), q["lane_off"]        # 2 lanes of 4 m: centres at -2 and +2
    # ego driving along node order on a lanesLeft-only one-way road is aligned; backwards is wrong-way
    env = S.RasterSim(rd(1, 0, True, False))
    obs = env.reset(scenario=scen(y=0.0, psi=0.0, v=8.0, limit=20.0), seed=0)
    assert abs(obs["ego"][5]) < 1e-12, obs["ego"]
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["lane"] > -0.5, info["terms"]
    obs = env.reset(scenario=scen(x=100.0, y=0.0, psi=math.pi, v=8.0, limit=20.0), seed=0)
    assert abs(abs(obs["ego"][5]) - math.pi) < 1e-9, obs["ego"]
    _, _, _, _, info = env.step(ZERO)
    assert info["terms"]["lane"] < -1.0, info["terms"]
    # two-way roads are unchanged: right lane along, left against; flip swaps
    for ll, lr, flip, y_fwd in ((1, 1, False, -2.0), (1, 1, True, 2.0), (2, 2, False, -3.0), (2, 2, True, 3.0)):
        r = rd(ll, lr, False, flip)
        a = r.query(np.array([[10.0, y_fwd]]), np.zeros(1))["lane_head"][0]
        b = r.query(np.array([[10.0, -y_fwd]]), np.zeros(1))["lane_head"][0]
        assert abs(a) < 1e-12 and abs(abs(b) - math.pi) < 1e-12, (ll, lr, flip, a, b)
    # the lane tie never fires on a one-way road (no opposite-direction boundary)
    r = rd(2, 2, True, False)
    q = r.query(np.array([[5.0, 0.0], [5.0, 0.0]]), np.zeros(2), heading=np.array([0.0, math.pi]))
    assert np.allclose(q["lane_head"], 0.0), q["lane_head"]
    q1 = rd(1, 1, True, False).query(np.array([[5.0, 0.0], [5.0, 0.0]]), np.zeros(2), heading=np.array([0.0, math.pi]))
    assert np.allclose(q1["lane_head"], 0.0), q1["lane_head"]
    for ll, lr in ((1, 1), (2, 0), (1, 0), (3, 1), (1, 2), (0, 2)):     # every lane boundary of every layout, both flips
        for flip in (False, True):
            rr = rd(ll, lr, True, flip)
            hw = 4.0
            lw = 2 * hw / (ll + lr)
            yb = np.array([-hw + lw * j for j in range(1, ll + lr)] or [0.0])
            for h in (0.0, math.pi):
                q = rr.query(np.stack([np.full(len(yb), 5.0), yb], 1), np.zeros(len(yb)), heading=np.full(len(yb), h))
                want = math.pi if flip else 0.0
                assert np.allclose(np.abs(_wrap_np(q["lane_head"] - want)), 0.0, atol=1e-12), (ll, lr, flip, h, q["lane_head"])
    # oneWay written as 'true' / 'True' / '1' (BeamNG json strings) is parsed alike; '0' / 'false' are two-way
    base = S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 350, 41)], 4.0, lanes_left=1, lanes_right=0)
    for val, one in (("1", True), ("true", True), ("True", True), ("0", False), ("false", False)):
        rr = S.RoadIndex([dict(base, oneWay=val)])
        lh = rr.query(np.array([[10.0, 0.0]]), np.zeros(1))["lane_head"][0]
        assert (abs(lh) < 1e-12) == one, (val, lh)

    @settings(max_examples=200, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
    @given(st.integers(0, 4), st.integers(0, 4), st.booleans(), st.floats(0.0, 1.0), st.floats(-2.0, 2.0))
    def prop(ll, lr, flip, frac, angle):
        if ll + lr == 0:
            return
        hw = 1.5 * (ll + lr)
        road = S.RoadIndex([S.road_from_centerline([(float(x) * math.cos(angle), float(x) * math.sin(angle), 0.0)
                                                    for x in np.linspace(-50, 350, 41)], hw, lanes_left=ll, lanes_right=lr,
                                                   one_way=True, flip=flip)])
        d = (2.0 * frac - 1.0) * (hw - 1e-6)
        x = 100.0   # a node cross-section: the original value that exposed the ~1e-16 gap between two collinear segments (fixed, see check_node_cross_section_gap)
        p = np.array([[x * math.cos(angle) - d * math.sin(angle), x * math.sin(angle) + d * math.cos(angle)]])
        q = road.query(p, np.zeros(1))
        assert q["on_road"][0]
        want = _wrap_np(angle + (math.pi if flip else 0.0))
        assert abs(_wrap_np(q["lane_head"][0] - want)) < 1e-9, (ll, lr, flip, d, q["lane_head"])

    prop()
    print("  one-way: every lane along node order (reverse with flip), any lanesLeft/Right; two-way unchanged; 200 prop cases")


def check_oneway_real_traffic() -> None:
    if not CLIPS.is_dir():
        skip_check("check_oneway_real_traffic", f"{CLIPS} not on this host")
        return
    import gzip
    with gzip.open(ROADS, "rt", encoding="utf-8") as fh:
        rn = json.load(fh)["road_network"]
    roads = [r for r in (rn.values() if isinstance(rn, dict) else rn) if r.get("material") != "bank_erosion"]
    idx = S.RoadIndex(roads, width_margin=2.5)
    ow = np.array([str(r.get("oneWay")) == "1" for r in roads])
    fl = np.array([str(r.get("flipDirection")) in ("1", "true") for r in roads])
    pts = {"traffic": [], "ego": []}
    for cd in sorted(CLIPS.glob("clip_*")):
        c = S.load_clip(cd)
        for arr in c["traffic"].tracks.values():
            for i in range(len(arr) - 1):
                dt = arr[i + 1, 0] - arr[i, 0]
                dx, dy = arr[i + 1, 1] - arr[i, 1], arr[i + 1, 2] - arr[i, 2]
                if 0 < dt <= 1.5 and math.hypot(dx, dy) / dt >= 3.0:
                    pts["traffic"].append((0.5 * (arr[i, 1] + arr[i + 1, 1]), 0.5 * (arr[i, 2] + arr[i + 1, 2]), arr[i, 3], math.atan2(dy, dx)))
        for a, b in zip(c["rows"][:-1], c["rows"][1:]):
            p0, p1 = a["ego"]["pos"], b["ego"]["pos"]
            dt = float(b["t"]) - float(a["t"])
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            if 0 < dt <= 1.5 and math.isfinite(dx + dy + p0[2]) and math.hypot(dx, dy) / dt >= 3.0:
                pts["ego"].append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), p0[2], math.atan2(dy, dx)))
    res = {}
    for kind, P_ in pts.items():
        a = np.array(P_)
        q = idx.query(a[:, :2], a[:, 2], 1.5)
        on = q["on_road"]
        agree = np.cos(a[:, 3] - q["lane_head"]) > 0.0
        ri = idx.road[np.maximum(q["seg"], 0)]
        res[kind] = (on, agree, ow[ri], fl[ri])
    on, agree, o, f = res["traffic"]
    m = on & o & ~f
    assert m.sum() > 3000, m.sum()
    tw = float(agree[m].mean())
    assert tw >= 0.99, f"traffic on flip=0 one-way roads agrees with the sim lane direction {tw:.3f}"
    m2 = on & ~o & ~f
    m2agree = float(agree[m2].mean())
    assert m2.sum() > 100 and m2agree >= 0.85, (m2.sum(), m2agree)   # two-way: unchanged, 0.91 measured
    on, agree, o, f = res["ego"]
    m = on & o & ~f
    assert m.sum() > 2000 and agree[m].mean() >= 0.93, (m.sum(), agree[m].mean())      # logged AI ego, 0.96 measured
    print(f"  real traffic/ego vs sim lane direction: traffic on flip=0 one-way {tw:.3f}, two-way {m2agree:.3f}; ego on one-way {agree[m].mean():.3f}")


# ----------------------------------------------------------------------------- Skeptic fix: node cross-section gap
GAP_ANGLE = 0.5621654311329259     # road heading (rad) of the hypothesis case that first showed the gap
GAP_FRAC = 0.5621654311329259      # lateral position fraction, d = +1.492 m across a 24 m (4 + 4 lanes) road
GAP_X = 100.0                      # along-road coordinate of an interior node (nodes every 10 m from -50)


def _gap_road(angle=GAP_ANGLE):
    return S.RoadIndex([S.road_from_centerline([(float(s) * math.cos(angle), float(s) * math.sin(angle), 0.0)
                                                for s in np.linspace(-50, 350, 41)], 12.0, lanes_left=4, lanes_right=4,
                                               one_way=True)])


def _along(x, d, angle):
    return np.array([x * math.cos(angle) - d * math.sin(angle), x * math.sin(angle) + d * math.cos(angle)])


def check_node_cross_section_gap() -> None:
    """A point exactly on the cross-section of an interior node, inside the road width, must read
    on-road: the two collinear segments meeting at the node can both miss it by ~1e-16 in t
    (one has t = 1 + 2e-16, the other t = -4e-17). Pinned at the point that exposed it."""
    road = _gap_road()
    hw = 12.0
    d = (2.0 * GAP_FRAC - 1.0) * (hw - 1e-6)
    p = _along(GAP_X, d, GAP_ANGLE)
    q = road.query(p[None], np.zeros(1))
    assert q["on_road"][0], ("pinned node cross-section point reads off-road", p, d)
    # every interior node of this road, several lateral offsets, several road angles
    bad = 0
    tot = 0
    for ang in np.linspace(-2.0, 2.0, 17):
        r = _gap_road(float(ang))
        for xn in np.arange(-30.0, 330.0, 10.0):
            for dd in (-11.9, -6.0, 0.0, 1.492, 6.0, 11.9):
                tot += 1
                if not r.query(_along(float(xn), dd, float(ang))[None], np.zeros(1))["on_road"][0]:
                    bad += 1
    assert bad == 0, f"{bad}/{tot} node cross-section points read off-road"
    print(f"  node cross-section: pinned gap point on-road; {tot} node cross-section points over 17 angles, 0 off-road")


def check_segment_range_tolerance_bound() -> None:
    """The node-gap tolerance (SEG_RANGE_TOL_M) may only move the road-end boundary by at most 1e-9 m
    along the road: a point 5e-9 m or more past a free road end (and not in a joint) stays off-road,
    and a point that far before the start does too. Road ends of a straight road along +x."""
    road = S.RoadIndex([straight_road(length=200.0, hw=4.0, x0=0.0)])   # x in [0, 200]
    assert S.SEG_RANGE_TOL_M <= 1e-9
    for over in (5e-9, 1e-8, 1e-6, 0.01, 1.0):
        pts = np.array([[-over, 0.0], [-over, 3.0], [200.0 + over, 0.0], [200.0 + over, -3.0]])
        on = road.query(pts, np.zeros(4))["on_road"]
        assert not on.any(), (over, on)
    # inside the road, points up to the free ends are on-road
    on = road.query(np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 0.0]]), np.zeros(3))["on_road"]
    assert on.all(), on
    # the lateral edge is not widened by the tolerance
    assert not road.query(np.array([[50.0, 4.0 + 1e-6], [50.0, -4.0 - 1e-6]]), np.zeros(2))["on_road"].any()
    # ...and it must be there at BOTH free ends: a point 5e-10 m past the start, and one 5e-10 m past
    # the end, is inside the tolerance and reads on-road
    on = road.query(np.array([[-5e-10, 0.0], [200.0 + 5e-10, 0.0], [-5e-10, 2.0], [200.0 + 5e-10, -2.0]]), np.zeros(4))["on_road"]
    assert on.all(), on
    print("  segment-range tolerance <= 1e-9 m: points >= 5e-9 m past a free road end stay off-road")


def check_flip_reverses_oneway_lanes_low_evidence() -> None:
    """LOW-EVIDENCE (4 roads, 10 traffic samples): on a one-way road with flipDirection=1 every lane
    runs AGAINST node order; with flipDirection=0 it runs along it.

    Evidence for flip=1 is thin: recorded traffic on flip=1 one-way roads is 7 of 10 samples against
    node order on 4 roads (roads 164, 213, 1217 against: 7 samples; road 220 at cos +0.56, i.e. oblique,
    along: 3 samples); the logged ego adds 5 oblique samples on a 5th road. flip=0 is well supported
    (99.7% of 3,923 traffic samples along). This test pins the rule as implemented; it does not
    establish it. See research/argus-oneway/flip1_evidence.log."""
    for ll, lr in ((0, 1), (1, 0), (1, 1), (2, 1), (3, 0)):
        for flip, want in ((False, 0.0), (True, math.pi)):
            r = S.RoadIndex([S.road_from_centerline([(x, 0.0, 0.0) for x in np.linspace(-50, 350, 41)], 4.0,
                                                     lanes_left=ll, lanes_right=lr, one_way=True, flip=flip)])
            q = r.query(np.array([[10.0, -2.0], [10.0, 2.0], [10.0, 0.0]]), np.zeros(3))
            assert np.allclose(np.abs(_wrap_np(q["lane_head"] - want)), 0.0, atol=1e-12), (ll, lr, flip, q["lane_head"])
            assert q["on_road"].all()
    print("  LOW-EVIDENCE: flipDirection=1 reverses every one-way lane (pinned rule, 4 roads / 10 samples)")


def main() -> int:
    t = time.perf_counter()
    check_actions()
    check_dynamics_oracle()
    check_rest_and_straight()
    check_determinism_and_reset()
    check_reward_sum_and_terms()
    check_goals()
    check_offroad_geometry()
    check_deck_zgate()
    check_traffic_replay()
    check_collision()
    check_obb_overlap_oracle()
    check_signals_hook()
    check_batch_equals_scalar()
    check_truncation()
    check_split_segments()
    check_guards_and_fuzz()
    check_render_hook()
    check_bounds_property()
    check_real_fixture_and_clips()
    check_zgate_per_env_no_shared_mutation()
    check_centerline_tie()
    check_traffic_cap_nearest()
    check_width_margin_synthetic()
    check_width_margin_real()
    check_oneway_lane_direction()
    check_node_cross_section_gap()
    check_oneway_real_traffic()
    check_segment_range_tolerance_bound()
    check_flip_reverses_oneway_lanes_low_evidence()
    print(f"test_raster_sim: OK ({time.perf_counter() - t:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
