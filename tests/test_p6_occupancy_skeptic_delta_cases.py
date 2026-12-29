"""R4.1 additions: Skeptic's two Major repros, burst skips, and K13/K24/K27 mutants."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import python.perception.occ_ego as occ_ego
from python.perception.occ_geometry import DEFAULT_GRID
from python.perception.occ_out import OccRuntime
from python.perception.occ_outputs import OccTracker
from python.perception.occ_sparse import OccPrediction
from test_p6_simt_egomotion import _r21_occ_net


def scene_factory():
    g = DEFAULT_GRID
    rng = np.random.default_rng(11)
    posts = np.stack([rng.uniform(-16, 16, 100), rng.uniform(4, 45, 100)], 1)
    posts = posts[np.abs(posts[:, 0]) > 3.5]

    def make(shift, initial=False):
        pts = posts.copy()
        pts[:, 1] -= shift
        keys, probs = [], []
        for z in (0.4, 0.8, 1.2):
            xyz = np.concatenate([pts, np.full((len(pts), 1), z)], 1)
            k = g.keys_of(xyz[g.inside(xyz)])
            keys.append(k)
            probs.append(np.full(len(k), 0.9, np.float32))
        if initial:
            m = np.array([[10.0, -6.0, 2.0]])
            if bool(g.inside(m)[0]):
                keys.append(g.keys_of(m))
                probs.append(np.array([0.85], np.float32))
        k = np.concatenate(keys)
        prob = np.concatenate(probs)
        k, idx = np.unique(k, return_index=True)
        return OccPrediction(k, prob[idx], np.zeros(len(k), np.uint8), 0, int(k.size), (0, 0, int(k.size)))

    return make


def memory(rt):
    m = rt.memory
    return tuple(a.copy() for a in (m.keys, m.cls, m.prob, m.seen))


def assert_memory(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_skeptic_memory_240_retained_on_duplicate():
    """Major 1: at 0.5005, R4 reduced memory from 240 to 0; 5d550635 retained 240."""
    make = scene_factory()

    def run(inject):
        net, imgs = _r21_occ_net(0)
        current = [None]
        net.predict = lambda *_a, **_k: current[0]
        rt = OccRuntime(net, memory=True)
        out = {}
        for i in range(11):
            t = round(0.1 * i, 6)
            entries = [(t, t)]
            if inject and i == 5:
                entries.append((0.5005, 0.5))
            for stamp, scene_t in entries:
                current[0] = make(12.0 * scene_t, initial=(stamp == 0.0))
                msg = rt.step(imgs, 1000.0 + stamp, sim_t=stamp)
                out[stamp] = (int(rt.memory.keys.size), int(msg["counts"]["cells_out"]),
                              memory(rt), bool(rt.ego._last.ok))
        return out

    base, dup = run(False), run(True)
    assert dup[0.5][0] == 240
    assert dup[0.5005][3] is False
    assert dup[0.5005][0] == 240, ("Skeptic memory wipe", dup[0.5][0], dup[0.5005][0])
    assert dup[0.5005][1] == 240
    assert_memory(dup[0.5005][2], dup[0.5][2])
    for t in (0.6, 0.7, 0.8):
        assert dup[t][0] == base[t][0] == 240
        assert dup[t][1] == base[t][1] == 240
        assert_memory(dup[t][2], base[t][2])


def run_motion(injected, wall_clock=False):
    net, imgs = _r21_occ_net(0)
    make = scene_factory()
    current = [None]
    net.predict = lambda *_a, **_k: current[0]
    rt = OccRuntime(net, memory=True)
    ego = occ_ego.EgoMotion(grid=net.grid)
    tracker = OccTracker(min_frames=2)
    pairs, mem, comp = [], [], []

    frames = []

    def identity(keys):
        for arr, pos, frame in frames:
            if np.asarray(keys) is arr or np.shares_memory(np.asarray(keys), arr):
                return pos, frame
        raise AssertionError("unknown odometry frame")

    def odometry(prev_keys, prev_cls, keys, cls, **kw):
        a, b = identity(prev_keys)[0], identity(keys)[0]
        pairs.append((a, b))
        return b - a, 0.0, 1.0

    original_memory = rt.memory.step

    def memory_step(*args, **kw):
        mem.append((kw["dt"], kw["fwd"]))
        return original_memory(*args, **kw)

    original_comp = OccTracker._compensate

    def compensate(self, dt, speed, yaw):
        if self is tracker:
            comp.append(dt)
        return original_comp(self, dt, speed, yaw)

    rt.memory.step = memory_step
    times = sorted([round(0.1 * i, 6) for i in range(9)] + list(injected))
    rows = {}
    with mock.patch.object(occ_ego, "occ_odometry", odometry):
        with mock.patch.object(OccTracker, "_compensate", compensate):
            for j, t in enumerate(times):
                p = make(12.0 * t, initial=(j == 0))
                position = 12.0 * t
                keys = np.asarray(p.keys, dtype=np.int64).copy()
                frames.append((keys, position, j))
                current[0] = OccPrediction(keys, p.prob, p.cls, p.n_coarse, p.n_fine, p.stage_queries)
                wall = 1000.0 + t
                kw = {} if wall_clock else {"sim_t": t}
                pairs.clear(); mem.clear(); comp.clear()
                msg = rt.step(imgs, wall, **kw)
                runtime_pairs = list(pairs)
                pairs.clear()
                est = ego.update(keys, p.cls, wall, **kw)
                tracker.update([obj(20.0)], wall, ego_speed_mps=est.speed_mps, **kw)
                e = rt.ego._last
                rows[t] = dict(
                    t=t, clock=wall if wall_clock else t, pos=position, frame=j,
                    runtime_pairs=runtime_pairs, pairs=list(pairs),
                    ego=(e.speed_mps, e.yaw_rate, e.ok), direct=(est.speed_mps, est.yaw_rate, est.ok),
                    anchor=identity(rt.ego._prev[0])[1], anchor_t=rt.ego._prev[2],
                    direct_anchor=identity(ego._prev[0])[1], direct_t=ego._prev[2],
                    runtime_t=rt._prev_t, tracker_t=tracker._t,
                    sources=(rt.ego._prev_clock_src, ego._prev_clock_src, rt._prev_clock_src, tracker._clock_src),
                    mem=memory(rt), mem_call=mem[-1], msg_dt=msg["ego"]["dt_s"],
                    count=int(msg["counts"]["cells_out"]), comp=list(comp),
                    tracker=[list(tr.hist) for tr in tracker.tracks],
                )
    return rows


def obj(y):
    return {"x": 0.0, "y": y, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}


def check_transition(rows, anchor, skipped, nxt, source="sim_t"):
    a = rows[anchor]
    assert a["ego"][2] is True
    for t in skipped:
        x = rows[t]
        assert x["ego"] == (a["ego"][0], a["ego"][1], False), (t, x["ego"])
        assert x["direct"] == (a["direct"][0], a["direct"][1], False)
        assert x["runtime_pairs"] == [] and x["pairs"] == []
        assert x["anchor"] == a["frame"] and x["direct_anchor"] == a["frame"]
        assert x["anchor_t"] == x["direct_t"] == x["runtime_t"] == x["tracker_t"] == a["clock"]
        assert x["sources"] == (source,) * 4
        assert len(a["mem"][0]) > 0
        assert_memory(x["mem"], a["mem"])
        assert x["tracker"] == a["tracker"]
        assert x["msg_dt"] == 0.0
    n = rows[nxt]
    expected_dt = n["clock"] - a["clock"]
    expected_disp = n["pos"] - a["pos"]
    assert n["pairs"] == [(a["pos"], n["pos"])], n["pairs"]
    assert n["runtime_pairs"] == [(a["pos"], n["pos"])], n["runtime_pairs"]
    assert n["mem_call"][0] == expected_dt
    assert n["comp"] == [expected_dt]
    assert n["msg_dt"] == round(expected_dt, 6)
    assert n["ego"] == (expected_disp / expected_dt, 0.0, True)
    assert n["direct"] == (expected_disp / expected_dt, 0.0, True)
    speed = expected_disp / expected_dt
    assert n["mem_call"][1] == speed * expected_dt
    assert math.isclose(n["mem_call"][1], expected_disp, rel_tol=0.0, abs_tol=1e-12)
    assert n["anchor"] == n["frame"]


def test_skeptic_motion_6_to_7_2_includes_skipped_displacement():
    """Major 2: R4 compared 6.006 -> 7.2; the fixed frame compares 6.0 -> 7.2."""
    rows = run_motion([0.5005])
    assert rows[0.5]["pos"] == 6.0
    assert rows[0.5005]["pos"] == 12.0 * 0.5005
    check_transition(rows, 0.5, [0.5005], 0.6)
    n = rows[0.6]
    assert n["pairs"] == [(6.0, 12.0 * 0.6)]
    assert n["mem_call"][0] == 0.6 - 0.5


def test_burst_of_sub_ms_frames_retains_anchor_and_occupancy():
    for wall_clock in (False, True):
        source = "wall_t" if wall_clock else "sim_t"
        burst = [0.5003, 0.5006, 0.5009]
        rows = run_motion(burst, wall_clock)
        check_transition(rows, 0.5, burst, 0.6, source)
        base = run_motion([], wall_clock)
        for t in (0.6, 0.7, 0.8):
            assert rows[t]["count"] == base[t]["count"]
            assert_memory(rows[t]["mem"], base[t]["mem"])

        # A longer burst accumulates past 1 ms: 0.5012 is accepted, and the
        # following short frames retain that new anchor.
        longer = [0.5003, 0.5006, 0.5009, 0.5012, 0.5015, 0.5018]
        rows = run_motion(longer, wall_clock)
        check_transition(rows, 0.5, longer[:3], 0.5012, source)
        check_transition(rows, 0.5012, longer[4:], 0.6, source)


def test_k13_out_of_bounds_reading_resets_nonzero_estimate_to_zero():
    k = np.zeros(0, np.int64)
    c = np.zeros(0, np.uint8)
    readings = [
        (15.0, 0.03),    # 150 m/s
        (-3.0, 0.03),    # -30 m/s
        (1.2, 0.6),      # 6 rad/s
        (1.2, -0.6),
        (float("nan"), 0.0),
        (1.2, float("inf")),
    ]
    for fwd, dyaw in readings:
        ego = occ_ego.EgoMotion()
        ego.update(k, c, 100.0, sim_t=0.0)
        with mock.patch.object(occ_ego, "occ_odometry", lambda *_a, **_k: (1.2, 0.03, 1.0)):
            prev = ego.update(k, c, 100.1, sim_t=0.1)
        assert prev.ok and math.isclose(prev.speed_mps, 12.0) and math.isclose(prev.yaw_rate, 0.3)
        with mock.patch.object(occ_ego, "occ_odometry", lambda *_a, **_k: (fwd, dyaw, 1.0)):
            est = ego.update(k, c, 100.2, sim_t=0.2)
        assert (est.speed_mps, est.yaw_rate, est.ok) == (0.0, 0.0, False), (fwd, dyaw, est)


def test_k24_clip_render_timestamps_reject_bool_sim_t():
    from python.viz.clip_render import timestamps_of

    rows = [
        {"t": 5.0, "ego": {"sim_t": True}},
        {"t": 7.0, "ego": {"sim_t": False}},
        {"t": 9.0, "ego": {"sim_t": 2.5}},
        {"t": 11.0, "ego": {"sim_t": 0.0}},
        {"t": 13.0, "time": 12.0, "ego": {"sim_t": True}},
    ]
    assert timestamps_of(rows) == [5.0, 7.0, 2.5, 0.0, 13.0]


def test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds():
    def make():
        trk = OccTracker(min_frames=2)
        trk.update([obj(20.0)], 0.0, ego_speed_mps=0.0, sim_t=10.0)
        trk.update([obj(19.0)], 0.1, ego_speed_mps=0.0, sim_t=10.1)
        return trk

    for gap in (1000000.0 + 1.0, 5e6):
        trk = make()
        now = 10.1 + gap
        out = trk.update([obj(18.0)], 0.2, ego_speed_mps=10.0, sim_t=now)
        assert trk.tracks[0].hist == [(now, 0.0, 18.0)], trk.tracks[0].hist
        assert out[0].get("speed_mps") is None, out
        assert out[0]["motion"] == "unknown"

    # Exactly 1e6 seconds is not over the limit and retains history.
    trk = make()
    now = 10.1 + 1e6
    trk.update([obj(18.0)], 0.2, ego_speed_mps=0.0, sim_t=now)
    assert len(trk.tracks[0].hist) == 3, trk.tracks[0].hist
