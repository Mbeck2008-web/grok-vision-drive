"""R4.2 additions: Breaker's backward jump, reset threshold, jitter, 1 ms boundary and retained output."""
from __future__ import annotations

import json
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
import python.perception.occ_outputs as occ_outputs
from python.perception.occ_out import OccMemory, OccRuntime
from python.perception.occ_outputs import OccTracker
from python.perception.occ_sparse import OccPrediction
from test_p6_occupancy_clock_reset_cases import Stream, _start
from test_p6_occupancy_skeptic_delta_cases import obj, memory, assert_memory


class Controlled:
    """Ego moves 10 m/s; occupancy observations move 12 m/s, keyed by frame identity."""

    def __init__(self, wall_clock=False):
        s = Stream(wall_clock)
        self.net, self.imgs, self.make, self.wall_clock = s.net, s.imgs, s.make, wall_clock
        self.rt = OccRuntime(self.net, memory=True)
        self.ego = occ_ego.EgoMotion(grid=self.net.grid)
        self.tracker = OccTracker(min_frames=2)
        self.frames = []
        self.clears = 0
        self.i = 0

    def stamp(self, t):
        return 1800000000.0 + t if self.wall_clock else t

    def identity(self, keys):
        for arr, frame, pos in self.frames:
            if arr is keys:
                return frame, pos
        for arr, frame, pos in self.frames:
            if np.shares_memory(arr, keys):
                return frame, pos
        raise AssertionError("unknown odometry frame")

    def step(self, t, physical, vehicle_y=20.0, real_odometry=False):
        frame = self.i
        self.i += 1
        base = self.make(round(12.0 * physical, 6), initial=(frame == 0)) if real_odometry else self.make(
            0.0, initial=(frame == 0))
        keys = np.asarray(base.keys).copy()
        ego_keys = np.asarray(base.keys).copy()
        self.frames.extend([(keys, frame, 12.0 * physical), (ego_keys, frame, 10.0 * physical)])
        pred = OccPrediction(keys, np.asarray(base.prob).copy(), np.asarray(base.cls).copy(),
                             0, int(keys.size), (0, 0, int(keys.size)))
        self.net.predict = lambda *_a, **_k: pred
        calls, mem = [], []
        real = occ_ego.occ_odometry

        def odometry(pk, pc, ck, cc, **kw):
            a, pa = self.identity(pk)
            b, pb = self.identity(ck)
            if real_odometry:
                result = real(pk, pc, ck, cc, **kw)
            else:
                result = (pb - pa, 0.0, 1.0)
            calls.append(dict(prev=a, displacement=float(result[0])))
            return result

        runtime_memory = OccMemory.step
        real_reset = OccMemory.reset

        def mem_step(m, *a, **kw):
            mem.append(dict(dt=kw["dt"], fwd=kw["fwd"]))
            return runtime_memory(m, *a, **kw)

        def reset(m):
            if m is self.rt.memory and m.keys.size:
                self.clears += 1
            return real_reset(m)

        wall = self.stamp(t) if self.wall_clock else 1800000000.0 + frame * 0.1
        kw = {} if self.wall_clock else {"sim_t": t}
        before = int(self.rt.memory.keys.size)
        reset_before = self.clears
        with mock.patch.object(occ_ego, "occ_odometry", odometry), \
                mock.patch.object(OccMemory, "step", mem_step), \
                mock.patch.object(OccMemory, "reset", reset), \
                mock.patch.object(occ_outputs, "objects", lambda *_a, **_k: [obj(vehicle_y)]):
            e = self.ego.update(ego_keys, pred.cls, wall, **kw)
            self.tracker.update([obj(vehicle_y)], wall, ego_speed_mps=e.speed_mps, **kw)
            msg = self.rt.step(self.imgs, wall, **kw)
        if before and not self.rt.memory.keys.size and self.clears == reset_before:
            self.clears += 1
        return dict(frame=frame, t=self.stamp(t), ego=e, calls=calls, mem=mem[-1], msg=msg,
                    memory=memory(self.rt), clears=self.clears,
                    anchors=[self.ego._prev[2], self.rt.ego._prev[2], self.rt._prev_t,
                             self.rt.tracker._t, self.tracker._t],
                    tracks=[(tr.tid, list(tr.hist)) for tr in self.rt.tracker.tracks])


def test_small_backward_jump_catchup_measures_from_backward_frame():
    for wall_clock in (False, True):
        for real in (False, True):
            c = Controlled(wall_clock)
            rows = []
            for i, t in enumerate((10.0, 10.1, 10.2, 10.15, 10.25, 10.35)):
                rows.append(c.step(t, 0.1 * i, real_odometry=real))
            back, catch = rows[3], rows[4]
            assert back["anchors"] == [back["t"]] * 5, back["anchors"]
            assert not back["ego"].ok and catch["ego"].ok
            dt = catch["t"] - back["t"]
            assert abs(dt - 0.10) < 1e-6, dt
            assert catch["mem"]["dt"] == dt
            assert catch["msg"]["ego"]["dt_s"] == round(dt, 6)
            assert len(catch["calls"]) == 2, catch["calls"]
            ego_call, occ_call = catch["calls"]
            assert ego_call["prev"] == occ_call["prev"] == back["frame"], catch["calls"]
            assert abs(catch["ego"].speed_mps - ego_call["displacement"] / dt) < 1e-9
            occ_speed = catch["msg"]["ego"]["speed_mps"]
            assert catch["msg"]["ego"]["ok"] is True
            assert abs(occ_speed - occ_call["displacement"] / dt) <= 0.01, (occ_speed, occ_call, dt)
            assert abs(catch["mem"]["fwd"] - occ_call["displacement"]) < 1e-6, (catch["mem"], occ_call)
            assert abs(catch["ego"].speed_mps - (12.0 if real else 10.0)) < 1.0, catch["ego"]
            assert abs(occ_speed - 12.0) < 1.0, occ_speed
            for r in rows[2:]:
                assert r["memory"][0].size > 0
                assert [tid for tid, _ in r["tracks"]] == [rows[0]["tracks"][0][0]]


def _threshold(backstep, clear):
    for wall_clock in (False, True):
        c = Controlled(wall_clock)
        for i in range(3):
            last = c.step(3.0 + 0.25 * i, 0.1 * i)
        anchor = 3.5
        back_t = anchor - backstep
        y = 32.0 if clear else 20.0
        before_tracker = [tr.tid for tr in c.tracker.tracks]
        back = c.step(back_t, 0.3, vehicle_y=y)
        assert back["anchors"] == [c.stamp(back_t)] * 5, (backstep, back["anchors"])
        assert back["calls"] == []
        if clear:
            assert back["memory"][0].size == 0, (backstep, back["memory"][0].size)
            assert back["clears"] == 1
            assert [o["y"] for o in back["msg"]["objects"]] == [32.0]
            assert [tid for tid, _ in back["tracks"]] != [tid for tid, _ in last["tracks"]]
            assert [tr.tid for tr in c.tracker.tracks] != before_tracker
            assert (c.ego._last.speed_mps, c.ego._last.yaw_rate) == (0.0, 0.0)
        else:
            assert_memory(back["memory"], last["memory"])
            assert back["clears"] == 0
            assert [tid for tid, _ in back["tracks"]] == [tid for tid, _ in last["tracks"]]
            assert [tr.tid for tr in c.tracker.tracks] == before_tracker
            # A small backward step retains the last speed; only its confidence is dropped.
            assert last["ego"].speed_mps > 0
            assert (back["ego"].speed_mps, back["ego"].yaw_rate, back["ego"].ok) == (
                last["ego"].speed_mps, last["ego"].yaw_rate, False)
            assert back["msg"]["ego"]["speed_mps"] == last["msg"]["ego"]["speed_mps"] > 0
            assert back["msg"]["ego"]["ok"] is False
            for tr in c.rt.tracker.tracks + c.tracker.tracks:
                assert all(h[0] <= c.stamp(back_t) + 1e-9 for h in tr.hist), tr.hist
        catch = c.step(back_t + 0.1, 0.4, vehicle_y=y)
        dt = c.stamp(back_t + 0.1) - c.stamp(back_t)
        assert catch["mem"]["dt"] == dt
        assert catch["msg"]["ego"]["dt_s"] == round(dt, 6)
        assert [x["prev"] for x in catch["calls"]] == [back["frame"], back["frame"]]
        assert abs(catch["ego"].speed_mps - 10.0) < 1e-3
        assert catch["memory"][0].size > 0


def test_backward_step_0_4s_reanchors_without_clearing():
    _threshold(0.4, False)
    # The threshold itself is retained; only a strictly larger backward step clears.
    _threshold(0.5, False)


def test_backward_step_0_6s_reanchors_and_clears():
    _threshold(0.6, True)


def run_jitter(wall_clock=False, frames=200):
    """Alternating +/-0.5 ms jitter on an always forward-moving physical clock."""
    c = Controlled(wall_clock)
    physical = 0.0
    rows = []
    backward = 0
    previous = None
    for i in range(frames):
        if i:
            physical += 0.0003 if i % 2 else 0.020
        t = 10.0 + physical + (0.0005 if i % 2 == 0 else -0.0005)
        if previous is not None and t < previous:
            backward += 1
        previous = t
        rows.append(c.step(t, physical))
        # Keep identity lookup bounded; retain the current anchor arrays too.
        c.frames = c.frames[-6:]
    return c, rows, backward


def test_alternating_jitter_200_frames_keeps_memory_and_true_speed():
    for wall_clock in (False, True):
        c, rows, backward = run_jitter(wall_clock)
        assert len(rows) == 200
        assert backward == 100, backward
        assert c.clears == 0, ("memory clears", c.clears)
        track_id = rows[0]["tracks"][0][0]
        catchups = 0
        anchor = rows[0]
        for i, r in enumerate(rows):
            json.dumps(r["msg"], allow_nan=False)
            assert r["memory"][0].size > 0, i
            assert [tid for tid, _ in r["tracks"]] == [track_id], i
            e = r["msg"]["ego"]
            assert all(math.isfinite(float(v)) for v in
                       (r["ego"].speed_mps, r["ego"].yaw_rate, e["speed_mps"], e["yaw_rate_rps"])), i
            if i == 0:
                continue
            if i % 2:
                # Jitter-scale backstep (below 20 ms): skipped, the kept anchor stays.
                assert not r["ego"].ok and not e["ok"], (i, r["ego"], e)
                assert r["anchors"] == [anchor["t"]] * 5, (i, r["anchors"], anchor["t"])
            else:
                catchups += 1
                assert r["ego"].ok and e["ok"], (i, r["ego"], e)
                assert abs(r["ego"].speed_mps - 10.0) < 1.0, (i, r["ego"])
                assert abs(e["speed_mps"] - 12.0) < 1.0, (i, e)
                assert [x["prev"] for x in r["calls"]] == [anchor["frame"], anchor["frame"]]
                assert abs(r["mem"]["dt"] - (r["t"] - anchor["t"])) < 1e-12
                anchor = r
        assert catchups >= 99


def test_exact_one_millisecond_is_accepted_by_all_occupancy_components():
    c = Controlled()
    c.step(0.0, 0.0)
    exact = 0.001
    r = c.step(exact, 0.001)
    assert r["ego"].ok, r["ego"]
    assert r["msg"]["ego"]["ok"] is True, r["msg"]["ego"]
    assert r["anchors"] == [exact] * 5, r["anchors"]
    assert r["mem"]["dt"] == exact
    assert r["msg"]["ego"]["dt_s"] == 0.001, r["msg"]["ego"]
    assert len(r["calls"]) == 2
    assert [h[0] for h in c.rt.tracker.tracks[0].hist] == [0.0, exact]
    assert [h[0] for h in c.tracker.tracks[0].hist] == [0.0, exact]
    assert c.rt.memory.keys.size > 0

    # Just below the floor is skipped and retains the 1 ms anchor.
    below = 0.001999
    s = c.step(below, 0.0011)
    assert 0.0 < below - exact < 0.001
    assert s["calls"] == []
    assert s["anchors"] == [exact] * 5
    assert s["msg"]["ego"]["dt_s"] == 0.0


def test_forward_sub_ms_skip_emits_retained_state():
    from python.perception.occ_outputs import VEHICLE

    for wall_clock in (False, True):
        s = _start(wall_clock)
        # The accepted frame includes a vehicle, which occupancy memory does not store.
        original = s.make(1.8)
        accepted_pred = OccPrediction(np.asarray(original.keys).copy(), np.asarray(original.prob).copy(),
                                      np.asarray(original.cls).copy(), 0, int(len(original.keys)),
                                      (0, 0, int(len(original.keys))))
        accepted_pred.cls[0] = VEHICLE
        s.cache[(3.0, False)] = accepted_pred
        accepted = s.step(2.5, 3.0, 20.0)
        retained = tuple(a.copy() for a in s.rt.last_cells)
        assert VEHICLE in retained[1].tolist()
        stored = memory(s.rt)

        other = s.make(2.4)
        for k, t in enumerate((2.5003, 2.5006, 2.5)):
            s.cache[(4.0 + k, False)] = other
            row = s.step(t, 4.0 + k, 32.0)
            s.assert_anchor(2.5)
            assert row["msg"]["ego"]["ok"] is False
            assert_memory(tuple(a.copy() for a in s.rt.last_cells), retained)
            assert_memory(memory(s.rt), stored)
            for field in ("cells", "objects", "edges", "lanes"):
                assert row["msg"][field] == accepted["msg"][field], (t, field)
        row = s.step(float("nan"), 8.0, 32.0, nonfinite=True)
        assert_memory(tuple(a.copy() for a in s.rt.last_cells), retained)
        assert row["msg"]["cells"] == accepted["msg"]["cells"]

        # A skipped frame keeps the visibility context of the last accepted frame.
        cameras = s.rt._obs_ctx[1]
        occluders_before = np.asarray(s.rt._obs_ctx[2]).copy()
        assert len(cameras) > 1, cameras
        images = list(s.imgs)
        images[1] = None
        s.net.predict = lambda *_a, **_k: other
        degraded = (s.rt.step(images, 1800000000.0 + 2.5008) if wall_clock else
                    s.rt.step(images, 1800000003.0, sim_t=2.5008))
        assert degraded["ego"]["ok"] is False
        assert len(s.rt._obs_ctx[1]) == len(cameras)
        assert all(a is b for a, b in zip(s.rt._obs_ctx[1], cameras))
        np.testing.assert_array_equal(np.asarray(s.rt._obs_ctx[2]), occluders_before)
        assert degraded["edges"] == accepted["msg"]["edges"]

        # OccMemory itself must return the retained cells for a held tick.
        args, kw = s.memory_input
        assert kw.get("hold") is True and kw["dt"] == 0.0
        empty = tuple(a[:0] for a in args)
        held = s.rt.memory.step(*empty, **dict(kw, cams=[]))
        assert stored[0].size > 0
        np.testing.assert_array_equal(np.sort(held[0]), np.sort(stored[0]))
        assert_memory(memory(s.rt), stored)

        # The next accepted frame emits its own state again.
        nxt = s.step(2.6, 8.0, 32.0)
        assert nxt["msg"]["cells"] != accepted["msg"]["cells"]

    # With memory disabled, a skipped frame also repeats the previous output.
    s = Stream()
    s.rt = OccRuntime(s.net, memory=False)
    current = [s.make(0.0)]
    s.net.predict = lambda *_a, **_k: current[0]
    first_msg = s.rt.step(s.imgs, 1800000000.0, sim_t=1.0)
    current[0] = s.make(1.2)
    skipped_msg = s.rt.step(s.imgs, 1800000000.1, sim_t=1.0005)
    assert skipped_msg["cells"] == first_msg["cells"]
