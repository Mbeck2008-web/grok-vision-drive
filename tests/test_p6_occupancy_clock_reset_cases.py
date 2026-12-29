"""R4.2: backward clock resets re-anchor occupancy; non-finite deltas remain skipped."""
from __future__ import annotations

import json
import math
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import python.perception.occ_ego as occ_ego
import python.perception.occ_outputs as occ_outputs
from python.perception.occ_out import OccRuntime
from python.perception.occ_outputs import OccTracker
from test_p6_simt_egomotion import _r21_occ_net
from test_p6_occupancy_skeptic_delta_cases import scene_factory, obj, memory, assert_memory

_FIXTURE = []


class Stream:
    def __init__(self, wall_clock=False):
        if not _FIXTURE:
            net, imgs = _r21_occ_net(0)
            _FIXTURE.extend([net, imgs, scene_factory(), {}])
        self.net, self.imgs, self.make, shared_cache = _FIXTURE
        self.cache = dict(shared_cache)
        self.rt = OccRuntime(self.net, memory=True)
        self.ego = occ_ego.EgoMotion(grid=self.net.grid)
        self.tracker = OccTracker(min_frames=2)
        self.wall_clock = wall_clock
        self.source = "wall_t" if wall_clock else "sim_t"
        self.j = 0

    def stamp(self, t):
        return 1800000000.0 + t if self.wall_clock else t

    def anchors(self):
        return [self.rt.ego._prev[2], self.rt._prev_t, self.rt.tracker._t,
                self.ego._prev[2], self.tracker._t]

    def assert_anchor(self, t):
        assert self.anchors() == [self.stamp(t)] * 5, ("anchor", t, self.anchors())

    def step(self, t, shift, vehicle_y, nonfinite=False):
        initial = self.j == 0
        key = (float(shift), initial)
        if key not in self.cache:
            self.cache[key] = self.make(float(shift), initial=initial)
        self.current = self.cache[key]
        self.j += 1
        self.net.predict = lambda *_a, **_k: self.current
        calls = []
        mem_calls = []
        real = occ_ego.occ_odometry
        runtime_memory = self.rt.memory.step

        def odometry(prev_keys, *args, **kw):
            result = real(prev_keys, *args, **kw)
            calls.append((np.asarray(prev_keys).copy(), float(result[0])))
            return result

        def mem_step(*args, **kw):
            mem_calls.append(kw["dt"])
            self.memory_input = (tuple(np.asarray(x).copy() for x in args[:4]), dict(kw))
            return runtime_memory(*args, **kw)

        if nonfinite:
            # Public resolution falls back for non-finite sim_t. Inject a non-finite
            # resolved clock on the same source to exercise the internal guards.
            resolver = mock.patch("python.sensors.frame_slot.resolve_temporal_t",
                                  lambda *_a, **_k: (t, self.source))
            validator = mock.patch("python.perception.occ_out.validate_occ_out", lambda x: x)
            w, kwargs = 1800000000.0, {"sim_t": 0.0}
        elif self.wall_clock:
            resolver, validator = nullcontext(), nullcontext()
            w, kwargs = 1800000000.0 + t, {}
        else:
            resolver, validator = nullcontext(), nullcontext()
            w, kwargs = 1800000000.0 + self.j * 0.1, {"sim_t": t}

        detections = [obj(vehicle_y)]
        self.rt.memory.step = mem_step
        try:
            with resolver, validator, mock.patch.object(occ_ego, "occ_odometry", odometry), \
                    mock.patch.object(occ_outputs, "objects", lambda *_a, **_k: detections):
                e = self.ego.update(self.current.keys, self.current.cls, w, **kwargs)
                self.tracker.update(detections, w, **kwargs)
                msg = self.rt.step(self.imgs, w, **kwargs)
        finally:
            del self.rt.memory.step
        if not nonfinite:
            json.dumps(msg, allow_nan=False)
        return dict(msg=msg, ego=e, calls=calls, mem_dt=mem_calls[-1])


def _start(wall_clock=False):
    s = Stream(wall_clock)
    for j, t in enumerate((2.0, 2.1, 2.2, 2.3)):
        s.step(t, round(j * 0.1 * 6, 6), 20.0)
    assert len(s.rt.memory.keys) == 362, len(s.rt.memory.keys)
    return s


def _reset_repro(wall_clock):
    s = _start(wall_clock)
    old_memory = s.rt.memory.keys.copy()
    old_ids = [tr.tid for tr in s.rt.tracker.tracks]
    assert [tr.obj["y"] for tr in s.rt.tracker.tracks] == [20.0]
    assert s.ego._last.ok and s.rt.ego._last.ok

    # Skeptic's repro: reset at 0.0, then advance by 0.1 s; 24 frames through 2.3 s.
    times = [round(i * 0.1, 6) for i in range(24)]
    from python.perception.occ_out import OccMemory
    rebuilt = OccMemory(s.net.grid)
    previous = None
    anchor_t = 0.0
    for i, t in enumerate(times):
        shift = round(6.0 + i * 0.2, 6)
        row = s.step(t, shift, 32.0)
        if i >= 1:
            rebuilt.step(*s.memory_input[0], **s.memory_input[1])
        s.assert_anchor(t)
        objects = row["msg"]["objects"]
        assert objects and [o["y"] for o in objects] == [32.0], (t, objects)
        assert all(o["id"] not in old_ids for o in objects), (t, objects, old_ids)
        for tracker in (s.rt.tracker, s.tracker):
            assert len(tracker.tracks) == 1, (t, tracker.tracks)
            tr = tracker.tracks[0]
            assert tr.obj["y"] == 32.0 and all(0.0 <= h[0] <= s.stamp(t) for h in tr.hist), (t, tr)
        if i == 0:
            assert row["calls"] == [], row["calls"]
            assert row["msg"]["ego"]["dt_s"] == 0.0
            for e in (s.ego._last, s.rt.ego._last):
                assert (e.speed_mps, e.yaw_rate, e.ok) == (0.0, 0.0, False), e
            assert all(a.size == 0 for a in memory(s.rt)), ("old memory retained", len(s.rt.memory.keys))
            np.testing.assert_array_equal(np.sort(s.rt.last_cells[0]), np.sort(s.current.keys))
            for ego in (s.ego, s.rt.ego):
                np.testing.assert_array_equal(ego._prev[0], s.current.keys)
                np.testing.assert_array_equal(ego._prev[1], s.current.cls)
            assert s.rt._prev_clock_src == s.source and s.rt.ego._prev_clock_src == s.source
            assert s.rt.tracker._clock_src == s.source and s.tracker._clock_src == s.source
            assert objects[0]["frames"] == 1, objects
        else:
            assert len(row["calls"]) == 2, (t, row["calls"])
            for prev_keys, _fwd in row["calls"]:
                np.testing.assert_array_equal(prev_keys, previous)
            expected_dt = s.stamp(t) - s.stamp(anchor_t)
            assert row["mem_dt"] == expected_dt, (t, row["mem_dt"], expected_dt)
            assert row["msg"]["ego"]["dt_s"] == round(expected_dt, 6)
            expected = occ_ego.occ_odometry(previous, np.zeros(len(previous), np.uint8),
                                            s.current.keys, s.current.cls, grid=s.net.grid)
            e = s.ego._last
            assert e.ok, (t, e)
            assert e.speed_mps == expected[0] / expected_dt, (t, e, expected)
            assert e.yaw_rate == expected[1] / expected_dt, (t, e, expected)
            r = s.rt.ego._last
            assert r.ok and r.speed_mps == row["calls"][1][1] / expected_dt, (t, r, row["calls"][1][1])
            # Memory is rebuilt only from frames accepted after the reset.
            assert s.rt.memory.keys.size > 0
            for actual, expected_mem in zip(memory(s.rt), (rebuilt.keys, rebuilt.cls, rebuilt.prob, rebuilt.seen)):
                np.testing.assert_array_equal(actual, expected_mem, err_msg=str(t))
        previous = s.current.keys.copy()
        anchor_t = t
    assert s.anchors()[0] == s.stamp(2.3)


def test_backward_clock_reset_clears_and_reanchors_occupancy():
    for wall_clock in (False, True):
        _reset_repro(wall_clock)


def test_forward_short_skip_and_nonfinite_dt_mixed_with_reset():
    for wall_clock in (False, True):
        s = _start(wall_clock)

        def retained_skip(t, shift, vehicle, anchor, nonfinite=False):
            before = memory(s.rt)
            anchor_prev = s.ego._prev
            tracks = [list(tr.hist) for tr in s.rt.tracker.tracks]
            direct_tracks = [list(tr.hist) for tr in s.tracker.tracks]
            row = s.step(t, shift, vehicle, nonfinite=nonfinite)
            assert row["calls"] == [], (t, row["calls"])
            s.assert_anchor(anchor)
            assert s.ego._prev is anchor_prev
            assert_memory(memory(s.rt), before)
            assert [list(tr.hist) for tr in s.rt.tracker.tracks] == tracks
            assert [list(tr.hist) for tr in s.tracker.tracks] == direct_tracks
            assert row["mem_dt"] == 0.0 and row["msg"]["ego"]["dt_s"] == 0.0
            assert s.ego._last.ok is False and s.rt.ego._last.ok is False

        # Before the reset, forward short skips retain the old timeline.
        retained_skip(2.3005, 1.8, 20.0, 2.3)
        retained_skip(2.3, 1.8, 20.0, 2.3)

        # A backward jump immediately after skipped frames resets everything.
        s.step(0.0, 6.0, 32.0)
        s.assert_anchor(0.0)
        first_new = s.current
        # A short forward skip right after the reset keeps the empty new memory.
        retained_skip(0.0004, 6.2, 32.0, 0.0)
        row = s.step(0.1, 6.2, 32.0)
        s.assert_anchor(0.1)
        assert row["ego"].ok
        assert row["mem_dt"] == s.stamp(0.1) - s.stamp(0.0)
        for prev_keys, _ in row["calls"]:
            np.testing.assert_array_equal(prev_keys, first_new.keys)

        anchor_keys = s.ego._prev[0].copy()
        retained_skip(0.1004, 6.4, 32.0, 0.1)
        retained_skip(0.1008, 6.6, 32.0, 0.1)
        for value in (float("nan"), float("inf"), -float("inf")):
            retained_skip(value, 8.0, 40.0, 0.1, nonfinite=True)

        row = s.step(0.2, 6.4, 32.0)
        s.assert_anchor(0.2)
        expected_dt = s.stamp(0.2) - s.stamp(0.1)
        assert row["mem_dt"] == expected_dt
        assert row["msg"]["ego"]["dt_s"] == round(expected_dt, 6)
        assert len(row["calls"]) == 2
        for prev_keys, _ in row["calls"]:
            np.testing.assert_array_equal(prev_keys, anchor_keys)
        assert row["ego"].ok

        # A jitter-scale backward step (0.1 ms) is a skip: the kept anchor stays.
        retained_skip(0.2005, 6.4, 32.0, 0.2)
        kept_keys = s.ego._prev[0].copy()
        retained_skip(0.1999, 6.6, 32.0, 0.2)
        assert [tr.obj["y"] for tr in s.rt.tracker.tracks] == [32.0]
        assert [tr.obj["y"] for tr in s.tracker.tracks] == [32.0]
        row = s.step(0.3, 6.8, 32.0)
        s.assert_anchor(0.3)
        assert row["mem_dt"] == s.stamp(0.3) - s.stamp(0.2)
        for prev_keys, _ in row["calls"]:
            np.testing.assert_array_equal(prev_keys, kept_keys)

    # Finite clocks whose difference overflows produce a non-finite dt: skip, do not reset.
    s = Stream()
    s.step(1e308, 0.0, 20.0)
    s.step(1.1e308, 0.6, 20.0)
    before = memory(s.rt)
    s.step(-1e308, 6.0, 32.0)
    s.assert_anchor(1.1e308)
    assert_memory(memory(s.rt), before)

    # Vehicle-sourced motion also discards the old occupancy timeline on reset.
    net, imgs = _FIXTURE[0], _FIXTURE[1]
    make = _FIXTURE[2]
    current = [make(0.0)]
    net.predict = lambda *_a, **_k: current[0]
    rt = OccRuntime(net, memory=True, from_vehicle=True)
    vehicle = {k: 0.0 for k in occ_ego.VEHICLE_SIGNAL_KEYS}
    for t in (2.0, 2.1, 2.2):
        current[0] = make((t - 2.0) * 6.0, initial=True)
        rt.step(imgs, 1800000000.0 + t, sim_t=t, vehicle=vehicle)
    assert rt.memory.keys.size > 0
    current[0] = make(6.0)
    old = rt.memory.keys.copy()
    rt.step(imgs, 1800000003.0, sim_t=0.0, vehicle=vehicle)
    assert rt._prev_t == 0.0 and rt.tracker._t == 0.0
    stale = np.setdiff1d(old, current[0].keys)
    assert stale.size > 0
    assert not np.isin(stale, rt.memory.keys).any()


def test_k22_extreme_timestamp_report_centers_time_before_fit():
    trk = OccTracker(min_frames=2)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for i, (wall, sim) in enumerate((
            (1800000000.0, 9e307),
            (1800000000.1, None),
            (1800000000.2, 9e307),
        )):
            out = trk.update([obj(20.0 - 0.25 * i)], wall, sim_t=sim)
    assert len(out) == 1, out
    assert out[0]["motion"] == "unknown", out
    assert "vx" not in out[0] and "vy" not in out[0], out
    assert math.isfinite(out[0]["y"])
