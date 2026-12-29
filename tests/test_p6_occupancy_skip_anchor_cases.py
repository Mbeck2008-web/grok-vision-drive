"""R4.1: frames skipped by MIN_EGO_DT preserve the last accepted occupancy frame."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import python.perception.occ_ego as occ_ego
from python.perception.occ_out import OccRuntime
from python.perception.occ_outputs import OccTracker
from python.perception.occ_sparse import OccPrediction
from test_p6_simt_egomotion import _r21_occ_net

# Recorded clip_000 rows: frame -> (wall time, sim_t, xy position, xy direction).
CLIP_000 = {
    126: (1795496833.133305, 37.735001792316325, [-688.1197033822536,12.763430505990982], [-0.7074984312057495,-0.7062744498252869]),
    127: (1795496833.405892, 37.93350180174457, [-689.2446698099375,11.643312737345695], [-0.7079327702522278,-0.7057974934577942]),
    128: (1795496833.599214, 38.233001815970056, [-690.9427914172411,9.952684745192528], [-0.7082798480987549,-0.7055131196975708]),
    129: (1795496833.810074, 38.445001826039515, [-692.1444954872131,8.756134450435638], [-0.708301305770874,-0.7055403590202332]),
    130: (1795496834.092303, 38.60350183356786, [-693.0413690209389,7.862408667802811], [-0.7084521055221558,-0.7052474021911621]),
    131: (1795496834.267343, 38.91500184836332, [-694.8071801364422,6.10605825483799], [-0.7092372179031372,-0.7044519782066345]),
    132: (1795496834.445517, 39.09100185672287, [-695.8057607263327,5.113333061337471], [-0.7089813351631165,-0.7046693563461304]),
}

# Cell counts recorded by 5d550635 with the same injected duplicate.
OLD_DUPLICATE_COUNTS = {130: 254, 131: 262, 132: 256}


def _scenes():
    net, imgs = _r21_occ_net(0)
    g = net.grid
    rng = np.random.default_rng(11)
    posts = np.stack([rng.uniform(-16, 16, 100), rng.uniform(-4, 48, 100)], 1)
    posts = posts[np.abs(posts[:, 0]) > 3.5]
    p0 = np.asarray(CLIP_000[126][2], float)
    h0 = math.atan2(CLIP_000[126][3][1], CLIP_000[126][3][0])
    f0 = np.array([math.cos(h0), math.sin(h0)])
    r0 = np.array([math.sin(h0), -math.cos(h0)])
    out = {}
    for i, (_, _, pos, direction) in CLIP_000.items():
        p = np.asarray(pos, float)
        delta = np.array([(p - p0) @ r0, (p - p0) @ f0])
        theta = -(math.atan2(direction[1], direction[0]) - h0)
        c, s = math.cos(theta), math.sin(theta)
        q = posts - delta
        pts = np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]], axis=1)
        keys = []
        for z in (0.4, 0.8, 1.2):
            xyz = np.c_[pts, np.full(len(pts), z)]
            keys.append(g.keys_of(xyz[g.inside(xyz)]))
        if i == 126:
            keys.append(g.keys_of(np.array([[10.0, -12.0, 1.2]])))
        k = np.unique(np.concatenate(keys))
        out[i] = OccPrediction(k, np.full(len(k), 0.9, np.float32), np.zeros(len(k), np.uint8),
                               0, int(k.size), (0, 0, int(k.size)))
    return net, imgs, out


def _memory(rt):
    m = rt.memory
    return tuple(a.copy() for a in (m.keys, m.cls, m.prob, m.seen))


def _assert_memory(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def _replay(insert=None):
    """insert: None, "duplicate", or "moved" (different cells on the skipped frame)."""
    net, imgs, scenes = _scenes()
    current = [None]
    net.predict = lambda *_a, **_k: current[0]
    rt = OccRuntime(net, memory=True)
    original_mem = rt.memory.step
    original_od = occ_ego.occ_odometry
    mem_calls, od_calls = [], []

    def memory_step(*args, **kw):
        mem_calls.append({k: kw[k] for k in ("dt", "fwd", "dyaw", "ok")})
        return original_mem(*args, **kw)

    def odometry(prev_keys, prev_cls, keys, cls, **kw):
        result = original_od(prev_keys, prev_cls, keys, cls, **kw)
        od_calls.append((np.asarray(prev_keys).copy(), float(result[0]), float(result[1])))
        return result

    rt.memory.step = memory_step
    seq = []
    for i in range(126, 133):
        wall, sim = CLIP_000[i][0], CLIP_000[i][1]
        seq.append((i, i, wall, sim))
        if i == 129 and insert:
            seq.append(("skip", 131 if insert == "moved" else 129, wall + 0.0005, sim + 0.0005))
    rows = {}
    with mock.patch.object(occ_ego, "occ_odometry", odometry):
        for label, i, wall, sim in seq:
            current[0] = scenes[i]
            mem_calls.clear()
            od_calls.clear()
            msg = rt.step(imgs, wall, sim_t=sim)
            e = rt.ego._last
            rows[label] = dict(
                count=int(msg["counts"]["cells_out"]),
                cells=tuple(a.copy() for a in rt.last_cells),
                memory=_memory(rt),
                mem=dict(mem_calls[-1]),
                od=list(od_calls),
                msg_dt=msg["ego"]["dt_s"],
                ego=(float(e.speed_mps), float(e.yaw_rate), bool(e.ok)),
                anchor=float(rt.ego._prev[2]),
                runtime_anchor=float(rt._prev_t),
                tracker=[(list(tr.hist), tr.misses) for tr in rt.tracker.tracks],
            )
    return rows, scenes, net.grid


def test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor():
    base, scenes, grid = _replay()
    dup, _, _ = _replay("duplicate")

    for i in (130, 131, 132):
        assert base[i]["count"] == OLD_DUPLICATE_COUNTS[i], (i, base[i]["count"])
        assert dup[i]["count"] == base[i]["count"], ("no-skip count", i, dup[i]["count"], base[i]["count"])
        assert dup[i]["count"] == OLD_DUPLICATE_COUNTS[i], ("5d550635 count", i, dup[i]["count"])
        _assert_memory(dup[i]["cells"], base[i]["cells"])
        assert dup[i]["ego"] == base[i]["ego"], (i, dup[i]["ego"], base[i]["ego"])

    skipped = dup["skip"]
    assert skipped["ego"] == (dup[129]["ego"][0], dup[129]["ego"][1], False), skipped["ego"]
    assert skipped["od"] == []
    assert skipped["msg_dt"] == 0.0
    _assert_memory(skipped["memory"], dup[129]["memory"])
    # The skipped output also retains the remembered cells.
    _assert_memory(skipped["cells"], dup[129]["cells"])
    assert skipped["anchor"] == CLIP_000[129][1]
    assert skipped["runtime_anchor"] == CLIP_000[129][1]

    anchor_t = CLIP_000[129][1]
    expected_dt = CLIP_000[130][1] - anchor_t
    anchor, target = scenes[129], scenes[130]
    from python.perception.occ_geometry import observed_mask
    from python.perception.occ_out import occluders

    # Independent registration directly between the accepted anchor and frame 130.
    net, _ = _r21_occ_net(0)
    cams = list(net.cams)
    prev_obs = observed_mask(grid.centers_of_keys(anchor.keys), cams, occluders(anchor.keys, anchor.cls, grid), grid)
    cur_obs = observed_mask(grid.centers_of_keys(target.keys), cams, occluders(target.keys, target.cls, grid), grid)
    expected_fwd, expected_yaw, score = occ_ego.occ_odometry(
        anchor.keys, anchor.cls, target.keys, target.cls, grid=grid,
        prev_obs=prev_obs, cur_obs=cur_obs, cams=cams, occl=occluders(target.keys, target.cls, grid))
    assert score >= occ_ego.VO_MIN_SCORE
    moved_fwd = occ_ego.occ_odometry(scenes[131].keys, scenes[131].cls, target.keys, target.cls, grid=grid)[0]
    assert moved_fwd != expected_fwd

    # Also move the skipped frame's scene so displacement from the skipped frame differs.
    moved, _, _ = _replay("moved")
    for run in (dup, moved):
        nxt = run[130]
        assert nxt["msg_dt"] == round(expected_dt, 6), (nxt["msg_dt"], expected_dt)
        assert nxt["mem"]["dt"] == expected_dt, (nxt["mem"]["dt"], expected_dt)
        assert len(nxt["od"]) == 1
        np.testing.assert_array_equal(nxt["od"][0][0], anchor.keys)
        assert nxt["od"][0][1] == expected_fwd, (nxt["od"][0][1], expected_fwd)
        assert nxt["od"][0][2] == expected_yaw
        assert nxt["ego"] == (expected_fwd / expected_dt, expected_yaw / expected_dt, True), nxt["ego"]
        assert nxt["mem"]["fwd"] == (expected_fwd / expected_dt) * expected_dt
        assert nxt["anchor"] == CLIP_000[130][1]


def _obj(y=20.0):
    return {"x": 0.0, "y": y, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}


def _runtime():
    net, imgs, scenes = _scenes()
    current = [scenes[126]]
    net.predict = lambda *_a, **_k: current[0]
    rt = OccRuntime(net, memory=True)

    def step(frame, wall, sim):
        current[0] = scenes[frame]
        return rt.step(imgs, wall, sim_t=sim)

    return rt, step, scenes


def test_repeated_and_invalid_skips_accumulate_from_accepted_anchor():
    rt, step, scenes = _runtime()
    trk = OccTracker(min_frames=2)
    for j, frame in enumerate((129, 130)):
        step(frame, 1000.0 + j * 0.2, 10.0 + j * 0.2)
        trk.update([_obj(20.0 - j)], 1000.0 + j * 0.2, ego_speed_mps=5.0, sim_t=10.0 + j * 0.2)
    saved_memory = _memory(rt)
    assert rt.memory.keys.size > 0
    saved_hist = [list(tr.hist) for tr in trk.tracks]
    anchor_prev = rt.ego._prev

    skips = [10.2002, 10.2004, 10.2006, 10.2, 10.1]
    for k, sim in enumerate(skips + [float("nan"), float("inf")]):
        wall = 1000.3 + k * 0.01
        if not math.isfinite(sim):
            # Same-clock non-finite deltas: patch resolution to deliver the invalid value
            # together with the current clock source.
            def invalid(*_a, value=sim, **_k):
                return value, "sim_t"
            with mock.patch("python.sensors.frame_slot.resolve_temporal_t", invalid):
                # Motion consumers must retain the anchor; runtime output validation may
                # reject a non-finite output timestamp, so exercise its memory directly.
                est = rt.ego.update(scenes[131].keys, scenes[131].cls, wall, sim_t=sim)
                trk.update([_obj(17.0)], wall, ego_speed_mps=5.0, sim_t=sim)
        else:
            step(131, wall, sim)
            est = rt.ego._last
            trk.update([_obj(17.0)], wall, ego_speed_mps=5.0, sim_t=sim)
        assert est.ok is False
        assert rt.ego._prev is anchor_prev
        assert rt.ego._prev[2] == 10.2 and rt.ego._prev_clock_src == "sim_t"
        assert rt._prev_t == 10.2 and rt._prev_clock_src == "sim_t"
        assert trk._t == 10.2 and trk._clock_src == "sim_t"
        assert [list(tr.hist) for tr in trk.tracks] == saved_hist
        _assert_memory(_memory(rt), saved_memory)

    # Non-finite resolved clocks on a runtime tick must also preserve memory and time.
    for value in (float("nan"), float("inf"), -float("inf")):
        built = []
        original_build = rt._build

        def build(*args, **kw):
            msg = original_build(*args, **kw)
            built.append(msg["ego"]["dt_s"])
            return msg

        with mock.patch("python.sensors.frame_slot.resolve_temporal_t", lambda *_a, value=value, **_k: (value, "sim_t")):
            with mock.patch.object(rt, "_build", build):
                with mock.patch("python.perception.occ_out.validate_occ_out", lambda x: x):
                    step(131, 1001.0, 0.0)
        assert built == [0.0], built
        assert rt._prev_t == 10.2 and rt._prev_clock_src == "sim_t"
        assert rt.ego._prev is anchor_prev
        _assert_memory(_memory(rt), saved_memory)

    calls = []
    original = OccTracker._compensate

    def compensate(self, dt, speed, yaw):
        if self is trk:
            calls.append(dt)
        return original(self, dt, speed, yaw)

    # Cumulative progress reaches the 1 ms floor relative to the accepted anchor.
    step(131, 1002.0, 10.201)
    with mock.patch.object(OccTracker, "_compensate", compensate):
        trk.update([_obj(19.0)], 1002.0, ego_speed_mps=5.0, sim_t=10.201)
    assert calls == [10.201 - 10.2], calls
    assert rt._prev_t == 10.201 and rt.ego._prev[2] == 10.201 and trk._t == 10.201

    # Loss of visual odometry on a valid interval still clears memory.
    m = rt.memory
    empty = np.zeros(0, np.int64)
    m.step(empty, np.zeros(0, np.uint8), np.zeros(0, np.float32), np.zeros(0, bool),
           ok=False, fwd=0.0, dyaw=0.0, dt=0.1, cams=list(rt.net.cams), occl=None)
    assert m.keys.size == 0


def _runtime_images():
    _, imgs = _r21_occ_net(0)
    return imgs


def test_clock_source_switch_after_skipped_frame_uses_accepted_clock():
    # (wall, sim_t) on one clock, then a switch to the other clock.
    for start_sim in (True, False):
        def stamp(offset, use_sim):
            wall = 1800000000.0 + offset
            return wall, (10.0 + offset if use_sim else None)

        rt, step, scenes = _runtime()
        ego = occ_ego.EgoMotion(grid=rt.grid)
        trk = OccTracker(min_frames=2)
        src = "sim_t" if start_sim else "wall_t"
        other = "wall_t" if start_sim else "sim_t"

        def feed(frame, offset, use_sim):
            wall, sim = stamp(offset, use_sim)
            msg = step(frame, wall, sim)
            est = ego.update(scenes[frame].keys, scenes[frame].cls, wall, sim_t=sim)
            trk.update([_obj()], wall, ego_speed_mps=2.0, sim_t=sim)
            return msg, est

        feed(128, 0.0, start_sim)
        feed(129, 0.2, start_sim)
        anchor = ego._prev
        anchor_mem = _memory(rt)

        # A switch frame that is itself below the guard must not replace the accepted clock.
        # Raising the guard above the 0.1 s switch interval makes this branch reachable.
        with mock.patch.object(occ_ego, "MIN_EGO_DT", 0.15):
            skipped_msg, skipped = feed(131, 0.2005, not start_sim)
        assert skipped.ok is False and rt.ego._last.ok is False
        assert skipped_msg["ego"]["dt_s"] == 0.0
        for e in (ego, rt.ego):
            assert e._prev_clock_src == src
        assert ego._prev is anchor
        assert rt._prev_clock_src == src and trk._clock_src == src
        assert rt._prev_t == anchor[2] and trk._t == anchor[2]
        _assert_memory(_memory(rt), anchor_mem)

        # Back on the original clock, a short frame is still skipped against that clock.
        _, same = feed(129, 0.2005, start_sim)
        assert same.ok is False and rt.ego._last.ok is False
        assert ego._prev_clock_src == src

        # A normal switch re-anchors against the accepted frame without subtracting clocks.
        seen = []
        original = occ_ego.occ_odometry

        def spy(prev_keys, *args, **kw):
            seen.append(np.asarray(prev_keys).copy())
            return original(prev_keys, *args, **kw)

        with mock.patch.object(occ_ego, "occ_odometry", spy):
            msg, est = feed(130, 0.4, not start_sim)
        assert msg["ego"]["dt_s"] == 0.1
        assert len(seen) == 2
        np.testing.assert_array_equal(seen[0], scenes[129].keys)
        assert est.ok and rt.ego._last.ok
        expected = original(scenes[129].keys, scenes[129].cls, scenes[130].keys, scenes[130].cls, grid=rt.grid)
        assert est.speed_mps == expected[0] / 0.1
        wall, sim = stamp(0.4, not start_sim)
        new_t = sim if sim is not None else wall
        for e in (ego, rt.ego):
            assert e._prev_clock_src == other and e._prev[2] == new_t
        assert rt._prev_clock_src == other and trk._clock_src == other
        assert rt._prev_t == new_t and trk._t == new_t

        # The new clock now governs subsequent skips and accepted intervals.
        _, short = feed(130, 0.4005, not start_sim)
        assert short.ok is False and rt._prev_t == new_t and trk._t == new_t
        msg2, _ = feed(131, 0.6, not start_sim)
        wall2, sim2 = stamp(0.6, not start_sim)
        next_t = sim2 if sim2 is not None else wall2
        assert msg2["ego"]["dt_s"] == round(next_t - new_t, 6)
