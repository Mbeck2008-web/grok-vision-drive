#!/usr/bin/env python3
"""Fail-first tests for Breakthrough P6 PR 1: sim_t clock propagation across
sensors/frame_slot, perception (occ_ego/occ_out/occ_outputs/track), and
RV + WorldMemory (rv_clip_bundle/rv_far_view/rv_bev_densify/clip_render).

Covers:
- Wall-clock jitter reproduction (clip015-like 3.16x wall-clock jitter causes
  ~217% VO+wheelspeed translation error; switching to ego.sim_t drops it < 1%).
- frame_slot sim_t helpers (extract_sim_t, resolve_temporal_t,
  compute_temporal_dt, bundle_sim_t) and HeldFrame / CameraFrameBundle.sim_t.
- Perception temporal dt using sim_t with safe wall-clock fallback when missing
  (occ_ego.EgoMotion, occ_outputs.OccTracker, occ_out.OccOut, track.IoUTracker).
- RV + WorldMemory temporal clock using ego.sim_t with safe wall-clock fallback
  (rv_far_view.WorldMemory, rv_bev_densify.BevMemory, rv_clip_bundle, clip_render).
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

try:
    import pytest  # type: ignore
except Exception:  # pragma: no cover - stdlib fallback
    pytest = None  # type: ignore


def test_frame_slot_sim_t_helpers_and_bundle_propagation() -> None:
    from python.sensors.cameras import CameraFrameBundle
    from python.sensors.frame_slot import (
        LatestFrameSlot,
        bundle_sim_t,
        carry_untaken_unique,
        compute_temporal_dt,
        extract_sim_t,
        resolve_temporal_t,
    )

    row_with_sim = {"t": 1795583942.451243, "ego": {"sim_t": 11417.279042}}
    row_no_sim = {"t": 1795583942.451243, "ego": {"speed_mps": 10.0}}
    row_bad_sim = {"t": 1795583942.451243, "ego": {"sim_t": float("nan")}}
    row_bool_sim = {"t": 1795583942.451243, "ego": {"sim_t": True}}

    assert extract_sim_t(row_with_sim) == 11417.279042
    assert extract_sim_t(row_no_sim) is None
    assert extract_sim_t(row_bad_sim) is None
    assert extract_sim_t(row_bool_sim) is None
    assert extract_sim_t({"sim_t": 42.5}) == 42.5

    t_val, src = resolve_temporal_t(row_with_sim)
    assert src == "sim_t" and math.isclose(t_val, 11417.279042)

    t_fb, src_fb = resolve_temporal_t(row_no_sim)
    assert src_fb == "wall_t" and math.isclose(t_fb, 1795583942.451243)

    t_fb2, src_fb2 = resolve_temporal_t(row_bad_sim, wall_t=99.0)
    assert src_fb2 == "wall_t" and math.isclose(t_fb2, 99.0)

    assert compute_temporal_dt(None, 10.0) is None
    assert compute_temporal_dt(10.0, 10.0) is None
    assert compute_temporal_dt(10.5, 10.0) is None
    assert math.isclose(compute_temporal_dt(10.0, 10.1) or 0.0, 0.1)
    assert compute_temporal_dt(10.0, 12.0, max_dt_s=0.5) is None

    # CameraFrameBundle propagates sim_t through LatestFrameSlot
    b1 = CameraFrameBundle(captured_at=100.0, unique_gpu_n=1, sim_t=50.1)
    b2 = CameraFrameBundle(captured_at=100.3, unique_gpu_n=0, sim_t=50.2)
    assert bundle_sim_t(b1) == 50.1
    assert bundle_sim_t(CameraFrameBundle(captured_at=100.0)) is None

    slot = LatestFrameSlot()
    slot.put(b1)
    slot.put(b2)
    held = slot.take()
    assert held is not None
    assert held.sim_t == 50.2
    # carry_untaken_unique must not overwrite b2.sim_t with b1.sim_t
    carried = carry_untaken_unique(b1, b2)
    assert carried.sim_t == 50.2


def test_wall_clock_jitter_vs_sim_t_vo_wheelspeed_error() -> None:
    """Reproduces the real clip015 wall-clock jitter bug (~217% error -> <1%)."""
    from python.sensors.frame_slot import compute_temporal_dt, resolve_temporal_t

    # Real clip015-like 10 Hz sequence under GPU load: wall-clock dt is ~3.16x sim_t dt.
    rows = []
    t_wall = 1795583942.0
    t_sim = 11417.0
    v_mps = 18.2
    wall_dts = [0.316, 0.291, 0.342, 0.315, 0.305, 0.328, 0.316, 0.319]
    for i in range(len(wall_dts) + 1):
        rows.append({
            "i": i,
            "t": t_wall,
            "ego": {"sim_t": t_sim, "speed_mps": v_mps},
        })
        if i < len(wall_dts):
            t_wall += wall_dts[i]
            t_sim += 0.100

    wall_errs = []
    sim_errs = []
    prev_wall: float | None = None
    prev_sim: float | None = None
    for row in rows:
        tw = float(row["t"])
        ts, src = resolve_temporal_t(row)
        assert src == "sim_t"
        dt_w = compute_temporal_dt(prev_wall, tw)
        dt_s = compute_temporal_dt(prev_sim, ts)
        if dt_w is not None and dt_s is not None:
            gt_step = v_mps * 0.100
            wall_errs.append(abs(v_mps * dt_w - gt_step) / gt_step)
            sim_errs.append(abs(v_mps * dt_s - gt_step) / gt_step)
        prev_wall = tw
        prev_sim = ts

    p50_wall_pct = float(np.median(wall_errs) * 100.0)
    p50_sim_pct = float(np.median(sim_errs) * 100.0)
    assert p50_wall_pct > 200.0, f"expected >200% wall-clock jitter error, got {p50_wall_pct:.2f}%"
    assert p50_sim_pct < 1.0, f"expected <1% sim_t error, got {p50_sim_pct:.4f}%"


def test_perception_occ_ego_and_tracker_use_sim_t_with_wall_fallback() -> None:
    from python.perception.detect import Detection
    from python.perception.occ_ego import EgoMotion
    from python.perception.occ_geometry import DEFAULT_GRID
    from python.perception.occ_outputs import OccTracker, occ_outputs
    from python.perception.occ_sparse import OccPrediction
    from python.perception.track import IoUTracker

    G = DEFAULT_GRID
    rng = np.random.default_rng(7)
    posts = np.stack([rng.uniform(-18, 18, 120), rng.uniform(-5, 55, 120)], 1)
    posts = posts[np.abs(posts[:, 0]) > 4.0]

    def make_cells(fwd_shift: float) -> tuple[np.ndarray, np.ndarray]:
        pts = posts.copy()
        pts[:, 1] -= fwd_shift
        keys, cls = [], []
        for z in (0.2, 0.6, 1.0, 1.4):
            xyz = np.concatenate([pts, np.full((len(pts), 1), z)], 1)
            ins = G.inside(xyz)
            keys.append(G.keys_of(xyz[ins]))
            cls.append(np.zeros(int(ins.sum()), np.uint8))
        k = np.concatenate(keys)
        c = np.concatenate(cls)
        k, idx = np.unique(k, return_index=True)
        return k, c[idx]

    k0, c0 = make_cells(0.0)
    k1, c1 = make_cells(1.5)  # 15 m/s over dt_sim = 0.1 s

    # Wall clock jittered 3x (dt_wall = 0.3 s), sim_t exact (dt_sim = 0.1 s)
    ego_wall = EgoMotion(grid=G)
    ego_wall.update(k0, c0, 100.0)
    est_wall = ego_wall.update(k1, c1, 100.3)
    assert est_wall.ok
    assert abs(est_wall.speed_mps - 5.0) < 1.5  # distorted by 3x wall jitter

    ego_sim = EgoMotion(grid=G)
    ego_sim.update(k0, c0, 100.0, sim_t=10.0)
    est_sim = ego_sim.update(k1, c1, 100.3, sim_t=10.1)
    assert est_sim.ok
    assert abs(est_sim.speed_mps - 15.0) < 1.5  # exact with sim_t

    # OccTracker uses sim_t when provided and falls back to t when omitted
    tr_sim = OccTracker()
    tr_sim.update([{"x": 3.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}], 100.0, ego_speed_mps=15.0, sim_t=10.0)
    tr_sim.update([{"x": 3.0, "y": 18.5, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}], 100.3, ego_speed_mps=15.0, sim_t=10.1)
    # After compensating by 15.0 * 0.1 = 1.5 m, previous y=20.0 -> 18.5 (matches current -> stationary)
    assert math.isclose(tr_sim.tracks[0].hist[0][2], 18.5, abs_tol=1e-6)

    # Fallback when sim_t is None
    tr_fb = OccTracker()
    tr_fb.update([{"x": 3.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}], 100.0, ego_speed_mps=15.0)
    tr_fb.update([{"x": 3.0, "y": 18.5, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}], 100.1, ego_speed_mps=15.0)
    assert math.isclose(tr_fb.tracks[0].hist[0][2], 18.5, abs_tol=1e-6)

    # occ_outputs accepts sim_t
    pred = OccPrediction(k0, np.ones(len(k0), np.float32), c0, 1, 1, (1, 1))
    out = occ_outputs(pred, OccTracker(), 100.0, ego_speed_mps=15.0, grid=G, sim_t=10.0)
    assert "ego" in out

    # IoUTracker uses sim_t when provided and falls back to now when omitted
    iou = IoUTracker()
    iou.update([Detection(cls="car", x=0.0, y=20.0, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))], now=100.0, sim_t=10.0)
    tracks = iou.update([Detection(cls="car", x=0.0, y=19.0, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))], now=100.3, sim_t=10.1)
    # Innovation ry = -1.0, BETA=0.05, dt_sim=0.1 -> speed_mps = 0.05 * (-1.0) / 0.1 = -0.5
    assert math.isclose(tracks[0].speed_mps, -0.5, abs_tol=1e-6)


def test_rv_world_memory_bev_memory_and_clip_bundle_use_sim_t() -> None:
    from python.viz.clip_render import timestamps_of
    from python.viz.rv_bev_densify import SRC_MEMFILL, BevMemory, densify
    from python.viz.rv_clip_bundle import resolve_bundle_row_t
    from python.viz.rv_far_view import WorldMemory

    # WorldMemory: wall-clock jumps 5.0s (> max_age_s=2.0), sim_t advances 0.1s -> must NOT prune!
    wm = WorldMemory(max_age_s=2.0)
    pts = np.array([[1.0, 10.0, 0.5]], dtype=np.float64)
    rgb = np.array([[120, 130, 140]], dtype=np.uint8)
    foot = np.array([0.2], dtype=np.float64)
    wm.add(pts, rgb, foot, t_s=100.0, sim_t=10.0)
    wm.prune(t_now=105.0, sim_t=10.1)
    assert len(wm) == 1
    p_out, _, _, t_out = wm.points(t_now=105.0, sim_t=10.1)
    assert p_out.shape[0] == 1 and math.isclose(float(t_out[0]), 10.0)
    # Once sim_t advances past max_age_s, it prunes
    wm.prune(t_now=105.1, sim_t=12.5)
    assert len(wm) == 0

    # Wall-clock fallback when sim_t is None
    wm.add(pts, rgb, foot, t_s=100.0)
    wm.prune(t_now=101.0)
    assert len(wm) == 1
    wm.prune(t_now=103.0)
    assert len(wm) == 0

    # BevMemory: prefers sim_t when provided
    bm = BevMemory(max_age_s=2.0)
    bm.ingest(pts, rgb, np.array([1], np.uint8), np.array([0], np.uint8), t=100.0, dynamic_ids=(), sim_t=10.0)
    q_pts, _, _, q_age = bm.query(t_now=105.0, sim_t=10.2)
    assert q_pts.shape[0] == 1 and math.isclose(float(q_age[0]), 0.2, abs_tol=1e-6)
    res = densify(
        pts, rgb, foot, np.array([1], np.uint8), np.array([0], np.uint8),
        ground_ids=(1,), dynamic_ids=(), memory=bm, t_now=105.0, sim_t=10.2,
    )
    assert res is not None

    # rv_clip_bundle row timestamp helper prefers ego.sim_t with fallback to row["t"]
    assert math.isclose(resolve_bundle_row_t({"t": 1795583942.45, "ego": {"sim_t": 11417.28}}), 11417.28)
    assert math.isclose(resolve_bundle_row_t({"t": 1795583942.45, "ego": {}}), 1795583942.45)

    # clip_render.timestamps_of prefers ego.sim_t with fallback to row["t"]
    ts_sim = timestamps_of([
        {"t": 100.0, "ego": {"sim_t": 1.0}},
        {"t": 100.3, "ego": {"sim_t": 1.1}},
    ])
    assert ts_sim == [1.0, 1.1]
    ts_fb = timestamps_of([{"t": 100.0}, {"t": 100.3}])
    assert ts_fb == [100.0, 100.3]




def _refit_env(perc: Any, img: Any) -> tuple[Any, dict[str, Any]]:
    """Compile the actual engage-rising-edge refit branch; no actuator is engaged."""
    import ast
    from types import SimpleNamespace
    import python.run_vision as rv

    tree = ast.parse((ROOT / "python" / "run_vision.py").read_text(encoding="utf-8"))
    branches = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(ast.parse("engaged and not prev_engaged", mode="eval").body)
        and any(isinstance(x, ast.Call) and ast.unparse(x.func) == "perc.tick" for x in ast.walk(n))
    ]
    assert len(branches) == 1, len(branches)
    code = compile(ast.fix_missing_locations(ast.Module(body=branches, type_ignores=[])), str(ROOT / "python" / "run_vision.py"), "exec")
    env = dict(vars(rv))
    env.update({
        "engaged": True, "prev_engaged": False, "perc": perc, "main": img,
        "rig_view": SimpleNamespace(bgr=None), "ego_v": 10.0, "steer": 0.0, "yaw_rate": 0.0,
        "tick_dt": 0.1, "bundle": None, "lane_strip_for": lambda *_a: None,
        "apply_to_perception": lambda _d, out: out, "ui": SimpleNamespace(debug=None),
    })
    return code, env


def _drive_supervisor(sequence: Any, *, custom: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run the real run_vision.main loop offline with a stub camera clock."""
    from unittest import mock
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from gvd_test_env import isolated_home
    import python.run_vision as rv
    from python.perception.detect import Detection
    from python.perception.pipeline import ModularPerception
    from python.perception.track import IoUTracker
    from python.sensors.cameras import StubBackend

    values = [500.0 + 0.1 * i if use else None for i, use in enumerate(sequence)]
    if custom is not None:
        values = list(custom["sim"])
    state = {"grab": -1, "wall": 1800000100.0}
    records = []
    orig_update = IoUTracker.update
    orig_tick = ModularPerception.tick

    class Det:
        name = "stub_det"
        def __init__(self):
            self.n = 0
        def detect(self, _bgr):
            y = 20.0 - 0.2 * self.n
            self.n += 1
            if custom is not None:
                y = custom["y"][state["grab"]]
                return [Detection(cls="vehicle", x=0.0, y=y, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))]
            return [Detection(cls="car", x=0.0, y=y, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))]

    det = Det()

    def make(_name=None, long_side=None):
        be = StubBackend(long_side=long_side, sim_clock=lambda: values[state["grab"]])
        grab = be.grab
        def counted():
            state["grab"] += 1
            return grab()
        be.grab = counted
        if custom is not None and "vehicle" in custom:
            from python.sensors.tech import VehicleData
            be.poll_vehicle = lambda: VehicleData(sim_t=custom["vehicle"][state["grab"]])  # type: ignore[attr-defined]
        return be

    in_refit = [False]
    refit_cache: list[Any] = []

    def tick(self, *args, **kw):
        if not isinstance(self.detector, Det) and getattr(self.detector, "name", None) != "stub_det":
            self.detector = det
        start = len(records)
        result = orig_tick(self, *args, **kw)
        for rec in records[start:]:
            rec["after"] = self.tracker._last_t
            rec["tracks"] = [dict(x) for x in result.tracks]
            if custom is not None:
                from dataclasses import asdict
                rec["state"] = [asdict(t) for t in self.tracker.tracks]
                rec["site"] = "refit" if in_refit[0] else "normal"
                rec["source"] = self.tracker._last_clock_src
                rec["planner"] = {k: result.planner.get(k) for k in ("aeb", "ttc", "ttc_lead") if k in result.planner}
        if custom is not None and not in_refit[0] and state["grab"] in custom.get("refit", ()):
            if not refit_cache:
                refit_cache.extend(_refit_env(self, np.zeros((32, 32, 3), np.uint8)))
            code, env = refit_cache
            frame = state["grab"]
            sim = values[frame]
            if sim is None and "vehicle" in custom:
                sim = custom["vehicle"][frame]
            env["tick_sim_t"] = custom.get("refit_sim", {}).get(frame, sim)
            in_refit[0] = True
            try:
                exec(code, env)
            finally:
                in_refit[0] = False
        return result

    def update(self, dets, now, **kw):
        wall = state["wall"]
        result = orig_update(self, dets, now, **kw)
        records.append({"frame": state["grab"], "last": self._last_t, "wall": now})
        state["wall"] += 500.0 if custom is None else custom.get("wall_step", 0.1)
        return result

    class Clock:
        def __init__(self):
            self.t = 1000.0
        def mono(self):
            return self.t
        def perf(self):
            return self.t
        def wall(self):
            return state["wall"]
        def sleep(self, _s):
            self.t += 0.1
            if state["grab"] + 1 >= len(values):
                raise SystemExit(0)

    argv = [str(ROOT / "python" / "run_vision.py"), "--backend", "stub", "--hz", "20", "--encode", "cpu",
            "--allow-synthetic-detect"]
    argv.append("--no-engage")
    out = io.StringIO()
    with isolated_home(prefix="gvd-simt-live-"):
        with mock.patch.object(rv, "make_backend", make), mock.patch.object(sys, "argv", argv), \
             mock.patch.object(ModularPerception, "tick", tick), mock.patch.object(IoUTracker, "update", update), \
             mock.patch.object(time, "time", lambda: state["wall"]), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                rv.main(clock=Clock())
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise AssertionError("supervisor exited: %r\n%s" % (e.code, out.getvalue()[-2500:]))
    assert records, "supervisor produced no tracker updates:\n" + out.getvalue()[-2500:]
    return records


def _check_supervisor_sim_t() -> None:
    import ast
    import time as _time
    from types import SimpleNamespace
    from unittest import mock

    sequence = (True, True, False, True, False)
    records = _drive_supervisor(sequence)
    assert [r["frame"] for r in records] == [0, 1, 2, 3, 4], records
    for i, r in enumerate(records):
        expected = 500.0 + 0.1 * i if sequence[i] else r["wall"]
        assert math.isclose(r["last"], expected, abs_tol=1e-6), (
            "run_vision.main tracker clock", i, r["last"], "expected", expected, "wall sentinel", r["wall"])
        assert all(abs(tr["y"]) < 100.0 for tr in r["tracks"]), ("tracker jumped", i, r)
    assert [tr["id"] for tr in records[-1]["tracks"]] == [1], records[-1]
    assert math.isclose(records[1]["tracks"][0]["speed_mps"], -0.1, abs_tol=1e-6), records[1]

    # Execute the actual engage-refit branch of run_vision.main, without engaging any actuator.
    import python.run_vision as rv
    from python.perception.detect import Detection
    from python.perception.pipeline import ModularPerception

    tree = ast.parse((ROOT / "python" / "run_vision.py").read_text(encoding="utf-8"))
    branches = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(ast.parse("engaged and not prev_engaged", mode="eval").body)
        and any(isinstance(x, ast.Call) and ast.unparse(x.func) == "perc.tick" for x in ast.walk(n))
    ]
    assert len(branches) == 1, len(branches)
    code = compile(ast.fix_missing_locations(ast.Module(body=branches, type_ignores=[])), str(ROOT / "python" / "run_vision.py"), "exec")

    class Det:
        name = "stub_det"
        def detect(self, _bgr: Any) -> list[Detection]:
            return [Detection(cls="car", x=0.0, y=20.0, yaw=0.0, conf=0.9, xyxy=(0, 0, 10, 10))]

    perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
    perc.set_detector(Det())
    env = dict(vars(rv))
    env.update({
        "engaged": True, "prev_engaged": False, "perc": perc, "main": np.zeros((32, 32, 3), np.uint8),
        "rig_view": SimpleNamespace(bgr=None), "ego_v": 10.0, "steer": 0.0, "yaw_rate": 0.0,
        "tick_dt": 0.1, "bundle": None, "lane_strip_for": lambda *_a: None,
        "apply_to_perception": lambda _d, out: out, "ui": SimpleNamespace(debug=None),
    })
    for i, use_sim in enumerate(sequence):
        wall = 1800000100.0 + 500.0 * i
        sim = 500.0 + 0.1 * i if use_sim else None
        env["tick_sim_t"] = sim
        with mock.patch.object(_time, "time", lambda wall=wall: wall):
            exec(code, env)
        expected = sim if sim is not None else wall
        assert perc.tracker._last_t == expected, (
            "run_vision engage-refit tracker clock", i, perc.tracker._last_t, "expected", expected, "wall sentinel", wall)


def test_live_path_end_to_end_sim_t_propagation() -> None:
    """Fail-first live-path test: stub/Tech producers -> CameraFrameBundle -> FrameSlot -> real consumers."""
    from python.perception.detect import Detection
    from python.perception.pipeline import ModularPerception
    from python.sensors.cameras import BeamNGPyBackend, CamHealth, CameraFrameBundle, StubBackend
    from python.sensors.frame_slot import (
        LatencyStubBackend,
        LatestFrameSlot,
        bundle_sim_t,
        extract_sim_t,
    )
    from python.sensors.tech import TechSession, VehicleData

    # 1. StubBackend with sim_clock stamps CameraFrameBundle.sim_t -> LatestFrameSlot -> HeldFrame.sim_t
    sim_ticks = iter([500.1, 500.2])
    stub = StubBackend(sim_clock=lambda: next(sim_ticks))
    slot = LatestFrameSlot()
    b0 = stub.grab()
    slot.put(b0)
    h0 = slot.take()
    assert h0 is not None and math.isclose(h0.sim_t or 0.0, 500.1)
    assert math.isclose(bundle_sim_t(h0.payload) or 0.0, 500.1)

    b1 = stub.grab()
    slot.put(b1)
    h1 = slot.take()
    assert h1 is not None and math.isclose(h1.sim_t or 0.0, 500.2)

    # 2. LatencyStubBackend with sim_clock stamps CameraFrameBundle.sim_t
    lat_ticks = iter([600.1, 600.2])
    lat = LatencyStubBackend(latency_s=0.0, sim_clock=lambda: next(lat_ticks))
    lb = lat.grab()
    assert math.isclose(bundle_sim_t(lb) or 0.0, 600.1)

    # 3. TechSession.poll() extracts BeamNG State sensor time into VehicleData.sim_t
    #    and computes yaw_rate using sim_t dt (not wall-clock time.time()).
    sess = TechSession(config={})
    class _FakeVehicle:
        vid = "ego0"
        model = "etk800"
        def __init__(self) -> None:
            self.state_seq = [
                {"time": 11417.1, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "vel": [0.0, 10.0, 0.0]},
                {"time": 11417.2, "pos": [0.0, 1.0, 0.0], "dir": [-math.sin(0.1), math.cos(0.1), 0.0], "up": [0.0, 0.0, 1.0], "vel": [0.0, 10.0, 0.0]},
            ]
            self.idx = 0
            self.sensors = self
        def poll(self) -> None:
            return None
        def __getitem__(self, k: str) -> dict[str, Any]:
            if k == "state":
                return self.state_seq[min(self.idx, len(self.state_seq) - 1)]
            return {}
        def get(self, k: str, default: Any = None) -> Any:
            return self[k] if k == "state" else default

    fv = _FakeVehicle()
    sess.vehicle = fv
    sess._poll_sensors = lambda _v: {"state": fv.state_seq[fv.idx]}  # type: ignore[assignment]
    sess._state = lambda _v, s: s["state"]  # type: ignore[assignment]
    sess._fill_nav = lambda _d: None  # type: ignore[assignment]
    sess._soft_esc_hold = lambda _v: False  # type: ignore[assignment]
    sess._sensors_poll_ok = True
    vd0 = sess.poll()
    assert isinstance(vd0, VehicleData) and math.isclose(vd0.sim_t or 0.0, 11417.1)
    assert math.isclose(extract_sim_t(vd0) or 0.0, 11417.1)
    fv.idx = 1
    vd1 = sess.poll()
    assert math.isclose(vd1.sim_t or 0.0, 11417.2)
    # 0.1 rad yaw over dt_sim = 0.1 s -> yaw_rate ~ 1.0 rad/s (wall dt is < 1ms)
    assert vd1.yaw_rate is not None and math.isclose(vd1.yaw_rate, 1.0, abs_tol=1e-3), f"got yaw_rate={vd1.yaw_rate}"

    # BeamNGPyBackend.grab() stamps CameraFrameBundle.sim_t from session._last_vehicle_data
    bng_be = BeamNGPyBackend()
    bng_be.session = sess
    bng_bundle = bng_be.grab()
    assert math.isclose(bundle_sim_t(bng_bundle) or 0.0, 11417.2)

    # 4. Live ModularPerception.tick (untouched pinned pipeline.py:174) receives sim_t
    #    via IoUTracker.stage_sim_t(bundle_sim_t(bundle)) from unpinned caller.
    class _TwoStepDetector:
        name = "stub_det"
        def __init__(self) -> None:
            self.step = 0
        def detect(self, _bgr: Any) -> list[Detection]:
            y = 20.0 if self.step == 0 else 19.0
            self.step += 1
            return [Detection(cls="car", x=0.0, y=y, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))]

    perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
    perc.set_detector(_TwoStepDetector())
    img = np.zeros((32, 32, 3), dtype=np.uint8)

    import time as _time
    orig_time = _time.time
    sentinel_calls = iter([1800000100.0, 1800000600.0, 1800001200.0])
    try:
        _time.time = lambda: next(sentinel_calls)  # type: ignore[assignment]
        perc.tracker.stage_sim_t(bundle_sim_t(h0.payload))
        perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        assert math.isclose(perc.tracker._last_t or 0.0, 500.1)

        perc.tracker.stage_sim_t(bundle_sim_t(h1.payload))
        pout = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        assert math.isclose(perc.tracker._last_t or 0.0, 500.2)
        # Innovation ry = -1.0, BETA=0.05, dt_sim=0.1 -> speed_mps = -0.5 (sentinel +500s wall jump ignored!)
        assert len(pout.tracks) == 1
        assert math.isclose(pout.tracks[0]["speed_mps"], -0.5, abs_tol=1e-6), f"got {pout.tracks[0]['speed_mps']}"

        # One-shot safety: a direct tick WITHOUT stage_sim_t falls back to pipeline.py:174 time.time() sentinel
        perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        assert math.isclose(perc.tracker._last_t or 0.0, 1800001200.0)
    finally:
        _time.time = orig_time

    # 5. Execute the real run_vision.py caller: both perc.tick sites must pass sim_t.
    _check_supervisor_sim_t()


def test_occ_runtime_step_with_sim_t_and_mutants() -> None:
    """Tests OccRuntime.step with sim_t across VO, OccMemory, OccTracker, and output msg['t'] (kills M12-M15)."""
    from python.perception.occ_geometry import DEFAULT_GRID, rig_cams
    from python.perception.occ_out import OccRuntime
    from python.perception.occ_sparse import OccPrediction

    G = DEFAULT_GRID
    from python.sensors.cameras import load_camera_config
    cams = rig_cams(load_camera_config())
    rng = np.random.default_rng(11)
    # Static posts visible to front camera + one cell behind ego that drops out of view on step 1
    posts = np.stack([rng.uniform(-16, 16, 100), rng.uniform(4, 45, 100)], 1)
    posts = posts[np.abs(posts[:, 0]) > 3.5]

    def make_pred(step_i: int) -> OccPrediction:
        shift = 1.2 * step_i  # 12.0 m/s over dt_sim = 0.1 s
        pts = posts.copy()
        pts[:, 1] -= shift
        keys, cls, prob = [], [], []
        for z in (0.4, 0.8, 1.2):
            xyz = np.concatenate([pts, np.full((len(pts), 1), z)], 1)
            ins = G.inside(xyz)
            keys.append(G.keys_of(xyz[ins]))
            cls.append(np.zeros(int(ins.sum()), np.uint8))
            prob.append(np.full(int(ins.sum()), 0.9, np.float32))
        # Add an unseen static cell on step 0 only (to test OccMemory retention & exp(-dt/tau) decay on step 1)
        if step_i == 0:
            mem_xyz = np.array([[0.0, 8.0, 1.2]], dtype=np.float64)
            # Behind/outside or occluded: put at y=-12.0 where front cam cannot see it, or inside grid behind cameras
            mem_xyz = np.array([[10.0, -6.0, 2.0]], dtype=np.float64)
            if G.inside(mem_xyz)[0]:
                keys.append(G.keys_of(mem_xyz))
                cls.append(np.array([0], np.uint8))
                prob.append(np.array([0.85], np.float32))
        # Moving vehicle cluster (cls == 2 == VEHICLE) advancing by +0.8 m relative to ego per step
        car_y = 20.0 - 0.8 * step_i
        xs = np.linspace(2.5, 4.1, 4)
        ys = np.linspace(car_y - 1.6, car_y + 1.6, 6)
        zs = np.array([0.4, 0.8, 1.2])
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        car_xyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        ins = G.inside(car_xyz)
        keys.append(G.keys_of(car_xyz[ins]))
        cls.append(np.full(int(ins.sum()), 2, np.uint8))
        prob.append(np.full(int(ins.sum()), 0.92, np.float32))

        k = np.concatenate(keys)
        c = np.concatenate(cls)
        p = np.concatenate(prob)
        k, idx = np.unique(k, return_index=True)
        return OccPrediction(k, p[idx], c[idx], 0, int(k.size), (0, 0, int(k.size)))

    class _StubNet:
        def __init__(self, preds: list[OccPrediction]) -> None:
            self.cams = cams
            self.cam_ids = tuple(c.cam_id for c in cams)
            self.grid = G
            self._preds = list(preds)
        def predict(self, _images: Any, *, max_points: int, max_coarse: int, cam_w: Any) -> OccPrediction:
            return self._preds.pop(0)

    rt = OccRuntime(_StubNet([make_pred(0), make_pred(1), make_pred(2)]), memory=True)
    imgs = [object() for _ in cams]
    wall_ts = [100.0, 100.3, 100.6]
    sim_ts = [10.0, 10.1, 10.2]
    msgs = [rt.step(imgs, tw, sim_t=ts) for tw, ts in zip(wall_ts, sim_ts)]

    # M14: msg["t"] uses sim_t, not wall t
    for msg, ts in zip(msgs, sim_ts):
        assert math.isclose(msg["t"], ts, abs_tol=1e-6), f"msg['t']={msg['t']} != sim_t={ts}"

    # M12: ego VO speed uses dt_sim=0.1 -> ~12 m/s (wall dt=0.3 would give ~4 m/s)
    assert msgs[1]["ego"]["ok"] is True
    assert abs(msgs[1]["ego"]["speed_mps"] - 12.0) < 2.0, f"got speed={msgs[1]['ego']['speed_mps']}"

    # M15: tracker uses sim_t -> track hist timestamps are sim_ts and object speed uses dt_sim=0.1
    assert len(rt.tracker.tracks) >= 1
    hist_ts = [h[0] for h in rt.tracker.tracks[0].hist]
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(hist_ts, sim_ts)), f"hist_ts={hist_ts}"
    assert msgs[2]["objects"], "expected tracked vehicle in msg['objects']"
    # With dt_sim=0.1 vs dt_wall=0.3, speed differs by ~3x
    assert msgs[2]["objects"][0]["speed_mps"] > 2.0, f"got obj speed={msgs[2]['objects'][0]['speed_mps']}"

    # M13: OccMemory uses dt = clock_t - prev_t (0.1 s), NOT float(t) - prev_t (90.3 s which wipes memory)
    assert rt.memory is not None
    # On step 1, if dt were 90.3 s, exp(-90.3/2.0) == 0 -> no remembered cells survive; with dt=0.1, cells survive.
    # Verify explicitly on a fresh 2-step run where step 1 drops the extra static cell from raw prediction:
    rt2 = OccRuntime(_StubNet([make_pred(0), make_pred(1)]), memory=True)
    rt2.step(imgs, 100.0, sim_t=10.0)
    # Keep only front cam live on step 1 so side/rear remembered cells are not overwritten by live cams
    imgs_front_only = [object() if c.cam_id == "main" else None for c in cams]
    rt2.step(imgs_front_only, 100.3, sim_t=10.1)
    assert rt2.last_cells is not None
    k_out, _c, p_out, obs_mask = rt2.last_cells
    # Step 0 had an extra static cell at (10.0, -6.0, 2.0) absent from step 1 raw pred.
    # Warped forward by ~1.2 m (dt=0.1s), it must survive in memory with prob ~ 0.85 * exp(-0.1/2.0) ~= 0.81.
    # Under M13 (dt=90.3s), exp(-90.3/2.0) == 0 wipes all remembered cells.
    unseen_probs = p_out[~obs_mask]
    assert unseen_probs.size > 0
    # Remembered cell has decayed prob < 0.85 (step-1 raw cells all have prob 0.90 or 0.92)
    mem_only = unseen_probs[(unseen_probs > 0.5) & (unseen_probs < 0.88)]
    assert mem_only.size >= 1, f"OccMemory lost decayed remembered cell (M13 dt bug); unseen_probs={unseen_probs[:10]}"


def test_sim_t_edge_cases_and_survivor_coverage() -> None:
    """Explicitly exercises M09, M10, M11, M16, M18, M22, M24, M25, M27, M31."""
    from python.perception.occ_ego import EgoMotion, runtime_frame
    from python.perception.occ_geometry import DEFAULT_GRID
    from python.perception.occ_outputs import OccTracker, occ_outputs
    from python.perception.occ_sparse import OccPrediction
    from python.viz.clip_render import timestamps_of
    from python.viz.rv_bev_densify import SRC_MEMFILL, BevMemory, densify
    from python.viz.rv_clip_bundle import export_beamng_clip_bundle, load_clip_bundle
    from python.viz.rv_far_view import WorldMemory

    G = DEFAULT_GRID
    rng = np.random.default_rng(13)
    posts = np.stack([rng.uniform(-16, 16, 100), rng.uniform(-4, 48, 100)], 1)
    posts = posts[np.abs(posts[:, 0]) > 4.0]

    def make_cells(fwd_shift: float) -> tuple[np.ndarray, np.ndarray]:
        pts = posts.copy()
        pts[:, 1] -= fwd_shift
        keys, cls = [], []
        for z in (0.2, 0.6, 1.0, 1.4):
            xyz = np.concatenate([pts, np.full((len(pts), 1), z)], 1)
            ins = G.inside(xyz)
            keys.append(G.keys_of(xyz[ins]))
            cls.append(np.zeros(int(ins.sum()), np.uint8))
        k = np.concatenate(keys)
        c = np.concatenate(cls)
        k, idx = np.unique(k, return_index=True)
        return k, c[idx]

    k0, c0 = make_cells(0.0)
    k1, c1 = make_cells(1.2)
    k2, c2 = make_cells(2.4)

    # M09: inf/nan sim_t falls back to wall t (must produce finite non-zero speed, not 0.0 / inf)
    ego_inf = EgoMotion(grid=G)
    ego_inf.update(k0, c0, 100.0, sim_t=float("inf"))
    est_inf = ego_inf.update(k1, c1, 100.1, sim_t=float("inf"))
    assert est_inf.ok and abs(est_inf.speed_mps - 12.0) < 2.0, f"M09 failed: {est_inf}"

    # M10: duplicate sim_t (and decreasing sim_t) must not raise ZeroDivisionError; returns ok=False then recovers
    ego_dup = EgoMotion(grid=G)
    ego_dup.update(k0, c0, 100.0, sim_t=10.0)
    est_dup = ego_dup.update(k1, c1, 100.1, sim_t=10.0)
    assert est_dup.ok is False
    est_dec = ego_dup.update(k1, c1, 100.2, sim_t=9.5)
    assert est_dec.ok is False
    est_rec = ego_dup.update(k2, c2, 100.3, sim_t=9.6)
    assert est_rec.ok is True and abs(est_rec.speed_mps - 12.0) < 2.0

    # M11 + M16 + M18: runtime_frame & occ_outputs forward sim_t and tr.hist stores clock_t
    def make_car_pred(shift: float, car_y: float) -> OccPrediction:
        ks, cs = make_cells(shift)
        xs = np.linspace(2.5, 4.1, 4)
        ys = np.linspace(car_y - 1.5, car_y + 1.5, 5)
        zs = np.array([0.4, 0.8, 1.2])
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        cxyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        ins = G.inside(cxyz)
        ck = G.keys_of(cxyz[ins])
        k = np.concatenate([ks, ck])
        c = np.concatenate([cs, np.full(len(ck), 2, np.uint8)])
        k, idx = np.unique(k, return_index=True)
        return OccPrediction(k, np.full(len(k), 0.9, np.float32), c[idx], 0, len(k), (0, 0, len(k)))

    p0 = make_car_pred(0.0, 20.0)
    p1 = make_car_pred(1.2, 19.2)
    tr_rf = OccTracker()
    ego_rf = EgoMotion(grid=G)
    runtime_frame(p0, tr_rf, ego_rf, 100.0, sim_t=10.0)
    runtime_frame(p1, tr_rf, ego_rf, 100.3, sim_t=10.1)
    assert len(tr_rf.tracks) >= 1
    assert [round(h[0], 4) for h in tr_rf.tracks[0].hist] == [10.0, 10.1], f"M11/M18: {tr_rf.tracks[0].hist}"

    tr_oo = OccTracker()
    occ_outputs(p0, tr_oo, 100.0, ego_speed_mps=12.0, grid=G, sim_t=10.0)
    occ_outputs(p1, tr_oo, 100.3, ego_speed_mps=12.0, grid=G, sim_t=10.1)
    assert len(tr_oo.tracks) >= 1
    assert [round(h[0], 4) for h in tr_oo.tracks[0].hist] == [10.0, 10.1], f"M16/M18: {tr_oo.tracks[0].hist}"

    # M22: clip_render.timestamps_of rejects NaN/inf sim_t and falls back to row["t"]
    ts_bad = timestamps_of([
        {"t": 100.0, "ego": {"sim_t": float("nan")}},
        {"t": 100.5, "ego": {"sim_t": float("inf")}},
    ])
    assert ts_bad == [100.0, 100.5], f"M22: {ts_bad}"

    # M24 + M25: densify forwards sim_t to memory.query AND accepts t_now=None when sim_t is given
    bm = BevMemory(max_age_s=2.0)
    mem_pts = np.array([[4.0, 12.0, 0.2]], dtype=np.float64)
    mem_rgb = np.array([[80, 90, 100]], dtype=np.uint8)
    bm.ingest(mem_pts, mem_rgb, np.array([1], np.uint8), np.array([0], np.uint8), t=100.0, dynamic_ids=(), sim_t=10.0)
    live_pts = np.array([[0.0, 6.0, 0.2]], dtype=np.float64)
    live_rgb = np.array([[50, 60, 70]], dtype=np.uint8)
    res_m24 = densify(
        live_pts, live_rgb, np.array([0.2]), np.array([1], np.uint8), np.array([0], np.uint8),
        ground_ids=(1,), dynamic_ids=(), memory=bm, t_now=1000.0, sim_t=10.5,
    )
    assert res_m24.stats["mem_points"] >= 1, f"M24: expected memory point, got {res_m24.stats}"
    res_m25 = densify(
        live_pts, live_rgb, np.array([0.2]), np.array([1], np.uint8), np.array([0], np.uint8),
        ground_ids=(1,), dynamic_ids=(), memory=bm, t_now=None, sim_t=10.5,
    )
    assert res_m25.stats["mem_points"] >= 1, f"M25: expected memory point with t_now=None, sim_t=10.5, got {res_m25.stats}"
    raised = False
    try:
        densify(
            live_pts, live_rgb, np.array([0.2]), np.array([1], np.uint8), np.array([0], np.uint8),
            ground_ids=(1,), dynamic_ids=(), memory=bm, t_now=None, sim_t=None,
        )
    except ValueError:
        raised = True
    assert raised, "densify with memory and t_now=None, sim_t=None must raise ValueError"

    # M31: WorldMemory.add with empty pts prunes using clock_t (sim_t), NOT wall t_s
    wm = WorldMemory(max_age_s=2.0)
    wm.add(np.array([[1.0, 10.0, 0.5]]), np.array([[10, 20, 30]], np.uint8), np.array([0.2]), t_s=100.0, sim_t=10.0)
    wm.add(np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0), t_s=1000.0, sim_t=10.5)
    assert len(wm) == 1, f"M31: empty add pruned using wall t_s instead of sim_t (len={len(wm)})"

    # M27: export_beamng_clip_bundle uses ego.sim_t from state.jsonl, NOT wall row["t"]
    import cv2
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "clip"
        odir = Path(td) / "out"
        (cdir / "raw" / "main").mkdir(parents=True)
        dummy = np.full((16, 24, 3), 120, dtype=np.uint8)
        rows = []
        for idx, (tw, ts) in enumerate([(1795583942.0, 10.0), (1795583942.3, 10.1)]):
            rel = f"raw/main/{idx:06d}.png"
            cv2.imwrite(str(cdir / rel), dummy)
            rows.append({
                "i": idx,
                "t": tw,
                "ego": {
                    "sim_t": ts,
                    "pos": [0.0, float(idx), 0.0],
                    "dir": [0.0, 1.0, 0.0],
                    "up": [0.0, 0.0, 1.0],
                    "speed_mps": 10.0,
                    "yaw_rate": 0.0,
                },
                "cams": {
                    "main": {
                        "file": rel,
                        "resolution": [24, 16],
                        "K": [20.0, 20.0, 12.0, 8.0],
                        "pos_m": [0.0, 1.0, 1.3],
                        "fov_v": 60.0,
                    }
                },
            })
        (cdir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        export_beamng_clip_bundle(cdir, odir, max_frames=2, stride=4)
        loaded = load_clip_bundle(odir)
        exported_ts = [float(f.ego_pose.t_s) for f in loaded.frames]
        assert exported_ts == [10.0, 10.1], f"M27: expected [10.0, 10.1], got {exported_ts}"



def _r21_occ_net(n: int):
    """Tests OccRuntime.step with sim_t across VO, OccMemory, OccTracker, and output msg['t'] (kills M12-M15)."""
    from python.perception.occ_geometry import DEFAULT_GRID, rig_cams
    from python.perception.occ_out import OccRuntime
    from python.perception.occ_sparse import OccPrediction

    G = DEFAULT_GRID
    from python.sensors.cameras import load_camera_config
    cams = rig_cams(load_camera_config())
    rng = np.random.default_rng(11)
    # Static posts visible to front camera + one cell behind ego that drops out of view on step 1
    posts = np.stack([rng.uniform(-16, 16, 100), rng.uniform(4, 45, 100)], 1)
    posts = posts[np.abs(posts[:, 0]) > 3.5]

    def make_pred(step_i: int) -> OccPrediction:
        shift = 1.2 * step_i  # 12.0 m/s over dt_sim = 0.1 s
        pts = posts.copy()
        pts[:, 1] -= shift
        keys, cls, prob = [], [], []
        for z in (0.4, 0.8, 1.2):
            xyz = np.concatenate([pts, np.full((len(pts), 1), z)], 1)
            ins = G.inside(xyz)
            keys.append(G.keys_of(xyz[ins]))
            cls.append(np.zeros(int(ins.sum()), np.uint8))
            prob.append(np.full(int(ins.sum()), 0.9, np.float32))
        # Add an unseen static cell on step 0 only (to test OccMemory retention & exp(-dt/tau) decay on step 1)
        if step_i == 0:
            mem_xyz = np.array([[0.0, 8.0, 1.2]], dtype=np.float64)
            # Behind/outside or occluded: put at y=-12.0 where front cam cannot see it, or inside grid behind cameras
            mem_xyz = np.array([[10.0, -6.0, 2.0]], dtype=np.float64)
            if G.inside(mem_xyz)[0]:
                keys.append(G.keys_of(mem_xyz))
                cls.append(np.array([0], np.uint8))
                prob.append(np.array([0.85], np.float32))
        # Moving vehicle cluster (cls == 2 == VEHICLE) advancing by +0.8 m relative to ego per step
        car_y = 20.0 - 0.8 * step_i
        xs = np.linspace(2.5, 4.1, 4)
        ys = np.linspace(car_y - 1.6, car_y + 1.6, 6)
        zs = np.array([0.4, 0.8, 1.2])
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        car_xyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        ins = G.inside(car_xyz)
        keys.append(G.keys_of(car_xyz[ins]))
        cls.append(np.full(int(ins.sum()), 2, np.uint8))
        prob.append(np.full(int(ins.sum()), 0.92, np.float32))

        k = np.concatenate(keys)
        c = np.concatenate(cls)
        p = np.concatenate(prob)
        k, idx = np.unique(k, return_index=True)
        return OccPrediction(k, p[idx], c[idx], 0, int(k.size), (0, 0, int(k.size)))

    class _StubNet:
        def __init__(self, preds: list[OccPrediction]) -> None:
            self.cams = cams
            self.cam_ids = tuple(c.cam_id for c in cams)
            self.grid = G
            self._preds = list(preds)
        def predict(self, _images: Any, *, max_points: int, max_coarse: int, cam_w: Any) -> OccPrediction:
            return self._preds.pop(0)
    return _StubNet([make_pred(i) for i in range(n)]), [object() for _ in cams]


_R21_SEQUENCE = (True, True, False, True, False)


def _r21_clock(i: int, use_sim: bool | None = None) -> tuple[float, float | None, float]:
    sim = 10.0 + 0.1 * i
    wall = 1800000000.0 + 500.0 * i
    if use_sim is None:
        use_sim = _R21_SEQUENCE[i]
    return wall, (sim if use_sim else None), (sim if use_sim else wall)


def test_iou_tracker_reanchors_on_clock_source_switch() -> None:
    from python.perception.detect import Detection
    from python.perception.track import IoUTracker

    for mode in ("staged", "keyword"):
        trk = IoUTracker()
        trk.update([Detection(cls="car", x=0.0, y=20.0, yaw=0.0, conf=0.9, xyxy=(0, 0, 10, 10))],
                   now=1800000000.0, sim_t=10.0)
        for i, use_sim in enumerate(_R21_SEQUENCE):
            if i == 0:
                continue
            wall, sim, expected = _r21_clock(i, use_sim)
            tr = trk.tracks[0]
            tr.vx, tr.speed_mps = 2.0, 4.0
            x0, y0 = tr.x, tr.y
            tr.misses = 0
            if mode == "staged":
                trk.stage_sim_t(sim)
                trk.update([], now=wall)
            else:
                trk.update([], now=wall, sim_t=sim)
            assert trk._last_t == expected, (mode, i, trk._last_t, expected)
            assert math.isclose(tr.x - x0, 0.2, abs_tol=1e-6), (mode, i, "x moved", tr.x - x0)
            assert math.isclose(tr.y - y0, 0.4, abs_tol=1e-6), (mode, i, "y moved", tr.y - y0)


def test_iou_tracker_frame_without_sim_t_never_reuses_staged_value() -> None:
    from python.perception.track import IoUTracker

    for missing in (None, float("nan"), float("inf"), True):
        trk = IoUTracker()
        trk.stage_sim_t(10.0)
        trk.update([], now=1800000000.0)
        assert trk._last_t == 10.0
        # Consumed one-shot value: the next unstaged update uses its own wall time.
        trk.update([], now=1800000500.0)
        assert trk._last_t == 1800000500.0, trk._last_t
        # Explicitly staging a missing/invalid value replaces any earlier staged value.
        trk.stage_sim_t(10.2)
        trk.update([], now=1800001000.0)
        assert trk._last_t == 10.2
        trk.stage_sim_t(10.3)
        trk.stage_sim_t(missing)  # type: ignore[arg-type]
        trk.update([], now=1800001500.0)
        assert trk._last_t == 1800001500.0, (missing, trk._last_t)


def test_tech_yaw_rate_reanchors_on_clock_source_switch() -> None:
    from unittest import mock
    import time as _time
    from python.sensors.tech import TechSession

    sess = TechSession(config={})
    vehicle = type("V", (), {"vid": "ego0", "model": "etk800"})()
    sess.vehicle = vehicle
    cur: dict[str, Any] = {}
    sess._poll_sensors = lambda _v: {"state": cur["st"]}  # type: ignore[assignment]
    sess._state = lambda _v, s: s["state"]  # type: ignore[assignment]
    sess._fill_nav = lambda _d: None  # type: ignore[assignment]
    sess._soft_esc_hold = lambda _v: False  # type: ignore[assignment]
    sess._sensors_poll_ok = True
    seq = (True, True, False, False, True, True, False)
    with mock.patch.object(_time, "time", lambda: cur["wall"]):
        for i, use_sim in enumerate(seq):
            wall, sim, _expected = _r21_clock(i, use_sim)
            ang = 0.05 * i
            cur["wall"] = wall
            cur["st"] = {"pos": [0.0, float(i), 0.0], "dir": [-math.sin(ang), math.cos(ang), 0.0],
                         "up": [0.0, 0.0, 1.0], "vel": [0.0, 10.0, 0.0]}
            if sim is not None:
                cur["st"]["time"] = sim
            data = sess.poll()
            assert data.sim_t == sim, (i, data.sim_t, sim)
            if i > 0 and (not seq[i - 1] and not use_sim):
                # Constant wall source keeps the existing dt gate (500 s is outside it).
                assert data.yaw_rate is None, (i, data.yaw_rate)
            elif i > 0:
                assert data.yaw_rate is not None and math.isclose(data.yaw_rate, 0.5, abs_tol=1e-3), (i, data.yaw_rate)


def test_ego_motion_reanchors_on_clock_source_switch() -> None:
    from python.perception.occ_ego import EgoMotion

    net, _ = _r21_occ_net(5)
    ego = EgoMotion(grid=net.grid)
    for i, pred in enumerate(net._preds):
        wall, sim, expected = _r21_clock(i)
        est = ego.update(pred.keys, pred.cls, wall, sim_t=sim)
        assert ego._prev is not None and ego._prev[2] == expected
        if i == 0:
            assert not est.ok
        else:
            assert est.ok, ("ego", i, est)
            assert abs(est.speed_mps - 12.0) < 2.0, ("ego", i, est)


def test_occ_tracker_reanchors_on_clock_source_switch() -> None:
    from python.perception.occ_outputs import OccTracker

    obj = {"x": 0.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}
    # Probe the ego compensation at every position of the switch sequence.
    for probe in range(1, len(_R21_SEQUENCE)):
        trk = OccTracker(min_frames=2)
        for i in range(probe):
            wall, sim, _ = _r21_clock(i)
            trk.update([dict(obj)], wall, ego_speed_mps=0.0, sim_t=sim)
        wall, sim, expected = _r21_clock(probe)
        trk.update([], wall, ego_speed_mps=2.0, ego_yaw_rate=0.0, sim_t=sim)
        tr = trk.tracks[0]
        assert math.isclose(20.0 - tr.hist[-1][2], 0.2, abs_tol=1e-5), ("compensation", probe, tr.hist)
        assert math.isclose(expected - tr.hist[-1][0], 0.1, abs_tol=1e-5), ("history", probe, tr.hist, expected)

    trk = OccTracker(min_frames=2)
    for i in range(len(_R21_SEQUENCE)):
        wall, sim, expected = _r21_clock(i)
        out = trk.update([dict(obj, y=20.0 - 0.5 * i)], wall, ego_speed_mps=0.0, sim_t=sim)
        assert len(trk.tracks) == 1, (i, trk.tracks)
        ts = [h[0] for h in trk.tracks[0].hist]
        assert ts[-1] == expected, (i, ts, expected)
        for a, b in zip(ts, ts[1:]):
            assert math.isclose(b - a, 0.1, abs_tol=1e-5), ("history", i, ts)
        if i > 0:
            assert math.isclose(out[0]["vy"], -5.0, abs_tol=0.01), (i, out)


def test_occ_runtime_reanchors_on_clock_source_switch() -> None:
    from python.perception.occ_ego import runtime_frame, EgoMotion
    from python.perception.occ_out import OccRuntime
    from python.perception.occ_outputs import OccTracker

    seq = (True, True, False, True, False, False)
    net, imgs = _r21_occ_net(len(seq))
    rt = OccRuntime(net, memory=True)
    mem_dts: list[float | None] = []
    assert rt.memory is not None
    orig_step = rt.memory.step

    def record(*args: Any, **kw: Any) -> Any:
        mem_dts.append(kw["dt"])
        return orig_step(*args, **kw)

    rt.memory.step = record  # type: ignore[method-assign]
    built_ts: list[float] = []
    orig_build = rt._build

    def record_build(pred: Any, out: Any, *args: Any, **kw: Any) -> Any:
        built_ts.append(out["t"])
        return orig_build(pred, out, *args, **kw)

    rt._build = record_build  # type: ignore[method-assign]
    for i, use_sim in enumerate(seq):
        wall, sim, expected = _r21_clock(i, use_sim)
        msg = rt.step(imgs, wall, sim_t=sim)
        assert math.isclose(msg["t"], expected, abs_tol=1e-5), (i, msg["t"], expected)
        assert math.isclose(built_ts[-1], expected, abs_tol=1e-5), (i, built_ts[-1], expected)
        if i == 0:
            assert msg["ego"]["dt_s"] is None and mem_dts[-1] is None
            continue
        want = 500.0 if (not seq[i - 1] and not use_sim) else 0.1
        assert msg["ego"]["dt_s"] is not None and math.isclose(msg["ego"]["dt_s"], want, abs_tol=1e-5), (i, msg["ego"])
        assert mem_dts[-1] is not None and math.isclose(float(mem_dts[-1]), want, abs_tol=1e-5), (i, mem_dts)
        if want == 0.1:
            assert msg["ego"]["ok"] is True and abs(msg["ego"]["speed_mps"] - 12.0) < 2.0, (i, msg["ego"])
        assert rt.tracker.tracks, i
        for tr in rt.tracker.tracks:
            ts = [h[0] for h in tr.hist]
            assert ts[-1] == expected or tr.misses, (i, ts, expected)
            for a, b in zip(ts, ts[1:]):
                assert 0.0 < b - a <= 501.0, (i, ts)  # a missed track can span more than one frame

    # runtime_frame is the other downstream entry point.
    net2, _ = _r21_occ_net(5)
    ego2 = EgoMotion(grid=net2.grid)
    tr2 = OccTracker(min_frames=2)
    for i, pred in enumerate(net2._preds):
        wall, sim, expected = _r21_clock(i)
        out = runtime_frame(pred, tr2, ego2, wall, sim_t=sim)
        if i > 0:
            assert out["ego"]["motion_ok"] is True, (i, out["ego"])
            assert abs(out["ego"]["speed_mps"] - 12.0) < 2.0, (i, out["ego"])
        assert any(tr.misses == 0 and tr.hist[-1][0] == expected for tr in tr2.tracks), (i, tr2.tracks)
        for tr in tr2.tracks:
            ts = [h[0] for h in tr.hist]
            for a, b in zip(ts, ts[1:]):
                k = (b - a) / 0.1
                assert k > 0.99 and k < 4.01 and abs(k - round(k)) < 0.01, (i, ts)


def test_constant_clock_sources_keep_measured_dt() -> None:
    from python.perception.occ_ego import EgoMotion
    from python.perception.occ_outputs import OccTracker
    from python.perception.occ_out import OccRuntime
    from python.perception.track import IoUTracker, Track

    for use_sim in (False, True):
        base = 1800000000.0
        iou = IoUTracker()
        iou.update([], now=base, sim_t=10.0 if use_sim else None)
        iou.tracks.append(Track(id=1, cls="car", x=0.0, y=20.0, yaw=0.0, speed_mps=4.0, vx=2.0))
        iou.update([], now=base + 0.25, sim_t=10.25 if use_sim else None)
        assert math.isclose(iou.tracks[0].x, 0.5, abs_tol=1e-5), (use_sim, iou.tracks[0])
        assert math.isclose(iou.tracks[0].y, 21.0, abs_tol=1e-5), (use_sim, iou.tracks[0])

        net, imgs = _r21_occ_net(4)
        rt = OccRuntime(_copy_net(net), memory=False)
        ego = EgoMotion(grid=net.grid)
        occ = OccTracker()
        for i in range(2):
            pred = net._preds[i]
            wall = base + 0.25 * i
            sim = 10.0 + 0.25 * i if use_sim else None
            est = ego.update(pred.keys, pred.cls, wall, sim_t=sim)
            occ.update([{"x": 0.0, "y": 20.0 - 0.5 * i, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}],
                       wall, ego_speed_mps=2.0, sim_t=sim)
            msg = rt.step(imgs, wall, sim_t=sim)
            if i == 1:
                assert est.ok and abs(est.speed_mps - 12.0 / 2.5) < 1.0, (use_sim, est)
                assert math.isclose(msg["ego"]["dt_s"], 0.25, abs_tol=1e-5), (use_sim, msg["ego"])
                assert math.isclose(occ.tracks[0].hist[-1][0] - occ.tracks[0].hist[0][0], 0.25, abs_tol=1e-5)


def _copy_net(net: Any) -> Any:
    import copy

    c = copy.copy(net)
    c._preds = list(net._preds)
    return c



def _r3_det(y: float, x: float = 0.0, conf: float = 0.9) -> Any:
    from python.perception.detect import Detection
    return Detection(cls="vehicle", x=x, y=y, yaw=0.0, conf=conf, xyxy=(0, 0, 10, 10))


def _r3_snapshot(trk: Any) -> tuple[Any, Any, Any]:
    from dataclasses import asdict
    from python.perception.cipv import select_cipv

    tracks = [asdict(t) for t in trk.tracks]
    c = select_cipv(trk.as_dicts(), path_width=2.0, ego_speed_mps=10.0)
    return tracks, (c.ttc_lead, c.aeb, None if c.track is None else c.track["id"]), trk._last_t


def _r3_engage(mode: str = "sim", trace: bool = False) -> list[dict[str, Any]]:
    """Skeptic's engage-refit repro: a slowly closing lead, same frame ticked twice."""
    from python.perception.cipv import select_cipv
    from python.perception.pipeline import ModularPerception

    class Det:
        name = "stub_det"
        def __init__(self) -> None:
            self.n = 0
        def detect(self, _bgr: Any) -> list[Any]:
            y = 20.0 - 0.2 * self.n
            self.n += 1
            return [_r3_det(y)]

    perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
    perc.set_detector(Det())
    img = np.zeros((32, 32, 3), np.uint8)
    code, env = _refit_env(perc, img)
    rows: list[dict[str, Any]] = []

    def record(label: str, pout: Any) -> None:
        c = select_cipv(pout.tracks, path_width=2.0, ego_speed_mps=10.0)
        row = {"label": label, "speed": float(pout.tracks[0]["speed_mps"]), "vx": float(perc.tracker.tracks[0].vx),
               "y": float(pout.tracks[0]["y"]), "ttc": c.ttc_lead, "aeb": c.aeb,
               "plan_aeb": pout.planner.get("aeb")}
        rows.append(row)
        if trace:
            ttc = "None" if row["ttc"] is None else f"{row['ttc']:.3f}"
            print(f"{mode:4s} {label:12s} speed={row['speed']:.3f} y={row['y']:.3f} "
                  f"ttc={ttc} aeb={row['aeb']} plan_aeb={row['plan_aeb']}")

    from unittest import mock
    for i in range(6):
        sim = 500.0 + 0.1 * i if mode == "sim" else None
        wall = 1800000000.0 + 0.1 * i
        if sim is not None:
            perc.tracker.stage_sim_t(sim)
        with mock.patch.object(time, "time", lambda wall=wall: wall):
            pout = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        record(f"frame {i}", pout)
        if i == 4:
            env["tick_sim_t"] = sim
            with mock.patch.object(time, "time", lambda wall=wall: wall + 0.01):
                exec(code, env)
            record("engage-refit", env["pout"])
    return rows


def test_engage_refit_duplicate_sim_t_keeps_velocity_and_aeb_off() -> None:
    for mode in ("sim", "wall"):
        rows = _r3_engage(mode)
        refit_i = next(i for i, r in enumerate(rows) if r["label"] == "engage-refit")
        before, refit, after = rows[refit_i - 1], rows[refit_i], rows[refit_i + 1]
        assert math.isclose(before["speed"], -0.685, abs_tol=0.002), before
        assert before["ttc"] is not None and 28.0 <= before["ttc"] <= 29.0, before
        for row in (refit, after):
            assert row["aeb"] == "off" and row["plan_aeb"] != "brake", (mode, rows)
            assert -1.1 <= row["speed"] <= -0.6, (mode, rows)
            # The fixture's detector advances on the refit call too, so the next
            # measurement is 0.4 m closer; the refit itself is checked below.
            assert row["ttc"] is not None and 18.0 <= row["ttc"] <= 30.0, (mode, rows)
        assert 28.0 <= refit["ttc"] <= 29.0, (mode, refit)
        assert refit["speed"] == before["speed"] and refit["vx"] == before["vx"], (mode, before, refit)
        assert refit["y"] < before["y"], (mode, before, refit)
        assert refit["ttc"] <= before["ttc"], (mode, before, refit)
        assert math.isclose(refit["ttc"], refit["y"] / -refit["speed"], abs_tol=0.01), refit


def test_iou_duplicate_held_and_backwards_frames_hold_velocity_refresh_position() -> None:
    from python.sensors.cameras import CameraFrameBundle
    from python.sensors.frame_slot import LatestFrameSlot, bundle_sim_t
    from python.perception.track import IoUTracker

    for mode in ("sim", "wall", "staged", "held"):
        trk = IoUTracker()
        trk.update([_r3_det(20.0, 0.0)], now=1800000000.0, sim_t=None if mode == "wall" else 100.0)
        trk.update([_r3_det(19.5, 0.3)], now=1800000000.1, sim_t=None if mode == "wall" else 100.1)
        tr = trk.tracks[0]
        assert tr.vx > 0.0 and tr.speed_mps < 0.0, tr
        anchor_t = trk._last_vel_t
        before = _r3_snapshot(trk)
        for offset in (0.0, -0.001, -0.1, -50.0, 0.001, 0.01):
            sim = 100.1 + offset
            prior = (tr.x, tr.y, tr.vx, tr.speed_mps, tr.age)
            if mode == "wall":
                out = trk.update([_r3_det(19.0, 0.8, conf=0.5)], now=1800000000.1 + offset)
            elif mode == "sim":
                out = trk.update([_r3_det(19.0, 0.8, conf=0.5)], now=1800000000.2, sim_t=sim)
            elif mode == "staged":
                trk.stage_sim_t(sim)
                out = trk.update([_r3_det(19.0, 0.8, conf=0.5)], now=1800000000.2)
            else:
                slot = LatestFrameSlot()
                slot.put(CameraFrameBundle(captured_at=100.0, unique_gpu_n=1, sim_t=sim))
                first, held = slot.take(), slot.take()
                assert first is not None and held is first
                trk.stage_sim_t(bundle_sim_t(held.payload))
                out = trk.update([_r3_det(19.0, 0.8, conf=0.5)], now=1800000000.2)
            assert (tr.vx, tr.speed_mps, tr.age) == prior[2:], (mode, offset, prior, tr)
            assert math.isclose(tr.x, prior[0] + 0.3 * (0.8 - prior[0]), abs_tol=1e-12), (mode, offset, prior, tr)
            assert math.isclose(tr.y, prior[1] + 0.3 * (19.0 - prior[1]), abs_tol=1e-12), (mode, offset, prior, tr)
            assert trk._last_t == before[2] and trk._last_vel_t == anchor_t
            assert len(out) == 1 and out[0] is tr

        # The next frame that does advance uses the elapsed time from the retained stamp.
        y0, v0 = before[0][0]["y"], tr.speed_mps
        if mode == "wall":
            trk.update([], now=1800000000.3)
        else:
            trk.update([], now=1800000000.3, sim_t=100.3)
        assert math.isclose(tr.y, y0 + v0 * 0.2, abs_tol=1e-5), (mode, y0, v0, tr)
        assert tr.speed_mps == v0
        y1 = tr.y
        if mode == "wall":
            trk.update([_r3_det(y1 - 0.5)], now=1800000000.4)
        else:
            trk.update([_r3_det(y1 - 0.5)], now=1800000000.4, sim_t=100.4)
        assert tr.speed_mps < v0, (mode, v0, tr)


def test_duplicate_frames_equal_single_frames_and_match_main_aeb() -> None:
    from python.perception.track import IoUTracker
    from python.perception.cipv import select_cipv

    def run(duplicates: bool, start: float, closing: float) -> list[Any]:
        trk = IoUTracker()
        t = 10.0
        out = []
        for i in range(30):
            y = start - closing * (t - 10.0)
            trk.update([_r3_det(y)], now=1800000000.0 + t, sim_t=t)
            snap = _r3_snapshot(trk)
            if duplicates:
                trk.update([_r3_det(y)], now=1800000000.01 + t, sim_t=t)
                assert len(trk.tracks) == len(snap[0])
                for old, new in zip(snap[0], trk.tracks):
                    assert (new.vx, new.speed_mps) == (old["vx"], old["speed_mps"]), (i, old, new)
            out.append([(x.id, x.vx, x.speed_mps) for x in trk.tracks])
            t += 0.1
        return out

    assert run(True, 40.0, 2.0) == run(False, 40.0, 2.0)

    # A genuinely fast-closing lead must still brake: the guard does not weaken AEB.
    trk = IoUTracker()
    decisions = []
    for i in range(8):
        stamp = 10.0 + 0.1 * i
        y = 12.0 - 1.0 * i
        trk.update([_r3_det(y)], now=1800000000.0 + stamp, sim_t=stamp)
        trk.update([_r3_det(y)], now=1800000000.01 + stamp, sim_t=stamp)
        c = select_cipv(trk.as_dicts(), path_width=2.0, ego_speed_mps=10.0)
        decisions.append(c.aeb)
        for tr in trk.tracks:
            assert math.isfinite(tr.speed_mps) and abs(tr.speed_mps) < 70.0
    assert decisions[-1] == "brake", decisions


def _r3_expected_dt(elapsed: float) -> float | None:
    # Independent specification: half of the 0.1 s nominal frame, and a 1 s cap.
    if elapsed < 0.05:
        return None
    return min(elapsed, 1.0)


def test_iou_dt_is_actual_and_bounded() -> None:
    from python.perception import track
    import random

    minimum = getattr(track, "MIN_VEL_DT", None)
    maximum = getattr(track, "MAX_VEL_DT", None)
    assert minimum == 0.05 and maximum == 1.0, (minimum, maximum)

    for use_sim in (True, False):
        base = 10.0 if use_sim else 1800000000.0
        for elapsed in (0.0, -0.2, 0.001, 0.049, 0.05, 0.051, 0.1, 0.3, 1.0, 1.01, 10.0):
            trk = track.IoUTracker(gate_m=100.0)
            trk.update([], now=base, sim_t=base if use_sim else None)
            tr = track.Track(id=1, cls="vehicle", x=1.0, y=30.0, yaw=0.0, speed_mps=-2.0, vx=0.5)
            trk.tracks.append(tr)
            now = base + elapsed
            trk.update([_r3_det(29.0, 1.4)], now=now, sim_t=now if use_sim else None)
            dt = _r3_expected_dt(now - base)
            if dt is None:
                assert (tr.vx, tr.speed_mps) == (0.5, -2.0), (use_sim, elapsed, tr)
                assert math.isclose(tr.x, 1.0 + track.ALPHA * 0.4, abs_tol=1e-12)
                assert math.isclose(tr.y, 30.0 + track.ALPHA * (29.0 - 30.0), abs_tol=1e-12)
                assert trk._last_t == base and trk._last_vel_t == base
            else:
                px, py = 1.0 + 0.5 * dt, 30.0 - 2.0 * dt
                want_v = -2.0 + track.BETA * (29.0 - py) / dt
                want_vx = 0.5 + track.BETA * (1.4 - px) / dt
                assert math.isclose(tr.speed_mps, want_v, abs_tol=1e-9), (use_sim, elapsed, tr, want_v)
                assert math.isclose(tr.vx, want_vx, abs_tol=1e-9), (use_sim, elapsed, tr, want_vx)
                assert math.isclose(tr.y, py + track.ALPHA * (29.0 - py), abs_tol=1e-9)
                assert trk._last_t == now

    rng = random.Random(4493)
    for _ in range(20):
        trk = track.IoUTracker()
        t = 100.0
        trk.update([_r3_det(50.0)], now=t, sim_t=t)
        for _k in range(40):
            delta = rng.choice([-1.0, -0.1, 0.0, 0.0005, 0.01, 0.05, 0.1, 0.5, 2.0, 1000.0])
            t = float(trk._last_t) + delta
            before = _r3_snapshot(trk)
            y = trk.tracks[0].y if trk.tracks else 50.0
            trk.update([_r3_det(y + rng.uniform(-3.9, 3.9), rng.uniform(-1.0, 1.0))], now=t, sim_t=t)
            for tr in trk.tracks:
                assert all(math.isfinite(v) for v in (tr.x, tr.y, tr.vx, tr.speed_mps)), tr
                assert abs(tr.vx) <= 40.0 and abs(tr.speed_mps) <= 40.0, tr
            if delta < 0.049:
                # Use the actual stored difference near floating-point boundaries.
                if float(t) - float(before[2]) < 0.05:
                    assert trk._last_t == before[2]
                    old_by_id = {x["id"]: x for x in before[0]}
                    for held in trk.tracks:
                        if held.id in old_by_id:
                            old = old_by_id[held.id]
                            assert (held.vx, held.speed_mps) == (old["vx"], old["speed_mps"])

    # At the gate edge, the association gate and the minimum dt bound one velocity step.
    trk = track.IoUTracker()
    trk.update([_r3_det(30.0)], now=10.0, sim_t=10.0)
    tr = trk.tracks[0]
    trk.update([_r3_det(26.01)], now=10.05, sim_t=10.05)
    assert abs(tr.speed_mps) <= track.BETA * trk.gate_m / 0.05 + 1e-12, tr
    assert tr.speed_mps > -4.0, tr


def test_iou_jitter_and_fractional_frame_intervals_track_true_speed() -> None:
    from python.perception.track import IoUTracker
    import random

    rng = random.Random(4495)
    for fraction in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        for jitter in (False, True):
            for speed in (-8.0, -2.0, 3.0):
                trk = IoUTracker()
                t = 0.0
                trk.update([_r3_det(200.0, 0.0)], now=1800000000.0, sim_t=10.0)
                for _ in range(120):
                    dt = 0.1 * fraction * (rng.uniform(0.7, 1.3) if jitter else 1.0)
                    t += dt
                    anchor = float(trk._last_t)
                    tr = trk.tracks[0]
                    x, y, vx, v = tr.x, tr.y, tr.vx, tr.speed_mps
                    x, y = trk._anchor_pos.get(tr.id, (x, y))
                    elapsed = (10.0 + t) - anchor
                    mx, my = 0.5 * speed * t, 200.0 + speed * t
                    trk.update([_r3_det(my, mx)], now=1800000000.0 + t, sim_t=10.0 + t)
                    if elapsed >= 0.05:
                        want = v + 0.05 * (my - (y + v * elapsed)) / elapsed
                        want_x = vx + 0.05 * (mx - (x + vx * elapsed)) / elapsed
                        assert math.isclose(tr.speed_mps, want, abs_tol=1e-8), (dt, tr, want)
                        assert math.isclose(tr.vx, want_x, abs_tol=1e-8), (dt, tr, want_x)
                assert len(trk.tracks) == 1
                tr = trk.tracks[0]
                assert abs(tr.speed_mps - speed) <= 0.10 * abs(speed), (fraction, jitter, speed, tr)
                assert abs(tr.vx - 0.5 * speed) <= 0.10 * abs(0.5 * speed), (fraction, jitter, speed, tr)


def test_live_and_refit_ticks_property_no_new_time_and_determinism() -> None:
    import random

    rng = random.Random(4497)
    sims: list[float] = []
    ys: list[float] = []
    kinds: list[str] = []
    t = 500.0
    start = 40.0

    def add(stamp: float, kind: str, noise: float = 0.0) -> None:
        sims.append(stamp)
        ys.append(start - 2.0 * (t - 500.0) + noise)
        kinds.append(kind)

    add(t, "first")
    for _ in range(5):
        t += 0.1
        add(t, "normal")
    extras = ["dup", "back", "short", "normal", "dup", "long", "normal", "short"]
    for kind in extras:
        if kind == "dup":
            add(t, kind, rng.choice([-0.2, 0.2]))
        elif kind == "back":
            add(t - rng.choice([0.01, 0.1, 0.3]), kind, 0.2)
        elif kind == "short":
            add(t + rng.choice([0.001, 0.01, 0.02]), kind, -0.2)
        elif kind == "long":
            t += 1.5
            add(t, kind)
        else:
            t += 0.1 * rng.uniform(0.7, 1.3)
            add(t, kind)

    # Refit every frame, repeating that frame's stamp. For a held frame the refit
    # repeats its (possibly backwards) stamp too.
    custom = {"sim": sims, "y": ys, "refit": set(range(len(sims))), "wall_step": 0.1}
    first = _drive_supervisor(sims, custom=custom)
    second = _drive_supervisor(sims, custom=custom)
    assert first == second, "same input produced different tracker output"
    assert [(r["frame"], r["site"]) for r in first] == [
        (i, site) for i in range(len(sims)) for site in ("normal", "refit")]

    from python.perception.cipv import select_cipv

    def cipv(rec: dict[str, Any]) -> tuple[Any, Any]:
        c = select_cipv(rec["tracks"], path_width=2.0, ego_speed_mps=10.0)
        return c.ttc_lead, c.aeb

    anchor_state: dict[str, Any] = dict(first[0]["state"][0])
    for n, rec in enumerate(first):
        i = rec["frame"]
        assert len(rec["state"]) == 1, (i, kinds[i], rec)
        st = rec["state"][0]
        assert math.isfinite(st["speed_mps"]) and abs(st["speed_mps"]) < 70.0, rec
        assert math.isfinite(st["vx"]) and abs(st["vx"]) < 70.0, rec
        if n == 0:
            continue
        prev = first[n - 1]
        stamp = sims[i] if rec["site"] == "normal" else custom.get("refit_sim", {}).get(i, sims[i])
        elapsed = stamp - prev["last"]
        if elapsed < 0.05:
            p = prev["state"][0]
            assert (st["vx"], st["speed_mps"]) == (p["vx"], p["speed_mps"]), (i, kinds[i], rec["site"], elapsed, prev, rec)
            assert math.isclose(st["y"], p["y"] + 0.3 * (ys[i] - p["y"]), abs_tol=1e-9), (i, kinds[i], prev, rec)
            assert math.isclose(st["x"], p["x"], abs_tol=1e-9)
            assert rec["last"] == prev["last"], (i, kinds[i], prev["last"], rec["last"])
            if ys[i] < p["y"]:
                assert cipv(rec)[0] <= cipv(prev)[0], (i, kinds[i], cipv(prev), cipv(rec))
        else:
            dt = min(elapsed, 1.0)
            p = anchor_state
            predicted = p["y"] + p["speed_mps"] * dt
            want = p["speed_mps"] + 0.05 * (ys[i] - predicted) / dt
            assert math.isclose(st["speed_mps"], want, rel_tol=1e-9, abs_tol=1e-9), (i, kinds[i], st, want)
            assert rec["last"] == stamp
        if n == 0 or elapsed >= 0.05:
            anchor_state = st
    assert first[-1]["state"][0]["speed_mps"] < -0.5

    # Both sites agree on a separately varied refit timestamp as well.
    base = [600.0, 600.1, 600.2]
    yy = [30.0, 29.8, 29.6]
    for delta in (0.0, -0.05, 0.02, 0.06, 0.1, 2.0):
        recs = _drive_supervisor(base, custom={"sim": base, "y": yy, "refit": {2}, "refit_sim": {2: 600.2 + delta}})
        assert len(recs) == 4
        normal, refit = recs[-2], recs[-1]
        if delta < 0.05:
            p, q = normal["state"][0], refit["state"][0]
            assert (q["vx"], q["speed_mps"]) == (p["vx"], p["speed_mps"]) and refit["last"] == normal["last"], (delta, recs)
            assert math.isclose(q["y"], p["y"] + 0.3 * (yy[2] - p["y"]), abs_tol=1e-9), (delta, recs)
        else:
            p = normal["state"][0]
            dt = min((600.2 + delta) - 600.2, 1.0)
            want = p["speed_mps"] + 0.05 * (yy[2] - (p["y"] + p["speed_mps"] * dt)) / dt
            assert math.isclose(refit["state"][0]["speed_mps"], want, abs_tol=1e-8), (delta, refit, want)

    # Jittery constant-speed sequence through both live sites.
    jt = 700.0
    js, jy = [jt], [60.0]
    for _ in range(24):
        jt += 0.1 * rng.uniform(0.7, 1.3)
        js.append(jt)
        jy.append(60.0 - 4.0 * (jt - 700.0))
    recs = _drive_supervisor(js, custom={"sim": js, "y": jy, "refit": set(range(0, len(js), 4))})
    final = recs[-1]
    assert len(final["state"]) == 1
    assert abs(final["state"][0]["speed_mps"] + 4.0) <= 0.4, final


def test_occ_tracker_backwards_sim_t_does_not_reverse_compensation() -> None:
    from python.perception.occ_outputs import OccTracker

    obj = {"x": 0.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}
    trk = OccTracker(min_frames=2)
    trk.update([dict(obj)], 1.8e9, ego_speed_mps=0.0, sim_t=10.0)
    trk.update([dict(obj, y=19.5)], 1.8e9 + 0.1, ego_speed_mps=0.0, sim_t=10.1)
    trk.update([], 1.8e9 + 0.2, ego_speed_mps=5.0, ego_yaw_rate=0.0, sim_t=10.0)
    ys = [h[2] for h in trk.tracks[0].hist]
    assert ys == [20.0, 19.5], trk.tracks[0].hist


def test_run_vision_falls_back_to_vehicle_sim_t_when_bundle_has_none() -> None:
    sims = [None, None, 800.0, None, None]
    vehicle = [700.0, 700.1, 701.0, None, 700.4]
    recs = _drive_supervisor(sims, custom={"sim": sims, "vehicle": vehicle, "y": [20.0, 19.8, 19.6, 19.4, 19.2]})
    assert [r["frame"] for r in recs] == list(range(5)), recs
    assert [r["last"] for r in recs] == [700.0, 700.1, 800.0, recs[3]["wall"], 700.4], recs
    assert [r["source"] for r in recs] == ["sim_t", "sim_t", "sim_t", "wall_t", "sim_t"], recs


def test_beamngpy_normal_grab_stamps_vehicle_sim_t() -> None:
    from types import SimpleNamespace
    from python.sensors.cameras import BeamNGPyBackend

    class Cam:
        def stream_raw(self) -> dict:
            img = np.zeros((16, 16, 3), dtype=np.uint8)
            img[0, 0, 0] = 40
            return {"colour": img.copy()}

    be = BeamNGPyBackend(
        long_side=64,
        config={"cameras": [], "hitch": {}, "origin_offset": [0.0, 0.0, 0.0]},
        tech_config={"wait_vehicle_s": 0, "launch": False, "host": "127.0.0.1", "port": 1},
    )
    be._ok = True
    be._sensors = {"main": Cam()}
    be._needed = frozenset({"main"})
    be._resolution = {"main": (16, 16)}
    be._live_narrow_hitch = False
    sess = SimpleNamespace(_last_vehicle_data={"sim_t": 321.5})
    be.session = sess
    for sim in (321.5, 321.6, None):
        sess._last_vehicle_data = {"sim_t": sim}
        bundle = be.grab()
        assert "main" in bundle.frames, bundle.note
        assert bundle.sim_t == sim, (sim, bundle.sim_t, bundle.note)


def test_iou_velocity_anchor_accumulates_partial_frames() -> None:
    from dataclasses import asdict
    from python.perception.track import IoUTracker

    def run(middle: list[float]) -> tuple[list[Any], list[float]]:
        trk = IoUTracker()
        trk.update([_r3_det(30.0, 0.0)], now=1800000000.0, sim_t=10.0)
        trk.update([_r3_det(29.8, 0.1)], now=1800000000.1, sim_t=10.1)  # A
        for stamp in middle:
            trk.update([_r3_det(29.7, 0.15)], now=1800000000.1, sim_t=stamp)
            assert trk._last_vel_t == 10.1, (stamp, trk._last_vel_t)
        tr = trk.tracks[0]
        _, y = trk._anchor_pos.get(tr.id, (tr.x, tr.y))
        v = tr.speed_mps
        trk.update([_r3_det(29.5, 0.2)], now=1800000000.2, sim_t=10.2)  # B
        elapsed = 10.2 - 10.1
        want = v + 0.05 * (29.5 - (y + v * elapsed)) / elapsed
        assert math.isclose(tr.speed_mps, want, rel_tol=0.0, abs_tol=1e-12), (tr, want)
        assert trk._last_vel_t == 10.2 and trk._last_t == 10.2
        return [asdict(x) for x in trk.tracks], [trk._last_vel_t]

    direct = run([])
    assert run([10.1]) == direct               # A, A, B == A, B, bit for bit
    assert run([10.11, 10.12, 10.14, 10.0, 10.14]) == direct

    # Clock-source switches re-anchor the velocity clock too.
    trk = IoUTracker()
    trk.update([_r3_det(30.0)], now=1800000000.0, sim_t=10.0)
    trk.update([_r3_det(29.8)], now=1800000000.2)
    assert trk._last_vel_t == 1800000000.2
    trk.update([_r3_det(29.6)], now=1800000000.3, sim_t=10.2)
    assert trk._last_vel_t == 10.2


def test_iou_fix_holds_without_velocity_caps() -> None:
    from unittest import mock
    from python.perception import track

    assert track.PHYSICAL_SPEED_CAP_MPS == 70.0
    assert track._cap_speed(100.0) <= 70.0 and track._cap_speed(-100.0) >= -70.0
    with mock.patch.object(track, "MAX_TRACK_SPEED_MPS", float("inf")):
        assert track._cap_speed(100.0) == 70.0
        assert track._cap_speed(-100.0) == -70.0
    with mock.patch.object(track, "_cap_speed", float):
        test_engage_refit_duplicate_sim_t_keeps_velocity_and_aeb_off()
        test_iou_jitter_and_fractional_frame_intervals_track_true_speed()
        test_duplicate_frames_equal_single_frames_and_match_main_aeb()
        test_iou_velocity_anchor_accumulates_partial_frames()

        # Extreme measurements: unbounded by the caps, but still limited by
        # MIN_VEL_DT and the association gate.
        trk = track.IoUTracker()
        trk.update([_r3_det(30.0)], now=10.0, sim_t=10.0)
        tr = trk.tracks[0]
        trk.update([_r3_det(26.01)], now=10.001, sim_t=10.001)
        assert tr.speed_mps == 0.0
        trk.update([_r3_det(26.01)], now=10.05, sim_t=10.05)
        assert -4.0 < tr.speed_mps < 0.0, tr


def test_iou_exact_minimum_dt_caps_and_held_staging() -> None:
    from python.perception import track

    for use_sim in (True, False):
        trk = track.IoUTracker()
        trk.update([_r3_det(30.0)], now=0.0, sim_t=0.0 if use_sim else None)
        tr = trk.tracks[0]
        trk.update([_r3_det(29.9)], now=track.MIN_VEL_DT, sim_t=track.MIN_VEL_DT if use_sim else None)
        assert trk._last_vel_t == track.MIN_VEL_DT and tr.hits == 2, (use_sim, tr)
        assert math.isclose(tr.speed_mps, -0.1, abs_tol=1e-12), tr

    for sign in (-1.0, 1.0):
        trk = track.IoUTracker()
        trk.update([], now=10.0, sim_t=10.0)
        tr = track.Track(id=1, cls="vehicle", x=0.0, y=30.0, yaw=0.0,
                         speed_mps=sign * 39.0, vx=sign * 39.0)
        trk.tracks.append(tr)
        px, py = sign * 39.0 * 0.05, 30.0 + sign * 39.0 * 0.05
        trk.update([_r3_det(py + sign * 3.0, px + sign * 2.0)], now=10.05, sim_t=10.05)
        assert tr.speed_mps == sign * 40.0 and tr.vx == sign * 40.0, tr

    # A held tick consumes its staged value; the next unstaged tick uses wall time.
    trk = track.IoUTracker()
    trk.stage_sim_t(10.0)
    trk.update([_r3_det(30.0)], now=1800000000.0)
    trk.stage_sim_t(10.0)
    trk.update([_r3_det(29.9)], now=1800000000.01)
    assert trk._last_t == 10.0
    trk.update([_r3_det(29.9)], now=1800000000.2)
    assert trk._last_t == 1800000000.2 and trk._last_clock_src == "wall_t"


def test_skipped_tick_closer_measurement_shortens_ttc_through_cipv() -> None:
    from unittest import mock
    from python.perception.cipv import select_cipv
    from python.perception.pipeline import ModularPerception

    for use_sim in (True, False):
        for mode in ("normal", "refit"):
            for delta in (0.0, -0.1, 0.02):
                class Det:
                    name = "stub_det"
                    y = 30.0
                    def detect(self, _bgr: Any) -> list[Any]:
                        return [_r3_det(self.y)]

                det = Det()
                perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
                perc.set_detector(det)
                img = np.zeros((32, 32, 3), np.uint8)
                code, env = _refit_env(perc, img)

                def run(stamp: float, refit: bool = False) -> Any:
                    sim = stamp if use_sim else None
                    wall = 1800000000.0 + (stamp - 10.0)
                    with mock.patch.object(time, "time", lambda: wall):
                        if refit:
                            env["tick_sim_t"] = sim
                            exec(code, env)
                            out = env["pout"]
                        else:
                            if sim is not None:
                                perc.tracker.stage_sim_t(sim)
                            out = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
                    tr = perc.tracker.tracks[0]
                    c = select_cipv(out.tracks, path_width=2.0, ego_speed_mps=10.0)
                    return dict(y=tr.y, v=tr.speed_mps, vx=tr.vx, ttc=c.ttc_lead,
                                aeb=c.aeb, plan=out.planner["aeb"])

                for i in range(4):
                    det.y = 12.0 - 0.5 * i
                    prev = run(10.0 + 0.1 * i)
                anchor = 10.3
                # Set up a closing lead near the warning threshold via public filter state.
                tr = perc.tracker.tracks[0]
                tr.y, tr.speed_mps = 8.0, -5.0
                prev = dict(y=tr.y, v=tr.speed_mps, vx=tr.vx, ttc=8.0 / 5.0, aeb="off", plan="off")
                for step in (1, 2, 3, 4, 5):
                    det.y = prev["y"] - (2.0 if step > 1 else 1.0)
                    cur = run(anchor + delta, refit=(mode == "refit"))
                    assert cur["y"] < prev["y"], (use_sim, mode, delta, prev, cur)
                    assert math.isclose(cur["y"], prev["y"] + 0.3 * (det.y - prev["y"]), abs_tol=1e-9), (prev, cur)
                    assert cur["v"] == prev["v"] and cur["vx"] == prev["vx"], (prev, cur)
                    assert prev["ttc"] is not None and cur["ttc"] is not None, (prev, cur)
                    assert cur["ttc"] <= prev["ttc"], (use_sim, mode, delta, prev, cur)
                    assert math.isclose(cur["ttc"], cur["y"] / -cur["v"], abs_tol=0.01), cur
                    prev = cur
                assert cur["aeb"] == "brake" and cur["plan"] == "brake", (use_sim, mode, delta, cur)


class _R3MainTracker:
    """Single-process reference for the wall-clock IoUTracker on main abd7543c."""

    def __init__(self) -> None:
        self.tracks: list[Any] = []
        self.last: float | None = None
        self.next_id = 1

    def stage_sim_t(self, _sim_t: float | None) -> None:
        pass  # main's tracker ignores sim_t

    def update(self, dets: list[Any], now: float) -> list[Any]:
        from types import SimpleNamespace

        dt = 0.1 if self.last is None else max(1e-3, float(now) - self.last)
        self.last = float(now)
        for tr in self.tracks:
            tr.x += tr.vx * dt
            tr.y += tr.speed_mps * dt
            tr.age += 1
            tr.misses += 1
        unmatched = list(range(len(dets)))
        for tr in self.tracks:
            best_i, best_d = None, 4.0
            for i in unmatched:
                d = dets[i]
                if d.cls != tr.cls:
                    continue
                dist = ((d.x - tr.x) ** 2 + (d.y - tr.y) ** 2) ** 0.5
                if dist < best_d:
                    best_d, best_i = dist, i
            if best_i is None:
                continue
            d = dets[best_i]
            unmatched.remove(best_i)
            rx, ry = d.x - tr.x, d.y - tr.y
            tr.x += 0.3 * rx
            tr.y += 0.3 * ry
            tr.vx = float(max(-40.0, min(40.0, tr.vx + 0.05 * rx / dt)))
            tr.speed_mps = float(max(-40.0, min(40.0, tr.speed_mps + 0.05 * ry / dt)))
            tr.yaw = d.yaw
            tr.conf = d.conf
            tr.hits += 1
            tr.misses = 0
        for i in unmatched:
            d = dets[i]
            self.tracks.append(SimpleNamespace(
                id=self.next_id, cls=d.cls, x=d.x, y=d.y, yaw=d.yaw, conf=d.conf,
                speed_mps=0.0, vx=0.0, yaw_rate=0.0, hits=1, misses=0, age=1))
            self.next_id += 1
        self.tracks = [tr for tr in self.tracks if tr.misses <= 5]
        return list(self.tracks)

    def as_dicts(self) -> list[dict[str, Any]]:
        keys = ("id", "x", "y", "yaw", "speed_mps", "yaw_rate", "hits", "misses", "age", "conf")
        out = []
        for tr in self.tracks:
            d = {k: getattr(tr, k) for k in keys}
            d["class"] = tr.cls
            out.append(d)
        return out



def _r3_pipeline_driver(use_sim: bool, main: bool = False) -> Any:
    """Drive the real perception pipeline, normal tick or engage-refit tick."""
    from unittest import mock
    from python.perception.cipv import select_cipv
    from python.perception.pipeline import ModularPerception

    class Det:
        name = "stub_det"
        y = 30.0

        def detect(self, _bgr: Any) -> list[Any]:
            return [_r3_det(self.y)]

    det = Det()
    perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
    perc.set_detector(det)
    if main:
        perc.tracker = _R3MainTracker()
    img = np.zeros((32, 32, 3), np.uint8)
    code, env = _refit_env(perc, img)

    def run(stamp: float, y: float, refit: bool = False) -> dict[str, Any]:
        det.y = y
        sim = stamp if use_sim else None
        wall = 1000.0 + (stamp - 10.0)
        with mock.patch.object(time, "time", lambda: wall):
            if refit:
                env["tick_sim_t"] = sim
                exec(code, env)
                out = env["pout"]
            else:
                if sim is not None:
                    perc.tracker.stage_sim_t(sim)
                out = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        c = select_cipv(out.tracks, path_width=2.0, ego_speed_mps=10.0)
        return dict(tracks=out.tracks, lead=c.track, ttc=c.ttc_lead, aeb=c.aeb,
                    plan=out.planner["aeb"], plan_ttc=out.planner["ttc_lead"])

    return perc, run


def _r3_reset_driver(perc: Any, main: bool = False) -> None:
    from python.perception.track import IoUTracker
    perc.tracker = _R3MainTracker() if main else IoUTracker()


def test_skipped_tick_zero_or_opening_velocity_ttc_is_valid_through_cipv() -> None:
    def normalized(value: Any, row: Any) -> float:
        # CIPV and the planner encode "no collision" as None; treat it as +inf.
        ttc = math.inf if value is None else float(value)
        assert not math.isnan(ttc) and ttc >= 0.0, row
        return ttc

    for use_sim in (True, False):
        perc, run = _r3_pipeline_driver(use_sim)
        for refit in (False, True):
            for velocity in (0.0, -0.0, -0.04, 0.001, 2.0, 15.0, -0.051):
                for delta in (0.0, -0.1, 0.02):
                    _r3_reset_driver(perc)
                    run(10.0, 12.0)
                    run(10.1, 12.0)
                    tr = perc.tracker.tracks[0]
                    tr.speed_mps = velocity
                    for change in (-2.0, 2.0, 0.0, -20.0):
                        row = run(10.1 + delta, tr.y + change, refit=refit)
                        assert math.isfinite(tr.speed_mps) and tr.speed_mps == velocity, (velocity, row)
                        assert all(math.isfinite(x["x"]) and math.isfinite(x["y"]) for x in row["tracks"]), row
                        if change != -20.0:
                            assert row["lead"] is not None, row
                        ttc = normalized(row["ttc"], row)
                        normalized(row["plan_ttc"], row)
                        if row["lead"] is not None:
                            if velocity >= -0.05:
                                assert ttc == math.inf, row
                                assert row["aeb"] == "off", row
                            else:
                                assert math.isfinite(ttc) and ttc > 0.0, row


def test_skipped_tick_larger_range_aeb_not_below_main_through_cipv() -> None:
    import random

    rank = {"off": 0, "warn": 1, "brake": 2}
    rng = random.Random(44922)
    seen: set[Any] = set()
    cases = [
        (12.0, -10.0), (20.0, -9.0), (30.0, -8.0), (16.0, -30.0),
        (12.0, 0.0), (12.0, 5.0), (14.0, -12.0), (20.0, -15.0),
    ]
    idx = 0
    drivers = {u: (*_r3_pipeline_driver(u), *_r3_pipeline_driver(u, main=True)) for u in (True, False)}
    for start, velocity in cases:
        for use_sim in (True, False):
            for refit in (False, True):
                delta = (0.0, -0.1, 0.01, 0.02)[idx % 4]
                idx += 1
                current, run, reference, run_main = drivers[use_sim]
                _r3_reset_driver(current)
                _r3_reset_driver(reference, main=True)
                run(10.0, start)
                run_main(10.0, start)
                for perc in (current, reference):
                    perc.tracker.tracks[0].speed_mps = velocity
                y = start
                for step in (1, 2):
                    y = start + velocity * 0.1 * step
                    run(10.0 + 0.1 * step, y)
                    run_main(10.0 + 0.1 * step, y)
                held = current.tracker.tracks[0].speed_mps
                assert math.isclose(held, reference.tracker.tracks[0].speed_mps, abs_tol=1e-9)
                for k in range(2):
                    previous = max(y, current.tracker.tracks[0].y, reference.tracker.tracks[0].y)
                    y = previous + rng.uniform(0.1, 1.5)
                    a = run(10.2 + delta, y, refit=refit)
                    b = run_main(10.2 + delta, y, refit=refit)
                    ctx = (start, velocity, use_sim, refit, delta, k, y, a, b)
                    assert len(a["tracks"]) == 1 and len(b["tracks"]) == 1, ctx
                    assert a["tracks"][0]["speed_mps"] == held, ctx
                    assert rank[a["aeb"]] >= rank[b["aeb"]], ctx
                    assert rank[a["plan"]] >= rank[b["plan"]], ctx
                    seen.add(a["aeb"])
                a = run(10.3, y + velocity * 0.1)
                b = run_main(10.3, y + velocity * 0.1)
                ctx = (start, velocity, use_sim, refit, delta, "next", a, b)
                assert rank[a["aeb"]] >= rank[b["aeb"]], ctx
                assert rank[a["plan"]] >= rank[b["plan"]], ctx
    assert {"brake", "warn", "off"} <= seen, seen



ALL_TESTS = [
    test_skipped_tick_zero_or_opening_velocity_ttc_is_valid_through_cipv,
    test_skipped_tick_larger_range_aeb_not_below_main_through_cipv,
    test_skipped_tick_closer_measurement_shortens_ttc_through_cipv,
    test_iou_exact_minimum_dt_caps_and_held_staging,
    test_iou_velocity_anchor_accumulates_partial_frames,
    test_iou_fix_holds_without_velocity_caps,
    test_engage_refit_duplicate_sim_t_keeps_velocity_and_aeb_off,
    test_iou_duplicate_held_and_backwards_frames_hold_velocity_refresh_position,
    test_duplicate_frames_equal_single_frames_and_match_main_aeb,
    test_iou_dt_is_actual_and_bounded,
    test_iou_jitter_and_fractional_frame_intervals_track_true_speed,
    test_live_and_refit_ticks_property_no_new_time_and_determinism,
    test_occ_tracker_backwards_sim_t_does_not_reverse_compensation,
    test_run_vision_falls_back_to_vehicle_sim_t_when_bundle_has_none,
    test_beamngpy_normal_grab_stamps_vehicle_sim_t,
    test_iou_tracker_reanchors_on_clock_source_switch,
    test_iou_tracker_frame_without_sim_t_never_reuses_staged_value,
    test_tech_yaw_rate_reanchors_on_clock_source_switch,
    test_ego_motion_reanchors_on_clock_source_switch,
    test_occ_tracker_reanchors_on_clock_source_switch,
    test_occ_runtime_reanchors_on_clock_source_switch,
    test_constant_clock_sources_keep_measured_dt,
    test_live_path_end_to_end_sim_t_propagation,
    test_occ_runtime_step_with_sim_t_and_mutants,
    test_sim_t_edge_cases_and_survivor_coverage,
    test_frame_slot_sim_t_helpers_and_bundle_propagation,
    test_wall_clock_jitter_vs_sim_t_vo_wheelspeed_error,
    test_perception_occ_ego_and_tracker_use_sim_t_with_wall_fallback,
    test_rv_world_memory_bev_memory_and_clip_bundle_use_sim_t,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
