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
  (occ_ego.EgoMotion, occ_outputs.OccTracker, occ_out.OccOut); track.IoUTracker is excluded and stays on wall clock.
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

    # Named exclusion: the live IoUTracker stays on the wall clock passed by pipeline.py:174.
    iou = IoUTracker()
    iou.update([Detection(cls="car", x=0.0, y=20.0, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))], now=100.0)
    tracks = iou.update([Detection(cls="car", x=0.0, y=19.0, yaw=0.0, conf=0.9, xyxy=(0.0, 0.0, 10.0, 10.0))], now=100.3)
    assert iou._last_t == 100.3
    # Innovation ry = -1.0, BETA=0.05, dt_wall=0.3 -> speed_mps = 0.05 * (-1.0) / 0.3
    assert math.isclose(tracks[0].speed_mps, 0.05 * (-1.0) / 0.3, abs_tol=1e-6)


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




import functools as _functools


@_functools.lru_cache(maxsize=4)
def _parsed_run_vision(text: str) -> Any:
    import ast
    return ast.parse(text)


@_functools.lru_cache(maxsize=1)
def _d_refit_code() -> Any:
    import ast
    tree = _parsed_run_vision((ROOT / "python" / "run_vision.py").read_text(encoding="utf-8"))
    branches = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(ast.parse("engaged and not prev_engaged", mode="eval").body)
        and any(isinstance(x, ast.Call) and ast.unparse(x.func) == "perc.tick" for x in ast.walk(n))
    ]
    assert len(branches) == 1, len(branches)
    return compile(ast.fix_missing_locations(ast.Module(body=branches, type_ignores=[])), str(ROOT / "python" / "run_vision.py"), "exec")


def _refit_env(perc: Any, img: Any) -> tuple[Any, dict[str, Any]]:
    """Compile the actual engage-rising-edge refit branch; no actuator is engaged."""
    import ast
    from types import SimpleNamespace
    import python.run_vision as rv

    code = _d_refit_code()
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
                rec["source"] = "wall_t"
                rec["planner"] = {k: result.planner.get(k) for k in ("aeb", "ttc", "ttc_lead") if k in result.planner}
                from python.perception.cipv import select_cipv
                _c = select_cipv(result.tracks, path_width=2.0, ego_speed_mps=10.0)
                rec["cipv"] = (_c.ttc_lead, _c.aeb, None if _c.track is None else _c.track["id"])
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
        expected = r["wall"]
        assert math.isclose(r["last"], expected, abs_tol=1e-6), (
            "run_vision.main tracker clock", i, r["last"], "expected", expected, "wall sentinel", r["wall"])
        assert all(math.isfinite(tr["y"]) and math.isfinite(tr["speed_mps"]) for tr in r["tracks"]), ("tracker not finite", i, r)
    assert [tr["id"] for tr in records[-1]["tracks"]] == [1], records[-1]
    assert math.isclose(records[1]["tracks"][0]["speed_mps"], 0.05 * -0.2 / 500.0, rel_tol=1e-5), records[1]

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
        expected = wall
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

    # 4. Named exclusion: live ModularPerception.tick (pinned pipeline.py:174) feeds the
    #    IoUTracker wall-clock time.time(), regardless of the frame's sim_t.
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
    from unittest import mock
    walls = [1800000100.0, 1800000100.5]
    out = None
    for wall, held in zip(walls, (h0, h1)):
        sim = bundle_sim_t(held.payload)
        assert sim is not None and sim != wall
        with mock.patch.object(_time, "time", lambda wall=wall: wall):
            out = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        assert perc.tracker._last_t == wall, (perc.tracker._last_t, wall, sim)
    assert out is not None and len(out.tracks) == 1
    # Innovation ry = -1.0, BETA=0.05, dt_wall=0.5
    assert math.isclose(out.tracks[0]["speed_mps"], -0.1, abs_tol=1e-6), out.tracks[0]

    # 5. Execute the real run_vision.py caller: both perc.tick sites use wall clock.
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
    # A backward clock re-anchors on the first backward frame (R4.2).
    ego_dup = EgoMotion(grid=G)
    ego_dup.update(k0, c0, 100.0, sim_t=10.0)
    est_dup = ego_dup.update(k1, c1, 100.1, sim_t=10.0)
    assert est_dup.ok is False
    est_dec = ego_dup.update(k1, c1, 100.2, sim_t=9.5)
    assert est_dec.ok is False
    assert ego_dup._prev is not None and ego_dup._prev[2] == 9.5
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

    for use_sim in (False, True):
        base = 1800000000.0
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
        wall = 1800000000.0 + 0.1 * i
        with mock.patch.object(time, "time", lambda wall=wall: wall):
            pout = perc.tick(img, ego_speed_mps=10.0, dt_s=0.1)
        record(f"frame {i}", pout)
        if i == 4:
            env["tick_sim_t"] = 500.0 + 0.1 * i if mode == "sim" else None
            with mock.patch.object(time, "time", lambda wall=wall: wall + 0.01):
                exec(code, env)
            record("engage-refit", env["pout"])
    return rows


def test_engage_refit_repro_aeb_off() -> None:
    """Engage-refit repro on the excluded wall-clock tracker: no false brake."""
    for mode in ("sim", "wall"):
        rows = _r3_engage(mode)
        refit = next(row for row in rows if row["label"] == "engage-refit")
        frame5 = rows[-1]
        for row in (refit, frame5):
            assert row["aeb"] == "off" and row["plan_aeb"] == "off", (mode, rows)
            assert row["ttc"] is not None and math.isfinite(row["ttc"]) and row["ttc"] >= 2.5, (mode, rows)
        assert math.isclose(refit["speed"], -3.179, abs_tol=0.002), (mode, rows)


def test_occ_tracker_backwards_sim_t_does_not_reverse_compensation() -> None:
    from python.perception.occ_outputs import OccTracker

    obj = {"x": 0.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}
    trk = OccTracker(min_frames=2)
    trk.update([dict(obj)], 1.8e9, ego_speed_mps=0.0, sim_t=10.0)
    trk.update([dict(obj, y=19.5)], 1.8e9 + 0.1, ego_speed_mps=0.0, sim_t=10.1)
    trk.update([], 1.8e9 + 0.2, ego_speed_mps=5.0, ego_yaw_rate=0.0, sim_t=10.0)
    ys = [h[2] for h in trk.tracks[0].hist]
    assert ys == [20.0, 19.5], trk.tracks[0].hist
    assert trk._t == 10.0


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



def _d_bits(value: Any) -> Any:
    """Byte-exact representation, including NaN payloads and signed zero."""
    import struct
    if isinstance(value, (float, np.floating)):
        return ("float", struct.pack("<d", float(value)))
    if isinstance(value, dict):
        return tuple((k, _d_bits(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_d_bits(v) for v in value)
    return value


def test_live_tracker_excluded_while_other_consumers_use_sim_t() -> None:
    """Named R2 exclusion: live IoUTracker uses wall clock; every other timed consumer uses sim_t."""
    import ast
    from python.perception.occ_ego import EgoMotion, runtime_frame
    from python.perception.occ_out import OccRuntime
    from python.perception.occ_outputs import OccTracker, occ_outputs
    from python.perception.track import IoUTracker
    from python.viz.clip_render import timestamps_of
    from python.viz.rv_clip_bundle import resolve_bundle_row_t

    sims = [700.0, 700.1, 700.2, 700.3]
    ys = [30.0, 29.7, 29.4, 29.1]
    recs = _drive_supervisor(sims, custom={"sim": sims, "y": ys, "vehicle": [900.0, 900.1, 900.2, 900.3],
                                           "refit": {2}, "wall_step": 0.25})
    assert len(recs) == 5, recs
    for i, rec in enumerate(recs):
        wall = 1800000100.0 + 0.25 * i
        assert rec["wall"] == wall and rec["last"] == wall and rec["after"] == wall, (i, rec)
    iou = IoUTracker()
    for i, rec in enumerate(recs):
        y = ys[rec["frame"]]
        iou.update([_r3_det(y)], now=1800000100.0 + 0.25 * i)
        assert _d_bits([t["speed_mps"] for t in iou.as_dicts()]) == _d_bits([t["speed_mps"] for t in rec["state"]]), (i, rec)

    line = (ROOT / "python" / "perception" / "pipeline.py").read_text(encoding="utf-8").splitlines()[173]
    assert line.strip() == "tracks = self.tracker.update(moving, time.time())", line
    rv_tree = ast.parse((ROOT / "python" / "run_vision.py").read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "stage_sim_t" or
                   isinstance(n, ast.Constant) and n.value == "stage_sim_t" for n in ast.walk(rv_tree))
    assert not hasattr(IoUTracker, "stage_sim_t")

    net, imgs = _r21_occ_net(4)
    ego = EgoMotion(grid=net.grid)
    rt = OccRuntime(_copy_net(net), memory=True)
    occ = OccTracker()
    direct = OccTracker()
    for i in range(3):
        wall = 1800000100.0 + 0.3 * i
        sim = sims[i]
        pred = net._preds[i]
        est = ego.update(pred.keys, pred.cls, wall, sim_t=sim)
        assert ego._prev is not None and ego._prev[2] == sim and ego._prev_clock_src == "sim_t"
        msg = rt.step(imgs, wall, sim_t=sim)
        assert math.isclose(msg["t"], sim, abs_tol=1e-6), msg["t"]
        assert rt.tracker._t == sim
        direct.update([{"x": 3.0, "y": 20.0, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}], wall, sim_t=sim)
        assert direct._t == sim
        occ_outputs(pred, occ, wall, grid=net.grid, sim_t=sim)
        assert occ._t == sim
        runtime_frame(pred, occ, EgoMotion(grid=net.grid), wall, sim_t=sim)
        assert occ._t == sim
        if i:
            assert est.ok and abs(est.speed_mps - 12.0) < 2.0, est
            assert math.isclose(msg["ego"]["dt_s"], 0.1, abs_tol=1e-5), msg["ego"]
        row = {"t": wall, "ego": {"sim_t": sim}}
        assert resolve_bundle_row_t(row) == sim
        assert timestamps_of([row]) == [sim]

    # The remaining retained tests cover producer, TechSession and RV memory clocks.
    test_frame_slot_sim_t_helpers_and_bundle_propagation()
    test_rv_world_memory_bev_memory_and_clip_bundle_use_sim_t()
    test_tech_yaw_rate_reanchors_on_clock_source_switch()


@_functools.lru_cache(maxsize=1)
def _d_normal_code() -> Any:
    import ast
    tree = _parsed_run_vision((ROOT / "python" / "run_vision.py").read_text(encoding="utf-8"))
    blocks = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        first = next((i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                      and any(isinstance(x, ast.Name) and x.id == "rig_view" for x in n.targets)), None)
        last = next((i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                     and any(isinstance(x, ast.Name) and x.id == "pout" for x in n.targets)
                     and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "perc.tick"), None)
        if first is not None and last is not None and first < last:
            blocks.append(body[first:last + 1])
    assert len(blocks) == 1, len(blocks)
    return compile(ast.fix_missing_locations(ast.Module(body=blocks[0], type_ignores=[])),
                     str(ROOT / "python" / "run_vision.py"), "exec")


def _d_live_driver(sims: list[Any], ys: list[float], *, vehicle: bool = False) -> list[Any]:
    """Execute run_vision's actual normal tick block and engage-refit branch for many frames."""
    from dataclasses import asdict
    from types import SimpleNamespace
    from unittest import mock
    import python.run_vision as rv
    import python.perception.track as track_module
    from python.perception.cipv import select_cipv
    from python.perception.pipeline import ModularPerception
    from python.sensors.cameras import StubBackend
    from python.sensors.tech import VehicleData

    normal = _d_normal_code()

    cur: dict[str, Any] = {"y": ys[0], "wall": 1800000100.0, "sim": None}

    class Det:
        name = "stub_det"
        def detect(self, _bgr: Any) -> list[Any]:
            return [_r3_det(cur["y"])]

    perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
    perc.set_detector(Det())
    img = np.zeros((32, 32, 3), np.uint8)
    backend = StubBackend(sim_clock=lambda: cur["sim"])
    refit, env = _refit_env(perc, img)
    env.update({
        "args": SimpleNamespace(canonical_warp=False),
        "stitch_frames": lambda *_a, **_k: SimpleNamespace(bgr=None),
        "bundle_tick_frames": lambda _b: None,
    })
    out = []

    def frame(i: int, sim: Any, is_refit: bool) -> None:
        cur["y"] = ys[i]
        cur["sim"] = None if vehicle else sim
        bundle = backend.grab()
        # Preserve raw adversarial values as well: the live tracker must ignore them either way.
        if not vehicle:
            bundle.sim_t = sim
        vdata = VehicleData(sim_t=sim)
        env.update({"bundle": bundle, "vdata": vdata, "tick_sim_t": sim})
        wall = cur["wall"]
        # Expose the incoming frame clock to the tracker-dt mutation audit only;
        # production IoUTracker never reads these attributes.
        track_module._D_FRAME_SIM_T = sim  # type: ignore[attr-defined]
        try:
            with mock.patch.object(time, "time", lambda: wall):
                exec(refit if is_refit else normal, env)
        finally:
            delattr(track_module, "_D_FRAME_SIM_T")
        pout = env["pout"]
        c = select_cipv(pout.tracks, path_width=2.0, ego_speed_mps=10.0)
        out.append(_d_bits({
            "last": perc.tracker._last_t,
            "state": [asdict(t) for t in perc.tracker.tracks],
            "tracks": [dict(t) for t in pout.tracks],
            "cipv": (c.ttc_lead, c.aeb, None if c.track is None else c.track["id"]),
            "planner": {k: pout.planner.get(k) for k in ("aeb", "ttc", "ttc_lead") if k in pout.planner},
        }))
        assert perc.tracker._last_t == wall, (i, sim, perc.tracker._last_t, wall)
        cur["wall"] += 0.1

    for i, sim in enumerate(sims):
        frame(i, sim, False)
        if i == len(sims) - 2:
            frame(i, sim, True)
    return out


def test_sim_t_fuzz_does_not_change_live_tracker_or_aeb() -> None:
    """e2: fixed wall-clock sequence; arbitrary sim_t must not affect tracker, CIPV or planner AEB."""
    import random
    rng = random.Random(449)

    scenarios = [
        [30.0, 29.8, 29.6, 29.4, 29.2, 29.0],
        [12.0 - 0.8 * i for i in range(10)],
    ]
    cases: list[list[Any]] = [
        [500.0, 500.0, 12000.0, -0.5, float("nan"), 4294967295.0, 0.0, 0.1, 0.1, -2.0],
        [4294967295.9, 4294967296.0, 0.0, 0.0, -1.0, float("nan"), float("inf"), None, 3.0, 3.0],
    ]
    for _ in range(10):
        vals: list[Any] = [rng.uniform(1.0, 100.0)]
        for _k in range(9):
            kind = rng.randrange(7)
            prev = vals[-1] if isinstance(vals[-1], float) and math.isfinite(vals[-1]) else 10.0
            if kind == 0:
                val = prev
            elif kind == 1:
                val = prev + rng.uniform(10.0, 100000.0)
            elif kind == 2:
                val = -rng.uniform(0.001, 1000.0)
            elif kind == 3:
                val = float("nan")
            elif kind == 4:
                val = 0.0 if prev >= 2.0 ** 32 - 1.0 else float(2 ** 32 - 1)
            elif kind == 5:
                val = prev % 1.0
            else:
                val = prev + rng.uniform(0.001, 0.2)
            vals.append(val)
        cases.append(vals)

    seen: set[Any] = set()
    for n, ys in enumerate(scenarios):
        base = _d_live_driver([None] * len(ys), ys)
        for row in base:
            fields = dict(row)
            # _d_bits stores dictionaries as sorted key/value tuples.
            seen.add(fields["cipv"][1])
        for k, case in enumerate(cases):
            sims = case[:len(ys)]
            got = _d_live_driver(sims, ys, vehicle=(k % 5 == 4))
            assert got == base, ("sim_t changed live tracker or AEB", n, sims)
    assert "brake" in seen and "off" in seen, seen

    # Full run_vision.main loop, including refit, for a representative adversarial sequence.
    ys = scenarios[0]
    results = []
    for sims in ([None] * len(ys), cases[0][:len(ys)]):
        recs = _drive_supervisor(sims, custom={"sim": sims, "y": ys, "wall_step": 0.125, "refit": {3}})
        assert len(recs) == len(ys) + 1, recs
        for i, rec in enumerate(recs):
            assert rec["last"] == 1800000100.0 + 0.125 * i, (i, rec, sims)
        results.append(_d_bits([{k: rec[k] for k in ("frame", "last", "wall", "after", "tracks", "state", "site",
                                                    "planner", "cipv")} for rec in recs]))
    assert results[0] == results[1], "full supervisor: sim_t changed live tracker or AEB"


def test_ego_motion_breaker_i2_i6_clock_fuzz() -> None:
    """e3: ego-motion consumers reject sub-floor dt, never mix clocks, and stay finite under fuzz."""
    import random
    from unittest import mock
    from python.perception.occ_ego import EgoMotion, MIN_EGO_DT, runtime_frame
    from python.perception.occ_out import OccRuntime
    from python.perception.occ_outputs import OccTracker
    from python.sensors.tech import TechSession

    assert MIN_EGO_DT == 0.001
    net, imgs = _r21_occ_net(2)
    preds = list(net._preds)

    def finite(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                finite(v, where + "." + str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                finite(v, where)
        elif isinstance(value, np.ndarray):
            assert np.all(np.isfinite(value)), where
        elif isinstance(value, (float, np.floating)):
            assert math.isfinite(float(value)), (where, value)

    def run(seq: list[tuple[float, Any]], *, runtime: bool, shift: float = 0.0) -> list[Any]:
        ego = EgoMotion(grid=net.grid)
        occ = OccTracker(min_frames=2)
        n2, _ = _r21_occ_net(0) if runtime else (None, None)
        rt = None
        index = [0]
        if runtime:
            n2.predict = lambda *_a, **_k: preds[index[0] % 2]
            rt = OccRuntime(n2, memory=True)
            original_memory = rt.memory.step

            def memory_step(*args: Any, **kw: Any) -> Any:
                d = kw["dt"]
                if d is not None:
                    assert math.isfinite(d) and (d == 0.0 or d >= MIN_EGO_DT), ("memory dt", d)
                return original_memory(*args, **kw)

            rt.memory.step = memory_step

        original_comp = OccTracker._compensate
        trackers = [occ] if rt is None else [occ, rt.tracker]

        def compensate(self: Any, dt: float, speed: float, yaw: float) -> Any:
            assert math.isfinite(dt) and (dt == 0.0 or dt >= MIN_EGO_DT), ("compensation dt", dt)
            return original_comp(self, dt, speed, yaw)

        out: list[Any] = []
        previous: tuple[float, str] | None = None
        with mock.patch.object(OccTracker, "_compensate", compensate):
            for i, (wall, sim) in enumerate(seq):
                index[0] = i
                valid_sim = isinstance(sim, (int, float)) and not isinstance(sim, bool) and math.isfinite(float(sim))
                # Change wall time only on sim-clock frames: those consumers must ignore it.
                wall_now = wall + shift if valid_sim else wall
                clock = float(sim) if valid_sim else wall_now
                src = "sim_t" if valid_sim else "wall_t"
                pred = preds[i % 2]
                frame = runtime_frame(pred, occ, ego, wall_now, sim_t=sim)
                est = ego._last
                row: dict[str, Any] = {
                    "ego": (est.speed_mps, est.yaw_rate, est.ok),
                    "occ": frame["objects"],
                }
                accepted = previous is None
                if previous is not None:
                    switched = previous[1] != src
                    delta = 0.1 if switched else clock - previous[0]
                    usable = math.isfinite(delta) and delta >= MIN_EGO_DT
                    accepted = usable or (math.isfinite(delta) and delta < 0.0)
                    if not usable:
                        assert est.ok is False, ("sub-floor or invalid dt produced ego motion", i, seq[i], est)
                anchor = (clock, src) if accepted else previous
                assert anchor is not None
                assert ego._prev is not None and ego._prev[2] == anchor[0] and ego._prev_clock_src == anchor[1]
                if rt is not None:
                    msg = rt.step(imgs, wall_now, sim_t=sim)
                    d = msg["ego"]["dt_s"]
                    if previous is None:
                        assert d is None
                    else:
                        want = delta if usable else 0.0
                        assert d is not None and math.isclose(d, round(want, 6), rel_tol=0.0, abs_tol=1e-6), (i, d, want, seq[i])
                    row["runtime"] = msg["ego"]
                    row["runtime_objects"] = msg["objects"]
                    row["runtime_ego_motion"] = (rt.ego._last.speed_mps, rt.ego._last.yaw_rate, rt.ego._last.ok)
                for tracker in trackers:
                    for tr in tracker.tracks:
                        finite(tr.hist, "history")
                finite(row, "frame %d" % i)
                out.append(row)
                previous = anchor
        return out

    base = 1800000100.0
    fixed: list[Any] = [
        10.0, 10.5, 10.5, 10.500001, 10.5009, 10.5009 + 0.001,
        10.6, 10.7, 0.0, -1.0, float("nan"), 0.1,
        float("inf"), 4294967295.0, 4294967296.0, 0.0,
        -1e308, 1e308, 5e-324, 10.0, 10.1, None, None, 20.0, 20.1,
    ]
    fixed_seq: list[tuple[float, Any]] = [(base + 0.1 * i, v) for i, v in enumerate(fixed)]
    rng = random.Random(450)
    fuzz: list[tuple[float, Any]] = []
    simt = 30.0
    for i in range(60):
        kind = rng.randrange(12)
        if kind <= 4:
            simt += rng.choice([0.05, 0.1, 0.2])
            v: Any = simt
        elif kind == 5:
            v = None
        elif kind == 6:
            v = simt
        elif kind == 7:
            v = simt + rng.choice([1e-9, 1e-6, 0.0005])
        elif kind == 8:
            v = rng.choice([float("nan"), float("inf"), -float("inf")])
        elif kind == 9:
            simt = -rng.uniform(0.1, 10.0)
            v = simt
        elif kind == 10:
            simt = 0.0 if simt >= 4294967295.0 else 4294967295.0
            v = simt
        else:
            v = rng.choice([-1e308, 1e308, 4294967296.0])
        fuzz.append((base + 0.1 * i, v))

    result = run(fixed_seq, runtime=True)
    # 1.2 m across a 0.5 s timestamp jump previously reported 2.4 m/s as valid.
    # Intervals above OCC_MAX_FORWARD_DT_S now give no confident speed.
    assert result[1]["ego"][2] is False and result[1]["runtime"]["ok"] is False, result[1]
    run(fuzz, runtime=False)
    run(fuzz[:30], runtime=True)
    # Metamorphic check: wall offsets on sim frames do not affect sim-clock consumers.
    sim_only = [(w, v if isinstance(v, float) and math.isfinite(v) else 30.0 + i * 0.1)
                for i, (w, v) in enumerate(fuzz[:30])]
    assert _d_bits(run(sim_only, runtime=True)) == _d_bits(run(sim_only, runtime=True, shift=10000.0))

    # Exact floor and exact boundary around it.
    for delta, want_ok in ((0.0, False), (0.000999, False), (0.001, True), (0.001001, True), (-0.001, False)):
        ego = EgoMotion(grid=net.grid)
        ego.update(preds[0].keys, preds[0].cls, base, sim_t=0.0)
        stationary = ego.update(preds[0].keys, preds[0].cls, base + 0.1, sim_t=delta)
        assert stationary.ok is want_ok, (delta, stationary)

    # TechSession yaw rate: sub-floor, repeated and backward deltas produce no new yaw rate.
    sess = TechSession(config={})
    sess.vehicle = type("V", (), {"vid": "ego0", "model": "etk800"})()
    cur: dict[str, Any] = {}
    sess._poll_sensors = lambda _v: {"state": cur["st"]}  # type: ignore[assignment]
    sess._state = lambda _v, st: st["state"]  # type: ignore[assignment]
    sess._fill_nav = lambda _d: None  # type: ignore[assignment]
    sess._soft_esc_hold = lambda _v: False  # type: ignore[assignment]
    sess._sensors_poll_ok = True
    previous_tech: tuple[float, str] | None = None
    with mock.patch.object(time, "time", lambda: cur["wall"]):
        for i, (wall, sim) in enumerate(fixed_seq + fuzz):
            ang = 0.01 * (i % 10)
            cur["wall"] = wall
            cur["st"] = {"pos": [0.0, 0.0, 0.0], "dir": [-math.sin(ang), math.cos(ang), 0.0],
                         "up": [0.0, 0.0, 1.0], "vel": [0.0, 10.0, 0.0]}
            if sim is not None:
                cur["st"]["time"] = sim
            data = sess.poll()
            valid = isinstance(sim, (int, float)) and math.isfinite(float(sim))
            clock = float(sim) if valid else wall
            src = "sim_t" if valid else "wall_t"
            if previous_tech is not None:
                delta = 0.1 if previous_tech[1] != src else clock - previous_tech[0]
                if not (0.001 < delta < 1.0):
                    assert data.yaw_rate is None, (i, delta, data.yaw_rate)
                else:
                    assert data.yaw_rate is not None and math.isfinite(data.yaw_rate), (i, delta, data.yaw_rate)
            previous_tech = (clock, src)


def test_ego_motion_output_limits_and_occupancy_clock_resets() -> None:
    from unittest import mock
    import python.perception.occ_ego as occ_ego
    from python.perception.occ_outputs import OccTracker

    keys = np.zeros(0, np.int64)
    cls = np.zeros(0, np.uint8)

    def estimate(speed: float, yaw: float) -> Any:
        ego = occ_ego.EgoMotion()
        ego.update(keys, cls, 100.0, sim_t=0.0)
        # Use a normal 0.25 s interval so the speed and yaw limits themselves are tested.
        with mock.patch.object(occ_ego, "occ_odometry", lambda *_a, **_k: (speed * 0.25, yaw * 0.25, 1.0)):
            return ego.update(keys, cls, 100.25, sim_t=0.25)

    for speed, yaw in ((0.0, 0.0), (-20.0, 0.0), (100.0, 0.0), (0.0, -5.0), (0.0, 5.0)):
        est = estimate(speed, yaw)
        assert est.ok and est.speed_mps == speed and est.yaw_rate == yaw, (speed, yaw, est)
    for speed, yaw in ((-20.01, 0.0), (100.01, 0.0), (0.0, -5.01), (0.0, 5.01),
                       (float("nan"), 0.0), (0.0, float("nan")), (float("inf"), 0.0), (0.0, -float("inf"))):
        est = estimate(speed, yaw)
        assert not est.ok and est.speed_mps == 0.0 and est.yaw_rate == 0.0, (speed, yaw, est)

    def obj(y: float) -> dict[str, Any]:
        return {"x": 0.0, "y": y, "length": 4.0, "width": 1.8, "height": 1.4, "yaw": 0.0}

    def make() -> Any:
        trk = OccTracker(min_frames=2)
        trk.update([obj(20.0)], 1800000000.0, sim_t=10.0)
        trk.update([obj(19.5)], 1800000000.1, sim_t=10.25)
        return trk

    # Forward time shorter than 1 ms retains the last accepted tracker state.
    for short_t in (10.25, 10.2505):
        trk = make()
        trk.update([obj(19.4)], 1800000000.2, ego_speed_mps=5.0, sim_t=short_t)
        assert trk.tracks[0].hist == [(10.0, 0.0, 20.0), (10.25, 0.0, 19.5)], trk.tracks[0].hist
        assert trk._t == 10.25

    # Backwards clock: clear old tracks and start a new timeline.
    trk = make()
    trk.update([obj(19.2)], 1800000000.2, ego_speed_mps=5.0, sim_t=2.0)
    assert trk.tracks[0].hist == [(2.0, 0.0, 19.2)], trk.tracks[0].hist
    assert trk._t == 2.0

    # Unrepresentable forward gap discards old history and does not compensate.
    trk = make()
    trk.update([obj(19.4)], 1800000000.2, ego_speed_mps=5.0, sim_t=1e308)
    assert trk.tracks[0].hist == [(1e308, 0.0, 19.4)], trk.tracks[0].hist

    # Switching clocks preserves relative ages; unrepresentable histories keep the last position.
    trk = make()
    trk.update([obj(19.5)], 1800000000.2, sim_t=None)
    assert [round(1800000000.2 - h[0], 5) for h in trk.tracks[0].hist] == [0.35, 0.1, 0.0], trk.tracks[0].hist
    for first in (1e308, -1e308):
        trk = OccTracker(min_frames=2)
        trk.update([obj(20.0)], 1800000000.0, sim_t=first)
        out = trk.update([obj(19.5)], 1800000000.1, sim_t=None)
        assert len(out) == 1
        for tr in trk.tracks:
            assert all(math.isfinite(v) for h in tr.hist for v in h), tr.hist
        for row in out:
            assert all(math.isfinite(row[k]) for k in ("vx", "vy") if k in row), row

    trk = make()
    out = trk.report()[0]
    assert math.isclose(out["vy"], -2.0, abs_tol=1e-9), out


ALL_TESTS = [
    test_frame_slot_sim_t_helpers_and_bundle_propagation,
    test_wall_clock_jitter_vs_sim_t_vo_wheelspeed_error,
    test_perception_occ_ego_and_tracker_use_sim_t_with_wall_fallback,
    test_rv_world_memory_bev_memory_and_clip_bundle_use_sim_t,
    test_live_path_end_to_end_sim_t_propagation,
    test_occ_runtime_step_with_sim_t_and_mutants,
    test_sim_t_edge_cases_and_survivor_coverage,
    test_tech_yaw_rate_reanchors_on_clock_source_switch,
    test_ego_motion_reanchors_on_clock_source_switch,
    test_occ_tracker_reanchors_on_clock_source_switch,
    test_occ_runtime_reanchors_on_clock_source_switch,
    test_constant_clock_sources_keep_measured_dt,
    test_engage_refit_repro_aeb_off,
    test_occ_tracker_backwards_sim_t_does_not_reverse_compensation,
    test_beamngpy_normal_grab_stamps_vehicle_sim_t,
    test_live_tracker_excluded_while_other_consumers_use_sim_t,
    test_sim_t_fuzz_does_not_change_live_tracker_or_aeb,
    test_ego_motion_breaker_i2_i6_clock_fuzz,
    test_ego_motion_output_limits_and_occupancy_clock_resets,
]

def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
