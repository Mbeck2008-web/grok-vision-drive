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

import json
import math
import sys
import tempfile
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
    from python.viz.rv_bev_densify import BevMemory, densify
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


ALL_TESTS = [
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
