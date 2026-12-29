#!/usr/bin/env python3
"""Fail-first tests for Breakthrough P6 PR 2:
- WorldMemory live float p_dyn > 0.5 gating + backward compatibility
- Per-surfel vel_3d motion compensation (opt-in, default off)
- Corridor closing speed & TTC from vel_3d (python/perception/closing_speed.py)
- Opt-in conservative scene-flow TTC consumption in python/planning/speed.py
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

try:
    import pytest  # type: ignore
except Exception:  # pragma: no cover - stdlib fallback
    pytest = None  # type: ignore


def test_world_memory_float_pdyn_gating_and_backward_compat() -> None:
    from python.viz.rv_far_view import WorldMemory

    pts = np.array(
        [
            [0.0, 10.0, 0.0],
            [3.0, 10.0, 0.0],
            [6.0, 10.0, 0.0],
            [0.0, 25.0, 1.0],  # moving car
            [0.2, 25.2, 1.0],  # within veh_margin_m of moving car
        ],
        dtype=np.float64,
    )
    rgb = np.full((5, 3), 120, dtype=np.uint8)
    foot = np.full(5, 0.1, dtype=np.float64)
    p_dyn = np.array([0.02, 0.05, 0.49, 0.85, 0.10], dtype=np.float32)

    wm = WorldMemory(voxel_m=0.25, max_age_s=10.0, veh_margin_m=1.0)
    kept = wm.add(pts, rgb, foot, t_s=1.0, vehicle=p_dyn)
    assert kept == 3, f"expected 3 static pts kept (excluding dyn + margin), got {kept}"
    assert len(wm) == 3

    # Custom threshold
    wm2 = WorldMemory(voxel_m=0.25, max_age_s=10.0, veh_margin_m=1.0)
    kept2 = wm2.add(pts[:4], rgb[:4], foot[:4], t_s=1.0, vehicle=np.array([0.1, 0.6, 0.75, 0.9], np.float32), p_dyn_thresh=0.7)
    assert kept2 == 2

    # vehicle=None unchanged
    wm3 = WorldMemory(voxel_m=0.25, max_age_s=10.0, veh_margin_m=1.0)
    assert wm3.add(pts[:4], rgb[:4], foot[:4], t_s=1.0, vehicle=None) == 4

    # Bool mask unchanged
    wm4 = WorldMemory(voxel_m=0.25, max_age_s=10.0, veh_margin_m=1.0)
    assert wm4.add(pts[:4], rgb[:4], foot[:4], t_s=1.0, vehicle=np.array([False, False, False, True])) == 3

    # Shape mismatch raises ValueError
    try:
        wm4.add(pts[:4], rgb[:4], foot[:4], t_s=2.0, vehicle=np.array([0.1, 0.9], np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on vehicle length mismatch")

    # Invalid threshold raises ValueError
    for bad in (float("nan"), 0.0, 1.0, -0.1, True):
        try:
            wm4.add(pts[:4], rgb[:4], foot[:4], t_s=2.0, vehicle=p_dyn[:4], p_dyn_thresh=bad)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for p_dyn_thresh={bad!r}")


def test_world_memory_vel3d_motion_compensation() -> None:
    from python.viz.rv_far_view import WorldMemory, compensate_surfel_motion

    pts = np.array([[0.0, 10.0, 1.0], [5.0, 20.0, 1.0]], dtype=np.float64)
    rgb = np.full((2, 3), 200, dtype=np.uint8)
    foot = np.full(2, 0.1, dtype=np.float64)
    vel = np.array([[0.0, 0.0, 0.0], [2.0, -4.0, 0.0]], dtype=np.float32)

    wm = WorldMemory(voxel_m=0.25, max_age_s=10.0)
    wm.add(pts, rgb, foot, t_s=1.0, sim_t=1.0, vel_3d=vel)

    # Default off: motion_compensate=False -> positions unchanged
    p_off, _, _, _ = wm.points(sim_t=1.2)
    assert np.allclose(p_off, pts, atol=1e-5)

    # Opt-in: motion_compensate=True -> shifted by vel * dt (dt = 0.2 s)
    p_on, _, _, _ = wm.points(sim_t=1.2, motion_compensate=True, max_comp_dt_s=0.5)
    expected = pts + vel.astype(np.float64) * 0.2
    assert np.allclose(p_on, expected, atol=1e-4)

    # dt clamped to max_comp_dt_s
    p_clamp, _, _, _ = wm.points(sim_t=5.0, motion_compensate=True, max_comp_dt_s=0.5)
    assert np.allclose(p_clamp, pts + vel.astype(np.float64) * 0.5, atol=1e-4)

    # Standalone helper sanitizes non-finite velocities and clamps dt
    vel_bad = np.array([[float("nan"), 1.0, 0.0], [2.0, -4.0, 0.0]], dtype=np.float64)
    shifted = compensate_surfel_motion(pts, vel_bad, dt_s=1.0, max_dt_s=0.25)
    assert np.allclose(shifted[0], pts[0], atol=1e-6)
    assert np.allclose(shifted[1], pts[1] + np.array([0.5, -1.0, 0.0]), atol=1e-6)


def test_corridor_closing_speed_and_ttc() -> None:
    from python.perception.closing_speed import (
        CorridorClosingEstimate,
        estimate_corridor_closing_speed,
        fuse_cipv_and_sceneflow,
    )

    # Lead car in corridor at y=20m, closing at 10 m/s -> TTC = 2.0s -> warn
    n = 20
    pts = np.zeros((n, 3), dtype=np.float64)
    pts[:, 0] = np.linspace(-0.4, 0.4, n)
    pts[:, 1] = np.linspace(19.8, 20.4, n)
    pts[:, 2] = 1.0
    vel = np.tile(np.array([0.0, -10.0, 0.0]), (n, 1))
    p_dyn = np.full(n, 0.9, dtype=np.float32)

    est = estimate_corridor_closing_speed(pts, vel, p_dyn=p_dyn, ego_speed_mps=15.0)
    assert isinstance(est, CorridorClosingEstimate)
    assert est.n_points == n
    assert est.closing_speed_mps is not None and abs(est.closing_speed_mps - 10.0) < 0.2
    assert est.ttc_s is not None and abs(est.ttc_s - 2.0) < 0.1
    assert est.aeb == "warn"

    # Hard closing at y=10m, closing 10 m/s -> TTC=1.0s -> brake
    pts_close = pts.copy()
    pts_close[:, 1] = 10.0
    est_b = estimate_corridor_closing_speed(pts_close, vel, p_dyn=p_dyn, ego_speed_mps=15.0)
    assert est_b.aeb == "brake" and est_b.ttc_s is not None and est_b.ttc_s < 1.2

    # Opening car -> no TTC, aeb="off"
    est_open = estimate_corridor_closing_speed(pts, -vel, p_dyn=p_dyn, ego_speed_mps=15.0)
    assert est_open.ttc_s is None and est_open.aeb == "off"

    # Out of corridor (x=5m) -> ignored
    pts_out = pts.copy()
    pts_out[:, 0] = 5.0
    est_out = estimate_corridor_closing_speed(pts_out, vel, p_dyn=p_dyn, ego_speed_mps=15.0)
    assert est_out.n_points == 0 and est_out.ttc_s is None and est_out.aeb == "off"

    # Low p_dyn -> ignored
    est_static = estimate_corridor_closing_speed(pts, vel, p_dyn=np.full(n, 0.1), ego_speed_mps=15.0)
    assert est_static.n_points == 0 and est_static.ttc_s is None

    # Unknown ego speed -> ttc None, aeb None
    est_unk = estimate_corridor_closing_speed(pts_close, vel, p_dyn=p_dyn, ego_speed_mps=None)
    assert est_unk.ttc_s is None and est_unk.aeb is None

    # Near-zero ego speed -> ttc None, aeb "off"
    est_stop = estimate_corridor_closing_speed(pts_close, vel, p_dyn=p_dyn, ego_speed_mps=0.02)
    assert est_stop.ttc_s is None and est_stop.aeb == "off"

    # Conservative fusion never relaxes
    ttc_f, aeb_f = fuse_cipv_and_sceneflow(3.0, "off", est_b)
    assert aeb_f == "brake" and ttc_f is not None and ttc_f < 1.2
    ttc_f2, aeb_f2 = fuse_cipv_and_sceneflow(0.8, "brake", est_open)
    assert aeb_f2 == "brake" and ttc_f2 == 0.8


def test_plan_speed_opt_in_sceneflow_strictly_conservative() -> None:
    from python.planning.speed import plan_speed

    # Verify cipv.py checksum is untouched
    cipv_sha = hashlib.sha256((ROOT / "python/perception/cipv.py").read_bytes()).hexdigest()
    assert cipv_sha == "ca743f45f4e385550255c0d3d0d1d522ba86b8efaeefb038c32cc42bf34fb9b3"

    base = plan_speed(ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0)
    # Default off: sf_* args ignored
    off = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0,
        sf_ttc_lead=0.5, sf_aeb="brake", use_sceneflow_ttc=False,
    )
    assert off == base

    # Opt-in: sf brake stops ego
    brk = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0,
        sf_ttc_lead=0.9, sf_aeb="brake", use_sceneflow_ttc=True,
    )
    assert brk.target_v == 0.0 and brk.aeb == "brake" and brk.ttc_lead == 0.9

    # Opt-in: sf warn reduces speed vs base
    wrn = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0,
        sf_ttc_lead=2.0, sf_aeb="warn", use_sceneflow_ttc=True,
    )
    assert wrn.target_v is not None and base.target_v is not None
    assert wrn.target_v < base.target_v and wrn.aeb == "warn"

    # Opt-in: NEVER relaxes existing brake or warn
    keep_brk = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=0.8, aeb="brake", v_cap=18.0,
        sf_ttc_lead=10.0, sf_aeb="off", use_sceneflow_ttc=True,
    )
    assert keep_brk.target_v == 0.0 and keep_brk.aeb == "brake" and keep_brk.ttc_lead == 0.8

    base_wrn = plan_speed(ego_speed_mps=15.0, curvature=0.0, ttc_lead=2.0, aeb="warn", v_cap=18.0)
    keep_wrn = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=2.0, aeb="warn", v_cap=18.0,
        sf_ttc_lead=10.0, sf_aeb="off", use_sceneflow_ttc=True,
    )
    assert keep_wrn.target_v == base_wrn.target_v and keep_wrn.aeb == "warn" and keep_wrn.ttc_lead == 2.0

    # Unknown ego stays None
    unk = plan_speed(
        ego_speed_mps=None, curvature=0.0, ttc_lead=None, aeb="off",
        sf_ttc_lead=0.5, sf_aeb="brake", use_sceneflow_ttc=True,
    )
    assert unk.target_v is None and unk.ttc_lead is None and unk.aeb is None

    # NaN sf_ttc_lead is conservative, never relaxes
    nan_sf = plan_speed(
        ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0,
        sf_ttc_lead=float("nan"), sf_aeb="off", use_sceneflow_ttc=True,
    )
    assert nan_sf.target_v is not None and nan_sf.target_v <= base.target_v


def _run_all() -> int:
    tests = [
        test_world_memory_float_pdyn_gating_and_backward_compat,
        test_world_memory_vel3d_motion_compensation,
        test_corridor_closing_speed_and_ttc,
        test_plan_speed_opt_in_sceneflow_strictly_conservative,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PASSED")
    return 0


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main(["-q", __file__]))
    raise SystemExit(_run_all())
