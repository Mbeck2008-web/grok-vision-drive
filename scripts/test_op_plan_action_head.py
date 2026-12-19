#!/usr/bin/env python3
"""OpenPilot 1.0 -> 8-camera GVD opt-in trajectory plan + lat/long action head tests.

Checks (python/train/plan_labels.py, opt-in SceneNet(plan_head=True)):
  check_horizon_grid                         33-pt 10 s quadratic grid, finer near t=0
  check_ego_frame_straight_and_turn          straight, left/right turn, +/-pi yaw wrap, non-uniform sim_t, row & array schemas
  check_short_tail_nan_gap_and_edge_clips    short tails, NaN/missing poses, gaps, segment breaks, empty & 1-frame clips
  check_curvature_accel_and_lookahead_targets a_lat = v^2 * kappa, low-speed stability, lookahead extraction
  check_scenenet_plan_head_forward_and_grads 8-cam SceneNet(plan_head=True) shapes, lookahead effect & grads, GRU grads, FP32/VRAM budget
  check_default_off_bit_exact_and_safety     SceneNet(plan_head=False) state_dict & bit-exact parity vs origin/main, safety path untouched
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402


def _torch():
    try:
        import torch
    except ImportError:
        return None
    torch.set_num_threads(2)
    return torch


def _make_straight_rows(
    times: np.ndarray,
    *,
    heading_rad: float = 0.65,
    speed_mps: float = 12.0,
    start_xy: tuple[float, float] = (10.0, -5.0),
    segment: int = 0,
) -> list[dict]:
    fx, fy = math.cos(heading_rad), math.sin(heading_rad)
    rows = []
    for t in times:
        px = start_xy[0] + fx * speed_mps * float(t)
        py = start_xy[1] + fy * speed_mps * float(t)
        rows.append({
            "segment": segment,
            "ego": {
                "sim_t": float(t),
                "pos": [px, py, 0.2],
                "dir": [fx, fy, 0.0],
                "vel": [fx * speed_mps, fy * speed_mps, 0.0],
                "speed_mps": float(speed_mps),
            },
        })
    return rows


def _make_arc_rows(
    times: np.ndarray,
    *,
    radius_m: float = 25.0,
    speed_mps: float = 10.0,
    theta0: float = 0.0,
    ccw: bool = True,
) -> list[dict]:
    """Constant-speed circular arc. ccw=True -> left turn (+omega), ccw=False -> right turn (-omega)."""
    sign = 1.0 if ccw else -1.0
    omega = sign * (speed_mps / radius_m)
    # Center is perpendicular to initial heading: left (+n) for CCW, right (-n) for CW.
    nx, ny = -math.sin(theta0) * sign, math.cos(theta0) * sign
    cx, cy = radius_m * nx, radius_m * ny
    rows = []
    for t in times:
        th = theta0 + omega * float(t)
        # Position on circle: start at (0,0) with heading theta0
        px = cx - radius_m * (-math.sin(th) * sign)
        py = cy - radius_m * (math.cos(th) * sign)
        fx, fy = math.cos(th), math.sin(th)
        rows.append({
            "segment": 0,
            "ego": {
                "sim_t": float(t),
                "pos": [px, py, 0.0],
                "dir": [fx, fy, 0.0],
                "vel": [fx * speed_mps, fy * speed_mps, 0.0],
                "speed_mps": float(speed_mps),
            },
        })
    return rows


def check_horizon_grid() -> None:
    from python.train.plan_labels import PLAN_FEAT, PLAN_FIELDS, PLAN_HORIZON_S, PLAN_STEPS, PLAN_T_IDXS

    assert PLAN_STEPS == 33, PLAN_STEPS
    assert PLAN_FEAT == 4 and PLAN_FIELDS == ("x", "y", "yaw", "speed"), (PLAN_FEAT, PLAN_FIELDS)
    assert math.isclose(PLAN_HORIZON_S, 10.0, abs_tol=1e-9), PLAN_HORIZON_S
    assert len(PLAN_T_IDXS) == PLAN_STEPS, len(PLAN_T_IDXS)
    assert PLAN_T_IDXS[0] == 0.0 and math.isclose(PLAN_T_IDXS[-1], 10.0, abs_tol=1e-9), (PLAN_T_IDXS[0], PLAN_T_IDXS[-1])
    dts = np.diff(np.asarray(PLAN_T_IDXS, dtype=np.float64))
    assert np.all(dts > 0.0), "PLAN_T_IDXS must be strictly increasing"
    assert dts[0] < dts[len(dts) // 2] < dts[-1], f"must be finer near t=0: {dts[0]}, {dts[len(dts)//2]}, {dts[-1]}"
    for i, t in enumerate(PLAN_T_IDXS):
        want = 10.0 * (i / 32.0) ** 2
        assert math.isclose(t, want, abs_tol=1e-9), (i, t, want)
    print("check_horizon_grid OK")


def check_ego_frame_straight_and_turn() -> None:
    from python.train.plan_labels import (
        PLAN_STEPS,
        PLAN_T_IDXS,
        extract_plan_labels,
        extract_plan_labels_from_arrays,
        wrap_yaw,
    )

    # 1. Straight motion at arbitrary world heading with non-uniform timestamps
    rng = np.random.default_rng(7)
    steps = rng.uniform(0.05, 0.25, size=140)
    times = np.concatenate([[0.0], np.cumsum(steps)])
    rows = _make_straight_rows(times, heading_rad=0.65, speed_mps=12.0)
    plan, mask = extract_plan_labels(rows)
    assert plan.shape == (len(rows), PLAN_STEPS, 4) and plan.dtype == np.float32
    assert mask.shape == (len(rows), PLAN_STEPS) and mask.dtype == np.float32
    assert np.all(mask[0] == 1.0), "first frame has >10 s future"
    t_arr = np.asarray(PLAN_T_IDXS, dtype=np.float64)
    # GVD ego frame: x right (0), y forward (v*t), yaw 0, speed 12
    assert np.allclose(plan[0, :, 0], 0.0, atol=1e-4), plan[0, :5, 0]
    assert np.allclose(plan[0, :, 1], 12.0 * t_arr, atol=1e-3), (plan[0, :5, 1], 12.0 * t_arr[:5])
    assert np.allclose(plan[0, :, 2], 0.0, atol=1e-4), plan[0, :5, 2]
    assert np.allclose(plan[0, :, 3], 12.0, atol=1e-4), plan[0, :5, 3]

    # 2. Dict-of-arrays input matches row-dict input
    arr_plan, arr_mask = extract_plan_labels_from_arrays(
        sim_t=times,
        pos=np.asarray([r["ego"]["pos"] for r in rows], dtype=np.float64),
        direction=np.asarray([r["ego"]["dir"] for r in rows], dtype=np.float64),
        speed=np.asarray([r["ego"]["speed_mps"] for r in rows], dtype=np.float64),
    )
    assert np.allclose(plan, arr_plan, atol=1e-5) and np.array_equal(mask, arr_mask)

    # 3. Left turn (CCW) vs Right turn (CW) in GVD ego frame (x right, y forward, yaw CCW+)
    dense_t = np.linspace(0.0, 12.0, 601)  # 0.02 s step for tight arc check
    R, v = 25.0, 10.0
    omega = v / R
    left_rows = _make_arc_rows(dense_t, radius_m=R, speed_mps=v, theta0=0.3, ccw=True)
    l_plan, l_mask = extract_plan_labels(left_rows)
    assert np.all(l_mask[0] == 1.0)
    # At t = 2.5 s (index 16), omega*t = 1.0 rad: x = -R*(1-cos(1)) < 0 (left), y = R*sin(1) > 0, yaw = +1.0 rad
    idx = 16
    th = omega * PLAN_T_IDXS[idx]
    assert math.isclose(l_plan[0, idx, 0], -R * (1.0 - math.cos(th)), abs_tol=0.05), l_plan[0, idx]
    assert math.isclose(l_plan[0, idx, 1], R * math.sin(th), abs_tol=0.05), l_plan[0, idx]
    assert math.isclose(l_plan[0, idx, 2], wrap_yaw(th), abs_tol=1e-3), l_plan[0, idx]
    assert l_plan[0, idx, 0] < 0.0 and l_plan[0, idx, 2] > 0.0, "CCW left turn must have x<0, yaw>0"

    right_rows = _make_arc_rows(dense_t, radius_m=R, speed_mps=v, theta0=-0.4, ccw=False)
    r_plan, r_mask = extract_plan_labels(right_rows)
    assert np.all(r_mask[0] == 1.0)
    assert math.isclose(r_plan[0, idx, 0], +R * (1.0 - math.cos(th)), abs_tol=0.05), r_plan[0, idx]
    assert math.isclose(r_plan[0, idx, 1], R * math.sin(th), abs_tol=0.05), r_plan[0, idx]
    assert math.isclose(r_plan[0, idx, 2], wrap_yaw(-th), abs_tol=1e-3), r_plan[0, idx]
    assert r_plan[0, idx, 0] > 0.0 and r_plan[0, idx, 2] < 0.0, "CW right turn must have x>0, yaw<0"

    # 4. Yaw wraparound across +/-pi boundary (theta0 = +3.0 rad, CCW turn crosses +pi -> -pi)
    wrap_t = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.5])
    # Exact angles: 3.0 -> 3.0 + 0.3*t (crosses pi at t ~ 0.47 s)
    wrap_yaws = np.array([wrap_yaw(3.0 + 0.3 * float(t)) for t in wrap_t], dtype=np.float64)
    wrap_pos = np.stack([np.zeros_like(wrap_t), wrap_t * 5.0], axis=-1)
    wp, wm = extract_plan_labels_from_arrays(
        sim_t=wrap_t, pos=wrap_pos, yaw=wrap_yaws, speed=np.full_like(wrap_t, 5.0), max_gap_s=3.0
    )
    assert np.all(wm[0] == 1.0)
    # Check t_idx=8 (0.625 s): relative yaw should be +0.3 * 0.625 = +0.1875 rad (NOT -6.09 rad!)
    for k in (1, 4, 8, 12, 16):
        want_yaw = wrap_yaw(0.3 * PLAN_T_IDXS[k])
        assert math.isclose(float(wp[0, k, 2]), want_yaw, abs_tol=1e-3), (k, PLAN_T_IDXS[k], wp[0, k, 2], want_yaw)
    assert np.all(wp[0, :, 2] > -math.pi - 1e-6) and np.all(wp[0, :, 2] <= math.pi + 1e-6)
    print("check_ego_frame_straight_and_turn OK")


def check_short_tail_nan_gap_and_edge_clips() -> None:
    from python.train.plan_labels import PLAN_STEPS, PLAN_T_IDXS, extract_plan_labels

    # 1. Empty clip
    p0, m0 = extract_plan_labels([])
    assert p0.shape == (0, PLAN_STEPS, 4) and m0.shape == (0, PLAN_STEPS)

    # 2. Single-frame valid clip
    one = _make_straight_rows(np.array([1.0]), speed_mps=7.5)
    p1, m1 = extract_plan_labels(one)
    assert p1.shape == (1, PLAN_STEPS, 4) and m1.shape == (1, PLAN_STEPS)
    assert m1[0, 0] == 1.0 and np.all(m1[0, 1:] == 0.0)
    assert np.allclose(p1[0, 0], [0.0, 0.0, 0.0, 7.5]) and np.all(p1[0, 1:] == 0.0)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(m1))

    # 3. Single-frame NaN clip
    bad_one = [{"ego": {"sim_t": 1.0, "pos": [float("nan"), 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "speed_mps": 5.0}}]
    pb, mb = extract_plan_labels(bad_one)
    assert np.all(mb == 0.0) and np.all(pb == 0.0) and np.all(np.isfinite(pb))

    # 4. Short tail: 3.0 s clip -> steps <= 3.0 valid, steps > 3.0 masked & zeroed
    t_short = np.linspace(0.0, 3.0, 31)
    short_rows = _make_straight_rows(t_short, speed_mps=10.0)
    ps, ms = extract_plan_labels(short_rows)
    t_arr = np.asarray(PLAN_T_IDXS)
    want_valid = t_arr <= 3.0 + 1e-9
    assert np.array_equal(ms[0] > 0.5, want_valid), (ms[0], want_valid)
    assert np.all(ps[0, ~want_valid] == 0.0)
    assert np.all(np.isfinite(ps))

    # 5. NaN pose in the middle: breaks future steps at/after NaN for earlier anchors, and masks that anchor
    t_mid = np.linspace(0.0, 12.0, 121)
    nan_rows = _make_straight_rows(t_mid, speed_mps=10.0)
    nan_rows[20]["ego"]["pos"] = [float("nan"), 0.0, 0.0]  # t = 2.0 s
    pn, mn = extract_plan_labels(nan_rows)
    assert np.all(np.isfinite(pn)) and np.all(np.isfinite(mn))
    assert np.all(mn[20] == 0.0) and np.all(pn[20] == 0.0)
    # From frame 0 (t=0), steps with t_idx < 2.0 (strictly before frame 20) are valid; >= 2.0 are masked
    assert np.all(mn[0, t_arr <= 1.9] == 1.0)
    assert np.all(mn[0, t_arr >= 2.0] == 0.0)
    assert np.all(pn[0, mn[0] == 0.0] == 0.0)

    # 6. Timestamp gap > max_gap_s (default 1.0 s) & segment break
    t_gap = np.concatenate([np.linspace(0.0, 2.0, 21), np.linspace(5.0, 15.0, 101)])
    gap_rows = _make_straight_rows(t_gap, speed_mps=10.0)
    pg, mg = extract_plan_labels(gap_rows)
    assert np.all(mg[0, t_arr <= 2.0] == 1.0)
    assert np.all(mg[0, t_arr > 2.0] == 0.0)

    seg_rows = _make_straight_rows(np.linspace(0.0, 12.0, 121), speed_mps=10.0)
    for r in seg_rows[25:]:
        r["segment"] = 1
    pseg, mseg = extract_plan_labels(seg_rows)
    assert np.all(mseg[0, t_arr <= 2.4] == 1.0)
    assert np.all(mseg[0, t_arr >= 2.5] == 0.0)
    print("check_short_tail_nan_gap_and_edge_clips OK")


def check_curvature_accel_and_lookahead_targets() -> None:
    from python.train.plan_labels import (
        PLAN_T_IDXS,
        curvature_to_lat_accel,
        extract_lookahead_action,
        extract_plan_labels,
        lat_accel_to_curvature,
    )

    # 1. Round-trip physics at normal speeds
    for v in (2.0, 10.0, 30.0):
        for kappa in (-0.08, 0.0, 0.05):
            a_lat = curvature_to_lat_accel(kappa, v)
            assert math.isclose(a_lat, v * v * kappa, abs_tol=1e-9)
            k_back = lat_accel_to_curvature(a_lat, v)
            assert math.isclose(k_back, kappa, abs_tol=1e-9)

    # 2. Low-speed / zero-speed safety
    for v in (0.0, 1e-9, -1e-4, 0.2):
        k = lat_accel_to_curvature(2.5, v, min_speed_mps=1.0)
        assert math.isfinite(k) and abs(k) <= 2.5 + 1e-9, (v, k)

    # 3. Lookahead extraction on circular left turn (R=20 m, v=10 m/s -> a_lat = +5.0, kappa = +0.05, a_lon = 0)
    dense_t = np.linspace(0.0, 12.0, 601)
    arc_rows = _make_arc_rows(dense_t, radius_m=20.0, speed_mps=10.0, ccw=True)
    plan, mask = extract_plan_labels(arc_rows)
    act = extract_lookahead_action(plan[0], mask[0], steer_lookahead_s=0.4, accel_lookahead_s=0.5)
    assert act["valid_lat"] == 1.0 and act["valid_lon"] == 1.0
    assert math.isclose(act["a_lat"], 5.0, abs_tol=0.1), act
    assert math.isclose(act["curvature"], 0.05, abs_tol=1e-3), act
    assert math.isclose(act["a_lon"], 0.0, abs_tol=0.05), act

    # 4. Piecewise longitudinal acceleration: 0 m/s^2 for t < 1.0 s, +3.0 m/s^2 for t >= 1.0 s
    t_arr = np.asarray(PLAN_T_IDXS, dtype=np.float64)
    speeds = np.where(t_arr < 1.0, 8.0, 8.0 + 3.0 * (t_arr - 1.0))
    plan_acc = np.zeros((len(t_arr), 4), dtype=np.float32)
    plan_acc[:, 3] = speeds.astype(np.float32)
    mask_all = np.ones((len(t_arr),), dtype=np.float32)
    act_early = extract_lookahead_action(plan_acc, mask_all, steer_lookahead_s=0.3, accel_lookahead_s=0.3)
    act_late = extract_lookahead_action(plan_acc, mask_all, steer_lookahead_s=0.3, accel_lookahead_s=2.0)
    assert math.isclose(act_early["a_lon"], 0.0, abs_tol=1e-3), act_early
    assert math.isclose(act_late["a_lon"], 3.0, abs_tol=1e-2), act_late

    # 5. Lookahead beyond masked horizon returns valid=0 and finite 0
    mask_short = (t_arr <= 0.2).astype(np.float32)
    act_oob = extract_lookahead_action(plan_acc, mask_short, steer_lookahead_s=1.5, accel_lookahead_s=1.5)
    assert act_oob["valid_lat"] == 0.0 and act_oob["valid_lon"] == 0.0
    assert act_oob["a_lat"] == 0.0 and act_oob["a_lon"] == 0.0 and act_oob["curvature"] == 0.0
    print("check_curvature_accel_and_lookahead_targets OK")


def check_scenenet_plan_head_forward_and_grads() -> None:
    torch = _torch()
    if torch is None:
        skip_check("check_scenenet_plan_head_forward_and_grads", "torch not installed")
        return
    from python.data.strip_writer import CANVAS_H, CANVAS_W, STRIP_ORDER
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS
    from python.train.scene_net import SceneNet, architecture_parameter_count

    torch.manual_seed(42)
    net = SceneNet(plan_head=True)
    assert net.cams == tuple(STRIP_ORDER) and len(net.cams) == 8
    assert net.plan_head is True and net.plan_steps == PLAN_STEPS

    # Parameter / VRAM overhead check (FP32 safe, well under 4 GB VRAM)
    base_params = architecture_parameter_count()
    total_params = sum(p.numel() for p in net.parameters())
    extra_params = total_params - base_params
    assert 0 < extra_params < 300_000, f"unexpected plan head param overhead: {extra_params}"

    # 1. Single forward (default omitted lookahead)
    strip1 = torch.randn(1, 3, CANVAS_H, CANVAS_W)
    state1 = net.initial_state(batch=1)
    pred1, _ = net(strip1, 0.2, state1)
    assert pred1.plan_traj.shape == (PLAN_STEPS, PLAN_FEAT) and pred1.plan_traj.dtype == torch.float32
    assert pred1.plan_action.shape == (2,) and pred1.plan_action.dtype == torch.float32
    assert pred1.plan_curvature.shape == () and pred1.plan_curvature.dtype == torch.float32
    assert torch.isfinite(pred1.plan_traj).all() and torch.isfinite(pred1.plan_action).all() and torch.isfinite(pred1.plan_curvature).all()

    # 2. Batched forward + lookahead conditioning affects output and receives gradients
    net.eval()
    strip2 = torch.randn(2, 3, CANVAS_H, CANVAS_W)
    state2 = net.initial_state(batch=2)
    s_la_a = torch.tensor([0.2, 0.2], dtype=torch.float32, requires_grad=True)
    a_la_a = torch.tensor([0.3, 0.3], dtype=torch.float32, requires_grad=True)
    pred_a, _ = net.forward_batch(strip2, [0.2, 0.2], state2, steer_lookahead_s=s_la_a, accel_lookahead_s=a_la_a)
    assert pred_a.plan_traj.shape == (2, PLAN_STEPS, PLAN_FEAT)
    assert pred_a.plan_action.shape == (2, 2)
    assert pred_a.plan_curvature.shape == (2,)

    pred_b, _ = net.forward_batch(
        strip2, [0.2, 0.2], state2, steer_lookahead_s=torch.tensor([1.5, 1.5]), accel_lookahead_s=torch.tensor([2.5, 2.5])
    )
    assert not torch.allclose(pred_a.plan_action, pred_b.plan_action, atol=1e-6), "lookahead must affect plan_action"

    # 3. Gradient flow into lookahead inputs, plan heads, shared 512-d GRU, and stem
    net.zero_grad(set_to_none=True)
    loss = pred_a.plan_traj.pow(2).mean() + pred_a.plan_action.pow(2).mean() + pred_a.plan_curvature.pow(2).mean()
    loss.backward()
    assert s_la_a.grad is not None and torch.isfinite(s_la_a.grad).all() and float(s_la_a.grad.abs().max()) > 0.0
    assert a_la_a.grad is not None and torch.isfinite(a_la_a.grad).all() and float(a_la_a.grad.abs().max()) > 0.0
    for name in ("plan_traj_head", "plan_action_head", "gru", "stem"):
        mod = getattr(net, name)
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads and any(float(g.abs().max()) > 0.0 for g in grads), f"no gradient in {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"non-finite grad in {name}"

    # 4. forward_window (B=2, T=2) with scalar and (B, T) lookahead
    strips_w = torch.randn(2, 2, 3, CANVAS_H, CANVAS_W)
    dts_w = torch.full((2, 2), 0.2)
    pred_w, _, _ = net.forward_window(
        strips_w, dts_w, net.initial_state(batch=2), steer_lookahead_s=0.35, accel_lookahead_s=torch.full((2, 2), 0.6)
    )
    assert pred_w.plan_traj.shape == (4, PLAN_STEPS, PLAN_FEAT)
    assert pred_w.plan_action.shape == (4, 2)
    assert pred_w.plan_curvature.shape == (4,)
    print(f"check_scenenet_plan_head_forward_and_grads OK (extra_params={extra_params})")


def check_default_off_bit_exact_and_safety() -> None:
    torch = _torch()
    if torch is None:
        skip_check("check_default_off_bit_exact_and_safety", "torch not installed")
        return
    from python.data.strip_writer import CANVAS_H, CANVAS_W
    from python.train.scene_net import OUTPUT_FIELDS, SceneNet, architecture_parameter_count

    # 1. Default SceneNet() has plan_head=False, identical param count, no plan_* keys
    torch.manual_seed(123)
    net = SceneNet().eval()
    assert getattr(net, "plan_head", False) is False
    assert sum(p.numel() for p in net.parameters()) == architecture_parameter_count()
    assert not any("plan" in k for k in net.state_dict().keys()), [k for k in net.state_dict() if "plan" in k]

    strip = torch.randn(1, 3, CANVAS_H, CANVAS_W)
    state = net.initial_state(batch=1)
    pred, st_out = net(strip, 0.2, state)
    assert pred.plan_traj is None and pred.plan_action is None and pred.plan_curvature is None
    assert list(pred.as_dict()) == list(OUTPUT_FIELDS)

    # Reject lookahead when plan_head is off
    try:
        net(strip, 0.2, state, steer_lookahead_s=0.3)
        raise AssertionError("expected ValueError when passing steer_lookahead_s with plan_head=False")
    except ValueError:
        pass

    # 2. Direct bit-exact comparison against origin/main python/train/scene_net.py (when origin/main ref exists)
    has_base = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/main"], cwd=str(ROOT), capture_output=True
    ).returncode == 0
    if has_base:
        base_src = subprocess.check_output(
            ["git", "show", "origin/main:python/train/scene_net.py"], cwd=str(ROOT), text=True
        )
        base_mod = types.ModuleType("_origin_main_scene_net")
        base_mod.__file__ = str(ROOT / "python/train/scene_net.py")
        sys.modules[base_mod.__name__] = base_mod
        try:
            exec(compile(base_src, base_mod.__file__, "exec"), base_mod.__dict__)
        finally:
            sys.modules.pop(base_mod.__name__, None)

        base_net = base_mod.SceneNet().eval()
        assert list(net.state_dict().keys()) == list(base_net.state_dict().keys())
        base_net.load_state_dict(net.state_dict(), strict=True)

        base_state = base_net.initial_state(batch=1)
        with torch.no_grad():
            pred_new, st_new = net(strip, 0.2, state)
            pred_base, st_base = base_net(strip, 0.2, base_state)
        for field in OUTPUT_FIELDS:
            assert torch.equal(getattr(pred_new, field), getattr(pred_base, field)), f"bit-exact mismatch on {field}"
        assert torch.equal(st_new.h, st_base.h)
        assert torch.equal(st_new.tokens, st_base.tokens)
        assert torch.equal(st_new.mask, st_base.mask)

        # 3. Safety & hardcoded planner untouched
        diff_files = subprocess.check_output(
            ["git", "diff", "--name-only", "origin/main"], cwd=str(ROOT), text=True
        ).splitlines()
        for forbidden in ("python/planning/path_predictor.py", "heartbeat", "aeb", "engage"):
            assert not any(forbidden in f.lower() for f in diff_files), f"touched forbidden path: {diff_files}"
    else:
        skip_check("check_default_off_bit_exact_and_safety.git_origin_main", "origin/main ref absent in shallow checkout")
    print("check_default_off_bit_exact_and_safety OK")


# ---------------------------------------------------------------- Round 2 (Skeptic R1 fixes)


def check_mutant_killers_m04_m13_m14() -> None:
    """Kill Skeptic R1 survivors M04 (torch curvature square), M13 (curvature speed step), M14 (vel z)."""
    from python.train.plan_labels import extract_plan_labels_from_arrays, lat_accel_to_curvature

    # M04: torch-tensor path of lat_accel_to_curvature. v=10, a_lat=2 -> kappa = 2 / 100 = 0.02 (not 2/10).
    torch = _torch()
    if torch is None:
        skip_check("check_mutant_killers_m04_m13_m14.torch", "torch not installed")
    else:
        a = torch.tensor([2.0, -2.0, 3.0], dtype=torch.float32, requires_grad=True)
        v = torch.tensor([10.0, 10.0, -5.0], dtype=torch.float32, requires_grad=True)
        k = lat_accel_to_curvature(a, v)
        assert torch.is_tensor(k) and k.dtype == torch.float32, type(k)
        assert torch.allclose(k, torch.tensor([0.02, -0.02, 0.12]), atol=1e-7), k
        # low-speed floor on tensors: |v| < 1 -> divide by 1^2
        k_low = lat_accel_to_curvature(torch.tensor([2.5, 2.5]), torch.tensor([0.0, -0.3]))
        assert torch.allclose(k_low, torch.tensor([2.5, 2.5]), atol=1e-7), k_low
        # numpy path agrees with torch path
        k_np = lat_accel_to_curvature(np.array([2.0, -2.0, 3.0]), np.array([10.0, 10.0, -5.0]))
        assert np.allclose(k_np, [0.02, -0.02, 0.12], atol=1e-9), k_np
        # gradient check: d kappa / d a_lat = 1/v^2 = 0.01 ; d kappa / d v = -2 a / v^3
        k.sum().backward()
        assert torch.allclose(a.grad, torch.tensor([0.01, 0.01, 0.04]), atol=1e-7), a.grad
        assert torch.allclose(v.grad, torch.tensor([-2 * 2 / 1000, -2 * -2 / 1000, -2 * 3 / -125]), atol=1e-6), v.grad

    # M14: speed only from vel with nonzero z -> horizontal hypot(3, 4) = 5.0, not 3D norm 13.0.
    tt = np.linspace(0.0, 12.0, 61)
    pos = np.stack([np.zeros_like(tt), 5.0 * tt], axis=-1)
    vel = np.tile(np.array([3.0, 4.0, 12.0]), (len(tt), 1))
    pv, mv = extract_plan_labels_from_arrays(
        sim_t=tt, pos=pos, direction=np.tile([0.0, 1.0, 0.0], (len(tt), 1)), vel=vel
    )
    assert np.all(mv[0] == 1.0)
    assert np.allclose(pv[0, :, 3], 5.0, atol=1e-5), (pv[0, :3, 3], "expected horizontal speed 5.0")
    print("check_mutant_killers_m04_m13_m14 OK")


def _plan_strip(torch, batch: int = 1):
    from python.data.strip_writer import CANVAS_H, CANVAS_W

    g = torch.Generator().manual_seed(11)
    return torch.rand(batch, 3, CANVAS_H, CANVAS_W, generator=g)


def check_plan_curvature_uses_step0_speed() -> None:
    """M13: pred.plan_curvature == lat_accel_to_curvature(plan_action[:, 0], plan_traj[:, 0, 3])."""
    torch = _torch()
    if torch is None:
        skip_check("check_plan_curvature_uses_step0_speed", "torch not installed")
        return
    from python.train.plan_labels import PLAN_STEPS, lat_accel_to_curvature
    from python.train.scene_net import SceneNet

    torch.manual_seed(5)
    net = SceneNet(plan_head=True).eval()
    # Force the trajectory head's speed outputs: step 0 -> 10 m/s, last step -> 4 m/s (distinct).
    with torch.no_grad():
        last = net.plan_traj_head[-1]
        last.weight.zero_()
        last.bias.zero_()
        last.bias[0 * 4 + 3] = 10.0
        last.bias[(PLAN_STEPS - 1) * 4 + 3] = 4.0
        act_last = net.plan_action_head[-1]
        act_last.weight.zero_()
        act_last.bias.zero_()
        act_last.bias[0] = 2.0  # a_lat = 2
    strip = _plan_strip(torch, 2)
    with torch.no_grad():
        pred, _ = net.forward_batch(strip, [0.2, 0.2], net.initial_state(batch=2))
    assert torch.allclose(pred.plan_traj[:, 0, 3], torch.full((2,), 10.0))
    assert torch.allclose(pred.plan_traj[:, -1, 3], torch.full((2,), 4.0))
    want0 = lat_accel_to_curvature(pred.plan_action[:, 0], pred.plan_traj[:, 0, 3])
    want_last = lat_accel_to_curvature(pred.plan_action[:, 0], pred.plan_traj[:, -1, 3])
    assert not torch.allclose(want0, want_last), "fixture must separate step-0 and step--1 speeds"
    assert torch.allclose(pred.plan_curvature, want0, atol=1e-7), (pred.plan_curvature, want0, want_last)
    assert torch.allclose(pred.plan_curvature, torch.full((2,), 0.02), atol=1e-6), pred.plan_curvature
    with torch.no_grad():
        single, _ = net(strip[:1], 0.2, net.initial_state(batch=1))
    assert torch.allclose(single.plan_curvature, lat_accel_to_curvature(single.plan_action[0], single.plan_traj[0, 3]))
    print("check_plan_curvature_uses_step0_speed OK")


def _roundtrip(torch, tmp, tag: str, **kw):
    from python.train.epoch_ckpt import build_net, load_epoch_ckpt, load_into_net, write_epoch_ckpt

    torch.manual_seed(abs(hash(tag)) % 10000)
    net = SceneNet_for_test(**kw).eval()
    meta = {"epoch": 1, "step": 3, "run": tag, "cams": list(net.cams), "backbone": "scratch",
            "arch": getattr(net, "pause_arch", None)}
    for key in ("ctl", "route_cond", "laplace_uncert", "lead_forecast"):
        if kw.get(key):
            meta[key] = True
    if kw.get("plan_head"):
        meta["plan_head"] = True
        meta["plan_steps"] = int(net.plan_steps)
    weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    path = tmp / f"{tag}_e001_s000003.npz"
    write_epoch_ckpt(path, weights, meta, min_free_bytes=0)
    loaded = load_epoch_ckpt(path)
    strip = _plan_strip(torch, 1)
    results = {}
    variants = {
        "meta": dict(loaded["meta"]),
        "weights_only": {k: v for k, v in loaded["meta"].items() if k not in ("plan_head", "plan_steps", "arch")},
        "arch_only": {k: v for k, v in loaded["meta"].items() if k not in ("plan_head", "plan_steps")},
    }
    for vname, vmeta in variants.items():
        vweights = None if vname == "arch_only" else loaded["weights"]
        if vname == "arch_only" and not kw.get("plan_head"):
            continue
        rebuilt = build_net(vmeta, vweights).eval()
        load_into_net(rebuilt, loaded["weights"])
        assert bool(getattr(rebuilt, "plan_head", False)) is bool(kw.get("plan_head")), (tag, vname)
        if kw.get("plan_head"):
            assert int(rebuilt.plan_steps) == int(net.plan_steps), (tag, vname, rebuilt.plan_steps)
        assert getattr(rebuilt, "pause_arch", None) == getattr(net, "pause_arch", None), (tag, vname)
        with torch.no_grad():
            p1, s1 = net(strip, 0.2, net.initial_state(batch=1))
            p2, s2 = rebuilt(strip, 0.2, rebuilt.initial_state(batch=1))
        assert torch.equal(p1.lanes, p2.lanes), (tag, vname)
        assert torch.equal(s1.h, s2.h), (tag, vname)
        for field in ("plan_traj", "plan_action", "plan_curvature", "lanes_scale", "lead_mu", "ctl_steer"):
            a, b = getattr(p1, field, None), getattr(p2, field, None)
            assert (a is None) == (b is None), (tag, vname, field)
            if a is not None:
                assert torch.equal(a, b), (tag, vname, field)
        results[vname] = rebuilt
    return net, results


def SceneNet_for_test(**kw):
    from python.train.scene_net import SceneNet

    return SceneNet(**kw)


def check_epoch_ckpt_plan_roundtrip() -> None:
    """Skeptic R1 Major: plan-head epoch checkpoints reload (meta, weights-only, arch-token-only)."""
    torch = _torch()
    if torch is None:
        skip_check("check_epoch_ckpt_plan_roundtrip", "torch not installed")
        return
    import tempfile
    from pathlib import Path as _P

    from python.train.epoch_ckpt import build_net
    from python.train.scene_net import SceneNet
    from python.train.train_scene import pause_matches_stem, stamp_pause

    combos = {
        "default": {},
        "plan": {"plan_head": True},
        "plan_ctl": {"plan_head": True, "ctl": True},
        "plan_route": {"plan_head": True, "route_cond": True},
        "plan_laplace_lead": {"plan_head": True, "laplace_uncert": True, "lead_forecast": True},
        "plan17": {"plan_head": True, "plan_steps": 17},
        "laplace_lead": {"laplace_uncert": True, "lead_forecast": True},
    }
    with tempfile.TemporaryDirectory() as td:
        for tag, kw in combos.items():
            _roundtrip(torch, _P(td), tag, **kw)
    # Non-scratch backbone naming a plan head is refused like the other scratch-only heads.
    try:
        build_net({"backbone": "resnet18", "plan_head": True})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for plan_head on a non-scratch backbone")

    # Pause/resume arch token: default-OFF unchanged (None), plan ON tagged, cross-resume refused.
    assert getattr(SceneNet(), "pause_arch", None) is None
    plan_arch = getattr(SceneNet(plan_head=True), "pause_arch", None)
    assert plan_arch is not None and ":plan=33x4" in plan_arch, plan_arch
    paused_plan = stamp_pause({}, None, plan_arch)
    assert pause_matches_stem(paused_plan, None, plan_arch)
    assert not pause_matches_stem(paused_plan, None, getattr(SceneNet(), "pause_arch", None))
    paused_default = stamp_pause({}, None, getattr(SceneNet(), "pause_arch", None))
    assert pause_matches_stem(paused_default, None, getattr(SceneNet(), "pause_arch", None))
    assert not pause_matches_stem(paused_default, None, plan_arch)
    print(f"check_epoch_ckpt_plan_roundtrip OK ({len(combos)} combos x meta/weights/arch-token)")


def check_plan_head_cli_and_loss() -> None:
    """Skeptic R1 Minor: --plan-head CLI default OFF; default loss keys unchanged; plan loss trains heads + GRU."""
    torch = _torch()
    if torch is None:
        skip_check("check_plan_head_cli_and_loss", "torch not installed")
        return
    import json

    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS, attach_plan_targets
    from python.train.scene_net import LOSS_TERMS, SceneNet, labels_for_row, scene_loss
    from python.train.train_scene import _as_target, _prediction_at, build_parser

    parser = build_parser()
    assert parser.parse_args([]).plan_head is False
    assert parser.parse_args(["--plan-head"]).plan_head is True

    strip = _plan_strip(torch, 2)
    base = SceneNet().eval()
    with torch.no_grad():
        pb, _ = base.forward_batch(strip, [0.2, 0.2], base.initial_state(batch=2))
    lab = _as_target(labels_for_row({}), "cpu")
    off = scene_loss(_prediction_at(pb, 0), lab)
    assert "plan" not in off, sorted(off)
    assert set(LOSS_TERMS) <= set(off)

    # Targets from a synthetic straight clip attach onto training rows and flow through labels_for_row.
    tt = np.linspace(0.0, 14.0, 141)
    rows = _make_straight_rows(tt, speed_mps=9.0)
    for j, r in enumerate(rows):
        r["i"] = j
        r["t"] = float(tt[j])
    train_rows = [dict(r) for r in rows]
    counts = attach_plan_targets(rows, train_rows)
    assert counts["attached"] == len(rows) and counts["valid_steps"] > 0, counts
    lab_plan = labels_for_row(train_rows[0])
    assert lab_plan["plan_traj"].shape == (PLAN_STEPS, PLAN_FEAT) and lab_plan["plan_mask"].shape == (PLAN_STEPS,)
    assert "plan_traj" not in labels_for_row(rows[0]), "rows without attach must carry no plan targets"

    torch.manual_seed(3)
    net = SceneNet(plan_head=True)
    net.train()
    pred, _ = net.forward_batch(strip, [0.2, 0.2], net.initial_state(batch=2))
    one = _prediction_at(pred, 0)
    assert one.plan_traj is not None and one.plan_traj.shape == (PLAN_STEPS, PLAN_FEAT), "train_scene slice dropped plan outputs"

    # No targets: clean zero no-op, finite, total equals the base loss.
    none = scene_loss(one, lab)
    assert "plan" in none and float(none["plan"].detach()) == 0.0, none.get("plan")
    assert torch.equal(none["total"], scene_loss(one, lab, plan_weight=0.0)["total"])

    tgt = _as_target(lab_plan, "cpu")
    step = scene_loss(one, tgt)
    assert torch.isfinite(step["total"]) and float(step["plan"].detach()) > 0.0, step["plan"]
    net.zero_grad(set_to_none=True)
    step["total"].backward()
    for name in ("plan_traj_head", "plan_action_head", "gru"):
        grads = [p.grad for p in getattr(net, name).parameters() if p.grad is not None]
        assert grads and any(float(g.abs().max()) > 0.0 for g in grads), f"no plan-loss gradient in {name}"
        assert all(torch.isfinite(g).all() for g in grads)

    # Masked steps do not pull: zero mask + zero action valid -> 0.
    masked = dict(tgt)
    masked["plan_mask"] = torch.zeros_like(tgt["plan_mask"])
    masked["plan_action_valid"] = torch.zeros(2)
    assert float(scene_loss(one, masked)["plan"].detach()) == 0.0
    # NaN target values under a clear mask stay finite.
    nan_t = dict(tgt)
    nan_t["plan_traj"] = tgt["plan_traj"].clone()
    nan_t["plan_traj"][3] = float("nan")
    assert torch.isfinite(scene_loss(one, nan_t)["plan"])
    print("check_plan_head_cli_and_loss OK")



def check_plan_label_input_guards() -> None:
    """Breaker audit: malformed t_idxs / max_gap_s rejected; duplicate timestamps split cleanly."""
    from python.train.plan_labels import PLAN_T_IDXS, extract_plan_labels, extract_plan_labels_from_arrays

    tt = np.linspace(0.0, 14.0, 141)
    pos = np.stack([np.zeros_like(tt), 9.0 * tt], axis=-1)
    direction = np.tile([0.0, 1.0], (len(tt), 1))
    speed = np.full(len(tt), 9.0)

    def expect_error(name: str, **kw) -> None:
        try:
            extract_plan_labels_from_arrays(sim_t=tt, pos=pos, direction=direction, speed=speed, **kw)
        except ValueError:
            return
        raise AssertionError(f"{name}: expected ValueError")

    base_grid = list(PLAN_T_IDXS)
    for bad in (float("nan"), float("inf"), float("-inf")):
        g = list(base_grid)
        g[5] = bad
        expect_error(f"t_idxs {bad}", t_idxs=g)
    expect_error("negative t_idxs", t_idxs=[-1.0] + base_grid[1:])
    expect_error("unsorted t_idxs", t_idxs=base_grid[::-1])
    expect_error("duplicate t_idxs", t_idxs=[0.0, 0.0] + base_grid[2:])
    for bad_gap in (float("nan"), float("inf"), 0.0, -1.0):
        expect_error(f"max_gap_s {bad_gap}", max_gap_s=bad_gap)
    try:
        extract_plan_labels(_make_straight_rows(tt), max_gap_s=float("nan"))
    except ValueError:
        pass
    else:
        raise AssertionError("extract_plan_labels must reject NaN max_gap_s")

    # Valid inputs unchanged.
    p_ok, m_ok = extract_plan_labels_from_arrays(sim_t=tt, pos=pos, direction=direction, speed=speed)
    assert np.all(m_ok[0] == 1.0) and np.all(np.isfinite(p_ok))

    # Duplicate timestamps: split the run at dt == 0 (no bridging across the duplicate, no NaN).
    t_dup = tt.copy()
    t_dup[50] = t_dup[49]
    pos_dup = pos.copy()
    pos_dup[50, 0] = 3.0  # conflicting pose at the same timestamp
    p_d, m_d = extract_plan_labels_from_arrays(sim_t=t_dup, pos=pos_dup, direction=direction, speed=speed)
    assert np.all(np.isfinite(p_d)) and np.all(np.isfinite(m_d))
    t49 = float(t_dup[49])
    tg = np.asarray(PLAN_T_IDXS)
    # Anchor 0 future beyond the duplicate is masked (run ends at frame 49).
    assert np.all(m_d[0, tg > t49 + 1e-9] == 0.0), m_d[0]
    assert np.all(m_d[0, tg <= t49 + 1e-9] == 1.0), m_d[0]
    # The second duplicate starts a fresh run and labels normally.
    assert m_d[50, 0] == 1.0 and np.allclose(p_d[50, 0], [0.0, 0.0, 0.0, 9.0])
    print("check_plan_label_input_guards OK")


def check_qc_masked_rows_zero_plan_targets() -> None:
    """Skeptic R2 Minor (mutant R2f): clip_qc_masked / driving_target_masked rows must not train the plan heads."""
    torch = _torch()
    if torch is None:
        skip_check("check_qc_masked_rows_zero_plan_targets", "torch not installed")
        return
    from python.train.plan_labels import attach_plan_targets
    from python.train.scene_net import SceneNet, labels_for_row, scene_loss
    from python.train.train_scene import _as_target, _prediction_at

    tt = np.linspace(0.0, 14.0, 141)
    rows = _make_straight_rows(tt, speed_mps=9.0)
    for j, r in enumerate(rows):
        r["i"] = j
        r["t"] = float(tt[j])
    train_rows = [dict(r) for r in rows]
    attach_plan_targets(rows, train_rows)

    torch.manual_seed(3)
    net = SceneNet(plan_head=True).eval()
    strip = _plan_strip(torch, 1)
    with torch.no_grad():
        pred, _ = net(strip, 0.2, net.initial_state(batch=1))
    one = _prediction_at(pred, 0) if pred.plan_traj is not None and pred.plan_traj.dim() == 3 else pred

    def plan_loss_of(row: dict) -> tuple[dict, float]:
        lab = labels_for_row(row)
        assert "plan_mask" in lab and "plan_action_valid" in lab, sorted(lab)
        with torch.no_grad():
            loss = scene_loss(one, _as_target(lab, "cpu"))
        return lab, float(loss["plan"].detach())

    # Positive control: unmasked row keeps valid plan targets and a nonzero plan loss.
    lab_ok, loss_ok = plan_loss_of(dict(train_rows[0]))
    assert float(np.asarray(lab_ok["plan_mask"]).sum()) > 0.0, lab_ok["plan_mask"]
    assert float(np.asarray(lab_ok["plan_action_valid"]).sum()) > 0.0, lab_ok["plan_action_valid"]
    assert loss_ok > 0.0, loss_ok

    for flag in ("clip_qc_masked", "driving_target_masked"):
        row = dict(train_rows[0])
        row[flag] = True
        lab, loss = plan_loss_of(row)
        pm = np.asarray(lab["plan_mask"])
        pav = np.asarray(lab["plan_action_valid"])
        assert pm.shape == np.asarray(lab_ok["plan_mask"]).shape and np.all(pm == 0.0), (flag, pm)
        assert pav.shape == (2,) and np.all(pav == 0.0), (flag, pav)
        assert loss == 0.0, (flag, loss)
    print("check_qc_masked_rows_zero_plan_targets OK")


def main() -> None:
    check_horizon_grid()
    check_ego_frame_straight_and_turn()
    check_short_tail_nan_gap_and_edge_clips()
    check_curvature_accel_and_lookahead_targets()
    check_scenenet_plan_head_forward_and_grads()
    check_default_off_bit_exact_and_safety()
    check_mutant_killers_m04_m13_m14()
    check_plan_curvature_uses_step0_speed()
    check_epoch_ckpt_plan_roundtrip()
    check_plan_head_cli_and_loss()
    check_plan_label_input_guards()
    check_qc_masked_rows_zero_plan_targets()
    print("ALL op_plan_action_head CHECKS PASSED")


if __name__ == "__main__":
    main()
