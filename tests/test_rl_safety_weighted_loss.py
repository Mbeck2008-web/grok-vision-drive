"""Comprehensive tests for python.rl.safety_weighted_loss."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import pytest
import torch

from python.rl.safety_weighted_loss import (
    SafetyWeightedDPOLoss,
    SafetyWeightedLossConfig,
    SafetyWeightedLossOutput,
    comfort_jerk_loss,
    dpo_preference_loss,
    lead_car_safety_loss,
    trajectory_imitation_loss,
)

CLIP015_STATE_PATH = Path("/workspace/rv-preview/v2src/clip015/state.jsonl")

# Embedded snapshot from real clip015 around frame 184-185 (GVD ego frame: x=lat right, y=lon fwd)
# Ensures CI always exercises the exact clip015 f185 geometry even without /workspace/rv-preview.
CLIP015_F185_SNAPSHOT = {
    "dt": 0.1,
    "ego_speed_mps": 2.165,
    "lead_lon_m": 11.33,
    "lead_lat_m": 0.38,
    "lead_speed_moving_mps": 1.89,
    "lead_speed_stopped_mps": 0.0,
    # Next 15 steps (~1.5s at 0.1s) of GT-like safe trajectory in ego frame (x=lat, y=lon)
    "safe_lon_m": [
        0.217, 0.434, 0.651, 0.868, 1.085,
        1.303, 1.522, 1.744, 1.966, 2.188,
        2.416, 2.647, 2.890, 3.134, 3.378,
    ],
    "safe_lat_m": [
        0.000, 0.001, 0.001, 0.002, 0.003,
        0.004, 0.005, 0.007, 0.008, 0.010,
        0.012, 0.015, 0.018, 0.021, 0.024,
    ],
}


# ---------------------------------------------------------------------------
# 1. Config validation
# ---------------------------------------------------------------------------


def test_config_defaults_valid() -> None:
    cfg = SafetyWeightedLossConfig()
    assert cfg.dt == pytest.approx(0.1)
    assert cfg.lat_axis == 0
    assert cfg.lon_axis == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt": 0.0},
        {"dt": -0.1},
        {"dt": float("nan")},
        {"dt": float("inf")},
        {"dt": True},
        {"lat_axis": 0, "lon_axis": 0},
        {"lat_axis": -1},
        {"lon_axis": True},
        {"imitation_weight": -0.1},
        {"dpo_weight": -1.0},
        {"lead_safety_weight": -0.01},
        {"comfort_weight": -0.5},
        {"imitation_loss_type": "l1"},
        {"imitation_huber_delta": 0.0},
        {"dpo_beta": 0.0},
        {"dpo_beta": -0.5},
        {"safety_gap_weight_scale": -0.1},
        {"min_gap_m": -1.0},
        {"time_headway_s": -0.2},
        {"decel_comfort_mps2": 0.0},
        {"ttc_threshold_s": 0.0},
        {"stopped_lead_speed_mps": -0.1},
        {"stopped_lead_multiplier": 0.5},
        {"stopping_penetration_weight": -1.0},
        {"ttc_penetration_weight": -1.0},
        {"corridor_half_width_m": 0.0},
        {"a_lat_limit_mps2": 0.0},
        {"a_lon_limit_mps2": -1.0},
        {"j_lat_limit_mps3": 0.0},
        {"j_lon_limit_mps3": float("nan")},
        {"accel_excess_weight": -0.1},
        {"jerk_excess_weight": -0.1},
        {"accel_l2_weight": -0.1},
        {"jerk_l2_weight": -0.1},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SafetyWeightedLossConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. Lead-car stopping-distance & TTC penetration penalty
# ---------------------------------------------------------------------------


def test_lead_car_analytic_stopping_distance_and_ttc() -> None:
    cfg = SafetyWeightedLossConfig(
        dt=0.5,
        min_gap_m=4.0,
        time_headway_s=1.0,
        decel_comfort_mps2=2.0,
        ttc_threshold_s=2.0,
        stopped_lead_speed_mps=0.5,
        stopped_lead_multiplier=2.0,
        stopping_penetration_weight=1.0,
        ttc_penetration_weight=1.0,
    )
    # Single step: lon=2.0m in dt=0.5s => v_lon=4.0 m/s
    # d_req = 4.0 + 1.0*4.0 + 4.0^2 / (2*2.0) = 4 + 4 + 4 = 12.0 m
    # lead_lon = 10.0m, lead_speed = 0.0 (stopped => mult=2.0)
    # clearance = 10.0 - 2.0 = 8.0 m
    # stop_pen = 12.0 - 8.0 = 4.0 m -> 16.0
    # v_close = 4.0 m/s, ttc_deficit = relu(2.0*4.0 - 8.0) = 0.0
    pred = torch.tensor([[[0.0, 2.0]]], dtype=torch.float64)
    lead_lon = torch.tensor([10.0], dtype=torch.float64)
    lead_spd = torch.tensor([0.0], dtype=torch.float64)

    loss, m = lead_car_safety_loss(pred, lead_lon, lead_speed=lead_spd, config=cfg)
    assert loss.item() == pytest.approx(2.0 * 16.0, rel=1e-6)
    assert m["lead_stopping_penetration_m"] == pytest.approx(4.0, rel=1e-6)
    assert m["lead_ttc_deficit_m"] == pytest.approx(0.0, abs=1e-9)
    assert m["lead_min_clearance_m"] == pytest.approx(8.0, rel=1e-6)
    assert m["lead_min_ttc_s"] == pytest.approx(2.0, rel=1e-6)

    # Now closer lead_lon = 7.0m => clearance = 5.0m, ttc_deficit = 8.0 - 5.0 = 3.0m
    # stop_pen = 12.0 - 5.0 = 7.0m
    lead_lon2 = torch.tensor([7.0], dtype=torch.float64)
    loss2, m2 = lead_car_safety_loss(pred, lead_lon2, lead_speed=lead_spd, config=cfg)
    assert loss2.item() == pytest.approx(2.0 * (7.0**2 + 3.0**2), rel=1e-6)
    assert m2["lead_ttc_deficit_m"] == pytest.approx(3.0, rel=1e-6)
    assert m2["lead_min_ttc_s"] == pytest.approx(5.0 / 4.0, rel=1e-6)


def test_lead_car_stopped_multiplier_vs_moving() -> None:
    cfg = SafetyWeightedLossConfig(
        dt=0.5,
        min_gap_m=4.0,
        time_headway_s=1.0,
        decel_comfort_mps2=2.0,
        ttc_threshold_s=2.0,
        stopped_lead_speed_mps=0.5,
        stopped_lead_multiplier=2.5,
        stopping_penetration_weight=1.0,
        ttc_penetration_weight=0.0,
    )
    # Use explicit per-step [B, T] lead_lon so clearance is identical for stopped vs moving
    pred = torch.tensor([[[0.0, 2.0]]], dtype=torch.float64)
    lead_lon_per_step = torch.tensor([[10.0]], dtype=torch.float64)

    loss_stopped, _ = lead_car_safety_loss(
        pred, lead_lon_per_step, lead_speed=torch.tensor([0.0], dtype=torch.float64), config=cfg
    )
    loss_moving, _ = lead_car_safety_loss(
        pred, lead_lon_per_step, lead_speed=torch.tensor([2.0], dtype=torch.float64), config=cfg
    )
    assert loss_stopped.item() == pytest.approx(2.5 * loss_moving.item(), rel=1e-6)


def test_lead_car_moving_propagation_over_horizon() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.5, min_gap_m=4.0, time_headway_s=1.0, decel_comfort_mps2=3.0)
    # Ego moves at 6 m/s (lon = 3, 6, 9, 12)
    pred = torch.tensor([[[0.0, 3.0], [0.0, 6.0], [0.0, 9.0], [0.0, 12.0]]])
    lead_lon = torch.tensor([12.0])
    # Stopped lead car => ego collides at step 3 (lon=12)
    loss_static, _ = lead_car_safety_loss(
        pred, lead_lon, lead_speed=torch.tensor([0.0]), config=cfg
    )
    # Moving lead car at 10 m/s pulls away: l_lon_t = 17, 22, 27, 32 -> huge clearance!
    loss_fast_lead, m_fast = lead_car_safety_loss(
        pred, lead_lon, lead_speed=torch.tensor([10.0]), config=cfg
    )
    assert loss_static.item() > 50.0
    assert loss_fast_lead.item() < loss_static.item()
    assert m_fast["lead_min_clearance_m"] > 10.0


def test_lead_car_behind_ego_filtered_out() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1)
    pred = torch.tensor([[[0.0, 1.0], [0.0, 2.0]], [[0.0, 1.0], [0.0, 2.0]]])
    # One actor at 0.0 (at ego) and one at -8.0 (behind ego)
    lead_lon = torch.tensor([0.0, -8.0])
    loss, m = lead_car_safety_loss(pred, lead_lon, config=cfg)
    assert loss.item() == 0.0
    assert m["lead_active_steps"] == 0.0


def test_lead_car_lateral_corridor_gating() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, corridor_half_width_m=2.0)
    pred = torch.tensor([[[0.0, 2.0], [0.0, 4.0]]])
    lead_lon = torch.tensor([5.0])
    # Adjacent lane at +3.5m => outside corridor (|0 - 3.5| >= 2.0) => zero loss
    loss_adj, m_adj = lead_car_safety_loss(
        pred, lead_lon, lead_lat=torch.tensor([3.5]), config=cfg
    )
    assert loss_adj.item() == 0.0
    assert m_adj["lead_active_steps"] == 0.0

    # Same lane at +0.5m => inside corridor (|0 - 0.5| < 2.0) => positive loss
    loss_same, m_same = lead_car_safety_loss(
        pred, lead_lon, lead_lat=torch.tensor([0.5]), config=cfg
    )
    assert loss_same.item() > 0.0
    assert m_same["lead_active_steps"] == 2.0


def test_lead_car_masks_and_axis_swap_and_4d_traj() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, lat_axis=1, lon_axis=0)
    # D=4 trajectory (lon, lat, yaw, speed)
    pred = torch.tensor([[[2.0, 0.0, 0.1, 20.0], [4.0, 0.0, 0.1, 20.0]]])
    lead_lon = torch.tensor([5.0])
    # Masked out via lead_valid=False
    loss_inv, m_inv = lead_car_safety_loss(
        pred, lead_lon, lead_valid=torch.tensor([False]), config=cfg
    )
    assert loss_inv.item() == 0.0
    assert m_inv["lead_active_steps"] == 0.0

    # Masked out via plan_mask=[True, False] -> only step 0 active
    loss_pm, m_pm = lead_car_safety_loss(
        pred, lead_lon, plan_mask=torch.tensor([[1.0, 0.0]]), config=cfg
    )
    assert loss_pm.item() > 0.0
    assert m_pm["lead_active_steps"] == 1.0


def test_lead_car_negative_speed_clamped_to_zero() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.2)
    pred = torch.tensor([[[0.0, 1.0], [0.0, 2.0]]])
    lead_lon = torch.tensor([8.0])
    loss_zero, _ = lead_car_safety_loss(pred, lead_lon, lead_speed=torch.tensor([0.0]), config=cfg)
    loss_neg, _ = lead_car_safety_loss(pred, lead_lon, lead_speed=torch.tensor([-5.0]), config=cfg)
    assert loss_neg.item() == pytest.approx(loss_zero.item(), rel=1e-6)


# ---------------------------------------------------------------------------
# 3. Comfort / jerk regularization
# ---------------------------------------------------------------------------


def test_comfort_constant_velocity_is_zero() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1)
    t = torch.arange(1, 11, dtype=torch.float64) * 0.1
    # Constant velocity: v_lat=0.5, v_lon=5.0
    pred = torch.stack((0.5 * t, 5.0 * t), dim=-1).unsqueeze(0)
    loss, m = comfort_jerk_loss(pred, config=cfg)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    assert m["a_lat_rms"] == pytest.approx(0.0, abs=1e-12)
    assert m["a_lon_rms"] == pytest.approx(0.0, abs=1e-12)
    assert m["j_lat_rms"] == pytest.approx(0.0, abs=1e-12)
    assert m["j_lon_rms"] == pytest.approx(0.0, abs=1e-12)


def test_comfort_constant_accel_analytic() -> None:
    dt = 0.2
    cfg = SafetyWeightedLossConfig(
        dt=dt,
        a_lat_limit_mps2=1.0,
        a_lon_limit_mps2=2.0,
        accel_excess_weight=1.0,
        jerk_excess_weight=1.0,
        accel_l2_weight=0.5,
        jerk_l2_weight=0.5,
    )
    # Discrete constant accel: v[k] = a * (k + 1) * dt, pos[k] = sum_{i<=k} v[i] * dt
    a_lat_true = 1.5  # excess = 0.5
    a_lon_true = 3.0  # excess = 1.0
    v_lat = torch.tensor([a_lat_true * (k + 1) * dt for k in range(6)], dtype=torch.float64)
    v_lon = torch.tensor([a_lon_true * (k + 1) * dt for k in range(6)], dtype=torch.float64)
    pos = torch.stack((torch.cumsum(v_lat * dt, dim=0), torch.cumsum(v_lon * dt, dim=0)), dim=-1)
    pred = pos.unsqueeze(0)

    loss, m = comfort_jerk_loss(pred, config=cfg)
    assert m["a_lat_rms"] == pytest.approx(a_lat_true, rel=1e-6)
    assert m["a_lon_rms"] == pytest.approx(a_lon_true, rel=1e-6)
    assert m["j_lat_rms"] == pytest.approx(0.0, abs=1e-10)
    assert m["j_lon_rms"] == pytest.approx(0.0, abs=1e-10)
    expected_excess = 0.5**2 + 1.0**2
    expected_l2 = 1.5**2 + 3.0**2
    assert m["accel_excess_loss"] == pytest.approx(expected_excess, rel=1e-6)
    assert m["accel_l2_loss"] == pytest.approx(expected_l2, rel=1e-6)
    assert loss.item() == pytest.approx(expected_excess + 0.5 * expected_l2, rel=1e-6)


def test_comfort_jerk_and_init_vel_and_mask_gap() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, a_lat_limit_mps2=2.0, j_lat_limit_mps3=2.0)
    # High-jerk zigzag lateral trajectory
    pred = torch.tensor([[[0.0, 0.5], [0.5, 1.0], [-0.5, 1.5], [0.5, 2.0]]], dtype=torch.float64)
    loss_jerky, m_jerky = comfort_jerk_loss(pred, config=cfg)
    assert m_jerky["j_lat_rms"] > 10.0
    assert m_jerky["jerk_excess_loss"] > 0.0
    assert loss_jerky.item() > 0.0

    # With init_vel on T=1: computes step-0 accel cleanly
    p1 = torch.tensor([[[0.0, 0.5]]], dtype=torch.float64)  # v_lon = 5.0
    init_v = torch.tensor([[0.0, 1.0]], dtype=torch.float64)  # a_lon = (5-1)/0.1 = 40.0
    loss_iv, m_iv = comfort_jerk_loss(p1, init_vel=init_v, config=cfg)
    assert m_iv["a_lon_rms"] == pytest.approx(40.0, rel=1e-6)
    assert m_iv["j_lon_rms"] == 0.0
    assert loss_iv.item() > 0.0

    # Mask gap breaks derivative across invalid middle waypoint
    p_gap = torch.tensor(
        [[[0.0, 0.5], [0.0, 1.0], [99.0, 99.0], [0.0, 2.0], [0.0, 2.5]]], dtype=torch.float64
    )
    mask = torch.tensor([[True, True, False, True, True]])
    loss_gap, m_gap = comfort_jerk_loss(p_gap, plan_mask=mask, config=cfg)
    # Only step (0->1) acceleration is valid, and it is 0.0!
    assert m_gap["a_lat_rms"] == pytest.approx(0.0, abs=1e-12)
    assert m_gap["a_lon_rms"] == pytest.approx(0.0, abs=1e-12)
    assert loss_gap.item() == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Imitation loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["mse", "smooth_l1", "huber"])
def test_imitation_loss_types_and_mask(loss_type: str) -> None:
    cfg = SafetyWeightedLossConfig(imitation_loss_type=loss_type, imitation_huber_delta=1.0)
    pred = torch.tensor([[[1.0, 2.0], [100.0, 200.0]]], dtype=torch.float64)
    targ = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]], dtype=torch.float64)
    mask = torch.tensor([[True, False]])
    loss, m = trajectory_imitation_loss(pred, targ, plan_mask=mask, config=cfg)
    assert m["imitation_valid_steps"] == 1.0
    # Error on step 0 is (1.0, 0.0): mse=(1+0)/2=0.5, smooth_l1/huber(delta=1)=(0.5+0)/2=0.25
    expected = 0.5 if loss_type == "mse" else 0.25
    assert loss.item() == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 5. DPO preference loss (log-prob & trajectory-energy + safety weighting)
# ---------------------------------------------------------------------------


def test_dpo_logprob_mode_analytic_and_safety_gap_weighting() -> None:
    cfg = SafetyWeightedLossConfig(dpo_beta=0.5, safety_gap_weight_scale=2.0)
    pc = torch.tensor([-1.0, -3.0], dtype=torch.float64)
    pr = torch.tensor([-2.0, -1.0], dtype=torch.float64)
    rc = torch.tensor([-1.5, -1.5], dtype=torch.float64)
    rr = torch.tensor([-1.5, -1.5], dtype=torch.float64)
    # margins: [+1.0, -2.0], logits: [+0.5, -1.0]
    l0 = -torch.nn.functional.logsigmoid(torch.tensor(0.5, dtype=torch.float64)).item()
    l1 = -torch.nn.functional.logsigmoid(torch.tensor(-1.0, dtype=torch.float64)).item()

    loss_unw, m_unw = dpo_preference_loss(
        policy_chosen_logps=pc,
        policy_rejected_logps=pr,
        ref_chosen_logps=rc,
        ref_rejected_logps=rr,
        config=cfg,
    )
    assert loss_unw.item() == pytest.approx(0.5 * (l0 + l1), rel=1e-6)
    assert m_unw["dpo_accuracy"] == pytest.approx(0.5)
    assert m_unw["dpo_margin_mean"] == pytest.approx(-0.5)

    # Sample 1 has huge safety gap (rejected overshot stopped car: cost 5.0 vs chosen 0.0 -> w1 = 1 + 2*5 = 11)
    # Sample 0 has zero gap (w0 = 1)
    loss_w, _ = dpo_preference_loss(
        policy_chosen_logps=pc,
        policy_rejected_logps=pr,
        ref_chosen_logps=rc,
        ref_rejected_logps=rr,
        chosen_safety_cost=torch.tensor([0.0, 0.0], dtype=torch.float64),
        rejected_safety_cost=torch.tensor([0.0, 5.0], dtype=torch.float64),
        config=cfg,
    )
    assert loss_w.item() == pytest.approx((1.0 * l0 + 11.0 * l1) / 12.0, rel=1e-6)
    assert loss_w.item() > loss_unw.item()


def test_dpo_trajectory_energy_mode_pushes_toward_chosen() -> None:
    cfg = SafetyWeightedLossConfig(dpo_beta=1.0)
    chosen = torch.tensor([[[0.0, 1.0], [0.0, 2.0]]], dtype=torch.float64)
    rejected = torch.tensor([[[0.0, 5.0], [0.0, 10.0]]], dtype=torch.float64)
    ref = 0.5 * (chosen + rejected)
    policy = (0.5 * (chosen + rejected)).clone().detach().requires_grad_(True)

    loss, m = dpo_preference_loss(
        policy_traj=policy,
        chosen_traj=chosen,
        rejected_traj=rejected,
        ref_traj=ref,
        config=cfg,
    )
    loss.backward()
    assert policy.grad is not None
    # Negative gradient step should decrease lon (move from 3,6 toward chosen 1,2, away from 5,10)
    assert (policy.grad[0, :, 1] > 0.0).all()
    assert m["dpo_margin_mean"] == pytest.approx(0.0, abs=1e-9)


def test_dpo_input_validation_errors() -> None:
    t = torch.zeros((2, 3, 2))
    lp = torch.zeros((2,))
    with pytest.raises(ValueError):
        dpo_preference_loss()
    with pytest.raises(ValueError):
        dpo_preference_loss(policy_chosen_logps=lp, policy_rejected_logps=lp, policy_traj=t, chosen_traj=t, rejected_traj=t)
    with pytest.raises(ValueError):
        dpo_preference_loss(policy_chosen_logps=lp)
    with pytest.raises(ValueError):
        dpo_preference_loss(policy_chosen_logps=lp, policy_rejected_logps=lp, ref_chosen_logps=lp)
    with pytest.raises(ValueError):
        dpo_preference_loss(policy_traj=t, chosen_traj=t)
    with pytest.raises(ValueError):
        dpo_preference_loss(policy_chosen_logps=lp, policy_rejected_logps=lp, chosen_safety_cost=lp)


# ---------------------------------------------------------------------------
# 6. Composable SafetyWeightedDPOLoss module
# ---------------------------------------------------------------------------


def test_composable_module_exact_weighted_sum_and_as_dict() -> None:
    cfg = SafetyWeightedLossConfig(
        imitation_weight=1.5,
        dpo_weight=0.8,
        lead_safety_weight=2.5,
        comfort_weight=0.4,
    )
    mod = SafetyWeightedDPOLoss(cfg)
    pred = torch.tensor([[[0.2, 2.0], [0.5, 4.5], [0.1, 7.5]]], dtype=torch.float64, requires_grad=True)
    targ = torch.tensor([[[0.0, 1.5], [0.0, 3.0], [0.0, 4.5]]], dtype=torch.float64)
    rej = torch.tensor([[[0.0, 4.0], [0.0, 8.0], [0.0, 12.0]]], dtype=torch.float64)
    lead_lon = torch.tensor([8.0], dtype=torch.float64)

    out = mod(
        pred,
        target_traj=targ,
        lead_lon=lead_lon,
        lead_speed=torch.tensor([0.0], dtype=torch.float64),
        chosen_traj=targ,
        rejected_traj=rej,
    )
    assert isinstance(out, SafetyWeightedLossOutput)
    expected_total = (
        1.5 * out.imitation + 0.8 * out.dpo + 2.5 * out.lead_safety + 0.4 * out.comfort
    )
    assert out.total.item() == pytest.approx(expected_total.item(), rel=1e-9)
    d = out.as_dict()
    assert set(d.keys()) == {"total", "imitation", "dpo", "lead_safety", "comfort", "metrics"}
    out.total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# 7. Gradcheck, NaN/Inf backward safety, extreme values, edge cases
# ---------------------------------------------------------------------------


def test_gradcheck_all_components_float64() -> None:
    cfg = SafetyWeightedLossConfig(
        dt=0.2,
        imitation_loss_type="mse",
        imitation_weight=1.0,
        dpo_weight=1.0,
        lead_safety_weight=1.0,
        comfort_weight=1.0,
        a_lat_limit_mps2=0.5,
        a_lon_limit_mps2=0.5,
        j_lat_limit_mps3=0.5,
        j_lon_limit_mps3=0.5,
    )
    mod = SafetyWeightedDPOLoss(cfg)
    # Pick smooth interior points away from ReLU kinks
    pred = torch.tensor(
        [[[0.15, 1.8], [0.42, 3.9], [0.11, 6.4], [0.35, 9.2]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    targ = torch.tensor(
        [[[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]]],
        dtype=torch.float64,
    )
    rej = torch.tensor(
        [[[0.5, 3.0], [0.5, 6.0], [0.5, 9.0], [0.5, 12.0]]],
        dtype=torch.float64,
    )
    lead_lon = torch.tensor([10.0], dtype=torch.float64)
    lead_spd = torch.tensor([0.0], dtype=torch.float64)

    assert torch.autograd.gradcheck(
        lambda x: mod(
            x,
            target_traj=targ,
            lead_lon=lead_lon,
            lead_speed=lead_spd,
            chosen_traj=targ,
            rejected_traj=rej,
        ).total,
        (pred,),
        eps=1e-6,
        atol=1e-4,
    )


def test_nan_inf_inputs_have_finite_forward_and_backward() -> None:
    mod = SafetyWeightedDPOLoss()
    pred = torch.tensor(
        [
            [[0.0, 1.0], [float("nan"), 2.0], [0.1, float("inf")], [0.2, 4.0]],
            [[float("-inf"), 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targ = torch.tensor(
        [
            [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, float("nan")]],
            [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]],
        ],
        dtype=torch.float32,
    )
    rej = targ + 2.0
    lead_lon = torch.tensor([6.0, float("nan")])
    lead_spd = torch.tensor([0.0, float("inf")])
    lead_lat = torch.tensor([0.1, float("-inf")])
    init_vel = torch.tensor([[0.0, 2.0], [float("nan"), 2.0]])

    out = mod(
        pred,
        target_traj=targ,
        lead_lon=lead_lon,
        lead_speed=lead_spd,
        lead_lat=lead_lat,
        init_vel=init_vel,
        chosen_traj=targ,
        rejected_traj=rej,
        safety_weights=torch.tensor([1.0, float("nan")]),
    )
    assert torch.isfinite(out.total)
    out.total.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all(), f"Non-finite grad: {pred.grad}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1e15, 1e30])
def test_extreme_values_no_overflow(dtype: torch.dtype, scale: float) -> None:
    mod = SafetyWeightedDPOLoss()
    pred = torch.tensor(
        [[[scale, scale], [-scale, scale], [0.0, scale]]],
        dtype=dtype,
        requires_grad=True,
    )
    targ = torch.zeros_like(pred)
    out = mod(
        pred,
        target_traj=targ,
        lead_lon=torch.tensor([scale], dtype=dtype),
        lead_speed=torch.tensor([0.0], dtype=dtype),
    )
    assert torch.isfinite(out.total)
    out.total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("shape", [(0, 5, 2), (2, 0, 2), (2, 1, 2), (2, 2, 2), (2, 3, 2)])
def test_edge_case_shapes_and_all_false_masks(shape: tuple[int, int, int]) -> None:
    mod = SafetyWeightedDPOLoss()
    bsz, steps, dim = shape
    pred = torch.ones(shape, dtype=torch.float32, requires_grad=True)
    targ = torch.zeros(shape, dtype=torch.float32)
    mask = torch.zeros((bsz, steps), dtype=torch.bool)
    lead_lon = torch.full((bsz,), 5.0, dtype=torch.float32)
    lead_valid = torch.zeros((bsz,), dtype=torch.bool)

    out = mod(
        pred,
        target_traj=targ,
        plan_mask=mask,
        lead_lon=lead_lon,
        lead_valid=lead_valid,
        chosen_traj=targ,
        rejected_traj=targ + 1.0,
    )
    assert out.total.item() == 0.0
    out.total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# 8. Real clip015 f185 stopped-lead-car verification & optimization prove
# ---------------------------------------------------------------------------


def test_clip015_f185_snapshot_overshoot_vs_safe_and_optimization_prove() -> None:
    snap = CLIP015_F185_SNAPSHOT
    dt = snap["dt"]
    steps = 25  # 2.5 s horizon at 10 Hz
    cfg = SafetyWeightedLossConfig(
        dt=dt,
        imitation_weight=0.0,
        dpo_weight=1.0,
        lead_safety_weight=2.0,
        comfort_weight=0.5,
        min_gap_m=4.0,
        time_headway_s=1.0,
        decel_comfort_mps2=3.0,
        ttc_threshold_s=2.5,
        stopped_lead_multiplier=2.0,
    )
    mod = SafetyWeightedDPOLoss(cfg)
    t_grid = torch.arange(1, steps + 1, dtype=torch.float32) * dt

    # Ego approaching stopped lead car at 11.33m (clip015 f185 geometry) at v0=5.5 m/s:
    # - overshoot_traj: fails to brake -> reaches 13.75m (-2.42m collision!)
    # - safe_traj: smooth -2.5 m/s^2 braking -> stops safely >5m behind lead car
    v0 = 5.5
    overshoot_lon = v0 * t_grid
    overshoot_traj = torch.stack((torch.zeros_like(overshoot_lon), overshoot_lon), dim=-1).unsqueeze(0)

    safe_v = (v0 - 2.5 * t_grid).clamp(min=0.0)
    safe_lon = torch.cumsum(safe_v * dt, dim=0)
    safe_traj = torch.stack((torch.zeros_like(safe_lon), safe_lon), dim=-1).unsqueeze(0)

    lead_lon = torch.tensor([snap["lead_lon_m"]], dtype=torch.float32)
    lead_lat = torch.tensor([snap["lead_lat_m"]], dtype=torch.float32)
    lead_spd = torch.tensor([snap["lead_speed_stopped_mps"]], dtype=torch.float32)
    init_vel = torch.tensor([[0.0, v0]], dtype=torch.float32)

    out_safe = mod(
        safe_traj,
        lead_lon=lead_lon,
        lead_lat=lead_lat,
        lead_speed=lead_spd,
        init_vel=init_vel,
        chosen_traj=safe_traj,
        rejected_traj=overshoot_traj,
    )
    out_over = mod(
        overshoot_traj,
        lead_lon=lead_lon,
        lead_lat=lead_lat,
        lead_speed=lead_spd,
        init_vel=init_vel,
        chosen_traj=safe_traj,
        rejected_traj=overshoot_traj,
    )
    assert out_over.lead_safety.item() > 100.0
    assert out_safe.lead_safety.item() < out_over.lead_safety.item() * 0.05
    assert out_over.metrics["lead_min_clearance_m"] < 0.0  # collided/overshot!

    # Optimization prove: optimize a smooth lat/lon action command starting at overshoot (0, 0)
    a_cmd = torch.zeros((2,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([a_cmd], lr=0.1)
    initial_safety = out_over.lead_safety.item()
    for _ in range(80):
        opt.zero_grad()
        v_lat = a_cmd[0] * t_grid
        v_lon = (v0 + a_cmd[1] * t_grid).clamp(min=0.0)
        pred = torch.stack(
            (torch.cumsum(v_lat * dt, dim=0), torch.cumsum(v_lon * dt, dim=0)), dim=-1
        ).unsqueeze(0)
        res = mod(
            pred,
            lead_lon=lead_lon,
            lead_lat=lead_lat,
            lead_speed=lead_spd,
            init_vel=init_vel,
            chosen_traj=safe_traj,
            rejected_traj=overshoot_traj,
            chosen_safety_cost=torch.tensor([out_safe.lead_safety.item()]),
            rejected_safety_cost=torch.tensor([initial_safety]),
        )
        res.total.backward()
        opt.step()

    with torch.no_grad():
        v_lat_f = a_cmd[0] * t_grid
        v_lon_f = (v0 + a_cmd[1] * t_grid).clamp(min=0.0)
        pred_f = torch.stack(
            (torch.cumsum(v_lat_f * dt, dim=0), torch.cumsum(v_lon_f * dt, dim=0)), dim=-1
        ).unsqueeze(0)
    final = mod(
        pred_f,
        lead_lon=lead_lon,
        lead_lat=lead_lat,
        lead_speed=lead_spd,
        init_vel=init_vel,
        chosen_traj=safe_traj,
        rejected_traj=overshoot_traj,
    )
    assert final.metrics["lead_min_clearance_m"] >= 4.0  # stopped safely behind lead car!
    assert final.lead_safety.item() < initial_safety * 0.05  # >95% safety-loss reduction
    assert final.metrics["a_lat_rms"] < 0.5
    assert final.metrics["a_lon_rms"] < 3.0


def test_clip015_real_file_readonly_if_present() -> None:
    if not CLIP015_STATE_PATH.is_file():
        pytest.skip("real clip015 not mounted in this environment")

    from python.collect.signal_labels import world_to_ego

    rows = [json.loads(line) for line in CLIP015_STATE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 200
    # Frame 184 has the nearest traffic poll right before frame 185 (traffic polled every 3 frames)
    r184 = rows[184]
    r185 = rows[185]
    ego184 = r184["ego"]
    lead = next(tr for tr in r184["traffic"] if tr["name"] == "gvd_traffic_0")
    lx, ly = world_to_ego((lead["pos"][0], lead["pos"][1]), ego184["pos"], ego184["dir"])
    assert ly > 5.0 and abs(lx) < 2.0

    # Build real GT future trajectory from frame 185 (next 15 frames)
    ego185 = r185["ego"]
    gt_pts = []
    for idx in range(186, 201):
        p = world_to_ego((rows[idx]["ego"]["pos"][0], rows[idx]["ego"]["pos"][1]), ego185["pos"], ego185["dir"])
        gt_pts.append([p[0], p[1]])
    gt_traj = torch.tensor([gt_pts], dtype=torch.float32)

    # Synthesize an overshooting prediction on the real frame-185 geometry
    over_pts = [[0.0, 1.05 * (k + 1)] for k in range(15)]
    over_traj = torch.tensor([over_pts], dtype=torch.float32)

    mod = SafetyWeightedDPOLoss()
    l_gt, m_gt = lead_car_safety_loss(
        gt_traj,
        torch.tensor([ly], dtype=torch.float32),
        lead_speed=torch.tensor([0.0], dtype=torch.float32),
        lead_lat=torch.tensor([lx], dtype=torch.float32),
    )
    l_over, m_over = lead_car_safety_loss(
        over_traj,
        torch.tensor([ly], dtype=torch.float32),
        lead_speed=torch.tensor([0.0], dtype=torch.float32),
        lead_lat=torch.tensor([lx], dtype=torch.float32),
    )
    assert m_over["lead_min_clearance_m"] < 0.0
    assert m_gt["lead_min_clearance_m"] > 1.0
    assert l_over.item() > l_gt.item() * 5.0
    out = mod(gt_traj, target_traj=gt_traj, lead_lon=torch.tensor([ly], dtype=torch.float32))
    assert torch.isfinite(out.total)


def test_cpu_throughput_fast() -> None:
    mod = SafetyWeightedDPOLoss()
    pred = torch.randn((32, 33, 4), dtype=torch.float32, requires_grad=True)
    targ = torch.randn((32, 33, 4), dtype=torch.float32)
    rej = torch.randn((32, 33, 4), dtype=torch.float32)
    lead_lon = torch.full((32,), 15.0)
    lead_spd = torch.zeros((32,))
    t0 = time.perf_counter()
    for _ in range(20):
        out = mod(
            pred,
            target_traj=targ,
            lead_lon=lead_lon,
            lead_speed=lead_spd,
            chosen_traj=targ,
            rejected_traj=rej,
        )
        out.total.backward()
        pred.grad.zero_()
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Too slow on CPU: {elapsed:.3f}s for 20 forward+backward passes"


def test_shape_and_mask_validation_errors() -> None:
    pred = torch.zeros((2, 4, 2))
    with pytest.raises(ValueError):
        trajectory_imitation_loss(torch.zeros((4, 2)), pred)
    with pytest.raises(ValueError):
        trajectory_imitation_loss(torch.zeros((2, 4, 1)), torch.zeros((2, 4, 1)))
    with pytest.raises(ValueError):
        trajectory_imitation_loss(pred, torch.zeros((2, 3, 2)))
    with pytest.raises(ValueError):
        trajectory_imitation_loss(pred, pred, plan_mask=torch.ones((2, 3)))
    with pytest.raises(ValueError):
        lead_car_safety_loss(pred, torch.ones((2, 3)))
    with pytest.raises(ValueError):
        lead_car_safety_loss(pred, torch.ones((2,)), lead_valid=torch.ones((2, 3)))
    with pytest.raises(ValueError):
        comfort_jerk_loss(pred, init_vel=torch.ones((2, 3)))
    with pytest.raises(ValueError):
        dpo_preference_loss(
            policy_chosen_logps=torch.zeros((2,)),
            policy_rejected_logps=torch.zeros((2,)),
            safety_weights=torch.ones((3,)),
        )


def test_dpo_without_ref_and_zero_weights_and_float_masks() -> None:
    cfg = SafetyWeightedLossConfig(dpo_beta=0.5)
    pc = torch.tensor([-1.0, -2.0], requires_grad=True)
    pr = torch.tensor([-3.0, -1.0], requires_grad=True)
    loss, m = dpo_preference_loss(policy_chosen_logps=pc, policy_rejected_logps=pr, config=cfg)
    assert loss.item() > 0.0
    assert m["dpo_accuracy"] == pytest.approx(0.5)
    loss.backward()
    assert pc.grad is not None and torch.isfinite(pc.grad).all()

    # All-zero safety_weights => 0.0 loss, finite grad
    pc2 = torch.tensor([-1.0, -2.0], requires_grad=True)
    pr2 = torch.tensor([-3.0, -1.0], requires_grad=True)
    loss_z, m_z = dpo_preference_loss(
        policy_chosen_logps=pc2,
        policy_rejected_logps=pr2,
        safety_weights=torch.tensor([0.0, 0.0]),
        config=cfg,
    )
    assert loss_z.item() == 0.0
    assert m_z["dpo_accuracy"] == 0.0
    loss_z.backward()
    assert pc2.grad is not None and torch.isfinite(pc2.grad).all()

    # Float plan_mask & lead_valid with NaN treated as invalid
    pred = torch.tensor([[[0.0, 2.0], [0.0, 4.0]]], requires_grad=True)
    loss_fm, mf = lead_car_safety_loss(
        pred,
        torch.tensor([5.0]),
        plan_mask=torch.tensor([[1.0, float("nan")]]),
        lead_valid=torch.tensor([1.0]),
    )
    assert mf["lead_active_steps"] == 1.0
    assert torch.isfinite(loss_fm)


def test_composable_zero_weights_and_optional_terms() -> None:
    cfg = SafetyWeightedLossConfig(
        imitation_weight=0.0, dpo_weight=0.0, lead_safety_weight=0.0, comfort_weight=0.0
    )
    mod = SafetyWeightedDPOLoss(cfg)
    pred = torch.ones((2, 4, 2), requires_grad=True)
    out = mod(pred, target_traj=torch.zeros((2, 4, 2)), lead_lon=torch.tensor([5.0, 5.0]))
    assert out.total.item() == 0.0
    out.total.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_mutation_hardening_boundaries() -> None:
    # M18: reversing ego (v_lon < 0) uses v_fwd = 0 -> d_req == min_gap_m only
    cfg_rev = SafetyWeightedLossConfig(
        dt=0.5, min_gap_m=4.0, time_headway_s=2.0, decel_comfort_mps2=2.0,
        stopped_lead_multiplier=1.0, ttc_penetration_weight=0.0,
    )
    # lon = -1.0 => v_lon = -2.0 m/s, clearance = 2.0 - (-1.0) = 3.0m, d_req = 4.0m => pen = 1.0m
    loss_rev, m_rev = lead_car_safety_loss(
        torch.tensor([[[0.0, -1.0]]], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        lead_speed=torch.tensor([0.0], dtype=torch.float64),
        config=cfg_rev,
    )
    assert m_rev["lead_stopping_penetration_m"] == pytest.approx(1.0, rel=1e-6)
    assert loss_rev.item() == pytest.approx(1.0, rel=1e-6)

    # M22: exact boundary lead_speed == stopped_lead_speed_mps applies stopped_lead_multiplier
    cfg_bnd = SafetyWeightedLossConfig(
        dt=0.5, min_gap_m=4.0, time_headway_s=1.0, decel_comfort_mps2=2.0,
        stopped_lead_speed_mps=0.5, stopped_lead_multiplier=3.0, ttc_penetration_weight=0.0,
    )
    pred_b = torch.tensor([[[0.0, 2.0]]], dtype=torch.float64)
    lead_b = torch.tensor([[10.0]], dtype=torch.float64)
    l_eq, _ = lead_car_safety_loss(pred_b, lead_b, lead_speed=torch.tensor([0.5], dtype=torch.float64), config=cfg_bnd)
    l_hi, _ = lead_car_safety_loss(pred_b, lead_b, lead_speed=torch.tensor([0.6], dtype=torch.float64), config=cfg_bnd)
    assert l_eq.item() == pytest.approx(3.0 * l_hi.item(), rel=1e-6)

    # M26 & M28: longitudinal jerk excess and jerk L2 terms independently verified
    cfg_j = SafetyWeightedLossConfig(
        dt=0.1, j_lon_limit_mps3=2.0,
        accel_excess_weight=0.0, accel_l2_weight=0.0,
        jerk_excess_weight=1.0, jerk_l2_weight=0.0,
    )
    # Pure longitudinal jerk: lon = [0.1, 0.2, 0.5, 0.6]
    p_jlon = torch.tensor([[[0.0, 0.1], [0.0, 0.2], [0.0, 0.5], [0.0, 0.6]]], dtype=torch.float64)
    l_jex, m_jex = comfort_jerk_loss(p_jlon, config=cfg_j)
    assert m_jex["j_lon_rms"] > 10.0
    assert l_jex.item() > 0.0

    cfg_jl2 = SafetyWeightedLossConfig(
        dt=0.1, j_lon_limit_mps3=1000.0,
        accel_excess_weight=0.0, accel_l2_weight=0.0,
        jerk_excess_weight=0.0, jerk_l2_weight=0.5,
    )
    l_jl2, m_jl2 = comfort_jerk_loss(p_jlon, config=cfg_jl2)
    assert m_jl2["jerk_l2_loss"] > 0.0
    assert l_jl2.item() == pytest.approx(0.5 * m_jl2["jerk_l2_loss"], rel=1e-6)

    # M32: imitation MSE with error=2.0 distinguishes x^2 (4.0) from |x| (2.0)
    cfg_mse = SafetyWeightedLossConfig(imitation_loss_type="mse")
    l_mse, _ = trajectory_imitation_loss(
        torch.tensor([[[2.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[0.0, 0.0]]], dtype=torch.float64),
        config=cfg_mse,
    )
    assert l_mse.item() == pytest.approx(2.0, rel=1e-6)  # (2^2 + 0^2) / 2 = 2.0 (L1 would give 1.0)

    # M37: negative safety gap (chosen_cost > rejected_cost) clamped to 0 via ReLU (weight stays 1.0)
    cfg_dpo = SafetyWeightedLossConfig(dpo_beta=0.5, safety_gap_weight_scale=2.0)
    pc = torch.tensor([-1.0, -3.0], dtype=torch.float64)
    pr = torch.tensor([-2.0, -1.0], dtype=torch.float64)
    l_base, _ = dpo_preference_loss(policy_chosen_logps=pc, policy_rejected_logps=pr, config=cfg_dpo)
    l_neg_gap, _ = dpo_preference_loss(
        policy_chosen_logps=pc,
        policy_rejected_logps=pr,
        chosen_safety_cost=torch.tensor([5.0, 0.0], dtype=torch.float64),
        rejected_safety_cost=torch.tensor([0.0, 0.0], dtype=torch.float64),
        config=cfg_dpo,
    )
    assert l_neg_gap.item() == pytest.approx(l_base.item(), rel=1e-6)

    # M38: negative safety_weights clamped to 0.0 so negative sample is ignored
    l_neg_sw, _ = dpo_preference_loss(
        policy_chosen_logps=pc,
        policy_rejected_logps=pr,
        safety_weights=torch.tensor([-5.0, 1.0], dtype=torch.float64),
        config=cfg_dpo,
    )
    l_only1, _ = dpo_preference_loss(
        policy_chosen_logps=pc[1:],
        policy_rejected_logps=pr[1:],
        config=cfg_dpo,
    )
    assert l_neg_sw.item() == pytest.approx(l_only1.item(), rel=1e-6)


# ---------------------------------------------------------------------------
# R2: Skeptic R1 surviving-mutant killers (M03, M05, M14, M24, M25, M26, M27,
# M38, M39, M43)
# ---------------------------------------------------------------------------


def test_r2_m03_corridor_strict_lt_at_exact_half_width() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, corridor_half_width_m=2.0)
    lead_lon = torch.tensor([7.0], dtype=torch.float64)
    exact = torch.tensor([[[2.0, 2.0], [2.0, 4.0], [2.0, 6.0]]], dtype=torch.float64)
    inside = torch.tensor([[[1.999, 2.0], [1.999, 4.0], [1.999, 6.0]]], dtype=torch.float64)
    _, m_exact = lead_car_safety_loss(exact, lead_lon, lead_lat=torch.tensor([0.0]), config=cfg)
    _, m_in = lead_car_safety_loss(inside, lead_lon, lead_lat=torch.tensor([0.0]), config=cfg)
    assert m_exact["lead_active_steps"] == 0.0
    assert m_in["lead_active_steps"] == 3.0


def test_r2_m05_corridor_relative_to_lead_lat_both_offset() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, corridor_half_width_m=2.0)
    lead_lon = torch.tensor([7.0], dtype=torch.float64)
    pred = torch.tensor([[[3.0, 2.0], [3.0, 4.0], [3.0, 6.0]]], dtype=torch.float64)
    same_lane, m_same = lead_car_safety_loss(
        pred, lead_lon, lead_lat=torch.tensor([3.0]), config=cfg
    )
    other_lane, m_other = lead_car_safety_loss(
        pred, lead_lon, lead_lat=torch.tensor([0.0]), config=cfg
    )
    assert m_same["lead_active_steps"] == 3.0
    assert same_lane.item() > 0.0
    assert m_other["lead_active_steps"] == 0.0
    assert other_lane.item() == 0.0
    # Negative offsets on the other side behave identically.
    neg = -pred
    _, m_neg = lead_car_safety_loss(neg, lead_lon, lead_lat=torch.tensor([-3.0]), config=cfg)
    assert m_neg["lead_active_steps"] == 3.0


def test_r2_m14_ttc_deficit_ignores_negative_closing_speed() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1, ttc_threshold_s=3.0)
    # Step 0 masked; steps 1..3 ego reverses (v_lon = -5 m/s) while already past the
    # per-step lead (negative clearance). relu(v_lon - lead_speed) == 0, so the TTC
    # deficit reduces to relu(-clearance) = -clearance.
    pred = torch.tensor([[[0.0, 5.0], [0.0, 4.5], [0.0, 4.0], [0.0, 3.5]]], dtype=torch.float64)
    lead = torch.tensor([[3.0, 3.0, 3.0, 3.0]], dtype=torch.float64)
    mask = torch.tensor([[False, True, True, True]])
    _, m = lead_car_safety_loss(pred, lead, plan_mask=mask, lead_speed=torch.tensor([0.0]), config=cfg)
    expected = (1.5 + 1.0 + 0.5) / 3.0
    assert m["lead_min_clearance_m"] == pytest.approx(-1.5)
    assert m["lead_ttc_deficit_m"] == pytest.approx(expected, rel=1e-9)
    assert m["lead_min_ttc_s"] == float("inf")

    # Ego slower than a faster lead while past it: closing speed negative too.
    pred2 = torch.tensor([[[0.0, 5.0], [0.0, 5.1], [0.0, 5.2], [0.0, 5.3]]], dtype=torch.float64)
    lead2 = torch.tensor([[4.0, 4.0, 4.0, 4.0]], dtype=torch.float64)
    spd2 = torch.tensor([[0.0, 3.0, 3.0, 3.0]], dtype=torch.float64)
    _, m2 = lead_car_safety_loss(pred2, lead2, plan_mask=mask, lead_speed=spd2, config=cfg)
    assert m2["lead_ttc_deficit_m"] == pytest.approx((1.1 + 1.2 + 1.3) / 3.0, rel=1e-9)


def test_r2_m24_distinct_lateral_and_longitudinal_jerk_limits() -> None:
    cfg = SafetyWeightedLossConfig(
        dt=0.1,
        j_lat_limit_mps3=2.5,
        j_lon_limit_mps3=3.0,
        accel_excess_weight=0.0,
        accel_l2_weight=0.0,
        jerk_l2_weight=0.0,
        jerk_excess_weight=1.0,
    )
    lat_zigzag = torch.tensor(
        [[[0.0, 0.5], [0.5, 1.0], [-0.5, 1.5], [0.5, 2.0], [-0.5, 2.5]]], dtype=torch.float64
    )
    lon_zigzag = lat_zigzag[..., [1, 0]].clone()
    _, m_lat = comfort_jerk_loss(lat_zigzag, config=cfg)
    _, m_lon = comfort_jerk_loss(lon_zigzag, config=cfg)
    assert m_lat["j_lat_rms"] == pytest.approx(m_lon["j_lon_rms"], rel=1e-12)
    assert m_lat["jerk_excess_loss"] > 0.0 and m_lon["jerk_excess_loss"] > 0.0
    # Same jerk magnitude, tighter lateral limit -> larger lateral-zigzag excess.
    assert m_lat["jerk_excess_loss"] > m_lon["jerk_excess_loss"]

    # Analytic: jerk sequence for zigzag with dt=0.1 (compute from finite differences).
    def jerk_seq(x: list[float]) -> list[float]:
        v = [(x[k] - (x[k - 1] if k else 0.0)) / 0.1 for k in range(len(x))]
        a = [(v[k] - v[k - 1]) / 0.1 for k in range(1, len(v))]
        return [(a[k] - a[k - 1]) / 0.1 for k in range(1, len(a))]

    jl = jerk_seq([0.0, 0.5, -0.5, 0.5, -0.5])
    exp_lat = sum(max(abs(j) - 2.5, 0.0) ** 2 for j in jl) / len(jl)
    exp_lon = sum(max(abs(j) - 3.0, 0.0) ** 2 for j in jl) / len(jl)
    assert m_lat["jerk_excess_loss"] == pytest.approx(exp_lat, rel=1e-9)
    assert m_lon["jerk_excess_loss"] == pytest.approx(exp_lon, rel=1e-9)


def test_r2_m25_init_vel_lateral_component_used() -> None:
    cfg = SafetyWeightedLossConfig(dt=0.1)
    # Constant lateral velocity 3 m/s and longitudinal 5 m/s, matching init_vel.
    pred = torch.tensor([[[0.3, 0.5], [0.6, 1.0], [0.9, 1.5]]], dtype=torch.float64)
    _, m_match = comfort_jerk_loss(pred, init_vel=torch.tensor([[3.0, 5.0]], dtype=torch.float64), config=cfg)
    assert m_match["a_lat_rms"] == pytest.approx(0.0, abs=1e-9)
    assert m_match["a_lon_rms"] == pytest.approx(0.0, abs=1e-9)
    # Lateral init 0 -> first-step a_lat = (3 - 0) / 0.1 = 30.
    _, m_zero = comfort_jerk_loss(pred, init_vel=torch.tensor([[0.0, 5.0]], dtype=torch.float64), config=cfg)
    assert m_zero["a_lat_rms"] == pytest.approx(30.0 / math.sqrt(3.0), rel=1e-6)


def test_r2_m26_hard_deceleration_uses_abs_a_lon() -> None:
    cfg = SafetyWeightedLossConfig(
        dt=0.1,
        a_lon_limit_mps2=3.0,
        accel_excess_weight=1.0,
        accel_l2_weight=0.0,
        jerk_excess_weight=0.0,
        jerk_l2_weight=0.0,
    )
    pred = torch.tensor([[[0.0, 0.4], [0.0, 0.7], [0.0, 0.85], [0.0, 0.9]]], dtype=torch.float64)
    loss, m = comfort_jerk_loss(pred, init_vel=torch.tensor([[0.0, 5.0]], dtype=torch.float64), config=cfg)
    # v = [4, 3, 1.5, 0.5]; a = [-10, -10, -15, -10]; excess = [7, 7, 12, 7]
    expected = (49.0 + 49.0 + 144.0 + 49.0) / 4.0
    assert m["accel_excess_loss"] == pytest.approx(expected, rel=1e-9)
    assert loss.item() == pytest.approx(expected, rel=1e-9)


def test_r2_m27_logprob_dpo_sign_relative_to_ln2() -> None:
    ln2 = math.log(2.0)
    better, mb = dpo_preference_loss(
        policy_chosen_logps=torch.tensor([-1.0], dtype=torch.float64),
        policy_rejected_logps=torch.tensor([-3.0], dtype=torch.float64),
    )
    worse, mw = dpo_preference_loss(
        policy_chosen_logps=torch.tensor([-3.0], dtype=torch.float64),
        policy_rejected_logps=torch.tensor([-1.0], dtype=torch.float64),
    )
    assert better.item() < ln2
    assert worse.item() > ln2
    assert mb["dpo_accuracy"] == 1.0 and mw["dpo_accuracy"] == 0.0
    # With reference logps the same direction holds.
    ref_better, _ = dpo_preference_loss(
        policy_chosen_logps=torch.tensor([-1.0], dtype=torch.float64),
        policy_rejected_logps=torch.tensor([-2.0], dtype=torch.float64),
        ref_chosen_logps=torch.tensor([-2.0], dtype=torch.float64),
        ref_rejected_logps=torch.tensor([-2.0], dtype=torch.float64),
    )
    assert ref_better.item() < ln2


def test_r2_m38_default_lead_speed_none_equals_zero() -> None:
    pred = torch.tensor([[[0.0, 1.0], [0.0, 3.0], [0.0, 4.5], [0.0, 5.5]]], dtype=torch.float64)
    lead = torch.tensor([10.0], dtype=torch.float64)
    l_none, m_none = lead_car_safety_loss(pred, lead)
    l_zero, m_zero = lead_car_safety_loss(pred, lead, lead_speed=torch.tensor([0.0], dtype=torch.float64))
    l_one, _ = lead_car_safety_loss(pred, lead, lead_speed=torch.tensor([1.0], dtype=torch.float64))
    assert l_none.item() == pytest.approx(l_zero.item(), rel=1e-12)
    assert m_none == m_zero
    assert l_none.item() != pytest.approx(l_one.item(), rel=1e-3)


def test_r2_m39_nan_predicted_step_excluded_from_lead_safety() -> None:
    lead = torch.tensor([6.0], dtype=torch.float32)
    nan_pred = torch.tensor(
        [[[0.0, 1.0], [0.1, 2.0], [float("nan"), 3.0], [0.2, 4.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    zero_pred = torch.tensor([[[0.0, 1.0], [0.1, 2.0], [0.0, 3.0], [0.2, 4.0]]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False, True]])
    l_nan, m_nan = lead_car_safety_loss(nan_pred, lead)
    l_ref, m_ref = lead_car_safety_loss(zero_pred, lead, plan_mask=mask)
    _, m_unmasked = lead_car_safety_loss(zero_pred, lead)
    assert m_nan["lead_active_steps"] == 3.0
    assert m_nan["lead_active_steps"] == m_ref["lead_active_steps"]
    assert l_nan.item() == pytest.approx(l_ref.item(), rel=1e-6)
    assert m_unmasked["lead_active_steps"] == 4.0
    l_nan.backward()
    assert nan_pred.grad is not None and torch.isfinite(nan_pred.grad).all()

    # NaN in the longitudinal component is excluded as well.
    nan_lon = torch.tensor(
        [[[0.0, 1.0], [0.1, 2.0], [0.1, float("nan")], [0.2, 4.0]]], dtype=torch.float32
    )
    zero_lon = torch.tensor([[[0.0, 1.0], [0.1, 2.0], [0.1, 0.0], [0.2, 4.0]]], dtype=torch.float32)
    l_nl, m_nl = lead_car_safety_loss(nan_lon, lead)
    l_zl, m_zl = lead_car_safety_loss(zero_lon, lead, plan_mask=mask)
    assert m_nl["lead_active_steps"] == m_zl["lead_active_steps"] == 3.0
    assert l_nl.item() == pytest.approx(l_zl.item(), rel=1e-6)


def test_r2_m43_min_ttc_is_minimum_over_closing_steps() -> None:
    pred = torch.tensor([[[0.0, 1.0], [0.0, 3.0], [0.0, 4.5], [0.0, 5.5]]], dtype=torch.float64)
    _, m = lead_car_safety_loss(pred, torch.tensor([10.0], dtype=torch.float64), lead_speed=torch.tensor([0.0]))
    ttcs = [9.0 / 10.0, 7.0 / 20.0, 5.5 / 15.0, 4.5 / 10.0]
    assert m["lead_min_ttc_s"] == pytest.approx(min(ttcs), rel=1e-6)
    assert m["lead_min_ttc_s"] < max(ttcs)
