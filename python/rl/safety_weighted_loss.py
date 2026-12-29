"""Standalone, composable safety-weighted trajectory & DPO loss module.

Addresses two failure modes observed in offline trajectory DPO on real GVD clips
(e.g., clip015 frame 185 stopped/slow lead vehicle at a STOP sign):
  1. Overshooting a stopped or slow lead vehicle even when lane-centering RMSE improves.
  2. Comfort / jerk RMS inflation (a_lat / a_lon spikes) under pure preference loss.

Coordinate convention matches GVD ego frame (python.train.plan_labels):
  - lat_axis = 0: lateral right [m] (left negative, right positive)
  - lon_axis = 1: longitudinal forward [m]

Pure PyTorch + Python stdlib only. CPU/GPU fast, strictly NaN/Inf-safe on both
forward values and backward gradients (non-finite inputs are sanitized *before*
differentiable ops so 0 * NaN never contaminates .grad).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

_MAX_COORD_M: float = 1e6
_MAX_LOGP: float = 1e4
_VALID_IMITATION_TYPES = ("mse", "smooth_l1", "huber")


def _check_finite_float(
    name: str,
    value: float,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _check_axis(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class SafetyWeightedLossConfig:
    """Configuration for SafetyWeightedDPOLoss and functional helpers."""

    # Trajectory geometry
    dt: float = 0.1
    lat_axis: int = 0
    lon_axis: int = 1

    # Top-level composition weights
    imitation_weight: float = 1.0
    dpo_weight: float = 1.0
    lead_safety_weight: float = 2.0
    comfort_weight: float = 0.5

    # Imitation loss
    imitation_loss_type: Literal["mse", "smooth_l1", "huber"] = "smooth_l1"
    imitation_huber_delta: float = 1.0

    # DPO preference loss
    dpo_beta: float = 0.5
    safety_gap_weight_scale: float = 1.0

    # Lead-car stopping-distance / TTC penetration penalty
    min_gap_m: float = 4.0
    time_headway_s: float = 1.5
    decel_comfort_mps2: float = 3.0
    ttc_threshold_s: float = 3.0
    stopped_lead_speed_mps: float = 0.5
    stopped_lead_multiplier: float = 2.0
    stopping_penetration_weight: float = 1.0
    ttc_penetration_weight: float = 1.0
    corridor_half_width_m: float = 2.0

    # Comfort / jerk regularization
    a_lat_limit_mps2: float = 2.0
    a_lon_limit_mps2: float = 3.0
    j_lat_limit_mps3: float = 2.5
    j_lon_limit_mps3: float = 3.0
    accel_excess_weight: float = 1.0
    jerk_excess_weight: float = 0.5
    accel_l2_weight: float = 0.1
    jerk_l2_weight: float = 0.05

    def __post_init__(self) -> None:
        _check_finite_float("dt", self.dt, strictly_positive=True)
        lat_ax = _check_axis("lat_axis", self.lat_axis)
        lon_ax = _check_axis("lon_axis", self.lon_axis)
        if lat_ax == lon_ax:
            raise ValueError(f"lat_axis ({lat_ax}) and lon_axis ({lon_ax}) must differ")

        _check_finite_float("imitation_weight", self.imitation_weight, min_value=0.0)
        _check_finite_float("dpo_weight", self.dpo_weight, min_value=0.0)
        _check_finite_float("lead_safety_weight", self.lead_safety_weight, min_value=0.0)
        _check_finite_float("comfort_weight", self.comfort_weight, min_value=0.0)

        if self.imitation_loss_type not in _VALID_IMITATION_TYPES:
            raise ValueError(
                f"imitation_loss_type must be one of {_VALID_IMITATION_TYPES}, "
                f"got {self.imitation_loss_type!r}"
            )
        _check_finite_float("imitation_huber_delta", self.imitation_huber_delta, strictly_positive=True)

        _check_finite_float("dpo_beta", self.dpo_beta, strictly_positive=True)
        _check_finite_float("safety_gap_weight_scale", self.safety_gap_weight_scale, min_value=0.0)

        _check_finite_float("min_gap_m", self.min_gap_m, min_value=0.0)
        _check_finite_float("time_headway_s", self.time_headway_s, min_value=0.0)
        _check_finite_float("decel_comfort_mps2", self.decel_comfort_mps2, strictly_positive=True)
        _check_finite_float("ttc_threshold_s", self.ttc_threshold_s, strictly_positive=True)
        _check_finite_float("stopped_lead_speed_mps", self.stopped_lead_speed_mps, min_value=0.0)
        _check_finite_float("stopped_lead_multiplier", self.stopped_lead_multiplier, min_value=1.0)
        _check_finite_float(
            "stopping_penetration_weight", self.stopping_penetration_weight, min_value=0.0
        )
        _check_finite_float("ttc_penetration_weight", self.ttc_penetration_weight, min_value=0.0)
        _check_finite_float("corridor_half_width_m", self.corridor_half_width_m, strictly_positive=True)

        _check_finite_float("a_lat_limit_mps2", self.a_lat_limit_mps2, strictly_positive=True)
        _check_finite_float("a_lon_limit_mps2", self.a_lon_limit_mps2, strictly_positive=True)
        _check_finite_float("j_lat_limit_mps3", self.j_lat_limit_mps3, strictly_positive=True)
        _check_finite_float("j_lon_limit_mps3", self.j_lon_limit_mps3, strictly_positive=True)
        _check_finite_float("accel_excess_weight", self.accel_excess_weight, min_value=0.0)
        _check_finite_float("jerk_excess_weight", self.jerk_excess_weight, min_value=0.0)
        _check_finite_float("accel_l2_weight", self.accel_l2_weight, min_value=0.0)
        _check_finite_float("jerk_l2_weight", self.jerk_l2_weight, min_value=0.0)


@dataclass
class SafetyWeightedLossOutput:
    """Structured output returned by SafetyWeightedDPOLoss."""

    total: torch.Tensor
    imitation: torch.Tensor
    dpo: torch.Tensor
    lead_safety: torch.Tensor
    comfort: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, torch.Tensor | dict[str, float]]:
        return {
            "total": self.total,
            "imitation": self.imitation,
            "dpo": self.dpo,
            "lead_safety": self.lead_safety,
            "comfort": self.comfort,
            "metrics": dict(self.metrics),
        }


def _zero_like_scalar(ref: torch.Tensor) -> torch.Tensor:
    """Return a zero scalar tensor connected to ref's autograd graph (if any)."""
    if ref.numel() == 0:
        return ref.sum() * 0.0
    finite = torch.isfinite(ref)
    safe = torch.where(finite, ref, torch.zeros_like(ref))
    return safe.sum() * 0.0


def _sanitize_tensor(
    x: torch.Tensor,
    *,
    max_abs: float = _MAX_COORD_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace NaN/Inf with 0 and clamp *before* differentiable ops.

    Because torch.where(cond, a, b) zeroes the backward gradient on the inactive
    branch without multiplying by a, this guarantees finite gradients even when
    x contains NaN or +/-inf.
    """
    finite = torch.isfinite(x)
    safe = torch.where(finite, x, torch.zeros_like(x))
    safe = safe.clamp(min=-max_abs, max=max_abs)
    return safe, finite


def _validate_traj(
    traj: torch.Tensor,
    name: str,
    lat_axis: int,
    lon_axis: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate [B, T, D] trajectory and return (lat, lon, finite_xy)."""
    if traj.ndim != 3:
        raise ValueError(f"{name} must have shape [B, T, D], got {tuple(traj.shape)}")
    need_d = max(lat_axis, lon_axis) + 1
    if traj.shape[-1] < need_d:
        raise ValueError(
            f"{name} last dim {traj.shape[-1]} < required {need_d} "
            f"(lat_axis={lat_axis}, lon_axis={lon_axis})"
        )
    if not traj.is_floating_point():
        traj = traj.float()
    safe_lat, fin_lat = _sanitize_tensor(traj[..., lat_axis])
    safe_lon, fin_lon = _sanitize_tensor(traj[..., lon_axis])
    return safe_lat, safe_lon, (fin_lat & fin_lon)


def _normalize_plan_mask(
    plan_mask: torch.Tensor | None,
    batch_size: int,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    if plan_mask is None:
        return torch.ones((batch_size, steps), dtype=torch.bool, device=device)
    if plan_mask.ndim != 2 or plan_mask.shape != (batch_size, steps):
        raise ValueError(
            f"plan_mask must have shape [{batch_size}, {steps}], got {tuple(plan_mask.shape)}"
        )
    m = plan_mask.to(device=device)
    if m.dtype == torch.bool:
        return m
    finite = torch.isfinite(m)
    safe = torch.where(finite, m, torch.zeros_like(m))
    return finite & (safe > 0)


def _expand_lead_tensor(
    x: torch.Tensor,
    name: str,
    batch_size: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Accept [B] or [B, T] lead tensor; return (safe_[B,T], finite_[B,T], is_per_step)."""
    t = x.to(device=device, dtype=dtype)
    if t.ndim == 1 and t.shape[0] == batch_size:
        safe, fin = _sanitize_tensor(t)
        return (
            safe.unsqueeze(1).expand(batch_size, steps),
            fin.unsqueeze(1).expand(batch_size, steps),
            False,
        )
    if t.ndim == 2 and t.shape == (batch_size, steps):
        safe, fin = _sanitize_tensor(t)
        return safe, fin, True
    raise ValueError(
        f"{name} must have shape [{batch_size}] or [{batch_size}, {steps}], got {tuple(x.shape)}"
    )


def _expand_lead_mask(
    lead_valid: torch.Tensor | None,
    batch_size: int,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    if lead_valid is None:
        return torch.ones((batch_size, steps), dtype=torch.bool, device=device)
    m = lead_valid.to(device=device)
    if m.ndim == 1 and m.shape[0] == batch_size:
        m = m.unsqueeze(1).expand(batch_size, steps)
    elif m.ndim != 2 or m.shape != (batch_size, steps):
        raise ValueError(
            f"lead_valid must have shape [{batch_size}] or [{batch_size}, {steps}], "
            f"got {tuple(lead_valid.shape)}"
        )
    if m.dtype == torch.bool:
        return m
    finite = torch.isfinite(m)
    safe = torch.where(finite, m, torch.zeros_like(m))
    return finite & (safe > 0)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return _zero_like_scalar(ref)
    w = mask.to(dtype=values.dtype)
    denom = w.sum()
    if denom.item() <= 0.0:
        return _zero_like_scalar(ref)
    return (values * w).sum() / denom


def _masked_rms_float(values: torch.Tensor, mask: torch.Tensor) -> float:
    if values.numel() == 0:
        return 0.0
    with torch.no_grad():
        w = mask.to(dtype=values.dtype)
        denom = w.sum()
        if denom.item() <= 0.0:
            return 0.0
        mean_sq = ((values * values) * w).sum() / denom
        return float(torch.sqrt(mean_sq.clamp(min=0.0)).item())


def trajectory_imitation_loss(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
    *,
    plan_mask: torch.Tensor | None = None,
    config: SafetyWeightedLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked trajectory imitation loss (MSE, SmoothL1, or Huber) on (lat, lon)."""
    cfg = config or SafetyWeightedLossConfig()
    p_lat, p_lon, p_fin = _validate_traj(pred_traj, "pred_traj", cfg.lat_axis, cfg.lon_axis)
    t_lat, t_lon, t_fin = _validate_traj(target_traj, "target_traj", cfg.lat_axis, cfg.lon_axis)
    if p_lat.shape != t_lat.shape:
        raise ValueError(
            f"pred_traj shape {tuple(pred_traj.shape[:2])} != "
            f"target_traj shape {tuple(target_traj.shape[:2])}"
        )
    bsz, steps = p_lat.shape
    if bsz == 0 or steps == 0:
        z = _zero_like_scalar(pred_traj)
        return z, {"imitation_loss": 0.0, "imitation_valid_steps": 0.0}

    t_lat = t_lat.to(device=p_lat.device, dtype=p_lat.dtype)
    t_lon = t_lon.to(device=p_lon.device, dtype=p_lon.dtype)
    t_fin = t_fin.to(device=p_lat.device)
    pmask = _normalize_plan_mask(plan_mask, bsz, steps, p_lat.device)
    valid = pmask & p_fin & t_fin

    pred_xy = torch.stack((p_lat, p_lon), dim=-1)
    targ_xy = torch.stack((t_lat, t_lon), dim=-1)

    if cfg.imitation_loss_type == "mse":
        elem = (pred_xy - targ_xy).pow(2)
    elif cfg.imitation_loss_type == "smooth_l1":
        elem = F.smooth_l1_loss(
            pred_xy, targ_xy, beta=cfg.imitation_huber_delta, reduction="none"
        )
    else:
        elem = F.huber_loss(
            pred_xy, targ_xy, delta=cfg.imitation_huber_delta, reduction="none"
        )

    step_loss = elem.mean(dim=-1)
    loss = _masked_mean(step_loss, valid, pred_traj)
    return loss, {
        "imitation_loss": float(loss.detach().item()),
        "imitation_valid_steps": float(valid.sum().item()),
    }


def lead_car_safety_loss(
    pred_traj: torch.Tensor,
    lead_lon: torch.Tensor,
    *,
    lead_speed: torch.Tensor | None = None,
    lead_lat: torch.Tensor | None = None,
    lead_valid: torch.Tensor | None = None,
    plan_mask: torch.Tensor | None = None,
    config: SafetyWeightedLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable lead-car stopping-distance & TTC penetration penalty.

    - Supports static/stopped lead cars (lead_speed=0) and moving lead cars
      (propagating scalar [B] lead_lon over t_k = (k + 1) * dt using non-negative
      lead_speed, or using explicit per-step [B, T] lead_lon).
    - Strictly filters out behind-ego actors (lead_lon <= 0 never triggers penalty).
    - Applies lateral corridor gating when lead_lat is supplied so adjacent-lane
      vehicles outside corridor_half_width_m are not falsely penalized.
    - Multiplies penalty by stopped_lead_multiplier when lead_speed <= stopped_lead_speed_mps.
    """
    cfg = config or SafetyWeightedLossConfig()
    p_lat, p_lon, p_fin = _validate_traj(pred_traj, "pred_traj", cfg.lat_axis, cfg.lon_axis)
    bsz, steps = p_lat.shape
    device, dtype = p_lon.device, p_lon.dtype

    if bsz == 0 or steps == 0:
        z = _zero_like_scalar(pred_traj)
        return z, {
            "lead_safety_loss": 0.0,
            "lead_stopping_penetration_m": 0.0,
            "lead_ttc_deficit_m": 0.0,
            "lead_min_clearance_m": float("inf"),
            "lead_min_ttc_s": float("inf"),
            "lead_active_steps": 0.0,
        }

    pmask = _normalize_plan_mask(plan_mask, bsz, steps, device)
    lvalid = _expand_lead_mask(lead_valid, bsz, steps, device)

    l_lon_raw, l_lon_fin, lon_is_per_step = _expand_lead_tensor(
        lead_lon, "lead_lon", bsz, steps, device, dtype
    )

    if lead_speed is None:
        l_spd = torch.zeros((bsz, steps), device=device, dtype=dtype)
        l_spd_fin = torch.ones((bsz, steps), device=device, dtype=torch.bool)
    else:
        l_spd_raw, l_spd_fin, _ = _expand_lead_tensor(
            lead_speed, "lead_speed", bsz, steps, device, dtype
        )
        l_spd = l_spd_raw.clamp(min=0.0)

    # Behind-ego filter: actors at or behind ego (lon <= 0) must never trigger penalty.
    ahead_mask = l_lon_raw > 0.0

    # Propagate scalar [B] lead_lon over horizon t_k = (k + 1) * dt
    if not lon_is_per_step:
        t_grid = torch.arange(1, steps + 1, device=device, dtype=dtype) * cfg.dt
        l_lon_t = l_lon_raw + l_spd * t_grid.unsqueeze(0)
    else:
        l_lon_t = l_lon_raw

    # Optional lateral corridor gating
    if lead_lat is not None:
        l_lat, l_lat_fin, _ = _expand_lead_tensor(
            lead_lat, "lead_lat", bsz, steps, device, dtype
        )
        in_corridor = (p_lat.detach() - l_lat).abs() < cfg.corridor_half_width_m
        lat_valid = l_lat_fin & in_corridor
    else:
        lat_valid = torch.ones((bsz, steps), device=device, dtype=torch.bool)

    active = pmask & p_fin & lvalid & l_lon_fin & l_spd_fin & ahead_mask & lat_valid

    # Predicted longitudinal velocity v_lon[k] = (lon[k] - lon[k-1]) / dt, with lon[-1] = 0
    prev_lon = torch.cat(
        (torch.zeros((bsz, 1), device=device, dtype=dtype), p_lon[:, :-1]), dim=1
    )
    v_lon = (p_lon - prev_lon) / cfg.dt
    v_fwd = F.relu(v_lon)

    # Required stopping-distance buffer: min_gap + t_hw * v + v^2 / (2 * a_comfort)
    d_req = (
        cfg.min_gap_m
        + cfg.time_headway_s * v_fwd
        + (v_fwd * v_fwd) / (2.0 * cfg.decel_comfort_mps2)
    )
    clearance = l_lon_t - p_lon
    stop_pen = F.relu(d_req - clearance)

    # TTC penetration deficit (division-free, smooth at v_close = 0):
    # TTC < ttc_threshold_s  <=>  clearance < ttc_threshold_s * v_close
    v_close = F.relu(v_lon - l_spd)
    ttc_deficit = F.relu(cfg.ttc_threshold_s * v_close - clearance)

    # Stronger weight on stopped lead vehicles (e.g., stopped car at STOP sign)
    is_stopped = l_spd <= cfg.stopped_lead_speed_mps
    step_mult = torch.where(
        is_stopped,
        torch.full_like(p_lon, cfg.stopped_lead_multiplier),
        torch.ones_like(p_lon),
    )

    step_loss = step_mult * (
        cfg.stopping_penetration_weight * stop_pen.pow(2)
        + cfg.ttc_penetration_weight * ttc_deficit.pow(2)
    )
    loss = _masked_mean(step_loss, active, pred_traj)

    with torch.no_grad():
        active_count = float(active.sum().item())
        if active_count > 0.0:
            w = active.to(dtype=dtype)
            mean_stop_pen = float((stop_pen * w).sum().item() / active_count)
            mean_ttc_def = float((ttc_deficit * w).sum().item() / active_count)
            min_clr = float(clearance[active].min().item())
            closing_mask = active & (v_close > 1e-6)
            if closing_mask.any():
                ttc_vals = clearance[closing_mask].clamp(min=0.0) / v_close[closing_mask]
                min_ttc = float(ttc_vals.min().item())
            else:
                min_ttc = float("inf")
        else:
            mean_stop_pen = 0.0
            mean_ttc_def = 0.0
            min_clr = float("inf")
            min_ttc = float("inf")

    metrics = {
        "lead_safety_loss": float(loss.detach().item()),
        "lead_stopping_penetration_m": mean_stop_pen,
        "lead_ttc_deficit_m": mean_ttc_def,
        "lead_min_clearance_m": min_clr,
        "lead_min_ttc_s": min_ttc,
        "lead_active_steps": active_count,
    }
    return loss, metrics


def comfort_jerk_loss(
    pred_traj: torch.Tensor,
    *,
    plan_mask: torch.Tensor | None = None,
    init_vel: torch.Tensor | None = None,
    config: SafetyWeightedLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable lateral & longitudinal acceleration and jerk regularization.

    Combines soft-threshold excess penalties above a_lat_limit_mps2 /
    a_lon_limit_mps2 / j_lat_limit_mps3 / j_lon_limit_mps3 with smooth L2
    regularization, and reports a_lat_rms, a_lon_rms, j_lat_rms, j_lon_rms.
    """
    cfg = config or SafetyWeightedLossConfig()
    p_lat, p_lon, p_fin = _validate_traj(pred_traj, "pred_traj", cfg.lat_axis, cfg.lon_axis)
    bsz, steps = p_lat.shape
    device, dtype = p_lat.device, p_lat.dtype

    zero_metrics = {
        "comfort_loss": 0.0,
        "a_lat_rms": 0.0,
        "a_lon_rms": 0.0,
        "j_lat_rms": 0.0,
        "j_lon_rms": 0.0,
        "accel_excess_loss": 0.0,
        "jerk_excess_loss": 0.0,
        "accel_l2_loss": 0.0,
        "jerk_l2_loss": 0.0,
    }
    if bsz == 0 or steps == 0:
        return _zero_like_scalar(pred_traj), zero_metrics

    pmask = _normalize_plan_mask(plan_mask, bsz, steps, device)
    valid = pmask & p_fin

    # Velocities [B, T] (ego starts at (0, 0) at t=0)
    prev_lat = torch.cat((torch.zeros((bsz, 1), device=device, dtype=dtype), p_lat[:, :-1]), dim=1)
    prev_lon = torch.cat((torch.zeros((bsz, 1), device=device, dtype=dtype), p_lon[:, :-1]), dim=1)
    v_lat = (p_lat - prev_lat) / cfg.dt
    v_lon = (p_lon - prev_lon) / cfg.dt
    v_valid = valid.clone()
    if steps > 1:
        v_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]

    # Accelerations
    if init_vel is not None:
        if init_vel.ndim != 2 or init_vel.shape != (bsz, 2):
            raise ValueError(f"init_vel must have shape [{bsz}, 2], got {tuple(init_vel.shape)}")
        iv = init_vel.to(device=device, dtype=dtype)
        iv_lat, iv_lat_fin = _sanitize_tensor(iv[:, 0])
        iv_lon, iv_lon_fin = _sanitize_tensor(iv[:, 1])
        iv_fin = iv_lat_fin & iv_lon_fin
        prev_v_lat = torch.cat((iv_lat.unsqueeze(1), v_lat[:, :-1]), dim=1)
        prev_v_lon = torch.cat((iv_lon.unsqueeze(1), v_lon[:, :-1]), dim=1)
        a_lat = (v_lat - prev_v_lat) / cfg.dt
        a_lon = (v_lon - prev_v_lon) / cfg.dt
        a_valid = v_valid.clone()
        a_valid[:, 0] = v_valid[:, 0] & iv_fin
        if steps > 1:
            a_valid[:, 1:] = v_valid[:, 1:] & v_valid[:, :-1]
    else:
        if steps < 2:
            return _zero_like_scalar(pred_traj), zero_metrics
        a_lat = (v_lat[:, 1:] - v_lat[:, :-1]) / cfg.dt
        a_lon = (v_lon[:, 1:] - v_lon[:, :-1]) / cfg.dt
        a_valid = v_valid[:, 1:] & v_valid[:, :-1]

    # Acceleration penalties
    a_lat_ex = F.relu(a_lat.abs() - cfg.a_lat_limit_mps2)
    a_lon_ex = F.relu(a_lon.abs() - cfg.a_lon_limit_mps2)
    accel_excess = _masked_mean(a_lat_ex.pow(2) + a_lon_ex.pow(2), a_valid, pred_traj)
    accel_l2 = _masked_mean(a_lat.pow(2) + a_lon.pow(2), a_valid, pred_traj)

    # Jerk penalties
    if a_lat.shape[1] >= 2:
        j_lat = (a_lat[:, 1:] - a_lat[:, :-1]) / cfg.dt
        j_lon = (a_lon[:, 1:] - a_lon[:, :-1]) / cfg.dt
        j_valid = a_valid[:, 1:] & a_valid[:, :-1]
        j_lat_ex = F.relu(j_lat.abs() - cfg.j_lat_limit_mps3)
        j_lon_ex = F.relu(j_lon.abs() - cfg.j_lon_limit_mps3)
        jerk_excess = _masked_mean(j_lat_ex.pow(2) + j_lon_ex.pow(2), j_valid, pred_traj)
        jerk_l2 = _masked_mean(j_lat.pow(2) + j_lon.pow(2), j_valid, pred_traj)
        j_lat_rms = _masked_rms_float(j_lat, j_valid)
        j_lon_rms = _masked_rms_float(j_lon, j_valid)
    else:
        jerk_excess = _zero_like_scalar(pred_traj)
        jerk_l2 = _zero_like_scalar(pred_traj)
        j_lat_rms = 0.0
        j_lon_rms = 0.0

    total = (
        cfg.accel_excess_weight * accel_excess
        + cfg.jerk_excess_weight * jerk_excess
        + cfg.accel_l2_weight * accel_l2
        + cfg.jerk_l2_weight * jerk_l2
    )
    metrics = {
        "comfort_loss": float(total.detach().item()),
        "a_lat_rms": _masked_rms_float(a_lat, a_valid),
        "a_lon_rms": _masked_rms_float(a_lon, a_valid),
        "j_lat_rms": j_lat_rms,
        "j_lon_rms": j_lon_rms,
        "accel_excess_loss": float(accel_excess.detach().item()),
        "jerk_excess_loss": float(jerk_excess.detach().item()),
        "accel_l2_loss": float(accel_l2.detach().item()),
        "jerk_l2_loss": float(jerk_l2.detach().item()),
    }
    return total, metrics


def _per_sample_neg_mse(
    pred_traj: torch.Tensor,
    other_traj: torch.Tensor,
    plan_mask: torch.Tensor | None,
    cfg: SafetyWeightedLossConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (neg_mse_[B], sample_valid_[B]) for trajectory-energy DPO."""
    p_lat, p_lon, p_fin = _validate_traj(pred_traj, "pred_traj", cfg.lat_axis, cfg.lon_axis)
    o_lat, o_lon, o_fin = _validate_traj(other_traj, "other_traj", cfg.lat_axis, cfg.lon_axis)
    if p_lat.shape != o_lat.shape:
        raise ValueError(
            f"trajectory shapes mismatch: {tuple(pred_traj.shape[:2])} vs {tuple(other_traj.shape[:2])}"
        )
    bsz, steps = p_lat.shape
    o_lat = o_lat.to(device=p_lat.device, dtype=p_lat.dtype)
    o_lon = o_lon.to(device=p_lon.device, dtype=p_lon.dtype)
    o_fin = o_fin.to(device=p_lat.device)
    pmask = _normalize_plan_mask(plan_mask, bsz, steps, p_lat.device)
    valid = pmask & p_fin & o_fin
    w = valid.to(dtype=p_lat.dtype)
    denom = w.sum(dim=1)
    sample_valid = denom > 0.0
    step_sq = 0.5 * ((p_lat - o_lat).pow(2) + (p_lon - o_lon).pow(2))
    safe_denom = torch.where(sample_valid, denom, torch.ones_like(denom))
    mse = (step_sq * w).sum(dim=1) / safe_denom
    return -mse, sample_valid


def dpo_preference_loss(
    *,
    policy_chosen_logps: torch.Tensor | None = None,
    policy_rejected_logps: torch.Tensor | None = None,
    ref_chosen_logps: torch.Tensor | None = None,
    ref_rejected_logps: torch.Tensor | None = None,
    policy_traj: torch.Tensor | None = None,
    chosen_traj: torch.Tensor | None = None,
    rejected_traj: torch.Tensor | None = None,
    ref_traj: torch.Tensor | None = None,
    plan_mask: torch.Tensor | None = None,
    safety_weights: torch.Tensor | None = None,
    chosen_safety_cost: torch.Tensor | None = None,
    rejected_safety_cost: torch.Tensor | None = None,
    config: SafetyWeightedLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Safety-weighted DPO preference loss supporting log-prob or trajectory-energy mode.

    In log-prob mode, pass policy_chosen_logps and policy_rejected_logps
    (with optional ref_chosen_logps and ref_rejected_logps).
    In trajectory-energy mode, pass policy_traj, chosen_traj, and
    rejected_traj (with optional ref_traj and plan_mask).
    """
    cfg = config or SafetyWeightedLossConfig()
    logp_mode = policy_chosen_logps is not None or policy_rejected_logps is not None
    traj_mode = chosen_traj is not None or rejected_traj is not None

    if logp_mode and traj_mode:
        raise ValueError("Specify either log-prob DPO inputs or trajectory DPO inputs, not both")
    if not logp_mode and not traj_mode:
        raise ValueError("Must specify either log-prob DPO inputs or trajectory DPO inputs")

    if logp_mode:
        if policy_chosen_logps is None or policy_rejected_logps is None:
            raise ValueError("Both policy_chosen_logps and policy_rejected_logps are required")
        if policy_chosen_logps.ndim != 1 or policy_rejected_logps.shape != policy_chosen_logps.shape:
            raise ValueError(
                f"policy logps must be matching 1-D [B] tensors, got "
                f"{tuple(policy_chosen_logps.shape)} and {tuple(policy_rejected_logps.shape)}"
            )
        ref_tensor = policy_chosen_logps
        bsz = policy_chosen_logps.shape[0]
        device = policy_chosen_logps.device
        if bsz == 0:
            return _zero_like_scalar(ref_tensor), {
                "dpo_loss": 0.0,
                "dpo_accuracy": 0.0,
                "dpo_margin_mean": 0.0,
            }
        pc_in = (
            policy_chosen_logps
            if policy_chosen_logps.is_floating_point()
            else policy_chosen_logps.float()
        )
        pc, pc_fin = _sanitize_tensor(pc_in, max_abs=_MAX_LOGP)
        pr, pr_fin = _sanitize_tensor(
            policy_rejected_logps.to(device=device, dtype=pc.dtype), max_abs=_MAX_LOGP
        )
        valid = pc_fin & pr_fin
        if ref_chosen_logps is not None or ref_rejected_logps is not None:
            if ref_chosen_logps is None or ref_rejected_logps is None:
                raise ValueError("Provide both ref_chosen_logps and ref_rejected_logps together")
            if ref_chosen_logps.shape != (bsz,) or ref_rejected_logps.shape != (bsz,):
                raise ValueError("ref logps must have shape [B]")
            rc, rc_fin = _sanitize_tensor(
                ref_chosen_logps.to(device=device, dtype=pc.dtype), max_abs=_MAX_LOGP
            )
            rr, rr_fin = _sanitize_tensor(
                ref_rejected_logps.to(device=device, dtype=pc.dtype), max_abs=_MAX_LOGP
            )
            valid = valid & rc_fin & rr_fin
            margin = (pc - rc) - (pr - rr)
        else:
            margin = pc - pr
        dtype = pc.dtype
    else:
        if policy_traj is None or chosen_traj is None or rejected_traj is None:
            raise ValueError("policy_traj, chosen_traj, and rejected_traj are all required")
        ref_tensor = policy_traj
        bsz = policy_traj.shape[0]
        device = policy_traj.device
        if bsz == 0 or policy_traj.shape[1] == 0:
            return _zero_like_scalar(ref_tensor), {
                "dpo_loss": 0.0,
                "dpo_accuracy": 0.0,
                "dpo_margin_mean": 0.0,
            }
        pc, pc_val = _per_sample_neg_mse(policy_traj, chosen_traj, plan_mask, cfg)
        pr, pr_val = _per_sample_neg_mse(policy_traj, rejected_traj, plan_mask, cfg)
        valid = pc_val & pr_val
        if ref_traj is not None:
            with torch.no_grad():
                rc, rc_val = _per_sample_neg_mse(ref_traj, chosen_traj, plan_mask, cfg)
                rr, rr_val = _per_sample_neg_mse(ref_traj, rejected_traj, plan_mask, cfg)
            valid = valid & rc_val & rr_val
            margin = (pc - rc.to(device=device, dtype=pc.dtype)) - (
                pr - rr.to(device=device, dtype=pc.dtype)
            )
        else:
            margin = pc - pr
        dtype = pc.dtype

    # Per-sample safety weighting
    sample_w = torch.ones((bsz,), device=device, dtype=dtype)
    if safety_weights is not None:
        if safety_weights.ndim != 1 or safety_weights.shape[0] != bsz:
            raise ValueError(
                f"safety_weights must have shape [{bsz}], got {tuple(safety_weights.shape)}"
            )
        sw, sw_fin = _sanitize_tensor(
            safety_weights.to(device=device, dtype=dtype), max_abs=_MAX_LOGP
        )
        valid = valid & sw_fin
        sample_w = sample_w * sw.clamp(min=0.0)

    if chosen_safety_cost is not None or rejected_safety_cost is not None:
        if chosen_safety_cost is None or rejected_safety_cost is None:
            raise ValueError("Provide both chosen_safety_cost and rejected_safety_cost together")
        if chosen_safety_cost.shape != (bsz,) or rejected_safety_cost.shape != (bsz,):
            raise ValueError(f"safety cost tensors must have shape [{bsz}]")
        cc, cc_fin = _sanitize_tensor(
            chosen_safety_cost.to(device=device, dtype=dtype), max_abs=_MAX_LOGP
        )
        rcost, rc_fin = _sanitize_tensor(
            rejected_safety_cost.to(device=device, dtype=dtype), max_abs=_MAX_LOGP
        )
        valid = valid & cc_fin & rc_fin
        gap = F.relu(rcost - cc)
        sample_w = sample_w * (1.0 + cfg.safety_gap_weight_scale * gap)

    eff_w = torch.where(valid, sample_w, torch.zeros_like(sample_w))
    denom = eff_w.sum()
    if denom.item() <= 0.0:
        return _zero_like_scalar(ref_tensor), {
            "dpo_loss": 0.0,
            "dpo_accuracy": 0.0,
            "dpo_margin_mean": 0.0,
        }

    logits = cfg.dpo_beta * margin
    per_sample_loss = -F.logsigmoid(logits)
    loss = (per_sample_loss * eff_w).sum() / denom

    with torch.no_grad():
        v_count = float(valid.sum().item())
        acc = float((logits[valid] > 0.0).float().mean().item()) if v_count > 0.0 else 0.0
        mean_margin = float(margin[valid].mean().item()) if v_count > 0.0 else 0.0

    return loss, {
        "dpo_loss": float(loss.detach().item()),
        "dpo_accuracy": acc,
        "dpo_margin_mean": mean_margin,
    }


class SafetyWeightedDPOLoss(nn.Module):
    """Composable trajectory imitation + DPO + lead-car safety + comfort/jerk loss."""

    def __init__(self, config: SafetyWeightedLossConfig | None = None) -> None:
        super().__init__()
        self.config = config or SafetyWeightedLossConfig()

    def forward(
        self,
        pred_traj: torch.Tensor,
        *,
        target_traj: torch.Tensor | None = None,
        plan_mask: torch.Tensor | None = None,
        # Lead-car state
        lead_lon: torch.Tensor | None = None,
        lead_speed: torch.Tensor | None = None,
        lead_lat: torch.Tensor | None = None,
        lead_valid: torch.Tensor | None = None,
        # Comfort initial velocity
        init_vel: torch.Tensor | None = None,
        # DPO inputs (either log-prob or trajectory-energy mode)
        policy_chosen_logps: torch.Tensor | None = None,
        policy_rejected_logps: torch.Tensor | None = None,
        ref_chosen_logps: torch.Tensor | None = None,
        ref_rejected_logps: torch.Tensor | None = None,
        chosen_traj: torch.Tensor | None = None,
        rejected_traj: torch.Tensor | None = None,
        ref_traj: torch.Tensor | None = None,
        safety_weights: torch.Tensor | None = None,
        chosen_safety_cost: torch.Tensor | None = None,
        rejected_safety_cost: torch.Tensor | None = None,
    ) -> SafetyWeightedLossOutput:
        cfg = self.config
        metrics: dict[str, float] = {}

        if target_traj is not None and cfg.imitation_weight > 0.0:
            imitation, im_m = trajectory_imitation_loss(
                pred_traj, target_traj, plan_mask=plan_mask, config=cfg
            )
            metrics.update(im_m)
        else:
            imitation = _zero_like_scalar(pred_traj)
            metrics["imitation_loss"] = 0.0

        has_dpo = (
            policy_chosen_logps is not None
            or policy_rejected_logps is not None
            or chosen_traj is not None
            or rejected_traj is not None
        )
        if has_dpo and cfg.dpo_weight > 0.0:
            dpo, dpo_m = dpo_preference_loss(
                policy_chosen_logps=policy_chosen_logps,
                policy_rejected_logps=policy_rejected_logps,
                ref_chosen_logps=ref_chosen_logps,
                ref_rejected_logps=ref_rejected_logps,
                policy_traj=(
                    pred_traj if (chosen_traj is not None or rejected_traj is not None) else None
                ),
                chosen_traj=chosen_traj,
                rejected_traj=rejected_traj,
                ref_traj=ref_traj,
                plan_mask=plan_mask,
                safety_weights=safety_weights,
                chosen_safety_cost=chosen_safety_cost,
                rejected_safety_cost=rejected_safety_cost,
                config=cfg,
            )
            metrics.update(dpo_m)
        else:
            dpo = _zero_like_scalar(pred_traj)
            metrics["dpo_loss"] = 0.0

        if lead_lon is not None and cfg.lead_safety_weight > 0.0:
            lead_safety, lead_m = lead_car_safety_loss(
                pred_traj,
                lead_lon,
                lead_speed=lead_speed,
                lead_lat=lead_lat,
                lead_valid=lead_valid,
                plan_mask=plan_mask,
                config=cfg,
            )
            metrics.update(lead_m)
        else:
            lead_safety = _zero_like_scalar(pred_traj)
            metrics["lead_safety_loss"] = 0.0

        if cfg.comfort_weight > 0.0:
            comfort, comf_m = comfort_jerk_loss(
                pred_traj,
                plan_mask=plan_mask,
                init_vel=init_vel,
                config=cfg,
            )
            metrics.update(comf_m)
        else:
            comfort = _zero_like_scalar(pred_traj)
            metrics["comfort_loss"] = 0.0

        total = (
            cfg.imitation_weight * imitation
            + cfg.dpo_weight * dpo
            + cfg.lead_safety_weight * lead_safety
            + cfg.comfort_weight * comfort
        )
        metrics["total_loss"] = float(total.detach().item())
        return SafetyWeightedLossOutput(
            total=total,
            imitation=imitation,
            dpo=dpo,
            lead_safety=lead_safety,
            comfort=comfort,
            metrics=metrics,
        )


def temporal_action_jerk_loss(
    actions: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    velocity_weight: float = 0.08,
    jerk_weight: float = 0.06,
) -> torch.Tensor:
    """Inter-step temporal action-smoothness and steering-jerk regularizer.

    Penalizes consecutive active GRU control outputs across time:
      du_t = a_t - a_{t-1}
      d2u_t = du_t - du_{t-1}
      L_jerk = velocity_weight * mean(du_t^2) + jerk_weight * mean(d2u_t^2)

    Accepts actions of shape (B, T, D) or (T, D). Non-finite values are masked
    out safely so gradients stay finite.
    """
    _check_finite_float("velocity_weight", velocity_weight, min_value=0.0)
    _check_finite_float("jerk_weight", jerk_weight, min_value=0.0)
    if actions.ndim == 2:
        act = actions.unsqueeze(0)
        m_in = None if mask is None else mask.unsqueeze(0)
    elif actions.ndim == 3:
        act = actions
        m_in = mask
    else:
        raise ValueError(f"actions must have shape (B, T, D) or (T, D), got {tuple(actions.shape)}")

    bsz, steps, _dim = act.shape
    zero = _zero_like_scalar(act)
    if steps < 2:
        return zero

    finite_step = torch.isfinite(act).all(dim=-1)
    if m_in is not None:
        m_t = m_in.to(device=act.device, dtype=act.dtype).reshape(bsz, steps)
        step_valid = finite_step & torch.isfinite(m_t) & (m_t > 0.5)
    else:
        step_valid = finite_step

    act_safe = torch.where(torch.isfinite(act), act, torch.zeros_like(act))
    du = act_safe[:, 1:, :] - act_safe[:, :-1, :]
    du_valid = (step_valid[:, 1:] & step_valid[:, :-1]).to(dtype=act.dtype)
    du_sq = du.pow(2).mean(dim=-1)
    vel_loss = _masked_mean(du_sq, du_valid, act)

    if steps >= 3:
        d2u = du[:, 1:, :] - du[:, :-1, :]
        d2u_valid = (step_valid[:, 2:] & step_valid[:, 1:-1] & step_valid[:, :-2]).to(dtype=act.dtype)
        d2u_sq = d2u.pow(2).mean(dim=-1)
        acc_loss = _masked_mean(d2u_sq, d2u_valid, act)
    else:
        acc_loss = zero

    return float(velocity_weight) * vel_loss + float(jerk_weight) * acc_loss


__all__ = [
    "SafetyWeightedLossConfig",
    "SafetyWeightedLossOutput",
    "SafetyWeightedDPOLoss",
    "trajectory_imitation_loss",
    "lead_car_safety_loss",
    "comfort_jerk_loss",
    "dpo_preference_loss",
    "temporal_action_jerk_loss",
]
