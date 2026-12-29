"""Closed-Loop RL Phase 3a: opt-in offline hindsight preference (DPO) + SFT trajectory trainer.

Consumes ``(chosen, rejected)`` counterfactual mistake records and ``clean``
trajectory records aligned with ``python/train/plan_labels.py`` (``PLAN_STEPS=33``,
10 s quadratic horizon ``(x, y, yaw, speed)`` + lookahead ``(a_lat, a_lon)``) and
trains ``SceneNet(plan_head=True)`` with:

  - Continuous-trajectory DPO preference margin loss against a frozen reference
    snapshot (``pi_ref``) using masked Huber (smooth-L1) policy energy;
  - Supervised anchor loss on ``chosen`` trajectories (clean + mistake records)
    so the continuous plan head stays anchored to feasible trajectories;
  - Hard GTX 1080 Ti VRAM (``<= 4.0 GB``) and supervisor CPU RSS (``<= 12.0 GB``)
    budget guardrails enforced before training starts;
  - Strict default-OFF opt-in (``DPOTrainerConfig.enabled = False``).

Zero edits to live driving, safety (heartbeat/AEB/engage), or default SceneNet.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import sys
import tempfile
import zlib

try:
    import resource as _resource
except ImportError:  # Windows (Desktop-IQU45)
    _resource = None  # type: ignore[assignment]
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from python.train.plan_labels import (
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_FEAT,
    PLAN_STEPS,
    extract_lookahead_action,
    extract_plan_labels,
)

_LOG = logging.getLogger(__name__)

HARD_MAX_VRAM_GB = 4.0
BURST_MAX_VRAM_GB = 1.5
OFFLINE_FULL_MAX_VRAM_GB = 6.5
OFFLINE_MAX_VRAM_GB = 10.0
HARD_MAX_RSS_GB = 12.0
VRAM_TIERS: tuple[str, ...] = ("co_resident", "burst", "offline_full")
DEFAULT_CF_SEVERITY_WEIGHTS: dict[str, float] = {
    "good": 0.25,
    "non_ideal": 1.0,
    "bad": 2.0,
    "critical": 4.0,
}


def _current_rss_mb() -> float:
    """Return current process peak RSS in MiB (Linux, macOS, and Windows)."""
    if _resource is not None:
        ru = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(ru) / (1024.0 * 1024.0)
        return float(ru) / 1024.0
    if sys.platform == "win32":
        try:
            import ctypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def _finite_pos(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite positive float, got bool {val}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite, got {val}")
    return f


def _finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite non-negative float, got bool {val}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite, got {val}")
    return f


@dataclass
class DPOTrainerConfig:
    """Configuration for opt-in offline DPO + SFT training on SceneNet(--plan-head).

    ``enabled`` defaults to ``False`` (strict opt-in).
    """

    enabled: bool = False
    beta: float = 0.5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 4
    epochs: int = 3
    dpo_weight: float = 1.0
    supervised_weight: float = 1.0
    action_weight: float = 1.0
    grad_clip_norm: float = 5.0
    use_ref_model: bool = True
    plan_head_only: bool = False
    include_sim_rewind: bool = True
    seed: int = 42
    device: str = "cpu"
    vram_tier: str = "co_resident"
    frozen_backbone: bool = False
    grad_checkpoint: bool = False
    fp32_only: bool = True
    burn_in_frames: int = 30
    active_frames: int = 16
    tbptt_chunk_frames: int = 0
    loss_mode: str = "cf_ipo"
    ipo_weight: float = 0.35
    ipo_target_margin: float = 0.5
    dpop_weight: float = 0.50
    ema_anchor_weight: float = 0.12
    ema_decay: float = 0.985
    jerk_weight: float = 1.0
    jerk_vel_coeff: float = 0.08
    jerk_acc_coeff: float = 0.06
    lead_safety_weight: float = 0.25
    plan_weight: float = 0.5
    round_index: int = 0
    round_lr_decay: float = 0.82
    use_prioritized_replay: bool = True
    seed_ratio: float = 0.35
    offline_cf_ratio: float = 0.45
    sim_rewind_ratio: float = 0.20
    label_balance_alpha: float = 0.6
    severity_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CF_SEVERITY_WEIGHTS))
    max_vram_gb: float | None = None
    max_rss_gb: float = HARD_MAX_RSS_GB
    out_ckpt: Path | str | None = None
    allow_synthetic_strips: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_synthetic_strips, bool):
            raise ValueError("allow_synthetic_strips must be a bool")
        self.enabled = bool(self.enabled)
        self.beta = _finite_pos(self.beta, "beta")
        self.lr = _finite_pos(self.lr, "lr")
        self.weight_decay = _finite_nonneg(self.weight_decay, "weight_decay")
        if isinstance(self.batch_size, bool) or int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        self.batch_size = int(self.batch_size)
        if isinstance(self.epochs, bool) or int(self.epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        self.epochs = int(self.epochs)
        self.dpo_weight = _finite_nonneg(self.dpo_weight, "dpo_weight")
        self.supervised_weight = _finite_nonneg(self.supervised_weight, "supervised_weight")
        if self.dpo_weight + self.supervised_weight <= 0.0:
            raise ValueError("dpo_weight + supervised_weight must be > 0")
        self.action_weight = _finite_nonneg(self.action_weight, "action_weight")
        self.grad_clip_norm = _finite_nonneg(self.grad_clip_norm, "grad_clip_norm")
        self.use_ref_model = bool(self.use_ref_model)
        self.plan_head_only = bool(self.plan_head_only)
        self.include_sim_rewind = bool(self.include_sim_rewind)
        self.seed = int(self.seed)

        if self.vram_tier not in VRAM_TIERS:
            raise ValueError(f"vram_tier must be one of {VRAM_TIERS}, got {self.vram_tier!r}")
        if self.vram_tier == "burst":
            self.frozen_backbone = True
        else:
            self.frozen_backbone = bool(self.frozen_backbone)
        self.grad_checkpoint = bool(self.grad_checkpoint)
        self.fp32_only = bool(self.fp32_only)

        if isinstance(self.burn_in_frames, bool) or int(self.burn_in_frames) < 0:
            raise ValueError(f"burn_in_frames must be >= 0, got {self.burn_in_frames}")
        self.burn_in_frames = int(self.burn_in_frames)
        if isinstance(self.active_frames, bool) or int(self.active_frames) < 1:
            raise ValueError(f"active_frames must be >= 1, got {self.active_frames}")
        self.active_frames = int(self.active_frames)
        if isinstance(self.tbptt_chunk_frames, bool) or int(self.tbptt_chunk_frames) < 0:
            raise ValueError(f"tbptt_chunk_frames must be >= 0, got {self.tbptt_chunk_frames}")
        self.tbptt_chunk_frames = int(self.tbptt_chunk_frames)

        if self.loss_mode not in ("cf_ipo", "softplus"):
            raise ValueError(f"loss_mode must be 'cf_ipo' or 'softplus', got {self.loss_mode!r}")
        self.ipo_weight = _finite_nonneg(self.ipo_weight, "ipo_weight")
        self.ipo_target_margin = _finite_nonneg(self.ipo_target_margin, "ipo_target_margin")
        self.dpop_weight = _finite_nonneg(self.dpop_weight, "dpop_weight")
        self.ema_anchor_weight = _finite_nonneg(self.ema_anchor_weight, "ema_anchor_weight")
        self.ema_decay = _finite_nonneg(self.ema_decay, "ema_decay")
        if self.ema_decay > 1.0:
            raise ValueError(f"ema_decay must be within [0, 1], got {self.ema_decay}")
        self.jerk_weight = _finite_nonneg(self.jerk_weight, "jerk_weight")
        self.jerk_vel_coeff = _finite_nonneg(self.jerk_vel_coeff, "jerk_vel_coeff")
        self.jerk_acc_coeff = _finite_nonneg(self.jerk_acc_coeff, "jerk_acc_coeff")
        self.lead_safety_weight = _finite_nonneg(self.lead_safety_weight, "lead_safety_weight")
        self.plan_weight = _finite_nonneg(self.plan_weight, "plan_weight")
        if isinstance(self.round_index, bool) or int(self.round_index) < 0:
            raise ValueError(f"round_index must be >= 0, got {self.round_index}")
        self.round_index = int(self.round_index)
        self.round_lr_decay = _finite_pos(self.round_lr_decay, "round_lr_decay")
        if self.round_lr_decay > 1.0:
            raise ValueError(f"round_lr_decay must be in (0, 1], got {self.round_lr_decay}")

        self.use_prioritized_replay = bool(self.use_prioritized_replay)
        self.seed_ratio = _finite_nonneg(self.seed_ratio, "seed_ratio")
        self.offline_cf_ratio = _finite_nonneg(self.offline_cf_ratio, "offline_cf_ratio")
        self.sim_rewind_ratio = _finite_nonneg(self.sim_rewind_ratio, "sim_rewind_ratio")
        if self.seed_ratio + self.offline_cf_ratio + self.sim_rewind_ratio <= 0.0:
            raise ValueError("replay source ratios must sum to > 0")
        self.label_balance_alpha = _finite_nonneg(self.label_balance_alpha, "label_balance_alpha")
        sw = dict(DEFAULT_CF_SEVERITY_WEIGHTS)
        for k, v in dict(self.severity_weights).items():
            sw[str(k)] = _finite_pos(v, f"severity_weights[{k!r}]")
        self.severity_weights = sw

        tier_default = {
            "co_resident": HARD_MAX_VRAM_GB,
            "burst": BURST_MAX_VRAM_GB,
            "offline_full": OFFLINE_FULL_MAX_VRAM_GB,
        }[self.vram_tier]
        tier_cap = {
            "co_resident": HARD_MAX_VRAM_GB,
            "burst": BURST_MAX_VRAM_GB,
            "offline_full": OFFLINE_MAX_VRAM_GB,
        }[self.vram_tier]
        vram_val = tier_default if self.max_vram_gb is None else _finite_pos(self.max_vram_gb, "max_vram_gb")
        if vram_val > tier_cap + 1e-9:
            raise ValueError(
                f"max_vram_gb={vram_val} exceeds GTX 1080 Ti {self.vram_tier} hard cap {tier_cap} GB"
            )
        self.max_vram_gb = float(vram_val)

        self.max_rss_gb = _finite_pos(self.max_rss_gb, "max_rss_gb")
        if self.max_rss_gb > HARD_MAX_RSS_GB + 1e-9:
            raise ValueError(f"max_rss_gb={self.max_rss_gb} exceeds supervisor hard cap {HARD_MAX_RSS_GB} GB")
        if self.out_ckpt is not None:
            self.out_ckpt = Path(self.out_ckpt)


@dataclass
class DPOTrainResult:
    """Summary metrics from a DPO + SFT training run."""

    enabled: bool
    steps_run: int
    records_used: int
    pair_records: int
    clean_records: int
    records_skipped_rewind: int
    initial_loss: float
    final_loss: float
    initial_dpo_loss: float
    final_dpo_loss: float
    initial_sft_loss: float
    final_sft_loss: float
    initial_raw_margin: float
    final_raw_margin: float
    initial_dpo_margin: float
    final_dpo_margin: float
    estimated_vram_mb: float
    peak_rss_mb: float
    ckpt_path: str | None = None
    skipped_no_clip: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_fp32_precision(
    model: Any,
    *,
    fp32_only: bool = True,
    dtype: Any = None,
) -> None:
    """Enforce Pascal SM 6.1 (GTX 1080 Ti) pure-FP32 training invariant."""
    if not fp32_only:
        return
    import torch

    if dtype is not None and dtype != torch.float32:
        raise ValueError(f"GTX 1080 Ti Pascal SM 6.1 requires pure float32, got dtype={dtype}")
    for name, p in model.named_parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            raise ValueError(
                f"GTX 1080 Ti Pascal SM 6.1 requires float32 params; {name} has dtype={p.dtype}"
            )


def estimate_dpo_vram_bytes(
    model: Any,
    *,
    batch_size: int = 4,
    use_ref_model: bool = True,
    plan_head_only: bool = False,
    frozen_backbone: bool = False,
    grad_checkpoint: bool = False,
    active_frames: int = 1,
    burn_in_frames: int = 0,
) -> int:
    """Conservative FP32 VRAM estimate for SceneNet/RepViT DPO/CF-IPO-GRU training (bytes).

    Supports:
      - Tier A burst (frozen_backbone): <= 1.5 GB FP32
      - Co-resident live cap: <= 4.0 GB FP32
      - Tier B alternating full-unfreeze + grad_checkpoint: <= 6.5 GB FP32
    """
    del burn_in_frames  # burn-in runs under torch.no_grad() and does not retain autograd graph
    total_params = sum(int(p.numel()) for p in model.parameters())
    if plan_head_only:
        trainable_params = sum(
            int(p.numel())
            for name, p in model.named_parameters()
            if name.startswith("plan_traj_head") or name.startswith("plan_action_head")
        )
    elif frozen_backbone:
        trainable_params = sum(
            int(p.numel())
            for name, p in model.named_parameters()
            if not name.startswith("stem.") and p.requires_grad
        )
    else:
        trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

    param_bytes = total_params * 4
    opt_and_grad_bytes = trainable_params * 12  # grad + m + v (FP32 AdamW)
    ref_bytes = (total_params * 4) if use_ref_model else 0

    b = max(1, int(batch_size))
    t_act = max(1, int(active_frames))
    canvas_h = int(getattr(model, "canvas_h", 192))
    canvas_w = int(getattr(model, "canvas_w", 2272))
    input_bytes = b * 3 * canvas_h * canvas_w * 4
    if frozen_backbone:
        # Stem has zero backward activation graph; only input buffer + GRU/head activations
        act_mult = 2
    elif plan_head_only or grad_checkpoint:
        act_mult = 4
    else:
        act_mult = 16
    act_bytes = input_bytes * act_mult * t_act
    return int(param_bytes + opt_and_grad_bytes + ref_bytes + act_bytes)


def plan_energy(
    pred_traj: Any,
    pred_action: Any,
    target_traj: Any,
    target_mask: Any,
    target_action: Any,
    target_action_valid: Any,
    *,
    action_weight: float = 1.0,
) -> Any:
    """Per-sample masked Huber (smooth-L1, beta=1) energy E(pred, target) of shape ``(B,)``.

    Lower energy means closer to the target trajectory + lookahead action.
    Non-finite targets, predictions, or masks are masked out safely (zero NaN).
    """
    import torch
    import torch.nn.functional as F

    pt = pred_traj.reshape(pred_traj.shape[0], -1, PLAN_FEAT)
    gt = target_traj.reshape(target_traj.shape[0], -1, PLAN_FEAT).to(device=pt.device, dtype=pt.dtype)
    mk = target_mask.reshape(target_mask.shape[0], -1).to(device=pt.device, dtype=pt.dtype)
    steps = min(int(pt.shape[1]), int(gt.shape[1]), int(mk.shape[1]))
    pt, gt, mk = pt[:, :steps, :], gt[:, :steps, :], mk[:, :steps]

    finite = torch.isfinite(pt).all(dim=-1) & torch.isfinite(gt).all(dim=-1) & torch.isfinite(mk)
    m = torch.where(finite & (mk > 0.5), torch.ones_like(mk), torch.zeros_like(mk))
    pt_safe = torch.where(torch.isfinite(pt), pt, torch.zeros_like(pt))
    gt_safe = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    per_step = F.smooth_l1_loss(pt_safe, gt_safe, reduction="none").mean(dim=-1)
    traj_e = (per_step * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)

    pa = pred_action.reshape(pred_action.shape[0], -1)[:, :2]
    ga = target_action.reshape(target_action.shape[0], -1)[:, :2].to(device=pa.device, dtype=pa.dtype)
    va = target_action_valid.reshape(target_action_valid.shape[0], -1)[:, :2].to(device=pa.device, dtype=pa.dtype)
    ok_a = torch.isfinite(pa) & torch.isfinite(ga) & torch.isfinite(va) & (va > 0.5)
    ma = torch.where(ok_a, torch.ones_like(va), torch.zeros_like(va))
    pa_safe = torch.where(torch.isfinite(pa), pa, torch.zeros_like(pa))
    ga_safe = torch.where(torch.isfinite(ga), ga, torch.zeros_like(ga))
    per_a = F.smooth_l1_loss(pa_safe, ga_safe, reduction="none")
    act_e = (per_a * ma).sum(dim=-1) / ma.sum(dim=-1).clamp(min=1.0)

    return traj_e + float(action_weight) * act_e


def compute_dpo_plan_loss(
    *,
    pred_traj: Any,
    pred_action: Any,
    chosen_traj: Any,
    chosen_mask: Any,
    chosen_action: Any,
    chosen_action_valid: Any,
    rejected_traj: Any,
    rejected_mask: Any,
    rejected_action: Any,
    rejected_action_valid: Any,
    is_pair: Any,
    ref_traj: Any | None = None,
    ref_action: Any | None = None,
    beta: float = 0.5,
    dpo_weight: float = 1.0,
    supervised_weight: float = 1.0,
    action_weight: float = 1.0,
) -> dict[str, Any]:
    """Compute continuous-trajectory DPO preference loss + supervised anchor loss.

    With ``log_pi(y|x) = -E_pi(x, y)`` and ``log_ref(y|x) = -E_ref(x, y)``:
      - ``raw_margin = E_pi(rejected) - E_pi(chosen)`` (> 0 when policy prefers chosen)
      - ``dpo_margin = raw_margin - (E_ref(rejected) - E_ref(chosen))``
      - ``L_dpo = mean_{pairs}(softplus(-beta * dpo_margin))``
      - ``L_sft = mean_{all}(E_pi(chosen))``
      - ``loss = dpo_weight * L_dpo + supervised_weight * L_sft``
    """
    import torch
    import torch.nn.functional as F

    e_pi_chosen = plan_energy(
        pred_traj, pred_action,
        chosen_traj, chosen_mask, chosen_action, chosen_action_valid,
        action_weight=action_weight,
    )
    e_pi_rejected = plan_energy(
        pred_traj, pred_action,
        rejected_traj, rejected_mask, rejected_action, rejected_action_valid,
        action_weight=action_weight,
    )

    raw_margin_vec = e_pi_rejected - e_pi_chosen
    if ref_traj is not None and ref_action is not None:
        with torch.no_grad():
            e_ref_chosen = plan_energy(
                ref_traj, ref_action,
                chosen_traj, chosen_mask, chosen_action, chosen_action_valid,
                action_weight=action_weight,
            )
            e_ref_rejected = plan_energy(
                ref_traj, ref_action,
                rejected_traj, rejected_mask, rejected_action, rejected_action_valid,
                action_weight=action_weight,
            )
            ref_margin_vec = e_ref_rejected - e_ref_chosen
    else:
        ref_margin_vec = torch.zeros_like(raw_margin_vec)

    dpo_margin_vec = raw_margin_vec - ref_margin_vec
    pair_mask = torch.as_tensor(is_pair, device=pred_traj.device, dtype=pred_traj.dtype).reshape(-1)
    pair_count = pair_mask.sum()

    zero = e_pi_chosen.sum() * 0.0
    if float(pair_count.item()) > 0.5:
        per_dpo = F.softplus(-float(beta) * dpo_margin_vec)
        dpo_loss = (per_dpo * pair_mask).sum() / pair_count.clamp(min=1.0)
        raw_margin = (raw_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
        dpo_margin = (dpo_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
    else:
        dpo_loss = zero
        raw_margin = zero
        dpo_margin = zero

    sft_loss = e_pi_chosen.mean()
    total_loss = float(dpo_weight) * dpo_loss + float(supervised_weight) * sft_loss
    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss,
        "sft_loss": sft_loss,
        "raw_margin": raw_margin,
        "dpo_margin": dpo_margin,
    }


def ema_update_reference(ref_model: Any, policy_model: Any, *, decay: float = 0.985) -> None:
    """Update EMA reference model weights: theta_ref <- decay * theta_ref + (1 - decay) * theta."""
    import torch

    d = float(decay)
    if not math.isfinite(d) or d < 0.0 or d > 1.0:
        raise ValueError(f"ema decay must be finite within [0, 1], got {decay!r}")
    with torch.no_grad():
        for p_ref, p_pol in zip(ref_model.parameters(), policy_model.parameters()):
            p_ref.mul_(d).add_(p_pol.detach(), alpha=1.0 - d)


def rollout_gru_burnin_tbptt(
    model: Any,
    *,
    burn_in_strips: Any | None,
    active_strips: Any,
    burn_in_dts: Any | None = None,
    active_dts: Any | None = None,
    reset_mask: Any | None = None,
    tbptt_chunk_frames: int = 0,
    grad_checkpoint: bool = False,
    steer_lookahead_s: Any = None,
    accel_lookahead_s: Any = None,
) -> tuple[Any, Any, Any]:
    """Run R2D2-style GRU burn-in (no_grad + detach) followed by active TBPTT chunks.

    - Burn-in strips (B, T_burn, ...) run under torch.no_grad() to warm the GRU hidden state.
    - Hidden state and ring buffers are detached before the active window (zero gradient leak).
    - Optional reset_mask (B,) bool zeroes burned-in state for masked batch lanes.
    - Optional tbptt_chunk_frames > 0 detaches recurrent state between active chunks.
    """
    import torch

    act = active_strips if torch.is_tensor(active_strips) else torch.from_numpy(np.ascontiguousarray(active_strips))
    if act.dim() != 5:
        raise ValueError(f"active_strips must be 5D (B, T, ...), got {tuple(act.shape)}")
    bsz, t_act = int(act.shape[0]), int(act.shape[1])
    if t_act < 1:
        raise ValueError(f"active_strips must have T >= 1, got {t_act}")
    device = act.device

    def _detach_state(st: Any) -> Any:
        from python.train.scene_net import SceneState

        return SceneState(
            h=st.h.detach().clone(),
            tokens=st.tokens.detach().clone(),
            mask=st.mask.detach().clone(),
        )

    state = model.initial_state(batch=bsz)
    if hasattr(state, "h") and state.h is not None:
        state.h = state.h.to(device=device)
    if hasattr(state, "tokens") and state.tokens is not None:
        state.tokens = state.tokens.to(device=device)
    if hasattr(state, "mask") and state.mask is not None:
        state.mask = state.mask.to(device=device)

    if burn_in_strips is not None:
        burn = burn_in_strips if torch.is_tensor(burn_in_strips) else torch.from_numpy(np.ascontiguousarray(burn_in_strips))
        if burn.dim() != 5:
            raise ValueError(f"burn_in_strips must be 5D (B, T_burn, ...), got {tuple(burn.shape)}")
        t_burn = int(burn.shape[1])
        if t_burn > 0:
            b_dts = burn_in_dts if burn_in_dts is not None else torch.full((bsz, t_burn), 0.1, device=device, dtype=torch.float32)
            with torch.no_grad():
                _, state, _ = model.forward_window(
                    burn,
                    b_dts,
                    state,
                    steer_lookahead_s=steer_lookahead_s,
                    accel_lookahead_s=accel_lookahead_s,
                )
            state = _detach_state(state)

    if reset_mask is not None:
        rm = torch.as_tensor(reset_mask, device=device, dtype=torch.bool).reshape(bsz)
        if bool(rm.any()):
            fresh = model.initial_state(batch=bsz)
            state.h[:, rm, :] = fresh.h.to(device=device)[:, rm, :]
            state.tokens[rm] = fresh.tokens.to(device=device)[rm]
            state.mask[rm] = fresh.mask.to(device=device)[rm]

    a_dts = active_dts if active_dts is not None else torch.full((bsz, t_act), 0.1, device=device, dtype=torch.float32)
    chunk = t_act if int(tbptt_chunk_frames) <= 0 else int(tbptt_chunk_frames)

    traj_chunks: list[Any] = []
    act_chunks: list[Any] = []
    plan_steps = int(getattr(model, "plan_steps", PLAN_STEPS))
    from python.train.scene_net import SceneState
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    use_ckpt = bool(grad_checkpoint) and bool(torch.is_grad_enabled())
    for start in range(0, t_act, chunk):
        end = min(t_act, start + chunk)
        c_len = end - start
        if start > 0:
            state = _detach_state(state)
        act_slice = act[:, start:end]
        dt_slice = a_dts[:, start:end]
        if use_ckpt:
            def _ckpt_chunk(
                x_in: Any,
                dt_in: Any,
                h_in: Any,
                tok_in: Any,
                msk_in: Any,
            ) -> tuple[Any, Any, Any, Any, Any]:
                st_in = SceneState(h=h_in, tokens=tok_in, mask=msk_in)
                p_out, st_out, _ = model.forward_window(
                    x_in,
                    dt_in,
                    st_in,
                    steer_lookahead_s=steer_lookahead_s,
                    accel_lookahead_s=accel_lookahead_s,
                )
                return p_out.plan_traj, p_out.plan_action, st_out.h, st_out.tokens, st_out.mask

            pt_c, pa_c, h_new, tok_new, msk_new = _torch_checkpoint(
                _ckpt_chunk,
                act_slice,
                dt_slice,
                state.h,
                state.tokens,
                state.mask,
                use_reentrant=False,
            )
            state = SceneState(h=h_new, tokens=tok_new, mask=msk_new)
            traj_chunks.append(pt_c.reshape(bsz, c_len, plan_steps, PLAN_FEAT))
            act_chunks.append(pa_c.reshape(bsz, c_len, 2))
        else:
            pred_c, state, _ = model.forward_window(
                act_slice,
                dt_slice,
                state,
                steer_lookahead_s=steer_lookahead_s,
                accel_lookahead_s=accel_lookahead_s,
            )
            traj_chunks.append(pred_c.plan_traj.reshape(bsz, c_len, plan_steps, PLAN_FEAT))
            act_chunks.append(pred_c.plan_action.reshape(bsz, c_len, 2))

    pred_traj = torch.cat(traj_chunks, dim=1)
    pred_action = torch.cat(act_chunks, dim=1)
    return pred_traj, pred_action, state


def compute_cf_ipo_gru_loss(
    *,
    pred_traj: Any,
    pred_action: Any,
    chosen_traj: Any,
    chosen_mask: Any,
    chosen_action: Any,
    chosen_action_valid: Any,
    rejected_traj: Any,
    rejected_mask: Any,
    rejected_action: Any,
    rejected_action_valid: Any,
    is_pair: Any,
    ref_traj: Any | None = None,
    ref_action: Any | None = None,
    causal_weights: Any | None = None,
    severity_weights: Any | None = None,
    ipo_weight: float = 0.35,
    ipo_target_margin: float = 0.5,
    dpop_weight: float = 0.50,
    ema_anchor_weight: float = 0.12,
    jerk_weight: float = 1.0,
    jerk_vel_coeff: float = 0.08,
    jerk_acc_coeff: float = 0.06,
    lead_safety_weight: float = 0.25,
    plan_weight: float = 0.5,
    action_weight: float = 1.0,
    lead_lon: Any | None = None,
    lead_speed: Any | None = None,
    lead_lat: Any | None = None,
    lead_valid: Any | None = None,
) -> dict[str, Any]:
    """GVD-CF-IPO-GRU critic-free preference + counterfactual loss.

    Computes:
      L_total = L_CF + ipo_weight * L_IPO + dpop_weight * L_DPOP
              + ema_anchor_weight * L_EMA_TR + jerk_weight * L_jerk
              + lead_safety_weight * L_lead_safety

    Accepts either single-step tensors (B, K, 4) / (B, 2) or sequence tensors
    (B, T, K, 4) / (B, T, 2). Non-finite values are masked out safely.
    """
    import torch
    import torch.nn.functional as F
    from python.rl.safety_weighted_loss import lead_car_safety_loss, temporal_action_jerk_loss

    is_seq = pred_traj.ndim == 4
    if is_seq:
        bsz, t_len = int(pred_traj.shape[0]), int(pred_traj.shape[1])
        pt_flat = pred_traj.reshape(bsz * t_len, pred_traj.shape[2], PLAN_FEAT)
        pa_flat = pred_action.reshape(bsz * t_len, -1)[:, :2]
        ct_flat = chosen_traj.reshape(bsz * t_len, chosen_traj.shape[2], PLAN_FEAT)
        cm_flat = chosen_mask.reshape(bsz * t_len, -1)
        ca_flat = chosen_action.reshape(bsz * t_len, -1)[:, :2]
        cav_flat = chosen_action_valid.reshape(bsz * t_len, -1)[:, :2]
        rt_flat = rejected_traj.reshape(bsz * t_len, rejected_traj.shape[2], PLAN_FEAT)
        rm_flat = rejected_mask.reshape(bsz * t_len, -1)
        ra_flat = rejected_action.reshape(bsz * t_len, -1)[:, :2]
        rav_flat = rejected_action_valid.reshape(bsz * t_len, -1)[:, :2]
        reft_flat = None if ref_traj is None else ref_traj.reshape(bsz * t_len, ref_traj.shape[2], PLAN_FEAT)
        refa_flat = None if ref_action is None else ref_action.reshape(bsz * t_len, -1)[:, :2]
    else:
        bsz, t_len = int(pred_traj.shape[0]), 1
        pt_flat = pred_traj.reshape(bsz, -1, PLAN_FEAT)
        pa_flat = pred_action.reshape(bsz, -1)[:, :2]
        ct_flat = chosen_traj.reshape(bsz, -1, PLAN_FEAT)
        cm_flat = chosen_mask.reshape(bsz, -1)
        ca_flat = chosen_action.reshape(bsz, -1)[:, :2]
        cav_flat = chosen_action_valid.reshape(bsz, -1)[:, :2]
        rt_flat = rejected_traj.reshape(bsz, -1, PLAN_FEAT)
        rm_flat = rejected_mask.reshape(bsz, -1)
        ra_flat = rejected_action.reshape(bsz, -1)[:, :2]
        rav_flat = rejected_action_valid.reshape(bsz, -1)[:, :2]
        reft_flat = None if ref_traj is None else ref_traj.reshape(bsz, -1, PLAN_FEAT)
        refa_flat = None if ref_action is None else ref_action.reshape(bsz, -1)[:, :2]

    device = pt_flat.device
    dtype = pt_flat.dtype

    def _step_energy(p_t: Any, p_a: Any, g_t: Any, g_m: Any, g_a: Any, g_av: Any) -> Any:
        # Action + plan_weight * traj Huber energy per (B*T)
        g_t = g_t.to(device=device, dtype=dtype)
        g_m = g_m.to(device=device, dtype=dtype)
        g_a = g_a.to(device=device, dtype=dtype)
        g_av = g_av.to(device=device, dtype=dtype)
        steps = min(int(p_t.shape[1]), int(g_t.shape[1]), int(g_m.shape[1]))
        pt_s, gt_s, gm_s = p_t[:, :steps, :], g_t[:, :steps, :], g_m[:, :steps]
        fin_t = torch.isfinite(pt_s).all(dim=-1) & torch.isfinite(gt_s).all(dim=-1) & torch.isfinite(gm_s)
        m_t = torch.where(fin_t & (gm_s > 0.5), torch.ones_like(gm_s), torch.zeros_like(gm_s))
        pt_safe = torch.where(torch.isfinite(pt_s), pt_s, torch.zeros_like(pt_s))
        gt_safe = torch.where(torch.isfinite(gt_s), gt_s, torch.zeros_like(gt_s))
        traj_e = (F.smooth_l1_loss(pt_safe, gt_safe, reduction="none").mean(dim=-1) * m_t).sum(dim=-1) / m_t.sum(dim=-1).clamp(min=1.0)

        fin_a = torch.isfinite(p_a) & torch.isfinite(g_a) & torch.isfinite(g_av) & (g_av > 0.5)
        pa_safe = torch.where(fin_a, p_a, torch.zeros_like(p_a))
        ga_safe = torch.where(fin_a, g_a, torch.zeros_like(g_a))
        va_f = fin_a.to(dtype=dtype)
        act_e = (F.smooth_l1_loss(pa_safe, ga_safe, reduction="none") * va_f).sum(dim=-1) / va_f.sum(dim=-1).clamp(min=1.0)
        return float(action_weight) * act_e + float(plan_weight) * traj_e

    e_pi_c_step = _step_energy(pt_flat, pa_flat, ct_flat, cm_flat, ca_flat, cav_flat).reshape(bsz, t_len)
    e_pi_r_step = _step_energy(pt_flat, pa_flat, rt_flat, rm_flat, ra_flat, rav_flat).reshape(bsz, t_len)

    if causal_weights is not None:
        cw = torch.as_tensor(causal_weights, device=device, dtype=dtype).reshape(bsz, t_len)
        cw = torch.where(torch.isfinite(cw) & (cw > 0.0), cw, torch.zeros_like(cw))
        cw_sum = cw.sum(dim=1, keepdim=True)
        cw = torch.where(cw_sum > 0.0, cw / cw_sum.clamp(min=1e-8), torch.full_like(cw, 1.0 / float(t_len)))
    else:
        cw = torch.full((bsz, t_len), 1.0 / float(t_len), device=device, dtype=dtype)

    e_pi_c = (e_pi_c_step * cw).sum(dim=1)
    e_pi_r = (e_pi_r_step * cw).sum(dim=1)
    raw_margin_vec = e_pi_r - e_pi_c

    if reft_flat is not None and refa_flat is not None:
        with torch.no_grad():
            e_ref_c_step = _step_energy(reft_flat, refa_flat, ct_flat, cm_flat, ca_flat, cav_flat).reshape(bsz, t_len)
            e_ref_r_step = _step_energy(reft_flat, refa_flat, rt_flat, rm_flat, ra_flat, rav_flat).reshape(bsz, t_len)
            e_ref_c = (e_ref_c_step * cw).sum(dim=1)
            e_ref_r = (e_ref_r_step * cw).sum(dim=1)
            ref_margin_vec = e_ref_r - e_ref_c
    else:
        e_ref_c = e_pi_c.detach()
        ref_margin_vec = torch.zeros_like(raw_margin_vec)

    dpo_margin_vec = raw_margin_vec - ref_margin_vec

    # Bounded severity-advantage weight: clip(1.0 + 0.35 * (sev_w - 1.0), 1.0, 2.5)
    if severity_weights is not None:
        sw = torch.as_tensor(severity_weights, device=device, dtype=dtype).reshape(bsz)
        sw = torch.where(torch.isfinite(sw), sw, torch.ones_like(sw))
        w_adv = torch.clamp(1.0 + 0.35 * (sw - 1.0), min=1.0, max=2.5)
    else:
        w_adv = torch.ones((bsz,), device=device, dtype=dtype)

    pair_mask = torch.as_tensor(is_pair, device=device, dtype=dtype).reshape(bsz)
    pair_count = pair_mask.sum()
    zero = e_pi_c.sum() * 0.0

    # 1. Advantage-weighted counterfactual anchor L_CF
    cf_loss = (w_adv * e_pi_c).mean()

    # 2. IPO quadratic margin + 3. DPOP positive-likelihood clamp
    if float(pair_count.item()) > 0.5:
        per_ipo = w_adv * (dpo_margin_vec - float(ipo_target_margin)).pow(2)
        ipo_loss = (per_ipo * pair_mask).sum() / pair_count.clamp(min=1.0)
        per_dpop = w_adv * torch.clamp(e_pi_c - e_ref_c, min=0.0)
        dpop_loss = (per_dpop * pair_mask).sum() / pair_count.clamp(min=1.0)
        raw_margin = (raw_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
        dpo_margin = (dpo_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
    else:
        ipo_loss = zero
        dpop_loss = zero
        raw_margin = zero
        dpo_margin = zero

    # 4. EMA reference trust-region anchor L_EMA_TR
    if reft_flat is not None and refa_flat is not None and float(ema_anchor_weight) > 0.0:
        fin_pa = torch.isfinite(pa_flat) & torch.isfinite(refa_flat)
        pa_s = torch.where(fin_pa, pa_flat, torch.zeros_like(pa_flat))
        ra_s = torch.where(fin_pa, refa_flat.detach(), torch.zeros_like(refa_flat))
        mse_a = ((pa_s - ra_s).pow(2) * fin_pa.to(dtype)).sum() / fin_pa.to(dtype).sum().clamp(min=1.0)

        fin_pt = torch.isfinite(pt_flat) & torch.isfinite(reft_flat)
        pt_s = torch.where(fin_pt, pt_flat, torch.zeros_like(pt_flat))
        rt_s = torch.where(fin_pt, reft_flat.detach(), torch.zeros_like(reft_flat))
        mse_t = ((pt_s - rt_s).pow(2) * fin_pt.to(dtype)).sum() / fin_pt.to(dtype).sum().clamp(min=1.0)
        ema_tr_loss = mse_a + float(plan_weight) * mse_t
    else:
        ema_tr_loss = zero

    # 5. Inter-step temporal steering-jerk regularizer L_jerk
    if is_seq and t_len >= 2 and float(jerk_weight) > 0.0:
        jerk_loss = temporal_action_jerk_loss(
            pred_action,
            velocity_weight=float(jerk_vel_coeff),
            jerk_weight=float(jerk_acc_coeff),
        )
    else:
        jerk_loss = zero

    # 6. Lead-car corridor safety loss L_lead_safety (wired to safety_weighted_loss.py)
    if lead_lon is not None and float(lead_safety_weight) > 0.0:
        lead_loss, _ = lead_car_safety_loss(
            pt_flat,
            lead_lon,
            lead_speed=lead_speed,
            lead_lat=lead_lat,
            lead_valid=lead_valid,
            plan_mask=cm_flat,
        )
    else:
        lead_loss = zero

    total_loss = (
        cf_loss
        + float(ipo_weight) * ipo_loss
        + float(dpop_weight) * dpop_loss
        + float(ema_anchor_weight) * ema_tr_loss
        + float(jerk_weight) * jerk_loss
        + float(lead_safety_weight) * lead_loss
    )
    return {
        "loss": total_loss,
        "dpo_loss": ipo_loss,
        "sft_loss": cf_loss,
        "cf_loss": cf_loss,
        "ipo_loss": ipo_loss,
        "dpop_loss": dpop_loss,
        "ema_tr_loss": ema_tr_loss,
        "jerk_loss": jerk_loss,
        "lead_safety_loss": lead_loss,
        "raw_margin": raw_margin,
        "dpo_margin": dpo_margin,
    }


class StratifiedRLSampler:
    """39-label stratified prioritized replay sampler wiring PrioritizedReplayBuffer.

    Maintains three source pools (seed 35%, offline_cf 45%, sim_rewind 20%) with
    inverse-frequency label balancing p_k ~ n_k^(-0.6) and severity weights
    {good: 0.25, non_ideal: 1.0, bad: 2.0, critical: 4.0}. Gracefully redistributes
    slots if any source pool is empty (zero empty-bucket crashes).
    """

    def __init__(
        self,
        items: Sequence[dict[str, Any]],
        *,
        seed_ratio: float = 0.35,
        offline_cf_ratio: float = 0.45,
        sim_rewind_ratio: float = 0.20,
        label_balance_alpha: float = 0.6,
        severity_weights: Mapping[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        from python.rl.prioritized_replay import PrioritizedReplayBuffer, ReplayConfig, ReplayItem

        self._ratios = {
            "seed": _finite_nonneg(seed_ratio, "seed_ratio"),
            "offline_cf": _finite_nonneg(offline_cf_ratio, "offline_cf_ratio"),
            "sim_rewind": _finite_nonneg(sim_rewind_ratio, "sim_rewind_ratio"),
        }
        if sum(self._ratios.values()) <= 0.0:
            raise ValueError("source ratios must sum to > 0")
        sw = dict(DEFAULT_CF_SEVERITY_WEIGHTS)
        if severity_weights is not None:
            for k, v in severity_weights.items():
                sw[str(k)] = _finite_pos(v, f"severity_weights[{k!r}]")

        self._rng = np.random.default_rng(int(seed))
        self._by_id: dict[str, dict[str, Any]] = {}
        self._pool_of_id: dict[str, str] = {}
        self._buffers: dict[str, PrioritizedReplayBuffer] = {}

        grouped: dict[str, list[dict[str, Any]]] = {"seed": [], "offline_cf": [], "sim_rewind": []}
        for idx, rec in enumerate(items):
            item_id = str(rec.get("item_id") or f"item_{idx}")
            src = str(rec.get("source") or "")
            if src not in grouped:
                if bool(rec.get("needs_sim_rewind", False)):
                    src = "sim_rewind"
                elif not bool(rec.get("is_pair", False)):
                    src = "seed"
                else:
                    src = "offline_cf"
            rec_ref = dict(rec)
            rec_ref["item_id"] = item_id
            rec_ref["source"] = src
            grouped[src].append(rec_ref)
            self._by_id[item_id] = rec_ref
            self._pool_of_id[item_id] = src

        for pool_idx, (pool_name, pool_items) in enumerate(grouped.items()):
            cap = max(16, len(pool_items) + 4)
            rcfg = ReplayConfig(
                capacity=cap,
                seed_ratio=0.0,
                alpha=0.5,
                eps=0.05,
                severity_weights=sw,
                label_balance_alpha=float(label_balance_alpha),
                recency_half_life=4.0,
                seed=int(seed) + pool_idx * 97 + 1,
            )
            buf = PrioritizedReplayBuffer(rcfg)
            for rec in pool_items:
                sev = str(rec.get("severity") or ("good" if pool_name == "seed" else "non_ideal"))
                if sev not in ("good", "non_ideal", "bad", "critical"):
                    sev = "non_ideal"
                lbl = str(rec.get("label") or rec.get("reason") or ("clean" if pool_name == "seed" else "unknown"))
                gap = float(rec.get("margin_gap", 0.5))
                if not math.isfinite(gap):
                    gap = 0.5
                buf.add(
                    ReplayItem(
                        item_id=str(rec["item_id"]),
                        source="seed" if pool_name == "seed" else "rl_failure",
                        severity=sev,
                        label=lbl,
                        margin_gap=gap,
                    )
                )
            self._buffers[pool_name] = buf

    def _allocate_counts(self, batch_size: int) -> dict[str, int]:
        active = [k for k, buf in self._buffers.items() if len(buf) > 0]
        if not active:
            return {"seed": 0, "offline_cf": 0, "sim_rewind": 0}
        weights = np.array([max(1e-9, self._ratios[k]) for k in active], dtype=np.float64)
        weights /= float(np.sum(weights))
        raw = weights * float(batch_size)
        counts = np.floor(raw).astype(int)
        rem = int(batch_size) - int(np.sum(counts))
        if rem > 0:
            frac = raw - counts
            order = np.argsort(-frac)
            for idx in order[:rem]:
                counts[int(idx)] += 1
        out = {"seed": 0, "offline_cf": 0, "sim_rewind": 0}
        for k, c in zip(active, counts.tolist()):
            out[k] = int(c)
        return out

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        bsz = max(1, int(batch_size))
        alloc = self._allocate_counts(bsz)
        out: list[dict[str, Any]] = []
        for pool_name, k in alloc.items():
            if k <= 0:
                continue
            buf = self._buffers[pool_name]
            sb = buf.sample(k, replace=(k > len(buf)))
            for it in sb.items:
                out.append(self._by_id[it.item_id])
        self._rng.shuffle(out)
        return out

    def update_priorities(self, item_ids: Sequence[str], margin_gaps: Sequence[float]) -> None:
        by_pool: dict[str, tuple[list[str], list[float]]] = {}
        for iid, gap in zip(item_ids, margin_gaps):
            pool = self._pool_of_id.get(str(iid))
            if pool is None:
                continue
            g = float(gap) if math.isfinite(float(gap)) else 0.5
            ids_l, gaps_l = by_pool.setdefault(pool, ([], []))
            ids_l.append(str(iid))
            gaps_l.append(g)
        for pool, (ids_l, gaps_l) in by_pool.items():
            self._buffers[pool].update_priorities(ids_l, gaps_l)


def _extract_side(side: Mapping[str, Any], steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one trajectory/action side (compatible with Phase 2 + #381 plan_labels schemas)."""
    raw_traj = side.get("plan_traj")
    if raw_traj is None:
        raw_traj = side.get("traj")
    if raw_traj is None:
        raise ValueError("record side missing 'plan_traj' / 'traj'")
    traj = np.asarray(raw_traj, dtype=np.float32).reshape(-1, PLAN_FEAT)
    orig_n = min(steps, traj.shape[0])
    if traj.shape[0] != steps:
        out = np.zeros((steps, PLAN_FEAT), dtype=np.float32)
        out[:orig_n] = traj[:orig_n]
        traj = out

    raw_mask = side.get("plan_mask")
    if raw_mask is None:
        raw_mask = side.get("mask")
    if raw_mask is None:
        mask = np.isfinite(traj).all(axis=-1).astype(np.float32)
        if orig_n < steps:
            mask[orig_n:] = 0.0
    else:
        mask = np.asarray(raw_mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != steps:
            out_m = np.zeros((steps,), dtype=np.float32)
            n = min(steps, mask.shape[0])
            out_m[:n] = mask[:n]
            mask = out_m

    raw_act = side.get("plan_action")
    if raw_act is None:
        raw_act = side.get("action")
    if raw_act is None:
        a_lat = side.get("a_lat")
        a_lon = side.get("a_lon")
        if a_lat is not None and a_lon is not None:
            raw_act = [float(a_lat), float(a_lon)]
    if raw_act is None:
        act = np.zeros((2,), dtype=np.float32)
        act_valid = np.zeros((2,), dtype=np.float32)
    else:
        act = np.asarray(raw_act, dtype=np.float32).reshape(-1)[:2]
        if act.shape[0] < 2:
            act = np.pad(act, (0, 2 - act.shape[0]))
        raw_av = side.get("plan_action_valid")
        if raw_av is None:
            raw_av = side.get("action_valid")
        if raw_av is None:
            act_valid = np.isfinite(act).astype(np.float32)
        else:
            act_valid = np.asarray(raw_av, dtype=np.float32).reshape(-1)[:2]
            if act_valid.shape[0] < 2:
                act_valid = np.pad(act_valid, (0, 2 - act_valid.shape[0]))
    return traj, mask, act, act_valid


class _NoUsableClip(Exception):
    """A record has no usable image and synthetic strips are disabled."""


def _load_clip_strip(
    rec: Mapping[str, Any], frame_index: Any, canvas_h: int, canvas_w: int
) -> np.ndarray | None:
    clip_dir = rec.get("clip_dir")
    if clip_dir is None or frame_index is None:
        return None
    try:
        if not (Path(clip_dir) / "raw_layout.json").is_file():
            return None
        from python.train.scene_loader import load_canvas

        bgr = load_canvas(Path(clip_dir), int(frame_index))
        if bgr is None:
            return None
        arr = np.asarray(bgr)
        if arr.shape != (canvas_h, canvas_w, 3):
            return None
        rgb = arr[:, :, ::-1].astype(np.float32) / 255.0
        if not np.isfinite(rgb).all():
            return None
        return np.transpose(rgb, (2, 0, 1)).copy()
    except Exception:
        return None


def _strip_tensor_for_frame(
    rec: Mapping[str, Any],
    frame_index: int,
    canvas_h: int,
    canvas_w: int,
    *,
    allow_synthetic_strips: bool = False,
) -> np.ndarray:
    """Return float32 (3, H, W) in [0, 1] for a specific frame_index."""
    loaded = _load_clip_strip(rec, frame_index, canvas_h, canvas_w)
    if loaded is not None:
        return loaded
    if not allow_synthetic_strips:
        raise _NoUsableClip()
    rec_key = str(rec.get("event_id") or rec.get("segment_id") or "0")
    seed_str = f"{rec_key}:f{int(frame_index)}"
    seed = zlib.crc32(seed_str.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(3, canvas_h, canvas_w)).astype(np.float32)


def _strip_tensor_from_record(
    rec: Mapping[str, Any],
    canvas_h: int,
    canvas_w: int,
    *,
    allow_synthetic_strips: bool = False,
) -> np.ndarray:
    """Return float32 ``(3, H, W)`` in ``[0, 1]`` from preloaded strip or clip canvas."""
    strip = rec.get("strip")
    if strip is not None:
        arr = np.asarray(strip, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 3:
            return arr
        if arr.ndim == 3 and arr.shape[2] == 3:
            # HWC uint8/float -> CHW float [0, 1]
            if arr.max() > 1.5:
                arr = arr / 255.0
            return np.transpose(arr, (2, 0, 1)).astype(np.float32)
    loaded = _load_clip_strip(rec, rec.get("frame_index"), canvas_h, canvas_w)
    if loaded is not None:
        return loaded
    if not allow_synthetic_strips:
        raise _NoUsableClip()
    # Opt-in deterministic fallback feature canvas derived from record id when no image exists
    seed_str = str(rec.get("segment_id") or rec.get("frame_index") or "0")
    seed = zlib.crc32(seed_str.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(3, canvas_h, canvas_w)).astype(np.float32)


def _require_positive_active_frames(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"effective_active_frames must be a positive integer, got {value!r}")
    return value

def _normalize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    plan_steps: int,
    canvas_h: int,
    canvas_w: int,
    include_sim_rewind: bool,
    max_burn_in_frames: int = 10,
    max_active_frames: int = 16,
    allow_synthetic_strips: bool = False,
    no_clip_count: list[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Validate and normalize raw records into tensor-ready dicts."""
    out: list[dict[str, Any]] = []
    skipped_rewind = 0
    skipped_no_clip = 0
    for rec in records:
        if bool(rec.get("needs_sim_rewind", False)) and not include_sim_rewind:
            skipped_rewind += 1
            continue
        chosen_src = rec.get("chosen") if isinstance(rec.get("chosen"), Mapping) else rec
        c_traj, c_mask, c_act, c_av = _extract_side(chosen_src, plan_steps)

        rej_src = rec.get("rejected")
        is_pair = isinstance(rej_src, Mapping)
        if is_pair:
            r_traj, r_mask, r_act, r_av = _extract_side(rej_src, plan_steps)
        else:
            r_traj = np.zeros_like(c_traj)
            r_mask = np.zeros_like(c_mask)
            r_act = np.zeros_like(c_act)
            r_av = np.zeros_like(c_av)

        needs_rw = bool(rec.get("needs_sim_rewind", False))
        sev = str(rec.get("severity") or ("good" if not is_pair else "non_ideal"))
        lbl = str(rec.get("label") or rec.get("reason") or ("clean" if not is_pair else "unknown"))
        src = str(rec.get("source") or ("sim_rewind" if needs_rw else ("seed" if not is_pair else "offline_cf")))
        try:
            act_strips_raw = rec.get("active_strips")
            burn_strips_raw = rec.get("burn_in_strips")
            act_strips_arr: np.ndarray | None
            if act_strips_raw is not None:
                act_strips_arr = np.asarray(act_strips_raw, dtype=np.float32)
            else:
                act_idx_raw = rec.get("active_frame_indices")
                if (
                    isinstance(act_idx_raw, Sequence)
                    and not isinstance(act_idx_raw, (str, bytes))
                    and len(act_idx_raw) > 0
                ):
                    act_indices = [int(i) for i in act_idx_raw]
                    if int(max_active_frames) > 0 and len(act_indices) > int(max_active_frames):
                        act_indices = act_indices[-int(max_active_frames) :]
                    act_strips_arr = np.stack(
                        [_strip_tensor_for_frame(
                            rec,
                            fi,
                            canvas_h,
                            canvas_w,
                            allow_synthetic_strips=allow_synthetic_strips,
                        ) for fi in act_indices],
                        axis=0,
                    )
                else:
                    act_strips_arr = None
            is_seq = act_strips_arr is not None and act_strips_arr.ndim == 4 and act_strips_arr.shape[0] > 0

            burn_strips_arr: np.ndarray | None
            if burn_strips_raw is not None:
                burn_strips_arr = np.asarray(burn_strips_raw, dtype=np.float32)
            elif is_seq and int(max_burn_in_frames) > 0:
                burn_idx_raw = rec.get("burn_in_frame_indices")
                if (
                    isinstance(burn_idx_raw, Sequence)
                    and not isinstance(burn_idx_raw, (str, bytes))
                    and len(burn_idx_raw) > 0
                ):
                    burn_indices = [int(i) for i in burn_idx_raw][-int(max_burn_in_frames) :]
                    burn_strips_arr = np.stack(
                        [_strip_tensor_for_frame(
                            rec,
                            fi,
                            canvas_h,
                            canvas_w,
                            allow_synthetic_strips=allow_synthetic_strips,
                        ) for fi in burn_indices],
                        axis=0,
                    )
                else:
                    burn_strips_arr = None
            else:
                burn_strips_arr = None
            act_dts_raw = rec.get("active_dts")
            burn_dts_raw = rec.get("burn_in_dts")
            cw_raw = rec.get("causal_weights")
            if cw_raw is None:
                cw_raw = rec.get("causal_credit_weights")
            cw_arr = np.asarray(cw_raw, dtype=np.float32) if cw_raw is not None else None

            strip_single = (
                act_strips_arr[-1]
                if (is_seq and act_strips_arr is not None and act_strips_arr.ndim == 4 and act_strips_arr.shape[0] > 0)
                else _strip_tensor_from_record(rec, canvas_h, canvas_w, allow_synthetic_strips=allow_synthetic_strips)
            )
        except _NoUsableClip:
            skipped_no_clip += 1
            continue
        out.append(
            {
                "item_id": str(rec.get("event_id") or rec.get("item_id") or f"rec_{len(out)}"),
                "strip": strip_single,
                "is_seq": bool(is_seq),
                "active_strips": act_strips_arr,
                "burn_in_strips": burn_strips_arr,
                "active_dts": (
                    np.asarray(act_dts_raw, dtype=np.float32) if act_dts_raw is not None else None
                ),
                "burn_in_dts": (
                    np.asarray(burn_dts_raw, dtype=np.float32) if burn_dts_raw is not None else None
                ),
                "causal_weights": cw_arr,
                "reset_mask": bool(rec.get("reset_mask", False)),
                "lead_lon": rec.get("lead_lon"),
                "lead_speed": rec.get("lead_speed"),
                "lead_lat": rec.get("lead_lat"),
                "lead_valid": rec.get("lead_valid"),
                "dt": float(rec.get("dt", 0.2)),
                "steer_lookahead_s": float(rec.get("steer_lookahead_s", DEFAULT_STEER_LOOKAHEAD_S)),
                "accel_lookahead_s": float(rec.get("accel_lookahead_s", DEFAULT_ACCEL_LOOKAHEAD_S)),
                "chosen_traj": c_traj,
                "chosen_mask": c_mask,
                "chosen_action": c_act,
                "chosen_action_valid": c_av,
                "rejected_traj": r_traj,
                "rejected_mask": r_mask,
                "rejected_action": r_act,
                "rejected_action_valid": r_av,
                "is_pair": bool(is_pair),
                "needs_sim_rewind": needs_rw,
                "severity": sev,
                "label": lbl,
                "source": src,
                "margin_gap": float(rec.get("margin_gap", 0.5)),
            }
        )
    if skipped_no_clip:
        _LOG.warning(
            "Skipped %d DPO record(s) with no usable clip canvas or preloaded image; "
            "set allow_synthetic_strips=True only for tests that need synthetic strips.",
            skipped_no_clip,
        )
    if no_clip_count is not None:
        no_clip_count[:] = [skipped_no_clip]
    return out, skipped_rewind


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_dpo_checkpoint(path: Path | str, model: Any) -> dict[str, Any]:
    """Load an atomic DPO checkpoint into ``model`` and return its metadata dict."""
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return dict(ckpt.get("meta") or {})


def _eval_dataset(
    model: Any,
    ref_model: Any | None,
    items: Sequence[dict[str, Any]],
    cfg: DPOTrainerConfig,
    device: Any,
) -> dict[str, float]:
    import torch

    was_training = model.training
    model.eval()
    loss_sum = 0.0
    sft_sum = 0.0
    n_total = 0
    dpo_sum = 0.0
    raw_m_sum = 0.0
    dpo_m_sum = 0.0
    total_pairs = 0
    with torch.no_grad():
        for start in range(0, len(items), cfg.batch_size):
            batch = items[start : start + cfg.batch_size]
            b_n = len(batch)
            n_pairs = sum(1 for x in batch if x["is_pair"])
            res = _forward_batch_loss(model, ref_model, batch, cfg, device)
            loss_sum += float(res["loss"].item()) * b_n
            sft_sum += float(res["sft_loss"].item()) * b_n
            n_total += b_n
            if n_pairs > 0:
                dpo_sum += float(res["dpo_loss"].item()) * n_pairs
                raw_m_sum += float(res["raw_margin"].item()) * n_pairs
                dpo_m_sum += float(res["dpo_margin"].item()) * n_pairs
                total_pairs += n_pairs
    if was_training:
        model.train()
    return {
        "loss": (loss_sum / n_total) if n_total > 0 else 0.0,
        "dpo_loss": (dpo_sum / total_pairs) if total_pairs > 0 else 0.0,
        "sft_loss": (sft_sum / n_total) if n_total > 0 else 0.0,
        "raw_margin": (raw_m_sum / total_pairs) if total_pairs > 0 else 0.0,
        "dpo_margin": (dpo_m_sum / total_pairs) if total_pairs > 0 else 0.0,
    }


def _collect_lead_tensors(
    batch: Sequence[dict[str, Any]],
    *,
    t_len: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    if not any(x.get("lead_lon") is not None for x in batch):
        return {}
    bsz = len(batch)
    n_total = bsz * t_len
    lon_vals: list[float] = []
    spd_vals: list[float] = []
    lat_vals: list[float] = []
    val_vals: list[float] = []
    has_spd = any(x.get("lead_speed") is not None for x in batch)
    has_lat = any(x.get("lead_lat") is not None for x in batch)
    has_val = any(x.get("lead_valid") is not None for x in batch)

    def _expand_per_t(raw: Any, default: float) -> list[float]:
        if raw is None:
            return [default] * t_len
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return [default] * t_len
        if arr.size >= t_len:
            return [float(v) for v in arr[:t_len]]
        return [float(v) for v in arr] + [float(arr[-1])] * (t_len - arr.size)

    for x in batch:
        l_lon = x.get("lead_lon")
        lon_vals.extend(_expand_per_t(l_lon, 0.0))
        if has_spd:
            spd_vals.extend(_expand_per_t(x.get("lead_speed"), 0.0))
        if has_lat:
            lat_vals.extend(_expand_per_t(x.get("lead_lat"), 0.0))
        if has_val:
            val_vals.extend(_expand_per_t(x.get("lead_valid"), 1.0 if l_lon is not None else 0.0))
        else:
            val_vals.extend([1.0 if l_lon is not None else 0.0] * t_len)

    out: dict[str, Any] = {
        "lead_lon": torch.tensor(lon_vals, device=device, dtype=torch.float32).reshape(n_total),
        "lead_valid": torch.tensor(val_vals, device=device, dtype=torch.float32).reshape(n_total),
    }
    if has_spd:
        out["lead_speed"] = torch.tensor(spd_vals, device=device, dtype=torch.float32).reshape(n_total)
    if has_lat:
        out["lead_lat"] = torch.tensor(lat_vals, device=device, dtype=torch.float32).reshape(n_total)
    return out


def _forward_batch_loss(
    model: Any,
    ref_model: Any | None,
    batch: Sequence[dict[str, Any]],
    cfg: DPOTrainerConfig,
    device: Any,
) -> dict[str, Any]:
    import torch

    b = len(batch)
    s_la = torch.tensor([x["steer_lookahead_s"] for x in batch], device=device, dtype=torch.float32)
    a_la = torch.tensor([x["accel_lookahead_s"] for x in batch], device=device, dtype=torch.float32)
    has_seq = any(bool(x.get("is_seq", False)) for x in batch)

    if has_seq:
        act_lens = [
            int(x["active_strips"].shape[0])
            for x in batch
            if x.get("active_strips") is not None and x["active_strips"].ndim == 4
        ]
        t_act = max(1, min(int(cfg.active_frames), max(act_lens) if act_lens else 1))

        def _fit_seq(arr: np.ndarray | None, fallback_strip: np.ndarray, target_t: int) -> np.ndarray:
            if arr is None or arr.ndim != 4 or arr.shape[0] == 0:
                return np.repeat(fallback_strip[None, ...], target_t, axis=0)
            if arr.shape[0] >= target_t:
                return arr[-target_t:]
            pad = np.repeat(arr[:1], target_t - arr.shape[0], axis=0)
            return np.concatenate([pad, arr], axis=0)

        def _fit_dts(arr: np.ndarray | None, default_dt: float, target_t: int) -> np.ndarray:
            if arr is None or arr.size == 0:
                return np.full((target_t,), float(default_dt), dtype=np.float32)
            flat = arr.reshape(-1)
            if flat.size >= target_t:
                return flat[-target_t:].astype(np.float32)
            pad = np.full((target_t - flat.size,), float(flat[0]), dtype=np.float32)
            return np.concatenate([pad, flat.astype(np.float32)], axis=0)

        act_strips_np = np.stack(
            [_fit_seq(x.get("active_strips"), x["strip"], t_act) for x in batch],
            axis=0,
        )
        act_dts_np = np.stack(
            [_fit_dts(x.get("active_dts"), float(x["dt"]), t_act) for x in batch],
            axis=0,
        )
        act_strips_t = torch.from_numpy(act_strips_np).to(device=device, dtype=torch.float32)
        act_dts_t = torch.from_numpy(act_dts_np).to(device=device, dtype=torch.float32)

        burn_lens = [
            int(x["burn_in_strips"].shape[0])
            for x in batch
            if x.get("burn_in_strips") is not None and x["burn_in_strips"].ndim == 4 and x["burn_in_strips"].shape[0] > 0
        ]
        t_burn = min(int(cfg.burn_in_frames), max(burn_lens)) if (int(cfg.burn_in_frames) > 0 and burn_lens) else 0
        if t_burn > 0:
            burn_strips_np = np.stack(
                [_fit_seq(x.get("burn_in_strips"), x["strip"], t_burn) for x in batch],
                axis=0,
            )
            burn_dts_np = np.stack(
                [_fit_dts(x.get("burn_in_dts"), float(x["dt"]), t_burn) for x in batch],
                axis=0,
            )
            burn_strips_t: Any = torch.from_numpy(burn_strips_np).to(device=device, dtype=torch.float32)
            burn_dts_t: Any = torch.from_numpy(burn_dts_np).to(device=device, dtype=torch.float32)
        else:
            burn_strips_t = None
            burn_dts_t = None

        reset_mask_t = (
            torch.tensor([bool(x.get("reset_mask", False)) for x in batch], device=device, dtype=torch.bool)
            if any(bool(x.get("reset_mask", False)) for x in batch)
            else None
        )

        pred_traj, pred_action, _ = rollout_gru_burnin_tbptt(
            model,
            burn_in_strips=burn_strips_t,
            active_strips=act_strips_t,
            burn_in_dts=burn_dts_t,
            active_dts=act_dts_t,
            reset_mask=reset_mask_t,
            tbptt_chunk_frames=cfg.tbptt_chunk_frames,
            grad_checkpoint=cfg.grad_checkpoint,
            steer_lookahead_s=s_la,
            accel_lookahead_s=a_la,
        )

        ref_traj = None
        ref_action = None
        if ref_model is not None:
            with torch.no_grad():
                ref_traj, ref_action, _ = rollout_gru_burnin_tbptt(
                    ref_model,
                    burn_in_strips=burn_strips_t,
                    active_strips=act_strips_t,
                    burn_in_dts=burn_dts_t,
                    active_dts=act_dts_t,
                    reset_mask=reset_mask_t,
                    tbptt_chunk_frames=cfg.tbptt_chunk_frames,
                    grad_checkpoint=False,
                    steer_lookahead_s=s_la,
                    accel_lookahead_s=a_la,
                )

        def _expand_t(arr: np.ndarray) -> Any:
            t_in = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            return t_in.unsqueeze(1).expand(b, t_act, *t_in.shape[1:]).contiguous()

        cw_list: list[np.ndarray] = []
        has_cw = any(x.get("causal_weights") is not None for x in batch)
        if has_cw:
            for x in batch:
                cw_raw = x.get("causal_weights")
                if cw_raw is None or cw_raw.size == 0:
                    cw_list.append(np.full((t_act,), 1.0 / float(t_act), dtype=np.float32))
                else:
                    flat = cw_raw.reshape(-1).astype(np.float32)
                    if flat.size >= t_act:
                        cw_list.append(flat[-t_act:])
                    else:
                        pad = np.zeros((t_act - flat.size,), dtype=np.float32)
                        cw_list.append(np.concatenate([pad, flat], axis=0))
            causal_w_t: Any = torch.from_numpy(np.stack(cw_list, axis=0)).to(device=device, dtype=torch.float32)
        else:
            causal_w_t = None

        lead_kw = _collect_lead_tensors(batch, t_len=t_act, device=device)
        common_kw = dict(
            pred_traj=pred_traj,
            pred_action=pred_action,
            chosen_traj=_expand_t(np.stack([x["chosen_traj"] for x in batch], axis=0)),
            chosen_mask=_expand_t(np.stack([x["chosen_mask"] for x in batch], axis=0)),
            chosen_action=_expand_t(np.stack([x["chosen_action"] for x in batch], axis=0)),
            chosen_action_valid=_expand_t(np.stack([x["chosen_action_valid"] for x in batch], axis=0)),
            rejected_traj=_expand_t(np.stack([x["rejected_traj"] for x in batch], axis=0)),
            rejected_mask=_expand_t(np.stack([x["rejected_mask"] for x in batch], axis=0)),
            rejected_action=_expand_t(np.stack([x["rejected_action"] for x in batch], axis=0)),
            rejected_action_valid=_expand_t(np.stack([x["rejected_action_valid"] for x in batch], axis=0)),
            is_pair=torch.tensor([1.0 if x["is_pair"] else 0.0 for x in batch], device=device, dtype=torch.float32),
            ref_traj=ref_traj,
            ref_action=ref_action,
            action_weight=cfg.action_weight,
        )
        if cfg.loss_mode == "softplus":
            return compute_dpo_plan_loss(
                pred_traj=pred_traj[:, -1],
                pred_action=pred_action[:, -1],
                chosen_traj=torch.from_numpy(np.stack([x["chosen_traj"] for x in batch], axis=0)).to(device),
                chosen_mask=torch.from_numpy(np.stack([x["chosen_mask"] for x in batch], axis=0)).to(device),
                chosen_action=torch.from_numpy(np.stack([x["chosen_action"] for x in batch], axis=0)).to(device),
                chosen_action_valid=torch.from_numpy(np.stack([x["chosen_action_valid"] for x in batch], axis=0)).to(device),
                rejected_traj=torch.from_numpy(np.stack([x["rejected_traj"] for x in batch], axis=0)).to(device),
                rejected_mask=torch.from_numpy(np.stack([x["rejected_mask"] for x in batch], axis=0)).to(device),
                rejected_action=torch.from_numpy(np.stack([x["rejected_action"] for x in batch], axis=0)).to(device),
                rejected_action_valid=torch.from_numpy(np.stack([x["rejected_action_valid"] for x in batch], axis=0)).to(device),
                is_pair=common_kw["is_pair"],
                ref_traj=(None if ref_traj is None else ref_traj[:, -1]),
                ref_action=(None if ref_action is None else ref_action[:, -1]),
                beta=cfg.beta,
                dpo_weight=cfg.dpo_weight,
                supervised_weight=cfg.supervised_weight,
                action_weight=cfg.action_weight,
            )
        sev_w = torch.tensor(
            [float(cfg.severity_weights.get(str(x.get("severity", "non_ideal")), 1.0)) for x in batch],
            device=device,
            dtype=torch.float32,
        )
        return compute_cf_ipo_gru_loss(
            **common_kw,
            causal_weights=causal_w_t,
            severity_weights=sev_w,
            ipo_weight=cfg.ipo_weight,
            ipo_target_margin=cfg.ipo_target_margin,
            dpop_weight=cfg.dpop_weight,
            ema_anchor_weight=cfg.ema_anchor_weight,
            jerk_weight=cfg.jerk_weight,
            jerk_vel_coeff=cfg.jerk_vel_coeff,
            jerk_acc_coeff=cfg.jerk_acc_coeff,
            lead_safety_weight=cfg.lead_safety_weight,
            plan_weight=cfg.plan_weight,
            **lead_kw,
        )

    strips = torch.from_numpy(np.stack([x["strip"] for x in batch], axis=0)).to(device=device, dtype=torch.float32)
    dts = [float(x["dt"]) for x in batch]

    state = model.initial_state(batch=b)
    if hasattr(state, "h") and state.h is not None:
        state.h = state.h.to(device=device)
    pred, _ = model.forward_batch(strips, dts, state, steer_lookahead_s=s_la, accel_lookahead_s=a_la)

    ref_traj = None
    ref_action = None
    if ref_model is not None:
        with torch.no_grad():
            r_state = ref_model.initial_state(batch=b)
            if hasattr(r_state, "h") and r_state.h is not None:
                r_state.h = r_state.h.to(device=device)
            r_pred, _ = ref_model.forward_batch(strips, dts, r_state, steer_lookahead_s=s_la, accel_lookahead_s=a_la)
            ref_traj = r_pred.plan_traj
            ref_action = r_pred.plan_action

    lead_kw = _collect_lead_tensors(batch, t_len=1, device=device)
    common_kw = dict(
        pred_traj=pred.plan_traj,
        pred_action=pred.plan_action,
        chosen_traj=torch.from_numpy(np.stack([x["chosen_traj"] for x in batch], axis=0)).to(device),
        chosen_mask=torch.from_numpy(np.stack([x["chosen_mask"] for x in batch], axis=0)).to(device),
        chosen_action=torch.from_numpy(np.stack([x["chosen_action"] for x in batch], axis=0)).to(device),
        chosen_action_valid=torch.from_numpy(np.stack([x["chosen_action_valid"] for x in batch], axis=0)).to(device),
        rejected_traj=torch.from_numpy(np.stack([x["rejected_traj"] for x in batch], axis=0)).to(device),
        rejected_mask=torch.from_numpy(np.stack([x["rejected_mask"] for x in batch], axis=0)).to(device),
        rejected_action=torch.from_numpy(np.stack([x["rejected_action"] for x in batch], axis=0)).to(device),
        rejected_action_valid=torch.from_numpy(np.stack([x["rejected_action_valid"] for x in batch], axis=0)).to(device),
        is_pair=torch.tensor([1.0 if x["is_pair"] else 0.0 for x in batch], device=device, dtype=torch.float32),
        ref_traj=ref_traj,
        ref_action=ref_action,
        action_weight=cfg.action_weight,
    )
    if cfg.loss_mode == "softplus":
        return compute_dpo_plan_loss(
            **common_kw,
            beta=cfg.beta,
            dpo_weight=cfg.dpo_weight,
            supervised_weight=cfg.supervised_weight,
        )
    sev_w = torch.tensor(
        [float(cfg.severity_weights.get(str(x.get("severity", "non_ideal")), 1.0)) for x in batch],
        device=device,
        dtype=torch.float32,
    )
    return compute_cf_ipo_gru_loss(
        **common_kw,
        severity_weights=sev_w,
        ipo_weight=cfg.ipo_weight,
        ipo_target_margin=cfg.ipo_target_margin,
        dpop_weight=cfg.dpop_weight,
        ema_anchor_weight=cfg.ema_anchor_weight,
        jerk_weight=cfg.jerk_weight,
        jerk_vel_coeff=cfg.jerk_vel_coeff,
        jerk_acc_coeff=cfg.jerk_acc_coeff,
        lead_safety_weight=cfg.lead_safety_weight,
        plan_weight=cfg.plan_weight,
        **lead_kw,
    )


def train_dpo(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    config: DPOTrainerConfig | None = None,
) -> DPOTrainResult:
    """Run opt-in offline DPO + supervised anchor training on ``SceneNet(plan_head=True)``.

    Strict no-op when ``config is None`` or ``config.enabled is False``.
    """
    cfg = config if config is not None else DPOTrainerConfig()
    if not cfg.enabled:
        return DPOTrainResult(
            enabled=False,
            steps_run=0,
            records_used=0,
            pair_records=0,
            clean_records=0,
            records_skipped_rewind=0,
            initial_loss=0.0,
            final_loss=0.0,
            initial_dpo_loss=0.0,
            final_dpo_loss=0.0,
            initial_sft_loss=0.0,
            final_sft_loss=0.0,
            initial_raw_margin=0.0,
            final_raw_margin=0.0,
            initial_dpo_margin=0.0,
            final_dpo_margin=0.0,
            estimated_vram_mb=0.0,
            peak_rss_mb=_current_rss_mb(),
            ckpt_path=None,
        )

    if not bool(getattr(model, "plan_head", False)):
        raise ValueError("DPO trainer requires SceneNet(plan_head=True)")

    import torch

    validate_fp32_precision(model, fp32_only=cfg.fp32_only)

    rss_mb = _current_rss_mb()
    if rss_mb > cfg.max_rss_gb * 1024.0:
        raise MemoryError(
            f"Current RSS {rss_mb:.1f} MiB exceeds supervisor budget {cfg.max_rss_gb * 1024.0:.1f} MiB"
        )

    plan_steps = int(getattr(model, "plan_steps", PLAN_STEPS))
    canvas_h = int(getattr(model, "canvas_h", 192))
    canvas_w = int(getattr(model, "canvas_w", 2272))
    no_clip_count = [0]
    items, skipped_rewind = _normalize_records(
        records,
        plan_steps=plan_steps,
        canvas_h=canvas_h,
        canvas_w=canvas_w,
        include_sim_rewind=cfg.include_sim_rewind,
        max_burn_in_frames=cfg.burn_in_frames,
        max_active_frames=cfg.active_frames,
        allow_synthetic_strips=cfg.allow_synthetic_strips is True,
        no_clip_count=no_clip_count,
    )

    seq_act_lens = [
        int(x["active_strips"].shape[0])
        for x in items
        if bool(x.get("is_seq", False))
        and x.get("active_strips") is not None
        and x["active_strips"].ndim == 4
        and x["active_strips"].shape[0] > 0
    ]
    effective_active_frames = (
        max(1, min(int(cfg.active_frames), max(seq_act_lens)))
        if seq_act_lens
        else 1
    )
    effective_active_frames = _require_positive_active_frames(effective_active_frames)
    est_vram_bytes = estimate_dpo_vram_bytes(
        model,
        batch_size=cfg.batch_size,
        use_ref_model=cfg.use_ref_model,
        plan_head_only=cfg.plan_head_only,
        frozen_backbone=cfg.frozen_backbone,
        grad_checkpoint=cfg.grad_checkpoint,
        active_frames=effective_active_frames,
    )
    est_vram_mb = est_vram_bytes / (1024.0 * 1024.0)
    if est_vram_bytes > int(cfg.max_vram_gb * (1024.0 ** 3)):
        raise MemoryError(
            f"Estimated DPO VRAM {est_vram_mb:.1f} MiB exceeds budget {cfg.max_vram_gb * 1024.0:.1f} MiB"
        )
    pair_count = sum(1 for x in items if x["is_pair"])
    clean_count = len(items) - pair_count

    if not items:
        return DPOTrainResult(
            enabled=True,
            steps_run=0,
            records_used=0,
            pair_records=0,
            clean_records=0,
            records_skipped_rewind=skipped_rewind,
            skipped_no_clip=no_clip_count[0],
            initial_loss=0.0,
            final_loss=0.0,
            initial_dpo_loss=0.0,
            final_dpo_loss=0.0,
            initial_sft_loss=0.0,
            final_sft_loss=0.0,
            initial_raw_margin=0.0,
            final_raw_margin=0.0,
            initial_dpo_margin=0.0,
            final_dpo_margin=0.0,
            estimated_vram_mb=est_vram_mb,
            peak_rss_mb=_current_rss_mb(),
            ckpt_path=None,
        )

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    model.to(device)

    ref_model = None
    if cfg.use_ref_model:
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    if cfg.plan_head_only:
        trainable = []
        for name, p in model.named_parameters():
            is_head = name.startswith("plan_traj_head") or name.startswith("plan_action_head")
            p.requires_grad_(is_head)
            if is_head:
                trainable.append(p)
    elif cfg.frozen_backbone:
        trainable = []
        for name, p in model.named_parameters():
            is_unfrozen = not name.startswith("stem.")
            p.requires_grad_(is_unfrozen)
            if is_unfrozen:
                trainable.append(p)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]

    if not trainable:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])
        raise ValueError("no trainable parameters selected for DPO training")

    steps_run = 0
    try:
        initial_metrics = _eval_dataset(model, ref_model, items, cfg, device)

        eff_lr = float(cfg.lr) * (float(cfg.round_lr_decay) ** int(cfg.round_index))
        optimizer = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=cfg.weight_decay)
        model.train()
        order = np.arange(len(items))
        sampler = (
            StratifiedRLSampler(
                items,
                seed_ratio=cfg.seed_ratio,
                offline_cf_ratio=cfg.offline_cf_ratio,
                sim_rewind_ratio=cfg.sim_rewind_ratio,
                label_balance_alpha=cfg.label_balance_alpha,
                severity_weights=cfg.severity_weights,
                seed=cfg.seed,
            )
            if cfg.use_prioritized_replay
            else None
        )
        steps_per_epoch = max(1, math.ceil(len(items) / cfg.batch_size))

        for _epoch in range(cfg.epochs):
            if sampler is None:
                rng.shuffle(order)
            for step_i in range(steps_per_epoch):
                if sampler is not None:
                    cur_bsz = min(cfg.batch_size, len(items))
                    batch = sampler.sample_batch(cur_bsz)
                else:
                    start = step_i * cfg.batch_size
                    batch_idx = order[start : start + cfg.batch_size]
                    batch = [items[int(i)] for i in batch_idx]
                optimizer.zero_grad(set_to_none=True)
                out = _forward_batch_loss(model, ref_model, batch, cfg, device)
                loss = out["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite DPO loss at step {steps_run}: {loss}")
                loss.backward()
                if cfg.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=cfg.grad_clip_norm)
                optimizer.step()
                if ref_model is not None and cfg.loss_mode == "cf_ipo":
                    ema_update_reference(ref_model, model, decay=cfg.ema_decay)
                if sampler is not None:
                    gap_val = abs(float(out["dpo_margin"].detach().item()) - float(cfg.ipo_target_margin))
                    sampler.update_priorities([str(x["item_id"]) for x in batch], [gap_val] * len(batch))
                steps_run += 1
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])

    final_metrics = _eval_dataset(model, ref_model, items, cfg, device)
    peak_rss = _current_rss_mb()

    saved_path: str | None = None
    if cfg.out_ckpt is not None:
        ckpt_path = Path(cfg.out_ckpt)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": {
                "plan_head": True,
                "plan_steps": plan_steps,
                "dpo_config": {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in asdict(cfg).items()
                },
                "initial_loss": initial_metrics["loss"],
                "final_loss": final_metrics["loss"],
                "initial_raw_margin": initial_metrics["raw_margin"],
                "final_raw_margin": final_metrics["raw_margin"],
            },
        }
        _atomic_save_torch(ckpt_path, payload)
        saved_path = str(ckpt_path)

    return DPOTrainResult(
        enabled=True,
        steps_run=steps_run,
        records_used=len(items),
        pair_records=pair_count,
        clean_records=clean_count,
        records_skipped_rewind=skipped_rewind,
        skipped_no_clip=no_clip_count[0],
        initial_loss=initial_metrics["loss"],
        final_loss=final_metrics["loss"],
        initial_dpo_loss=initial_metrics["dpo_loss"],
        final_dpo_loss=final_metrics["dpo_loss"],
        initial_sft_loss=initial_metrics["sft_loss"],
        final_sft_loss=final_metrics["sft_loss"],
        initial_raw_margin=initial_metrics["raw_margin"],
        final_raw_margin=final_metrics["raw_margin"],
        initial_dpo_margin=initial_metrics["dpo_margin"],
        final_dpo_margin=final_metrics["dpo_margin"],
        estimated_vram_mb=est_vram_mb,
        peak_rss_mb=peak_rss,
        ckpt_path=saved_path,
    )


def build_preference_records_from_clip(
    clip_dir: Path | str,
    *,
    max_records: int = 8,
    use_real_canvas: bool = True,
    lateral_perturbation_m: float = 2.0,
    action_perturbation_lat: float = 2.5,
    burn_in_frames: int = 0,
    active_frames: int = 0,
) -> list[dict[str, Any]]:
    """Build real ``(chosen, rejected)`` trajectory records from a recorded BeamNG clip.

    Extracts ground-truth future 10 s trajectories and lookahead ``(a_lat, a_lon)``
    via ``python/train/plan_labels.py`` for ``chosen``, pairs them with physically
    degraded lane-drift / harsh-lateral-accel ``rejected`` counterparts, and loads
    real 8-camera stitched canvases via ``scene_loader.load_canvas`` when available.
    """
    clip_path = Path(clip_dir)
    state_path = clip_path / "state.jsonl"
    if not state_path.is_file():
        raise FileNotFoundError(f"missing state.jsonl in {clip_path}")

    rows: list[dict[str, Any]] = []
    with state_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                rows.append(item)

    plan, mask = extract_plan_labels(rows)

    valid_items: list[tuple[int, dict[str, float]]] = []
    for idx in range(len(rows)):
        if float(mask[idx].sum()) < 16.0:
            continue
        act_info = extract_lookahead_action(plan[idx], mask[idx])
        if (act_info["valid_lat"] + act_info["valid_lon"]) >= 1.0:
            valid_items.append((idx, act_info))
    if not valid_items:
        return []

    pool = valid_items
    if int(active_frames) > 0:
        min_hist = max(0, int(active_frames) + max(0, int(burn_in_frames)) - 1)
        hist_pool = [it for it in valid_items if it[0] >= min_hist]
        if hist_pool:
            pool = hist_pool
    step = max(1, len(pool) // max(1, int(max_records)))
    chosen_items = pool[::step][: max(1, int(max_records))]

    records: list[dict[str, Any]] = []
    for k, (idx, act_info) in enumerate(chosen_items):
        row = rows[idx]
        frame_i = int(row.get("i", idx))
        c_traj = plan[idx].astype(np.float32)
        c_mask = mask[idx].astype(np.float32)
        c_act = np.asarray([act_info["a_lat"], act_info["a_lon"]], dtype=np.float32)
        c_av = np.asarray([act_info["valid_lat"], act_info["valid_lon"]], dtype=np.float32)

        # Create a degraded rejected trajectory (lateral lane drift + harsh lateral accel)
        ramp = np.linspace(0.0, 1.0, PLAN_STEPS, dtype=np.float32)
        sign = 1.0 if (k % 2 == 0) else -1.0
        r_traj = c_traj.copy()
        r_traj[:, 0] = c_traj[:, 0] + sign * float(lateral_perturbation_m) * ramp
        r_traj[:, 2] = c_traj[:, 2] + sign * 0.25 * ramp
        r_act = c_act.copy()
        r_act[0] = c_act[0] + sign * float(action_perturbation_lat)

        strip_arr = None
        has_real_canvas = False
        if use_real_canvas and (clip_path / "raw_layout.json").is_file():
            try:
                from python.train.scene_loader import load_canvas

                bgr = load_canvas(clip_path, frame_i)
                if bgr is not None:
                    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
                    strip_arr = np.transpose(rgb, (2, 0, 1)).copy()
                    has_real_canvas = True
            except Exception:
                strip_arr = None

        rec: dict[str, Any] = {
            "segment_id": f"{clip_path.name}_i{frame_i:06d}",
            "kind": "mistake",
            "needs_sim_rewind": False,
            "clip_dir": str(clip_path),
            "frame_index": frame_i,
            "has_real_canvas": has_real_canvas,
            "dt": 0.2,
            "steer_lookahead_s": DEFAULT_STEER_LOOKAHEAD_S,
            "accel_lookahead_s": DEFAULT_ACCEL_LOOKAHEAD_S,
            "chosen": {
                "plan_traj": c_traj,
                "plan_mask": c_mask,
                "plan_action": c_act,
                "plan_action_valid": c_av,
            },
            "rejected": {
                "plan_traj": r_traj,
                "plan_mask": c_mask.copy(),
                "plan_action": r_act,
                "plan_action_valid": c_av.copy(),
            },
        }
        if strip_arr is not None:
            rec["strip"] = strip_arr
        if int(active_frames) > 0:
            act_start = max(0, idx - int(active_frames) + 1)
            rec["active_frame_indices"] = [int(rows[j].get("i", j)) for j in range(act_start, idx + 1)]
            if int(burn_in_frames) > 0:
                burn_start = max(0, act_start - int(burn_in_frames))
                rec["burn_in_frame_indices"] = [int(rows[j].get("i", j)) for j in range(burn_start, act_start)]
        records.append(rec)
    return records


def load_preference_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load preference / clean trajectory records from a JSONL file."""
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                out.append(item)
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Opt-in offline DPO + SFT trainer for SceneNet(--plan-head).")
    p.add_argument("--enable", action="store_true", help="Explicit opt-in flag (default OFF).")
    p.add_argument("--jsonl", type=Path, default=None, help="Path to preference/clean JSONL records.")
    p.add_argument("--clip-dir", type=Path, default=None, help="Optional BeamNG clip directory for smoke-train.")
    p.add_argument("--out-ckpt", type=Path, default=None, help="Optional atomic output checkpoint path.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--dpo-weight", type=float, default=1.0)
    p.add_argument("--supervised-weight", type=float, default=1.0)
    p.add_argument("--plan-head-only", action="store_true")
    p.add_argument(
        "--include-sim-rewind",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include needs_sim_rewind records (default: DPOTrainerConfig.include_sim_rewind=True).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg_kwargs: dict[str, Any] = dict(
        enabled=bool(args.enable),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        dpo_weight=args.dpo_weight,
        supervised_weight=args.supervised_weight,
        plan_head_only=bool(args.plan_head_only),
        seed=args.seed,
        device=args.device,
        out_ckpt=args.out_ckpt,
    )
    if args.include_sim_rewind is not None:
        cfg_kwargs["include_sim_rewind"] = bool(args.include_sim_rewind)
    cfg = DPOTrainerConfig(**cfg_kwargs)
    if not cfg.enabled:
        print(json.dumps({"enabled": False, "steps_run": 0}))
        return 0
    from python.train.scene_net import SceneNet

    records: list[dict[str, Any]] = []
    if args.jsonl is not None:
        records.extend(load_preference_jsonl(args.jsonl))
    if args.clip_dir is not None:
        records.extend(build_preference_records_from_clip(args.clip_dir))
    net = SceneNet(plan_head=True)
    res = train_dpo(net, records, config=cfg)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
