"""Breakthrough P6 PR 1: Vision-Only Egomotion (VO + wheelspeed fusion) and
Intrinsics-Canonical Monocular Depth Prior (GVD-GeoFlow-FP32).

Targets GTX 1080 Ti (Pascal SM 6.1, pure FP32, zero BF16/FP16 Tensor Cores,
zero FlashAttention-2) and shares existing P4 FPN features (P2 stride-4 /
P3 stride-8, 96 ch) with zero duplicate image encoder and zero BeamNG GT at
live runtime.

Committed live VRAM baseline (from Breakthrough P3 & P4):
- P3 RV-DeferNet-Live-v2 + EWA G-buffer: 0.60 GB (614.4 MB)
- P4 RepViT-M1.1 + FPN96 + stride-4 depth: 0.56 GB (573.4 MB)
- P6 PR 1 addition budget: <= 0.13 GB, live total <= 4.00 GB.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P3_RV_VRAM_MB = 614.4
P4_REPVIT_VRAM_MB = 573.4


def _check_finite_positive(name: str, val: float, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, got bool")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {fval!r}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0, got {fval!r}")
    return fval


def _require_fp32(t: torch.Tensor, name: str) -> None:
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be torch.float32 (Pascal SM 6.1 FP32-only), got {t.dtype}")


@dataclass(frozen=True)
class GeoFlowConfig:
    """Configuration for P6 PR 1 VisionEgomotionHead + CanonicalDepthPrior."""

    fpn_ch: int = 96
    corr_radius: int = 3
    f_canon: float = 1177.5
    z_min_m: float = 0.5
    z_max_m: float = 250.0
    h_cam_m: float = 1.26
    wheelspeed_min_mps: float = 0.2
    max_dt_sim_s: float = 0.5
    depth_mid_ch: int = 32
    vram_budget_gb: float = 0.13
    live_total_vram_budget_gb: float = 4.0

    def __post_init__(self) -> None:
        if isinstance(self.fpn_ch, bool) or int(self.fpn_ch) <= 0:
            raise ValueError(f"fpn_ch must be a positive int, got {self.fpn_ch!r}")
        if isinstance(self.corr_radius, bool) or int(self.corr_radius) <= 0:
            raise ValueError(f"corr_radius must be a positive int, got {self.corr_radius!r}")
        if isinstance(self.depth_mid_ch, bool) or int(self.depth_mid_ch) <= 0:
            raise ValueError(f"depth_mid_ch must be a positive int, got {self.depth_mid_ch!r}")
        _check_finite_positive("f_canon", self.f_canon)
        z_min = _check_finite_positive("z_min_m", self.z_min_m)
        z_max = _check_finite_positive("z_max_m", self.z_max_m)
        if z_min >= z_max:
            raise ValueError(f"z_min_m ({z_min}) must be < z_max_m ({z_max})")
        _check_finite_positive("h_cam_m", self.h_cam_m)
        _check_finite_positive("wheelspeed_min_mps", self.wheelspeed_min_mps, allow_zero=True)
        _check_finite_positive("max_dt_sim_s", self.max_dt_sim_s)
        _check_finite_positive("vram_budget_gb", self.vram_budget_gb)
        _check_finite_positive("live_total_vram_budget_gb", self.live_total_vram_budget_gb)


@dataclass
class EgomotionOutput:
    """Decoded SE(3) egomotion + suspension pitch/roll residual."""

    R_vo: torch.Tensor
    t_vo: torch.Tensor
    t_fused: torch.Tensor
    dpitch_rad: torch.Tensor
    droll_rad: torch.Tensor
    scale_source: str


class LocalCorr2D(nn.Module):
    """Explicit 2D local correlation volume over radius R (pure FP32, zero attention)."""

    def __init__(self, radius: int = 3) -> None:
        super().__init__()
        if isinstance(radius, bool) or int(radius) <= 0:
            raise ValueError(f"radius must be a positive int, got {radius!r}")
        self.radius = int(radius)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        _require_fp32(f1, "f1")
        _require_fp32(f2, "f2")
        if f1.shape != f2.shape or f1.ndim != 4:
            raise ValueError(f"f1 and f2 must be 4D with matching shape, got {tuple(f1.shape)} vs {tuple(f2.shape)}")
        _, c, h, w = f1.shape
        r = self.radius
        f2_pad = F.pad(f2, (r, r, r, r))
        corrs = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shifted = f2_pad[:, :, r + dy : r + dy + h, r + dx : r + dx + w]
                corrs.append((f1 * shifted).sum(dim=1, keepdim=True))
        return torch.cat(corrs, dim=1) * (1.0 / math.sqrt(float(c)))


class DWConvBlock(nn.Module):
    """Lightweight depthwise-separable FP32 conv block."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _require_fp32(x, "x")
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert Zhou et al. continuous 6D rotation representation (..., 6) -> SO(3) (..., 3, 3)."""
    _require_fp32(rot6d, "rot6d")
    if rot6d.shape[-1] != 6:
        raise ValueError(f"rot6d last dim must be 6, got {rot6d.shape[-1]}")
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def fuse_vo_translation_with_wheelspeed(
    t_dir: np.ndarray,
    speed_prev_mps: float,
    speed_curr_mps: float,
    dt_sim_s: float,
    *,
    min_speed_mps: float = 0.2,
) -> np.ndarray:
    """Fuse unit/unscaled VO translation direction with live wheelspeed * dt_sim."""
    vec = np.asarray(t_dir, dtype=np.float64).reshape(3)
    dt = float(dt_sim_s)
    if not (math.isfinite(dt) and dt > 0.0):
        return np.zeros(3, dtype=np.float64)
    v_avg = 0.5 * (float(speed_prev_mps) + float(speed_curr_mps))
    if not math.isfinite(v_avg) or abs(v_avg) < float(min_speed_mps):
        return np.zeros(3, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-9:
        return np.zeros(3, dtype=np.float64)
    return (vec / norm) * (abs(v_avg) * dt)


class VisionEgomotionHead(nn.Module):
    """Module A (0.159M params, pure FP32): shared-FPN VO + wheelspeed fusion + pitch/roll."""

    def __init__(self, cfg: GeoFlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else GeoFlowConfig()
        fpn_ch = int(self.cfg.fpn_ch)
        r = int(self.cfg.corr_radius)
        corr_ch = (2 * r + 1) ** 2

        self.proj = nn.Sequential(
            nn.Conv2d(fpn_ch, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.corr = LocalCorr2D(radius=r)
        self.head = nn.Sequential(
            nn.Conv2d(corr_ch + 64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(96, 11)

    def forward(self, p3_curr: torch.Tensor, p3_prev: torch.Tensor) -> torch.Tensor:
        _require_fp32(p3_curr, "p3_curr")
        _require_fp32(p3_prev, "p3_prev")
        if p3_curr.shape != p3_prev.shape or p3_curr.ndim != 4:
            raise ValueError(
                f"p3_curr and p3_prev must be 4D with matching shape, got {tuple(p3_curr.shape)} vs {tuple(p3_prev.shape)}"
            )
        fc = self.proj(p3_curr)
        fp = self.proj(p3_prev)
        c = self.corr(fc, fp)
        feat = self.head(torch.cat([c, fc, fp], dim=1)).flatten(1)
        return self.fc(feat)

    def decode(
        self,
        raw_11: torch.Tensor,
        *,
        wheelspeed_mps: torch.Tensor | float | None = None,
        dt_sim_s: torch.Tensor | float | None = None,
    ) -> EgomotionOutput:
        _require_fp32(raw_11, "raw_11")
        if raw_11.ndim != 2 or raw_11.shape[1] != 11:
            raise ValueError(f"raw_11 must have shape (B, 11), got {tuple(raw_11.shape)}")
        b = raw_11.shape[0]
        device = raw_11.device
        R_vo = rot6d_to_matrix(raw_11[:, :6])
        t_vo = raw_11[:, 6:9]
        dpitch = raw_11[:, 9]
        droll = raw_11[:, 10]

        if wheelspeed_mps is None or dt_sim_s is None:
            return EgomotionOutput(
                R_vo=R_vo,
                t_vo=t_vo,
                t_fused=t_vo,
                dpitch_rad=dpitch,
                droll_rad=droll,
                scale_source="vision_only",
            )

        ws = (
            wheelspeed_mps.to(device=device, dtype=torch.float32).reshape(-1)
            if isinstance(wheelspeed_mps, torch.Tensor)
            else torch.full((b,), float(wheelspeed_mps), device=device, dtype=torch.float32)
        )
        dt = (
            dt_sim_s.to(device=device, dtype=torch.float32).reshape(-1)
            if isinstance(dt_sim_s, torch.Tensor)
            else torch.full((b,), float(dt_sim_s), device=device, dtype=torch.float32)
        )
        if ws.shape[0] != b or dt.shape[0] != b:
            raise ValueError(f"wheelspeed_mps/dt_sim_s batch mismatch for B={b}")

        valid_dt = torch.isfinite(dt) & (dt > 0.0) & (dt <= float(self.cfg.max_dt_sim_s))
        valid_ws = torch.isfinite(ws)
        moving = valid_dt & valid_ws & (ws.abs() >= float(self.cfg.wheelspeed_min_mps))

        if not bool(moving.any()):
            t_fused = torch.zeros_like(t_vo)
            src = "stopped_ego" if bool((valid_dt & valid_ws).all()) else "invalid_clock"
            return EgomotionOutput(
                R_vo=R_vo,
                t_vo=t_vo,
                t_fused=t_fused,
                dpitch_rad=dpitch,
                droll_rad=droll,
                scale_source=src,
            )

        t_norm = torch.linalg.norm(t_vo, dim=-1, keepdim=True)
        fallback_dir = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 3).expand(b, 3)
        t_unit = torch.where(t_norm > 1e-6, t_vo / torch.clamp(t_norm, min=1e-6), fallback_dir)
        step_m = (ws.abs() * dt).unsqueeze(-1)
        t_fused = torch.where(moving.unsqueeze(-1), t_unit * step_m, torch.zeros_like(t_vo))
        return EgomotionOutput(
            R_vo=R_vo,
            t_vo=t_vo,
            t_fused=t_fused,
            dpitch_rad=dpitch,
            droll_rad=droll,
            scale_source="wheelspeed_sim_t",
        )

    def predict(
        self,
        p3_curr: torch.Tensor,
        p3_prev: torch.Tensor,
        *,
        wheelspeed_mps: torch.Tensor | float | None = None,
        dt_sim_s: torch.Tensor | float | None = None,
    ) -> EgomotionOutput:
        raw = self.forward(p3_curr, p3_prev)
        return self.decode(raw, wheelspeed_mps=wheelspeed_mps, dt_sim_s=dt_sim_s)


class CanonicalDepthPrior(nn.Module):
    """Intrinsics-canonical monocular metric depth prior sharing existing FPN features.

    Predicts canonical depth Z_canon from shared P2/P3 FPN features (pure FP32)
    and scales to metric depth via Z_metric = Z_canon * (f_cam / f_canon).
    """

    def __init__(self, cfg: GeoFlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else GeoFlowConfig()
        mid = int(self.cfg.depth_mid_ch)
        self.decoder = nn.Sequential(
            nn.Conv2d(int(self.cfg.fpn_ch), mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            DWConvBlock(mid, mid, stride=1),
            nn.Conv2d(mid, 1, 1),
        )

    def scale_canonical_depth(
        self,
        z_canon: torch.Tensor,
        f_cam: torch.Tensor | float,
    ) -> torch.Tensor:
        _require_fp32(z_canon, "z_canon")
        if z_canon.ndim != 4 or z_canon.shape[1] != 1:
            raise ValueError(f"z_canon must have shape (B, 1, H, W), got {tuple(z_canon.shape)}")
        b = z_canon.shape[0]
        if isinstance(f_cam, torch.Tensor):
            fc = f_cam.to(device=z_canon.device, dtype=torch.float32).reshape(-1)
            if fc.shape[0] != b:
                raise ValueError(f"f_cam length {fc.shape[0]} != batch size {b}")
            if not bool((torch.isfinite(fc) & (fc > 0.0)).all()):
                raise ValueError("f_cam must be finite and positive")
            scale = (fc / float(self.cfg.f_canon)).view(b, 1, 1, 1)
        else:
            fval = _check_finite_positive("f_cam", float(f_cam))
            scale = fval / float(self.cfg.f_canon)
        return torch.clamp(z_canon * scale, min=float(self.cfg.z_min_m), max=float(self.cfg.z_max_m))

    def forward(
        self,
        fpn_feat: torch.Tensor,
        *,
        f_cam: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        _require_fp32(fpn_feat, "fpn_feat")
        if fpn_feat.ndim != 4:
            raise ValueError(f"fpn_feat must be 4D (B, C, H, W), got {tuple(fpn_feat.shape)}")
        log_z = self.decoder(fpn_feat)
        z_min = float(self.cfg.z_min_m)
        z_max = float(self.cfg.z_max_m)
        z_canon = z_min + (z_max - z_min) * torch.sigmoid(log_z)
        use_f = self.cfg.f_canon if f_cam is None else f_cam
        return self.scale_canonical_depth(z_canon, use_f)


def anchor_depth_to_ground_plane(
    z_pred: torch.Tensor,
    road_mask: torch.Tensor,
    *,
    fy: float,
    cy: float,
    h_cam_m: float = 1.26,
    pitch_rad: float = -0.104719755,
    z_anchor_min_m: float = 5.0,
    z_anchor_max_m: float = 20.0,
    min_pixels: int = 16,
    scale_bounds: tuple[float, float] = (0.5, 2.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Near-field road-band (5-20 m) ground-plane height scale anchor (zero GT)."""
    _require_fp32(z_pred, "z_pred")
    fy_v = _check_finite_positive("fy", fy)
    h_v = _check_finite_positive("h_cam_m", h_cam_m)
    if not math.isfinite(float(cy)) or not math.isfinite(float(pitch_rad)):
        raise ValueError("cy and pitch_rad must be finite")

    b, _, h, w = z_pred.shape
    vs = torch.arange(h, device=z_pred.device, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    alpha = torch.atan((vs - float(cy)) / fy_v) + abs(float(pitch_rad))
    tan_a = torch.tan(alpha)
    z_ground = h_v / torch.clamp(tan_a, min=1e-4)
    in_band = (
        road_mask.to(dtype=torch.bool)
        & (tan_a > 1e-3)
        & (z_ground >= float(z_anchor_min_m))
        & (z_ground <= float(z_anchor_max_m))
        & torch.isfinite(z_pred)
        & (z_pred > 0.1)
    )

    scales = torch.ones(b, device=z_pred.device, dtype=torch.float32)
    for i in range(b):
        m = in_band[i]
        if int(m.sum().item()) >= int(min_pixels):
            ratios = z_ground[i][m] / z_pred[i][m]
            s = torch.median(ratios)
            scales[i] = torch.clamp(s, min=float(scale_bounds[0]), max=float(scale_bounds[1]))
    return z_pred * scales.view(b, 1, 1, 1), scales


def geodesic_so3_loss(R_pred: torch.Tensor, R_gt: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Mean geodesic SO(3) rotation angle error in radians."""
    _require_fp32(R_pred, "R_pred")
    _require_fp32(R_gt, "R_gt")
    rel = R_gt.transpose(-1, -2) @ R_pred
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = torch.clamp(0.5 * (trace - 1.0), min=-1.0 + eps, max=1.0 - eps)
    return torch.acos(cos_theta).mean()


def egomotion_loss(
    out: EgomotionOutput,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    *,
    dpitch_gt: torch.Tensor | None = None,
    droll_gt: torch.Tensor | None = None,
    rot_weight: float = 1.0,
    trans_weight: float = 1.0,
    tilt_weight: float = 0.25,
) -> torch.Tensor:
    """Offline sim-teacher egomotion loss: geodesic SO(3) + Huber translation + tilt."""
    _require_fp32(t_gt, "t_gt")
    loss = float(rot_weight) * geodesic_so3_loss(out.R_vo, R_gt)
    loss = loss + float(trans_weight) * F.smooth_l1_loss(out.t_vo, t_gt, beta=0.1)
    if dpitch_gt is not None:
        _require_fp32(dpitch_gt, "dpitch_gt")
        loss = loss + float(tilt_weight) * F.smooth_l1_loss(out.dpitch_rad, dpitch_gt, beta=0.02)
    if droll_gt is not None:
        _require_fp32(droll_gt, "droll_gt")
        loss = loss + float(tilt_weight) * F.smooth_l1_loss(out.droll_rad, droll_gt, beta=0.02)
    return loss


def canonical_depth_loss(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    grad_weight: float = 0.5,
) -> torch.Tensor:
    """Offline metric depth loss: log-L1 + spatial gradient matching (FP32)."""
    _require_fp32(z_pred, "z_pred")
    _require_fp32(z_gt, "z_gt")
    log_p = torch.log(torch.clamp(z_pred, min=1e-3))
    log_g = torch.log(torch.clamp(z_gt, min=1e-3))
    diff = torch.abs(log_p - log_g)
    if valid_mask is not None:
        m = valid_mask.to(dtype=torch.bool)
        if not bool(m.any()):
            return z_pred.sum() * 0.0
        l1 = diff[m].mean()
    else:
        l1 = diff.mean()
    gx = torch.abs((log_p[:, :, :, 1:] - log_p[:, :, :, :-1]) - (log_g[:, :, :, 1:] - log_g[:, :, :, :-1]))
    gy = torch.abs((log_p[:, :, 1:, :] - log_p[:, :, :-1, :]) - (log_g[:, :, 1:, :] - log_g[:, :, :-1, :]))
    return l1 + float(grad_weight) * (gx.mean() + gy.mean())


def ground_plane_height_loss(
    z_pred: torch.Tensor,
    road_mask: torch.Tensor,
    *,
    fy: float,
    cy: float,
    h_cam_m: float = 1.26,
    pitch_rad: float = -0.104719755,
    z_min_m: float = 5.0,
    z_max_m: float = 20.0,
) -> torch.Tensor:
    """Ground-plane height consistency loss on near-field road pixels (5-20 m)."""
    _require_fp32(z_pred, "z_pred")
    fy_v = _check_finite_positive("fy", fy)
    h_v = _check_finite_positive("h_cam_m", h_cam_m)
    b, _, h, w = z_pred.shape
    vs = torch.arange(h, device=z_pred.device, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    alpha = torch.atan((vs - float(cy)) / fy_v) + abs(float(pitch_rad))
    tan_a = torch.tan(alpha)
    z_ground = h_v / torch.clamp(tan_a, min=1e-4)
    m = road_mask.to(dtype=torch.bool) & (tan_a > 1e-3) & (z_ground >= float(z_min_m)) & (z_ground <= float(z_max_m))
    if not bool(m.any()):
        return z_pred.sum() * 0.0
    return F.smooth_l1_loss(torch.log(torch.clamp(z_pred[m], min=0.1)), torch.log(z_ground[m]), beta=0.05)


def side_overlap_scale_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    overlap_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-view overlap depth scale consistency loss (e.g., wide-pillarL/R, repeatL/R-rear)."""
    _require_fp32(z_a, "z_a")
    _require_fp32(z_b, "z_b")
    m = overlap_mask.to(dtype=torch.bool) & torch.isfinite(z_a) & torch.isfinite(z_b) & (z_a > 0.1) & (z_b > 0.1)
    if not bool(m.any()):
        return z_a.sum() * 0.0
    return F.smooth_l1_loss(torch.log(z_a[m]), torch.log(z_b[m]), beta=0.05)


def estimate_geoflow_pr1_vram_mb(
    vo_head: VisionEgomotionHead,
    depth_prior: CanonicalDepthPrior,
    *,
    p3_hw: tuple[int, int] = (90, 120),
    p2_hw: tuple[int, int] = (180, 240),
    batch_size: int = 2,
) -> dict[str, Any]:
    """Measure exact FP32 parameter + forward activation VRAM for P6 PR 1 heads."""
    fpn_ch = int(vo_head.cfg.fpn_ch)
    param_bytes = sum(p.numel() * p.element_size() for p in vo_head.parameters())
    param_bytes += sum(p.numel() * p.element_size() for p in depth_prior.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in vo_head.buffers())
    buf_bytes += sum(b.numel() * b.element_size() for b in depth_prior.buffers())

    def _tbytes(obj: Any) -> int:
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if isinstance(obj, (tuple, list)):
            return sum(_tbytes(x) for x in obj)
        return 0

    peak_act_bytes = 0
    hooks = []

    def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
        nonlocal peak_act_bytes
        live = _tbytes(inp) + _tbytes(out)
        if live > peak_act_bytes:
            peak_act_bytes = live

    for m in list(vo_head.modules()) + list(depth_prior.modules()):
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(_hook))

    was_vo_train = vo_head.training
    was_dp_train = depth_prior.training
    try:
        vo_head.eval()
        depth_prior.eval()
        with torch.no_grad():
            p3c = torch.zeros(batch_size, fpn_ch, p3_hw[0], p3_hw[1], dtype=torch.float32)
            p3p = torch.zeros(batch_size, fpn_ch, p3_hw[0], p3_hw[1], dtype=torch.float32)
            p2 = torch.zeros(batch_size, fpn_ch, p2_hw[0], p2_hw[1], dtype=torch.float32)
            _ = vo_head(p3c, p3p)
            _ = depth_prior(p2, f_cam=vo_head.cfg.f_canon)
    finally:
        for h in hooks:
            h.remove()
        vo_head.train(was_vo_train)
        depth_prior.train(was_dp_train)

    param_mb = (param_bytes + buf_bytes) / (1024.0 * 1024.0)
    # 2.2x allocator fragmentation/skip headroom (exact P4/P6 Pascal SM 6.1 formula)
    act_mb = (peak_act_bytes * 2.2) / (1024.0 * 1024.0)
    added_mb = param_mb + act_mb
    added_gb = added_mb / 1024.0
    live_total_gb = (P3_RV_VRAM_MB + P4_REPVIT_VRAM_MB + added_mb) / 1024.0
    return {
        "vo_params": sum(p.numel() for p in vo_head.parameters()),
        "depth_prior_params": sum(p.numel() for p in depth_prior.parameters()),
        "param_mb": round(param_mb, 3),
        "activation_mb": round(act_mb, 3),
        "added_vram_mb": round(added_mb, 3),
        "added_vram_gb": round(added_gb, 4),
        "live_total_vram_gb": round(live_total_gb, 4),
        "within_budget": bool(
            added_gb <= vo_head.cfg.vram_budget_gb
            and live_total_gb <= vo_head.cfg.live_total_vram_budget_gb
        ),
    }


__all__ = [
    "CanonicalDepthPrior",
    "DWConvBlock",
    "EgomotionOutput",
    "GeoFlowConfig",
    "LocalCorr2D",
    "P3_RV_VRAM_MB",
    "P4_REPVIT_VRAM_MB",
    "VisionEgomotionHead",
    "anchor_depth_to_ground_plane",
    "canonical_depth_loss",
    "egomotion_loss",
    "estimate_geoflow_pr1_vram_mb",
    "fuse_vo_translation_with_wheelspeed",
    "geodesic_so3_loss",
    "ground_plane_height_loss",
    "rot6d_to_matrix",
    "side_overlap_scale_loss",
]
