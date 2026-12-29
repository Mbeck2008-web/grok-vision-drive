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



VEHICLE_SEM_IDS: tuple[int, ...] = (5, 27, 28)  # CAR=5, TRUCK=27, TRUCK_TRAILERS=28


@dataclass
class SceneFlowOutput:
    """Decoded stride-4 dynamic scene-flow outputs (pure FP32)."""

    f_obs: torch.Tensor        # (B, 2, H4, W4) observed 2D flow
    f_dyn: torch.Tensor        # (B, 2, H4, W4) dynamic residual 2D flow
    p_dyn_logit: torch.Tensor  # (B, 1, H4, W4) raw dynamic probability logit
    p_dyn: torch.Tensor        # (B, 1, H4, W4) sigmoid(p_dyn_logit) in (0, 1)
    vel_3d: torch.Tensor       # (B, 3, H4, W4) relative 3D velocity (m/s)
    raw: torch.Tensor          # (B, 8, H4, W4) raw 8-channel head output


class SharedFPNSceneFlowHead(nn.Module):
    """Module [C]: Coarse-to-fine (stride-16 + stride-8) shared-FPN local correlation
    + static-ego-warp residual -> (f_obs, f_dyn, p_dyn, vel_3d) at stride-4.

    Pure FP32 (~0.061M params), zero attention, zero 3D-conv, opt-in.
    """

    def __init__(self, fpn_ch: int = 96, desc_ch: int = 24) -> None:
        super().__init__()
        if isinstance(fpn_ch, bool) or int(fpn_ch) <= 0:
            raise ValueError(f"fpn_ch must be a positive int, got {fpn_ch!r}")
        if isinstance(desc_ch, bool) or int(desc_ch) <= 0:
            raise ValueError(f"desc_ch must be a positive int, got {desc_ch!r}")
        self.fpn_ch = int(fpn_ch)
        self.desc_ch = int(desc_ch)
        self.corr_s8 = LocalCorr2D(radius=4)    # 81 ch (+/-32 px at full res)
        self.down16 = nn.AvgPool2d(2, 2)
        self.corr_s16 = LocalCorr2D(radius=3)   # 49 ch (+/-48 px at full res for oncoming cars)
        self.ctx = nn.Sequential(
            nn.Conv2d(self.fpn_ch, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Input: corr_s8 (81) + corr_s16_up (49) + ctx (32) + f_ego (2) + cv_incons (1) = 165 ch
        self.dec = nn.Sequential(
            nn.Conv2d(165, 96, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            DWConvBlock(96, 96, stride=1),
            DWConvBlock(96, 64, stride=1),
            DWConvBlock(64, 48, stride=1),
        )
        self.refine_s4 = nn.Sequential(
            nn.Conv2d(48 + 16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, 1),  # f_obs(2) + f_dyn(2) + p_dyn_logit(1) + vel_3d(3)
        )
        self.p2_proj = nn.Conv2d(self.fpn_ch, 16, 1, bias=False)

    def forward(
        self,
        d_curr: torch.Tensor,
        d_prev: torch.Tensor,
        p3_curr: torch.Tensor,
        p2_curr: torch.Tensor,
        f_ego: torch.Tensor,
        cv_incons: torch.Tensor,
    ) -> SceneFlowOutput:
        for name, t in (
            ("d_curr", d_curr),
            ("d_prev", d_prev),
            ("p3_curr", p3_curr),
            ("p2_curr", p2_curr),
            ("f_ego", f_ego),
            ("cv_incons", cv_incons),
        ):
            _require_fp32(t, name)
            if t.ndim != 4:
                raise ValueError(f"{name} must be 4D (B, C, H, W), got shape {tuple(t.shape)}")

        b, dc, h8, w8 = d_curr.shape
        if d_prev.shape != d_curr.shape:
            raise ValueError(f"d_prev shape {tuple(d_prev.shape)} must match d_curr {tuple(d_curr.shape)}")
        if dc != self.desc_ch:
            raise ValueError(f"d_curr channels {dc} != desc_ch {self.desc_ch}")
        if p3_curr.shape != (b, self.fpn_ch, h8, w8):
            raise ValueError(f"p3_curr shape {tuple(p3_curr.shape)} != {(b, self.fpn_ch, h8, w8)}")
        if p2_curr.shape[0] != b or p2_curr.shape[1] != self.fpn_ch:
            raise ValueError(f"p2_curr batch/ch {tuple(p2_curr.shape[:2])} != {(b, self.fpn_ch)}")
        if f_ego.shape != (b, 2, h8, w8):
            raise ValueError(f"f_ego shape {tuple(f_ego.shape)} != {(b, 2, h8, w8)}")
        if cv_incons.shape != (b, 1, h8, w8):
            raise ValueError(f"cv_incons shape {tuple(cv_incons.shape)} != {(b, 1, h8, w8)}")

        c8 = self.corr_s8(d_curr, d_prev)
        c16 = self.corr_s16(self.down16(d_curr), self.down16(d_prev))
        c16_up = F.interpolate(c16, size=c8.shape[-2:], mode="bilinear", align_corners=False)
        ctx = self.ctx(p3_curr)
        x = torch.cat([c8, c16_up, ctx, f_ego, cv_incons], dim=1)
        feat8 = self.dec(x)
        feat4 = F.interpolate(feat8, size=p2_curr.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.refine_s4(torch.cat([feat4, self.p2_proj(p2_curr)], dim=1))
        p_dyn_logit = raw[:, 4:5]
        return SceneFlowOutput(
            f_obs=raw[:, 0:2],
            f_dyn=raw[:, 2:4],
            p_dyn_logit=p_dyn_logit,
            p_dyn=torch.sigmoid(p_dyn_logit),
            vel_3d=raw[:, 5:8],
            raw=raw,
        )


def focal_dice_dyn_loss(
    p_dyn_logit: torch.Tensor,
    dyn_mask_gt: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Offline binary focal + Dice loss for dynamic mask p_dyn supervision."""
    _require_fp32(p_dyn_logit, "p_dyn_logit")
    _require_fp32(dyn_mask_gt, "dyn_mask_gt")
    if p_dyn_logit.shape != dyn_mask_gt.shape:
        raise ValueError(f"p_dyn_logit {tuple(p_dyn_logit.shape)} != dyn_mask_gt {tuple(dyn_mask_gt.shape)}")
    target = torch.clamp(dyn_mask_gt, 0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(p_dyn_logit, target, reduction="none")
    prob = torch.sigmoid(p_dyn_logit)
    p_t = prob * target + (1.0 - prob) * (1.0 - target)
    alpha_t = float(alpha) * target + (1.0 - float(alpha)) * (1.0 - target)
    focal = alpha_t * ((1.0 - p_t).clamp(min=0.0) ** float(gamma)) * bce

    if valid_mask is not None:
        m = valid_mask.to(dtype=torch.float32)
        denom = m.sum().clamp(min=1.0)
        focal_loss = (focal * m).sum() / denom
        inter = (prob * target * m).sum()
        union = ((prob + target) * m).sum()
    else:
        focal_loss = focal.mean()
        inter = (prob * target).sum()
        union = (prob + target).sum()
    dice_loss = 1.0 - (2.0 * inter + float(eps)) / (union + float(eps))
    return focal_loss + dice_loss


def mixture_laplace_vel_loss(
    vel_3d_pred: torch.Tensor,
    vel_3d_gt: torch.Tensor,
    dyn_mask_gt: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    bg_weight: float = 0.1,
    scale_small: float = 0.5,
    scale_large: float = 4.0,
    mix_weight: float = 0.7,
) -> torch.Tensor:
    """Offline SEA-RAFT-style Mixture-of-Laplace NLL loss on 3D relative velocity.

    Prevents outlier explosions on fast oncoming vehicles while still supervising
    static background toward (0, 0, 0) with weight bg_weight.
    """
    _require_fp32(vel_3d_pred, "vel_3d_pred")
    _require_fp32(vel_3d_gt, "vel_3d_gt")
    _require_fp32(dyn_mask_gt, "dyn_mask_gt")
    if vel_3d_pred.shape != vel_3d_gt.shape:
        raise ValueError(f"vel_3d_pred {tuple(vel_3d_pred.shape)} != vel_3d_gt {tuple(vel_3d_gt.shape)}")
    s1 = _check_finite_positive("scale_small", scale_small)
    s2 = _check_finite_positive("scale_large", scale_large)
    w1 = float(mix_weight)
    if not (0.0 < w1 < 1.0):
        raise ValueError(f"mix_weight must be in (0, 1), got {mix_weight!r}")

    err = torch.abs(vel_3d_pred - vel_3d_gt)  # (B, 3, H, W)
    log_p1 = math.log(w1 / (2.0 * s1)) - err / s1
    log_p2 = math.log((1.0 - w1) / (2.0 * s2)) - err / s2
    nll = -torch.logsumexp(torch.stack([log_p1, log_p2], dim=0), dim=0)
    # Shift by zero-error floor so exact match approaches 0.
    nll_floor = -math.log(w1 / (2.0 * s1) + (1.0 - w1) / (2.0 * s2))
    nll = torch.clamp(nll - nll_floor, min=0.0).mean(dim=1, keepdim=True)

    dyn = torch.clamp(dyn_mask_gt, 0.0, 1.0)
    pix_w = dyn + float(bg_weight) * (1.0 - dyn)
    if valid_mask is not None:
        pix_w = pix_w * valid_mask.to(dtype=torch.float32)
    return (nll * pix_w).sum() / pix_w.sum().clamp(min=1.0)


def _ego_to_world_R(ego: dict[str, Any]) -> np.ndarray:
    fwd = np.asarray(ego["dir"], dtype=np.float64)
    up = np.asarray(ego["up"], dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    up_o = np.cross(right, fwd)
    return np.stack([right, fwd, up_o], axis=1)


def _cam_pose_world(ego: dict[str, Any], cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    R_we = _ego_to_world_R(ego)
    t_ew = np.asarray(ego["pos"], dtype=np.float64)
    R_ec = np.asarray(cam["R_cam_from_ego"], dtype=np.float64).T
    pos_m = np.asarray(cam["pos_m"], dtype=np.float64)
    return R_we @ R_ec, t_ew + R_we @ pos_m, R_we


def build_traffic_sceneflow_supervision(
    row: dict[str, Any],
    cam: dict[str, Any],
    depth_m: np.ndarray,
    *,
    sem: np.ndarray | None = None,
    out_hw: tuple[int, int] | None = None,
    moving_speed_thresh_mps: float = 0.5,
    vehicle_sem_ids: tuple[int, ...] = VEHICLE_SEM_IDS,
    z_min_m: float = 3.0,
    z_max_m: float = 95.0,
    min_obj_px: int = 16,
    frame: str = "ego",
) -> dict[str, Any]:
    """Offline sim-teacher supervision builder from state.jsonl traffic[*] OBBs.

    Training-time only (zero GT required at live runtime). Projects 3D traffic OBBs
    into the camera image, filters moving vehicles (||v_world|| > moving_speed_thresh_mps),
    intersects with depth band and optional vehicle semantic IDs, and emits dense
    dyn_mask (H, W) float32 + vel_3d_gt (3, H, W) float32 + valid_mask (H, W) bool.
    """
    if frame not in ("ego", "cam"):
        raise ValueError(f"frame must be 'ego' or 'cam', got {frame!r}")
    dep = np.asarray(depth_m, dtype=np.float32)
    if dep.ndim != 2:
        raise ValueError(f"depth_m must be 2D (H, W), got shape {dep.shape}")
    h, w = dep.shape
    K = np.asarray(cam["K"], dtype=np.float64)
    R_wc, t_cw, R_we = _cam_pose_world(row["ego"], cam)
    v_ego_w = np.asarray(row["ego"].get("vel", [0.0, 0.0, 0.0]), dtype=np.float64)

    sem_arr: np.ndarray | None = None
    veh_sem_mask: np.ndarray | None = None
    if sem is not None:
        sem_arr = np.asarray(sem)
        if sem_arr.shape != (h, w):
            raise ValueError(f"sem shape {sem_arr.shape} disagrees with depth_m shape {(h, w)}")
        cand_veh = np.isin(sem_arr, vehicle_sem_ids)
        if bool(cand_veh.any()):
            veh_sem_mask = cand_veh

    dyn_mask = np.zeros((h, w), dtype=np.float32)
    vel_3d_gt = np.zeros((3, h, w), dtype=np.float32)
    valid_mask = np.isfinite(dep) & (dep >= float(z_min_m)) & (dep <= float(z_max_m))
    if sem_arr is not None:
        valid_mask &= (sem_arr != 21)  # exclude sky

    objects: list[dict[str, Any]] = []
    # Paint farther objects first so closer vehicles win overlaps.
    traffic_rows = list(row.get("traffic") or [])
    projected: list[tuple[float, dict[str, Any], np.ndarray]] = []
    for tr in traffic_rows:
        c_w = np.asarray(tr["pos"], dtype=np.float64)
        v_w = np.asarray(tr.get("vel", [0.0, 0.0, 0.0]), dtype=np.float64)
        d_w = np.asarray(tr["dir"], dtype=np.float64)
        d_w = d_w / max(float(np.linalg.norm(d_w)), 1e-12)
        u_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r_w = np.cross(d_w, u_w)
        r_w = r_w / max(float(np.linalg.norm(r_w)), 1e-12)
        u_w = np.cross(r_w, d_w)
        L = float(tr["length_m"])
        Wd = float(tr["width_m"])
        Ht = float(tr["height_m"])
        corners_w = np.array([
            c_w + sx * Wd * r_w + sy * L * d_w + sz * Ht * u_w
            for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)
        ], dtype=np.float64)
        corners_c = (R_wc.T @ (corners_w - t_cw).T).T
        if np.all(corners_c[:, 2] <= 1.5):
            continue
        ok_c = corners_c[:, 2] > 1.0
        uv = (K @ corners_c[ok_c].T).T
        uv = uv[:, :2] / uv[:, 2:3]
        u0 = max(0, int(math.floor(float(uv[:, 0].min()))))
        v0 = max(0, int(math.floor(float(uv[:, 1].min()))))
        u1 = min(w - 1, int(math.ceil(float(uv[:, 0].max()))))
        v1 = min(h - 1, int(math.ceil(float(uv[:, 1].max()))))
        if (u1 - u0) < 4 or (v1 - v0) < 4:
            continue

        center_c = R_wc.T @ (c_w - t_cw)
        z_c = float(center_c[2])
        if z_c < float(z_min_m) or z_c > float(z_max_m):
            continue

        sub_d = dep[v0 : v1 + 1, u0 : u1 + 1]
        in_z = np.isfinite(sub_d) & (np.abs(sub_d - z_c) < max(3.0, 0.55 * L))
        if veh_sem_mask is not None:
            in_z = in_z & veh_sem_mask[v0 : v1 + 1, u0 : u1 + 1]
        n_px = int(in_z.sum())
        if n_px < int(min_obj_px):
            continue

        speed_world = float(np.linalg.norm(v_w))
        is_moving = speed_world > float(moving_speed_thresh_mps)
        v_rel_w = v_w - v_ego_w
        v_rel_ego = R_we.T @ v_rel_w
        v_rel_cam = R_wc.T @ v_rel_w
        pos_ego = R_we.T @ (c_w - np.asarray(row["ego"]["pos"], dtype=np.float64))
        ray_hat = center_c / max(float(np.linalg.norm(center_c)), 1e-12)
        closing_mps = float(-np.dot(v_rel_cam, ray_hat))

        obj_mask = np.zeros((h, w), dtype=bool)
        obj_mask[v0 : v1 + 1, u0 : u1 + 1] = in_z
        meta = {
            "id": tr.get("id"),
            "bbox": [u0, v0, u1, v1],
            "n_px": n_px,
            "z_m": z_c,
            "pos_ego": pos_ego.astype(np.float64),
            "v_rel_ego": v_rel_ego.astype(np.float64),
            "v_rel_cam": v_rel_cam.astype(np.float64),
            "closing_mps": closing_mps,
            "speed_world_mps": speed_world,
            "is_moving": is_moving,
        }
        projected.append((z_c, meta, obj_mask))

    projected.sort(key=lambda item: item[0], reverse=True)
    for _, meta, obj_mask in projected:
        objects.append(meta)
        if meta["is_moving"]:
            dyn_mask[obj_mask] = 1.0
            v_use = meta["v_rel_ego"] if frame == "ego" else meta["v_rel_cam"]
            vel_3d_gt[0, obj_mask] = float(v_use[0])
            vel_3d_gt[1, obj_mask] = float(v_use[1])
            vel_3d_gt[2, obj_mask] = float(v_use[2])

    if out_hw is not None and tuple(out_hw) != (h, w):
        oh, ow = int(out_hw[0]), int(out_hw[1])
        if oh <= 0 or ow <= 0:
            raise ValueError(f"out_hw must be positive, got {out_hw!r}")
        ys = np.clip(np.round((np.arange(oh) + 0.5) * (h / oh) - 0.5).astype(np.int64), 0, h - 1)
        xs = np.clip(np.round((np.arange(ow) + 0.5) * (w / ow) - 0.5).astype(np.int64), 0, w - 1)
        dyn_mask = dyn_mask[np.ix_(ys, xs)]
        vel_3d_gt = vel_3d_gt[:, ys][:, :, xs]
        valid_mask = valid_mask[np.ix_(ys, xs)]

    return {
        "dyn_mask": dyn_mask,
        "vel_3d_gt": vel_3d_gt,
        "valid_mask": valid_mask,
        "objects": objects,
    }


def load_clip_sceneflow_supervision(
    clip_dir: str | Any,
    frame_idx: int,
    *,
    cam_id: str = "main",
    out_hw: tuple[int, int] | None = None,
    moving_speed_thresh_mps: float = 0.5,
    frame: str = "ego",
) -> dict[str, Any]:
    """Load offline scene-flow supervision for one frame from a recorded BeamNG clip."""
    import json
    from pathlib import Path
    import cv2  # local import so pure-torch callers without cv2 still work

    root = Path(clip_dir)
    cams_meta = json.loads((root / "cameras.json").read_text(encoding="utf-8"))
    cam_entry = next((c for c in cams_meta["cameras"] if c["id"] == cam_id), None)
    if cam_entry is None:
        raise ValueError(f"camera {cam_id!r} not found in {root / 'cameras.json'}")

    fwd = np.asarray(cam_entry["direction"], dtype=np.float64)
    up = np.asarray(cam_entry["up"], dtype=np.float64)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    up_o = np.cross(right, fwd)
    cam = {
        "K": np.asarray(cam_entry["intrinsics"]["K"], dtype=np.float64),
        "pos_m": np.asarray(cam_entry["pos_m"], dtype=np.float64),
        "R_cam_from_ego": np.stack([right, -up_o, fwd], axis=0),
    }

    rows = [json.loads(line) for line in (root / "state.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    idx = int(frame_idx)
    if idx < 0 or idx >= len(rows):
        raise IndexError(f"frame_idx {idx} out of range [0, {len(rows)})")

    dep_path = root / "gtd" / f"{cam_id}_depth" / "000" / f"{idx:06d}.png"
    if not dep_path.is_file():
        dep_path = root / "raw" / f"{cam_id}_depth" / "000" / f"{idx:06d}.png"
    dep_raw = cv2.imread(str(dep_path), cv2.IMREAD_UNCHANGED)
    if dep_raw is None:
        raise FileNotFoundError(f"depth frame not found: {dep_path}")
    depth_m = dep_raw.astype(np.float32) / 100.0

    sem_path = root / "sem" / cam_id / f"{idx:06d}.png"
    sem = cv2.imread(str(sem_path), cv2.IMREAD_UNCHANGED) if sem_path.is_file() else None
    return build_traffic_sceneflow_supervision(
        rows[idx],
        cam,
        depth_m,
        sem=sem,
        out_hw=out_hw,
        moving_speed_thresh_mps=moving_speed_thresh_mps,
        frame=frame,
    )


def estimate_geoflow_pr2_vram_mb(
    sf_head: SharedFPNSceneFlowHead,
    *,
    batch_size: int = 2,
    p3_hw: tuple[int, int] = (90, 120),
    pr2_vram_budget_gb: float = 0.25,
    live_total_vram_budget_gb: float = 4.0,
) -> dict[str, Any]:
    """Estimate FP32 VRAM for SharedFPNSceneFlowHead via exact PyTorch forward hooks."""
    p2_hw = (p3_hw[0] * 2, p3_hw[1] * 2)
    param_bytes = sum(p.numel() * 4 for p in sf_head.parameters())
    buf_bytes = sum(b.numel() * 4 for b in sf_head.buffers())
    peak_act_bytes = 0

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        nonlocal peak_act_bytes
        tensors = [out] if isinstance(out, torch.Tensor) else [t for t in out if isinstance(t, torch.Tensor)] if isinstance(out, (tuple, list)) else []
        sz = sum(t.numel() * 4 for t in tensors)
        if sz > peak_act_bytes:
            peak_act_bytes = sz

    hooks = [m.register_forward_hook(_hook) for m in sf_head.modules() if len(list(m.children())) == 0]
    was_train = sf_head.training
    try:
        sf_head.eval()
        with torch.no_grad():
            d_c = torch.zeros(batch_size, sf_head.desc_ch, p3_hw[0], p3_hw[1], dtype=torch.float32)
            d_p = torch.zeros(batch_size, sf_head.desc_ch, p3_hw[0], p3_hw[1], dtype=torch.float32)
            p3 = torch.zeros(batch_size, sf_head.fpn_ch, p3_hw[0], p3_hw[1], dtype=torch.float32)
            p2 = torch.zeros(batch_size, sf_head.fpn_ch, p2_hw[0], p2_hw[1], dtype=torch.float32)
            f_ego = torch.zeros(batch_size, 2, p3_hw[0], p3_hw[1], dtype=torch.float32)
            cv_inc = torch.zeros(batch_size, 1, p3_hw[0], p3_hw[1], dtype=torch.float32)
            _ = sf_head(d_c, d_p, p3, p2, f_ego, cv_inc)
    finally:
        for h in hooks:
            h.remove()
        sf_head.train(was_train)

    param_mb = (param_bytes + buf_bytes) / (1024.0 * 1024.0)
    act_mb = (peak_act_bytes * 2.2) / (1024.0 * 1024.0)
    added_mb = param_mb + act_mb
    added_gb = added_mb / 1024.0
    live_total_gb = (P3_RV_VRAM_MB + P4_REPVIT_VRAM_MB + added_mb) / 1024.0
    return {
        "sceneflow_params": sum(p.numel() for p in sf_head.parameters()),
        "param_mb": round(param_mb, 3),
        "activation_mb": round(act_mb, 3),
        "added_vram_mb": round(added_mb, 3),
        "added_vram_gb": round(added_gb, 4),
        "live_total_vram_gb": round(live_total_gb, 4),
        "within_budget": bool(
            added_gb <= float(pr2_vram_budget_gb)
            and live_total_gb <= float(live_total_vram_budget_gb)
        ),
    }


# ---------------------------------------------------------------------------
# Breakthrough P6 PR 3: Adaptive Temporal Stereo + 4-Slot FP32 Ring Buffer
# + Dynamic-Masked Depth Fusion (GVD-GeoFlow-FP32)
# ---------------------------------------------------------------------------

PASCAL_PEAK_TFLOPS = 11.34
PASCAL_PEAK_BW_GBS = 484.0
BEAMNG_GPU_SHARE = 0.35
CORESIDENT_SCALE = 1.0 / (1.0 - BEAMNG_GPU_SHARE)
KERNEL_LAUNCH_MS = 0.008
GEOFLOW_BYPASS_SPEED_MPS = 0.8


def build_inverse_depth_planes(
    n_planes: int = 32,
    z_min: float = 2.5,
    z_max: float = 120.0,
    *,
    f_cam_px: float | None = None,
    f_canon_px: float = 1177.5,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build D monotonically increasing metric depth planes spaced uniformly in 1/Z.

    When f_cam_px is provided, planes are canonicalized by f_cam_px / f_canon_px
    so narrow/main/wide cameras share one intrinsics-canonical cost volume.
    """
    if isinstance(n_planes, bool) or int(n_planes) < 2:
        raise ValueError(f"n_planes must be an int >= 2, got {n_planes!r}")
    z_lo = _check_finite_positive("z_min", z_min)
    z_hi = _check_finite_positive("z_max", z_max)
    if z_lo >= z_hi:
        raise ValueError(f"z_min ({z_lo}) must be < z_max ({z_hi})")
    f0 = _check_finite_positive("f_canon_px", f_canon_px)
    scale = 1.0
    if f_cam_px is not None:
        fc = _check_finite_positive("f_cam_px", f_cam_px)
        scale = fc / f0
    inv_z = torch.linspace(1.0 / z_lo, 1.0 / z_hi, int(n_planes), dtype=torch.float32, device=device)
    return (1.0 / inv_z) * scale


def build_plane_sweep_grids(
    h: int,
    w: int,
    K: torch.Tensor,
    R_rel: torch.Tensor,
    t_rel: torch.Tensor,
    depth_planes: torch.Tensor,
) -> torch.Tensor:
    """Build F.grid_sample sampling grids (B, D, H, W, 2) warping reference
    descriptors into the current view across D inverse-depth planes.

    Transforms current-camera 3D points X_curr into reference camera frame via
    X_ref = R_rel @ X_curr + t_rel and projects with K. Behind-camera pixels
    (z_ref <= 1e-4) are mapped out-of-bounds (2.0) so padding_mode='zeros'
    zeros them without NaN/inf.
    """
    if isinstance(h, bool) or int(h) <= 0 or isinstance(w, bool) or int(w) <= 0:
        raise ValueError(f"h and w must be positive ints, got h={h!r}, w={w!r}")
    _require_fp32(K, "K")
    _require_fp32(R_rel, "R_rel")
    _require_fp32(t_rel, "t_rel")
    _require_fp32(depth_planes, "depth_planes")
    if K.ndim != 3 or K.shape[-2:] != (3, 3):
        raise ValueError(f"K must be (B, 3, 3), got {tuple(K.shape)}")
    b = int(K.shape[0])
    if R_rel.shape != (b, 3, 3):
        raise ValueError(f"R_rel must be {(b, 3, 3)}, got {tuple(R_rel.shape)}")
    if t_rel.shape != (b, 3):
        raise ValueError(f"t_rel must be {(b, 3)}, got {tuple(t_rel.shape)}")
    if depth_planes.ndim == 1:
        planes = depth_planes.unsqueeze(0).expand(b, -1)
    elif depth_planes.ndim == 2 and depth_planes.shape[0] == b:
        planes = depth_planes
    else:
        raise ValueError(f"depth_planes must be (D,) or (B, D), got {tuple(depth_planes.shape)}")
    d = int(planes.shape[1])
    if d < 1:
        raise ValueError("depth_planes must have D >= 1")

    hi, wi = int(h), int(w)
    dev = K.device
    ys = torch.arange(hi, dtype=torch.float32, device=dev) + 0.5
    xs = torch.arange(wi, dtype=torch.float32, device=dev) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    pix = torch.stack([gx, gy, ones], dim=0).reshape(3, hi * wi)

    k_inv = torch.linalg.inv(K)
    rays = torch.matmul(k_inv, pix.unsqueeze(0))
    rot_rays = torch.matmul(R_rel, rays)
    x_ref = rot_rays.unsqueeze(1) * planes.view(b, d, 1, 1) + t_rel.view(b, 1, 3, 1)
    proj = torch.matmul(K.unsqueeze(1), x_ref)
    z_ref = proj[:, :, 2, :]
    valid = z_ref > 1e-4
    z_safe = torch.where(valid, z_ref, torch.ones_like(z_ref))
    u_ref = proj[:, :, 0, :] / z_safe
    v_ref = proj[:, :, 1, :] / z_safe
    nx = (2.0 * u_ref / float(wi)) - 1.0
    ny = (2.0 * v_ref / float(hi)) - 1.0
    oob = torch.full_like(nx, 2.0)
    nx = torch.where(valid, nx, oob)
    ny = torch.where(valid, ny, oob)
    return torch.stack([nx, ny], dim=-1).reshape(b, d, hi, wi, 2)


def compute_foe_radius_map(
    h: int,
    w: int,
    K: torch.Tensor,
    t_rel: torch.Tensor,
    *,
    inner_deg: float = 2.0,
    outer_deg: float = 8.0,
) -> torch.Tensor:
    """Compute smooth FOE (Focus of Expansion) weight r_foe in [0, 1] of shape
    (B, 1, H, W). Returns 0.0 inside the <= inner_deg epipole singularity cone
    (or when ||t_rel|| < 1e-6), ramping smoothly to 1.0 outside outer_deg.
    """
    if isinstance(h, bool) or int(h) <= 0 or isinstance(w, bool) or int(w) <= 0:
        raise ValueError(f"h and w must be positive ints, got h={h!r}, w={w!r}")
    _require_fp32(K, "K")
    _require_fp32(t_rel, "t_rel")
    in_deg = _check_finite_positive("inner_deg", inner_deg, allow_zero=True)
    out_deg = _check_finite_positive("outer_deg", outer_deg)
    if out_deg <= in_deg:
        raise ValueError(f"outer_deg ({out_deg}) must be > inner_deg ({in_deg})")
    if K.ndim != 3 or K.shape[-2:] != (3, 3):
        raise ValueError(f"K must be (B, 3, 3), got {tuple(K.shape)}")
    b = int(K.shape[0])
    if t_rel.shape != (b, 3):
        raise ValueError(f"t_rel must be {(b, 3)}, got {tuple(t_rel.shape)}")

    hi, wi = int(h), int(w)
    dev = K.device
    ys = torch.arange(hi, dtype=torch.float32, device=dev) + 0.5
    xs = torch.arange(wi, dtype=torch.float32, device=dev) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([gx, gy, torch.ones_like(gx)], dim=0).reshape(3, hi * wi)
    rays = torch.matmul(torch.linalg.inv(K), pix.unsqueeze(0))
    rays_u = F.normalize(rays, dim=1, eps=1e-8)

    t_norm = t_rel.norm(dim=1, keepdim=True)
    has_motion = (t_norm > 1e-6).view(b, 1, 1, 1)
    t_u = F.normalize(t_rel, dim=1, eps=1e-8).unsqueeze(-1)
    cos_theta = (rays_u * t_u).sum(dim=1).abs().clamp(0.0, 1.0)
    theta_deg = torch.acos(cos_theta) * (180.0 / math.pi)
    weight = ((theta_deg - in_deg) / (out_deg - in_deg)).clamp(0.0, 1.0)
    weight = weight.reshape(b, 1, hi, wi)
    return torch.where(has_motion, weight, torch.zeros_like(weight))


class PlaneSweepCostVolume(nn.Module):
    """Explicit D-plane inverse-depth temporal stereo cost volume at stride-8.

    Uses bilinear F.grid_sample warp + dot-product similarity in a per-plane loop
    so peak VRAM stays O(B*C*H*W) instead of O(B*D*C*H*W) (pure FP32).
    """

    def __init__(self, n_planes: int = 32) -> None:
        super().__init__()
        if isinstance(n_planes, bool) or int(n_planes) < 2:
            raise ValueError(f"n_planes must be an int >= 2, got {n_planes!r}")
        self.n_planes = int(n_planes)

    def forward(
        self,
        f_curr: torch.Tensor,
        f_ref: torch.Tensor,
        grids: torch.Tensor,
    ) -> torch.Tensor:
        _require_fp32(f_curr, "f_curr")
        _require_fp32(f_ref, "f_ref")
        _require_fp32(grids, "grids")
        if f_curr.ndim != 4 or f_ref.ndim != 4:
            raise ValueError(
                f"f_curr and f_ref must be 4D (B, C, H, W), got {tuple(f_curr.shape)} and {tuple(f_ref.shape)}"
            )
        if f_curr.shape != f_ref.shape:
            raise ValueError(f"f_ref shape {tuple(f_ref.shape)} must match f_curr {tuple(f_curr.shape)}")
        b, _c, h, w = f_curr.shape
        if grids.shape != (b, self.n_planes, h, w, 2):
            raise ValueError(f"grids shape {tuple(grids.shape)} != {(b, self.n_planes, h, w, 2)}")
        vols: list[torch.Tensor] = []
        for d in range(self.n_planes):
            warped = F.grid_sample(
                f_ref,
                grids[:, d],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            vols.append((f_curr * warped).sum(dim=1, keepdim=True))
        return torch.cat(vols, dim=1)


@dataclass
class RingBufferSlot:
    """One FP32 keyframe slot stored in DescriptorRingBuffer."""

    desc: torch.Tensor
    pose_t: torch.Tensor
    pose_R: torch.Tensor | None
    sim_t: float
    v_ego: float
    frame_idx: int


class DescriptorRingBuffer:
    """4-slot FP32 stride-8 descriptor ring buffer with adaptive baseline keyframe
    selection k = argmin |B_k - target_baseline_m| (preferring B_k >= min_baseline_m)
    and automatic bypass when v_ego < 0.8 m/s.
    """

    def __init__(self, capacity: int = 4) -> None:
        if isinstance(capacity, bool) or int(capacity) < 1:
            raise ValueError(f"capacity must be a positive int, got {capacity!r}")
        self.capacity = int(capacity)
        self._slots: list[RingBufferSlot] = []
        self._frame_counter = 0

    @property
    def slots(self) -> tuple[RingBufferSlot, ...]:
        return tuple(self._slots)

    def __len__(self) -> int:
        return len(self._slots)

    def clear(self) -> None:
        self._slots.clear()

    def memory_bytes(self) -> int:
        return sum(s.desc.numel() * s.desc.element_size() for s in self._slots)

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def push(
        self,
        desc: torch.Tensor,
        pose_t: torch.Tensor,
        *,
        pose_R: torch.Tensor | None = None,
        sim_t: float = 0.0,
        v_ego: float = 0.0,
    ) -> None:
        _require_fp32(desc, "desc")
        _require_fp32(pose_t, "pose_t")
        if desc.ndim != 4:
            raise ValueError(f"desc must be 4D (B, C, H, W), got {tuple(desc.shape)}")
        if pose_t.ndim not in (1, 2) or pose_t.shape[-1] != 3:
            raise ValueError(f"pose_t must be (3,) or (B, 3), got {tuple(pose_t.shape)}")
        r_store: torch.Tensor | None = None
        if pose_R is not None:
            _require_fp32(pose_R, "pose_R")
            if pose_R.ndim not in (2, 3) or pose_R.shape[-2:] != (3, 3):
                raise ValueError(f"pose_R must be (3, 3) or (B, 3, 3), got {tuple(pose_R.shape)}")
            r_store = pose_R.detach().clone()
        if isinstance(sim_t, bool) or not math.isfinite(float(sim_t)):
            raise ValueError(f"sim_t must be a finite float, got {sim_t!r}")
        if isinstance(v_ego, bool) or not math.isfinite(float(v_ego)):
            raise ValueError(f"v_ego must be a finite float, got {v_ego!r}")

        slot = RingBufferSlot(
            desc=desc.detach().clone(),
            pose_t=pose_t.detach().clone(),
            pose_R=r_store,
            sim_t=float(sim_t),
            v_ego=float(v_ego),
            frame_idx=self._frame_counter,
        )
        self._frame_counter += 1
        if len(self._slots) >= self.capacity:
            self._slots.pop(0)
        self._slots.append(slot)

    def select_keyframe(
        self,
        curr_pose_t: torch.Tensor,
        *,
        target_baseline_m: float = 2.5,
        min_baseline_m: float = 1.5,
        v_ego: float | None = None,
        min_speed_mps: float = GEOFLOW_BYPASS_SPEED_MPS,
    ) -> tuple[RingBufferSlot | None, int, float]:
        """Select optimal past keyframe slot.

        Returns (slot, k_ago, baseline_m) where k_ago is 1-based from newest slot
        (1..len(buf)), or (None, -1, 0.0) when bypassed or buffer is empty.
        """
        _require_fp32(curr_pose_t, "curr_pose_t")
        if curr_pose_t.ndim not in (1, 2) or curr_pose_t.shape[-1] != 3:
            raise ValueError(f"curr_pose_t must be (3,) or (B, 3), got {tuple(curr_pose_t.shape)}")
        target_b = _check_finite_positive("target_baseline_m", target_baseline_m)
        min_b = _check_finite_positive("min_baseline_m", min_baseline_m, allow_zero=True)
        min_v = _check_finite_positive("min_speed_mps", min_speed_mps, allow_zero=True)

        if v_ego is not None:
            if isinstance(v_ego, bool) or not math.isfinite(float(v_ego)) or float(v_ego) < min_v:
                return None, -1, 0.0
        if not self._slots:
            return None, -1, 0.0

        candidates: list[tuple[RingBufferSlot, int, float]] = []
        for k_ago, slot in enumerate(reversed(self._slots), start=1):
            delta = curr_pose_t.detach() - slot.pose_t.to(device=curr_pose_t.device)
            b_val = float(delta.norm(dim=-1).mean().item())
            if math.isfinite(b_val):
                candidates.append((slot, k_ago, b_val))

        if not candidates:
            return None, -1, 0.0

        eligible = [c for c in candidates if c[2] >= min_b]
        if eligible:
            return min(eligible, key=lambda c: (abs(c[2] - target_b), c[1]))

        best_pos = max(candidates, key=lambda c: (c[2], -c[1]))
        if best_pos[2] <= 1e-4:
            return None, -1, 0.0
        return best_pos


@dataclass
class TemporalStereoOutput:
    """Outputs of AdaptiveTemporalStereoHead at stride-8 (pure FP32)."""

    d_curr: torch.Tensor
    depth_logits: torch.Tensor
    z_cv: torch.Tensor
    conf_logit: torch.Tensor
    conf_cv: torch.Tensor
    cv_inconsistency: torch.Tensor
    bypassed: bool = False


class AdaptiveTemporalStereoHead(nn.Module):
    """Module [B]: Adaptive-baseline D=32 inverse-depth plane-sweep cost volume +
    2D depthwise-separable hourglass regularizer (pure FP32, ~0.021M params).
    """

    def __init__(
        self,
        fpn_ch: int = 96,
        desc_ch: int = 24,
        n_planes: int = 32,
        *,
        z_min: float = 2.5,
        z_max: float = 120.0,
        f_canon_px: float = 1177.5,
    ) -> None:
        super().__init__()
        if isinstance(fpn_ch, bool) or int(fpn_ch) <= 0:
            raise ValueError(f"fpn_ch must be a positive int, got {fpn_ch!r}")
        if isinstance(desc_ch, bool) or int(desc_ch) <= 0:
            raise ValueError(f"desc_ch must be a positive int, got {desc_ch!r}")
        if isinstance(n_planes, bool) or int(n_planes) < 2:
            raise ValueError(f"n_planes must be an int >= 2, got {n_planes!r}")
        self.fpn_ch = int(fpn_ch)
        self.desc_ch = int(desc_ch)
        self.n_planes = int(n_planes)
        self.z_min = _check_finite_positive("z_min", z_min)
        self.z_max = _check_finite_positive("z_max", z_max)
        if self.z_min >= self.z_max:
            raise ValueError(f"z_min ({self.z_min}) must be < z_max ({self.z_max})")
        self.f_canon_px = _check_finite_positive("f_canon_px", f_canon_px)

        self.desc = nn.Sequential(
            nn.Conv2d(self.fpn_ch, self.desc_ch, 1, bias=False),
            nn.BatchNorm2d(self.desc_ch),
        )
        self.ps = PlaneSweepCostVolume(n_planes=self.n_planes)
        self.reg_enc1 = DWConvBlock(self.n_planes, 48, stride=1)
        self.reg_enc2 = DWConvBlock(48, 64, stride=2)
        self.reg_bot = DWConvBlock(64, 64, stride=1)
        self.reg_dec1 = DWConvBlock(64 + 48, 48, stride=1)
        self.out_logits = nn.Conv2d(48, self.n_planes + 2, 1)

    def extract_descriptor(self, p3: torch.Tensor) -> torch.Tensor:
        _require_fp32(p3, "p3")
        if p3.ndim != 4 or p3.shape[1] != self.fpn_ch:
            raise ValueError(f"p3 must be (B, {self.fpn_ch}, H, W), got {tuple(p3.shape)}")
        return F.normalize(self.desc(p3), dim=1, eps=1e-6)

    def bypass(
        self,
        p3_curr: torch.Tensor,
        z_mono_s8: torch.Tensor | None = None,
    ) -> TemporalStereoOutput:
        """Stopped-ego bypass (v_ego < 0.8 m/s): still extracts shared 24-ch descriptor
        for Module [C] cross-traffic scene flow while skipping plane-sweep & hourglass.
        """
        d_curr = self.extract_descriptor(p3_curr)
        b, _c, h8, w8 = d_curr.shape
        dev = d_curr.device
        if z_mono_s8 is not None:
            _require_fp32(z_mono_s8, "z_mono_s8")
            if z_mono_s8.shape != (b, 1, h8, w8):
                raise ValueError(f"z_mono_s8 shape {tuple(z_mono_s8.shape)} != {(b, 1, h8, w8)}")
            z_cv = z_mono_s8
        else:
            z_cv = torch.zeros(b, 1, h8, w8, dtype=torch.float32, device=dev)
        zeros_1 = torch.zeros(b, 1, h8, w8, dtype=torch.float32, device=dev)
        zeros_d = torch.zeros(b, self.n_planes, h8, w8, dtype=torch.float32, device=dev)
        return TemporalStereoOutput(
            d_curr=d_curr,
            depth_logits=zeros_d,
            z_cv=z_cv,
            conf_logit=torch.full_like(zeros_1, -20.0),
            conf_cv=zeros_1,
            cv_inconsistency=zeros_1,
            bypassed=True,
        )

    def forward(
        self,
        p3_curr: torch.Tensor,
        desc_ref: torch.Tensor,
        grids: torch.Tensor,
        *,
        depth_planes: torch.Tensor | None = None,
        f_cam_px: float | None = None,
    ) -> TemporalStereoOutput:
        d_curr = self.extract_descriptor(p3_curr)
        _require_fp32(desc_ref, "desc_ref")
        _require_fp32(grids, "grids")
        if desc_ref.shape != d_curr.shape:
            raise ValueError(f"desc_ref shape {tuple(desc_ref.shape)} != d_curr {tuple(d_curr.shape)}")

        cv = self.ps(d_curr, desc_ref, grids)
        e1 = self.reg_enc1(cv)
        e2 = self.reg_bot(self.reg_enc2(e1))
        u1 = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.reg_dec1(torch.cat([u1, e1], dim=1))
        out = self.out_logits(dec)

        depth_logits = out[:, : self.n_planes]
        conf_logit = out[:, self.n_planes : self.n_planes + 1]
        cv_incons = out[:, self.n_planes + 1 : self.n_planes + 2]

        if depth_planes is not None:
            _require_fp32(depth_planes, "depth_planes")
            if depth_planes.shape != (self.n_planes,):
                raise ValueError(f"depth_planes shape {tuple(depth_planes.shape)} != {(self.n_planes,)}")
            planes = depth_planes.to(device=d_curr.device)
        else:
            planes = build_inverse_depth_planes(
                self.n_planes,
                self.z_min,
                self.z_max,
                f_cam_px=f_cam_px,
                f_canon_px=self.f_canon_px,
                device=d_curr.device,
            )
        probs = F.softmax(depth_logits, dim=1)
        z_cv = (probs * planes.view(1, self.n_planes, 1, 1)).sum(dim=1, keepdim=True)
        return TemporalStereoOutput(
            d_curr=d_curr,
            depth_logits=depth_logits,
            z_cv=z_cv,
            conf_logit=conf_logit,
            conf_cv=torch.sigmoid(conf_logit),
            cv_inconsistency=cv_incons,
            bypassed=False,
        )


@dataclass
class DepthFusionOutput:
    """Outputs of DynamicMaskedDepthFusion at stride-4 (pure FP32)."""

    z_final: torch.Tensor
    alpha: torch.Tensor
    delta_z: torch.Tensor


class DynamicMaskedDepthFusion(nn.Module):
    """Module [D]: Fuses stride-4 anchored Z_mono + upsampled Z_cv with dynamic
    mask (1 - p_dyn) and FOE gate r_foe (pure FP32, ~0.004M params).

    Non-finite p_dyn values are conservatively treated as dynamic (1.0) so
    moving-object cost-volume blowup never corrupts Z_final.
    """

    def __init__(self, fpn_ch: int = 96) -> None:
        super().__init__()
        if isinstance(fpn_ch, bool) or int(fpn_ch) <= 0:
            raise ValueError(f"fpn_ch must be a positive int, got {fpn_ch!r}")
        self.fpn_ch = int(fpn_ch)
        self.p2_proj = nn.Conv2d(self.fpn_ch, 16, 1, bias=False)
        self.fuse = nn.Sequential(
            DWConvBlock(21, 32, stride=1),
            DWConvBlock(32, 24, stride=1),
            nn.Conv2d(24, 2, 1),
        )

    def forward(
        self,
        p2_curr: torch.Tensor,
        z_mono: torch.Tensor,
        z_cv: torch.Tensor,
        conf_cv: torch.Tensor,
        p_dyn: torch.Tensor,
        foe_r: torch.Tensor,
        *,
        residual_scale: float = 0.1,
        z_min: float = 0.1,
    ) -> DepthFusionOutput:
        for name, t in (
            ("p2_curr", p2_curr),
            ("z_mono", z_mono),
            ("z_cv", z_cv),
            ("conf_cv", conf_cv),
            ("p_dyn", p_dyn),
            ("foe_r", foe_r),
        ):
            _require_fp32(t, name)
            if t.ndim != 4:
                raise ValueError(f"{name} must be 4D (B, C, H, W), got {tuple(t.shape)}")
        b, c, h4, w4 = p2_curr.shape
        if c != self.fpn_ch:
            raise ValueError(f"p2_curr channels {c} != fpn_ch {self.fpn_ch}")
        for name, t in (("z_mono", z_mono), ("z_cv", z_cv), ("conf_cv", conf_cv), ("p_dyn", p_dyn), ("foe_r", foe_r)):
            if t.shape != (b, 1, h4, w4):
                raise ValueError(f"{name} shape {tuple(t.shape)} != {(b, 1, h4, w4)}")
        res_s = _check_finite_positive("residual_scale", residual_scale, allow_zero=True)
        z_lo = _check_finite_positive("z_min", z_min)

        p_dyn_safe = torch.nan_to_num(p_dyn, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)
        foe_r_safe = torch.nan_to_num(foe_r, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        conf_safe = torch.nan_to_num(conf_cv, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)

        x = torch.cat([self.p2_proj(p2_curr), z_mono, z_cv, conf_safe, p_dyn_safe, foe_r_safe], dim=1)
        out = self.fuse(x)
        delta_z = out[:, 0:1]
        alpha = torch.sigmoid(out[:, 1:2]) * (1.0 - p_dyn_safe) * foe_r_safe
        z_final = (alpha * z_cv + (1.0 - alpha) * z_mono + res_s * delta_z).clamp(min=z_lo)
        return DepthFusionOutput(z_final=z_final, alpha=alpha, delta_z=delta_z)


def temporal_stereo_fusion_loss(
    z_cv: torch.Tensor,
    z_final: torch.Tensor,
    z_gt: torch.Tensor,
    dyn_mask_gt: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    w_cv: float = 0.5,
    w_final: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """PR 3 depth supervision loss: static-only log-L1 on z_cv (masked by
    1 - dyn_mask_gt so moving cars never corrupt stereo supervision) plus
    full-pixel log-L1 on z_final.
    """
    for name, t in (("z_cv", z_cv), ("z_final", z_final), ("z_gt", z_gt), ("dyn_mask_gt", dyn_mask_gt)):
        _require_fp32(t, name)
    if not (z_cv.shape == z_final.shape == z_gt.shape == dyn_mask_gt.shape):
        raise ValueError("z_cv, z_final, z_gt, dyn_mask_gt must have identical shapes")

    w_cv_f = _check_finite_positive("w_cv", w_cv, allow_zero=True)
    w_fin_f = _check_finite_positive("w_final", w_final, allow_zero=True)
    gt_valid = (z_gt > eps) & torch.isfinite(z_gt)
    if valid_mask is not None:
        gt_valid = gt_valid & (valid_mask > 0.5)
    valid_f = gt_valid.to(torch.float32)
    static_f = valid_f * (1.0 - dyn_mask_gt.clamp(0.0, 1.0))

    log_gt = torch.log(z_gt.clamp(min=eps))
    err_cv = (torch.log(z_cv.clamp(min=eps)) - log_gt).abs()
    err_fin = (torch.log(z_final.clamp(min=eps)) - log_gt).abs()

    l_cv = (err_cv * static_f).sum() / static_f.sum().clamp(min=1.0)
    l_fin = (err_fin * valid_f).sum() / valid_f.sum().clamp(min=1.0)
    return w_cv_f * l_cv + w_fin_f * l_fin


class GVDGeoFlowFP32(nn.Module):
    """Complete P6 add-on (Modules [A]+[B]+[C]+[D]) sitting directly on P4 RepViT-M1.1 + FPN96."""

    def __init__(self, fpn_ch: int = 96, desc_ch: int = 24, n_planes: int = 32) -> None:
        super().__init__()
        self.vo = VisionEgomotionHead(GeoFlowConfig(fpn_ch=fpn_ch))
        self.stereo = AdaptiveTemporalStereoHead(fpn_ch=fpn_ch, desc_ch=desc_ch, n_planes=n_planes)
        self.sceneflow = SharedFPNSceneFlowHead(fpn_ch=fpn_ch, desc_ch=desc_ch)
        self.depth_fuse = DynamicMaskedDepthFusion(fpn_ch=fpn_ch)

    def forward(
        self,
        p3_curr: torch.Tensor,
        p3_prev: torch.Tensor,
        p2_curr: torch.Tensor,
        desc_ref: torch.Tensor,
        grids: torch.Tensor,
        f_ego: torch.Tensor,
        z_mono: torch.Tensor,
        foe_r: torch.Tensor,
        *,
        bypass_stereo: bool = False,
    ) -> tuple[torch.Tensor, DepthFusionOutput, SceneFlowOutput, TemporalStereoOutput]:
        vo_b = min(2, int(p3_curr.shape[0]))
        pose_raw = self.vo(p3_curr[:vo_b], p3_prev[:vo_b])
        if bypass_stereo:
            z_mono_s8 = F.interpolate(z_mono, size=p3_curr.shape[-2:], mode="bilinear", align_corners=False)
            st_out = self.stereo.bypass(p3_curr, z_mono_s8=z_mono_s8)
        else:
            st_out = self.stereo(p3_curr, desc_ref, grids)
        sf_out = self.sceneflow(st_out.d_curr, desc_ref, p3_curr, p2_curr, f_ego, st_out.cv_inconsistency)
        z_cv_s4 = F.interpolate(st_out.z_cv, size=p2_curr.shape[-2:], mode="bilinear", align_corners=False)
        conf_s4 = F.interpolate(st_out.conf_cv, size=p2_curr.shape[-2:], mode="bilinear", align_corners=False)
        df_out = self.depth_fuse(p2_curr, z_mono, z_cv_s4, conf_s4, sf_out.p_dyn, foe_r)
        return pose_raw, df_out, sf_out, st_out


def _profile_geoflow_pascal(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
) -> dict[str, float]:
    """Exact PyTorch forward-hook Pascal SM 6.1 FP32 roofline profiler (matches Spec Sec 6)."""
    def _tbytes(obj: Any) -> int:
        if isinstance(obj, torch.Tensor):
            return obj.numel() * 4
        if isinstance(obj, (tuple, list)):
            return sum(_tbytes(x) for x in obj)
        return 0

    was_train = model.training
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    weight_mb = params * 4.0 / (1024.0 ** 2)
    total_flops = 0.0
    total_bw = 0.0
    compute_ms = 0.0
    bw_ms = 0.0
    n_ops = 0
    peak_act_bytes = sum(_tbytes(t) for t in inputs)

    def add_op(flops: float, rw: float, eta_c: float, eta_b: float) -> None:
        nonlocal total_flops, total_bw, compute_ms, bw_ms, n_ops
        n_ops += 1
        total_flops += flops
        total_bw += rw
        if flops > 0.0:
            compute_ms += (flops / (PASCAL_PEAK_TFLOPS * 1e12 * eta_c)) * 1000.0
        if rw > 0.0:
            bw_ms += (rw / (PASCAL_PEAK_BW_GBS * 1e9 * eta_b)) * 1000.0

    def _hook(mod: nn.Module, inp: Any, out: Any) -> None:
        nonlocal peak_act_bytes
        in_b, out_b = _tbytes(inp), _tbytes(out)
        if in_b + out_b > peak_act_bytes:
            peak_act_bytes = in_b + out_b
        if isinstance(mod, nn.Conv2d):
            x0, y0 = inp[0], out
            b_sz, c_out, h_out, w_out = y0.shape
            c_in = x0.shape[1]
            kh, kw = mod.kernel_size
            flops = 2.0 * b_sz * c_out * h_out * w_out * (c_in // mod.groups) * kh * kw
            wb = mod.weight.numel() * 4 + (mod.bias.numel() * 4 if mod.bias is not None else 0)
            is_dw = mod.groups == c_in and c_in > 1
            add_op(flops, in_b + out_b + wb, 0.18 if is_dw else 0.60, 0.50 if is_dw else 0.72)
        elif isinstance(mod, nn.Linear):
            x0 = inp[0]
            toks = x0.numel() // mod.in_features
            flops = 2.0 * toks * mod.in_features * mod.out_features
            wb = mod.weight.numel() * 4 + (mod.bias.numel() * 4 if mod.bias is not None else 0)
            add_op(flops, in_b + out_b + wb, 0.62, 0.72)
        elif isinstance(mod, LocalCorr2D):
            f1 = inp[0]
            b_sz, c_ch, h_sz, w_sz = f1.shape
            k2 = (2 * mod.radius + 1) ** 2
            flops = 2.0 * b_sz * k2 * c_ch * h_sz * w_sz
            rw = b_sz * c_ch * h_sz * w_sz * 4 * (1.0 + 0.25 * k2) + out_b
            add_op(flops, rw, 0.35, 0.62)
        elif isinstance(mod, PlaneSweepCostVolume):
            f1 = inp[0]
            b_sz, c_ch, h_sz, w_sz = f1.shape
            d_pl = mod.n_planes
            flops = b_sz * d_pl * h_sz * w_sz * (6.0 * c_ch)
            rw = b_sz * c_ch * h_sz * w_sz * 4 * (1.0 + 0.35 * d_pl) + b_sz * d_pl * h_sz * w_sz * 8 + out_b
            add_op(flops, rw, 0.30, 0.60)
        elif isinstance(mod, (nn.BatchNorm2d, nn.ReLU)):
            add_op(4.0 * (in_b // 4), in_b + out_b, 0.22, 0.58)

    hooks = [
        m.register_forward_hook(_hook)
        for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear, LocalCorr2D, PlaneSweepCostVolume, nn.BatchNorm2d, nn.ReLU))
    ]
    try:
        with torch.no_grad():
            _ = model(*inputs)
    finally:
        for h_ref in hooks:
            h_ref.remove()
        model.train(was_train)

    ded_ms = max(compute_ms, bw_ms) + 0.35 * min(compute_ms, bw_ms) + n_ops * KERNEL_LAUNCH_MS
    cores_ms = ded_ms * CORESIDENT_SCALE
    peak_act_mb = (peak_act_bytes * 2.2) / (1024.0 ** 2)
    return {
        "params": float(params),
        "weight_mb": round(weight_mb, 3),
        "gflops": round(total_flops / 1e9, 3),
        "bw_mb": round(total_bw / (1024.0 ** 2), 2),
        "peak_act_mb": round(peak_act_mb, 2),
        "pascal_ded_ms": round(ded_ms, 2),
        "pascal_cores_ms": round(cores_ms, 2),
    }


def estimate_geoflow_pr3_profile(
    model: GVDGeoFlowFP32 | None = None,
    *,
    vram_budget_gb: float = 1.45,
    tier_c_front5_budget_ms: float = 13.5,
    tier_d_front3_budget_ms: float = 7.5,
) -> dict[str, Any]:
    """Estimate full P3+P4+P6 FP32 VRAM and Pascal SM 6.1 co-resident tick latency
    for Tier C 10 Hz Front-5 and Tier D 20 Hz Front-3 via exact PyTorch forward hooks.
    """
    m = model if model is not None else GVDGeoFlowFP32(fpn_ch=96)
    desc_ch = m.stereo.desc_ch
    n_planes = m.stereo.n_planes
    fpn_ch = m.stereo.fpn_ch

    def _mk(b_sz: int, h_img: int, w_img: int) -> tuple[torch.Tensor, ...]:
        h8, w8 = h_img // 8, w_img // 8
        h4, w4 = h_img // 4, w_img // 4
        return (
            torch.zeros(b_sz, fpn_ch, h8, w8, dtype=torch.float32),
            torch.zeros(b_sz, fpn_ch, h8, w8, dtype=torch.float32),
            torch.zeros(b_sz, fpn_ch, h4, w4, dtype=torch.float32),
            torch.zeros(b_sz, desc_ch, h8, w8, dtype=torch.float32),
            torch.zeros(b_sz, n_planes, h8, w8, 2, dtype=torch.float32),
            torch.zeros(b_sz, 2, h8, w8, dtype=torch.float32),
            torch.ones(b_sz, 1, h4, w4, dtype=torch.float32) * 20.0,
            torch.ones(b_sz, 1, h4, w4, dtype=torch.float32),
        )

    def _combine(groups: list[dict[str, float]], ring_mb: float) -> dict[str, Any]:
        w_mb = groups[0]["weight_mb"]
        peak_act = max(g["peak_act_mb"] for g in groups)
        add_mb = w_mb + peak_act + ring_mb
        total_gb = (P3_RV_VRAM_MB + P4_REPVIT_VRAM_MB + add_mb) / 1024.0
        return {
            "params": int(groups[0]["params"]),
            "gflops": round(sum(g["gflops"] for g in groups), 2),
            "bw_mb": round(sum(g["bw_mb"] for g in groups), 1),
            "peak_act_mb": round(peak_act, 1),
            "ring_buf_mb": round(ring_mb, 2),
            "added_vram_mb": round(add_mb, 1),
            "added_vram_gb": round(add_mb / 1024.0, 4),
            "total_live_vram_gb": round(total_gb, 4),
            "pascal_ded_ms": round(sum(g["pascal_ded_ms"] for g in groups), 2),
            "pascal_cores_ms": round(sum(g["pascal_cores_ms"] for g in groups), 2),
        }

    p_mn960 = _profile_geoflow_pascal(m, _mk(2, 720, 960))
    p_w360 = _profile_geoflow_pascal(m, _mk(1, 360, 640))
    p_pil480 = _profile_geoflow_pascal(m, _mk(2, 480, 640))
    p_mn768 = _profile_geoflow_pascal(m, _mk(2, 576, 768))
    p_mn640 = _profile_geoflow_pascal(m, _mk(2, 480, 640))

    rb_f3_960 = 4 * (2 * desc_ch * 90 * 120 + desc_ch * 45 * 80) * 4 / (1024.0 ** 2)
    rb_f5_960 = rb_f3_960 + 4 * (2 * desc_ch * 60 * 80) * 4 / (1024.0 ** 2)
    rb_f3_768 = 4 * (2 * desc_ch * 72 * 96 + desc_ch * 45 * 80) * 4 / (1024.0 ** 2)
    rb_f3_640 = 4 * (2 * desc_ch * 60 * 80 + desc_ch * 45 * 80) * 4 / (1024.0 ** 2)

    tier_c_f3 = _combine([p_mn960, p_w360], rb_f3_960)
    tier_c_f5 = _combine([p_mn960, p_w360, p_pil480], rb_f5_960)
    tier_d_f3_768 = _combine([p_mn768, p_w360], rb_f3_768)
    tier_d_f3_640 = _combine([p_mn640, p_w360], rb_f3_640)

    within = bool(
        tier_c_f5["total_live_vram_gb"] <= float(vram_budget_gb)
        and tier_d_f3_768["total_live_vram_gb"] <= float(vram_budget_gb)
        and tier_c_f5["pascal_cores_ms"] <= float(tier_c_front5_budget_ms)
        and tier_d_f3_768["pascal_cores_ms"] <= float(tier_d_front3_budget_ms)
    )
    return {
        "tier_c_10hz_front3": tier_c_f3,
        "tier_c_10hz_front5": tier_c_f5,
        "tier_d_20hz_front3_768p": tier_d_f3_768,
        "tier_d_20hz_front3_640p": tier_d_f3_640,
        "within_pr3_gates": within,
    }

__all__ = [
    "CanonicalDepthPrior",
    "DWConvBlock",
    "EgomotionOutput",
    "GeoFlowConfig",
    "LocalCorr2D",
    "P3_RV_VRAM_MB",
    "P4_REPVIT_VRAM_MB",
    "SceneFlowOutput",
    "SharedFPNSceneFlowHead",
    "VEHICLE_SEM_IDS",
    "VisionEgomotionHead",
    "anchor_depth_to_ground_plane",
    "build_traffic_sceneflow_supervision",
    "canonical_depth_loss",
    "egomotion_loss",
    "estimate_geoflow_pr1_vram_mb",
    "estimate_geoflow_pr2_vram_mb",
    "focal_dice_dyn_loss",
    "fuse_vo_translation_with_wheelspeed",
    "geodesic_so3_loss",
    "ground_plane_height_loss",
    "load_clip_sceneflow_supervision",
    "mixture_laplace_vel_loss",
    "rot6d_to_matrix",
    "side_overlap_scale_loss",
    "AdaptiveTemporalStereoHead",
    "BEAMNG_GPU_SHARE",
    "CORESIDENT_SCALE",
    "DepthFusionOutput",
    "DescriptorRingBuffer",
    "DynamicMaskedDepthFusion",
    "GEOFLOW_BYPASS_SPEED_MPS",
    "GVDGeoFlowFP32",
    "KERNEL_LAUNCH_MS",
    "PASCAL_PEAK_BW_GBS",
    "PASCAL_PEAK_TFLOPS",
    "PlaneSweepCostVolume",
    "RingBufferSlot",
    "TemporalStereoOutput",
    "build_inverse_depth_planes",
    "build_plane_sweep_grids",
    "compute_foe_radius_map",
    "estimate_geoflow_pr3_profile",
    "temporal_stereo_fusion_loss",
]
