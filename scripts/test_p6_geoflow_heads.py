#!/usr/bin/env python3
# gvd-ci: requires torch
"""Fail-first tests for Breakthrough P6 PR 1: VisionEgomotionHead,
CanonicalDepthPrior, offline training losses, and FP32 VRAM budget.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

try:
    import pytest  # type: ignore
except Exception:  # pragma: no cover - stdlib fallback
    pytest = None  # type: ignore


def test_geoflow_config_validation() -> None:
    from python.train.geoflow_heads import GeoFlowConfig

    cfg = GeoFlowConfig()
    assert cfg.fpn_ch == 96
    assert cfg.f_canon == 1177.5
    assert cfg.vram_budget_gb <= 0.13
    assert cfg.live_total_vram_budget_gb <= 4.0

    for bad_kw in [
        {"fpn_ch": 0},
        {"corr_radius": 0},
        {"f_canon": float("nan")},
        {"f_canon": float("inf")},
        {"f_canon": -100.0},
        {"z_min_m": 10.0, "z_max_m": 5.0},
        {"h_cam_m": float("nan")},
        {"vram_budget_gb": float("nan")},
        {"live_total_vram_budget_gb": 0.0},
    ]:
        try:
            GeoFlowConfig(**bad_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_kw}")


def test_vision_egomotion_head_fp32_params_and_wheelspeed_fusion() -> None:
    from python.train.geoflow_heads import (
        GeoFlowConfig,
        VisionEgomotionHead,
        fuse_vo_translation_with_wheelspeed,
        rot6d_to_matrix,
    )

    torch.manual_seed(0)
    cfg = GeoFlowConfig(fpn_ch=96, corr_radius=3)
    head = VisionEgomotionHead(cfg).eval()
    n_params = sum(p.numel() for p in head.parameters())
    assert 150_000 <= n_params <= 170_000, f"unexpected param count {n_params}"

    # Shared P3 stride-8 features (B=2, 96, 45, 60) -> pure FP32
    p3_curr = torch.randn(2, 96, 45, 60, dtype=torch.float32)
    p3_prev = torch.randn(2, 96, 45, 60, dtype=torch.float32)
    raw = head(p3_curr, p3_prev)
    assert raw.shape == (2, 11)
    assert raw.dtype == torch.float32
    assert torch.isfinite(raw).all()

    # Reject non-FP32 inputs (Pascal SM 6.1 FP32-only invariant)
    try:
        head(p3_curr.half(), p3_prev.half())
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-FP32 input")

    # Decode SO(3) + wheelspeed * dt_sim fusion
    out = head.predict(p3_curr, p3_prev, wheelspeed_mps=18.0, dt_sim_s=0.1)
    assert out.R_vo.shape == (2, 3, 3)
    assert out.t_vo.shape == (2, 3)
    assert out.t_fused.shape == (2, 3)
    assert out.dpitch_rad.shape == (2,)
    assert out.droll_rad.shape == (2,)
    assert out.scale_source == "wheelspeed_sim_t"

    # R_vo must be valid SO(3): R^T R = I and det(R) = +1
    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(2, 3, 3)
    assert torch.allclose(out.R_vo.transpose(-1, -2) @ out.R_vo, eye, atol=1e-4)
    assert torch.allclose(torch.det(out.R_vo), torch.ones(2), atol=1e-4)

    # Fused translation norm must equal wheelspeed * dt_sim = 1.8 m
    fused_norms = torch.linalg.norm(out.t_fused, dim=-1)
    assert torch.allclose(fused_norms, torch.full((2,), 1.8), atol=1e-4)

    # Stopped ego (v < wheelspeed_min_mps) -> zero translation
    out_stop = head.predict(p3_curr, p3_prev, wheelspeed_mps=0.05, dt_sim_s=0.1)
    assert torch.allclose(out_stop.t_fused, torch.zeros_like(out_stop.t_fused), atol=1e-6)
    assert out_stop.scale_source == "stopped_ego"

    # Vision-only fallback when wheelspeed is None
    out_vis = head.predict(p3_curr, p3_prev)
    assert torch.allclose(out_vis.t_fused, out_vis.t_vo, atol=1e-6)
    assert out_vis.scale_source == "vision_only"

    # Pure-numpy fusion helper matches exact wheelspeed * dt_sim
    t_f = fuse_vo_translation_with_wheelspeed(np.array([0.0, 0.0, 1.0]), 18.0, 18.4, 0.1)
    assert math.isclose(float(np.linalg.norm(t_f)), 1.82, rel_tol=1e-6)

    # rot6d_to_matrix identity check
    r6_id = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    assert torch.allclose(rot6d_to_matrix(r6_id), torch.eye(3).unsqueeze(0), atol=1e-6)


def test_canonical_depth_prior_scaling_and_ground_anchor() -> None:
    from python.train.geoflow_heads import (
        CanonicalDepthPrior,
        GeoFlowConfig,
        anchor_depth_to_ground_plane,
    )

    torch.manual_seed(1)
    cfg = GeoFlowConfig(fpn_ch=96, f_canon=1177.5, z_min_m=0.5, z_max_m=250.0, h_cam_m=1.26)
    prior = CanonicalDepthPrior(cfg).eval()

    # Shared P2 stride-4 FPN features (B=2, 96, 48, 64)
    p2 = torch.randn(2, 96, 48, 64, dtype=torch.float32)
    z_main = prior(p2, f_cam=1177.5)
    z_narrow = prior(p2, f_cam=1905.2)
    assert z_main.shape == (2, 1, 48, 64)
    assert z_main.dtype == torch.float32
    assert float(z_main.detach().min()) >= cfg.z_min_m and float(z_main.detach().max()) <= cfg.z_max_m

    # Canonical scaling: z_narrow / z_main == 1905.2 / 1177.5 (away from clamps)
    z_c = torch.full((2, 1, 16, 16), 20.0, dtype=torch.float32)
    z_s1 = prior.scale_canonical_depth(z_c, f_cam=1177.5)
    z_s2 = prior.scale_canonical_depth(z_c, f_cam=torch.tensor([1905.2, 588.75]))
    assert torch.allclose(z_s1, z_c, atol=1e-4)
    assert torch.allclose(z_s2[0], torch.full((1, 16, 16), 20.0 * (1905.2 / 1177.5)), atol=1e-3)
    assert torch.allclose(z_s2[1], torch.full((1, 16, 16), 10.0), atol=1e-3)

    # Ground-plane height anchor removes 25% mono scale drift on road pixels
    H, W = 60, 80
    fy, cy = 785.0 / 6.0, H / 2.0
    pitch_rad = math.radians(-6.0)
    vs = torch.arange(H, dtype=torch.float32).view(1, 1, H, 1).expand(1, 1, H, W)
    # Ray angle below horizontal: alpha = atan((v - cy)/fy) + |pitch|
    alpha = torch.atan((vs - cy) / fy) + abs(pitch_rad)
    z_gt = torch.clamp(cfg.h_cam_m / torch.clamp(torch.tan(alpha), min=1e-3), 0.5, 250.0)
    road_mask = (z_gt >= 5.0) & (z_gt <= 20.0)
    z_drifted = z_gt * 1.25
    z_anchored, scale = anchor_depth_to_ground_plane(
        z_drifted, road_mask, fy=fy, cy=cy, h_cam_m=cfg.h_cam_m, pitch_rad=pitch_rad
    )
    assert math.isclose(float(scale[0]), 0.8, rel_tol=0.02)
    assert torch.allclose(z_anchored[road_mask], z_gt[road_mask], rtol=0.02)


def test_offline_losses_and_vram_budget() -> None:
    from python.train.geoflow_heads import (
        CanonicalDepthPrior,
        GeoFlowConfig,
        VisionEgomotionHead,
        canonical_depth_loss,
        egomotion_loss,
        estimate_geoflow_pr1_vram_mb,
        geodesic_so3_loss,
        ground_plane_height_loss,
        side_overlap_scale_loss,
    )

    torch.manual_seed(2)
    cfg = GeoFlowConfig()
    vo = VisionEgomotionHead(cfg).eval().eval()
    dp = CanonicalDepthPrior(cfg).eval()

    # Geodesic SO(3) loss is 0 on identity and positive on rotated
    R_id = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    assert float(geodesic_so3_loss(R_id, R_id)) < 1e-3
    ang = 0.2
    R_rot = torch.tensor([[[math.cos(ang), -math.sin(ang), 0.0],
                           [math.sin(ang), math.cos(ang), 0.0],
                           [0.0, 0.0, 1.0]]], dtype=torch.float32)
    assert math.isclose(float(geodesic_so3_loss(R_rot, R_id)), ang, abs_tol=1e-3)

    p3c = torch.randn(1, 96, 32, 40, dtype=torch.float32)
    p3p = torch.randn(1, 96, 32, 40, dtype=torch.float32)
    out = vo.predict(p3c, p3p)
    loss_vo = egomotion_loss(out, R_id, torch.zeros(1, 3), dpitch_gt=torch.zeros(1), droll_gt=torch.zeros(1))
    assert torch.isfinite(loss_vo) and float(loss_vo.detach()) >= 0.0
    loss_vo.backward()

    p2 = torch.randn(1, 96, 24, 32, dtype=torch.float32)
    z_pred = dp(p2, f_cam=1177.5)
    z_gt = torch.full_like(z_pred, 15.0)
    loss_d = canonical_depth_loss(z_pred, z_gt)
    road = torch.ones_like(z_pred, dtype=torch.bool)
    loss_g = ground_plane_height_loss(z_pred, road, fy=130.0, cy=12.0, h_cam_m=1.26, pitch_rad=math.radians(-6.0))
    loss_ov = side_overlap_scale_loss(z_pred, z_gt, road)
    total_d = loss_d + 0.1 * loss_g + 0.1 * loss_ov
    assert torch.isfinite(total_d) and float(total_d.detach()) >= 0.0
    total_d.backward()

    # FP32 VRAM budget check (<= 0.13 GB added, live total <= 4.0 GB)
    est = estimate_geoflow_pr1_vram_mb(vo, dp, p3_hw=(90, 120), p2_hw=(180, 240), batch_size=2)
    print(f"VRAM_PR1: {est}")
    assert est["added_vram_gb"] <= cfg.vram_budget_gb, f"added VRAM {est['added_vram_gb']:.4f} GB > {cfg.vram_budget_gb}"
    assert est["live_total_vram_gb"] <= cfg.live_total_vram_budget_gb
    assert est["within_budget"] is True




def test_geoflow_edge_cases_and_survivor_coverage() -> None:
    """Explicitly exercises M32, M33, M34, M36, M37, M39, M41, M43, M44, M45."""
    from python.train.geoflow_heads import (
        CanonicalDepthPrior,
        GeoFlowConfig,
        LocalCorr2D,
        VisionEgomotionHead,
        anchor_depth_to_ground_plane,
        canonical_depth_loss,
        estimate_geoflow_pr1_vram_mb,
        fuse_vo_translation_with_wheelspeed,
    )

    # M32: reverse / negative wheelspeed still scales by abs(v_avg) * dt (positive magnitude)
    t_rev = fuse_vo_translation_with_wheelspeed([0.0, 0.0, 1.0], -5.0, -5.0, 0.1)
    assert math.isclose(float(t_rev[2]), 0.5, abs_tol=1e-6), f"M32: {t_rev}"

    # M33: stopped ego below min_speed_mps returns zero
    t_stop = fuse_vo_translation_with_wheelspeed([0.0, 0.0, 1.0], 0.05, 0.05, 0.1, min_speed_mps=0.25)
    assert float(np.linalg.norm(t_stop)) == 0.0, f"M33: {t_stop}"

    # M34: negative dt returns zero
    t_neg = fuse_vo_translation_with_wheelspeed([0.0, 0.0, 1.0], 5.0, 5.0, -0.1)
    assert float(np.linalg.norm(t_neg)) == 0.0, f"M34: {t_neg}"

    # M36: LocalCorr2D applies 1/sqrt(c) normalization
    corr = LocalCorr2D(radius=1)
    ones = torch.ones(1, 16, 4, 4, dtype=torch.float32)
    cv = corr(ones, ones)
    # Center offset (dy=0, dx=0) is channel 4 of 9; dot product of 16 ones / sqrt(16) == 4.0 (without scale: 16.0)
    center_val = float(cv[0, 4, 2, 2].item())
    assert math.isclose(center_val, 4.0, abs_tol=1e-5), f"M36: expected 4.0, got {center_val}"

    # M37: dt_sim > max_dt_sim_s yields invalid_clock and zero translation
    cfg = GeoFlowConfig()
    vo = VisionEgomotionHead(cfg).eval()
    p3 = torch.randn(1, cfg.fpn_ch, 8, 10, dtype=torch.float32)
    out_gap = vo.predict(p3, p3, wheelspeed_mps=torch.tensor([18.0]), dt_sim_s=torch.tensor([0.9]))
    assert out_gap.scale_source == "invalid_clock", f"M37: {out_gap.scale_source}"
    assert float(out_gap.t_fused.abs().max().item()) == 0.0

    # M39: CanonicalDepthPrior clamps scaled depth to [z_min_m, z_max_m]
    dp = CanonicalDepthPrior(cfg).eval()
    p2 = torch.zeros(1, cfg.fpn_ch, 8, 10, dtype=torch.float32)
    z_hi = dp(p2, f_cam=1e5)
    z_lo = dp(p2, f_cam=1.0)
    assert float(z_hi.max().item()) <= cfg.z_max_m + 1e-6, f"M39 hi: {float(z_hi.max().item())}"
    assert float(z_lo.min().item()) >= cfg.z_min_m - 1e-6, f"M39 lo: {float(z_lo.min().item())}"

    # M44: CanonicalDepthPrior applies sigmoid so extreme log_z stays in [z_min_m, z_max_m]
    dp_ext = CanonicalDepthPrior(cfg).eval()
    with torch.no_grad():
        dp_ext.decoder[-1].weight.zero_()
        dp_ext.decoder[-1].bias.zero_()
    z_mid = dp_ext(p2, f_cam=cfg.f_canon)
    expected_mid = 0.5 * (cfg.z_min_m + cfg.z_max_m)
    assert math.isclose(float(z_mid.mean().item()), expected_mid, abs_tol=1.0), (
        f"M44: expected sigmoid(0)=0.5 -> {expected_mid}, got {float(z_mid.mean().item())}"
    )

    # M41: anchor_depth_to_ground_plane clamps scale to scale_bounds=(0.5, 2.0)
    road = torch.ones(1, 1, 24, 32, dtype=torch.bool)
    z_huge = torch.full((1, 1, 24, 32), 200.0, dtype=torch.float32)
    _, sc_lo = anchor_depth_to_ground_plane(z_huge, road, fy=130.0, cy=12.0, h_cam_m=1.26, pitch_rad=math.radians(-6.0))
    assert math.isclose(float(sc_lo[0].item()), 0.5, abs_tol=1e-5), f"M41 lo: {sc_lo}"
    z_tiny = torch.full((1, 1, 24, 32), 0.5, dtype=torch.float32)
    _, sc_hi = anchor_depth_to_ground_plane(z_tiny, road, fy=130.0, cy=12.0, h_cam_m=1.26, pitch_rad=math.radians(-6.0))
    assert math.isclose(float(sc_hi[0].item()), 2.0, abs_tol=1e-5), f"M41 hi: {sc_hi}"

    # M43: estimate_geoflow_pr1_vram_mb includes 2.2x Pascal allocator headroom
    est = estimate_geoflow_pr1_vram_mb(vo, dp, p3_hw=(90, 120), p2_hw=(180, 240), batch_size=2)
    assert est["activation_mb"] > 70.0, f"M43: expected 2.2x headroom (>70 MB), got {est['activation_mb']}"

    # M45: canonical_depth_loss includes spatial gradient smoothness term
    target = torch.full((1, 1, 8, 8), 10.0, dtype=torch.float32)
    pred = target.clone()
    pred[:, :, :, ::2] += 1.0
    pred[:, :, :, 1::2] -= 1.0
    l_no_grad = float(canonical_depth_loss(pred, target, grad_weight=0.0).item())
    l_with_grad = float(canonical_depth_loss(pred, target, grad_weight=0.5).item())
    assert l_with_grad > l_no_grad + 0.05, f"M45: grad term missing ({l_with_grad} vs {l_no_grad})"


ALL_TESTS = [
    test_geoflow_edge_cases_and_survivor_coverage,
    test_geoflow_config_validation,
    test_vision_egomotion_head_fp32_params_and_wheelspeed_fusion,
    test_canonical_depth_prior_scaling_and_ground_anchor,
    test_offline_losses_and_vram_budget,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
