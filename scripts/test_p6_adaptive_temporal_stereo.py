#!/usr/bin/env python3
# gvd-ci: requires torch
"""Fail-first tests for Breakthrough P6 PR 3: AdaptiveTemporalStereoHead,
4-slot FP32 descriptor ring buffer, DynamicMaskedDepthFusion, Tier C/D runtime
scheduling with v_ego < 0.8 m/s bypass, and Pascal SM 6.1 VRAM/tick budget.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:
    import pytest  # type: ignore
except Exception:  # pragma: no cover - stdlib fallback
    pytest = None  # type: ignore


def _make_intrinsics(b: int, fx: float, fy: float, cx: float, cy: float) -> torch.Tensor:
    k = torch.zeros(b, 3, 3, dtype=torch.float32)
    k[:, 0, 0] = fx
    k[:, 1, 1] = fy
    k[:, 0, 2] = cx
    k[:, 1, 2] = cy
    k[:, 2, 2] = 1.0
    return k


def test_inverse_depth_planes_and_canonical_scaling() -> None:
    from python.train.geoflow_heads import build_inverse_depth_planes

    planes = build_inverse_depth_planes(n_planes=32, z_min=2.5, z_max=120.0)
    assert planes.shape == (32,)
    assert planes.dtype == torch.float32
    assert abs(float(planes[0]) - 2.5) < 1e-4
    assert abs(float(planes[-1]) - 120.0) < 1e-3
    # Strictly increasing in depth and uniform in inverse depth.
    diffs = planes[1:] - planes[:-1]
    assert bool((diffs > 0).all())
    inv_diffs = (1.0 / planes[:-1]) - (1.0 / planes[1:])
    assert float((inv_diffs - inv_diffs.mean()).abs().max()) < 1e-5

    # Canonical focal scaling: f_cam / f_canon scales depth planes proportionally.
    planes_narrow = build_inverse_depth_planes(
        n_planes=32, z_min=2.5, z_max=120.0, f_cam_px=1440.0, f_canon_px=720.0
    )
    assert torch.allclose(planes_narrow, planes * 2.0, atol=1e-4)

    for bad_kw in (
        {"n_planes": 0},
        {"n_planes": True},
        {"z_min": 0.0},
        {"z_min": 120.0, "z_max": 2.5},
        {"z_min": 10.0, "z_max": 10.0},
        {"f_cam_px": -10.0},
        {"f_cam_px": float("nan")},
        {"f_canon_px": 0.0},
    ):
        try:
            build_inverse_depth_planes(**bad_kw)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_kw}")


def test_plane_sweep_grids_and_cost_volume_exact_triangulation() -> None:
    from python.train.geoflow_heads import (
        PlaneSweepCostVolume,
        build_inverse_depth_planes,
        build_plane_sweep_grids,
    )

    h, w = 24, 32
    planes = build_inverse_depth_planes(n_planes=32, z_min=5.0, z_max=100.0)
    gt_idx = 22  # far-range plane
    z_gt = float(planes[gt_idx])

    k = _make_intrinsics(1, fx=90.0, fy=90.0, cx=w / 2.0, cy=h / 2.0)
    r_rel = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    # Ego moved forward by 2.5 m -> static points move +2.5 m in ref frame (+z_ref = z_curr + 2.5)
    t_rel = torch.tensor([[0.0, 0.0, 2.5]], dtype=torch.float32)

    grids = build_plane_sweep_grids(h, w, k, r_rel, t_rel, planes)
    assert grids.shape == (1, 32, h, w, 2)
    assert grids.dtype == torch.float32
    assert torch.isfinite(grids).all()

    # Construct a textured reference descriptor and warp it to current view at exact z_gt.
    torch.manual_seed(7)
    f_ref = F.normalize(torch.randn(1, 24, h, w, dtype=torch.float32), dim=1)
    f_curr = F.grid_sample(
        f_ref, grids[:, gt_idx], mode="bilinear", padding_mode="zeros", align_corners=False
    )
    f_curr = F.normalize(f_curr, dim=1, eps=1e-6)

    ps = PlaneSweepCostVolume(n_planes=32)
    cv = ps(f_curr, f_ref, grids)
    assert cv.shape == (1, 32, h, w)
    assert cv.dtype == torch.float32
    assert torch.isfinite(cv).all()

    # Off-FOE interior pixels must peak at the exact GT depth plane!
    # Pick pixels far from FOE (image center) and away from borders.
    patch_scores = cv[0, :, 2:7, 2:8].mean(dim=(1, 2))
    best_idx = int(patch_scores.argmax().item())
    assert best_idx == gt_idx, f"expected peak at plane {gt_idx} (z={z_gt:.1f}m), got {best_idx}"
    assert float(patch_scores[gt_idx]) > 0.65
    assert float(patch_scores[gt_idx]) > float(patch_scores[0]) + 0.30

    # Behind-camera points (z_ref <= 1e-4) must map to out-of-bounds (2.0) without NaN/inf.
    t_behind = torch.tensor([[0.0, 0.0, -20.0]], dtype=torch.float32)
    g_behind = build_plane_sweep_grids(h, w, k, r_rel, t_behind, torch.tensor([5.0, 10.0], dtype=torch.float32))
    assert torch.isfinite(g_behind).all()
    assert float((g_behind - 2.0).abs().max()) < 1e-6

    # Non-FP32 must be rejected.
    try:
        ps(f_curr.half(), f_ref, grids)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for float16 f_curr")


def test_foe_radius_map_singularity_gating() -> None:
    from python.train.geoflow_heads import compute_foe_radius_map

    h, w = 36, 48
    k = _make_intrinsics(1, fx=120.0, fy=120.0, cx=w / 2.0, cy=h / 2.0)
    t_fwd = torch.tensor([[0.0, 0.0, 2.5]], dtype=torch.float32)
    r_foe = compute_foe_radius_map(h, w, k, t_fwd, inner_deg=2.0, outer_deg=8.0)
    assert r_foe.shape == (1, 1, h, w)
    assert r_foe.dtype == torch.float32
    assert float(r_foe.min()) >= 0.0 and float(r_foe.max()) <= 1.0
    # Center pixel is inside <=2 deg FOE cone -> 0.0
    assert float(r_foe[0, 0, h // 2, w // 2]) == 0.0
    # Corner pixel is well outside 8 deg cone -> 1.0
    assert float(r_foe[0, 0, 0, 0]) == 1.0

    # Zero translation -> no temporal baseline -> all zeros.
    t_zero = torch.zeros(1, 3, dtype=torch.float32)
    r_zero = compute_foe_radius_map(h, w, k, t_zero)
    assert float(r_zero.abs().max()) == 0.0


def test_descriptor_ring_buffer_4slot_adaptive_selection_and_bypass() -> None:
    from python.train.geoflow_heads import DescriptorRingBuffer

    buf = DescriptorRingBuffer(capacity=4)
    assert len(buf) == 0
    assert buf.memory_bytes() == 0

    # Empty buffer returns (None, -1, 0.0).
    slot, k_idx, b_m = buf.select_keyframe(torch.zeros(3, dtype=torch.float32), v_ego=10.0)
    assert slot is None and k_idx == -1 and b_m == 0.0

    # Push 6 frames at 10 Hz, v=15 m/s (1.5 m per tick); capacity=4 keeps latest 4!
    for i in range(6):
        d = torch.full((2, 24, 12, 16), float(i), dtype=torch.float32, requires_grad=True)
        pose_t = torch.tensor([0.0, 0.0, float(i) * 1.5], dtype=torch.float32)
        buf.push(d, pose_t, sim_t=i * 0.1, v_ego=15.0)

    assert len(buf) == 4
    # Stored descriptors must be detached (no autograd graph leak across ticks).
    assert not buf.slots[-1].desc.requires_grad
    expected_bytes = 4 * (2 * 24 * 12 * 16) * 4
    assert buf.memory_bytes() == expected_bytes
    assert abs(buf.memory_mb() - expected_bytes / (1024.0 ** 2)) < 1e-6

    # Current position at tick 6: z = 9.0 m.
    # Slots hold ticks 5 (z=7.5 -> B=1.5), 4 (z=6.0 -> B=3.0), 3 (z=4.5 -> B=4.5), 2 (z=3.0 -> B=6.0).
    # |B - 2.5|: k=1 -> 1.0, k=2 -> 0.5, k=3 -> 2.0, k=4 -> 3.5 -> picks k=2 (tick 4, B=3.0 m).
    curr_t = torch.tensor([0.0, 0.0, 9.0], dtype=torch.float32)
    slot, k_idx, b_m = buf.select_keyframe(curr_t, target_baseline_m=2.5, min_baseline_m=1.5, v_ego=15.0)
    assert slot is not None
    assert k_idx == 2
    assert abs(b_m - 3.0) < 1e-5
    assert abs(float(slot.desc[0, 0, 0, 0]) - 4.0) < 1e-5

    # Low speed (5 m/s -> 0.5 m per tick): slots at 0.5, 1.0, 1.5, 2.0 m from curr -> picks k=4 (B=2.0 m >= 1.5 m).
    buf.clear()
    assert len(buf) == 0
    for i in range(4):
        d = torch.full((1, 24, 8, 8), float(i), dtype=torch.float32)
        buf.push(d, torch.tensor([0.0, 0.0, float(i) * 0.5], dtype=torch.float32), sim_t=i * 0.1, v_ego=5.0)
    slot, k_idx, b_m = buf.select_keyframe(
        torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32),
        target_baseline_m=2.5,
        min_baseline_m=1.5,
        v_ego=5.0,
    )
    assert slot is not None and k_idx == 4 and abs(b_m - 2.0) < 1e-5

    # Strictly prefer B_k >= min_baseline_m (1.5 m) even if a sub-threshold slot is numerically closer to 2.5 m.
    buf.clear()
    buf.push(torch.full((1, 24, 4, 4), 10.0, dtype=torch.float32), torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32))
    buf.push(torch.full((1, 24, 4, 4), 20.0, dtype=torch.float32), torch.tensor([0.0, 0.0, 2.3], dtype=torch.float32))
    # Curr at z=3.7 -> k=1 has B=1.4 (<1.5, |B-2.5|=1.1); k=2 has B=3.7 (>=1.5, |B-2.5|=1.2) -> MUST pick k=2.
    s_el, k_el, b_el = buf.select_keyframe(torch.tensor([0.0, 0.0, 3.7], dtype=torch.float32), target_baseline_m=2.5, min_baseline_m=1.5, v_ego=10.0)
    assert s_el is not None and k_el == 2 and abs(b_el - 3.7) < 1e-5

    # Stationary poses (B == 0) must bypass even if v_ego >= 0.8.
    buf.clear()
    buf.push(torch.zeros((1, 24, 4, 4), dtype=torch.float32), torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
    s_st, k_st, b_st = buf.select_keyframe(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32), v_ego=5.0)
    assert s_st is None and k_st == -1 and b_st == 0.0

    # Restore moving buffer for speed-bypass checks.
    buf.clear()
    for i in range(4):
        buf.push(torch.full((1, 24, 8, 8), float(i), dtype=torch.float32), torch.tensor([0.0, 0.0, float(i) * 0.5], dtype=torch.float32), sim_t=i * 0.1, v_ego=5.0)

    # Stopped / near-stopped bypass: v_ego < 0.8 m/s (plus NaN, inf, bool, negative).
    for bad_v in (0.0, 0.5, 0.799, -2.0, float("nan"), float("inf"), True):
        s_b, k_b, bm_b = buf.select_keyframe(
            torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32),
            v_ego=bad_v,  # type: ignore[arg-type]
        )
        assert s_b is None and k_b == -1 and bm_b == 0.0, f"expected bypass for v_ego={bad_v!r}"

    # At exactly v_ego == 0.8 m/s, stereo runs (not bypassed).
    s_ok, k_ok, bm_ok = buf.select_keyframe(torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32), v_ego=0.8)
    assert s_ok is not None and k_ok == 4 and bm_ok > 0.0

    # Non-FP32 push rejected.
    try:
        buf.push(torch.zeros(1, 24, 8, 8, dtype=torch.float16), torch.zeros(3, dtype=torch.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for float16 descriptor push")


def test_adaptive_temporal_stereo_head_params_forward_bypass_and_grad() -> None:
    from python.train.geoflow_heads import AdaptiveTemporalStereoHead, TemporalStereoOutput

    head = AdaptiveTemporalStereoHead(fpn_ch=96, desc_ch=24, n_planes=32)
    n_params = sum(p.numel() for p in head.parameters())
    assert 15_000 <= n_params <= 30_000, f"expected ~0.021M params, got {n_params}"

    torch.manual_seed(1)
    b, h8, w8 = 2, 16, 20
    p3 = torch.randn(b, 96, h8, w8, dtype=torch.float32, requires_grad=True)
    d_ref = F.normalize(torch.randn(b, 24, h8, w8, dtype=torch.float32), dim=1)
    grids = torch.zeros(b, 32, h8, w8, 2, dtype=torch.float32)

    out = head(p3, d_ref, grids)
    assert isinstance(out, TemporalStereoOutput)
    assert out.d_curr.shape == (b, 24, h8, w8)
    assert out.depth_logits.shape == (b, 32, h8, w8)
    assert out.z_cv.shape == (b, 1, h8, w8)
    assert out.conf_cv.shape == (b, 1, h8, w8)
    assert out.cv_inconsistency.shape == (b, 1, h8, w8)
    assert out.bypassed is False
    assert out.z_cv.dtype == torch.float32
    assert torch.isfinite(out.z_cv).all()
    assert float(out.z_cv.detach().min()) >= 2.5 - 1e-3 and float(out.z_cv.detach().max()) <= 120.0 + 1e-3
    assert float(out.conf_cv.detach().min()) >= 0.0 and float(out.conf_cv.detach().max()) <= 1.0
    # L2-normalized descriptors.
    norms = out.d_curr.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Backward gradient flow.
    loss = out.z_cv.mean() + out.conf_cv.mean() + out.cv_inconsistency.mean()
    loss.backward()
    assert p3.grad is not None and torch.isfinite(p3.grad).all()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in head.parameters())

    # Stopped-ego bypass still computes d_curr (for Module C cross-traffic), skips cost volume.
    z_mono_s8 = torch.full((b, 1, h8, w8), 18.0, dtype=torch.float32)
    byp = head.bypass(p3.detach(), z_mono_s8=z_mono_s8)
    assert byp.bypassed is True
    assert byp.d_curr.shape == (b, 24, h8, w8)
    assert torch.allclose(byp.z_cv, z_mono_s8)
    assert float(byp.conf_cv.abs().max()) == 0.0
    assert float(byp.cv_inconsistency.abs().max()) == 0.0


def test_dynamic_masked_depth_fusion_mechanism_gates() -> None:
    from python.train.geoflow_heads import DepthFusionOutput, DynamicMaskedDepthFusion

    fusion = DynamicMaskedDepthFusion(fpn_ch=96)
    n_params = sum(p.numel() for p in fusion.parameters())
    assert 2_000 <= n_params <= 8_000, f"expected ~0.004M params, got {n_params}"

    # Mechanism-only verification of PR 3 gate properties on synthetic far-range (50-100m)
    # static scene + moving-car blowup:
    # Zero residual head init so we test the exact dynamic-mask fusion equation without random drift.
    with torch.no_grad():
        fusion.fuse[-1].weight.zero_()
        # delta_z = 0.0, gate_logit = +2.0 -> sigmoid(+2.0) ~= 0.8808
        fusion.fuse[-1].bias.copy_(torch.tensor([0.0, 2.0], dtype=torch.float32))

    b, h4, w4 = 1, 32, 48
    p2 = torch.zeros(b, 96, h4, w4, dtype=torch.float32)
    # Ground-truth far-range depths in [50, 100] m.
    z_gt = torch.linspace(50.0, 100.0, w4, dtype=torch.float32).view(1, 1, 1, w4).expand(b, 1, h4, w4).clone()
    # Single-frame monocular prior has 20% far-range AbsRel error.
    z_mono = z_gt * 1.20
    # Temporal stereo has 2% AbsRel on static pixels, but blows up by +80 m on moving-car region!
    z_cv = z_gt * 1.02
    p_dyn = torch.zeros(b, 1, h4, w4, dtype=torch.float32)
    car_slice = (slice(None), slice(None), slice(8, 20), slice(16, 30))
    p_dyn[car_slice] = 1.0
    z_cv[car_slice] = z_gt[car_slice] + 80.0

    conf_cv = torch.ones(b, 1, h4, w4, dtype=torch.float32)
    foe_r = torch.ones(b, 1, h4, w4, dtype=torch.float32)

    with torch.no_grad():
        out = fusion(p2, z_mono, z_cv, conf_cv, p_dyn, foe_r)
    assert isinstance(out, DepthFusionOutput)
    assert out.z_final.shape == (b, 1, h4, w4)
    assert out.alpha.shape == (b, 1, h4, w4)

    # Moving-car pixels: alpha == 0 identically -> zero Z_cv blowup leakage!
    assert float(out.alpha[car_slice].abs().max()) == 0.0
    mono_car_rmse = float(torch.sqrt(((z_mono[car_slice] - z_gt[car_slice]) ** 2).mean()))
    fused_car_rmse = float(torch.sqrt(((out.z_final[car_slice] - z_gt[car_slice]) ** 2).mean()))
    assert abs(fused_car_rmse - mono_car_rmse) / max(mono_car_rmse, 1e-6) <= 0.05

    # Far-range (50-100m) static pixels: AbsRel reduced by >= 25% vs single-frame mono!
    static_mask = p_dyn == 0.0
    mono_absrel = float(((z_mono[static_mask] - z_gt[static_mask]).abs() / z_gt[static_mask]).mean())
    fused_absrel = float(((out.z_final[static_mask] - z_gt[static_mask]).abs() / z_gt[static_mask]).mean())
    rel_reduction = (mono_absrel - fused_absrel) / mono_absrel
    assert rel_reduction >= 0.25, f"expected >=25% AbsRel reduction, got {rel_reduction:.3f}"

    # NaN / inf in p_dyn must conservatively mask out Z_cv (treat as dynamic=1.0).
    p_dyn_bad = p_dyn.clone()
    p_dyn_bad[0, 0, 0, 0] = float("nan")
    p_dyn_bad[0, 0, 0, 1] = float("inf")
    z_cv_bad = z_cv.clone()
    z_cv_bad[0, 0, 0, 0] = 999.0
    z_cv_bad[0, 0, 0, 1] = 999.0
    with torch.no_grad():
        out_bad = fusion(p2, z_mono, z_cv_bad, conf_cv, p_dyn_bad, foe_r)
    assert float(out_bad.alpha[0, 0, 0, 0]) == 0.0
    assert float(out_bad.alpha[0, 0, 0, 1]) == 0.0
    assert abs(float(out_bad.z_final[0, 0, 0, 0]) - float(z_mono[0, 0, 0, 0])) < 1e-4

    # Inside FOE cone (foe_r == 0): alpha must be 0 -> falls back cleanly to Z_mono.
    foe_zero = torch.zeros_like(foe_r)
    with torch.no_grad():
        out_foe = fusion(p2, z_mono, z_cv, conf_cv, torch.zeros_like(p_dyn), foe_zero)
    assert float(out_foe.alpha.abs().max()) == 0.0
    assert torch.allclose(out_foe.z_final, z_mono, atol=1e-4)

    # Positive depth clamp z_min.
    with torch.no_grad():
        out_clamp = fusion(p2, torch.full_like(z_mono, -5.0), torch.full_like(z_cv, -5.0), conf_cv, torch.zeros_like(p_dyn), foe_r, z_min=0.25)
    assert float(out_clamp.z_final.min()) >= 0.25 - 1e-6

    # Gradient flow check.
    p2_g = torch.randn(b, 96, 8, 8, dtype=torch.float32, requires_grad=True)
    g_out = fusion(
        p2_g,
        torch.full((b, 1, 8, 8), 20.0, dtype=torch.float32),
        torch.full((b, 1, 8, 8), 21.0, dtype=torch.float32),
        torch.ones((b, 1, 8, 8), dtype=torch.float32),
        torch.zeros((b, 1, 8, 8), dtype=torch.float32),
        torch.ones((b, 1, 8, 8), dtype=torch.float32),
    )
    g_out.z_final.mean().backward()
    assert p2_g.grad is not None and torch.isfinite(p2_g.grad).all()


def test_temporal_stereo_fusion_loss_masks_dynamic_cars() -> None:
    from python.train.geoflow_heads import temporal_stereo_fusion_loss

    z_cv = torch.full((1, 1, 8, 8), 20.0, dtype=torch.float32, requires_grad=True)
    z_final = torch.full((1, 1, 8, 8), 22.0, dtype=torch.float32, requires_grad=True)
    z_gt = torch.full((1, 1, 8, 8), 25.0, dtype=torch.float32)
    dyn_gt = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    dyn_gt[:, :, 2:6, 2:6] = 1.0  # moving car

    loss = temporal_stereo_fusion_loss(z_cv, z_final, z_gt, dyn_gt)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert z_cv.grad is not None and z_final.grad is not None
    # Moving-car pixels must receive ZERO gradient on z_cv (static-only stereo supervision).
    assert float(z_cv.grad[:, :, 2:6, 2:6].abs().max()) == 0.0
    # Static pixels receive non-zero gradient on z_cv, and moving-car pixels receive gradient on z_final.
    assert float(z_cv.grad[:, :, 0:2, 0:2].abs().sum()) > 0.0
    assert float(z_final.grad[:, :, 2:6, 2:6].abs().sum()) > 0.0


def test_geoflow_pr3_vram_and_coresident_tick_budget() -> None:
    from python.train.geoflow_heads import GVDGeoFlowFP32, estimate_geoflow_pr3_profile

    model = GVDGeoFlowFP32(fpn_ch=96)
    total_params = sum(p.numel() for p in model.parameters())
    assert 220_000 <= total_params <= 275_000, f"expected ~0.245M params, got {total_params}"

    prof = estimate_geoflow_pr3_profile(model)
    c5 = prof["tier_c_10hz_front5"]
    d3 = prof["tier_d_20hz_front3_768p"]
    d3_640 = prof["tier_d_20hz_front3_640p"]

    assert c5["total_live_vram_gb"] <= 1.45, f"Tier C Front-5 VRAM {c5['total_live_vram_gb']} > 1.45 GB"
    assert c5["pascal_cores_ms"] <= 13.5, f"Tier C Front-5 co-res {c5['pascal_cores_ms']} > 13.5 ms"
    assert d3["total_live_vram_gb"] <= 1.45, f"Tier D Front-3 768p VRAM {d3['total_live_vram_gb']} > 1.45 GB"
    assert d3["pascal_cores_ms"] <= 7.5, f"Tier D Front-3 768p co-res {d3['pascal_cores_ms']} > 7.5 ms"
    assert d3_640["total_live_vram_gb"] <= 1.45
    assert d3_640["pascal_cores_ms"] <= 7.5
    assert prof["within_pr3_gates"] is True


def test_runtime_models_geoflow_tiers_and_bypass() -> None:
    from python.runtime.models import (
        GEOFLOW_BYPASS_SPEED_MPS,
        GeoFlowRuntime,
        ModelRuntime,
        choices_for,
        geoflow_choices,
        geoflow_tier_spec,
        should_bypass_temporal_stereo,
    )

    assert abs(GEOFLOW_BYPASS_SPEED_MPS - 0.8) < 1e-9

    d_spec = geoflow_tier_spec("tier-d-front3-20hz")
    assert d_spec.tier == "D"
    assert d_spec.hz == 20.0
    assert d_spec.cameras == ("main", "narrow", "wide")
    assert d_spec.ring_slots == 4
    assert abs(d_spec.bypass_speed_mps - 0.8) < 1e-9
    assert d_spec.co_res_budget_ms <= 7.5
    assert d_spec.vram_budget_gb <= 1.45

    c_spec = geoflow_tier_spec("tier-c-front5-10hz")
    assert c_spec.tier == "C"
    assert c_spec.hz == 10.0
    assert c_spec.cameras == ("main", "narrow", "wide", "pillarL", "pillarR")
    assert c_spec.ring_slots == 4
    assert c_spec.co_res_budget_ms <= 13.5
    assert c_spec.vram_budget_gb <= 1.45

    # Aliases work and unknown raises ValueError.
    assert geoflow_tier_spec("tier_d").id == d_spec.id
    assert geoflow_tier_spec("tier_c").id == c_spec.id
    assert geoflow_tier_spec("off").tier == "off"
    try:
        geoflow_tier_spec("unknown-tier")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown tier")

    # Bypass boundary at 0.8 m/s.
    for v in (None, -1.0, 0.0, 0.799, float("nan"), float("inf"), True):
        assert should_bypass_temporal_stereo(v) is True, f"expected bypass for {v!r}"  # type: ignore[arg-type]
    for v in (0.8, 0.801, 5.0, 30.0):
        assert should_bypass_temporal_stereo(v) is False, f"expected active for {v!r}"

    # GeoFlowRuntime tick planning: stopped ego bypasses stereo while keeping sceneflow active.
    rt_d = GeoFlowRuntime(tier_id="tier-d-front3-20hz")
    tick_stop = rt_d.plan_tick(v_ego_mps=0.4)
    assert tick_stop["enabled"] is True
    assert tick_stop["tier"] == "D"
    assert tick_stop["hz"] == 20.0
    assert tick_stop["cameras"] == ("main", "narrow", "wide")
    assert tick_stop["stereo_bypassed"] is True
    assert tick_stop["sceneflow_active"] is True

    tick_go = rt_d.plan_tick(v_ego_mps=12.0, available_cameras=("main", "wide"))
    assert tick_go["stereo_bypassed"] is False
    assert tick_go["cameras"] == ("main", "wide")

    rt_off = GeoFlowRuntime(tier_id="off")
    tick_off = rt_off.plan_tick(v_ego_mps=12.0)
    assert tick_off["enabled"] is False
    assert tick_off["stereo_bypassed"] is True
    assert tick_off["sceneflow_active"] is False

    # Catalog integration & opt-in default on ModelRuntime.
    ids = [c.id for c in geoflow_choices()]
    assert "off" in ids and "tier-d-front3-20hz" in ids and "tier-c-front5-10hz" in ids
    assert [c.id for c in choices_for("geoflow")] == ids
    mr = ModelRuntime()
    assert mr.geoflow_id == "off"


def main() -> None:
    tests = [
        test_inverse_depth_planes_and_canonical_scaling,
        test_plane_sweep_grids_and_cost_volume_exact_triangulation,
        test_foe_radius_map_singularity_gating,
        test_descriptor_ring_buffer_4slot_adaptive_selection_and_bypass,
        test_adaptive_temporal_stereo_head_params_forward_bypass_and_grad,
        test_dynamic_masked_depth_fusion_mechanism_gates,
        test_temporal_stereo_fusion_loss_masks_dynamic_cars,
        test_geoflow_pr3_vram_and_coresident_tick_budget,
        test_runtime_models_geoflow_tiers_and_bypass,
    ]
    for fn in tests:
        fn()
    print(f"test_p6_adaptive_temporal_stereo: OK ({len(tests)} tests)")


if __name__ == "__main__":
    main()
