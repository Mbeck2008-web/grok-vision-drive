#!/usr/bin/env python3
# gvd-ci: requires torch
"""Fail-first tests for Breakthrough P6 PR 2: SharedFPNSceneFlowHead,
offline traffic[*] OBB supervision loader, scene-flow losses, and FP32 VRAM budget.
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


def test_shared_fpn_sceneflow_head_params_shapes_and_fp32() -> None:
    from python.train.geoflow_heads import SceneFlowOutput, SharedFPNSceneFlowHead

    head = SharedFPNSceneFlowHead(fpn_ch=96, desc_ch=24)
    n_params = sum(p.numel() for p in head.parameters())
    assert 50_000 <= n_params <= 75_000, f"expected ~0.061M params, got {n_params}"

    torch.manual_seed(0)
    b, h8, w8 = 2, 24, 32
    d_curr = torch.randn(b, 24, h8, w8, dtype=torch.float32)
    d_prev = torch.randn(b, 24, h8, w8, dtype=torch.float32)
    p3 = torch.randn(b, 96, h8, w8, dtype=torch.float32)
    p2 = torch.randn(b, 96, h8 * 2, w8 * 2, dtype=torch.float32)
    f_ego = torch.randn(b, 2, h8, w8, dtype=torch.float32)
    cv_incons = torch.rand(b, 1, h8, w8, dtype=torch.float32)

    out = head(d_curr, d_prev, p3, p2, f_ego, cv_incons)
    assert isinstance(out, SceneFlowOutput)
    assert out.f_obs.shape == (b, 2, h8 * 2, w8 * 2)
    assert out.f_dyn.shape == (b, 2, h8 * 2, w8 * 2)
    assert out.p_dyn_logit.shape == (b, 1, h8 * 2, w8 * 2)
    assert out.p_dyn.shape == (b, 1, h8 * 2, w8 * 2)
    assert out.vel_3d.shape == (b, 3, h8 * 2, w8 * 2)
    assert out.raw.shape == (b, 8, h8 * 2, w8 * 2)
    assert out.p_dyn.dtype == torch.float32
    assert torch.isfinite(out.raw).all()
    assert float(out.p_dyn.detach().min()) >= 0.0 and float(out.p_dyn.detach().max()) <= 1.0

    # Non-FP32 must be rejected on every input (Pascal SM 6.1 FP32-only).
    for bad_dtype in (torch.float16, torch.float64):
        try:
            head(d_curr.to(bad_dtype), d_prev, p3, p2, f_ego, cv_incons)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for d_curr {bad_dtype}")
        try:
            head(d_curr, d_prev, p3, p2, f_ego.to(bad_dtype), cv_incons)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for f_ego {bad_dtype}")

    # Wrong channel counts must be rejected.
    try:
        head(d_curr, d_prev, p3, p2, torch.zeros(b, 3, h8, w8), cv_incons)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for f_ego with 3 channels")


def test_sceneflow_losses_and_backward() -> None:
    from python.train.geoflow_heads import (
        SharedFPNSceneFlowHead,
        focal_dice_dyn_loss,
        mixture_laplace_vel_loss,
    )

    torch.manual_seed(1)
    head = SharedFPNSceneFlowHead(fpn_ch=96, desc_ch=24)
    b, h8, w8 = 1, 16, 20
    d_curr = torch.randn(b, 24, h8, w8)
    d_prev = torch.randn(b, 24, h8, w8)
    p3 = torch.randn(b, 96, h8, w8)
    p2 = torch.randn(b, 96, h8 * 2, w8 * 2)
    f_ego = torch.zeros(b, 2, h8, w8)
    cv_incons = torch.zeros(b, 1, h8, w8)

    out = head(d_curr, d_prev, p3, p2, f_ego, cv_incons)
    dyn_gt = torch.zeros(b, 1, h8 * 2, w8 * 2)
    dyn_gt[:, :, 8:16, 10:20] = 1.0
    vel_gt = torch.zeros(b, 3, h8 * 2, w8 * 2)
    vel_gt[:, 1, 8:16, 10:20] = -8.0
    valid = torch.ones(b, 1, h8 * 2, w8 * 2, dtype=torch.bool)

    l_dyn = focal_dice_dyn_loss(out.p_dyn_logit, dyn_gt, valid_mask=valid)
    l_vel = mixture_laplace_vel_loss(out.vel_3d, vel_gt, dyn_gt, valid_mask=valid)
    assert torch.isfinite(l_dyn) and float(l_dyn.detach()) > 0.0
    assert torch.isfinite(l_vel) and float(l_vel.detach()) > 0.0

    # Good prediction must beat bad prediction.
    good_logit = torch.where(dyn_gt > 0.5, torch.full_like(dyn_gt, 4.0), torch.full_like(dyn_gt, -4.0))
    bad_logit = -good_logit
    good_dyn_loss = float(focal_dice_dyn_loss(good_logit, dyn_gt, valid))
    bad_dyn_loss = float(focal_dice_dyn_loss(bad_logit, dyn_gt, valid))
    assert good_dyn_loss < 0.25, f"expected low focal+dice loss on good logits, got {good_dyn_loss}"
    assert good_dyn_loss < bad_dyn_loss
    assert float(mixture_laplace_vel_loss(vel_gt, vel_gt, dyn_gt, valid)) < float(
        mixture_laplace_vel_loss(vel_gt + 5.0, vel_gt, dyn_gt, valid)
    )

    (l_dyn + l_vel).backward()
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_traffic_obb_supervision_loader() -> None:
    from python.train.geoflow_heads import build_traffic_sceneflow_supervision

    h, w = 120, 160
    fx = fy = 200.0
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera mounted at (0, 1.0, 1.2) looking straight along +Y ego (identity yaw/pitch).
    cam = {
        "K": K,
        "pos_m": np.array([0.0, 1.0, 1.2], dtype=np.float64),
        "R_cam_from_ego": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    }
    row = {
        "ego": {
            "pos": [0.0, 0.0, 0.0],
            "dir": [0.0, 1.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "vel": [0.0, 15.0, 0.0],
        },
        "traffic": [
            {
                "id": 101,
                "pos": [0.0, 21.0, 1.2],  # 20 m ahead of camera
                "vel": [0.0, 5.0, 0.0],   # moving at 5 m/s -> rel ego vel = (0, -10, 0)
                "dir": [0.0, 1.0, 0.0],
                "length_m": 4.5,
                "width_m": 2.0,
                "height_m": 1.6,
            },
            {
                "id": 102,
                "pos": [8.0, 21.0, 1.2],  # parked to the right
                "vel": [0.0, 0.0, 0.0],   # ||v_world|| == 0 <= 0.5 -> static!
                "dir": [0.0, 1.0, 0.0],
                "length_m": 4.5,
                "width_m": 2.0,
                "height_m": 1.6,
            },
        ],
    }
    depth = np.full((h, w), 60.0, dtype=np.float32)
    # Paint car 101 around image center (20 m) and car 102 to the right (20 m)
    depth[50:72, 68:92] = 20.0
    depth[50:72, 130:155] = 20.0

    sup = build_traffic_sceneflow_supervision(row, cam, depth, out_hw=(30, 40))
    assert sup["dyn_mask"].shape == (30, 40)
    assert sup["vel_3d_gt"].shape == (3, 30, 40)
    assert sup["valid_mask"].shape == (30, 40)
    assert sup["dyn_mask"].sum() > 0
    # Moving car 101 is dynamic, parked car 102 is NOT dynamic
    moving_objs = [o for o in sup["objects"] if o["is_moving"]]
    assert len(moving_objs) == 1 and moving_objs[0]["id"] == 101
    assert math.isclose(moving_objs[0]["closing_mps"], 10.0, rel_tol=1e-2)
    # Check vel_3d_gt inside dynamic pixels is (0, -10, 0) in ego frame
    dm = sup["dyn_mask"] > 0.5
    v_dyn = sup["vel_3d_gt"][:, dm]
    assert np.allclose(v_dyn[0], 0.0, atol=1e-3)
    assert np.allclose(v_dyn[1], -10.0, atol=1e-3)
    assert np.allclose(v_dyn[2], 0.0, atol=1e-3)
    # Static background must have (0, 0, 0) velocity
    assert np.allclose(sup["vel_3d_gt"][:, ~dm], 0.0, atol=1e-6)

    # Sky-only sem (0 and 21, like clip015) must NOT wipe out OBB supervision.
    sem_sky_only = np.zeros((h, w), dtype=np.uint8)
    sem_sky_only[:20, :] = 21  # SKY=21 only, no vehicle sem IDs
    sup_sky = build_traffic_sceneflow_supervision(row, cam, depth, sem=sem_sky_only, out_hw=(h, w))
    sup_full = build_traffic_sceneflow_supervision(row, cam, depth, out_hw=(h, w))
    assert int(sup_sky["dyn_mask"].sum()) == int(sup_full["dyn_mask"].sum())

    # Sem intersection: when sem has vehicle IDs only on half the box, dyn_mask shrinks.
    sem = np.zeros((h, w), dtype=np.uint8)
    sem[55:65, 74:84] = 5  # CAR=5
    sup_sem = build_traffic_sceneflow_supervision(row, cam, depth, sem=sem, out_hw=(h, w))
    assert 0 < int(sup_sem["dyn_mask"].sum()) < int(sup_full["dyn_mask"].sum())


def test_geoflow_pr2_vram_budget() -> None:
    from python.train.geoflow_heads import SharedFPNSceneFlowHead, estimate_geoflow_pr2_vram_mb

    head = SharedFPNSceneFlowHead(fpn_ch=96, desc_ch=24)
    report = estimate_geoflow_pr2_vram_mb(head, batch_size=2, p3_hw=(90, 120))
    assert report["sceneflow_params"] == sum(p.numel() for p in head.parameters())
    assert report["within_budget"] is True
    assert report["added_vram_gb"] <= 0.25
    assert report["live_total_vram_gb"] <= 4.0


def _run_all() -> int:
    tests = [
        test_shared_fpn_sceneflow_head_params_shapes_and_fp32,
        test_sceneflow_losses_and_backward,
        test_traffic_obb_supervision_loader,
        test_geoflow_pr2_vram_budget,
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
