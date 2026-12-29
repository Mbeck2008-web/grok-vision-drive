#!/usr/bin/env python3
"""B36 PR1: LaneDrivableHead on SceneNet.SharedStem (scaffold behind opt-in flag).

Spec-derived checks:
  test_head_architecture_and_budget    11,811 params (~46.1 KB FP32) on SharedStem (32,64,128,128), (B,3,48,64) out, all FPN layers get grad
  test_loss_learns_masks_and_kendall   BCE+Dice+0.5*WeightedBCE(pos_weight=6) drops loss; zero-mask -> 0; Kendall clamps [-4,4]
  test_scenenet_multitask_wiring       ONE SharedStem shared with depth_hires; _prediction_at copies logits; scene_loss backprops to stem
  test_default_off_byte_identical      Flag OFF: SceneNet state_dict/arch/outputs & runtime LaneResult byte-identical to main/Hough
  test_checkpoint_compatibility        Old ckpts load unchanged; strict load into head-on net raises; warm-start & round-trip work
  test_runtime_flag_and_fallback       GVD_LANE_DRIVABLE_HEAD default OFF; ON falls back safely to Hough on missing/invalid/low-conf
  test_pinhole_decoder_contract        48x64 probs -> untouched LaneResult(conf, lanes_bev, curvature), finite values, empty -> conf=0
  test_eval_harness_strict_json        Drivable IoU + lateral error on synthetic fixtures; strict JSON (allow_nan=False); empty -> null
  test_chase_cam_filter                Rejects chase-cam metadata dirs (clip_000 style) and passes dashcam layout
  test_non_scratch_backbone_refused    lane_drivable with non-scratch backbone is refused (ONE shared encoder rule)

Pure stdlib-runnable; skips torch/numpy/cv2 checks cleanly when those packages are absent.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _skip(name: str, reason: str) -> None:
    try:
        from gvd_test_env import skip_check
        skip_check(name, reason)
    except Exception:
        print(f"SKIP {name}: {reason}", flush=True)


def _need_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


def _need_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _need_torch():
    try:
        import torch
        torch.set_num_threads(1)
        return torch
    except ImportError:
        return None


def test_head_architecture_and_budget() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_head_architecture_and_budget", "torch not installed")
        return
    from python.train.lane_drivable import (
        DECODER_WIDTH,
        LANE_DRIV_H,
        LANE_DRIV_W,
        OUT_CHANNELS,
        build_lane_drivable_head,
    )

    head = build_lane_drivable_head((32, 64, 128, 128), width=DECODER_WIDTH, out_ch=OUT_CHANNELS)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 11811, f"expected 11811 params (~46.1 KB FP32), got {n_params}"
    assert n_params * 4 < 50 * 1024, f"head FP32 size {n_params * 4} exceeds 50 KB budget"

    pyr = [
        torch.randn(2, 32, 24, 32, requires_grad=True),
        torch.randn(2, 64, 12, 16, requires_grad=True),
        torch.randn(2, 128, 6, 8, requires_grad=True),
        torch.randn(2, 128, 3, 4, requires_grad=True),
    ]
    out = head(pyr)
    assert tuple(out.shape) == (2, OUT_CHANNELS, LANE_DRIV_H, LANE_DRIV_W), f"bad shape {tuple(out.shape)}"
    assert bool(torch.isfinite(out).all()), "non-finite head output"
    out.pow(2).mean().backward()
    for idx in (1, 2, 3):
        assert pyr[idx].grad is not None and float(pyr[idx].grad.abs().sum()) > 0.0, f"no grad on c{idx + 1}"
    for name, p in head.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


def test_loss_learns_masks_and_kendall() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_learns_masks_and_kendall", "torch not installed")
        return
    from python.train.lane_drivable import (
        KENDALL_LOG_VAR_MAX,
        KENDALL_LOG_VAR_MIN,
        LANE_DRIV_H,
        LANE_DRIV_W,
        KendallMultiTaskLoss,
        build_lane_drivable_head,
        lane_drivable_loss,
    )

    torch.manual_seed(7)
    head = build_lane_drivable_head((32, 64, 128, 128))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    pyr = [
        torch.randn(2, 32, 24, 32),
        torch.randn(2, 64, 12, 16),
        torch.randn(2, 128, 6, 8),
        torch.randn(2, 128, 3, 4),
    ]
    driv = torch.zeros(2, LANE_DRIV_H, LANE_DRIV_W)
    driv[:, 24:, 16:48] = 1.0
    left = torch.zeros(2, LANE_DRIV_H, LANE_DRIV_W)
    left[:, 24:, 16:18] = 1.0
    right = torch.zeros(2, LANE_DRIV_H, LANE_DRIV_W)
    right[:, 24:, 46:48] = 1.0
    valid = torch.ones(2, LANE_DRIV_H, LANE_DRIV_W)
    target = {
        "lane_drivable": driv,
        "lane_drivable_valid": valid,
        "lane_left": left,
        "lane_right": right,
        "lane_boundary_valid": valid,
    }

    losses = []
    for _ in range(8):
        opt.zero_grad()
        logits = head(pyr)
        parts = lane_drivable_loss(logits, target)
        loss = parts["total"]
        assert bool(torch.isfinite(loss)), "non-finite lane_drivable_loss"
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Zero valid mask -> exact 0.0 loss with finite grad
    zero_target = {
        "lane_drivable": driv,
        "lane_drivable_valid": torch.zeros_like(valid),
        "lane_left": left,
        "lane_right": right,
        "lane_boundary_valid": torch.zeros_like(valid),
    }
    logits = head(pyr)
    z_parts = lane_drivable_loss(logits, zero_target)
    assert float(z_parts["total"].detach()) == 0.0, f"expected 0.0 on empty mask, got {z_parts['total']}"

    # Bad shape raises ValueError
    bad_target = dict(target, lane_drivable=torch.zeros(2, 12, 16))
    try:
        lane_drivable_loss(logits, bad_target)
        raise AssertionError("expected ValueError on shape mismatch")
    except ValueError:
        pass

    # Kendall uncertainty weighter clamps log_var to [-4, 4]
    mt = KendallMultiTaskLoss()
    with torch.no_grad():
        mt.log_var_lane.fill_(99.0)
        mt.log_var_depth.fill_(-99.0)
    l_lane = torch.tensor(1.0)
    l_depth = torch.tensor(2.0)
    comb = mt(l_lane, l_depth)
    expected = (
        0.5 * math.exp(-KENDALL_LOG_VAR_MAX) * 1.0 + 0.5 * KENDALL_LOG_VAR_MAX
        + 0.5 * math.exp(-KENDALL_LOG_VAR_MIN) * 2.0 + 0.5 * KENDALL_LOG_VAR_MIN
    )
    assert abs(float(comb.detach()) - expected) < 1e-4, f"Kendall clamp mismatch: {float(comb)} vs {expected}"
    comb_lane_only = mt(l_lane, None)
    expected_lane_only = 0.5 * math.exp(-KENDALL_LOG_VAR_MAX) * 1.0 + 0.5 * KENDALL_LOG_VAR_MAX
    assert abs(float(comb_lane_only.detach()) - expected_lane_only) < 1e-4


def test_scenenet_multitask_wiring() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_scenenet_multitask_wiring", "torch not installed")
        return
    from python.train.lane_drivable import LANE_DRIV_H, LANE_DRIV_W, OUT_CHANNELS
    from python.train.scene_net import (
        SceneNet,
        _prediction_at as sn_prediction_at,
        scene_loss,
    )
    from python.train.train_scene import _loss_terms, _prediction_at as ts_prediction_at

    torch.manual_seed(11)
    net = SceneNet(cams=("main",), scale=0.5, aux_sensors=True, depth_hires=True, lane_drivable=True)
    # ONE shared encoder: only net.stem exists, no duplicate stem inside lane_drivable_head
    assert hasattr(net, "stem") and hasattr(net, "lane_drivable_head") and hasattr(net, "depth_hires_head")
    head_mods = [type(m).__name__ for m in net.lane_drivable_head.modules()]
    assert "SharedStem" not in head_mods, "lane_drivable_head must not embed a standalone encoder"
    assert "lane_drivable" in _loss_terms(net)

    img = torch.randn(2, 3, net.canvas_h, net.canvas_w)
    state = net.initial_state(batch=2)
    pred, _ = net.forward_batch(img, torch.full((2,), 0.05), state)
    assert pred.lane_drivable_logits is not None
    assert tuple(pred.lane_drivable_logits.shape) == (2, OUT_CHANNELS, LANE_DRIV_H, LANE_DRIV_W)
    assert pred.aux_depth is not None and tuple(pred.aux_depth.shape) == (2, 1, 48, 64)

    # Both _prediction_at copies preserve lane_drivable_logits
    p0_sn = sn_prediction_at(pred, 0)
    p0_ts = ts_prediction_at(pred, 0)
    assert p0_sn.lane_drivable_logits is not None
    assert p0_ts.lane_drivable_logits is not None
    assert torch.equal(p0_sn.lane_drivable_logits, pred.lane_drivable_logits[0])
    assert torch.equal(p0_ts.lane_drivable_logits, pred.lane_drivable_logits[0])

    # scene_loss backprops through lane_drivable_head AND SharedStem
    from python.train.scene_net import labels_from_tech
    base_lbl = labels_from_tech({})
    target = {k: torch.as_tensor(v) for k, v in base_lbl.items()}
    target["lane_drivable"] = torch.ones(LANE_DRIV_H, LANE_DRIV_W)
    target["lane_drivable_valid"] = torch.ones(LANE_DRIV_H, LANE_DRIV_W)
    target["lane_left"] = torch.zeros(LANE_DRIV_H, LANE_DRIV_W)
    target["lane_right"] = torch.zeros(LANE_DRIV_H, LANE_DRIV_W)
    target["lane_boundary_valid"] = torch.ones(LANE_DRIV_H, LANE_DRIV_W)

    net.zero_grad()
    loss_dict = scene_loss(p0_sn, target, heads=("lane_drivable",))
    assert "lane_drivable" in loss_dict
    assert float(loss_dict["lane_drivable"].detach()) > 0.0
    loss_dict["total"].backward()
    stem_grad = sum(float(p.grad.abs().sum()) for p in net.stem.parameters() if p.grad is not None)
    head_grad = sum(float(p.grad.abs().sum()) for p in net.lane_drivable_head.parameters() if p.grad is not None)
    assert stem_grad > 0.0, "SharedStem received no gradient from lane_drivable_head"
    assert head_grad > 0.0, "lane_drivable_head received no gradient"


def test_default_off_byte_identical() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_default_off_byte_identical", "numpy/cv2 not installed")
        return
    from python.perception.lane_drivable_runtime import (
        LANE_DRIVABLE_ENV,
        LaneDrivableRuntime,
        lane_drivable_head_enabled,
    )
    from python.perception.lanes import estimate_lanes
    from python.train.cam_strip import parse_heads

    # Default parse_heads does not turn on lane_drivable
    assert "lane_drivable" not in parse_heads("")
    assert "lane_drivable" in parse_heads("lane_gt,lane_drivable")

    # Default runtime flag is OFF
    assert lane_drivable_head_enabled(None, env={}) is False
    assert lane_drivable_head_enabled(None, env={LANE_DRIVABLE_ENV: "0"}) is False
    assert lane_drivable_head_enabled(None, env={LANE_DRIVABLE_ENV: "1"}) is True
    assert lane_drivable_head_enabled(False, env={LANE_DRIVABLE_ENV: "1"}) is False

    # Flag OFF -> byte-identical LaneResult to Hough estimate_lanes
    bgr = np.zeros((192, 256, 3), dtype=np.uint8)
    bgr[100:, :] = 60
    bgr[110:185, 80:86] = 240
    bgr[110:185, 170:176] = 240
    expected = estimate_lanes(bgr)
    rt = LaneDrivableRuntime(enabled=False, hough=estimate_lanes)
    got, telem = rt.select(bgr)
    assert got == expected, f"flag-OFF output diverged from Hough: {got} vs {expected}"
    assert telem["source"] == "hough" and telem["reason"] == "flag_off"

    torch = _need_torch()
    if torch is not None:
        from python.train.scene_net import SceneNet

        torch.manual_seed(123)
        net_default = SceneNet(cams=("main",), scale=0.5)
        torch.manual_seed(123)
        net_explicit_off = SceneNet(cams=("main",), scale=0.5, lane_drivable=False)
        assert not hasattr(net_default, "lane_drivable_head")
        assert list(net_default.state_dict().keys()) == list(net_explicit_off.state_dict().keys())
        assert getattr(net_default, "pause_arch", None) == getattr(net_explicit_off, "pause_arch", None)
        net_default.eval()
        net_explicit_off.eval()
        img = torch.randn(1, 3, net_default.canvas_h, net_default.canvas_w)
        p1, _ = net_default(img, torch.tensor([0.05]), net_default.initial_state(batch=1))
        p2, _ = net_explicit_off(img, torch.tensor([0.05]), net_explicit_off.initial_state(batch=1))
        assert p1.lane_drivable_logits is None and p2.lane_drivable_logits is None
        assert torch.equal(p1.lanes, p2.lanes) and torch.equal(p1.lane_gt, p2.lane_gt)


def test_checkpoint_compatibility() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_checkpoint_compatibility", "torch not installed")
        return
    from python.train.epoch_ckpt import build_net, load_into_net
    from python.train.lane_drivable import load_stem_warm_start
    from python.train.scene_net import SceneNet

    torch.manual_seed(5)
    old_net = SceneNet(cams=("main",), scale=0.5)
    old_weights = {k: v.detach().cpu().numpy() for k, v in old_net.state_dict().items()}
    old_meta = {"cams": ["main"], "scale": 0.5, "backbone": "scratch", "arch": getattr(old_net, "pause_arch", None)}

    # 1. Old checkpoint rebuilds default net (no lane_drivable_head) and loads cleanly
    rebuilt_old = build_net(old_meta, old_weights)
    assert not bool(getattr(rebuilt_old, "lane_drivable", False))
    load_into_net(rebuilt_old, old_weights)

    # 2. Strict load of old checkpoint into lane_drivable=True net fails cleanly with KeyError
    new_net = SceneNet(cams=("main",), scale=0.5, lane_drivable=True)
    try:
        load_into_net(new_net, old_weights)
        raise AssertionError("expected KeyError on strict load of old ckpt into lane_drivable net")
    except KeyError:
        pass

    # 3. Warm-start helper copies stem + existing weights cleanly and reports skipped head keys
    report = load_stem_warm_start(new_net, old_weights)
    assert report["loaded"] == len(old_weights)
    assert len(report["missing_optional"]) > 0
    assert all(k.startswith("lane_drivable_head.") for k in report["missing_optional"])
    for k, v in old_net.stem.state_dict().items():
        assert torch.equal(new_net.stem.state_dict()[k], v)

    # 4. New checkpoint round-trips through build_net_from_meta + load_into_net
    new_weights = {k: v.detach().cpu().numpy() for k, v in new_net.state_dict().items()}
    new_meta = {
        "cams": ["main"],
        "scale": 0.5,
        "backbone": "scratch",
        "lane_drivable": True,
        "arch": getattr(new_net, "pause_arch", None),
    }
    rebuilt_new = build_net(new_meta, new_weights)
    assert bool(getattr(rebuilt_new, "lane_drivable", False))
    load_into_net(rebuilt_new, new_weights)


def test_runtime_flag_and_fallback() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_runtime_flag_and_fallback", "numpy/cv2 not installed")
        return
    from python.perception.lane_drivable_runtime import LaneDrivableRuntime
    from python.perception.lanes import LaneResult

    sentinel = LaneResult(conf=0.77, lanes_bev=[[{"x": -1.8, "y": 5.0}, {"x": -1.8, "y": 15.0}]], curvature=0.01)

    def fake_hough(_bgr):
        return sentinel

    # Flag ON with no model/predictor -> safe fallback to Hough
    rt = LaneDrivableRuntime(enabled=True, predictor=None, hough=fake_hough)
    res, telem = rt.select(np.zeros((192, 256, 3), dtype=np.uint8))
    assert res == sentinel
    assert telem["fallback"] is True and telem["source"] == "hough"

    # Flag ON with predictor returning good drivable map -> returns learned LaneResult
    def good_pred(_bgr):
        driv = np.zeros((48, 64), dtype=np.float32)
        driv[24:46, 20:44] = 0.92
        return {"drivable_prob": driv}

    rt_ok = LaneDrivableRuntime(enabled=True, predictor=good_pred, hough=fake_hough)
    res_ok, telem_ok = rt_ok.select(np.zeros((192, 256, 3), dtype=np.uint8))
    assert telem_ok["fallback"] is False and telem_ok["source"] == "lane_drivable_head"
    assert res_ok.conf > 0.5 and len(res_ok.lanes_bev) == 2

    # Flag ON with predictor raising -> safe fallback to Hough
    def broken_pred(_bgr):
        raise RuntimeError("boom")

    rt_err = LaneDrivableRuntime(enabled=True, predictor=broken_pred, hough=fake_hough)
    res_err, telem_err = rt_err.select(np.zeros((192, 256, 3), dtype=np.uint8))
    assert res_err == sentinel and telem_err["fallback"] is True


def test_pinhole_decoder_contract() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_pinhole_decoder_contract", "numpy/cv2 not installed")
        return
    from python.perception.lanes import LaneResult
    from python.train.lane_drivable import decode_lane_drivable_to_result

    # Empty probability map -> conf=0, no lanes
    empty = np.zeros((48, 64), dtype=np.float32)
    r_empty = decode_lane_drivable_to_result(empty)
    assert isinstance(r_empty, LaneResult)
    assert r_empty.conf == 0.0 and r_empty.lanes_bev == [] and r_empty.curvature == 0.0

    # Centered road corridor -> 2 finite polylines, positive conf, near-zero curvature
    road = np.zeros((48, 64), dtype=np.float32)
    road[22:46, 20:44] = 0.9
    r_road = decode_lane_drivable_to_result(road)
    assert isinstance(r_road, LaneResult)
    assert 0.5 <= r_road.conf <= 1.0
    assert len(r_road.lanes_bev) == 2
    assert math.isfinite(r_road.curvature)
    for poly in r_road.lanes_bev:
        assert len(poly) >= 4
        for pt in poly:
            assert math.isfinite(pt["x"]) and math.isfinite(pt["y"])

    # NaN in input -> fails closed to empty LaneResult
    bad = road.copy()
    bad[30, 32] = float("nan")
    r_nan = decode_lane_drivable_to_result(bad)
    assert r_nan.conf == 0.0 and r_nan.lanes_bev == [] and r_nan.curvature == 0.0


def test_eval_harness_strict_json() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_eval_harness_strict_json", "numpy/cv2 not installed")
        return
    from python.debug.eval_lane_drivable import evaluate_predictions, format_report_json

    gt = np.zeros((48, 64), dtype=np.float32)
    gt[24:46, 20:44] = 1.0
    pred_exact = gt.copy()
    pred_half = np.zeros((48, 64), dtype=np.float32)
    pred_half[24:46, 20:32] = 0.9

    report = evaluate_predictions(
        [
            {"driv_prob": pred_exact, "driv_gt": gt, "ref_center_x_m": 0.0},
            {"driv_prob": pred_half, "driv_gt": gt, "ref_center_x_m": 0.0},
        ]
    )
    assert report["n_frames"] == 2
    assert abs(report["drivable_iou_mean"] - 0.75) < 1e-4, f"unexpected IoU {report['drivable_iou_mean']}"
    assert report["lateral_error_mean_m"] is not None and math.isfinite(report["lateral_error_mean_m"])

    # Strict JSON: allow_nan=False must succeed
    raw = format_report_json(report)
    parsed = json.loads(raw)
    assert parsed["n_frames"] == 2

    # Empty sample list -> null metrics, no NaN in JSON
    empty_report = evaluate_predictions([])
    raw_empty = format_report_json(empty_report)
    parsed_empty = json.loads(raw_empty)
    assert parsed_empty["n_frames"] == 0
    assert parsed_empty["drivable_iou_mean"] is None
    assert parsed_empty["lateral_error_mean_m"] is None


def test_chase_cam_filter() -> None:
    from python.train.lane_drivable import check_chase_cam_clip

    with tempfile.TemporaryDirectory() as td:
        chase_dir = Path(td) / "clip_000_fake"
        (chase_dir / "raw" / "chase").mkdir(parents=True)
        res_chase = check_chase_cam_clip(chase_dir)
        assert res_chase["rejected"] is True and res_chase["meta_reject"] is True

        dash_dir = Path(td) / "clip_dash_fake"
        (dash_dir / "main").mkdir(parents=True)
        res_dash = check_chase_cam_clip(dash_dir)
        assert res_dash["rejected"] is False and res_dash["meta_reject"] is False


def test_non_scratch_backbone_refused() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_non_scratch_backbone_refused", "torch not installed")
        return
    from python.train.epoch_ckpt import build_net

    bad_meta = {
        "cams": ["main"],
        "scale": 0.5,
        "backbone": "resnet18",
        "lane_drivable": True,
    }
    try:
        build_net(bad_meta)
        raise AssertionError("expected ValueError for lane_drivable with non-scratch backbone")
    except ValueError:
        pass


ALL_TESTS = (
    test_head_architecture_and_budget,
    test_loss_learns_masks_and_kendall,
    test_scenenet_multitask_wiring,
    test_default_off_byte_identical,
    test_checkpoint_compatibility,
    test_runtime_flag_and_fallback,
    test_pinhole_decoder_contract,
    test_eval_harness_strict_json,
    test_chase_cam_filter,
    test_non_scratch_backbone_refused,
)


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"test_lane_drivable: OK ({len(ALL_TESTS)} checks)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
