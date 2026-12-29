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

import contextlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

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

    # 3. Warm-start helper copies stem + existing heads cleanly and reports skipped head keys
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


def _runtime_probe(prob: Any, *, min_conf: float = 0.50):
    from python.perception.lane_drivable_runtime import LANE_DRIVABLE_ENV, LaneDrivableRuntime
    from python.perception.lanes import LaneResult

    sentinel = LaneResult(conf=0.77, lanes_bev=[[{"x": -1.8, "y": 5.0}, {"x": -1.8, "y": 15.0}]], curvature=0.01)
    rt = LaneDrivableRuntime(
        env={LANE_DRIVABLE_ENV: "1"},
        predictor=lambda _bgr: {"drivable_prob": prob},
        hough=lambda _bgr: sentinel,
        min_conf=min_conf,
    )
    res, telem = rt.select(None)
    return res, telem, sentinel


def _assert_hough_fallback(prob: Any, label: str, *, min_conf: float = 0.50) -> None:
    res, telem, sentinel = _runtime_probe(prob, min_conf=min_conf)
    assert res is sentinel and telem["source"] == "hough" and telem["fallback"] is True, (
        f"{label}: expected Hough fallback, got telemetry={telem}, conf={getattr(res, 'conf', None)}"
    )


def _road_prob(value: float = 0.9):
    import numpy as np

    road = np.zeros((48, 64), dtype=np.float32)
    road[22:46, 20:44] = value
    return road


def test_runtime_empty_nan_zero_conf_fallback() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_runtime_empty_nan_zero_conf_fallback", "numpy/cv2 not installed")
        return
    from unittest.mock import patch

    from python.perception import lane_drivable_runtime as runtime
    from python.perception.lanes import LaneResult
    from python.train.lane_drivable import decode_lane_drivable_to_result

    road = _road_prob()
    partial_nan = road.copy()
    partial_nan[30, 32] = np.nan
    cases = {
        "empty all-zero map": np.zeros((48, 64), dtype=np.float32),
        "empty zero-size map": np.zeros((0, 0), dtype=np.float32),
        "partial NaN map": partial_nan,
        "all-NaN map": np.full((48, 64), np.nan, dtype=np.float32),
    }
    for label, prob in cases.items():
        decoded = decode_lane_drivable_to_result(prob)
        assert decoded.conf == 0.0, label
        _assert_hough_fallback(prob, label)

    # Pin each rejection term independently of the decoder's own empty output.
    good = decode_lane_drivable_to_result(road)
    zero_conf = LaneResult(conf=0.0, lanes_bev=good.lanes_bev, curvature=0.0)
    no_lanes = LaneResult(conf=0.9, lanes_bev=[], curvature=0.0)
    for label, decoded in (("conf 0.0", zero_conf), ("no lanes", no_lanes)):
        with patch.object(runtime, "decode_lane_drivable_to_result", return_value=decoded):
            _assert_hough_fallback(road, label)


def test_runtime_low_confidence_fallback() -> None:
    if _need_numpy() is None or _need_cv2() is None:
        _skip("test_runtime_low_confidence_fallback", "numpy/cv2 not installed")
        return
    road = _road_prob(0.9)
    res, telem, _ = _runtime_probe(road, min_conf=0.85)
    assert telem["source"] == "lane_drivable_head" and telem["fallback"] is False
    assert abs(res.conf - 0.9) < 1e-5 and len(res.lanes_bev) == 2
    _assert_hough_fallback(road, "conf 0.9 below min_conf 0.95", min_conf=0.95)


def test_warm_start_missing_required_key() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_warm_start_missing_required_key", "torch not installed")
        return
    from python.train.lane_drivable import load_stem_warm_start
    from python.train.scene_net import SceneNet

    old = SceneNet(cams=("main",), scale=0.5).state_dict()
    new = SceneNet(cams=("main",), scale=0.5, lane_drivable=True)
    for key in ("gru.weight_ih_l0", "stem.conv.0.weight"):
        weights = dict(old)
        del weights[key]
        try:
            load_stem_warm_start(new, weights)
        except KeyError as exc:
            assert key in str(exc), str(exc)
        else:
            raise AssertionError(f"warm start accepted checkpoint missing required key {key}")


def test_warm_start_copies_stem_and_existing_heads() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_warm_start_copies_stem_and_existing_heads", "torch not installed")
        return
    from python.train.lane_drivable import load_stem_warm_start
    from python.train.scene_net import SceneNet

    torch.manual_seed(21)
    old_net = SceneNet(cams=("main",), scale=0.5)
    torch.manual_seed(22)
    new_net = SceneNet(cams=("main",), scale=0.5, lane_drivable=True)
    old = {k: v.detach().clone() for k, v in old_net.state_dict().items()}
    stem = [k for k in old if k.startswith("stem.")]
    existing = [k for k in old if not k.startswith("stem.")]
    assert len(stem) == 18, f"expected 18 stem keys, got {len(stem)}"
    assert len(existing) == 30, f"expected 30 existing non-stem keys, got {len(existing)}"
    before = {k: v.detach().clone() for k, v in new_net.state_dict().items()}
    report = load_stem_warm_start(new_net, old)
    assert report["loaded"] == 48
    after = new_net.state_dict()
    for k in stem + existing:
        assert torch.equal(after[k], old[k]), f"warm start did not copy {k}"
    for k in report["missing_optional"]:
        assert torch.equal(after[k], before[k]), f"warm start changed new head key {k}"


def test_format_report_json_rejects_nonfinite() -> None:
    from python.debug.eval_lane_drivable import format_report_json

    for value in (float("nan"), float("inf"), float("-inf")):
        for report in ({"x": value}, {"nested": [value]}):
            try:
                raw = format_report_json(report)
            except ValueError:
                continue
            raise AssertionError(f"format_report_json emitted non-finite value: {raw}")
    assert json.loads(format_report_json({"x": None, "y": 1.0})) == {"x": None, "y": 1.0}


def _make_clip_dirs(root: Path) -> Path:
    frames = root / "raw" / "main" / "000"
    frames.mkdir(parents=True, exist_ok=True)
    cv2 = _need_cv2()
    np = _need_numpy()
    if cv2 is not None and np is not None:
        assert cv2.imwrite(str(frames / "000000.png"), np.full((48, 64, 3), 90, dtype=np.uint8))
    return frames


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _assert_chase_rejected(paths: list[Path]) -> None:
    from python.train.lane_drivable import check_chase_cam_clip

    failures = []
    for path in paths:
        res = check_chase_cam_clip(path)
        if not (res["rejected"] is True and res["meta_reject"] is True and res["visual_reject"] is False):
            failures.append((str(path), res))
    assert not failures, f"chase-cam clips not rejected by identity/metadata: {failures}"


def test_chase_cam_identity_subdirectories() -> None:
    with tempfile.TemporaryDirectory() as td:
        for name in ("clip_000", "clip_000_cut_in_west_coast_usa", "CLIP_000_main_only"):
            root = Path(td) / name
            frames = _make_clip_dirs(root)
            _assert_chase_rejected([root, root / "raw", root / "raw" / "main", frames])

        alias = Path(td) / "alias"
        try:
            alias.symlink_to(Path(td) / "clip_000_cut_in_west_coast_usa", target_is_directory=True)
        except OSError:
            pass  # Creating symlinks may require privileges on Windows.
        else:
            _assert_chase_rejected([alias, alias / "raw" / "main"])


def test_chase_cam_collector_metadata() -> None:
    from python.train.lane_drivable import check_chase_cam_clip

    metadata = [
        ("collect.json", {"argv": ["--out", "clips/clip_000_cut_in_west_coast_usa", "--chase-cam"]}),
        ("clip_tags.json", {"argv": ["--out", "clips\\clip_000_cut_in_west_coast_usa", "--chase-cam"]}),
        ("collect.json", {"argv": ["--out=clips/clip_000_cut_in_west_coast_usa"]}),
        ("meta.json", {"clip_id": "clip_000"}),
        ("metadata.json", {"camera_view": "chase"}),
    ]
    with tempfile.TemporaryDirectory() as td:
        for i, (filename, data) in enumerate(metadata):
            root = Path(td) / f"renamed_{i}"
            frames = _make_clip_dirs(root)
            _write_json(root / filename, data)
            _assert_chase_rejected([root, root / "raw", root / "raw" / "main", frames])

        # Dashboard recordings may also record a separate chase camera; that flag alone is allowed.
        dash = Path(td) / "clip015"
        frames = _make_clip_dirs(dash)
        _write_json(dash / "clip_tags.json", {"index": 15, "argv": ["--out", "clips/clip015", "--chase-cam"]})
        _write_json(dash / "cameras.json", {"cameras": [{"id": "main"}, {"id": "chase"}]})
        renamed_dash = Path(td) / "clip_0001_other"
        _make_clip_dirs(renamed_dash)
        for path in (dash, dash / "raw", dash / "raw" / "main", frames, renamed_dash):
            res = check_chase_cam_clip(path)
            assert res["rejected"] is False and res["meta_reject"] is False, f"dashcam rejected: {path}: {res}"


def test_chase_cam_marker_case_and_file_types() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        paths = []
        for i, (raw_name, marker, kind) in enumerate((
            ("raw", "Chase", "dir"),
            ("RAW", "CHASE_DEPTH", "dir"),
            ("raw", "chase", "file"),
            ("raw", "Chase_Sem", "file"),
            ("raw", "CHASE", "symlink"),
            ("raw", "chase_depth", "dangling"),
        )):
            root = base / f"renamed_{i}"
            _make_clip_dirs(root) if raw_name == "raw" else (root / raw_name).mkdir(parents=True)
            entry = root / raw_name / marker
            if kind == "dir":
                entry.mkdir()
            elif kind == "file":
                entry.write_text("", encoding="utf-8")
            else:
                target = base / f"target_{i}"
                if kind == "symlink":
                    target.mkdir()
                try:
                    entry.symlink_to(target, target_is_directory=True)
                except OSError:
                    continue
            paths.extend([root, root / raw_name])
        _assert_chase_rejected(paths)


def test_runtime_invalid_probability_fallback() -> None:
    np = _need_numpy()
    if np is None or _need_cv2() is None:
        _skip("test_runtime_invalid_probability_fallback", "numpy/cv2 not installed")
        return
    road = _road_prob(0.9)
    negative = road.copy()
    negative[0, 0] = -0.01
    above = road.copy()
    above[0, 0] = 1.01
    above64 = road.astype(np.float64)
    above64[0, 0] = 1.0 + 1e-9
    binary = (road > 0).astype(np.int64)
    cases = {
        "bool": road > 0,
        "uint8 0/255": ((road > 0).astype(np.uint8) * np.uint8(255)),
        "uint8 0/1": (road > 0).astype(np.uint8),
        "int64": binary,
        "complex": road.astype(np.complex64),
        "above 1": above,
        "all above 1": np.full((48, 64), 5.0, dtype=np.float32),
        "slightly above 1": above64,
        "negative corner": negative,
        "integer list": binary.tolist(),
        "bool list": (road > 0).tolist(),
    }
    failures = []
    for label, prob in cases.items():
        try:
            _assert_hough_fallback(prob, label)
        except AssertionError as exc:
            failures.append(str(exc))
    assert not failures, "; ".join(failures)

    for dtype in (np.float16, np.float32, np.float64):
        prob = _road_prob(1.0).astype(dtype)
        _, telem, _ = _runtime_probe(prob)
        assert telem["source"] == "lane_drivable_head", f"valid {dtype} probabilities rejected: {telem}"
    _, telem, _ = _runtime_probe(road.tolist())
    assert telem["source"] == "lane_drivable_head"

    # Flag OFF remains byte-identical even when the predictor would return an invalid map.
    import pickle

    from python.perception.lane_drivable_runtime import LaneDrivableRuntime
    from python.perception.lanes import estimate_lanes

    frame = np.full((192, 256, 3), 60, dtype=np.uint8)
    off = LaneDrivableRuntime(env={}, predictor=lambda _f: {"drivable_prob": above})
    got, telem = off.select(frame)
    assert pickle.dumps(got) == pickle.dumps(estimate_lanes(frame))
    assert telem["reason"] == "flag_off"


def test_loss_rejects_invalid_targets_and_weights() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_rejects_invalid_targets_and_weights", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    logits = torch.zeros((1, 3, 4, 4))

    def target():
        return {
            "lane_drivable": torch.zeros((1, 4, 4)),
            "lane_drivable_valid": torch.ones((1, 4, 4)),
            "lane_left": torch.zeros((1, 4, 4)),
            "lane_right": torch.zeros((1, 4, 4)),
            "lane_boundary_valid": torch.ones((1, 4, 4)),
        }

    cases = []
    for key in ("lane_drivable", "lane_left", "lane_right"):
        for value in (float("inf"), float("-inf"), float("nan")):
            t = target()
            t[key][0, 1, 1] = value
            cases.append((f"{key}={value}", t, {}))
    for key in ("boundary_weight", "pos_weight"):
        for value in (-1.0, float("nan"), float("inf"), float("-inf")):
            cases.append((f"{key}={value}", target(), {key: value}))
    empty = target()
    for k in empty:
        empty[k].zero_()
    cases.append(("empty target with negative pos_weight", empty, {"pos_weight": -1.0}))

    failures = []
    for label, t, kwargs in cases:
        try:
            out = lane_drivable_loss(logits, t, **kwargs)
        except ValueError:
            continue
        failures.append(f"{label}: expected ValueError, got total={float(out['total'].detach())}")
    assert not failures, "; ".join(failures)

    # Zero weights are valid; ignored boundary cells are not supervised.
    assert bool(torch.isfinite(lane_drivable_loss(logits, target(), pos_weight=0.0, boundary_weight=0.0)["total"]))
    masked = target()
    masked["lane_boundary_valid"][0, 1, 1] = 0.0
    lane_drivable_loss(logits, masked)


def _load_eval_cli():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gvd_eval_lane_drivable_cli", ROOT / "scripts" / "eval_lane_drivable.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_eval_cli(args: list[str]):
    import contextlib
    import io
    from types import SimpleNamespace

    cli = _load_eval_cli()
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            rc = cli.main(args)
        except SystemExit as exc:
            rc = exc.code
    return SimpleNamespace(returncode=rc, stdout=stdout.getvalue(), stderr=stderr.getvalue())


def test_eval_cli_exit_codes() -> None:
    with tempfile.TemporaryDirectory() as td:
        chase = Path(td) / "clip_000"
        dash = Path(td) / "clip015"
        _make_clip_dirs(chase)
        (chase / "raw" / "chase").mkdir()
        _make_clip_dirs(dash)

        ok = _run_eval_cli(["--clip-dir", str(dash)])
        assert ok.returncode == 0, f"accepted dashcam exit {ok.returncode}: {ok.stderr}"
        assert json.loads(ok.stdout)["accepted_clips"] == ["clip015"]

        failures = []
        for label, args in (
            ("all rejected", ["--clip-dir", str(chase)]),
            ("mixed", ["--clip-dir", str(chase), "--clip-dir", str(dash)]),
        ):
            report_path = Path(td) / "reports" / "report.json"
            result = _run_eval_cli([*args, "--out-json", str(report_path)])
            if result.returncode != 2:
                failures.append(f"{label}: exit {result.returncode}, expected 2")
            assert report_path.is_file(), result.stderr
            assert json.loads(report_path.read_text(encoding="utf-8"))["rejected_clips"] == ["clip_000"]
        for label, args in (("no args", []), ("no clip dir", ["--prob-thresh", "0.5"])):
            result = _run_eval_cli(args)
            if result.returncode != 2:
                failures.append(f"{label}: exit {result.returncode}, expected 2")
        help_result = _run_eval_cli(["--help"])
        assert help_result.returncode == 0
        help_text = " ".join(help_result.stdout.split()).lower()
        if "exit" not in help_text or "rejected" not in help_text:
            failures.append("CLI help does not document rejected-clip exit code")
        assert not failures, "; ".join(failures)


def test_eval_cli_atomic_output() -> None:
    import contextlib
    import io
    from unittest.mock import patch

    cli = _load_eval_cli()
    with tempfile.TemporaryDirectory() as td:
        dash = Path(td) / "clip015"
        _make_clip_dirs(dash)
        output = Path(td) / "reports" / "report.json"
        args = ["--clip-dir", str(dash), "--out-json", str(output)]
        replacements = []
        real_replace = os.replace

        def tracked_replace(src, dst):
            src_p, dst_p = Path(src), Path(dst)
            assert src_p.parent == dst_p.parent and src_p != dst_p
            json.loads(src_p.read_text(encoding="utf-8"))
            replacements.append((src_p, dst_p))
            real_replace(src, dst)

        with patch.object(os, "replace", side_effect=tracked_replace), contextlib.redirect_stdout(io.StringIO()):
            assert cli.main(args) == 0
        assert len(replacements) == 1 and replacements[0][1] == output, "report was not written with os.replace"
        previous = output.read_bytes()

        with patch.object(os, "replace", side_effect=OSError("replace failed")), contextlib.redirect_stdout(io.StringIO()):
            try:
                cli.main(args)
            except OSError:
                pass
            else:
                raise AssertionError("expected replacement failure")
        assert output.read_bytes() == previous
        assert sorted(p.name for p in output.parent.iterdir()) == ["report.json"], "temporary report left behind"


def test_loss_rejects_nonfinite_masked_boundaries_and_masks() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_rejects_nonfinite_masked_boundaries_and_masks", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    def target():
        boundary_valid = torch.ones((1, 4, 4))
        boundary_valid[0, 1, 1] = 0.0
        return {
            "lane_drivable": torch.zeros((1, 4, 4)),
            "lane_drivable_valid": torch.ones((1, 4, 4)),
            "lane_left": torch.zeros((1, 4, 4)),
            "lane_right": torch.zeros((1, 4, 4)),
            "lane_boundary_valid": boundary_valid,
        }

    failures = []
    for key in ("lane_left", "lane_right", "lane_boundary_valid", "lane_drivable_valid"):
        for value in (float("nan"), float("inf"), float("-inf")):
            t = target()
            t[key][0, 1, 1] = value
            logits = torch.zeros((1, 3, 4, 4), requires_grad=True)
            try:
                out = lane_drivable_loss(logits, t)
            except ValueError as exc:
                assert key in str(exc), f"unexpected ValueError for {key}: {exc}"
                continue
            out["total"].backward()
            failures.append(
                f"{key}={value} at (1, 1): expected ValueError, "
                f"total={float(out['total'].detach())}, finite grads={bool(torch.isfinite(logits.grad).all())}"
            )
    assert not failures, "; ".join(failures)

    logits = torch.zeros((1, 3, 4, 4), requires_grad=True)
    loss = lane_drivable_loss(logits, target())["total"]
    loss.backward()
    assert bool(torch.isfinite(loss)) and bool(torch.isfinite(logits.grad).all())


def test_eval_cli_subprocess_rejected_exit_code() -> None:
    import subprocess

    with tempfile.TemporaryDirectory() as td:
        chase = Path(td) / "clip_000"
        chase.mkdir()
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONIOENCODING"] = "cp1252"
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "eval_lane_drivable.py"), "--clip-dir", str(chase)],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            encoding="cp1252",
            errors="replace",
            timeout=60,
        )
        assert result.returncode == 2, (
            f"rejected clip subprocess exit {result.returncode}, expected 2; stderr={result.stderr}"
        )
        assert json.loads(result.stdout)["rejected_clips"] == ["clip_000"]


def test_chase_cam_nested_metadata() -> None:
    from python.train.lane_drivable import check_chase_cam_clip

    with tempfile.TemporaryDirectory() as td:
        paths_bad = []
        cases = (
            ("nested_dict", {"nested": {"clip_id": "clip_000"}}),
            ("nested_list", {"nested": [{"source": [{"clip_id": "clip_000"}]}]}),
            ("top_list", [{"clip_id": "clip_000"}]),
        )
        for name, data in cases:
            root = Path(td) / name
            _make_clip_dirs(root)
            _write_json(root / "meta.json", data)
            paths_bad.extend([root, root / "raw" / "main"])
        _assert_chase_rejected(paths_bad)

        dash = Path(td) / "nested_dashcam"
        _make_clip_dirs(dash)
        _write_json(dash / "meta.json", {"nested": [{"clip_id": "clip015"}]})
        assert check_chase_cam_clip(dash)["rejected"] is False


def test_loss_rejects_nonfinite_with_all_zero_boundary_mask() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_rejects_nonfinite_with_all_zero_boundary_mask", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    failures = []
    for key in ("lane_left", "lane_right", "lane_boundary_valid"):
        z = lambda: torch.zeros((1, 4, 4))
        target = {
            "lane_drivable": z(),
            "lane_drivable_valid": z(),
            "lane_left": z(),
            "lane_right": z(),
            "lane_boundary_valid": z(),
        }
        target[key][0, 1, 1] = float("nan")
        try:
            out = lane_drivable_loss(torch.zeros((1, 3, 4, 4)), target)
        except ValueError as exc:
            assert key in str(exc), f"unexpected ValueError for {key}: {exc}"
            continue
        failures.append(
            f"{key}=nan with all-zero boundary mask: expected ValueError, total={float(out['total'].detach())}"
        )
    assert not failures, "; ".join(failures)


def test_eval_cli_rejects_missing_or_file_clip_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        dash = base / "clip015"
        dash.mkdir()
        plain = base / "plain.txt"
        plain.write_text("not a clip", encoding="utf-8")
        failures = []
        for bad in (base / "missing", plain):
            for prefix in ([], ["--clip-dir", str(dash)]):
                result = _run_eval_cli([*prefix, "--clip-dir", str(bad)])
                if result.returncode != 2:
                    failures.append(f"{bad.name}: exit {result.returncode}, expected 2")
        assert not failures, "; ".join(failures)


def test_loss_rejects_out_of_range_targets() -> None:
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_rejects_out_of_range_targets", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    logits = torch.zeros((1, 3, 2, 2))

    def target():
        return {
            "lane_drivable": torch.tensor([[[0.0, 1.0], [0.5, 1.0]]]),
            "lane_drivable_valid": torch.ones((1, 2, 2)),
            "lane_left": torch.zeros((1, 2, 2)),
            "lane_right": torch.ones((1, 2, 2)),
            "lane_boundary_valid": torch.ones((1, 2, 2)),
        }

    assert bool(torch.isfinite(lane_drivable_loss(logits, target())["total"]))
    failures = []
    for key in ("lane_drivable", "lane_left", "lane_right"):
        for value in (-0.5, 1.5):
            t = target()
            t[key][0, 0, 0] = value
            try:
                out = lane_drivable_loss(logits, t)
            except ValueError as exc:
                assert key in str(exc), str(exc)
                continue
            failures.append(f"{key}={value}: expected ValueError, total={float(out['total'])}")
    assert not failures, "; ".join(failures)


def test_runtime_explicit_enabled_parsing() -> None:
    import pickle

    from python.perception.lane_drivable_runtime import LANE_DRIVABLE_ENV, LaneDrivableRuntime

    def hough(frame):
        return ("hough", frame)

    failures = []
    for value in ("false", "0", "off", " FALSE ", "no", ""):
        rt = LaneDrivableRuntime(enabled=value, env={LANE_DRIVABLE_ENV: "1"}, hough=hough)
        if rt.enabled is not False:
            failures.append(f"enabled={value!r} -> {rt.enabled}, expected False")
        else:
            got, telem = rt.select([1, 2, 3])
            assert pickle.dumps(got) == pickle.dumps(hough([1, 2, 3]))
            assert telem["reason"] == "flag_off"
    for value in ("maybe", "junk", 1, 0, 1.0, [], object()):
        try:
            rt = LaneDrivableRuntime(enabled=value, env={}, hough=hough)
        except ValueError:
            continue
        failures.append(f"enabled={value!r}: expected ValueError, got {rt.enabled}")
    assert not failures, "; ".join(failures)

    for value in (True, "1", " TRUE ", "yes", "on"):
        assert LaneDrivableRuntime(enabled=value, env={}, hough=hough).enabled is True
    assert LaneDrivableRuntime(enabled=False, env={}, hough=hough).enabled is False
    assert LaneDrivableRuntime(env={}, hough=hough).enabled is False
    assert LaneDrivableRuntime(enabled=None, env={LANE_DRIVABLE_ENV: "junk"}, hough=hough).enabled is False


def test_chase_cam_truthy_metadata_flags() -> None:
    from python.train.lane_drivable import check_chase_cam_clip

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "renamed_dash"
        root.mkdir()
        failures = []
        for key in ("is_chase_cam", "main_is_chase_cam"):
            for value in (True, "true", "TRUE", 1, "1", "yes", "YeS"):
                _write_json(root / "meta.json", {key: value})
                res = check_chase_cam_clip(root)
                if not (res["rejected"] and res["meta_reject"]):
                    failures.append(f"{key}={value!r} was accepted")
        assert not failures, "; ".join(failures)
        for value in (False, "false", "FALSE", 0, "0", "no", "off", "", None):
            _write_json(root / "meta.json", {"is_chase_cam": value})
            assert check_chase_cam_clip(root)["rejected"] is False, f"false chase flag {value!r} rejected"


def test_runtime_nonmapping_prediction_fallback() -> None:  # M14
    if _need_numpy() is None or _need_cv2() is None:
        _skip("test_runtime_nonmapping_prediction_fallback", "numpy/cv2 not installed")
        return
    from python.perception.lane_drivable_runtime import LaneDrivableRuntime

    road = _road_prob(0.9)
    sentinel = object()
    for bare in (road, road.tolist()):
        rt = LaneDrivableRuntime(enabled=True, predictor=lambda _f, b=bare: b, hough=lambda _f: sentinel)
        res, telem = rt.select(None)
        assert res is sentinel and telem["source"] == "hough" and telem["fallback"] is True, telem


def test_loss_total_adds_boundary_term() -> None:  # M28
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_total_adds_boundary_term", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    zeros = torch.zeros((1, 2, 2))
    ones = torch.ones((1, 2, 2))
    target = {
        "lane_drivable": zeros,
        "lane_drivable_valid": ones,
        "lane_left": ones,
        "lane_right": zeros,
        "lane_boundary_valid": ones,
    }
    out = lane_drivable_loss(torch.zeros((1, 3, 2, 2)), target)
    assert float(out["boundary_bce"]) > 0.0
    expected = out["drivable_bce"] + out["drivable_dice"] + out["boundary_bce"]
    assert torch.allclose(out["total"], expected), f"total={float(out['total'])}, expected={float(expected)}"


def _tiny_warm_start_net():
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Linear(2, 2, bias=False)
            self.lane_drivable_head = torch.nn.Linear(2, 1, bias=False)

    return Tiny()


def test_warm_start_refuses_unexpected_key() -> None:  # M37
    torch = _need_torch()
    if torch is None:
        _skip("test_warm_start_refuses_unexpected_key", "torch not installed")
        return
    from python.train.lane_drivable import load_stem_warm_start

    net = _tiny_warm_start_net()
    weights = {"stem.weight": torch.ones((2, 2)), "bogus.weight": torch.zeros(1)}
    try:
        load_stem_warm_start(net, weights)
    except KeyError as exc:
        assert "bogus.weight" in str(exc), str(exc)
    else:
        raise AssertionError("warm start accepted an unexpected key")


def test_warm_start_refuses_shape_mismatch() -> None:  # M38
    torch = _need_torch()
    if torch is None:
        _skip("test_warm_start_refuses_shape_mismatch", "torch not installed")
        return
    from python.train.lane_drivable import load_stem_warm_start

    net = _tiny_warm_start_net()
    try:
        load_stem_warm_start(net, {"stem.weight": torch.zeros(1)})
    except ValueError as exc:
        assert "shape mismatch" in str(exc), str(exc)
    else:
        raise AssertionError("warm start accepted a mismatched shape")


def test_chase_cam_visual_threshold_inclusive() -> None:  # M42
    np = _need_numpy()
    cv2 = _need_cv2()
    if np is None or cv2 is None:
        _skip("test_chase_cam_visual_threshold_inclusive", "numpy/cv2 not installed")
        return
    from python.train.lane_drivable import check_chase_cam_clip

    with tempfile.TemporaryDirectory() as td:
        main = Path(td) / "visual_clip" / "main"
        main.mkdir(parents=True)
        for i in range(2):
            im = np.full((120, 160, 3), 90, dtype=np.uint8)
            if i == 0:
                im[62:102, 58:102] = (0, 0, 220)
            assert cv2.imwrite(str(main / f"{i:06d}.png"), im)
        res = check_chase_cam_clip(main.parent)
        assert res["visual_hit_frame_frac"] == 0.5, res
        assert res["visual_reject"] is True and res["rejected"] is True, res


def test_eval_cleans_nonfinite_parameters() -> None:  # M44
    if _need_numpy() is None:
        _skip("test_eval_cleans_nonfinite_parameters", "numpy not installed")
        return
    from python.debug.eval_lane_drivable import evaluate_predictions, format_report_json

    road = _road_prob()
    sample = {"driv_prob": road, "driv_gt": (road > 0).astype("float32"), "ref_center_x_m": 0.0}
    for value in (float("nan"), float("inf"), float("-inf")):
        rep = evaluate_predictions([sample], lateral_tol_m=value)
        assert rep["lateral_tol_m"] is None, f"lateral_tol_m={rep['lateral_tol_m']}"
        assert json.loads(format_report_json(rep))["lateral_tol_m"] is None
    rep = evaluate_predictions([sample], prob_thresh=float("nan"))
    assert rep["prob_thresh"] is None
    assert json.loads(format_report_json(rep))["prob_thresh"] is None


def test_iou_nonfinite_returns_none() -> None:  # M45
    if _need_numpy() is None:
        _skip("test_iou_nonfinite_returns_none", "numpy not installed")
        return
    from python.debug.eval_lane_drivable import binary_iou

    for value in (float("nan"), float("inf"), float("-inf")):
        assert binary_iou([0.9, value], [1.0, 1.0]) is None
        assert binary_iou([0.9, 0.9], [1.0, value]) is None


def test_iou_threshold_inclusive() -> None:  # M46
    if _need_numpy() is None:
        _skip("test_iou_threshold_inclusive", "numpy not installed")
        return
    from python.debug.eval_lane_drivable import binary_iou

    assert binary_iou([0.5, 0.49], [1.0, 0.0], thresh=0.5) == 1.0


@contextlib.contextmanager
def _no_weight_fetch(calls):
    """Block pretrained-weight fetches: empty TORCH_HOME, patched hub download, no sockets."""
    import socket
    from unittest.mock import patch

    import torch

    def forbidden(*args, **kwargs):
        calls.append("fetch")
        raise AssertionError("pretrained weight fetch or network access attempted")

    old_home = os.environ.get("TORCH_HOME")
    with tempfile.TemporaryDirectory() as home:
        os.environ["TORCH_HOME"] = home
        try:
            with patch.object(torch.hub, "load_state_dict_from_url", side_effect=forbidden), \
                    patch.object(torch.hub, "download_url_to_file", side_effect=forbidden), \
                    patch.object(socket.socket, "connect", side_effect=forbidden):
                yield
        finally:
            if old_home is None:
                os.environ.pop("TORCH_HOME", None)
            else:
                os.environ["TORCH_HOME"] = old_home
            leftovers = [str(q) for q in Path(home).rglob("*") if q.is_file()]
            if leftovers:
                calls.append(f"files in TORCH_HOME: {leftovers}")


def test_build_net_refuses_supported_nonscratch_without_download() -> None:  # M50
    torch = _need_torch()
    if torch is None:
        _skip("test_build_net_refuses_supported_nonscratch_without_download", "torch not installed")
        return
    from contextlib import ExitStack
    from unittest.mock import patch

    from python.train import pretrained_net
    from python.train.epoch_ckpt import build_net

    calls = []

    def forbidden(*args, **kwargs):
        calls.append("called")
        raise AssertionError("non-scratch builder or network access occurred")

    meta = {"cams": ["main"], "scale": 0.5, "backbone": "imagenet-resnet18", "lane_drivable": True}
    with ExitStack() as stack:
        stack.enter_context(patch.object(pretrained_net, "build_scene_net", side_effect=forbidden))
        stack.enter_context(_no_weight_fetch(calls))
        try:
            build_net(meta)
        except ValueError as exc:
            assert "scratch-net checkpoint" in str(exc), str(exc)
        else:
            raise AssertionError("build_net accepted lane_drivable with imagenet-resnet18")
    assert not calls, f"refusal happened after builder/network access: {calls}"


def test_scene_loss_zero_weight_skips_lane_drivable() -> None:  # M54
    torch = _need_torch()
    if torch is None:
        _skip("test_scene_loss_zero_weight_skips_lane_drivable", "torch not installed")
        return
    from python.train.scene_net import SceneNet, labels_from_tech, scene_loss

    net = SceneNet(cams=("main",), scale=0.5, lane_drivable=True)
    net.eval()
    with torch.no_grad():
        pred, _ = net.forward(torch.zeros(1, 3, net.canvas_h, net.canvas_w), torch.tensor([0.05]), net.initial_state(batch=1))
    target = {k: torch.as_tensor(v) for k, v in labels_from_tech({}).items()}
    z = torch.zeros((48, 64))
    bad = z.clone()
    bad[3, 3] = float("nan")
    target.update({
        "lane_drivable": z,
        "lane_drivable_valid": z,
        "lane_left": bad,
        "lane_right": z,
        "lane_boundary_valid": torch.ones((48, 64)),
    })
    out = scene_loss(pred, target, heads=("lane_drivable",), lane_drivable_weight=0.0)
    assert float(out["lane_drivable"].detach()) == 0.0
    assert bool(torch.isfinite(out["total"]))
    try:
        scene_loss(pred, target, heads=("lane_drivable",), lane_drivable_weight=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("positive lane_drivable weight did not evaluate the invalid target")


def test_forward_window_produces_lane_drivable_logits() -> None:  # M55
    torch = _need_torch()
    if torch is None:
        _skip("test_forward_window_produces_lane_drivable_logits", "torch not installed")
        return
    from python.train.scene_net import SceneNet

    torch.manual_seed(3)
    net = SceneNet(cams=("main",), scale=0.5, lane_drivable=True)
    net.eval()
    strips = torch.randn(1, 2, 3, net.canvas_h, net.canvas_w)
    dt = torch.full((1, 2), 0.05)
    with torch.no_grad():
        window = net.forward_window(strips, dt, net.initial_state(batch=1))[0].lane_drivable_logits
        step = net.forward(strips[:, 0], dt[:, 0], net.initial_state(batch=1))[0].lane_drivable_logits
        assert window is not None and tuple(window.shape) == (2, 3, 48, 64), (
            None if window is None else tuple(window.shape)
        )
        assert step is not None and tuple(step.shape[-3:]) == (3, 48, 64)
        assert bool(torch.isfinite(window).all()) and bool(torch.isfinite(step).all())


def _stop_train_directory_after_guards(heads, backbone="scratch"):
    from unittest.mock import patch

    from python.train import train_scene

    class StopTraining(BaseException):
        pass

    captured = {}

    def stop(*args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code is train_scene.train_directory.__code__:
                captured["use_lane_drivable"] = frame.f_locals.get("use_lane_drivable")
                break
            frame = frame.f_back
        raise StopTraining()

    with tempfile.TemporaryDirectory() as td:
        with patch.object(train_scene, "run_rng_seeds", side_effect=stop):
            try:
                train_scene.train_directory(
                    Path(td), epochs=1, lr=0.001, capability=None, export_path=None,
                    heads=heads, backbone=backbone, open_panel=False,
                )
            except StopTraining:
                assert captured, "trainer stopped outside train_directory"
                return captured
    raise AssertionError("train_directory did not stop at the guard checkpoint")


def test_train_directory_refuses_nonscratch_lane_drivable() -> None:  # M57
    if _need_torch() is None:
        _skip("test_train_directory_refuses_nonscratch_lane_drivable", "torch not installed")
        return
    calls = []
    try:
        with _no_weight_fetch(calls):
            captured = _stop_train_directory_after_guards(("lane_drivable",), backbone="imagenet-resnet18")
    except SystemExit as exc:
        assert "lane_drivable is wired into the scratch SharedStem only" in str(exc), str(exc)
    else:
        raise AssertionError(f"train_directory accepted non-scratch lane_drivable: {captured}")
    assert not calls, f"refusal happened after a weight fetch attempt: {calls}"


def test_train_directory_enables_lane_drivable() -> None:  # M58
    if _need_torch() is None:
        _skip("test_train_directory_enables_lane_drivable", "torch not installed")
        return
    on = _stop_train_directory_after_guards(("lane_drivable",))
    assert on["use_lane_drivable"] is True, f"trainer did not enable lane_drivable: {on}"
    off = _stop_train_directory_after_guards(None)
    assert off["use_lane_drivable"] is False, off


def test_chase_cam_unreadable_metadata_fails_closed() -> None:  # M75
    from python.train.lane_drivable import check_chase_cam_clip

    with tempfile.TemporaryDirectory() as td:
        for i, content in enumerate((b"{not json", b"", b"\xff")):
            root = Path(td) / f"clip_{i + 20}"
            (root / "main").mkdir(parents=True)
            (root / "collect.json").write_bytes(content)
            res = check_chase_cam_clip(root)
            assert res["rejected"] is True and res["meta_reject"] is True, res


def test_eval_cli_replaces_existing_output() -> None:  # M81
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        dash = base / "clip015"
        dash.mkdir()
        output = base / "report.json"
        output.write_text("OLD", encoding="utf-8")
        result = _run_eval_cli(["--clip-dir", str(dash), "--out-json", str(output)])
        assert result.returncode == 0, result.stderr
        content = output.read_text(encoding="utf-8")
        assert content == result.stdout, f"existing output was not replaced: {content!r}"
        assert json.loads(content)["accepted_clips"] == ["clip015"]
        assert sorted(p.name for p in base.iterdir()) == ["clip015", "report.json"]


def test_runtime_environment_flag_values() -> None:  # M01, M03, M04
    from unittest.mock import patch

    from python.perception.lane_drivable_runtime import (
        LANE_DRIVABLE_ENV,
        LaneDrivableRuntime,
        lane_drivable_head_enabled,
    )

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop(LANE_DRIVABLE_ENV, None)
        assert lane_drivable_head_enabled() is False
        for value, expected in (
            ("", False), ("0", False), ("false", False), ("FALSE", False),
            ("off", False), ("no", False),
            ("1", True), ("true", True), ("yes", True), ("on", True),
            (" ON ", True), ("TRUE", True), ("Yes", True),
        ):
            os.environ[LANE_DRIVABLE_ENV] = value
            actual = lane_drivable_head_enabled()
            assert actual is expected, f"{LANE_DRIVABLE_ENV}={value!r} -> {actual}, expected {expected}"
            if not expected:
                rt = LaneDrivableRuntime(hough=lambda frame: frame)
                assert rt.enabled is False


def test_runtime_confidence_threshold_inclusive() -> None:  # M10
    if _need_numpy() is None or _need_cv2() is None:
        _skip("test_runtime_confidence_threshold_inclusive", "numpy/cv2 not installed")
        return
    res, telem, sentinel = _runtime_probe(_road_prob(0.75), min_conf=0.75)
    assert res is not sentinel, telem
    assert res.conf == 0.75, res.conf
    assert telem["source"] == "lane_drivable_head" and telem["fallback"] is False, telem


def test_decoder_probability_threshold_inclusive() -> None:  # M18
    if _need_numpy() is None or _need_cv2() is None:
        _skip("test_decoder_probability_threshold_inclusive", "numpy/cv2 not installed")
        return
    from python.train.lane_drivable import decode_lane_drivable_to_result

    road = _road_prob(0.5)
    res = decode_lane_drivable_to_result(road, prob_thresh=0.5)
    assert len(res.lanes_bev) == 2, f"pixels exactly at threshold were dropped: {res}"
    assert res.conf == 0.5, res.conf

    lower = _road_prob(0.75)
    lower[22:46, 20:22] = 0.625
    res = decode_lane_drivable_to_result(lower, prob_thresh=0.625)
    wider = decode_lane_drivable_to_result(_road_prob(0.75), prob_thresh=0.625)
    assert res.lanes_bev == wider.lanes_bev and len(res.lanes_bev) == 2


def test_loss_rejects_nonfinite_logits() -> None:  # M19
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_rejects_nonfinite_logits", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    target = {
        "lane_drivable": torch.zeros((1, 1, 2)),
        "lane_drivable_valid": torch.ones((1, 1, 2)),
    }
    for value in (float("nan"), float("inf"), float("-inf")):
        logits = torch.zeros((1, 3, 1, 2))
        logits[0, 0, 0, 0] = value
        try:
            out = lane_drivable_loss(logits, target)
        except ValueError as exc:
            assert "logits contain non-finite values" in str(exc), str(exc)
        else:
            raise AssertionError(f"logits containing {value} were accepted: total={float(out['total'])}")


def test_loss_fixed_hand_computed_values() -> None:  # M25, M26, M27, M29
    torch = _need_torch()
    if torch is None:
        _skip("test_loss_fixed_hand_computed_values", "torch not installed")
        return
    from python.train.lane_drivable import lane_drivable_loss

    # All logits are 0, so every probability is 1/2 and every unweighted BCE is ln(2).
    logits = torch.zeros((2, 3, 1, 2), dtype=torch.float64)
    target = {
        "lane_drivable": [[1.0, 0.0], [1.0, 1.0]],
        "lane_drivable_valid": [[1.0, 1.0], [1.0, 0.0]],
        "lane_left": [[1.0, 1.0], [0.0, 0.0]],
        "lane_right": [[0.0, 0.0], [0.0, 0.0]],
        "lane_boundary_valid": [[1.0, 1.0], [0.0, 0.0]],
    }
    target = {k: torch.tensor(v, dtype=torch.float64).reshape(2, 1, 2) for k, v in target.items()}
    out = lane_drivable_loss(logits, target, pos_weight=2.0, boundary_weight=0.5)

    ln2 = math.log(2.0)
    bce = (3.0 * ln2) / 3.0
    # Sample 0: 1 - (2*0.5 + 1) / (1 + 1 + 1) = 1/3
    # Sample 1: 1 - (2*0.5 + 1) / (0.5 + 1 + 1) = 1/5
    dice = ((1.0 / 3.0) + (1.0 / 5.0)) / 2.0
    # Left: 4*ln(2); right: 2*ln(2); two valid cells.
    boundary = 0.5 * 0.5 * (4.0 * ln2 + 2.0 * ln2) / 2.0
    expected = {
        "drivable_bce": bce,
        "drivable_dice": dice,
        "boundary_bce": boundary,
        "total": bce + dice + boundary,
    }
    failures = [
        f"{k}={float(out[k])}, expected {v}"
        for k, v in expected.items()
        if not math.isclose(float(out[k]), v, rel_tol=1e-9, abs_tol=1e-9)
    ]
    assert not failures, "; ".join(failures)


def test_build_net_detects_lane_drivable_from_weights() -> None:  # M51
    if _need_torch() is None:
        _skip("test_build_net_detects_lane_drivable_from_weights", "torch not installed")
        return
    from python.train.epoch_ckpt import build_net

    calls = []
    meta = {"cams": ["main"], "scale": 0.5}
    with _no_weight_fetch(calls):
        detected = build_net(dict(meta), {"lane_drivable_head.lat4.weight": [0.0]})
        absent = build_net(dict(meta), {"stem.conv.0.weight": [0.0]})
    assert bool(getattr(detected, "lane_drivable", False)) is True
    assert hasattr(detected, "lane_drivable_head")
    assert bool(getattr(absent, "lane_drivable", False)) is False
    assert not hasattr(absent, "lane_drivable_head")
    assert not calls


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
    test_runtime_empty_nan_zero_conf_fallback,
    test_runtime_low_confidence_fallback,
    test_warm_start_missing_required_key,
    test_warm_start_copies_stem_and_existing_heads,
    test_format_report_json_rejects_nonfinite,
    test_chase_cam_identity_subdirectories,
    test_chase_cam_collector_metadata,
    test_chase_cam_marker_case_and_file_types,
    test_runtime_invalid_probability_fallback,
    test_loss_rejects_invalid_targets_and_weights,
    test_eval_cli_exit_codes,
    test_eval_cli_atomic_output,
    test_loss_rejects_nonfinite_masked_boundaries_and_masks,
    test_eval_cli_subprocess_rejected_exit_code,
    test_chase_cam_nested_metadata,
    test_loss_rejects_nonfinite_with_all_zero_boundary_mask,
    test_eval_cli_rejects_missing_or_file_clip_dir,
    test_loss_rejects_out_of_range_targets,
    test_runtime_explicit_enabled_parsing,
    test_chase_cam_truthy_metadata_flags,
    test_runtime_nonmapping_prediction_fallback,
    test_loss_total_adds_boundary_term,
    test_warm_start_refuses_unexpected_key,
    test_warm_start_refuses_shape_mismatch,
    test_chase_cam_visual_threshold_inclusive,
    test_eval_cleans_nonfinite_parameters,
    test_iou_nonfinite_returns_none,
    test_iou_threshold_inclusive,
    test_build_net_refuses_supported_nonscratch_without_download,
    test_scene_loss_zero_weight_skips_lane_drivable,
    test_forward_window_produces_lane_drivable_logits,
    test_train_directory_refuses_nonscratch_lane_drivable,
    test_train_directory_enables_lane_drivable,
    test_chase_cam_unreadable_metadata_fails_closed,
    test_eval_cli_replaces_existing_output,
    test_runtime_environment_flag_values,
    test_runtime_confidence_threshold_inclusive,
    test_decoder_probability_threshold_inclusive,
    test_loss_rejects_nonfinite_logits,
    test_loss_fixed_hand_computed_values,
    test_build_net_detects_lane_drivable_from_weights,
)


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"test_lane_drivable: OK ({len(ALL_TESTS)} checks)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
