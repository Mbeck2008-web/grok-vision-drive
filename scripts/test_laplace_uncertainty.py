#!/usr/bin/env python3
"""Spec-derived tests for opt-in Laplace uncertainty and lead-vehicle forecast head.

Covers:
  1. Laplace scale positivity/bounds/monotonicity & Laplace NLL exact formula,
     optimal-b property, gradient scaling, masked reduction, and NaN safety.
  2. Calibrated uncertainty-to-confidence helper (analytical + Monte Carlo).
  3. Opt-in SceneNet(laplace_uncert=True) & scene_loss(..., laplace_uncert=True)
     for lanes, lane_gt, and objects (respecting object_feature_keep).
  4. Opt-in SceneNet(lead_forecast=True) & lead_forecast_loss across all 8 cameras
     via the shared GRU state (0..10 s at 2 s steps, offset + speed/accel, masking).
  5. Default-OFF invariance (param count, state_dict, forward outputs, scene_loss,
     CLI defaults, OUTPUT_FIELDS/LOSS_TERMS).
"""
# gvd-ci: requires torch
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.data.strip_writer import CANVAS_H, CANVAS_W, SECTORS, STRIP_ORDER
from python.debug.lane_targets import LANE_GT_DIM
from python.train.laplace_loss import (
    LAPLACE_MAX_SCALE,
    LAPLACE_MIN_SCALE,
    LEAD_FEAT,
    LEAD_FEAT_NAMES,
    LEAD_HORIZONS_S,
    LEAD_K,
    laplace_nll,
    laplace_scale,
    lead_forecast_loss,
    uncertainty_to_confidence,
)
from python.train.scene_net import (
    LANE_POINTS,
    LOSS_TERMS,
    N_LANES,
    N_OBJECTS,
    OBJECT_FEAT,
    OUTPUT_FIELDS,
    SceneNet,
    architecture_parameter_count,
    count_module_parameters,
    scene_loss,
)
from python.train.train_scene import _prediction_at as train_prediction_at
from python.train.train_scene import build_parser


def _check_laplace_scale() -> None:
    raw = torch.tensor([-1000.0, -50.0, -5.0, 0.0, 5.0, 50.0, 1000.0], dtype=torch.float32, requires_grad=True)
    b = laplace_scale(raw, eps=1e-3, max_scale=1e3)
    assert b.dtype == torch.float32
    assert torch.isfinite(b).all(), f"non-finite scales: {b}"
    bd = b.detach()
    assert float(bd.min()) >= 1e-3 - 1e-9
    assert float(bd.max()) <= 1e3 + 1e-9
    # Non-decreasing across raw, strictly increasing in the active region [-5, 50].
    diffs = bd[1:] - bd[:-1]
    assert bool((diffs >= 0.0).all()), f"scale not monotone: {bd}"
    assert float(bd[3]) > float(bd[2]) and float(bd[4]) > float(bd[3])
    b.sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert float(raw.grad[3]) > 0.0


def _check_laplace_nll_math_and_grads() -> None:
    # Exact formula check against float64 analytical log(2b) + |y - mu| / b.
    mu = torch.tensor([1.0, -2.5, 0.0], dtype=torch.float32, requires_grad=True)
    raw_b = torch.tensor([0.2, -1.0, 2.0], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([1.5, -2.0, 3.0], dtype=torch.float32)

    b = laplace_scale(raw_b, eps=LAPLACE_MIN_SCALE)
    got_elem = laplace_nll(mu, raw_b, target, reduction="none")
    expected = torch.log(2.0 * b) + torch.abs(target - mu) / b
    assert torch.allclose(got_elem, expected, atol=1e-6, rtol=1e-6), f"{got_elem} vs {expected}"

    # Optimal scale property: for fixed err = |y - mu| > eps, NLL is minimized at b = err.
    err_val = 2.0
    mu0 = torch.tensor([0.0], dtype=torch.float32)
    y0 = torch.tensor([err_val], dtype=torch.float32)
    nll_opt = laplace_nll(mu0, torch.tensor([err_val]), y0, scale_is_positive=True)
    nll_small = laplace_nll(mu0, torch.tensor([err_val * 0.5]), y0, scale_is_positive=True)
    nll_large = laplace_nll(mu0, torch.tensor([err_val * 2.0]), y0, scale_is_positive=True)
    assert float(nll_opt) < float(nll_small), f"opt={nll_opt} not < small={nll_small}"
    assert float(nll_opt) < float(nll_large), f"opt={nll_opt} not < large={nll_large}"

    # d(NLL)/db == 0 at b == err.
    b_opt = torch.tensor([err_val], dtype=torch.float32, requires_grad=True)
    laplace_nll(mu0, b_opt, y0, scale_is_positive=True).backward()
    assert abs(float(b_opt.grad[0])) < 1e-6, f"expected zero grad at b=err, got {b_opt.grad}"

    # Monotonicity in error for fixed b.
    b_fix = torch.tensor([0.5], dtype=torch.float32)
    nll_e1 = laplace_nll(mu0, b_fix, torch.tensor([0.2]), scale_is_positive=True)
    nll_e2 = laplace_nll(mu0, b_fix, torch.tensor([1.2]), scale_is_positive=True)
    assert float(nll_e2) > float(nll_e1)

    # Gradient w.r.t. mu scales as sign(mu - y) / b: larger b -> smaller |grad_mu|.
    mu_hi_conf = torch.tensor([3.0], dtype=torch.float32, requires_grad=True)
    laplace_nll(mu_hi_conf, torch.tensor([0.25]), torch.tensor([1.0]), scale_is_positive=True).backward()
    mu_lo_conf = torch.tensor([3.0], dtype=torch.float32, requires_grad=True)
    laplace_nll(mu_lo_conf, torch.tensor([2.0]), torch.tensor([1.0]), scale_is_positive=True).backward()
    assert abs(float(mu_hi_conf.grad[0]) - 4.0) < 1e-5
    assert abs(float(mu_lo_conf.grad[0]) - 0.5) < 1e-5
    assert abs(float(mu_hi_conf.grad[0])) > abs(float(mu_lo_conf.grad[0]))


def _check_laplace_nll_mask_and_nan_safety() -> None:
    # Masked-out NaN / inf targets must never poison loss or gradients.
    mu = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
    raw_b = torch.tensor([0.0, 0.5, -0.5], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([1.5, float("nan"), float("inf")], dtype=torch.float32)
    mask = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

    loss = laplace_nll(mu, raw_b, target, mask=mask, reduction="mean")
    assert torch.isfinite(loss), f"masked NaN/inf poisoned loss: {loss}"
    loss.backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(raw_b.grad).all()
    assert float(mu.grad[1]) == 0.0 and float(mu.grad[2]) == 0.0
    assert float(raw_b.grad[1]) == 0.0 and float(raw_b.grad[2]) == 0.0
    assert float(mu.grad[0]) != 0.0

    # All-zero mask returns 0.0 loss and exact 0.0 gradients even with all-NaN targets.
    mu2 = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    raw_b2 = torch.tensor([0.0, 0.0], dtype=torch.float32, requires_grad=True)
    loss2 = laplace_nll(
        mu2,
        raw_b2,
        torch.tensor([float("nan"), float("inf")]),
        mask=torch.zeros(2),
        reduction="mean",
    )
    assert float(loss2.detach()) == 0.0
    loss2.backward()
    assert torch.equal(mu2.grad, torch.zeros_like(mu2))
    assert torch.equal(raw_b2.grad, torch.zeros_like(raw_b2))

    # Unmasked NaN prediction is NOT silently hidden.
    mu_bad = torch.tensor([float("nan"), 1.0], dtype=torch.float32)
    loss_bad = laplace_nll(mu_bad, torch.zeros(2), torch.zeros(2), mask=torch.ones(2))
    assert bool(torch.isnan(loss_bad)), "NaN prediction on active slot must stay NaN"


def _check_confidence_calibration() -> None:
    # Analytical properties on torch, numpy, and scalar float.
    scales = torch.tensor([1e-3, 0.1, 0.5, 1.0, 5.0, 100.0], dtype=torch.float32)
    conf = uncertainty_to_confidence(scales, ref_scale=1.0)
    assert torch.isfinite(conf).all()
    assert float(conf.min()) > 0.0 and float(conf.max()) <= 1.0
    assert bool(((conf[:-1] - conf[1:]) > 0.0).all()), f"confidence not strictly decreasing: {conf}"
    assert float(conf[0]) > 0.999
    assert float(conf[-1]) < 0.02

    # Numpy & float parity.
    c_np = uncertainty_to_confidence(scales.numpy(), ref_scale=1.0)
    assert isinstance(c_np, np.ndarray)
    assert np.allclose(c_np, conf.numpy(), atol=1e-6)
    c_flt = uncertainty_to_confidence(0.5, ref_scale=1.0)
    assert isinstance(c_flt, float)
    assert abs(c_flt - (1.0 - math.exp(-2.0))) < 1e-6

    # Empirical calibration on synthetic Laplace samples: P(|Y - mu| <= r) == 1 - exp(-r / b).
    rng = np.random.default_rng(42)
    for b_true, r in ((0.25, 0.5), (1.0, 1.0), (2.5, 1.5)):
        samples = rng.laplace(loc=0.0, scale=b_true, size=60_000)
        empirical = float(np.mean(np.abs(samples) <= r))
        predicted = uncertainty_to_confidence(b_true, ref_scale=r)
        assert abs(empirical - predicted) < 0.01, f"b={b_true}, r={r}: emp={empirical:.4f} vs pred={predicted:.4f}"

    # Invalid ref_scale rejected.
    for bad_ref in (0.0, -1.0, float("nan")):
        try:
            uncertainty_to_confidence(1.0, ref_scale=bad_ref)
            raise AssertionError(f"expected ValueError for ref_scale={bad_ref}")
        except ValueError:
            pass


def _dummy_targets(device: torch.device) -> dict[str, torch.Tensor]:
    lanes = torch.zeros(N_LANES, LANE_POINTS, 2, device=device)
    lane_valid = torch.zeros(N_LANES, device=device)
    lane_valid[0] = 1.0
    lanes[0, :, 0] = torch.linspace(2.0, 30.0, LANE_POINTS, device=device)
    lanes[0, :, 1] = 1.5

    curbs = torch.zeros(2, LANE_POINTS, 2, device=device)
    curb_valid = torch.zeros(2, device=device)

    objects = torch.zeros(N_OBJECTS, OBJECT_FEAT, device=device)
    objects[0, :6] = torch.tensor([15.0, 0.5, 0.1, 4.5, 1.8, 12.0], device=device)
    object_class = torch.zeros(N_OBJECTS, dtype=torch.long, device=device)
    object_valid = torch.zeros(N_OBJECTS, device=device)
    object_valid[0] = 1.0

    signs = torch.zeros(8, 4, device=device)
    sign_class = torch.zeros(8, dtype=torch.long, device=device)
    sign_state = torch.zeros(8, dtype=torch.long, device=device)
    sign_valid = torch.zeros(8, device=device)

    lane_gt = torch.zeros(LANE_GT_DIM, device=device)
    lane_gt[:-1] = 0.25
    lane_gt[-1] = 1.0
    lane_gt_valid = torch.ones(LANE_GT_DIM, device=device)

    lead_valid = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 0.0], device=device)
    lead_values = torch.zeros(LEAD_K, LEAD_FEAT, device=device)
    lead_values[0] = torch.tensor([20.0, 0.2, 15.0, -0.5], device=device)
    lead_values[1] = torch.tensor([22.0, 0.1, 14.0, -0.5], device=device)
    lead_values[2] = torch.tensor([24.0, 0.0, 13.0, -0.2], device=device)
    # No lead at k=3 -> NaN values must stay masked!
    lead_values[3] = float("nan")
    # Unlabelled horizon at k=4,5 via lead_mask -> NaN values must stay masked!
    lead_values[4] = float("nan")
    lead_values[5] = float("nan")
    lead_mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], device=device)

    return {
        "lanes": lanes,
        "lane_valid": lane_valid,
        "curbs": curbs,
        "curb_valid": curb_valid,
        "objects": objects,
        "object_class": object_class,
        "object_valid": object_valid,
        "signs": signs,
        "sign_class": sign_class,
        "sign_state": sign_state,
        "sign_valid": sign_valid,
        "lane_gt": lane_gt,
        "lane_gt_valid": lane_gt_valid,
        "lead_valid": lead_valid,
        "lead_values": lead_values,
        "lead_mask": lead_mask,
    }


def _check_lead_forecast_loss_masking() -> None:
    assert LEAD_HORIZONS_S == (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
    assert LEAD_K == 6
    assert LEAD_FEAT == 4
    assert LEAD_FEAT_NAMES == ("x_m", "y_m", "v_mps", "a_mps2")

    prob = torch.full((LEAD_K,), 0.6, requires_grad=True)
    mu = torch.zeros((LEAD_K, LEAD_FEAT), requires_grad=True)
    scale = torch.full((LEAD_K, LEAD_FEAT), 0.5, requires_grad=True)

    target_valid = torch.tensor([1.0, 0.0, float("nan"), 1.0, 0.0, 0.0])
    target_values = torch.zeros((LEAD_K, LEAD_FEAT))
    target_values[0] = torch.tensor([18.0, -0.3, 10.0, 0.1])
    target_values[1] = float("nan")  # no lead -> reg masked
    target_values[2] = float("nan")  # unlabelled horizon -> both prob & reg masked
    target_values[3] = float("nan")  # unlabelled horizon -> both prob & reg masked
    target_mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])

    parts = lead_forecast_loss(
        prob, mu, scale, target_valid, target_values, target_mask=target_mask, use_laplace=True
    )
    assert torch.isfinite(parts["total"])
    parts["total"].backward()
    assert torch.isfinite(prob.grad).all()
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(scale.grad).all()
    # Unlabelled horizons (2, 3) get zero prob grad and zero reg grad.
    assert float(prob.grad[2]) == 0.0 and float(prob.grad[3]) == 0.0
    assert float(mu.grad[2].abs().sum()) == 0.0 and float(mu.grad[3].abs().sum()) == 0.0
    # No-lead horizon (1) gets prob grad != 0, reg grad == 0.
    assert float(prob.grad[1]) != 0.0
    assert float(mu.grad[1].abs().sum()) == 0.0
    # Valid lead horizon (0) gets non-zero prob, mu, and scale grads.
    assert float(prob.grad[0]) != 0.0
    assert float(mu.grad[0].abs().sum()) > 0.0
    assert float(scale.grad[0].abs().sum()) > 0.0


def _check_scene_net_opt_in_and_8cam() -> None:
    torch.manual_seed(0)
    net = SceneNet(laplace_uncert=True, lead_forecast=True)
    net.eval()
    assert net.cams == tuple(STRIP_ORDER) and len(net.cams) == 8
    assert net.laplace_uncert is True and net.lead_forecast is True

    # Overhead check: adding both opt-in heads must stay lightweight (< 250k params).
    base_params = architecture_parameter_count()
    opt_params = count_module_parameters(net)
    added = opt_params - base_params
    assert 0 < added < 250_000, f"unexpected param overhead: {added}"

    strip = torch.zeros(1, 3, CANVAS_H, CANVAS_W, dtype=torch.float32)
    state = net.initial_state(batch=1)
    pred, _st = net(strip, 0.1, state)

    assert pred.lanes_scale is not None and tuple(pred.lanes_scale.shape) == (N_LANES, LANE_POINTS, 2)
    assert pred.lane_gt_scale is not None and tuple(pred.lane_gt_scale.shape) == (LANE_GT_DIM - 1,)
    assert pred.objects_scale is not None and tuple(pred.objects_scale.shape) == (N_OBJECTS, OBJECT_FEAT)
    assert pred.lead_prob is not None and tuple(pred.lead_prob.shape) == (LEAD_K,)
    assert pred.lead_mu is not None and tuple(pred.lead_mu.shape) == (LEAD_K, LEAD_FEAT)
    assert pred.lead_scale is not None and tuple(pred.lead_scale.shape) == (LEAD_K, LEAD_FEAT)

    for t in (pred.lanes_scale, pred.lane_gt_scale, pred.objects_scale, pred.lead_scale):
        td = t.detach()
        assert float(td.min()) >= LAPLACE_MIN_SCALE - 1e-9
        assert float(td.max()) <= LAPLACE_MAX_SCALE + 1e-9
    lp = pred.lead_prob.detach()
    assert float(lp.min()) > 0.0 and float(lp.max()) < 1.0

    # All 8 cameras feed the shared GRU -> perturbing ANY sector changes lead_mu.
    base_lead = pred.lead_mu.detach().clone()
    with torch.no_grad():
        for sec in SECTORS:
            mod = strip.clone()
            mod[:, :, :, sec.x0 : sec.x1] = 0.8
            p_mod, _ = net(mod, 0.1, net.initial_state(batch=1))
            diff = float((p_mod.lead_mu - base_lead).abs().max())
            assert diff > 1e-6, f"sector {sec.cam_id} did not affect lead_mu (diff={diff})"

    # forward_window + train_prediction_at preserve all new fields.
    win_strips = torch.zeros(1, 2, 3, CANVAS_H, CANVAS_W, dtype=torch.float32)
    win_dts = torch.full((1, 2), 0.1, dtype=torch.float32)
    pred_w, _, _ = net.forward_window(win_strips, win_dts, net.initial_state(batch=1))
    assert tuple(pred_w.lanes_scale.shape) == (2, N_LANES, LANE_POINTS, 2)
    assert tuple(pred_w.lead_mu.shape) == (2, LEAD_K, LEAD_FEAT)
    sliced = train_prediction_at(pred_w, 1)
    assert tuple(sliced.lanes_scale.shape) == (N_LANES, LANE_POINTS, 2)
    assert tuple(sliced.lead_mu.shape) == (LEAD_K, LEAD_FEAT)

    # Full scene_loss backprop with laplace_uncert=True + lead_forecast targets.
    net.train()
    pred_tr, _ = net(strip, 0.1, net.initial_state(batch=1))
    tgt = _dummy_targets(strip.device)
    losses = scene_loss(pred_tr, tgt, laplace_uncert=True, lead_weight=1.0)
    assert torch.isfinite(losses["total"])
    assert float(losses["lead_forecast"].detach()) > 0.0
    losses["total"].backward()

    for head_name in ("lane_scale_head", "lane_gt_scale_head", "object_scale_head", "lead_forecast_head"):
        head = getattr(net, head_name)
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
        assert float(head.weight.grad.abs().sum()) > 0.0, f"zero grad on {head_name}"


def _check_default_off_invariance() -> None:
    torch.manual_seed(7)
    net_a = SceneNet()
    torch.manual_seed(7)
    net_b = SceneNet(laplace_uncert=False, lead_forecast=False)
    net_a.eval()
    net_b.eval()

    assert net_a.laplace_uncert is False and net_a.lead_forecast is False
    assert count_module_parameters(net_a) == architecture_parameter_count()
    assert list(net_a.state_dict().keys()) == list(net_b.state_dict().keys())
    for forbidden in ("lane_scale_head", "lane_gt_scale_head", "object_scale_head", "lead_forecast_head"):
        assert not hasattr(net_a, forbidden), f"default net should not have {forbidden}"

    # OUTPUT_FIELDS & LOSS_TERMS untouched.
    assert "lanes_scale" not in OUTPUT_FIELDS and "lead_mu" not in OUTPUT_FIELDS
    assert "lead_forecast" not in LOSS_TERMS

    strip = torch.randn(1, 3, CANVAS_H, CANVAS_W, dtype=torch.float32).clamp(0.0, 1.0)
    pred_a, st_a = net_a(strip, 0.1, net_a.initial_state(batch=1))
    pred_b, st_b = net_b(strip, 0.1, net_b.initial_state(batch=1))

    for field in OUTPUT_FIELDS:
        assert torch.equal(getattr(pred_a, field), getattr(pred_b, field)), f"mismatch on {field}"
    assert torch.equal(st_a.h, st_b.h)
    for opt_field in ("lanes_scale", "lane_gt_scale", "objects_scale", "lead_prob", "lead_mu", "lead_scale"):
        assert getattr(pred_a, opt_field) is None

    tgt = _dummy_targets(strip.device)
    loss_a = scene_loss(pred_a, tgt)
    loss_b = scene_loss(pred_b, tgt, laplace_uncert=False)
    assert torch.equal(loss_a["total"], loss_b["total"])
    assert float(loss_a["lead_forecast"]) == 0.0

    # CLI flags default OFF and parse cleanly when enabled.
    args_def = build_parser().parse_args([])
    assert args_def.laplace_uncert is False
    assert args_def.lead_forecast is False
    args_on = build_parser().parse_args(["--laplace-uncert", "--lead-forecast"])
    assert args_on.laplace_uncert is True
    assert args_on.lead_forecast is True


def main() -> int:
    torch.set_num_threads(1)
    _check_laplace_scale()
    _check_laplace_nll_math_and_grads()
    _check_laplace_nll_mask_and_nan_safety()
    _check_confidence_calibration()
    _check_lead_forecast_loss_masking()
    _check_scene_net_opt_in_and_8cam()
    _check_default_off_invariance()
    print("test_laplace_uncertainty: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
