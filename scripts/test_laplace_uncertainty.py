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
from typing import Any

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
    assert "lead_forecast" not in loss_a, "default-OFF scene_loss must omit opt-in lead_forecast key"

    # CLI flags default OFF and parse cleanly when enabled.
    args_def = build_parser().parse_args([])
    assert args_def.laplace_uncert is False
    assert args_def.lead_forecast is False
    args_on = build_parser().parse_args(["--laplace-uncert", "--lead-forecast"])
    assert args_on.laplace_uncert is True
    assert args_on.lead_forecast is True




def _check_masked_nonfinite_mu_and_scale() -> None:
    """Masked-out non-finite mu/scale must not leak NaN; active ones must stay NaN."""
    for positive in (False, True):
        mu = torch.tensor([1.0, float("nan"), float("inf")], dtype=torch.float32, requires_grad=True)
        sc = torch.tensor([0.5, float("nan"), float("-inf")], dtype=torch.float32, requires_grad=True)
        tgt = torch.tensor([1.5, 0.0, 0.0], dtype=torch.float32)
        mask = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

        loss = laplace_nll(mu, sc, tgt, mask=mask, scale_is_positive=positive)
        assert torch.isfinite(loss), f"masked non-finite mu/scale leaked into loss (positive={positive})"
        loss.backward()
        assert mu.grad is not None and torch.isfinite(mu.grad).all(), f"mu.grad NaN leak: {mu.grad}"
        assert sc.grad is not None and torch.isfinite(sc.grad).all(), f"scale.grad NaN leak: {sc.grad}"
        assert float(mu.grad[1]) == 0.0 and float(mu.grad[2]) == 0.0
        assert float(sc.grad[1]) == 0.0 and float(sc.grad[2]) == 0.0
        assert float(mu.grad[0]) != 0.0

        # Active (masked-in) NaN in mu or scale must NOT be silently hidden.
        mu_bad = torch.tensor([float("nan"), 0.0], dtype=torch.float32)
        sc_ok = torch.tensor([0.5, 0.5], dtype=torch.float32)
        tgt2 = torch.tensor([0.0, 0.0], dtype=torch.float32)
        mask2 = torch.tensor([1.0, 0.0], dtype=torch.float32)
        assert torch.isnan(laplace_nll(mu_bad, sc_ok, tgt2, mask=mask2, scale_is_positive=positive))

        mu_ok = torch.tensor([0.0, 0.0], dtype=torch.float32)
        sc_bad = torch.tensor([float("nan"), 0.5], dtype=torch.float32)
        assert torch.isnan(laplace_nll(mu_ok, sc_bad, tgt2, mask=mask2, scale_is_positive=positive))


def _check_epoch_ckpt_roundtrip() -> None:
    """epoch_ckpt.build_net + load_into_net round-trips all flag combinations cleanly."""
    import tempfile
    from pathlib import Path as _Path

    from python.train.epoch_ckpt import build_net, load_epoch_ckpt, load_into_net, write_epoch_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = _Path(tmp)
        for idx, (lap, lead) in enumerate(((False, False), (True, False), (False, True), (True, True))):
            torch.manual_seed(100 + idx)
            net = SceneNet(scale=0.25, laplace_uncert=lap, lead_forecast=lead).eval()
            meta = {
                "epoch": 1,
                "step": 10,
                "run": f"rt_{idx}",
                "scale": 0.25,
                "backbone": "scratch",
                **({"laplace_uncert": True} if lap else {}),
                **({"lead_forecast": True} if lead else {}),
            }
            ckpt_path = tmp_dir / f"rt_{idx}_e001_s000010.npz"
            weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            write_epoch_ckpt(ckpt_path, weights, meta, min_free_bytes=0)
            loaded = load_epoch_ckpt(ckpt_path)

            # 1) Normal load with meta + weights
            rebuilt = build_net(loaded["meta"], loaded["weights"]).eval()
            load_into_net(rebuilt, loaded["weights"])
            assert bool(rebuilt.laplace_uncert) is lap
            assert bool(rebuilt.lead_forecast) is lead

            strip = torch.randn(1, 3, net.canvas_h, net.canvas_w, dtype=torch.float32).clamp(0.0, 1.0)
            with torch.no_grad():
                p1, _ = net(strip, 0.1, net.initial_state(batch=1))
                p2, _ = rebuilt(strip, 0.1, rebuilt.initial_state(batch=1))
            assert torch.equal(p1.lanes, p2.lanes)
            if lap:
                assert torch.equal(p1.lanes_scale, p2.lanes_scale)
                assert torch.equal(p1.lane_gt_scale, p2.lane_gt_scale)
                assert torch.equal(p1.objects_scale, p2.objects_scale)
            else:
                assert p2.lanes_scale is None
            if lead:
                assert torch.equal(p1.lead_prob, p2.lead_prob)
                assert torch.equal(p1.lead_mu, p2.lead_mu)
                assert torch.equal(p1.lead_scale, p2.lead_scale)
            else:
                assert p2.lead_prob is None

            # 2) Legacy fallback: meta omits flags, weights alone trigger detection
            stripped_meta = {k: v for k, v in loaded["meta"].items() if k not in ("laplace_uncert", "lead_forecast")}
            rebuilt_legacy = build_net(stripped_meta, loaded["weights"]).eval()
            load_into_net(rebuilt_legacy, loaded["weights"])
            assert bool(rebuilt_legacy.laplace_uncert) is lap
            assert bool(rebuilt_legacy.lead_forecast) is lead

        # 3) Non-scratch backbone with laplace/lead meta raises ValueError
        for bad_meta in (
            {"backbone": "resnet18", "laplace_uncert": True},
            {"backbone": "resnet18", "lead_forecast": True},
        ):
            try:
                build_net(bad_meta)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {bad_meta}")


def _check_attach_lead_targets_and_loss() -> None:
    """attach_lead_targets extracts real multi-horizon lead labels and drives scene_loss."""
    from python.train.laplace_loss import attach_lead_targets
    from python.train.scene_net import labels_for_row

    # 12s clip at 1 Hz: lead vehicle in lane from t=0..6s (v=10 + 0.5*t), clear at t=8..10s,
    # out-of-lane car at x=4.0m (must be ignored), plus an off-tick traffic:null at t=5.5s.
    state_rows = []
    for t in range(11):
        objs = [{"cls": "car", "x": 4.0, "y": 15.0, "yaw": 0.0, "speed_mps": 12.0}]  # out of lane
        if t <= 6:
            v = 10.0 + 0.5 * t
            objs.append({"cls": "car", "id": "far", "x": -0.3, "y": 45.0 + t * 2.0, "yaw": 0.0, "speed_mps": v + 5.0})
            objs.append({"cls": "car", "id": "near", "x": 0.2, "y": 20.0 + t * 2.0, "yaw": 0.0, "speed_mps": v})
        state_rows.append({"t": float(t), "source_root": "clip_a", "tech": {"objects": objs}})
    state_rows.append({"t": 5.5, "source_root": "clip_a", "traffic": None})

    train_rows = [dict(state_rows[0]), dict(state_rows[4])]
    counts = attach_lead_targets(state_rows, train_rows)
    assert counts["rows"] == 2
    assert counts["valid_horizons"] > 0
    assert counts["positive_horizons"] > 0

    # Row at t=0: horizons 0,2,4,6 -> lead_valid=1; horizons 8,10 -> lead_valid=0 (clear).
    r0 = train_rows[0]
    assert np.allclose(r0["lead_valid"][:4], 1.0)
    assert np.allclose(r0["lead_valid"][4:], 0.0)
    assert abs(float(r0["lead_values"][0, 0]) - 0.2) < 1e-5
    assert abs(float(r0["lead_values"][0, 1]) - 20.0) < 1e-5
    assert abs(float(r0["lead_values"][0, 2]) - 10.0) < 1e-5
    assert abs(float(r0["lead_values"][0, 3]) - 0.5) < 1e-3  # dv/dt = 0.5 m/s^2
    assert float(r0["lead_mask"][0, 3]) == 1.0

    # Row at t=4: horizons 0,2 (t=4,6) -> 1; horizons 4,6 (t=8,10) -> 0; horizons 8,10 (t=12,14) -> NaN.
    r4 = train_rows[1]
    assert np.allclose(r4["lead_valid"][:2], 1.0)
    assert np.allclose(r4["lead_valid"][2:4], 0.0)
    assert np.isnan(r4["lead_valid"][4:]).all()

    # Flows through labels_for_row -> scene_loss with finite, non-zero gradient.
    lbl = labels_for_row(r0)
    assert "lead_valid" in lbl and "lead_values" in lbl and "lead_mask" in lbl
    # QC-masked row zeroes/NaNs lead labels.
    r0_qc = dict(r0, clip_qc_masked=True)
    lbl_qc = labels_for_row(r0_qc)
    assert np.isnan(lbl_qc["lead_valid"]).all()
    assert float(lbl_qc["lead_mask"].sum()) == 0.0

    torch.manual_seed(7)
    net = SceneNet(scale=0.25, laplace_uncert=True, lead_forecast=True)
    strip = torch.randn(1, 3, net.canvas_h, net.canvas_w, dtype=torch.float32).clamp(0.0, 1.0)
    pred, _ = net(strip, 0.1, net.initial_state(batch=1))
    tgt = _dummy_targets(strip.device)
    tgt["lead_valid"] = torch.from_numpy(lbl["lead_valid"]).unsqueeze(0)
    tgt["lead_values"] = torch.from_numpy(lbl["lead_values"]).unsqueeze(0)
    tgt["lead_mask"] = torch.from_numpy(lbl["lead_mask"]).unsqueeze(0)
    losses = scene_loss(pred, tgt, laplace_uncert=True)
    assert "lead_forecast" in losses
    assert torch.isfinite(losses["lead_forecast"]) and float(losses["lead_forecast"].detach()) > 0.0
    losses["lead_forecast"].backward()
    assert net.lead_forecast_head.weight.grad is not None
    assert float(net.lead_forecast_head.weight.grad.abs().sum()) > 0.0




def _check_mutant_killers() -> None:
    """Targeted invariants killing mask-mean, split-channel, lead-reg, and pause_arch mutants."""
    # M4: mean reduction divides by VALID element count, not total element count.
    mu = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    sc = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
    tgt = torch.tensor([1.5, 0.0, 0.0, 0.0], dtype=torch.float32)
    mask = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    mean_loss = laplace_nll(mu, sc, tgt, mask=mask, scale_is_positive=True, reduction="mean")
    expected_single = math.log(2.0 * 0.5) + abs(1.5 - 1.0) / 0.5
    assert abs(float(mean_loss) - expected_single) < 1e-6, f"mean divided by wrong count: {mean_loss} vs {expected_single}"

    from python.train.laplace_loss import LEAD_HEAD_DIM, split_lead_head

    # M6: split_lead_head channel order is [logit, mu(4), raw_scale(4)] per horizon.
    raw = torch.zeros(1, LEAD_HEAD_DIM, dtype=torch.float32)
    raw_view = raw.view(1, LEAD_K, 1 + 2 * LEAD_FEAT)
    raw_view[:, :, 0] = 1.25
    raw_view[:, :, 1 : 1 + LEAD_FEAT] = torch.tensor([10.0, 20.0, 30.0, 40.0])
    raw_view[:, :, 1 + LEAD_FEAT :] = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    prob, lmu, lsc = split_lead_head(raw)
    assert torch.allclose(prob, torch.sigmoid(raw_view[:, :, 0]), atol=1e-6)
    assert torch.allclose(lmu, raw_view[:, :, 1 : 1 + LEAD_FEAT], atol=1e-6)
    assert torch.allclose(lsc, laplace_scale(raw_view[:, :, 1 + LEAD_FEAT :]), atol=1e-6)

    # M7: lead_forecast_loss regression ignores horizons where target_valid == 0 (no lead).
    p_in = torch.full((LEAD_K,), 0.5, dtype=torch.float32)
    m_base = torch.zeros((LEAD_K, LEAD_FEAT), dtype=torch.float32, requires_grad=True)
    s_in = torch.full((LEAD_K, LEAD_FEAT), 0.5, dtype=torch.float32)
    tv = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    tval_a = torch.zeros((LEAD_K, LEAD_FEAT), dtype=torch.float32)
    tval_b = tval_a.clone()
    tval_b[1:] = 999.0
    reg_a = lead_forecast_loss(p_in, m_base, s_in, tv, tval_a)["lead_reg"]
    reg_b = lead_forecast_loss(p_in, m_base, s_in, tv, tval_b)["lead_reg"]
    assert torch.equal(reg_a, reg_b), f"no-lead horizons leaked into reg loss: {reg_a} vs {reg_b}"
    reg_b.backward()
    assert m_base.grad is not None and float(m_base.grad[1:].abs().sum()) == 0.0

    # M14: pause_arch tags opt-in laplace / lead heads cleanly while default stays None.
    assert getattr(SceneNet(scale=0.25), "pause_arch", None) is None
    assert ":laplace_uncert=1" in str(getattr(SceneNet(scale=0.25, laplace_uncert=True), "pause_arch", ""))
    assert ":lead_forecast=" in str(getattr(SceneNet(scale=0.25, lead_forecast=True), "pause_arch", ""))




def _check_lead_targets_round2_invariants() -> None:
    """Clear-horizon presence BCE grad, same-vehicle accel guard, and session grouping."""
    from python.train.laplace_loss import attach_lead_targets

    # (a) Clear (no-lead) horizons must produce NONZERO presence gradient and ZERO reg gradient;
    #     tail (NaN) horizons must produce ZERO presence and ZERO reg gradient.
    state_rows = [
        {"t": 0.0, "source_root": "c1", "tech": {"objects": []}},
        {"t": 2.0, "source_root": "c1", "tech": {"objects": []}},
        {"t": 4.0, "source_root": "c1", "tech": {"objects": []}},
    ]
    train_rows = [dict(state_rows[0])]
    attach_lead_targets(state_rows, train_rows)
    r = train_rows[0]
    # Horizons 0,1,2 (t=0,2,4) are observed clear -> lead_valid=0, lead_mask=1; horizons 3,4,5 (t=6,8,10) -> NaN, mask=0.
    assert np.allclose(r["lead_valid"][:3], 0.0)
    assert np.allclose(r["lead_mask"][:3], 1.0)
    assert np.isnan(r["lead_valid"][3:]).all()
    assert float(r["lead_mask"][3:].sum()) == 0.0

    prob = torch.full((LEAD_K,), 0.6, dtype=torch.float32, requires_grad=True)
    lmu = torch.zeros((LEAD_K, LEAD_FEAT), dtype=torch.float32, requires_grad=True)
    lsc = torch.full((LEAD_K, LEAD_FEAT), 0.5, dtype=torch.float32, requires_grad=True)
    parts = lead_forecast_loss(
        prob,
        lmu,
        lsc,
        torch.from_numpy(r["lead_valid"]),
        torch.from_numpy(r["lead_values"]),
        target_mask=torch.from_numpy(r["lead_mask"]),
        use_laplace=True,
    )
    assert float(parts["lead_prob"].detach()) > 0.0
    assert float(parts["lead_reg"].detach()) == 0.0
    parts["total"].backward()
    assert prob.grad is not None
    assert (prob.grad[:3] > 0.0).all(), f"clear horizons got zero presence grad: {prob.grad}"
    assert torch.equal(prob.grad[3:], torch.zeros(3)), f"tail NaN horizons leaked grad: {prob.grad}"
    assert lmu.grad is not None and float(lmu.grad.abs().sum()) == 0.0
    assert lsc.grad is not None and float(lsc.grad.abs().sum()) == 0.0

    # (b) Switching lead vehicles (by id OR by impossible accel/jump) must mask out a_mps2.
    sw_id = [
        {"t": 0.0, "session": "sw1", "tech": {"objects": [{"id": "A", "cls": "car", "x": 0.0, "y": 20.0, "yaw": 0.0, "speed_mps": 10.0}]}},
        {"t": 1.0, "session": "sw1", "tech": {"objects": [{"id": "B", "cls": "car", "x": 0.0, "y": 22.0, "yaw": 0.0, "speed_mps": 12.0}]}},
    ]
    out_id = [dict(sw_id[0])]
    attach_lead_targets(sw_id, out_id)
    assert float(out_id[0]["lead_mask"][0, 3]) == 0.0, "different vehicle id must mask out accel"

    sw_jump = [
        {"t": 0.0, "session": "sw2", "tech": {"objects": [{"cls": "car", "x": 0.0, "y": 20.0, "yaw": 0.0, "speed_mps": 5.0}]}},
        {"t": 1.0, "session": "sw2", "tech": {"objects": [{"cls": "car", "x": 0.0, "y": 25.0, "yaw": 0.0, "speed_mps": 25.0}]}},
    ]
    out_jump = [dict(sw_jump[0])]
    attach_lead_targets(sw_jump, out_jump)
    assert float(out_jump[0]["lead_mask"][0, 3]) == 0.0, "20 m/s^2 lead switch must mask out accel"

    # (c) Overlapping-t sessions without source_root must not mix.
    sess_rows = [
        {"t": 0.0, "session": "s1", "tech": {"objects": [{"cls": "car", "x": 0.0, "y": 15.0, "yaw": 0.0, "speed_mps": 10.0}]}},
        {"t": 2.0, "session": "s1", "tech": {"objects": [{"cls": "car", "x": 0.0, "y": 17.0, "yaw": 0.0, "speed_mps": 10.0}]}},
        {"t": 0.0, "session": "s2", "tech": {"objects": []}},
        {"t": 2.0, "session": "s2", "tech": {"objects": []}},
    ]
    q = [dict(sess_rows[0]), dict(sess_rows[2])]
    attach_lead_targets(sess_rows, q)
    assert np.allclose(q[0]["lead_valid"][:2], 1.0)
    assert np.allclose(q[1]["lead_valid"][:2], 0.0)


def _check_lead_targets_round3_invariants() -> None:
    """Segment-free clip grouping, N5 jump guard, packed-slot ID pairing, and no slot-name IDs."""
    from python.train.laplace_loss import _extract_item_vid, _row_clip_key, _row_lead_state, attach_lead_targets

    def _car(y: float, v: float, x: float = 0.0, **extra: Any) -> dict[str, Any]:
        return {"cls": "car", "x": x, "y": y, "yaw": 0.0, "speed_mps": v, **extra}

    # (1) `segment` is a map-segment label: one continuous recording that crosses a
    #     segment boundary must stay one clip and keep lead targets across the transition.
    seg_rows = [
        {"t": float(t), "source_root": "rec_c", "segment": "west_coast_usa#0" if t < 4 else "west_coast_usa#1",
         "tech": {"objects": [_car(20.0 + 2.0 * t, 10.0, id="L")]}}
        for t in range(0, 11, 2)
    ]
    assert _row_clip_key(seg_rows[0]) == _row_clip_key(seg_rows[-1]), "segment transition split one recording"
    seg_train = [dict(seg_rows[0]), dict(seg_rows[1])]
    attach_lead_targets(seg_rows, seg_train)
    # t=0 -> horizons t=0..10 all in range; t=2 -> t=2..10 in range.
    assert np.allclose(seg_train[0]["lead_valid"], 1.0), f"lead targets lost across segment: {seg_train[0]['lead_valid']}"
    assert np.allclose(seg_train[1]["lead_valid"][:5], 1.0), f"lead targets lost across segment: {seg_train[1]['lead_valid']}"
    assert np.allclose(seg_train[0]["lead_mask"][:, :3], 1.0)
    # Rows without source_root but with a frame path also stay grouped across segments.
    path_rows = [dict(r, strip=f"clips/rec_c/strip_{i:03d}.png") for i, r in enumerate(seg_rows)]
    for r in path_rows:
        r.pop("source_root")
    path_train = [dict(path_rows[0])]
    attach_lead_targets(path_rows, path_train)
    assert np.allclose(path_train[0]["lead_valid"], 1.0), f"path-grouped lead targets lost: {path_train[0]['lead_valid']}"

    # (2) N5: same-speed, no-ID lead switch with a position jump. dv/dt == 0 so the |a| <= 12
    #     limit cannot reject it; only the lateral/longitudinal jump guard can.
    for label, x1, y1 in (("longitudinal", 0.0, 45.0), ("lateral", 2.2, 21.0)):
        jump = [
            {"t": 0.0, "session": f"n5_{label}", "tech": {"objects": [_car(20.0, 10.0)]}},
            {"t": 1.0, "session": f"n5_{label}", "tech": {"objects": [_car(y1, 10.0, x=x1)]}},
        ]
        out = [dict(jump[0])]
        attach_lead_targets(jump, out)
        o = out[0]
        assert float(o["lead_valid"][0]) == 1.0
        assert np.allclose(o["lead_mask"][0, :3], 1.0), f"{label}: x/y/v must stay valid"
        assert float(o["lead_mask"][0, 3]) == 0.0, f"{label} same-speed lead switch must mask out accel"
    # Control: continuous same-speed motion without a jump keeps accel (guard is not blanket).
    smooth = [
        {"t": 0.0, "session": "n5_ok", "tech": {"objects": [_car(20.0, 10.0)]}},
        {"t": 1.0, "session": "n5_ok", "tech": {"objects": [_car(30.0, 10.0, x=0.3)]}},
    ]
    out_ok = [dict(smooth[0])]
    attach_lead_targets(smooth, out_ok)
    assert float(out_ok[0]["lead_mask"][0, 3]) == 1.0 and abs(float(out_ok[0]["lead_values"][0, 3])) < 1e-6

    # (3) Vehicle IDs pair with the packed box, not the raw index: a malformed earlier
    #     traffic item is skipped by packing and must not shift IDs onto later vehicles.
    ego = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}

    def _traffic(world_y: float, vid: str, speed: float = 10.0) -> dict[str, Any]:
        return {"id": vid, "name": "gvd_traffic_0", "pos": [0.0, world_y, 0.0], "vel": [0.0, speed, 0.0],
                "dir": [0.0, 1.0, 0.0]}

    skipped_first = [
        {"id": "SKIPPED", "name": "gvd_traffic_9"},  # malformed: no pos -> dropped during packing
        "not-a-dict",
        _traffic(20.0, "A"),
        _traffic(45.0, "B"),
    ]
    st = _row_lead_state({"t": 0.0, "ego": ego, "traffic": skipped_first})
    assert st is not None and st[0] == "lead"
    assert abs(st[1][1] - 20.0) < 1e-4, f"closest lead not selected: {st}"
    assert st[1][3] == "A", f"ID shifted by skipped earlier item: got {st[1][3]!r}, expected 'A'"
    # Same for tech.objects, where an unknown class is skipped during packing.
    st_tech = _row_lead_state({"t": 0.0, "tech": {"objects": [
        {"cls": "not_a_class", "id": "SKIPPED", "x": 0.0, "y": 5.0, "speed_mps": 1.0},
        _car(20.0, 10.0, id="A"),
        _car(45.0, 10.0, id="B"),
    ]}})
    assert st_tech is not None and st_tech[0] == "lead" and st_tech[1][3] == "A", f"tech ID shifted: {st_tech}"
    # End to end: the skipped item carries the NEXT row's lead id, so a shifted lookup would
    # wrongly see "matching" IDs. Row 1 has no skipped item and a different vehicle "C".
    shift_rows = [
        {"t": 0.0, "session": "shift", "ego": ego, "traffic": [
            {"id": "C", "pos": None}, _traffic(20.0, "A")]},
        {"t": 1.0, "session": "shift", "ego": ego, "traffic": [_traffic(22.0, "C", speed=11.0)]},
    ]
    out_shift = [dict(shift_rows[0])]
    attach_lead_targets(shift_rows, out_shift)
    assert float(out_shift[0]["lead_mask"][0, 3]) == 0.0, "A -> C lead switch (with skipped item) must mask accel"
    # Control: same pairing, same vehicle A on both rows -> accel kept and equals dv/dt.
    keep_rows = [
        {"t": 0.0, "session": "keep", "ego": ego, "traffic": [
            {"id": "Z", "pos": None}, _traffic(20.0, "A")]},
        {"t": 1.0, "session": "keep", "ego": ego, "traffic": [_traffic(30.0, "A", speed=11.0)]},
    ]
    out_keep = [dict(keep_rows[0])]
    attach_lead_targets(keep_rows, out_keep)
    assert float(out_keep[0]["lead_mask"][0, 3]) == 1.0, "same vehicle A across skipped item must keep accel"
    assert abs(float(out_keep[0]["lead_values"][0, 3]) - 1.0) < 1e-4

    # (4) `name` holds reusable slot names (gvd_traffic_N) and is not a vehicle ID.
    assert _extract_item_vid({"name": "gvd_traffic_0"}) is None, "slot name treated as vehicle ID"
    assert _extract_item_vid({"name": "gvd_traffic_0", "id": 1092512}) == "1092512"
    for key in ("id", "vid", "track_id", "vehicle_id"):
        assert _extract_item_vid({key: "V7", "name": "gvd_traffic_3"}) == "V7"
    # Slot name reused by a different vehicle must not make the accel guard think it is the same car:
    # here the ID differs, so accel is masked even though both carry name gvd_traffic_0.
    slot_rows = [
        {"t": 0.0, "session": "slot", "tech": {"objects": [_car(20.0, 10.0, id="A", name="gvd_traffic_0")]}},
        {"t": 1.0, "session": "slot", "tech": {"objects": [_car(21.0, 10.5, id="B", name="gvd_traffic_0")]}},
    ]
    out_slot = [dict(slot_rows[0])]
    attach_lead_targets(slot_rows, out_slot)
    assert float(out_slot[0]["lead_mask"][0, 3]) == 0.0
    # Conversely a slot-name change alone (no IDs, smooth kinematics) must not mask accel.
    rename_rows = [
        {"t": 0.0, "session": "rename", "tech": {"objects": [_car(20.0, 10.0, name="gvd_traffic_0")]}},
        {"t": 1.0, "session": "rename", "tech": {"objects": [_car(30.0, 10.5, name="gvd_traffic_1")]}},
    ]
    out_rename = [dict(rename_rows[0])]
    attach_lead_targets(rename_rows, out_rename)
    assert float(out_rename[0]["lead_mask"][0, 3]) == 1.0, "slot-name change wrongly treated as vehicle switch"


def main() -> int:
    torch.set_num_threads(1)
    _check_laplace_scale()
    _check_laplace_nll_math_and_grads()
    _check_laplace_nll_mask_and_nan_safety()
    _check_confidence_calibration()
    _check_lead_forecast_loss_masking()
    _check_scene_net_opt_in_and_8cam()
    _check_default_off_invariance()
    _check_masked_nonfinite_mu_and_scale()
    _check_epoch_ckpt_roundtrip()
    _check_attach_lead_targets_and_loss()
    _check_mutant_killers()
    _check_lead_targets_round2_invariants()
    _check_lead_targets_round3_invariants()
    print("test_laplace_uncertainty: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
