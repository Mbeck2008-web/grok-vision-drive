#!/usr/bin/env python3
"""B25 / P18 PR2: edge-aware, near-field-weighted depth_hires_loss (python/train/depth_hires.py).

Checks:
  test_default_loss_unchanged       edge_near defaults off: loss equals the B24 formula bit for bit
  test_edge_near_matches_reference  opt-in loss equals an independent P18 PR2 reference (value + grads)
  test_near_field_weight            a log error on a GT cell <= 20 m weighs 2.5x the same error beyond 20 m
  test_edge_gradient_matching       smearing a GT depth edge raises the edge_near loss more than the default loss
  test_prior_regularization         +0.03 * mean(delta**2); missing delta is an error
  test_scene_loss_opt_in            scene_loss default is the old loss; depth_edge_near=True uses the new one,
                                    and both per-row slicers carry aux_depth_delta
  test_clip015_band_gradient_share  on a clip015 GT slice the new loss puts more gradient share on near-field
                                    and depth-edge cells than the default loss
  test_scene_loss_prior_gradient_reaches_head  opt-in scene_loss backpropagates the prior term into the head
  test_prior_regularization_no_valid_depth  prior regularization applies when no depth cell is valid
Torch checks skip visibly without torch.
"""
# gvd-ci: requires torch
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gvd_test_env import skip_check  # noqa: E402

_MISSING = []
for _name in ("numpy", "torch"):
    try:
        __import__(_name)
    except ImportError:
        _MISSING.append(_name)
np = sys.modules["numpy"] if "numpy" not in _MISSING else None

FIXTURE = ROOT / "tests" / "fixtures" / "belief_ground_prior" / "clip015_gt_slice.npz"


def _torch():
    try:
        import torch
    except ImportError:
        return None
    torch.set_num_threads(1)
    return torch


def _reference_edge_near(torch, pd, pf, gd, md, gf, mf, delta):
    """Independent transcription of P18 compute_depth_loss_edge_near (C2 branch)."""
    functional = torch.nn.functional
    log_p = torch.log(pd.clamp(min=0.1))
    log_g = torch.log(gd.clamp(min=0.1))
    w = md * (1.0 + 1.5 * (gd <= 20.0).float())
    total = pd.sum() * 0.0
    if (w > 0).any():
        err = functional.smooth_l1_loss(log_p, log_g, reduction="none", beta=0.15)
        total = total + (err * w).sum() / w.sum().clamp(min=1.0)
    grad_loss = pd.sum() * 0.0
    mx = md[:, :, 1:] * md[:, :, :-1]
    my = md[:, 1:, :] * md[:, :-1, :]
    if (mx > 0).any():
        grad_loss = grad_loss + (torch.abs((log_p[:, :, 1:] - log_p[:, :, :-1]) - (log_g[:, :, 1:] - log_g[:, :, :-1])) * mx).sum() / mx.sum().clamp(min=1.0)
    if (my > 0).any():
        grad_loss = grad_loss + (torch.abs((log_p[:, 1:, :] - log_p[:, :-1, :]) - (log_g[:, 1:, :] - log_g[:, :-1, :])) * my).sum() / my.sum().clamp(min=1.0)
    if (md > 0).any():
        lp2 = functional.avg_pool2d(log_p.unsqueeze(1), 2).squeeze(1)
        lg2 = functional.avg_pool2d(log_g.unsqueeze(1), 2).squeeze(1)
        m2 = (functional.avg_pool2d(md.unsqueeze(1), 2).squeeze(1) > 0.75).float()
        mx2 = m2[:, :, 1:] * m2[:, :, :-1]
        my2 = m2[:, 1:, :] * m2[:, :-1, :]
        if (mx2 > 0).any():
            grad_loss = grad_loss + 0.5 * (torch.abs((lp2[:, :, 1:] - lp2[:, :, :-1]) - (lg2[:, :, 1:] - lg2[:, :, :-1])) * mx2).sum() / mx2.sum().clamp(min=1.0)
        if (my2 > 0).any():
            grad_loss = grad_loss + 0.5 * (torch.abs((lp2[:, 1:, :] - lp2[:, :-1, :]) - (lg2[:, 1:, :] - lg2[:, :-1, :])) * my2).sum() / my2.sum().clamp(min=1.0)
    total = total + 0.45 * grad_loss + 0.03 * (delta ** 2).mean()
    far = pd.sum() * 0.0
    if (mf > 0.5).any():
        bce = functional.binary_cross_entropy_with_logits(pf, gf, reduction="none")
        far = 0.5 * (bce * mf).sum() / mf.sum().clamp(min=1.0)
    return total, far


def _scene(torch, seed=0, holes=True):
    """Synthetic 48x64 GT with near road, a far band, a vertical depth edge and invalid holes."""
    g = torch.Generator().manual_seed(seed)
    gd = torch.zeros(2, 48, 64)
    rows = torch.arange(48).float()
    gd[:] = (4.0 + 1.6 * (47 - rows))[None, :, None]
    gd[:, :16] = 60.0
    gd[:, :, 40:] = gd[:, :, 40:] * 2.5  # depth edge at column 40
    md = torch.ones(2, 48, 64)
    if holes:
        md[torch.rand(2, 48, 64, generator=g) < 0.15] = 0.0
        md[1, 20:26, 10:30] = 0.0
    gd = torch.where(md > 0.5, gd, torch.zeros_like(gd))
    pd = (gd.clamp(min=1.0) * torch.exp(0.25 * torch.randn(2, 48, 64, generator=g))).clamp(0.1, 245.0)
    pf = torch.randn(2, 48, 64, generator=g)
    gf = (torch.rand(2, 48, 64, generator=g) > 0.8).float()
    mf = torch.maximum(md, gf)
    delta = 0.7 * torch.randn(2, 1, 48, 64, generator=g)
    return pd, pf, {"aux_depth": gd, "aux_depth_valid": md, "aux_depth_far": gf, "aux_depth_far_valid": mf}, delta


def test_default_loss_unchanged() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_default_loss_unchanged", "torch not installed")
        return
    import inspect

    from python.train.depth_hires import depth_hires_loss

    sig = inspect.signature(depth_hires_loss)
    assert sig.parameters["edge_near"].default is False, "edge_near must default to False"
    assert sig.parameters["delta"].default is None
    functional = torch.nn.functional
    for seed, holes in ((0, True), (1, False), (2, True)):
        pd, pf, tgt, delta = _scene(torch, seed, holes)
        gd, md = tgt["aux_depth"], tgt["aux_depth_valid"]
        gf, mf = tgt["aux_depth_far"], tgt["aux_depth_far_valid"]
        err = functional.smooth_l1_loss(torch.log(pd.clamp(min=0.1)), torch.log(gd.clamp(min=0.1)), reduction="none")
        want_d = (err * md).sum() / md.sum().clamp(min=1.0)
        bce = functional.binary_cross_entropy_with_logits(pf, gf, reduction="none")
        want_f = 0.5 * (bce * mf).sum() / mf.sum().clamp(min=1.0)
        for kw in ({}, {"edge_near": False}, {"edge_near": False, "delta": delta}):
            d, f = depth_hires_loss(pd, pf, tgt, **kw)
            assert torch.equal(d, want_d), (seed, kw, float((d).detach()), float((want_d).detach()))
            assert torch.equal(f, want_f), (seed, kw)
    # no valid depth cells: zero depth term on the default path
    pd, pf, tgt, _ = _scene(torch, 3)
    tgt = dict(tgt, aux_depth_valid=torch.zeros_like(tgt["aux_depth_valid"]))
    d, _ = depth_hires_loss(pd, pf, tgt)
    assert float((d).detach()) == 0.0
    print("default loss unchanged: edge_near default False, bit-equal to the B24 smooth-L1 + far BCE OK")


def test_edge_near_matches_reference() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_edge_near_matches_reference", "torch not installed")
        return
    from python.train.depth_hires import depth_hires_loss

    for seed, holes in ((0, True), (1, False), (4, True)):
        pd, pf, tgt, delta = _scene(torch, seed, holes)
        a = pd.clone().requires_grad_(True)
        b = pd.clone().requires_grad_(True)
        da = delta.clone().requires_grad_(True)
        db = delta.clone().requires_grad_(True)
        fa = pf.clone().requires_grad_(True)
        fb = pf.clone().requires_grad_(True)
        d, f = depth_hires_loss(a, fa, tgt, edge_near=True, delta=da)
        rd, rf = _reference_edge_near(torch, b, fb, tgt["aux_depth"], tgt["aux_depth_valid"],
                                      tgt["aux_depth_far"], tgt["aux_depth_far_valid"], db)
        assert abs(float(d.detach()) - float(rd.detach())) < 1e-6, (seed, float(d.detach()), float(rd.detach()))
        assert abs(float(f.detach()) - float(rf.detach())) < 1e-6, (seed, float(f.detach()), float(rf.detach()))
        go = torch.autograd.grad(d + f, [a, fa, da])
        gr = torch.autograd.grad(rd + rf, [b, fb, db])
        for x, y in zip(go, gr):
            assert torch.allclose(x, y, atol=1e-6, rtol=1e-5), seed
        d0, _ = depth_hires_loss(pd, pf, tgt)
        assert abs(float(d.detach()) - float(d0.detach())) > 1e-3, "edge_near loss must differ from the default loss"
    # 4-D inputs (B, 1, H, W) as produced by the head
    pd, pf, tgt, delta = _scene(torch, 5)
    t4 = {k: v.unsqueeze(1) for k, v in tgt.items()}
    d3, f3 = depth_hires_loss(pd, pf, tgt, edge_near=True, delta=delta)
    d4, f4 = depth_hires_loss(pd.unsqueeze(1), pf.unsqueeze(1), t4, edge_near=True, delta=delta)
    assert abs(float((d3).detach()) - float((d4).detach())) < 1e-6 and abs(float((f3).detach()) - float((f4).detach())) < 1e-6
    print("edge_near loss equals the P18 PR2 reference (value and gradients) OK")


def test_near_field_weight() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_near_field_weight", "torch not installed")
        return
    from python.train.depth_hires import depth_hires_loss

    def loss_with_error(gt_value, log_err, edge_near):
        gd = torch.full((1, 48, 64), float(gt_value))
        md = torch.zeros(1, 48, 64)
        md[0, 30, 30] = 1.0  # one valid cell; flat GT so gradient matching sees no GT gradient
        pd = gd.clone()
        pd[0, 30, 30] = gt_value * math.exp(log_err)
        z = torch.zeros(1, 48, 64)
        tgt = {"aux_depth": gd, "aux_depth_valid": md, "aux_depth_far": z, "aux_depth_far_valid": z}
        d, _ = depth_hires_loss(pd, z, tgt, edge_near=edge_near, delta=torch.zeros(1, 1, 48, 64))
        return float((d).detach())

    e = 0.1  # below beta 0.15 and below 1.0: quadratic region of smooth-L1
    near = loss_with_error(10.0, e, True)
    at20 = loss_with_error(20.0, e, True)
    far = loss_with_error(30.0, e, True)
    # weighted mean: the single cell's weight cancels, so compare against the unweighted smooth-L1 value
    base = 0.5 * e * e / 0.15
    assert abs(near - base) < 1e-6, (near, base)
    assert abs(at20 - base) < 1e-6, (at20, base)  # gd <= 20 m is near
    assert abs(far - base) < 1e-6, (far, base)
    # two cells, one near and one far, same log error: near contributes 2.5 / 3.5 of the weighted mean
    gd = torch.full((1, 48, 64), 30.0)
    gd[0, 40, :] = 10.0
    md = torch.zeros(1, 48, 64)
    md[0, 40, 10] = 1.0
    md[0, 10, 10] = 1.0
    z = torch.zeros(1, 48, 64)
    tgt = {"aux_depth": gd, "aux_depth_valid": md, "aux_depth_far": z, "aux_depth_far_valid": z}
    pd_near = gd.clone()
    pd_near[0, 40, 10] *= math.exp(0.3)
    pd_far = gd.clone()
    pd_far[0, 10, 10] *= math.exp(0.3)
    dn, _ = depth_hires_loss(pd_near, z, tgt, edge_near=True, delta=z)
    df, _ = depth_hires_loss(pd_far, z, tgt, edge_near=True, delta=z)
    ratio = float((dn).detach()) / float((df).detach())
    assert abs(ratio - 2.5) < 1e-4, ratio
    d0n, _ = depth_hires_loss(pd_near, z, tgt)
    d0f, _ = depth_hires_loss(pd_far, z, tgt)
    assert abs(float((d0n).detach()) / float((d0f).detach()) - 1.0) < 1e-4, "default loss must weigh near and far equally"
    print(f"near-field weight: near/far loss ratio {ratio:.4f} (want 2.5), default ratio 1.0 OK")


def test_edge_gradient_matching() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_edge_gradient_matching", "torch not installed")
        return
    import torch.nn.functional as functional

    from python.train.depth_hires import depth_hires_loss

    gd = torch.full((1, 48, 64), 8.0)
    gd[:, :, 32:] = 40.0  # sharp depth edge
    md = torch.ones(1, 48, 64)
    z = torch.zeros(1, 48, 64)
    tgt = {"aux_depth": gd, "aux_depth_valid": md, "aux_depth_far": z, "aux_depth_far_valid": z}
    sharp = gd.clone()
    smear = torch.exp(functional.avg_pool2d(torch.log(gd).unsqueeze(1), 5, stride=1, padding=2)).squeeze(1)
    ls, _ = depth_hires_loss(sharp, z, tgt, edge_near=True, delta=z)
    lm, _ = depth_hires_loss(smear, z, tgt, edge_near=True, delta=z)
    assert float((ls).detach()) < 1e-6, float((ls).detach())
    # gradient-matching part alone: remove the per-cell term by comparing with a copy that has the
    # same per-cell errors but no smeared transition is not possible, so check the term directly:
    # a prediction equal to GT has zero grad loss; the smeared one must pay > 0 beyond its cell term.
    log_p = torch.log(smear)
    log_g = torch.log(gd)
    cell = functional.smooth_l1_loss(log_p, log_g, reduction="none", beta=0.15)
    w = 1.0 + 1.5 * (gd <= 20.0).float()
    cell_term = float((cell * w).sum() / w.sum())
    extra = float((lm).detach()) - cell_term
    assert extra > 1e-3, (float((lm).detach()), cell_term)
    # second scale matters: a medium-scale slope error is penalised at 2x pooled resolution too
    d0s, _ = depth_hires_loss(sharp, z, tgt)
    assert float((d0s).detach()) == 0.0
    print(f"edge gradient matching: smeared edge pays {extra:.5f} beyond its per-cell term OK")


def test_prior_regularization() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_prior_regularization", "torch not installed")
        return
    from python.train.depth_hires import depth_hires_loss

    pd, pf, tgt, delta = _scene(torch, 7)
    d0, f0 = depth_hires_loss(pd, pf, tgt, edge_near=True, delta=torch.zeros_like(delta))
    d1, f1 = depth_hires_loss(pd, pf, tgt, edge_near=True, delta=delta)
    want = 0.03 * float((delta ** 2).mean())
    assert abs((float((d1).detach()) - float((d0).detach())) - want) < 1e-6, (float((d1).detach()) - float((d0).detach()), want)
    assert torch.equal(f0, f1)
    try:
        depth_hires_loss(pd, pf, tgt, edge_near=True)
    except ValueError as exc:
        assert "delta" in str(exc)
    else:
        raise AssertionError("edge_near without delta must raise")
    # default path ignores delta entirely
    a, _ = depth_hires_loss(pd, pf, tgt)
    b, _ = depth_hires_loss(pd, pf, tgt, delta=delta)
    assert torch.equal(a, b)
    print(f"prior regularization adds {want:.6f} = 0.03*mean(delta^2); missing delta raises OK")


def _depth_net(torch):
    from python.train.scene_net import SceneNet

    torch.manual_seed(0)
    net = SceneNet(cams=None, scale=0.25, cam_age=True, ctl=True, cond_dim=1, plan_head=True,
                   aux_sensors=True, depth_hires=True, stem_channels=(16, 24, 32, 48), gru_hidden=128)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(3)
        head = net.depth_hires_head
        head.out.weight.copy_(0.3 * torch.randn(head.out.weight.shape, generator=gen))
        head.out.bias.copy_(0.1 * torch.randn(head.out.bias.shape, generator=gen))
    return net.train()


def test_scene_loss_opt_in() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_scene_loss_opt_in", "torch not installed")
        return
    import inspect

    from python.train import scene_net, train_scene
    from python.train.depth_hires import depth_hires_loss
    from python.train.scene_net import scene_loss

    assert inspect.signature(scene_loss).parameters["depth_edge_near"].default is False
    net = _depth_net(torch)
    x = torch.rand(2, 3, net.canvas_h, net.canvas_w, generator=torch.Generator().manual_seed(5))
    raw = []
    handle = net.depth_hires_head.out.register_forward_hook(lambda _m, _i, o: raw.append(o))
    try:
        out = net.forward_batch(x, 0.1, net.initial_state(batch=int(x.shape[0])), cond=torch.zeros(2, 1), ages=torch.zeros(2, 8))
    finally:
        handle.remove()
    pred = out[0] if isinstance(out, tuple) else out
    assert pred.aux_depth_delta is not None, "depth_hires prediction must carry aux_depth_delta"
    assert torch.equal(pred.aux_depth_delta, net.depth_hires_head.last_delta)
    assert float(pred.aux_depth_delta.detach().abs().max()) > 1e-3, "delta must be non-zero for this check"
    raw_out = raw[-1]
    if tuple(raw_out.shape[-2:]) != tuple(pred.aux_depth_delta.shape[-2:]):
        raw_out = torch.nn.functional.interpolate(raw_out, size=tuple(pred.aux_depth_delta.shape[-2:]), mode="bilinear", align_corners=False)
    want_delta = 2.5 * torch.tanh(raw_out[:, :1])
    assert torch.allclose(pred.aux_depth_delta.detach(), want_delta.detach(), atol=1e-6), "delta must be the bounded log-residual"
    assert pred.aux_depth_delta.requires_grad, "prior regularization gradient must reach the head"
    reg_grad = torch.autograd.grad(0.03 * (pred.aux_depth_delta ** 2).mean(), net.depth_hires_head.out.bias, retain_graph=True)[0]
    assert float(reg_grad.detach()[0].abs()) > 1e-6, "regularization must give a non-zero gradient to the depth output"
    pd, pf, tgt, _ = _scene(torch, 8)
    target = dict(tgt)
    base = scene_loss(pred, target, heads=("lane_gt",), aux_depth_weight=1.0)
    off = scene_loss(pred, target, heads=("lane_gt",), aux_depth_weight=1.0, depth_edge_near=False)
    on = scene_loss(pred, target, heads=("lane_gt",), aux_depth_weight=1.0, depth_edge_near=True)
    d0, f0 = depth_hires_loss(pred.aux_depth, pred.aux_depth_far, tgt)
    d1, f1 = depth_hires_loss(pred.aux_depth, pred.aux_depth_far, tgt, edge_near=True, delta=pred.aux_depth_delta)
    assert torch.equal(base["aux_depth"], off["aux_depth"])
    assert abs(float((base["aux_depth"]).detach()) - float((d0 + f0).detach())) < 1e-6
    assert abs(float((on["aux_depth"]).detach()) - float((d1 + f1).detach())) < 1e-6, (float((on["aux_depth"]).detach()), float((d1 + f1).detach()))
    assert abs(float((on["total"]).detach()) - float((base["total"]).detach()) - (float((on["aux_depth"]).detach()) - float((base["aux_depth"]).detach()))) < 1e-5
    assert abs(float((d1).detach()) - float((d0).detach())) > 1e-4
    for copy_name, slicer in (("train_scene", train_scene._prediction_at), ("scene_net", scene_net._prediction_at)):
        for b in (0, 1):
            one = slicer(pred, b)
            assert getattr(one, "aux_depth_delta", None) is not None, f"{copy_name}._prediction_at dropped aux_depth_delta"
            row = {k: v[b] for k, v in tgt.items()}
            got = float(scene_loss(one, row, heads=("lane_gt",), aux_depth_weight=1.0, depth_edge_near=True)["aux_depth"].detach())
            dd, ff = depth_hires_loss(pred.aux_depth[b], pred.aux_depth_far[b], row, edge_near=True,
                                     delta=pred.aux_depth_delta[b])
            assert abs(got - float((dd + ff).detach())) < 1e-5, (copy_name, b, got, float((dd + ff).detach()))
    print("scene_loss: default == old depth loss; depth_edge_near=True == edge_near loss incl. per-row slices OK")


def test_scene_loss_prior_gradient_reaches_head() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_scene_loss_prior_gradient_reaches_head", "torch not installed")
        return
    import dataclasses

    from python.train.scene_net import scene_loss

    net = _depth_net(torch)
    x = torch.rand(2, 3, net.canvas_h, net.canvas_w, generator=torch.Generator().manual_seed(5))
    out = net.forward_batch(x, 0.1, net.initial_state(batch=2), cond=torch.zeros(2, 1), ages=torch.zeros(2, 8))
    pred = out[0] if isinstance(out, tuple) else out
    _, _, tgt, _ = _scene(torch, 8)
    assert bool((tgt["aux_depth_valid"] > 0).any())
    # Only the prior term remains connected to the head.
    # Independent leaves keep the loss differentiable without sending their gradients to the head.
    isolated = dataclasses.replace(
        pred,
        aux_depth=pred.aux_depth.detach().clone().requires_grad_(True),
        aux_depth_far=pred.aux_depth_far.detach().clone().requires_grad_(True),
    )
    control = dataclasses.replace(isolated, aux_depth_delta=pred.aux_depth_delta.detach())
    head = net.depth_hires_head
    params = [head.out.weight, head.out.bias]

    def run(prediction):
        losses = scene_loss(prediction, tgt, heads=("lane_gt",), aux_depth_weight=1.0, depth_edge_near=True)
        def grad(loss):
            if not loss.requires_grad:
                return [None for _ in params]
            return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)

        grads = grad(losses["aux_depth"])
        total_grads = grad(losses["total"])
        zero = lambda gs: [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, gs)]
        return float(losses["aux_depth"].detach()), zero(grads), zero(total_grads)

    loss, grads, total_grads = run(isolated)
    c_loss, c_grads, c_total = run(control)
    want = torch.autograd.grad(0.03 * (pred.aux_depth_delta ** 2).mean(), params)
    assert abs(loss - c_loss) < 1e-7, (loss, c_loss)
    for name, g, tg, cg, ctg, w in zip(("weight", "bias"), grads, total_grads, c_grads, c_total, want):
        assert float(g.abs().sum()) > 1e-6, f"prior regularization gave no gradient to head.out.{name}"
        assert not torch.allclose(g, cg, atol=1e-6, rtol=0.0), f"head.out.{name} gradient equals the detached control"
        assert torch.allclose(cg, torch.zeros_like(cg), atol=1e-8, rtol=0.0), name
        assert torch.allclose(g, w.detach(), atol=1e-7, rtol=1e-4), name
        assert torch.allclose(tg - ctg, g, atol=1e-6, rtol=1e-4), f"total loss does not carry the prior gradient to head.out.{name}"
    print(f"scene_loss prior gradient reaches head: |d/d weight| {float(grads[0].abs().sum()):.6f}, "
          f"|d/d bias| {float(grads[1].abs().sum()):.6f}; detached control 0 OK")


def test_prior_regularization_no_valid_depth() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_prior_regularization_no_valid_depth", "torch not installed")
        return
    from python.train.depth_hires import depth_hires_loss

    for dims in (3, 4):
        pd, pf, tgt, _ = _scene(torch, 9)
        z = torch.zeros_like(pd)
        tgt = dict(tgt, aux_depth_valid=z.clone(), aux_depth_far_valid=z.clone())
        if dims == 4:
            pd, pf = pd.unsqueeze(1), pf.unsqueeze(1)
            tgt = {k: v.unsqueeze(1) for k, v in tgt.items()}
        assert not bool((tgt["aux_depth_valid"] > 0).any())
        gen = torch.Generator().manual_seed(10)
        for delta in (torch.ones(2, 1, 48, 64), torch.randn(2, 1, 48, 64, generator=gen)):
            d_in = delta.clone().requires_grad_(True)
            p_in = pd.clone().requires_grad_(True)
            d, f = depth_hires_loss(p_in, pf, tgt, edge_near=True, delta=d_in)
            value = float(d.detach())
            want = 0.03 * float((delta ** 2).mean())
            assert math.isfinite(value) and value > 0.0, f"unlabelled frame lost prior regularization: {value}"
            assert abs(value - want) < 1e-6, (dims, value, want)
            assert float(f.detach()) == 0.0
            gd, gp = torch.autograd.grad(d, [d_in, p_in], allow_unused=True)
            assert gd is not None and float(gd.abs().sum()) > 0.0, "unlabelled frame: prior gradient is missing"
            assert torch.allclose(gd, 2.0 * 0.03 * delta / delta.numel(), atol=1e-9, rtol=1e-5)
            assert gp is None or float(gp.abs().sum()) == 0.0
    print("no valid depth cells: prior regularization loss and gradient are non-zero OK")


def _edge_mask(gt, valid):
    import cv2

    gx = np.zeros_like(gt)
    gy = np.zeros_like(gt)
    gx[:, 1:] = np.abs(gt[:, 1:] - gt[:, :-1])
    gy[1:, :] = np.abs(gt[1:, :] - gt[:-1, :])
    disc = (np.maximum(gx, gy) / np.maximum(gt, 1.0) > 0.15) & valid
    return cv2.dilate(disc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & valid


def test_clip015_band_gradient_share() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_clip015_band_gradient_share", "torch not installed")
        return
    if not FIXTURE.is_file():
        skip_check("test_clip015_band_gradient_share", "clip015 GT fixture not present")
        return
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("test_clip015_band_gradient_share", "cv2 not installed")
        return
    from python.train.depth_hires import build_depth_hires_head, depth_hires_loss, ground_plane_prior

    with np.load(FIXTURE, allow_pickle=False) as zf:
        gt = zf["gt_cm"].astype(np.float32) / 100.0
    valid = gt > 0.0
    head = build_depth_hires_head((16, 24, 32, 48)).eval()  # zero-init: predicts the prior
    prior = ground_plane_prior(None)
    pd = torch.from_numpy(np.broadcast_to(prior, gt.shape).copy())
    gd = torch.from_numpy(gt)
    md = torch.from_numpy(valid.astype(np.float32))
    z = torch.zeros_like(gd)
    tgt = {"aux_depth": gd, "aux_depth_valid": md, "aux_depth_far": z, "aux_depth_far_valid": z}
    delta = torch.log(pd.clamp(min=0.1)) - torch.from_numpy(np.log(np.clip(prior, 0.5, 240.0)))[None]
    near = valid & (gt <= 20.0)
    far = valid & (gt > 20.0)

    def near_share(edge_near):
        p = pd.clone().requires_grad_(True)
        d, _ = depth_hires_loss(p, z, tgt, edge_near=edge_near, delta=delta if edge_near else None)
        d.backward()
        g = p.grad.abs().numpy()
        return float(g[near].sum() / g[valid].sum())

    n0, n1 = near_share(False), near_share(True)
    assert n1 > n0 + 0.01, (n0, n1)

    # Edge sensitivity: scale the prediction by exp(0.3) on GT depth-edge cells vs on flat cells.
    # The gradient-matching part (edge_near loss minus its weighted per-cell term and the
    # prior regularization) must rise more per perturbed edge cell than per perturbed flat cell.
    import torch.nn.functional as functional

    edges = np.stack([_edge_mask(gt[i], valid[i]) for i in range(len(gt))])

    def grad_match_part(pred):
        d, _ = depth_hires_loss(pred, z, tgt, edge_near=True, delta=delta)
        log_p = torch.log(pred.clamp(min=0.1))
        log_g = torch.log(gd.clamp(min=0.1))
        w = md * (1.0 + 1.5 * (gd <= 20.0).float())
        cell = (functional.smooth_l1_loss(log_p, log_g, reduction="none", beta=0.15) * w).sum() / w.sum()
        return float(d.detach()) - float(cell.detach()) - 0.03 * float((delta ** 2).mean())

    base = grad_match_part(pd)
    per_cell = {}
    for name, mask in (("edge", edges), ("flat", valid & ~edges)):
        pert = pd * torch.exp(0.3 * torch.from_numpy(mask.astype(np.float32)))
        per_cell[name] = (grad_match_part(pert) - base) / float(mask.sum())
    assert per_cell["edge"] > 1.5 * per_cell["flat"], per_cell
    print(f"clip015 slice: near gradient share {n0:.4f} -> {n1:.4f}; grad-match rise per perturbed cell "
          f"edge {per_cell['edge']:.3e} vs flat {per_cell['flat']:.3e} OK")


def _skip_without_deps(fn):
    import functools

    @functools.wraps(fn)
    def wrapped():
        if _MISSING:
            skip_check(fn.__name__, " and ".join(_MISSING) + " not installed")
            return
        return fn()

    return wrapped


for _test_name, _test_fn in list(globals().items()):
    if _test_name.startswith("test_") and callable(_test_fn):
        globals()[_test_name] = _skip_without_deps(_test_fn)


TESTS = (
    test_default_loss_unchanged,
    test_edge_near_matches_reference,
    test_near_field_weight,
    test_edge_gradient_matching,
    test_prior_regularization,
    test_scene_loss_opt_in,
    test_scene_loss_prior_gradient_reaches_head,
    test_prior_regularization_no_valid_depth,
    test_clip015_band_gradient_share,
)


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            if not _MISSING:
                print(f"PASS {fn.__name__}")
    if _MISSING:
        print(f"{len(TESTS)} checks skipped")
        return 1 if failed else 0
    print(f"{len(TESTS) - failed}/{len(TESTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
