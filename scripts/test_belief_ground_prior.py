#!/usr/bin/env python3
"""B24 / P18 PR1: ground-plane log-residual DepthHiresHead (python/train/depth_hires.py).

Checks:
  test_collapsed_range_clip015      depth p90-p10 over valid cells on a clip015 GT slice:
                                      real collapse bound: spread > 20 m
                                      regression guard, fitted to b1badbfa: measured 1.863x / 0.519 / 24.34 m + 10% / 15% / 15%
                                      (limits: spread <= 2.05x GT spread, abs-rel <= 0.60, RMSE <= 28 m)
  test_detach_stem_zero_grad        detach_stem=True (default): exactly zero grad into stem params;
                                    detach_stem=False: nonzero stem grad
  test_ground_prior_from_cameras    prior from clip015 cameras.json == P18 d_ground; nominal fallback
                                    (h=1.26 m, f=785 px) matches it; unusable calibration -> fallback
  test_zero_init_outputs_prior      zero-init out: untrained depth == ground prior, far logit == 0
  test_bounded_log_residual         depth == exp(clamp(log_dg + 2.5*tanh(delta), log 0.1, log 245))
  test_geom_channels_and_params     geom_full (1,3,48,64) = (u_norm, v_norm, log_dg/4.5); +864 params
Torch checks skip visibly without torch.
"""
# gvd-ci: requires torch
from __future__ import annotations

import json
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
CLIP015_CAMERAS = Path(os.environ.get("GVD_CLIP015_DIR", "/workspace/rv-preview-run/clips/clip015")) / "cameras.json"
STEM_CHANNELS = (16, 24, 32, 48)  # P16 / P18 belief model at scale 0.25
# Real collapse bound: depth spread > 20 m.
RANGE_MIN_M = 20.0

# 2.05x / 0.60 / 28 m: regression guard, fitted to b1badbfa: measured 1.863x / 0.519 / 24.34 m + 10% / 15% / 15%
# The untrained head starts at the P18 prior, including its 80 m far band above the horizon.
# These are not spec accuracy bounds; PR1 claims no accuracy gain.
SPREAD_GT_MAX_RATIO = 2.05
ABSREL_MAX = 0.60
RMSE_MAX_M = 28.0

def _torch():
    try:
        import torch
    except ImportError:
        return None
    torch.set_num_threads(1)
    return torch


def _belief_net(torch, seed: int = 0):
    from python.train.scene_net import SceneNet

    torch.manual_seed(seed)
    return SceneNet(
        cams=None, scale=0.25, cam_age=True, ctl=True, cond_dim=1, plan_head=True,
        aux_sensors=True, depth_hires=True, stem_channels=STEM_CHANNELS, gru_hidden=128,
    )


def _fixture():
    if not FIXTURE.is_file():
        return None
    with np.load(FIXTURE, allow_pickle=False) as z:
        gt = z["gt_cm"].astype(np.float32) / 100.0
        valid = gt > 0.0
        cameras = json.loads(z["cameras"].tobytes().decode("ascii"))
        step = int(z["step"][0])
        frames = z["frame_idx"].astype(int)
    # Seeded stand-in input: the zero-initialised head outputs the prior for any image.
    crops = np.random.default_rng(0).integers(0, 256, (len(gt), 3, 48, 64), dtype=np.uint8)
    return crops, valid, gt, cameras, step, frames


def _head_depth_on_crops(torch, net, head, crops):
    from python.train.depth_hires import stem_pyramid

    out = []
    net.eval()
    head.eval()
    with torch.no_grad():
        for i in range(0, len(crops), 16):
            x = torch.from_numpy(crops[i : i + 16].astype(np.float32) / 255.0)
            pyr = stem_pyramid(net.stem, x)
            d, _far = head(pyr)
            out.append(d[:, 0].numpy())
    return np.concatenate(out, axis=0)


def _mean_range(depth, valid):
    rows = []
    for d, v in zip(depth, valid):
        vals = d[v] if v.any() else d.ravel()
        rows.append(np.percentile(vals, [10, 50, 90]))
    m = np.mean(np.asarray(rows), axis=0)
    return float(m[0]), float(m[1]), float(m[2]), float(m[2] - m[0])


def test_collapsed_range_clip015() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_collapsed_range_clip015", "torch not installed")
        return
    from python.train.depth_hires import build_depth_hires_head

    fx = _fixture()
    if fx is None:
        raise AssertionError(f"missing fixture {FIXTURE}")
    crops, valid, gt, cameras, step, frames = fx
    assert valid.any() and len(valid) == len(frames) and len(frames) >= 4
    assert gt.shape == (len(frames), len(range(0, 48, step)), len(range(0, 64, step))), gt.shape
    net = _belief_net(torch)
    depth = _head_depth_on_crops(torch, net, net.depth_hires_head, crops)[:, ::step, ::step]
    calibrated = build_depth_hires_head(STEM_CHANNELS, cameras=cameras)
    depth_cal = _head_depth_on_crops(torch, net, calibrated, crops)[:, ::step, ::step]
    gt_rng = _mean_range(gt, valid)[3]
    for name, d in (("default", depth), ("calibrated", depth_cal)):
        p10, p50, p90, rng = _mean_range(d, valid)
        ar = float(np.mean([np.mean(np.abs(x[v] - g[v]) / np.maximum(g[v], 0.1))
                            for x, g, v in zip(d, gt, valid)]))
        rm = float(np.mean([np.sqrt(np.mean((x[v] - g[v]) ** 2)) for x, g, v in zip(d, gt, valid)]))
        print(f"collapsed-range ({name}): clip015 {len(frames)} GT frames valid-cell mean p10={p10:.3f} "
              f"p50={p50:.3f} p90={p90:.3f} p90-p10={rng:.3f} m; GT p90-p10={gt_rng:.3f} m "
              f"ratio={rng / gt_rng:.3f}; abs-rel={ar:.4f} RMSE={rm:.3f} m")
    assert _mean_range(depth, valid)[3] > RANGE_MIN_M, (
        f"depth collapsed: p90-p10={_mean_range(depth, valid)[3]:.3f} m <= {RANGE_MIN_M} m")
    assert _mean_range(depth_cal, valid)[3] > RANGE_MIN_M, "calibrated depth collapsed"
    for name, d in (("default", depth), ("calibrated", depth_cal)):
        rng = _mean_range(d, valid)[3]
        ar = float(np.mean([np.mean(np.abs(x[v] - g[v]) / np.maximum(g[v], 0.1))
                            for x, g, v in zip(d, gt, valid)]))
        rm = float(np.mean([np.sqrt(np.mean((x[v] - g[v]) ** 2)) for x, g, v in zip(d, gt, valid)]))
        assert rng <= SPREAD_GT_MAX_RATIO * gt_rng, (
            f"{name}: depth spread {rng:.3f} m > {SPREAD_GT_MAX_RATIO} x GT spread {gt_rng:.3f} m")
        assert ar <= ABSREL_MAX, f"{name}: mean abs-rel {ar:.4f} > {ABSREL_MAX}"
        assert rm <= RMSE_MAX_M, f"{name}: mean RMSE {rm:.3f} m > {RMSE_MAX_M}"


def _stem_grad_sum(torch, detach: bool | None) -> tuple[float, bool]:
    from python.train.depth_hires import build_depth_hires_head, stem_pyramid

    net = _belief_net(torch, seed=1).train()
    kw = {} if detach is None else {"detach_stem": detach}
    head = build_depth_hires_head(STEM_CHANNELS, **kw).train()
    # A trained head has nonzero out weights; with zero-init out no gradient reaches the stem either way.
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        head.out.weight.copy_(torch.randn(head.out.weight.shape, generator=g) * 0.3)
    fx = _fixture()
    crops = fx[0][:4] if fx is not None else np.random.default_rng(0).integers(0, 255, (4, 3, 48, 64), dtype=np.uint8)
    x = torch.from_numpy(crops.astype(np.float32) / 255.0)
    net.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    pyr = stem_pyramid(net.stem, x)
    depth, far = head(pyr)
    (depth.mean() + far.mean()).backward()
    total = 0.0
    any_none = True
    for p in net.stem.parameters():
        if p.grad is not None:
            any_none = False
            total += float(p.grad.abs().sum())
    head_grad = sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None)
    assert head_grad > 0.0, "depth loss gave the head itself no gradient"
    return total, any_none


def test_detach_stem_zero_grad() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_detach_stem_zero_grad", "torch not installed")
        return
    from python.train.depth_hires import build_depth_hires_head

    d_default, _ = _stem_grad_sum(torch, None)
    assert d_default == 0.0, f"default detach_stem let gradient into the stem: {d_default}"
    assert build_depth_hires_head(STEM_CHANNELS).detach_stem is True, "detach_stem must default to True"
    d_true, _ = _stem_grad_sum(torch, True)
    d_false, _ = _stem_grad_sum(torch, False)
    print(f"detach_stem: stem |grad| default={d_default:.6g} True={d_true:.6g} False={d_false:.6g}")
    assert d_default == 0.0, f"default detach_stem let gradient into the stem: {d_default}"
    assert d_true == 0.0, f"detach_stem=True let gradient into the stem: {d_true}"
    assert d_false > 0.0, "detach_stem=False gave zero gradient into the stem"
    # Through SceneNet itself (the head SceneNet builds uses the default).
    net = _belief_net(torch, seed=1).train()
    head = net.depth_hires_head
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        head.out.weight.copy_(torch.randn(head.out.weight.shape, generator=g) * 0.3)
    img = torch.rand(2, 3, net.canvas_h, net.canvas_w, generator=torch.Generator().manual_seed(5))
    net.zero_grad(set_to_none=True)
    pred, _ = net.forward_batch(img, 0.1, net.initial_state(batch=2), cond=torch.zeros(2, 1), ages=torch.zeros(2, 8))
    pred.aux_depth.mean().backward()
    stem_ids = {id(p) for p in net.stem.parameters()}
    s = sum(float(p.grad.abs().sum()) for p in net.parameters() if id(p) in stem_ids and p.grad is not None)
    # aux_sem also reads the stem, so isolate: backward depth only is not separable if sem shares graph;
    # sem logits are a separate output and are not in this loss, so any stem grad here comes from depth.
    print(f"detach_stem: SceneNet default head, depth-only loss -> stem |grad|={s:.6g}")
    assert s == 0.0, f"SceneNet depth_hires head (default) sent gradient into the stem: {s}"


def test_ground_prior_from_cameras() -> None:
    from python.train import depth_hires as dh

    fb = dh.ground_plane_prior(None)
    assert fb.shape == (48, 64) and fb.dtype == np.float32, (fb.shape, fb.dtype)
    assert float(fb.min()) >= 1.5 and float(fb.max()) <= 80.0
    assert np.array_equal(dh.ground_plane_prior("/nonexistent/cameras.json"), fb), "unusable path must fall back"
    assert np.array_equal(dh.ground_plane_prior({"cameras": []}), fb), "missing main camera must fall back"
    assert np.array_equal(dh.ground_plane_prior({"cameras": [{"id": "main", "pos_m": [0, 0, "x"]}]}), fb)
    p10, p50, p90 = np.percentile(fb, [10, 50, 90])
    assert p90 - p10 > RANGE_MIN_M, (p10, p50, p90)
    # Near rows (bottom) are closer than far rows (top): perspective ordering.
    assert float(fb[-1].mean()) < float(fb[len(fb) // 2].mean()) <= float(fb[0].mean())
    msg = f"prior: fallback p10={p10:.3f} p50={p50:.3f} p90={p90:.3f}"
    # Pinned nominal-prior values (P18 formula, cell centres): above-horizon rows are the 80 m far
    # value, the first ground row and the bottom row fix the horizon threshold and cell sampling.
    col = fb[:, 32]
    assert np.allclose(col[:17], 80.0, atol=1e-3), col[:17]
    for row, want in ((17, 56.8092), (20, 20.9349), (30, 6.7424), (47, 3.1324)):
        assert abs(float(col[row]) - want) < 2e-3, (row, float(col[row]), want)
    assert int((fb >= 80.0 - 1e-4).sum()) == 17 * 64, int((fb >= 80.0 - 1e-4).sum())
    assert dh.MAX_DEPTH_M == 245.0 and dh.MIN_DEPTH_M == 0.1 and dh.LOG_RESIDUAL_BOUND == 2.5
    # Calibration is used when given: a main camera at h=2.0 m must change the prior.
    cam_h2 = {"cameras": [{"id": "main", "pos_m": [0.0, 1.2, 2.0], "direction": [0.0, 0.9945218953682733, -0.10452846326765347],
                          "up": [0.0, 0.10452846326765347, 0.9945218953682733], "resolution": [640, 480],
                          "intrinsics": {"K": [[785.004628, 0.0, 320.0], [0.0, 785.004628, 240.0], [0.0, 0.0, 1.0]]}}]}
    p_h2 = dh.ground_plane_prior(cam_h2)
    assert float(np.abs(p_h2 - fb).max()) > 1.0, "cameras.json calibration ignored"
    assert abs(float(p_h2[47, 32]) - 3.1324 * 2.0 / 1.26) < 5e-3, float(p_h2[47, 32])
    # A camera at or below the ground is unusable: fall back to the nominal prior.
    # Check both heights before failing so each case is reported.
    bad_heights = []
    for height in (0.0, -1.0):
        cam_bad = {"cameras": [dict(cam_h2["cameras"][0], pos_m=[0.0, 1.2, height])]}
        p_bad = dh.ground_plane_prior(cam_bad)
        ok = bool(np.array_equal(p_bad, fb))
        below = p_bad[17:, :]
        detail = (f"pos_m[2]={height}: nominal fallback={ok}, min={float(p_bad.min()):.3f} m, "
                  f"bottom={float(p_bad[47, 32]):.3f} m, rows 17-47 at 1.5 m={int((below == 1.5).sum())}")
        print(detail)
        if not ok:
            bad_heights.append(detail)
    assert not bad_heights, "non-positive camera height must use the nominal prior: " + "; ".join(bad_heights)
    # Low mount h=0.4 m: the near rows hit the 1.5 m lower clip of the prior.
    cam_low = {"cameras": [dict(cam_h2["cameras"][0], pos_m=[0.0, 1.2, 0.4])]}
    p_low = dh.ground_plane_prior(cam_low)
    assert abs(float(p_low.min()) - 1.5) < 1e-6 and abs(float(p_low[47, 32]) - 1.5) < 1e-6, float(p_low.min())
    # Rolled camera: depth changes across columns, so horizontal cell centres matter.
    rolled = {"cameras": [dict(cam_h2["cameras"][0], pos_m=[0.0, 1.2, 1.26], direction=[0.0, 1.0, 0.0],
                               up=[-0.5, 0.0, math.sqrt(0.75)])]}
    p_roll = dh.ground_plane_prior(rolled)
    for row, col_i in ((30, 0), (36, 20), (40, 63), (47, 5)):
        x = ((col_i + 0.5) * 10.0 - 320.0) / 785.004628
        y = ((row + 0.5) * 10.0 - 240.0) / 785.004628
        # Camera image-down is -up = (0.5, 0, -sqrt(0.75)); camera right = forward x up = (sqrt(0.75), 0, 0.5).
        down = math.sqrt(0.75) * y - 0.5 * x
        want = min(80.0, max(1.5, 1.26 / down)) if down > 0.015 else 80.0
        assert abs(float(p_roll[row, col_i]) - want) < 2e-3, (row, col_i, float(p_roll[row, col_i]), want)
    if CLIP015_CAMERAS.is_file():
        cal = dh.ground_plane_prior(CLIP015_CAMERAS)
        diff = float(np.abs(cal - fb).max())
        assert diff < 0.01, f"nominal fallback differs from clip015 calibration by {diff}"
        assert np.array_equal(dh.ground_plane_prior(CLIP015_CAMERAS.parent), cal), "clip dir must resolve cameras.json"
        head = dh.build_depth_hires_head(STEM_CHANNELS, cameras=CLIP015_CAMERAS)
        assert np.allclose(np.exp(head.log_dg_full.detach().numpy()[0, 0]), cal, rtol=1e-5, atol=1e-5)
        msg += f"; clip015 calibrated max|diff|={diff:.5f} m"
    else:
        skip_check("test_ground_prior_from_cameras.clip015", f"{CLIP015_CAMERAS} not present on this host")
    print(msg + " OK")


def test_zero_init_outputs_prior() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_zero_init_outputs_prior", "torch not installed")
        return
    from python.train.depth_hires import build_depth_hires_head, ground_plane_prior, stem_pyramid

    net = _belief_net(torch)
    head = net.depth_hires_head
    assert float(head.out.weight.detach().abs().sum()) == 0.0 and float(head.out.bias.detach().abs().sum()) == 0.0
    g = torch.Generator().manual_seed(11)
    x = torch.rand(3, 3, 48, 64, generator=g)
    with torch.no_grad():
        d, far = head(stem_pyramid(net.stem, x))
    prior = ground_plane_prior(None)
    err = float(np.abs(d[:, 0].numpy() - prior[None]).max())
    assert err < 1e-4, f"zero-init head depth differs from the ground prior by {err}"
    assert float(far.abs().max()) == 0.0
    x2 = torch.rand(3, 3, 48, 64, generator=g)
    with torch.no_grad():
        d2, _ = head(stem_pyramid(net.stem, x2))
    assert torch.equal(d, d2), "zero-init head must output the prior for any image"
    print(f"zero-init: depth == ground prior (max err {err:.2g}), far logit 0, image-independent OK")


def test_bounded_log_residual() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_bounded_log_residual", "torch not installed")
        return
    from python.train.depth_hires import MAX_DEPTH_M, MIN_DEPTH_M, build_depth_hires_head, stem_pyramid

    net = _belief_net(torch)
    head = build_depth_hires_head(STEM_CHANNELS, detach_stem=False)
    g = torch.Generator().manual_seed(4)
    x = torch.rand(2, 3, 48, 64, generator=g)
    pyr = stem_pyramid(net.stem, x)
    log_dg = head.log_dg_full.detach()
    for scale in (0.0, 0.7, 25.0):
        with torch.no_grad():
            head.out.weight.copy_(torch.randn(head.out.weight.shape, generator=g) * scale)
            head.out.bias.copy_(torch.randn(head.out.bias.shape, generator=g) * scale)
            c2, c3, c4 = pyr[-3:]
            f = torch.nn.functional
            p = head.lat[2](c4)
            p = f.interpolate(p, size=c3.shape[-2:], mode="bilinear", align_corners=False) + head.lat[1](c3)
            p = f.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False) + head.lat[0](c2)
            geom = f.interpolate(head.geom_full, size=p.shape[-2:], mode="bilinear", align_corners=False)
            geom = geom.expand(p.shape[0], -1, -1, -1)
            p = torch.relu(head.norm(head.smooth(torch.cat([p, geom], dim=1))))
            raw = head.out(p)
            d, far = head(pyr)
        if tuple(raw.shape[-2:]) != (48, 64):
            raw = f.interpolate(raw, size=(48, 64), mode="bilinear", align_corners=False)
        want = torch.exp((log_dg + 2.5 * torch.tanh(raw[:, :1])).clamp(math.log(MIN_DEPTH_M), math.log(MAX_DEPTH_M)))
        err = float((d - want).abs().max())
        assert err < 1e-4, f"scale {scale}: depth != bounded log-residual formula (max err {err})"
        assert torch.equal(far, raw[:, 1:2])
        ratio = (torch.log(d) - log_dg).abs()
        assert float(ratio.max()) <= 2.5 + 1e-5, float(ratio.max())
        assert float(d.min()) >= MIN_DEPTH_M - 1e-6 and float(d.max()) <= MAX_DEPTH_M + 1e-3
    # Output clamps: set the stored prior so both literal bounds are reached.
    saved = head.log_dg_full.clone()
    try:
        with torch.no_grad():
            head.out.weight.zero_()
            head.log_dg_full.fill_(math.log(500.0))
            head.out.bias.zero_()
            d_hi, _ = head(pyr)
            head.log_dg_full.fill_(math.log(0.2))
            d_lo, _ = head(pyr)
    finally:
        with torch.no_grad():
            head.log_dg_full.copy_(saved)
    assert torch.allclose(d_hi, torch.full_like(d_hi, 245.0), rtol=1e-5), float(d_hi.max())
    assert torch.allclose(d_lo, torch.full_like(d_lo, 0.2), rtol=1e-5), float(d_lo.min())
    try:
        with torch.no_grad():
            head.out.bias[0] = -10.0
            head.log_dg_full.fill_(math.log(0.5))
            d_lo, _ = head(pyr)
    finally:
        with torch.no_grad():
            head.log_dg_full.copy_(saved)
    assert torch.allclose(d_lo, torch.full_like(d_lo, 0.1), rtol=1e-5), float(d_lo.min())
    print("bounded residual: depth == exp(clamp(log_dg + 2.5 tanh(delta))) and |log d - log_dg| <= 2.5 OK")


def test_geom_channels_and_params() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_geom_channels_and_params", "torch not installed")
        return
    from python.train.depth_hires import build_depth_hires_head, ground_plane_prior

    head = build_depth_hires_head(STEM_CHANNELS)
    assert head.smooth.in_channels == 32 + 3, head.smooth.in_channels
    geom = head.geom_full.detach().numpy()
    assert geom.shape == (1, 3, 48, 64) and head.log_dg_full.shape == (1, 1, 48, 64)
    assert np.allclose(geom[0, 0], np.linspace(-1, 1, 64, dtype=np.float32)[None, :])
    assert np.allclose(geom[0, 1], np.linspace(-1, 1, 48, dtype=np.float32)[:, None])
    log_dg = np.log(np.clip(ground_plane_prior(None), 0.5, 240.0))
    assert np.allclose(geom[0, 2], log_dg / 4.5, atol=1e-6)
    assert np.allclose(head.log_dg_full.detach().numpy()[0, 0], log_dg, atol=1e-6)
    n = sum(p.numel() for p in head.parameters())
    # Old head: lat 32*(24+32+48) + 32*3 biases + smooth 32*32*9+32 + norm 64 + out 2*32+2 = 12802.
    assert n == 12802 + 864, n
    bufs = dict(head.named_buffers())
    assert set(bufs) == {"geom_full", "log_dg_full"}, set(bufs)
    print(f"geom: smooth in_channels 35, geom_full (1,3,48,64), head params {n} = 12802 + 864 OK")


def _old_shape_head(torch, new_head):
    """State dict of the pre-B24 softplus head: width -> width smooth, no geometry buffers."""
    sd = {k: v.detach().clone() for k, v in new_head.state_dict().items()
          if k not in ("geom_full", "log_dg_full")}
    width = int(sd["smooth.weight"].shape[0])
    sd["smooth.weight"] = sd["smooth.weight"][:, :width].clone()
    for v in sd.values():
        v.fill_(0.25)
    return sd


def test_old_checkpoint_rejected() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_old_checkpoint_rejected", "torch not installed")
        return
    from python.train.depth_hires import build_depth_hires_head
    from python.train.epoch_ckpt import load_into_net

    net = _belief_net(torch, seed=2)
    head = net.depth_hires_head
    old = _old_shape_head(torch, head)
    assert tuple(old["smooth.weight"].shape) == (32, 32, 3, 3)

    full_new = {k: v.detach().clone() for k, v in net.state_dict().items()}
    full_old = {k: v.clone() for k, v in full_new.items() if not k.startswith("depth_hires_head.")}
    for k in full_old:
        if k.startswith("stem.") and full_old[k].is_floating_point():
            full_old[k].add_(1.0)  # makes any partial copy into the stem visible
            break
    full_old.update({"depth_hires_head." + k: v.clone() for k, v in old.items()})
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}

    attempts = [
        ("head strict", lambda: head.load_state_dict(old)),
        ("head strict=False", lambda: head.load_state_dict(old, strict=False)),
        ("SceneNet strict", lambda: net.load_state_dict(full_old)),
        ("SceneNet strict=False", lambda: net.load_state_dict(full_old, strict=False)),
        ("epoch checkpoint", lambda: load_into_net(net, {k: v.numpy() for k, v in full_old.items()})),
    ]
    # Matching smooth shape alone must not allow a checkpoint without the geometry buffers.
    missing_buf = {k: v.clone() for k, v in head.state_dict().items() if k != "log_dg_full"}
    attempts.append(("missing geometry", lambda: head.load_state_dict(missing_buf, strict=False)))
    wrong_shape = {k: v.clone() for k, v in head.state_dict().items()}
    wrong_shape["smooth.weight"] = old["smooth.weight"].clone()
    attempts.append(("wrong smooth shape", lambda: head.load_state_dict(wrong_shape, strict=False)))

    for name, attempt in attempts:
        try:
            attempt()
        except RuntimeError as exc:
            msg = str(exc)
            assert "incompatible depth_hires checkpoint" in msg and "retrain the depth_hires head" in msg, (name, msg)
            print(f"old checkpoint ({name}): {msg}")
        else:
            raise AssertionError(f"{name}: old or incomplete depth_hires checkpoint loaded without an error")
        now = net.state_dict()
        changed = [k for k in before if not torch.equal(before[k], now[k])]
        assert not changed, f"{name}: rejected load changed tensors: {changed[:5]}"

    # A current checkpoint still round-trips, and an unrelated non-strict load keeps old behavior.
    clone = build_depth_hires_head(STEM_CHANNELS)
    clone.load_state_dict(head.state_dict())
    assert all(torch.equal(clone.state_dict()[k], v) for k, v in head.state_dict().items())
    net.load_state_dict(full_new)
    stem_only = {k: v for k, v in full_new.items() if k.startswith("stem.")}
    result = net.load_state_dict(stem_only, strict=False)
    assert any(k.startswith("depth_hires_head.") for k in result.missing_keys)
    print("old checkpoint: rejected before copying; current checkpoint round-trips OK")


def test_depth_hires_default_off() -> None:
    torch = _torch()
    if torch is None:
        skip_check("test_depth_hires_default_off", "torch not installed")
        return
    import inspect

    from python.train import trainer2_recipe
    from python.train.cam_strip import HEAD_NAMES, parse_heads
    from python.train.epoch_ckpt import build_net
    from python.train.scene_net import SceneNet
    from python.train.train_scene import build_parser

    assert inspect.signature(SceneNet.__init__).parameters["depth_hires"].default is False
    for net in (SceneNet(cams=("main",), scale=0.25), SceneNet(cams=("main",), scale=0.25, aux_sensors=True)):
        assert net.depth_hires is False
        assert not hasattr(net, "depth_hires_head")
        assert not any(k.startswith("depth_hires_head.") for k in net.state_dict())
        assert ":depth_hi=" not in str(getattr(net, "pause_arch", ""))
    assert "depth_hires" not in HEAD_NAMES
    assert "depth_hires" not in parse_heads("") and "depth_hires" not in parse_heads("lane_gt")
    assert "depth_hires" not in build_parser().parse_args([]).heads.split(",")
    assert parse_heads("lane_gt,depth_hires") == ("lane_gt", "depth_hires")
    for stage in trainer2_recipe.STAGES:
        cfg = trainer2_recipe.stage_train_kwargs(stage)
        assert "depth_hires" not in (cfg.get("heads") or ()), (stage, cfg)
    rebuilt = build_net({"cams": ["main"], "scale": 0.25, "backbone": "scratch"}, {})
    assert rebuilt.depth_hires is False and not hasattr(rebuilt, "depth_hires_head")
    on = SceneNet(cams=("main",), scale=0.25, aux_sensors=True, depth_hires=True)
    assert on.depth_hires is True and hasattr(on, "depth_hires_head")
    print("default off: SceneNet, CLI --heads, head parser, recipe stages and metadata rebuild; explicit opt-in enables it OK")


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
    test_collapsed_range_clip015,
    test_detach_stem_zero_grad,
    test_ground_prior_from_cameras,
    test_zero_init_outputs_prior,
    test_bounded_log_residual,
    test_geom_channels_and_params,
    test_old_checkpoint_rejected,
    test_depth_hires_default_off,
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
