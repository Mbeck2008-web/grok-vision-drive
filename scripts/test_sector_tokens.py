#!/usr/bin/env python3
"""Adversarial & property tests for opt-in per-camera spatial tokens (--sector-tokens)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from hypothesis import given, settings, strategies as st

    HAS_HYPOTHESIS = True
except ImportError:
    HAS_HYPOTHESIS = False


def test_config_geometry_and_defaults() -> None:
    from python.data.strip_writer import STRIP_ORDER
    from python.train.sector_tokens import (
        DEFAULT_BASE_GRID,
        DEFAULT_HI_CAMS,
        DEFAULT_HI_GRID,
        DEFAULT_TOKEN_DIM,
        SectorTokenConfig,
        default_sector_token_config,
        parse_arch_token,
        parse_sector_tokens,
    )

    cfg = default_sector_token_config(STRIP_ORDER)
    assert cfg.cams == tuple(STRIP_ORDER)
    assert cfg.token_dim == DEFAULT_TOKEN_DIM
    assert DEFAULT_BASE_GRID == (2, 2)
    assert DEFAULT_HI_GRID == (2, 4)
    for cam in STRIP_ORDER:
        want = DEFAULT_HI_GRID if cam in DEFAULT_HI_CAMS else DEFAULT_BASE_GRID
        assert cfg.grid_for(cam) == want
    assert cfg.tokens_for("main") == 8 and cfg.tokens_for("main") > cfg.tokens_for("repeatL")
    assert cfg.tokens_for("narrow") == 8 and cfg.tokens_for("narrow") > cfg.tokens_for("rear")
    assert cfg.total_tokens == 40
    assert cfg.total_dim == 40 * DEFAULT_TOKEN_DIM

    # Slices are contiguous, non-overlapping, covering [0, total_tokens) and [0, total_dim).
    t_slices = cfg.token_slices()
    d_slices = cfg.dim_slices()
    assert tuple(t_slices.keys()) == tuple(STRIP_ORDER)
    cursor_t = 0
    cursor_d = 0
    for cam in STRIP_ORDER:
        ts = t_slices[cam]
        ds = d_slices[cam]
        assert ts.start == cursor_t
        assert ts.stop - ts.start == cfg.tokens_for(cam)
        assert ds.start == cursor_d
        assert ds.stop - ds.start == cfg.tokens_for(cam) * cfg.token_dim
        cursor_t = ts.stop
        cursor_d = ds.stop
    assert cursor_t == cfg.total_tokens
    assert cursor_d == cfg.total_dim

    # Off values return None.
    for off in (None, False, "", "off", "none", "false", "0"):
        assert parse_sector_tokens(off, STRIP_ORDER) is None

    # True / "default" returns default config.
    assert parse_sector_tokens(True, STRIP_ORDER) == cfg
    assert parse_sector_tokens("default", STRIP_ORDER) == cfg

    # String spec parsing is order-independent on camera overrides.
    a = parse_sector_tokens("2x2,narrow=3x4,main=2x4,dim=24", STRIP_ORDER)
    b = parse_sector_tokens("dim=24,main=2x4,narrow=3x4,2x2", STRIP_ORDER)
    assert a == b
    assert a is not None
    assert a.grid_for("narrow") == (3, 4)
    assert a.grid_for("main") == (2, 4)
    assert a.grid_for("wide") == (2, 2)
    assert a.token_dim == 24

    # Arch token lossless round-trip (standalone and embedded in pause_arch).
    tok = a.arch_token()
    assert tok.startswith(":st=")
    assert parse_arch_token(tok, STRIP_ORDER) == a
    assert parse_arch_token(f"scene8:cam_age=8{tok}:route_cond=5", STRIP_ORDER) == a

    # Canonical order enforced on subset cams.
    sub = default_sector_token_config(("narrow", "main"))
    assert sub.cams == ("main", "narrow")

    # Validation rejects invalid specs.
    bad_specs = [
        "0x2",
        "2x0",
        "-1x2",
        "13x2",
        "2x17",
        "2x2,3x3",
        "2x2,dim=0",
        "2x2,dim=-4",
        "2x2,dim=257",
        "2x2,bogus_cam=2x2",
        "not_a_spec",
        "2x2,main=bad",
        {"grids": {"main": (True, 2)}, "token_dim": 16},
        {"grids": {"main": (2, 2)}, "token_dim": True},
        {"grids": {"unknown_cam": (2, 2)}, "token_dim": 16},
    ]
    for bad in bad_specs:
        try:
            parse_sector_tokens(bad, STRIP_ORDER)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for bad spec {bad!r}")


def test_hypothesis_config_invariants() -> None:
    if not HAS_HYPOTHESIS:
        return
    from python.data.strip_writer import STRIP_ORDER
    from python.train.sector_tokens import (
        MAX_GRID_H,
        MAX_GRID_W,
        MAX_TOKEN_DIM,
        SectorTokenConfig,
        parse_arch_token,
    )

    grid_st = st.tuples(st.integers(1, MAX_GRID_H), st.integers(1, MAX_GRID_W))

    @settings(max_examples=40, deadline=None)
    @given(
        grids=st.lists(grid_st, min_size=8, max_size=8),
        token_dim=st.integers(1, MAX_TOKEN_DIM),
        perm=st.permutations(list(STRIP_ORDER)),
    )
    def _prop(grids, token_dim, perm) -> None:
        by_cam = {cam: grids[STRIP_ORDER.index(cam)] for cam in perm}
        cfg = SectorTokenConfig.from_mapping(by_cam, cams=STRIP_ORDER, token_dim=token_dim)
        assert cfg.cams == tuple(STRIP_ORDER)
        assert cfg.total_tokens == sum(gh * gw for gh, gw in grids)
        assert cfg.total_dim == cfg.total_tokens * token_dim
        assert parse_arch_token(cfg.arch_token(), STRIP_ORDER) == cfg

    _prop()


def test_default_off_bit_exact() -> None:
    import torch

    from python.train.scene_net import SceneNet, architecture_parameter_count

    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = SceneNet().eval()
    torch.manual_seed(42)
    off = SceneNet(sector_tokens=False).eval()

    assert list(base.state_dict().keys()) == list(off.state_dict().keys())
    assert sum(p.numel() for p in base.parameters()) == architecture_parameter_count()
    assert sum(p.numel() for p in off.parameters()) == architecture_parameter_count()
    assert ":st=" not in str(getattr(off, "pause_arch", ""))

    torch.manual_seed(7)
    img = torch.rand(1, 3, base.canvas_h, base.canvas_w)
    with torch.no_grad():
        p0, s0 = base.forward_batch(img, 0.1, base.initial_state(batch=1))
        p1, s1 = off.forward_batch(img, 0.1, off.initial_state(batch=1))
    assert torch.equal(p0.lanes, p1.lanes)
    assert torch.equal(p0.objects, p1.objects)
    assert torch.equal(s0.h, s1.h)
    assert torch.equal(s0.tokens, s1.tokens)


def test_spatial_preservation_and_sector_isolation() -> None:
    import torch

    from python.data.strip_writer import STRIP_ORDER
    from python.train.scene_net import SceneNet

    torch.set_num_threads(1)
    torch.manual_seed(11)
    net = SceneNet(sector_tokens=True).eval()
    torch.manual_seed(11)
    base = SceneNet().eval()

    # 1. Vertical sensitivity: top-half vs bottom-half stripe in main sector.
    feat_top = torch.zeros(1, net.stem.out_channels, 12, 16)
    feat_top[:, :, :6, :] = 1.0
    feat_bot = torch.zeros(1, net.stem.out_channels, 12, 16)
    feat_bot[:, :, 6:, :] = 1.0
    with torch.no_grad():
        assert torch.allclose(base.stem.embed(feat_top), base.stem.embed(feat_bot), atol=1e-6)
        st_top = net.sector_token_proj.project_sector("main", feat_top)
        st_bot = net.sector_token_proj.project_sector("main", feat_bot)
        assert st_top.shape == (1, 8, 32)
        assert not torch.allclose(st_top, st_bot, atol=1e-4), "sector tokens must preserve vertical split"

    # 2. Horizontal sensitivity: left vs right half.
    feat_left = torch.zeros(1, net.stem.out_channels, 12, 16)
    feat_left[:, :, :, :8] = 1.0
    feat_right = torch.zeros(1, net.stem.out_channels, 12, 16)
    feat_right[:, :, :, 8:] = 1.0
    with torch.no_grad():
        st_l = net.sector_token_proj.project_sector("main", feat_left)
        st_r = net.sector_token_proj.project_sector("main", feat_right)
        assert not torch.allclose(st_l, st_r, atol=1e-4), "sector tokens must preserve horizontal split"

    # 3. Positional embedding & LayerNorm are active on the projected tokens.
    with torch.no_grad():
        # LayerNorm centers each token along the last dim to ~0 mean, ~1 std (default weight=1, bias=0).
        mean_abs = st_top.mean(dim=-1).abs().max().item()
        assert mean_abs < 1e-4, f"LayerNorm should center token means, got {mean_abs}"
        before_pos = net.sector_token_proj.project_sector("main", feat_top).clone()
        net.sector_token_proj.pos_embed.fill_(0.0)
        net.sector_token_proj.pos_embed[:, :, 0] = 5.0
        after_pos = net.sector_token_proj.project_sector("main", feat_top)
        assert not torch.allclose(before_pos, after_pos, atol=1e-3), "pos_embed must affect projected tokens"
        net.sector_token_proj.pos_embed.zero_()

    # 4. Per-camera isolation & all-8-camera representation.
    torch.manual_seed(19)
    strip = torch.rand(1, 3, net.canvas_h, net.canvas_w)
    with torch.no_grad():
        tok0, _ = net._encode(strip)
    tok0 = tok0.squeeze(1)
    d_slices = net.sector_tokens_cfg.dim_slices()
    for sec in net.sectors:
        perturbed = strip.clone()
        perturbed[:, :, :, sec.x0 : sec.x1] = 1.0 - perturbed[:, :, :, sec.x0 : sec.x1]
        with torch.no_grad():
            tok1, _ = net._encode(perturbed)
        tok1 = tok1.squeeze(1)
        own_diff = (tok1[:, d_slices[sec.cam_id]] - tok0[:, d_slices[sec.cam_id]]).abs().max().item()
        assert own_diff > 1e-4, f"camera {sec.cam_id} did not affect its own tokens"
        for other in STRIP_ORDER:
            if other == sec.cam_id:
                continue
            other_diff = (tok1[:, d_slices[other]] - tok0[:, d_slices[other]]).abs().max().item()
            assert other_diff == 0.0, f"camera {sec.cam_id} leaked into {other} ({other_diff})"


def test_deterministic_forward_backward_window_and_memory() -> None:
    import torch

    from python.train.scene_net import MEMORY_S, RESIDUAL_S, RESIDUAL_TOKENS, SceneNet

    torch.set_num_threads(1)
    assert MEMORY_S == 15.0

    torch.manual_seed(123)
    net_a = SceneNet(sector_tokens=True).train()
    net_a.gru_in_drop.p = 0.0
    torch.manual_seed(123)
    net_b = SceneNet(sector_tokens=True).train()
    net_b.gru_in_drop.p = 0.0

    assert net_a.stem.fc is None

    torch.manual_seed(5)
    img = torch.rand(2, 3, net_a.canvas_h, net_a.canvas_w)
    st_a = net_a.initial_state(batch=2)
    st_b = net_b.initial_state(batch=2)
    assert st_a.tokens.shape == (2, RESIDUAL_TOKENS, net_a.token_dim)
    assert st_a.mask.shape == (2, RESIDUAL_TOKENS)
    assert st_a.h.shape == (1, 2, net_a.gru_hidden)

    pa, sa = net_a.forward_batch(img, 0.2, st_a)
    pb, sb = net_b.forward_batch(img, 0.2, st_b)
    assert torch.equal(pa.lanes, pb.lanes)
    assert torch.equal(sa.h, sb.h)

    def _loss(p):
        return (
            p.lanes.pow(2).mean()
            + p.objects.pow(2).mean()
            + p.lane_gt.pow(2).mean()
            + p.curbs.pow(2).mean()
            + p.signs.pow(2).mean()
            + p.lane_valid.pow(2).mean()
            + p.curb_valid.pow(2).mean()
            + p.object_valid.pow(2).mean()
            + p.object_class.pow(2).mean()
            + p.sign_valid.pow(2).mean()
            + p.sign_class.pow(2).mean()
            + p.sign_state.pow(2).mean()
        )

    _loss(pa).backward()
    for name, param in net_a.named_parameters():
        assert param.grad is not None, f"dead param (no grad): {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"

    _loss(pb).backward()
    for (na, pa_), (_, pb_) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert torch.equal(pa_.grad, pb_.grad), f"non-deterministic grad for {na}"

    # forward_window parity vs step-by-step forward_batch with variable dt (including > RESIDUAL_S).
    net_a.eval()
    torch.manual_seed(9)
    seq = torch.rand(1, 3, 3, net_a.canvas_h, net_a.canvas_w)
    dts = torch.tensor([[0.1, 0.5, RESIDUAL_S + 0.25]], dtype=torch.float32)
    with torch.no_grad():
        pw, sw, _ = net_a.forward_window(seq, dts, net_a.initial_state(batch=1))
        st_loop = net_a.initial_state(batch=1)
        lanes_loop = []
        for t in range(3):
            pt, st_loop = net_a.forward_batch(seq[:, t], dts[:, t], st_loop)
            lanes_loop.append(pt.lanes)
        lanes_loop_t = torch.cat(lanes_loop, dim=0)
    assert torch.allclose(pw.lanes, lanes_loop_t, atol=1e-5)
    assert torch.allclose(sw.h, st_loop.h, atol=1e-5)
    assert torch.allclose(sw.mask, st_loop.mask, atol=1e-6)
    assert int((sw.mask <= RESIDUAL_S).sum().item()) == 1

    # grad_ckpt parity.
    torch.manual_seed(33)
    nc0 = SceneNet(cams=("main", "narrow"), sector_tokens=True).train()
    nc0.gru_in_drop.p = 0.0
    torch.manual_seed(33)
    nc1 = SceneNet(cams=("main", "narrow"), sector_tokens=True).train()
    nc1.gru_in_drop.p = 0.0
    nc1.grad_ckpt = True
    x2 = torch.rand(1, 3, nc0.canvas_h, nc0.canvas_w)
    p_nc0, _ = nc0.forward_batch(x2, 0.1, nc0.initial_state(batch=1))
    p_nc1, _ = nc1.forward_batch(x2, 0.1, nc1.initial_state(batch=1))
    assert torch.allclose(p_nc0.lanes, p_nc1.lanes, atol=1e-6)
    p_nc0.lanes.sum().backward()
    p_nc1.lanes.sum().backward()
    for (n0, g0), (_, g1) in zip(nc0.named_parameters(), nc1.named_parameters()):
        if g0.grad is not None:
            assert torch.allclose(g0.grad, g1.grad, atol=1e-5), f"grad_ckpt mismatch on {n0}"


def test_checkpoint_roundtrip_and_cli() -> None:
    import torch

    from python.train.epoch_ckpt import build_net, load_into_net
    from python.train.scene_net import SceneNet
    from python.train.train_scene import build_parser

    torch.set_num_threads(1)
    net = SceneNet(sector_tokens="2x2,main=2x4,narrow=2x4,dim=24").eval()
    weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for meta in (
        {"cams": list(net.cams), "scale": 1.0, "arch": net.pause_arch},
        {"cams": list(net.cams), "scale": 1.0, "sector_tokens": net.sector_tokens_cfg.to_dict()},
    ):
        rebuilt = build_net(meta, weights).eval()
        load_into_net(rebuilt, weights)
        assert rebuilt.sector_tokens_cfg == net.sector_tokens_cfg

    try:
        build_net({"backbone": "resnet18", "sector_tokens": True})
    except ValueError:
        pass
    else:
        raise AssertionError("pretrained backbone must reject sector_tokens")

    parser = build_parser()
    a0 = parser.parse_args([])
    assert not a0.sector_tokens
    a1 = parser.parse_args(["--sector-tokens"])
    assert a1.sector_tokens == "default"
    a2 = parser.parse_args(["--sector-tokens", "2x2,main=2x4,dim=16"])
    assert a2.sector_tokens == "2x2,main=2x4,dim=16"


def test_edge_cases_and_combos() -> None:
    import torch

    from python.train.scene_net import SceneNet

    torch.set_num_threads(1)
    net = SceneNet(scale=0.5, cam_age=True, aux_sensors=True, sector_tokens=True).eval()
    img = torch.rand(1, 3, net.canvas_h, net.canvas_w)
    ages = torch.zeros(1, 8)
    with torch.no_grad():
        pred, state = net.forward_batch(img, 0.1, net.initial_state(batch=1), ages=ages)
    assert pred.aux_depth is not None
    assert state.tokens.shape[-1] == net.sector_tokens_cfg.total_dim + 8

    proj = net.sector_token_proj
    for bad_feat in (
        torch.zeros(1, net.stem.out_channels, 6),
        torch.zeros(1, net.stem.out_channels + 1, 6, 8),
        torch.zeros(1, net.stem.out_channels, 0, 8),
    ):
        try:
            proj.project_sector("main", bad_feat)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for shape {tuple(bad_feat.shape)}")
    try:
        proj.project_sector("not_a_cam", torch.zeros(1, net.stem.out_channels, 6, 8))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown camera")


def _fingerprint(kw: dict) -> tuple[str, str, int]:
    """sha256 of (state_dict keys+values, 3-tick forward outputs + GRU state) for a seeded net."""
    import dataclasses
    import hashlib

    import torch

    from python.data.strip_writer import CANVAS_H, CANVAS_W
    from python.train.scene_net import SceneNet

    torch.manual_seed(5)
    net = SceneNet(**kw).eval()
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    torch.manual_seed(9)
    strips = torch.randn(2, 3, 3, CANVAS_H, CANVAS_W)
    state = net.initial_state(batch=2)
    o = hashlib.sha256()
    with torch.no_grad():
        for t in range(3):
            pred, state = net.forward_batch(strips[:, t], [0.1, 0.1], state)
            for f in dataclasses.fields(pred):
                v = getattr(pred, f.name)
                o.update(f.name.encode())
                if v is not None:
                    o.update(v.detach().cpu().contiguous().numpy().tobytes())
            for f in ("h", "tokens", "mask"):
                v = getattr(state, f)
                if v is not None:
                    o.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest(), o.hexdigest(), sum(p.numel() for p in net.parameters())


# Recorded from a clean `git archive origin/main` (bec57991, #380 laplace/lead merged) tree.
# state_dict SHA256 + param count are pinned cross-host. Float forward bytes vary by CPU/BLAS, so
# forward parity vs main uses portable summaries (_MAIN_BEC57991_FWD, allclose), and bit-exact
# forward parity is asserted same-host across all default-OFF spellings.
_MAIN_BEC57991_SD = {
    (): (
        "088e14c5937f7ab0bbd18db2e10c6dfd9ae878d896ae79971134dc238a792db6",
        2195486,
    ),
    (("laplace_uncert", True), ("lead_forecast", True)): (
        "c3d17f98a0c14a8a3ff035c588590b028713f2a80a48473a03e86b61329317cb",
        2394017,
    ),
}


# Recorded from a clean `git archive origin/main` (bec57991) tree; re-checked against clean
# `git archive origin/main` c3ed9da after #381 added the opt-in plan head: every recorded value is
# unchanged, and #381 only added pred.plan_traj/plan_action/plan_curvature, all None when
# --plan-head is OFF (state_dict SHA256 + nparams unchanged). Per output tensor of the
# _fingerprint forward (seed 5 init, seed 9 strips, 3 ticks): shape, mean, std, maxabs, and 8
# evenly spaced flattened samples. Compared with allclose(atol=1e-5, rtol=1e-4), which tolerates
# cross-CPU/BLAS rounding (~1e-6) but catches real default-OFF forward drift vs main.
_MAIN_BEC57991_FWD = {
    'default': (
        {
            'pred.lanes': ((2, 6, 16, 2), -0.0125728, 0.2350549, 0.6205196, (0.1770442, -0.0006650952, -0.2283551, 0.1039006, -0.04019942, -0.008113572, -0.4120377, 0.2003932)),
            'pred.lane_valid': ((2, 6), 0.531453, 0.07121774, 0.6418123, (0.535168, 0.5292059, 0.4352674, 0.4572726, 0.5349756, 0.5285537, 0.4357292, 0.4566211)),
            'pred.curbs': ((2, 2, 16, 2), -0.0003663785, 0.200741, 0.5121678, (0.08907564, -0.2612265, 0.09951286, 0.1476099, 0.3866098, 0.1465269, 0.5105767, -0.2557697)),
            'pred.curb_valid': ((2, 2), 0.5275361, 0.02621747, 0.5538097, (0.501132, 0.5538097, 0.501506, 0.5536966)),
            'pred.objects': ((2, 16, 8), -0.01021823, 0.2289789, 0.5899091, (-0.2215169, 0.1286323, 0.09529109, 0.5620457, -0.09091941, -0.02816396, 0.3227062, 0.1582301)),
            'pred.object_class': ((2, 16, 5), -0.03117875, 0.216202, 0.5734001, (0.1933778, -0.09377158, -0.5401661, 0.03555238, 0.2282159, -0.1530633, 0.1449436, 0.2584834)),
            'pred.object_valid': ((2, 16), 0.5057353, 0.0642852, 0.630496, (0.5279469, 0.4442264, 0.4081095, 0.5076158, 0.4477544, 0.4603384, 0.5767164, 0.5790026)),
            'pred.signs': ((2, 8, 4), -0.05412155, 0.2710967, 0.580991, (-0.1948711, 0.05677955, -0.3394179, -0.02025355, 0.3790665, 0.009203874, 0.06416506, -0.2223318)),
            'pred.sign_class': ((2, 8, 4), 0.0685596, 0.2407007, 0.4958747, (-0.3583774, 0.1669146, -0.2797937, 0.1459799, 0.06292062, 0.2588923, 0.4937456, 0.3661808)),
            'pred.sign_state': ((2, 8, 4), 0.0692267, 0.2744968, 0.8058108, (0.2956756, 0.2603682, 0.138274, -0.6371413, 0.04937628, -0.0173095, 0.4215493, 0.06549929)),
            'pred.sign_valid': ((2, 8), 0.5084539, 0.04315219, 0.5860972, (0.5860972, 0.5088318, 0.4273363, 0.5058832, 0.509481, 0.4857503, 0.495562, 0.5501143)),
            'pred.lane_gt': ((2, 14), 0.02026314, 0.264083, 0.5631027, (0.1418307, 0.4228614, -0.1806602, -0.4033928, -0.03079149, -0.3466329, 0.1882591, 0.562933)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': None,
            'pred.lane_gt_scale': None,
            'pred.objects_scale': None,
            'pred.lead_prob': None,
            'pred.lead_mu': None,
            'pred.lead_scale': None,
            'state.h': ((1, 2, 512), 0.0001522298, 0.1062335, 0.3031245, (-0.1134417, -0.1023522, 0.02709848, 0.2087837, -0.02769151, 0.06700108, 0.04317876, 0.0846337)),
            'state.tokens': ((2, 90, 512), 0.0005850815, 0.0410409, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2999566)),
            'state.mask': ((2, 90), 2.571111, 0.2725372, 2.6, (2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 0.0)),
        },
        {
            'pred.lanes': ((2, 6, 16, 2), -0.01328403, 0.2430616, 0.6409335, (0.1741472, 0.0350912, -0.2372563, 0.1929749, -0.07026171, -0.05796521, -0.4026654, 0.235985)),
            'pred.lane_valid': ((2, 6), 0.5288881, 0.07153983, 0.6373225, (0.5319328, 0.5284861, 0.4327419, 0.4522986, 0.5315712, 0.5279477, 0.4333067, 0.4518134)),
            'pred.curbs': ((2, 2, 16, 2), -0.004196802, 0.2103066, 0.5160748, (0.03114738, -0.262332, 0.1338761, 0.1092986, 0.4206413, 0.1607365, 0.5154201, -0.3005983)),
            'pred.curb_valid': ((2, 2), 0.5175941, 0.02955653, 0.5472839, (0.488011, 0.547017, 0.4880645, 0.5472839)),
            'pred.objects': ((2, 16, 8), -0.01373811, 0.2390313, 0.5762697, (-0.3185067, 0.1185003, 0.05036571, 0.5757554, -0.1035981, -0.01588403, 0.3484589, 0.1695831)),
            'pred.object_class': ((2, 16, 5), -0.03194061, 0.2179942, 0.6116841, (0.1838641, -0.1253382, -0.4853851, -0.001845762, 0.1920012, -0.1443575, 0.1226038, 0.2837498)),
            'pred.object_valid': ((2, 16), 0.5056832, 0.06485226, 0.6210496, (0.5439606, 0.4413752, 0.3995933, 0.4984301, 0.4482504, 0.4704508, 0.5616553, 0.5899716)),
            'pred.signs': ((2, 8, 4), -0.0546186, 0.2753948, 0.5790998, (-0.1580413, 0.01386593, -0.2671407, -0.03366455, 0.3504793, 0.01818516, 0.0600328, -0.2497253)),
            'pred.sign_class': ((2, 8, 4), 0.06962854, 0.2444647, 0.5178844, (-0.3473432, 0.2080657, -0.3040453, 0.1205276, 0.06947514, 0.2864672, 0.5172398, 0.3324523)),
            'pred.sign_state': ((2, 8, 4), 0.06206187, 0.2815757, 0.8201807, (0.2908739, 0.2234209, 0.1613529, -0.6346397, -0.02240441, -0.0008412767, 0.426712, 0.06959531)),
            'pred.sign_valid': ((2, 8), 0.5081654, 0.04521601, 0.5934656, (0.5934656, 0.5041161, 0.4274935, 0.5084927, 0.5074556, 0.4795835, 0.496797, 0.5489292)),
            'pred.lane_gt': ((2, 14), 0.03298424, 0.2521558, 0.5610849, (0.1079563, 0.4443438, -0.1345995, -0.3348605, -0.0304355, -0.2923227, 0.2035943, 0.5610582)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': None,
            'pred.lane_gt_scale': None,
            'pred.objects_scale': None,
            'pred.lead_prob': None,
            'pred.lead_mu': None,
            'pred.lead_scale': None,
            'state.h': ((1, 2, 512), 0.0009177184, 0.1587719, 0.4207364, (-0.1952501, -0.1657862, 0.04408649, 0.2946351, -0.04275773, 0.07027446, 0.06786573, 0.1526994)),
            'state.tokens': ((2, 90, 512), 0.001172889, 0.05803462, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2992822)),
            'state.mask': ((2, 90), 2.641111, 0.3906958, 2.7, (2.7, 2.7, 2.7, 2.7, 2.7, 2.7, 2.7, 0.0)),
        },
        {
            'pred.lanes': ((2, 6, 16, 2), -0.01361608, 0.2486276, 0.6798816, (0.1687783, 0.05409994, -0.2335967, 0.2356576, -0.08821539, -0.08435975, -0.4045435, 0.2519418)),
            'pred.lane_valid': ((2, 6), 0.5275705, 0.07192847, 0.6347781, (0.5291741, 0.5291017, 0.4317957, 0.4489193, 0.5288478, 0.528715, 0.4319182, 0.4485085)),
            'pred.curbs': ((2, 2, 16, 2), -0.006219271, 0.2166956, 0.5170188, (-0.008989833, -0.2567678, 0.1564736, 0.0905209, 0.4428066, 0.1636341, 0.5162815, -0.3193583)),
            'pred.curb_valid': ((2, 2), 0.5117883, 0.03063698, 0.5425233, (0.4810894, 0.5423272, 0.4812136, 0.5425233)),
            'pred.objects': ((2, 16, 8), -0.01617701, 0.2454338, 0.5833322, (-0.3725504, 0.1132676, 0.02471505, 0.5820987, -0.107219, -0.01446187, 0.3614699, 0.1765557)),
            'pred.object_class': ((2, 16, 5), -0.03238069, 0.2197334, 0.632867, (0.175937, -0.1421133, -0.4508962, -0.02015512, 0.1738144, -0.1381764, 0.1091764, 0.3046002)),
            'pred.object_valid': ((2, 16), 0.5057395, 0.06590857, 0.6171933, (0.5525494, 0.4388236, 0.3941388, 0.4929705, 0.4493421, 0.475284, 0.553596, 0.5973224)),
            'pred.signs': ((2, 8, 4), -0.05571857, 0.2780766, 0.5700148, (-0.1363064, -0.01404831, -0.2187788, -0.05256194, 0.3401258, 0.02182824, 0.05548233, -0.2657095)),
            'pred.sign_class': ((2, 8, 4), 0.07129465, 0.2485301, 0.5352211, (-0.3388463, 0.2254419, -0.3248781, 0.1038788, 0.07199763, 0.303125, 0.534364, 0.3207171)),
            'pred.sign_state': ((2, 8, 4), 0.05851862, 0.2868227, 0.8269572, (0.2806202, 0.206244, 0.1711317, -0.628957, -0.06997491, 0.01412257, 0.4285194, 0.07752341)),
            'pred.sign_valid': ((2, 8), 0.5081914, 0.04680104, 0.598262, (0.598262, 0.5028401, 0.4266581, 0.5094519, 0.5061935, 0.476697, 0.4973925, 0.5489485)),
            'pred.lane_gt': ((2, 14), 0.03685685, 0.2474957, 0.5615348, (0.08636609, 0.4480082, -0.1035852, -0.3018069, -0.03496337, -0.2752029, 0.2061315, 0.5615348)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': None,
            'pred.lane_gt_scale': None,
            'pred.objects_scale': None,
            'pred.lead_prob': None,
            'pred.lead_mu': None,
            'pred.lead_scale': None,
            'state.h': ((1, 2, 512), 0.0018295, 0.1862292, 0.4881262, (-0.2504833, -0.2034103, 0.05498468, 0.3308173, -0.05203569, 0.06110263, 0.08260334, 0.2005141)),
            'state.tokens': ((2, 90, 512), 0.001759153, 0.0710682, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3008959)),
            'state.mask': ((2, 90), 2.71, 0.484894, 2.8, (2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 0.0)),
        },
    ),
    'laplace_lead': (
        {
            'pred.lanes': ((2, 6, 16, 2), -0.0125728, 0.2350549, 0.6205196, (0.1770442, -0.0006650952, -0.2283551, 0.1039006, -0.04019942, -0.008113572, -0.4120377, 0.2003932)),
            'pred.lane_valid': ((2, 6), 0.531453, 0.07121774, 0.6418123, (0.535168, 0.5292059, 0.4352674, 0.4572726, 0.5349756, 0.5285537, 0.4357292, 0.4566211)),
            'pred.curbs': ((2, 2, 16, 2), -0.0003663785, 0.200741, 0.5121678, (0.08907564, -0.2612265, 0.09951286, 0.1476099, 0.3866098, 0.1465269, 0.5105767, -0.2557697)),
            'pred.curb_valid': ((2, 2), 0.5275361, 0.02621747, 0.5538097, (0.501132, 0.5538097, 0.501506, 0.5536966)),
            'pred.objects': ((2, 16, 8), -0.01021823, 0.2289789, 0.5899091, (-0.2215169, 0.1286323, 0.09529109, 0.5620457, -0.09091941, -0.02816396, 0.3227062, 0.1582301)),
            'pred.object_class': ((2, 16, 5), -0.03117875, 0.216202, 0.5734001, (0.1933778, -0.09377158, -0.5401661, 0.03555238, 0.2282159, -0.1530633, 0.1449436, 0.2584834)),
            'pred.object_valid': ((2, 16), 0.5057353, 0.0642852, 0.630496, (0.5279469, 0.4442264, 0.4081095, 0.5076158, 0.4477544, 0.4603384, 0.5767164, 0.5790026)),
            'pred.signs': ((2, 8, 4), -0.05412155, 0.2710967, 0.580991, (-0.1948711, 0.05677955, -0.3394179, -0.02025355, 0.3790665, 0.009203874, 0.06416506, -0.2223318)),
            'pred.sign_class': ((2, 8, 4), 0.0685596, 0.2407007, 0.4958747, (-0.3583774, 0.1669146, -0.2797937, 0.1459799, 0.06292062, 0.2588923, 0.4937456, 0.3661808)),
            'pred.sign_state': ((2, 8, 4), 0.0692267, 0.2744968, 0.8058108, (0.2956756, 0.2603682, 0.138274, -0.6371413, 0.04937628, -0.0173095, 0.4215493, 0.06549929)),
            'pred.sign_valid': ((2, 8), 0.5084539, 0.04315219, 0.5860972, (0.5860972, 0.5088318, 0.4273363, 0.5058832, 0.509481, 0.4857503, 0.495562, 0.5501143)),
            'pred.lane_gt': ((2, 14), 0.02026314, 0.264083, 0.5631027, (0.1418307, 0.4228614, -0.1806602, -0.4033928, -0.03079149, -0.3466329, 0.1882591, 0.562933)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': ((2, 6, 16, 2), 0.6952436, 0.1271917, 1.016523, (0.6176972, 0.8049874, 0.7496744, 0.8993444, 0.8655336, 0.7995846, 0.740606, 0.7907482)),
            'pred.lane_gt_scale': ((2, 13), 0.669298, 0.06867091, 0.8253428, (0.6232388, 0.5980595, 0.7305359, 0.6392074, 0.5716073, 0.6790082, 0.710139, 0.5892671)),
            'pred.objects_scale': ((2, 16, 8), 0.6988795, 0.1205601, 1.028715, (0.9560883, 0.7513956, 0.699549, 0.4271623, 0.5799941, 0.8348508, 0.5308901, 0.7416482)),
            'pred.lead_prob': ((2, 6), 0.488692, 0.04212132, 0.5774937, (0.4675964, 0.4781884, 0.4965574, 0.4599883, 0.4678254, 0.4780025, 0.4977465, 0.4608307)),
            'pred.lead_mu': ((2, 6, 4), 0.0279364, 0.2113453, 0.4072773, (0.131433, -0.1393228, 0.02029835, -0.1481781, 0.126389, -0.2503544, -0.2405144, 0.007158613)),
            'pred.lead_scale': ((2, 6, 4), 0.7031725, 0.08700978, 0.8659319, (0.7367131, 0.6684576, 0.7561825, 0.7079817, 0.7252691, 0.5413759, 0.8109795, 0.6955761)),
            'state.h': ((1, 2, 512), 0.0001522298, 0.1062335, 0.3031245, (-0.1134417, -0.1023522, 0.02709848, 0.2087837, -0.02769151, 0.06700108, 0.04317876, 0.0846337)),
            'state.tokens': ((2, 90, 512), 0.0005850815, 0.0410409, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2999566)),
            'state.mask': ((2, 90), 2.571111, 0.2725372, 2.6, (2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 0.0)),
        },
        {
            'pred.lanes': ((2, 6, 16, 2), -0.01328403, 0.2430616, 0.6409335, (0.1741472, 0.0350912, -0.2372563, 0.1929749, -0.07026171, -0.05796521, -0.4026654, 0.235985)),
            'pred.lane_valid': ((2, 6), 0.5288881, 0.07153983, 0.6373225, (0.5319328, 0.5284861, 0.4327419, 0.4522986, 0.5315712, 0.5279477, 0.4333067, 0.4518134)),
            'pred.curbs': ((2, 2, 16, 2), -0.004196802, 0.2103066, 0.5160748, (0.03114738, -0.262332, 0.1338761, 0.1092986, 0.4206413, 0.1607365, 0.5154201, -0.3005983)),
            'pred.curb_valid': ((2, 2), 0.5175941, 0.02955653, 0.5472839, (0.488011, 0.547017, 0.4880645, 0.5472839)),
            'pred.objects': ((2, 16, 8), -0.01373811, 0.2390313, 0.5762697, (-0.3185067, 0.1185003, 0.05036571, 0.5757554, -0.1035981, -0.01588403, 0.3484589, 0.1695831)),
            'pred.object_class': ((2, 16, 5), -0.03194061, 0.2179942, 0.6116841, (0.1838641, -0.1253382, -0.4853851, -0.001845762, 0.1920012, -0.1443575, 0.1226038, 0.2837498)),
            'pred.object_valid': ((2, 16), 0.5056832, 0.06485226, 0.6210496, (0.5439606, 0.4413752, 0.3995933, 0.4984301, 0.4482504, 0.4704508, 0.5616553, 0.5899716)),
            'pred.signs': ((2, 8, 4), -0.0546186, 0.2753948, 0.5790998, (-0.1580413, 0.01386593, -0.2671407, -0.03366455, 0.3504793, 0.01818516, 0.0600328, -0.2497253)),
            'pred.sign_class': ((2, 8, 4), 0.06962854, 0.2444647, 0.5178844, (-0.3473432, 0.2080657, -0.3040453, 0.1205276, 0.06947514, 0.2864672, 0.5172398, 0.3324523)),
            'pred.sign_state': ((2, 8, 4), 0.06206187, 0.2815757, 0.8201807, (0.2908739, 0.2234209, 0.1613529, -0.6346397, -0.02240441, -0.0008412767, 0.426712, 0.06959531)),
            'pred.sign_valid': ((2, 8), 0.5081654, 0.04521601, 0.5934656, (0.5934656, 0.5041161, 0.4274935, 0.5084927, 0.5074556, 0.4795835, 0.496797, 0.5489292)),
            'pred.lane_gt': ((2, 14), 0.03298424, 0.2521558, 0.5610849, (0.1079563, 0.4443438, -0.1345995, -0.3348605, -0.0304355, -0.2923227, 0.2035943, 0.5610582)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': ((2, 6, 16, 2), 0.6941245, 0.1324099, 1.060005, (0.6243269, 0.7988362, 0.7447613, 0.8691028, 0.8811272, 0.81211, 0.7463106, 0.7897217)),
            'pred.lane_gt_scale': ((2, 13), 0.6660887, 0.07503226, 0.8517947, (0.6248177, 0.6088977, 0.7303918, 0.633001, 0.5531007, 0.6773694, 0.7063262, 0.574915)),
            'pred.objects_scale': ((2, 16, 8), 0.7009029, 0.1257324, 1.075345, (0.984049, 0.7431549, 0.6971513, 0.4159184, 0.5881779, 0.8290058, 0.52795, 0.740854)),
            'pred.lead_prob': ((2, 6), 0.4940695, 0.0430616, 0.5832253, (0.4779468, 0.4754345, 0.5084757, 0.4637985, 0.4777834, 0.4755783, 0.5091535, 0.4641442)),
            'pred.lead_mu': ((2, 6, 4), 0.02862422, 0.2229192, 0.4850007, (0.1121836, -0.1506279, 0.02829187, -0.09601521, 0.09414691, -0.2742435, -0.2637011, 0.0149158)),
            'pred.lead_scale': ((2, 6, 4), 0.709907, 0.08770689, 0.8428315, (0.7289436, 0.6676639, 0.791733, 0.6887146, 0.7274935, 0.5387418, 0.8326533, 0.7136435)),
            'state.h': ((1, 2, 512), 0.0009177184, 0.1587719, 0.4207364, (-0.1952501, -0.1657862, 0.04408649, 0.2946351, -0.04275773, 0.07027446, 0.06786573, 0.1526994)),
            'state.tokens': ((2, 90, 512), 0.001172889, 0.05803462, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2992822)),
            'state.mask': ((2, 90), 2.641111, 0.3906958, 2.7, (2.7, 2.7, 2.7, 2.7, 2.7, 2.7, 2.7, 0.0)),
        },
        {
            'pred.lanes': ((2, 6, 16, 2), -0.01361608, 0.2486276, 0.6798816, (0.1687783, 0.05409994, -0.2335967, 0.2356576, -0.08821539, -0.08435975, -0.4045435, 0.2519418)),
            'pred.lane_valid': ((2, 6), 0.5275705, 0.07192847, 0.6347781, (0.5291741, 0.5291017, 0.4317957, 0.4489193, 0.5288478, 0.528715, 0.4319182, 0.4485085)),
            'pred.curbs': ((2, 2, 16, 2), -0.006219271, 0.2166956, 0.5170188, (-0.008989833, -0.2567678, 0.1564736, 0.0905209, 0.4428066, 0.1636341, 0.5162815, -0.3193583)),
            'pred.curb_valid': ((2, 2), 0.5117883, 0.03063698, 0.5425233, (0.4810894, 0.5423272, 0.4812136, 0.5425233)),
            'pred.objects': ((2, 16, 8), -0.01617701, 0.2454338, 0.5833322, (-0.3725504, 0.1132676, 0.02471505, 0.5820987, -0.107219, -0.01446187, 0.3614699, 0.1765557)),
            'pred.object_class': ((2, 16, 5), -0.03238069, 0.2197334, 0.632867, (0.175937, -0.1421133, -0.4508962, -0.02015512, 0.1738144, -0.1381764, 0.1091764, 0.3046002)),
            'pred.object_valid': ((2, 16), 0.5057395, 0.06590857, 0.6171933, (0.5525494, 0.4388236, 0.3941388, 0.4929705, 0.4493421, 0.475284, 0.553596, 0.5973224)),
            'pred.signs': ((2, 8, 4), -0.05571857, 0.2780766, 0.5700148, (-0.1363064, -0.01404831, -0.2187788, -0.05256194, 0.3401258, 0.02182824, 0.05548233, -0.2657095)),
            'pred.sign_class': ((2, 8, 4), 0.07129465, 0.2485301, 0.5352211, (-0.3388463, 0.2254419, -0.3248781, 0.1038788, 0.07199763, 0.303125, 0.534364, 0.3207171)),
            'pred.sign_state': ((2, 8, 4), 0.05851862, 0.2868227, 0.8269572, (0.2806202, 0.206244, 0.1711317, -0.628957, -0.06997491, 0.01412257, 0.4285194, 0.07752341)),
            'pred.sign_valid': ((2, 8), 0.5081914, 0.04680104, 0.598262, (0.598262, 0.5028401, 0.4266581, 0.5094519, 0.5061935, 0.476697, 0.4973925, 0.5489485)),
            'pred.lane_gt': ((2, 14), 0.03685685, 0.2474957, 0.5615348, (0.08636609, 0.4480082, -0.1035852, -0.3018069, -0.03496337, -0.2752029, 0.2061315, 0.5615348)),
            'pred.ctl_steer': None,
            'pred.ctl_throttle': None,
            'pred.ctl_brake': None,
            'pred.aux_depth': None,
            'pred.aux_depth_far': None,
            'pred.aux_sem_logits': None,
            'pred.road_edge': None,
            'pred.stop_line': None,
            'pred.plan_traj': None,
            'pred.plan_action': None,
            'pred.plan_curvature': None,
            'pred.lanes_scale': ((2, 6, 16, 2), 0.6937872, 0.136118, 1.085702, (0.627214, 0.7941223, 0.7391472, 0.8531222, 0.8898323, 0.8177378, 0.7503113, 0.7894551)),
            'pred.lane_gt_scale': ((2, 13), 0.6648252, 0.07868206, 0.8634695, (0.6248555, 0.614621, 0.7317586, 0.6314209, 0.5438992, 0.6807988, 0.703283, 0.5666853)),
            'pred.objects_scale': ((2, 16, 8), 0.702082, 0.1292378, 1.100847, (0.9982924, 0.7391735, 0.6954018, 0.4108339, 0.5954517, 0.8241142, 0.5247694, 0.7403639)),
            'pred.lead_prob': ((2, 6), 0.4962259, 0.04379894, 0.5854781, (0.4825803, 0.4747367, 0.5139716, 0.4655671, 0.4826891, 0.4747329, 0.5141231, 0.4656565)),
            'pred.lead_mu': ((2, 6, 4), 0.02852122, 0.2312123, 0.5326523, (0.103021, -0.1571152, 0.04177864, -0.06367511, 0.07001022, -0.2920473, -0.2740655, 0.02041405)),
            'pred.lead_scale': ((2, 6, 4), 0.7135741, 0.08932908, 0.8679901, (0.7204694, 0.6668038, 0.8121053, 0.6799794, 0.7250115, 0.539385, 0.8470284, 0.7210358)),
            'state.h': ((1, 2, 512), 0.0018295, 0.1862292, 0.4881262, (-0.2504833, -0.2034103, 0.05498468, 0.3308173, -0.05203569, 0.06110263, 0.08260334, 0.2005141)),
            'state.tokens': ((2, 90, 512), 0.001759153, 0.0710682, 0.9871747, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3008959)),
            'state.mask': ((2, 90), 2.71, 0.484894, 2.8, (2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 0.0)),
        },
    ),
}


def test_sector_laplace_lead_checkpoint_roundtrip() -> None:
    """sector_tokens + laplace_uncert + lead_forecast together: build_net reload is bit-exact."""
    import dataclasses

    import torch

    from python.train.epoch_ckpt import build_net, load_into_net
    from python.train.scene_net import SceneNet
    from python.train.train_scene import build_parser

    torch.set_num_threads(1)

    def _same_outputs(a: Any, b: Any) -> None:
        for f in dataclasses.fields(a):
            va, vb = getattr(a, f.name), getattr(b, f.name)
            assert (va is None) == (vb is None), f"{f.name}: presence differs"
            if va is not None:
                assert torch.equal(va, vb), f"{f.name}: reload output differs"

    combos = [
        dict(sector_tokens=True, laplace_uncert=True, lead_forecast=True),
        dict(sector_tokens="3x3,main=4x4,dim=16", laplace_uncert=True, lead_forecast=True),
        dict(sector_tokens=True, laplace_uncert=True, lead_forecast=True, cam_age=True),
        dict(sector_tokens=True, laplace_uncert=True, lead_forecast=True, ctl=True, cond_dim=5, route_cond=True),
        dict(sector_tokens=True, laplace_uncert=True),
        dict(sector_tokens=True, lead_forecast=True),
    ]
    for kw in combos:
        torch.manual_seed(3)
        net = SceneNet(**kw).eval()
        assert net.sector_tokens and net.laplace_uncert == kw.get("laplace_uncert", False)
        assert net.lead_forecast == kw.get("lead_forecast", False)
        weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        base = {"cams": list(net.cams), "scale": 1.0, "cam_age": bool(kw.get("cam_age")),
                "ctl": bool(kw.get("ctl")), "ctl_cond_dim": int(kw.get("cond_dim", 0)),
                "route_cond": bool(kw.get("route_cond"))}
        metas = {
            "full": dict(base, arch=net.pause_arch, sector_tokens=net.sector_tokens_cfg.to_dict(),
                         laplace_uncert=net.laplace_uncert, lead_forecast=net.lead_forecast),
            "arch_only": dict(base, arch=net.pause_arch),
            "meta_flags_no_arch": dict(base, sector_tokens=net.sector_tokens_cfg.to_dict(),
                                       laplace_uncert=net.laplace_uncert, lead_forecast=net.lead_forecast),
        }
        ages = torch.zeros(2, 8) if kw.get("cam_age") else None
        cond = torch.full((2, 5), 0.3) if kw.get("cond_dim") else None
        route = torch.zeros(2, 5) if kw.get("route_cond") else None
        torch.manual_seed(11)
        strips = torch.rand(2, 3, 3, net.canvas_h, net.canvas_w)
        for name, meta in metas.items():
            rebuilt = build_net(meta, weights).eval()
            load_into_net(rebuilt, weights)
            assert rebuilt.sector_tokens_cfg == net.sector_tokens_cfg, (kw, name)
            assert rebuilt.laplace_uncert == net.laplace_uncert, (kw, name)
            assert rebuilt.lead_forecast == net.lead_forecast, (kw, name)
            assert rebuilt.pause_arch == net.pause_arch, (kw, name, rebuilt.pause_arch, net.pause_arch)
            got = rebuilt.state_dict()
            assert list(got) == list(weights), (kw, name)
            for k in weights:
                assert torch.equal(got[k].cpu(), weights[k]), f"{kw} {name}: weight {k} not bit-exact"
            s1 = net.initial_state(batch=2)
            s2 = rebuilt.initial_state(batch=2)
            with torch.no_grad():
                for t in range(3):
                    p1, s1 = net.forward_batch(strips[:, t], [0.1, 0.1], s1, ages=ages, cond=cond, route=route)
                    p2, s2 = rebuilt.forward_batch(strips[:, t], [0.1, 0.1], s2, ages=ages, cond=cond, route=route)
                    _same_outputs(p1, p2)
                    assert torch.equal(s1.h, s2.h) and torch.equal(s1.tokens, s2.tokens), (kw, name)
            if net.laplace_uncert:
                assert p1.lanes_scale is not None and p1.objects_scale is not None
            if net.lead_forecast:
                assert p1.lead_mu is not None and p1.lead_prob is not None

    # A pretrained-backbone meta must still reject the combo loudly.
    try:
        build_net({"backbone": "resnet18", "sector_tokens": True, "laplace_uncert": True, "lead_forecast": True})
    except ValueError:
        pass
    else:
        raise AssertionError("pretrained backbone must reject sector_tokens + laplace/lead")

    args = build_parser().parse_args(["--sector-tokens", "--laplace-uncert", "--lead-forecast"])
    assert args.sector_tokens == "default" and args.laplace_uncert is True and args.lead_forecast is True
    args0 = build_parser().parse_args([])
    assert args0.sector_tokens is None and args0.laplace_uncert is False and args0.lead_forecast is False


def test_default_off_fingerprint_matches_main() -> None:
    """Default-OFF (and #380 laplace/lead ON, sector OFF) match origin/main bec57991
    (forward golden re-checked vs c3ed9da: only #381 plan fields, None when OFF, were added).

    Cross-host: state_dict SHA256 + nparams pin, plus portable forward summaries vs main
    (allclose atol=1e-5, rtol=1e-4). Same-host: bit-exact forward across OFF spellings.
    """
    import torch

    torch.set_num_threads(1)
    for key, (want_sd, want_nparams) in _MAIN_BEC57991_SD.items():
        flags = dict(key)
        base_sd, base_fwd, base_n = _fingerprint(dict(flags))
        _assert_forward_matches_main(flags)
        assert (base_sd, base_n) == (want_sd, want_nparams), (
            f"{flags}: state_dict/nparams {(base_sd, base_n)} != origin/main bec57991 {(want_sd, want_nparams)}"
        )
        for off in ({"sector_tokens": False}, {"sector_tokens": None}, {"sector_tokens": "off"}):
            got_sd, got_fwd, got_n = _fingerprint(dict(flags, **off))
            assert (got_sd, got_n) == (want_sd, want_nparams), (
                f"{flags} {off}: state_dict/nparams {(got_sd, got_n)} != origin/main bec57991 {(want_sd, want_nparams)}"
            )
            assert got_fwd == base_fwd, f"{flags} {off}: forward SHA {got_fwd} != default-omitted {base_fwd}"


def test_token_grid_orientation_and_row_major_order() -> None:
    """Kills pool (gw, gh) swap (M04) and token flatten reorder (M05) on non-square grids."""
    import torch
    import torch.nn.functional as functional

    from python.train.sector_tokens import SectorTokenProjector, parse_sector_tokens

    torch.set_num_threads(1)
    torch.manual_seed(23)
    # main/narrow default 2x4 plus an explicit 3x5 so gh != gw and gh, gw > 2.
    cfg = parse_sector_tokens("3x5,repeatL=2x4,dim=16")
    proj = SectorTokenProjector(64, cfg).eval()
    with torch.no_grad():
        # Trained-like positional embedding: distinct per token so order errors are visible.
        proj.pos_embed.copy_(torch.randn_like(proj.pos_embed))
    slices = cfg.token_slices()

    def _cell_constant(values: Any, gh: int, gw: int, h: int, w: int) -> Any:
        # values (C, gh, gw) -> (1, C, h, w), constant inside each adaptive-pool bin.
        return values.repeat_interleave(h // gh, 1).repeat_interleave(w // gw, 2)[None]

    for cam in ("main", "repeatL", "pillarL"):
        gh, gw = cfg.grid_for(cam)
        assert gh != gw, (cam, gh, gw)
        h, w = gh * 4, gw * 4

        # M05: distinct value per (channel, cell); compare to an independent row-major reference.
        g = torch.Generator().manual_seed(100 + gh * 10 + gw)
        cells = torch.randn(64, gh, gw, generator=g) * 2.0
        feat = _cell_constant(cells, gh, gw, h, w)
        with torch.no_grad():
            got = proj.project_sector(cam, feat)
            pooled = functional.adaptive_avg_pool2d(feat, (gh, gw))
            assert torch.allclose(pooled[0], cells, atol=1e-6)
            per_cell = proj.proj(pooled)[0]  # (D, gh, gw)
            ref = torch.stack([per_cell[:, r, c] for r in range(gh) for c in range(gw)], dim=0)[None]
            ref = proj.norm(ref + proj.pos_embed[:, slices[cam], :])
        assert got.shape == (1, gh * gw, cfg.token_dim), (cam, tuple(got.shape))
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (
            f"{cam}: token order/layout differs from row-major (gh, gw) reference, "
            f"max diff {(got - ref).abs().max().item():.3e}"
        )

        # M04: orientation. Left/right split must separate token COLUMNS, top/bottom split token ROWS.
        # Zero pos-embed here so tokens on the same side of a split are identical.
        saved_pos = proj.pos_embed.detach().clone()
        with torch.no_grad():
            proj.pos_embed.zero_()
        ones = torch.ones(64, gh, gw)

        def _halves(mask_a: Any) -> tuple[Any, Any]:
            a = torch.where(mask_a, ones, torch.zeros_like(ones))
            return _cell_constant(a, gh, gw, h, w), _cell_constant(1.0 - a, gh, gw, h, w)

        cols = torch.arange(gw)[None, :].expand(gh, gw)
        rows = torch.arange(gh)[:, None].expand(gh, gw)
        left, right = _halves(cols < gw // 2)
        top, bottom = _halves(rows < gh // 2)
        with torch.no_grad():
            d_lr = (proj.project_sector(cam, left) - proj.project_sector(cam, right)).abs().mean(-1)[0]
            d_tb = (proj.project_sector(cam, top) - proj.project_sector(cam, bottom)).abs().mean(-1)[0]
        d_lr = d_lr.reshape(gh, gw)
        d_tb = d_tb.reshape(gh, gw)
        # Same side of the vertical split -> identical tokens across the left/right pair (diff 0);
        # opposite sides -> differ. So within each half the diff is constant per column group.
        left_cols = [c for c in range(gw) if c < gw // 2]
        right_cols = [c for c in range(gw) if c >= gw // 2]
        for r in range(gh):
            for group in (left_cols, right_cols):
                vals = d_lr[r, group]
                assert (vals - vals[0]).abs().max().item() < 1e-5, (
                    f"{cam}: left/right split does not follow token columns: {d_lr.tolist()}"
                )
        top_rows = [r for r in range(gh) if r < gh // 2]
        bot_rows = [r for r in range(gh) if r >= gh // 2]
        for c in range(gw):
            for group in (top_rows, bot_rows):
                vals = d_tb[group, c]
                assert (vals - vals[0]).abs().max().item() < 1e-5, (
                    f"{cam}: top/bottom split does not follow token rows: {d_tb.tolist()}"
                )
        # And the split must actually be visible across the boundary.
        lr_tok = proj.project_sector(cam, left).detach().reshape(gh, gw, -1)
        assert (lr_tok[:, left_cols].mean(1) - lr_tok[:, right_cols].mean(1)).abs().max().item() > 1e-4, (
            f"{cam}: left vs right halves indistinguishable"
        )
        tb_tok = proj.project_sector(cam, top).detach().reshape(gh, gw, -1)
        assert (tb_tok[top_rows].mean(0) - tb_tok[bot_rows].mean(0)).abs().max().item() > 1e-4, (
            f"{cam}: top vs bottom halves indistinguishable"
        )
        with torch.no_grad():
            proj.pos_embed.copy_(saved_pos)


def test_pos_embed_slice_is_per_camera() -> None:
    """Kills M11: every camera must add its own pos-embed slice, not slice 0."""
    import torch
    import torch.nn.functional as functional

    from python.train.sector_tokens import SectorTokenProjector, parse_sector_tokens

    torch.set_num_threads(1)
    torch.manual_seed(29)
    cfg = parse_sector_tokens(True)
    proj = SectorTokenProjector(64, cfg).eval()
    slices = cfg.token_slices()
    with torch.no_grad():
        # Distinct, non-zero embedding per global token index.
        n, d = cfg.total_tokens, cfg.token_dim
        idx = torch.arange(n, dtype=torch.float32)[:, None]
        dim = torch.arange(d, dtype=torch.float32)[None, :]
        proj.pos_embed.copy_((1.0 + idx) * torch.cos(0.37 * dim + 0.11 * idx)[None] + 0.5 * idx[None])
    starts = {cam: slices[cam].start for cam in cfg.cams}
    assert starts[cfg.cams[0]] == 0 and all(starts[c] > 0 for c in cfg.cams[1:])

    g = torch.Generator().manual_seed(7)
    for cam in cfg.cams:
        gh, gw = cfg.grid_for(cam)
        feat = torch.randn(2, 64, gh * 3, gw * 3, generator=g)
        with torch.no_grad():
            got = proj.project_sector(cam, feat)
            tokens = proj.proj(functional.adaptive_avg_pool2d(feat, (gh, gw))).flatten(2).transpose(1, 2)
            own = proj.norm(tokens + proj.pos_embed[:, slices[cam], :])
            zero = proj.norm(tokens + proj.pos_embed[:, : gh * gw, :])
        assert torch.allclose(got, own, atol=1e-5, rtol=1e-5), (
            f"{cam}: pos-embed slice {slices[cam]} not applied, max diff {(got - own).abs().max().item():.3e}"
        )
        if slices[cam].start != 0 and slices[cam].stop - slices[cam].start == gh * gw:
            assert not torch.allclose(own, zero, atol=1e-4), f"{cam}: own slice indistinguishable from slice 0"
            assert not torch.allclose(got, zero, atol=1e-4), f"{cam}: read pos-embed slice 0"


def test_sector_tokens_cli_reaches_training() -> None:
    """Kills M15: --sector-tokens must reach train_directory from main() and _recipe_stage_kwargs."""
    import contextlib
    import io
    import os

    import python.train.train_scene as ts

    specs = (
        ([], None),
        (["--sector-tokens"], "default"),
        (["--sector-tokens", "2x2,main=2x4,dim=16"], "2x2,main=2x4,dim=16"),
        (["--sector-tokens", "off"], "off"),
    )

    # Recipe path: kwargs built for each supervised stage.
    for argv, want in specs:
        args = ts.build_parser().parse_args(argv)
        for stage in ("1", "2"):
            kw = ts._recipe_stage_kwargs(
                args,
                stage,
                {"strip_roots": (ROOT,), "holdout_root": ROOT, "cam_names": None},
            )
            assert "sector_tokens" in kw and kw["sector_tokens"] == want, (
                f"_recipe_stage_kwargs stage {stage} {argv}: sector_tokens={kw.get('sector_tokens')!r}, want {want!r}"
            )

    # main() path: intercept train_directory and capture its kwargs (no training runs).
    class _Captured(Exception):
        pass

    captured: dict = {}
    orig_td = ts.train_directory
    orig_env = os.environ.get("GVD_DATA_DIR")

    def _fake(holdout_root: Any, **kw: Any) -> dict:
        captured.clear()
        captured.update(kw)
        raise _Captured

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "data").mkdir()
        (base / "strips").mkdir()
        try:
            os.environ["GVD_DATA_DIR"] = str(base / "data")
            ts.train_directory = _fake
            for argv, want in specs:
                captured.clear()
                full = ["--strips", str(base / "strips"), "--no-panel", "--no-resume", *argv]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        ts.main(full)
                except _Captured:
                    pass
                assert captured, f"main({argv}) never called train_directory"
                assert captured.get("sector_tokens") == want, (
                    f"main({argv}): train_directory sector_tokens={captured.get('sector_tokens')!r}, want {want!r}"
                )
        finally:
            ts.train_directory = orig_td
            if orig_env is None:
                os.environ.pop("GVD_DATA_DIR", None)
            else:
                os.environ["GVD_DATA_DIR"] = orig_env


def _forward_summaries(kw: dict) -> list[dict]:
    """Per-tick output summaries (same recipe as the recorded origin/main bec57991 golden)."""
    import dataclasses

    import torch

    from python.data.strip_writer import CANVAS_H, CANVAS_W
    from python.train.scene_net import SceneNet

    torch.manual_seed(5)
    net = SceneNet(**kw).eval()
    torch.manual_seed(9)
    strips = torch.randn(2, 3, 3, CANVAS_H, CANVAS_W)
    state = net.initial_state(batch=2)
    ticks = []
    with torch.no_grad():
        for t in range(3):
            pred, state = net.forward_batch(strips[:, t], [0.1, 0.1], state)
            row = {}
            for f in dataclasses.fields(pred):
                row["pred." + f.name] = getattr(pred, f.name)
            for f in ("h", "tokens", "mask"):
                row["state." + f] = getattr(state, f)
            ticks.append({k: (None if v is None else v.detach().cpu()) for k, v in row.items()})
    return ticks


def _assert_forward_matches_main(flags: dict) -> None:
    import torch

    key = "laplace_lead" if flags.get("laplace_uncert") else "default"
    golden = _MAIN_BEC57991_FWD[key]
    ticks = _forward_summaries(dict(flags))
    assert len(ticks) == len(golden) == 3
    for t, (got, want) in enumerate(zip(ticks, golden)):
        assert set(got) == set(want), (flags, t, sorted(set(got) ^ set(want)))
        for name, ref in want.items():
            v = got[name]
            if ref is None or v is None:
                assert ref is None and v is None, f"{flags} tick {t} {name}: None-ness differs from origin/main"
                continue
            shape, mean, std, maxabs, vals = ref
            assert tuple(v.shape) == tuple(shape), f"{flags} tick {t} {name}: shape {tuple(v.shape)} != main {tuple(shape)}"
            f = v.float().reshape(-1)
            n = f.numel()
            k = len(vals)
            idx = sorted(set(round(i * (n - 1) / 7) for i in range(8))) if k > 1 or n > 1 else [0]
            assert len(idx) == k, (name, idx, k)
            stats = torch.tensor(
                [float(f.double().mean()), float(f.double().std(unbiased=False)), float(f.abs().max())],
                dtype=torch.float64,
            )
            ref_stats = torch.tensor([mean, std, maxabs], dtype=torch.float64)
            assert torch.allclose(stats, ref_stats, atol=1e-5, rtol=1e-4), (
                f"{flags} tick {t} {name}: stats {stats.tolist()} != origin/main {ref_stats.tolist()}"
            )
            samples = f[idx].double()
            ref_samples = torch.tensor(vals, dtype=torch.float64)
            assert torch.allclose(samples, ref_samples, atol=1e-5, rtol=1e-4), (
                f"{flags} tick {t} {name}: samples differ from origin/main bec57991, "
                f"max diff {(samples - ref_samples).abs().max().item():.3e}"
            )


def test_bench_script_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "bench.json"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "bench_sector_tokens.py"),
            "--reps",
            "1",
            "--threads",
            "1",
            "--presets",
            "tiny,small",
            "--json",
            str(out_json),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, f"bench failed: {res.stderr}\n{res.stdout}"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert "results" in data and len(data["results"]) == 2
        for row in data["results"]:
            assert row["preset"] in ("tiny", "small")
            assert row["params_sector_tokens"] > row["params_baseline"]
            assert row["ms_baseline"] > 0.0 and row["ms_sector_tokens"] > 0.0
            assert row["est_total_vram_gb"] <= 4.0
            assert row["peak_rss_gb"] <= 12.0
            assert row["within_vram_budget"] is True
            assert row["within_rss_budget"] is True


def main() -> int:
    tests = [
        test_config_geometry_and_defaults,
        test_hypothesis_config_invariants,
        test_default_off_bit_exact,
        test_spatial_preservation_and_sector_isolation,
        test_deterministic_forward_backward_window_and_memory,
        test_checkpoint_roundtrip_and_cli,
        test_edge_cases_and_combos,
        test_sector_laplace_lead_checkpoint_roundtrip,
        test_default_off_fingerprint_matches_main,
        test_token_grid_orientation_and_row_major_order,
        test_pos_embed_slice_is_per_camera,
        test_sector_tokens_cli_reaches_training,
        test_bench_script_smoke,
    ]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print("PASS test_sector_tokens.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
