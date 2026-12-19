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
# Only state_dict SHA256 + param count are pinned cross-host; float forward bytes vary by CPU/BLAS,
# so forward parity is asserted bit-exact same-host across all default-OFF spellings.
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
    """Default-OFF (and #380 laplace/lead ON, sector OFF) match origin/main bec57991 state_dict & stay bit-exact same-host."""
    import torch

    torch.set_num_threads(1)
    for key, (want_sd, want_nparams) in _MAIN_BEC57991_SD.items():
        flags = dict(key)
        base_sd, base_fwd, base_n = _fingerprint(dict(flags))
        assert (base_sd, base_n) == (want_sd, want_nparams), (
            f"{flags}: state_dict/nparams {(base_sd, base_n)} != origin/main bec57991 {(want_sd, want_nparams)}"
        )
        for off in ({"sector_tokens": False}, {"sector_tokens": None}, {"sector_tokens": "off"}):
            got_sd, got_fwd, got_n = _fingerprint(dict(flags, **off))
            assert (got_sd, got_n) == (want_sd, want_nparams), (
                f"{flags} {off}: state_dict/nparams {(got_sd, got_n)} != origin/main bec57991 {(want_sd, want_nparams)}"
            )
            assert got_fwd == base_fwd, f"{flags} {off}: forward SHA {got_fwd} != default-omitted {base_fwd}"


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
        test_bench_script_smoke,
    ]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print("PASS test_sector_tokens.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
