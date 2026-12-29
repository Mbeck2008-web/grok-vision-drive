#!/usr/bin/env python3
"""Adversarial & property-based test suite for RepViT-M1.1 + FPN96 + Stride-4 Depth + Temporal GRU.

Run standalone or via pytest:
    python scripts/test_repvit_fpn_encoder.py
    pytest -q -W error -p no:cacheprovider scripts/test_repvit_fpn_encoder.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from python.models.repvit_fpn_encoder import (
    ConvBN,
    FPN96Neck,
    RepViTBlock,
    RepViTFPNConfig,
    RepViTFPNEncoder,
    RepViTFPNOutput,
    RepViTM11Backbone,
    RepViTTokenMixer,
    SpatialTokenTemporalGRU,
    Stride4MetricDepthHead,
    VramBudgetReport,
    assert_pascal_fp32,
    estimate_vram_budget,
)

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except Exception:
    _HAS_HYPOTHESIS = False


def _make_small_config(**overrides) -> RepViTFPNConfig:
    """Fast CPU-friendly config preserving exact architectural invariants."""
    base = dict(
        dims=(16, 32, 64, 128),
        depths=(1, 1, 2, 1),
        fpn_channels=32,
        depth_hidden_channels=16,
        token_grid_h=4,
        token_grid_w=6,
        token_dim=32,
        gru_hidden_dim=48,
    )
    base.update(overrides)
    return RepViTFPNConfig(**base)


def test_default_param_count_and_vram_budgets() -> None:
    """Full RepViT-M1.1 + FPN96 + Depth + Temporal GRU matches ~6.17M spec and <=0.60 GB live VRAM."""
    cfg = RepViTFPNConfig()
    model = RepViTFPNEncoder(cfg)

    report_640 = model.estimate_vram_budget(height=480, width=640, batch_size=1)
    report_768 = model.estimate_vram_budget(height=576, width=768, batch_size=1)
    report_960 = model.estimate_vram_budget(height=720, width=960, batch_size=1)

    assert isinstance(report_640, VramBudgetReport)
    # Backbone + FPN + Depth should closely match the 6.17M benchmark spec
    core_params = report_640.backbone_params + report_640.fpn_params + report_640.depth_params
    assert 5_500_000 <= core_params <= 7_200_000, f"Unexpected core params: {core_params}"
    assert 5_500_000 <= report_640.total_params <= 8_000_000, f"Unexpected total params: {report_640.total_params}"
    assert report_640.total_params == (
        report_640.backbone_params
        + report_640.fpn_params
        + report_640.depth_params
        + report_640.temporal_params
    )
    assert report_640.param_mb > 0.0

    for label, rep in [("480x640", report_640), ("576x768", report_768), ("720x960", report_960)]:
        assert rep.estimated_vram_gb <= 0.60, f"{label} exceeded 0.60 GB: {rep.estimated_vram_gb:.4f}"
        assert rep.estimated_vram_gb <= 4.00, f"{label} exceeded 4.00 GB hard cap"
        assert rep.within_live_budget is True, f"{label} should be within live budget"
        assert rep.within_hard_cap is True, f"{label} should be within hard cap"

    # Larger resolution must estimate strictly more VRAM than smaller resolution
    assert report_960.estimated_vram_gb > report_768.estimated_vram_gb > report_640.estimated_vram_gb

    # Oversized batch must trip live budget (and huge batch trips hard cap)
    report_big = model.estimate_vram_budget(height=720, width=960, batch_size=16)
    assert report_big.within_live_budget is False
    assert report_big.estimated_vram_gb > cfg.live_vram_budget_gb

    report_huge = model.estimate_vram_budget(height=720, width=960, batch_size=128)
    assert report_huge.within_hard_cap is False
    assert report_huge.estimated_vram_gb > cfg.hard_vram_cap_gb

    # Invalid arguments rejected
    for bad_kw in [
        dict(height=0, width=640, batch_size=1),
        dict(height=480, width=630, batch_size=1),
        dict(height=16, width=32, batch_size=1),
        dict(height=480, width=640, batch_size=0),
    ]:
        try:
            model.estimate_vram_budget(**bad_kw)
            raise AssertionError(f"Expected ValueError for {bad_kw}")
        except ValueError:
            pass


def test_tier_c_and_tier_d_exact_shapes() -> None:
    """Exact output shapes on Tier C (720x960) and Tier D (576x768, 480x640) resolutions."""
    cfg = _make_small_config()
    model = RepViTFPNEncoder(cfg).eval()

    cases = [
        (720, 960, 180, 240),  # Tier C
        (576, 768, 144, 192),  # Tier D 768p
        (480, 640, 120, 160),  # Tier D 640p
    ]
    with torch.no_grad():
        for h, w, dh, dw in cases:
            x = torch.zeros(1, 3, h, w, dtype=torch.float32)
            out = model(x)
            assert isinstance(out, RepViTFPNOutput)
            assert out.pyramid["p2"].shape == (1, cfg.fpn_channels, h // 4, w // 4)
            assert out.pyramid["p3"].shape == (1, cfg.fpn_channels, h // 8, w // 8)
            assert out.pyramid["p4"].shape == (1, cfg.fpn_channels, h // 16, w // 16)
            assert out.pyramid["p5"].shape == (1, cfg.fpn_channels, math.ceil(h / 32), math.ceil(w / 32))
            assert out.depth_m is not None
            assert out.depth_m.shape == (1, 1, dh, dw)
            assert out.sky_logit is not None
            assert out.sky_logit.shape == (1, 1, dh, dw)
            assert out.spatial_tokens.shape == (1, cfg.token_grid_h * cfg.token_grid_w, cfg.token_dim)
            assert out.temporal_tokens.shape == (1, cfg.token_grid_h * cfg.token_grid_w, cfg.gru_hidden_dim)
            assert out.hidden_state.shape == (1, cfg.token_grid_h * cfg.token_grid_w, cfg.gru_hidden_dim)

    # Also verify full default RepViT-M1.1 single forward on 64x64 + meta/real shape consistency
    full_model = RepViTFPNEncoder(RepViTFPNConfig()).eval()
    with torch.no_grad():
        out_full = full_model(torch.zeros(1, 3, 64, 64, dtype=torch.float32))
        assert out_full.pyramid["p2"].shape == (1, 96, 16, 16)
        assert out_full.depth_m is not None
        assert out_full.depth_m.shape == (1, 1, 16, 16)

        # run_depth=False skips depth head cleanly
        out_nodepth = full_model(torch.zeros(1, 3, 64, 64, dtype=torch.float32), run_depth=False)
        assert out_nodepth.depth_m is None
        assert out_nodepth.sky_logit is None


def test_structural_reparameterization_equivalence_and_branch_removal() -> None:
    """fuse() folds BN + merges 3x3 + 1x1 + identity into single DWConv, numerically equivalent & idempotent."""
    torch.manual_seed(1337)
    cfg = _make_small_config()
    model = RepViTFPNEncoder(cfg)

    # Run a few training-mode passes with non-trivial inputs so BN running stats diverge from 0/1
    model.train()
    for step in range(4):
        x_tr = torch.randn(2, 3, 64, 64, dtype=torch.float32) * (1.5 + step * 0.25) + (0.4 - step * 0.2)
        _ = model(x_tr)

    # Perturb BN weights/biases/running stats explicitly to catch any folding bug
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 2.0)
                m.bias.uniform_(-0.5, 0.5)
                m.running_mean.uniform_(-1.0, 1.0)
                m.running_var.uniform_(0.2, 3.0)

    model.eval()
    assert model.is_fused is False

    x_eval = torch.randn(2, 3, 64, 96, dtype=torch.float32)
    with torch.no_grad():
        out_unfused = model(x_eval)

    # Count unfused branches before fuse()
    mixers = [m for m in model.modules() if isinstance(m, RepViTTokenMixer)]
    assert len(mixers) > 0
    for mx in mixers:
        assert mx.is_fused is False
        assert mx.dw3 is not None and mx.dw1 is not None and mx.bn_id is not None
        assert mx.fused_dw is None

    # Reparameterize / fuse
    ret = model.reparameterize()
    assert ret is model
    assert model.is_fused is True

    # Verify all parallel branches and BNs are removed
    for mx in mixers:
        assert mx.is_fused is True
        assert mx.dw3 is None and mx.dw1 is None and mx.bn_id is None
        assert isinstance(mx.fused_dw, torch.nn.Conv2d)
        assert mx.fused_dw.kernel_size == (3, 3)
        assert mx.fused_dw.groups == mx.dim
        assert mx.fused_dw.bias is not None

    for m in model.modules():
        if isinstance(m, ConvBN):
            assert m.is_fused is True
            assert m.bn is None
            assert m.conv.bias is not None

    # No BatchNorm2d should remain anywhere in the fused backbone
    remaining_bns = [m for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(remaining_bns) == 0, f"Found residual BNs after fuse(): {len(remaining_bns)}"

    with torch.no_grad():
        out_fused = model(x_eval)

    # Numerical equivalence check (< 1e-4 max abs diff in FP32 eval)
    for k in ("p2", "p3", "p4", "p5"):
        diff = (out_unfused.pyramid[k] - out_fused.pyramid[k]).abs().max().item()
        assert diff < 1e-4, f"fuse() pyramid[{k}] drift too high: {diff}"

    assert out_unfused.depth_m is not None and out_fused.depth_m is not None
    depth_diff = (out_unfused.depth_m - out_fused.depth_m).abs().max().item()
    assert depth_diff < 1e-4, f"fuse() depth_m drift too high: {depth_diff}"

    tok_diff = (out_unfused.temporal_tokens - out_fused.temporal_tokens).abs().max().item()
    assert tok_diff < 1e-4, f"fuse() temporal_tokens drift too high: {tok_diff}"

    # Idempotence: calling fuse() a second time produces bit-identical output
    model.fuse()
    assert model.is_fused is True
    with torch.no_grad():
        out_fused_2 = model(x_eval)
    assert torch.equal(out_fused.depth_m, out_fused_2.depth_m)
    assert torch.equal(out_fused.temporal_tokens, out_fused_2.temporal_tokens)


def test_pascal_fp32_guards_and_config_validation() -> None:
    """Strict Pascal SM 6.1 FP32 guards reject fp16/bf16/flash-attn, bad shapes, and NaN/Inf."""
    # Config guards
    for flag in ("use_fp16", "use_bf16", "use_flash_attn"):
        try:
            RepViTFPNConfig(**{flag: True})
            raise AssertionError(f"Expected ValueError for {flag}=True")
        except ValueError:
            pass

    # Invalid depth bounds / spatial grid collapse
    for bad_cfg in [
        dict(min_depth_m=0.0, max_depth_m=100.0),
        dict(min_depth_m=-1.0, max_depth_m=100.0),
        dict(min_depth_m=50.0, max_depth_m=50.0),
        dict(min_depth_m=float("nan"), max_depth_m=100.0),
        dict(min_depth_m=0.5, max_depth_m=float("inf")),
        dict(token_grid_h=1, token_grid_w=8),  # vertical collapse forbidden!
        dict(token_grid_h=4, token_grid_w=1),
        dict(dims=(64, 128, 256)),  # wrong stage count
        dict(dims=(63, 128, 256, 512)),  # odd stem dim
        dict(depths=(2, 2, 0, 2)),
        dict(live_vram_budget_gb=5.0, hard_vram_cap_gb=4.0),
    ]:
        try:
            RepViTFPNConfig(**bad_cfg)
            raise AssertionError(f"Expected ValueError for config {bad_cfg}")
        except ValueError:
            pass

    model = RepViTFPNEncoder(_make_small_config()).eval()

    # Non-tensor rejected with TypeError
    try:
        assert_pascal_fp32("not a tensor")  # type: ignore[arg-type]
        raise AssertionError("Expected TypeError for non-tensor")
    except TypeError:
        pass

    # Wrong dtypes rejected with ValueError
    for bad_dtype in (torch.float16, torch.bfloat16, torch.float64, torch.uint8, torch.int32):
        x_bad = torch.zeros(1, 3, 64, 64, dtype=bad_dtype)
        try:
            model(x_bad)
            raise AssertionError(f"Expected ValueError for dtype={bad_dtype}")
        except ValueError:
            pass

    # Bad rank / channels / spatial dimensions rejected
    for shape in [
        (3, 64, 64),         # 3D
        (1, 3, 64, 64, 1),   # 5D
        (0, 3, 64, 64),      # B == 0
        (1, 4, 64, 64),      # C != 3
        (1, 3, 16, 64),      # H < 32
        (1, 3, 64, 16),      # W < 32
        (1, 3, 40, 64),      # H % 16 != 0
        (1, 3, 64, 50),      # W % 16 != 0
    ]:
        x_bad = torch.zeros(shape, dtype=torch.float32)
        try:
            model(x_bad)
            raise AssertionError(f"Expected ValueError for shape={shape}")
        except ValueError:
            pass

    # Strict NaN / +Inf / -Inf rejection by default
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        x_nf = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
        x_nf[0, 1, 7, 9] = bad_val
        try:
            model(x_nf)
            raise AssertionError(f"Expected ValueError for non-finite value {bad_val}")
        except ValueError:
            pass

    # Opt-in sanitize_nonfinite=True replaces non-finite cleanly and produces finite outputs
    model_san = RepViTFPNEncoder(_make_small_config(sanitize_nonfinite=True)).eval()
    x_nf = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
    x_nf[0, 0, 0, 0] = float("nan")
    x_nf[0, 1, 1, 1] = float("inf")
    x_nf[0, 2, 2, 2] = float("-inf")
    with torch.no_grad():
        out_san = model_san(x_nf)
    assert out_san.depth_m is not None
    assert torch.isfinite(out_san.depth_m).all()
    assert torch.isfinite(out_san.temporal_tokens).all()


def test_metric_depth_invariants_and_gradient_flow() -> None:
    """Metric depth is strictly finite, positive, bounded in [min, max], and differentiable."""
    torch.manual_seed(42)
    cfg = _make_small_config(min_depth_m=0.75, max_depth_m=85.0)
    model = RepViTFPNEncoder(cfg).train()

    # Extreme large-magnitude inputs should still yield strictly bounded finite depth
    x = torch.randn(2, 3, 64, 64, dtype=torch.float32) * 1e3
    out = model(x)
    assert out.depth_m is not None
    assert torch.isfinite(out.depth_m).all()
    assert (out.depth_m >= cfg.min_depth_m).all()
    assert (out.depth_m <= cfg.max_depth_m).all()
    assert (out.depth_m > 0.0).all()

    # Verify gradient flows back through depth head, FPN, backbone, and temporal GRU
    loss = out.depth_m.mean() + out.temporal_tokens.pow(2).mean()
    loss.backward()
    grads_present = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    total_params_tensors = sum(1 for _ in model.parameters())
    assert grads_present == total_params_tensors, f"Missing/non-finite grads: {grads_present}/{total_params_tensors}"

    # Verify exact log-space midpoint and boundary mapping (kills log_span corruption)
    dh = Stride4MetricDepthHead(fpn_channels=8, hidden_channels=8, min_depth_m=2.0, max_depth_m=32.0).eval()
    with torch.no_grad():
        for p in dh.parameters():
            p.zero_()
        p2_zero = torch.zeros(1, 8, 4, 4, dtype=torch.float32)
        d_mid, _ = dh(p2_zero)
        expected_mid = math.sqrt(2.0 * 32.0)
        assert (d_mid - expected_mid).abs().max().item() < 1e-5, f"Expected midpoint {expected_mid}, got {d_mid.mean().item()}"

        dh.head[-1].bias[0] = 50.0  # type: ignore[index]
        d_hi, _ = dh(p2_zero)
        assert (d_hi - 32.0).abs().max().item() < 1e-4

        dh.head[-1].bias[0] = -50.0  # type: ignore[index]
        d_lo, _ = dh(p2_zero)
        assert (d_lo - 2.0).abs().max().item() < 1e-4


def test_temporal_gru_state_carry_reset_and_validation() -> None:
    """Temporal GRU carries state across ticks, resets deterministically on reset_mask, and validates inputs."""
    torch.manual_seed(7)
    cfg = _make_small_config()
    model = RepViTFPNEncoder(cfg).eval()

    x0 = torch.randn(2, 3, 64, 64, dtype=torch.float32)
    x1 = torch.randn(2, 3, 64, 64, dtype=torch.float32)

    with torch.no_grad():
        out0 = model(x0)
        out1_carried = model(x1, hidden_state=out0.hidden_state)
        out1_fresh = model(x1, hidden_state=None)

        # State carry must change output relative to fresh run
        assert not torch.allclose(out1_carried.temporal_tokens, out1_fresh.temporal_tokens, atol=1e-6)

        # Full reset_mask=[True, True] must be bit-identical to fresh run
        mask_all = torch.tensor([True, True], dtype=torch.bool)
        out1_reset_all = model(x1, hidden_state=out0.hidden_state, reset_mask=mask_all)
        assert torch.equal(out1_reset_all.temporal_tokens, out1_fresh.temporal_tokens)
        assert torch.equal(out1_reset_all.hidden_state, out1_fresh.hidden_state)

        # Partial reset_mask=[True, False]: batch 0 matches fresh, batch 1 matches carried!
        mask_partial = torch.tensor([True, False], dtype=torch.bool)
        out1_partial = model(x1, hidden_state=out0.hidden_state, reset_mask=mask_partial)
        assert torch.equal(out1_partial.temporal_tokens[0], out1_fresh.temporal_tokens[0])
        assert torch.equal(out1_partial.temporal_tokens[1], out1_carried.temporal_tokens[1])

        # Explicit reset_state() helper matches fresh run
        zero_state = model.temporal_gru.reset_state(batch_size=2)
        out1_zero = model(x1, hidden_state=zero_state)
        assert torch.equal(out1_zero.temporal_tokens, out1_fresh.temporal_tokens)

        # Validation of bad hidden_state / bad reset_mask
        bad_h_shape = torch.zeros(2, 1, cfg.gru_hidden_dim, dtype=torch.float32)
        bad_h_dtype = torch.zeros_like(out0.hidden_state, dtype=torch.float16)
        bad_h_nan = out0.hidden_state.clone()
        bad_h_nan[0, 0, 0] = float("nan")

        for bad_h in (bad_h_shape, bad_h_dtype, bad_h_nan):
            try:
                model(x1, hidden_state=bad_h)
                raise AssertionError("Expected ValueError for invalid hidden_state")
            except ValueError:
                pass

        for bad_mask in (
            torch.tensor([True], dtype=torch.bool),
            torch.tensor([[True, False]], dtype=torch.bool),
            torch.tensor([1, 0], dtype=torch.int64),
        ):
            try:
                model(x1, hidden_state=out0.hidden_state, reset_mask=bad_mask)
                raise AssertionError("Expected ValueError for invalid reset_mask")
            except ValueError:
                pass


def test_fpn_top_down_fusion_propagates_deep_context() -> None:
    """FPN96 top-down pathway must propagate stride-32 context down to p4, p3, and p2."""
    torch.manual_seed(99)
    fpn = FPN96Neck(in_dims=(16, 32, 64, 128), fpn_channels=32).eval()
    c2 = torch.randn(1, 16, 16, 16, dtype=torch.float32)
    c3 = torch.randn(1, 32, 8, 8, dtype=torch.float32)
    c4 = torch.randn(1, 64, 4, 4, dtype=torch.float32)
    c5_a = torch.zeros(1, 128, 2, 2, dtype=torch.float32)
    c5_b = torch.ones(1, 128, 2, 2, dtype=torch.float32) * 5.0
    with torch.no_grad():
        out_a = fpn([c2, c3, c4, c5_a])
        out_b = fpn([c2, c3, c4, c5_b])
    for key in ("p4", "p3", "p2"):
        diff = (out_a[key] - out_b[key]).abs().max().item()
        assert diff > 1e-4, f"FPN top-down failed to propagate c5 into {key} (diff={diff})"


def test_timm_loader_missing_dependency_clean_error() -> None:
    """load_timm_weights never runs automatically and fails cleanly if timm is unavailable."""
    model = RepViTFPNEncoder(_make_small_config())
    # Block timm import deterministically to prove lazy import & clean ImportError
    saved = sys.modules.get("timm")
    sys.modules["timm"] = None  # type: ignore[assignment]
    try:
        try:
            model.load_timm_weights()
            raise AssertionError("Expected ImportError when timm is unavailable")
        except ImportError as exc:
            assert "timm" in str(exc).lower()
    finally:
        if saved is None:
            sys.modules.pop("timm", None)
        else:
            sys.modules["timm"] = saved


def _check_property_case(h_mult: int, w_mult: int, min_d: float, max_d: float, r0: bool, r1: bool) -> None:
    h = h_mult * 32
    w = w_mult * 32
    cfg = _make_small_config(min_depth_m=min_d, max_depth_m=max_d)
    model = RepViTFPNEncoder(cfg).eval()
    x0 = torch.randn(2, 3, h, w, dtype=torch.float32)
    x1 = torch.randn(2, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        o0 = model(x0)
        assert o0.depth_m is not None
        assert o0.depth_m.shape == (2, 1, h // 4, w // 4)
        assert torch.isfinite(o0.depth_m).all()
        assert (o0.depth_m >= min_d).all() and (o0.depth_m <= max_d).all()

        mask = torch.tensor([r0, r1], dtype=torch.bool)
        o1_m = model(x1, hidden_state=o0.hidden_state, reset_mask=mask)
        o1_f = model(x1, hidden_state=None)
        if r0:
            assert torch.equal(o1_m.temporal_tokens[0], o1_f.temporal_tokens[0])
        if r1:
            assert torch.equal(o1_m.temporal_tokens[1], o1_f.temporal_tokens[1])


if _HAS_HYPOTHESIS:

    @settings(max_examples=12, deadline=None)
    @given(
        h_mult=st.integers(min_value=1, max_value=4),
        w_mult=st.integers(min_value=1, max_value=4),
        min_d=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        span=st.floats(min_value=1.0, max_value=200.0, allow_nan=False, allow_infinity=False),
        r0=st.booleans(),
        r1=st.booleans(),
    )
    def test_property_shapes_depth_and_reset(
        h_mult: int, w_mult: int, min_d: float, span: float, r0: bool, r1: bool
    ) -> None:
        _check_property_case(h_mult, w_mult, min_d, min_d + span, r0, r1)

else:

    def test_property_shapes_depth_and_reset() -> None:
        rng = random.Random(20261228)
        for _ in range(12):
            h_mult = rng.randint(1, 4)
            w_mult = rng.randint(1, 4)
            min_d = rng.uniform(0.1, 5.0)
            span = rng.uniform(1.0, 200.0)
            _check_property_case(h_mult, w_mult, min_d, min_d + span, rng.choice([True, False]), rng.choice([True, False]))


def main() -> int:
    tests = [
        test_default_param_count_and_vram_budgets,
        test_tier_c_and_tier_d_exact_shapes,
        test_structural_reparameterization_equivalence_and_branch_removal,
        test_pascal_fp32_guards_and_config_validation,
        test_metric_depth_invariants_and_gradient_flow,
        test_temporal_gru_state_carry_reset_and_validation,
        test_fpn_top_down_fusion_propagates_deep_context,
        test_timm_loader_missing_dependency_clean_error,
        test_property_shapes_depth_and_reset,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
