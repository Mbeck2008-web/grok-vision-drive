#!/usr/bin/env python3
# gvd-ci: requires torch
"""Fail-first offline test suite for RV-DeferNet-Live-v2 (Breakthrough P3 PR 3, Tier-1 live shader).

Spec: /workspace/shared-cache/breakthrough-p3-rv-model-arch.md (Sections 1, 4.1, 4.3) and
prototype /workspace/gvd-breakthrough/p3-rv-model-arch/bench_deferred_shader.py.

Covers:
1. Lazy import (no torch at module import), architecture parity with the prototype (1,027,780 params, 27-ch input).
2. Hard architectural zero-residual sky lock (bit-exact, adversarial weights, forced delta, -0.0 sign bit).
3. tunnel_fade_alpha gating and blend = sigmoid(w) * (0.25 + 0.75 * bgfill_mask).
4. Raw-geometry toggle OFF: exact zero-copy identity, no mutation, no forward pass, no model build.
5. Recurrent state: carry-over, flow warp, disocclusion, explicit + automatic resets (clip, frame jump,
   backward frame, ego jump, yaw jump, resolution change).
6. Pure-FP32 Pascal guard, fail-closed config validation, VRAM / param budgets.
7. Optional hook / wrapper compatible with rv_clip_bundle.apply_diffusion_toggle.
8. Safety isolation (no safety-path imports).

Runnable standalone (UTF-8, cp1252, /tmp no-PYTHONPATH, pytest=None stdlib fallback) and pytest -q -W error.
"""
from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from python.viz import rv_defernet_live as D  # noqa: E402

H, W = 64, 96


def _gbuf(h=H, w=W, seed=0, sky_rows=None, tunnel=1.0, bgfill=0.0):
    rng = np.random.default_rng(seed)
    g = rng.random((h, w, 15)).astype(np.float32)
    g[..., 4:7] = g[..., 4:7] * 2.0 - 1.0
    g[..., 11:15] = g[..., 11:15] * 2.0 - 1.0
    rows = h // 3 if sky_rows is None else sky_rows
    g[..., 9] = 0.0
    g[:rows, :, 9] = 1.0
    g[..., 10] = tunnel
    g[..., 8] = bgfill
    return g


def _shader(**kw):
    kw.setdefault("enabled", True)
    return D.RVDeferNetLiveShader(D.DeferNetLiveConfig(**kw))


def _force_heads(shader, rgb_bias=3.0, w_bias=2.0, hid_scale=1.0, seed=1):
    """Make the zero-init heads produce a large, nonzero residual (simulates a trained / adversarial net)."""
    m = shader._ensure_model()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
        m.head_rgb.weight.copy_(torch.randn(m.head_rgb.weight.shape, generator=gen) * 0.3)
        m.head_rgb.bias.copy_(torch.tensor([rgb_bias, -rgb_bias, rgb_bias * 0.5, w_bias]))
        m.head_hid.weight.mul_(hid_scale)


def _expect_error(fn, label, exc=D.RVDeferNetError):
    try:
        fn()
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"{label}: raised {type(e).__name__} instead of {exc.__name__}: {e}") from e
    raise AssertionError(f"{label}: did not raise {exc.__name__}")


def test_lazy_import_and_architecture_parity() -> None:
    code = (
        "import sys; sys.path.insert(0, %r); import python.viz.rv_defernet_live as D; "
        "assert 'torch' not in sys.modules, 'torch imported at module import'; "
        "bad=[m for m in sys.modules if m.startswith(('python.control','python.runtime'))]; "
        "assert not bad, bad; print('lazy OK')" % str(REPO_ROOT)
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert r.returncode == 0, r.stderr
    assert "lazy OK" in r.stdout

    assert D.GBUFFER_CHANNELS == 15 and D.HIDDEN_CHANNELS == 8 and D.TEMPORAL_CHANNELS == 12
    assert D.INPUT_CHANNELS == 27
    assert D.GBUFFER_LAYOUT["rgb"] == (0, 3)
    assert D.GBUFFER_LAYOUT["bgfill_mask"] == (8, 9)
    assert D.GBUFFER_LAYOUT["sky_mask"] == (9, 10)
    assert D.GBUFFER_LAYOUT["tunnel_fade_alpha"] == (10, 11)
    assert D.GBUFFER_LAYOUT["bev_mem_proj"] == (11, 15)

    m = D.build_defernet_model()
    n = D.count_parameters(m)
    assert n == 1_027_780, n
    assert D.EXPECTED_PARAMS == 1_027_780
    assert isinstance(m.unshuffle, torch.nn.PixelUnshuffle) and m.unshuffle.downscale_factor == 2
    assert m.stem.in_channels == 27 * 4 and m.stem.out_channels == 48
    assert m.hi_skip[0].in_channels == 27 and m.hi_skip[0].out_channels == 16
    assert (m.down1.out_channels, m.down2.out_channels, m.down3.out_channels) == (80, 128, 192)
    assert m.head_rgb.out_channels == 4 and m.head_hid.out_channels == 8
    # zero-init head_rgb -> identity at step 0
    assert float(m.head_rgb.weight.detach().abs().max()) == 0.0 and float(m.head_rgb.bias.detach().abs().max()) == 0.0
    for p in m.parameters():
        assert p.dtype == torch.float32
    # parity with the prototype when it is available on this box
    proto = Path("/workspace/gvd-breakthrough/p3-rv-model-arch/bench_deferred_shader.py")
    if proto.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("bench_deferred_shader", proto)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["bench_deferred_shader"] = mod
        spec.loader.exec_module(mod)
        pm = mod.RVDeferNetLiveV2()
        assert sum(p.numel() for p in pm.parameters()) == n
        a = {k: tuple(v.shape) for k, v in pm.state_dict().items()}
        b = {k: tuple(v.shape) for k, v in m.state_dict().items()}
        assert a == b, "state dict layout differs from prototype"
        torch.manual_seed(3)
        pm.load_state_dict({k: torch.randn_like(v) * 0.3 for k, v in pm.state_dict().items()})
        m.load_state_dict(pm.state_dict())
        g = torch.rand(1, 15, 32, 48)
        g[:, 9:10] = (torch.arange(32).view(1, 1, 32, 1) < 10).float()
        pr, ph, dv = torch.rand(1, 3, 32, 48), torch.rand(1, 8, 32, 48) - 0.5, torch.ones(1, 1, 32, 48)
        pm.eval()
        m.eval()
        with torch.no_grad():
            o1, h1 = pm(g, pr, ph, dv)
            o2, h2 = m(g, pr, ph, dv)
        assert torch.equal(o1, o2) and torch.equal(h1, h2)
    print("lazy import + architecture parity (1,027,780 params) OK")


def test_sky_lock_bit_exact() -> None:
    s = _shader()
    _force_heads(s, rgb_bias=50.0)
    g = _gbuf(seed=2)
    raw = g[..., 0:3].copy()
    raw[0, 0] = -0.0
    raw[0, 1] = 1.0
    g[..., 0:3] = raw
    before = raw.tobytes()
    out = s.shade(raw, g, clip_id="a", frame_index=0)
    assert out is not raw
    sky = g[..., 9] >= 0.5
    assert sky.any() and (~sky).any()
    assert out[sky].tobytes() == raw[sky].tobytes(), "sky not bit-exact"
    assert float(np.abs(out[sky].astype(np.float64) - raw[sky].astype(np.float64)).max()) == 0.0
    assert np.signbit(out[0, 0]).all(), "-0.0 sky sign bit lost"
    assert float(np.abs(out[~sky] - raw[~sky]).max()) > 0.05, "non-sky pixels were not refined"
    assert raw.tobytes() == before, "raw_rgb mutated"
    assert out.dtype == np.float32 and out.shape == raw.shape
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0

    # CHW layout also bit-exact
    s2 = _shader()
    _force_heads(s2, rgb_bias=50.0)
    gc = np.ascontiguousarray(g.transpose(2, 0, 1))
    rc = np.ascontiguousarray(raw.transpose(2, 0, 1))
    oc = s2.shade(rc, gc)
    assert oc.shape == rc.shape
    skc = gc[9] >= 0.5
    for c in range(3):
        assert oc[c][skc].tobytes() == rc[c][skc].tobytes()

    # caller raw_rgb differs from gbuffer rgb: locks and residuals are relative to raw_rgb
    s4 = _shader()
    _force_heads(s4, rgb_bias=50.0)
    raw_alt = np.clip(raw * 0.5 + 0.25, 0.0, 1.0).astype(np.float32)
    raw_alt[0, 2] = -0.0
    out4 = s4.shade(raw_alt, g)
    assert out4[sky].tobytes() == raw_alt[sky].tobytes(), "sky locked to gbuffer rgb, not raw_rgb"
    s5 = _shader()
    out5 = s5.shade(raw_alt, g)  # zero-init -> identity on raw_alt
    assert np.array_equal(out5, raw_alt) and out5[0, 2].tobytes() == raw_alt[0, 2].tobytes()

    # zero-init model: whole frame equals raw (identity at step 0), sky included
    s3 = _shader()
    out3 = s3.shade(raw, g)
    assert np.array_equal(out3, np.clip(raw, 0.0, 1.0))
    print("sky lock bit-exact OK")


def test_sky_lock_threshold_boundary_negative_zero() -> None:
    s = _shader()
    g = _gbuf(h=32, w=32, seed=3)
    sky = np.zeros((32, 32), dtype=bool)
    sky[:16, :] = True
    g[..., 9] = 0.0
    g[sky, 9] = np.float32(0.5)
    raw = g[..., 0:3].copy()
    raw[0, 0] = np.float32(-0.0)
    raw[1, 1, 0] = np.float32(-0.0)
    assert np.signbit(raw[0, 0]).all()
    out = s.shade(raw, g)
    assert out[sky].tobytes() == raw[sky].tobytes(), "sky_mask == 0.5 must lock raw sky bits"
    assert np.signbit(out[0, 0]).all(), "-0.0 sky sign bit lost at sky_mask == 0.5"

    s2 = _shader()
    gc = np.ascontiguousarray(g.transpose(2, 0, 1))
    rc = np.ascontiguousarray(raw.transpose(2, 0, 1))
    oc = s2.shade(rc, gc)
    for c in range(3):
        assert oc[c][sky].tobytes() == rc[c][sky].tobytes(), "CHW sky_mask == 0.5 must lock raw sky bits"
    print("sky lock threshold boundary negative zero OK")


def test_tunnel_gate_and_blend_formula() -> None:
    g = _gbuf(seed=4, tunnel=1.0, bgfill=0.0)
    g[..., 0:3] = 0.5  # mid-grey so residuals never hit the [0, 1] clamp
    raw = g[..., 0:3].copy()
    sky = g[..., 9] >= 0.5
    ns = ~sky

    def run(gg):
        s = _shader()
        _force_heads(s)
        return s.shade(raw, gg)

    # tunnel alpha 0 -> no change anywhere (gate closes even though tunnel is also a network input)
    g0 = g.copy()
    g0[..., 10] = 0.0
    assert np.array_equal(run(g0), raw)
    gneg = g.copy()
    gneg[..., 10] = -3.0
    assert np.array_equal(run(gneg), raw), "negative tunnel alpha must clamp to 0"
    base = run(g)
    assert float(np.abs(base - raw)[ns].max()) > 0.05

    # Exact gate / blend algebra on forced head outputs (independent of network inputs).
    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a))

    raw_t = t(raw.transpose(2, 0, 1))[None]
    sky_t = t(g[..., 9])[None, None]
    gen = torch.Generator().manual_seed(11)
    delta = torch.rand(raw_t.shape, generator=gen) - 0.5
    w = torch.randn(1, 1, H, W, generator=gen)
    ones = torch.ones(1, 1, H, W)

    def comp(tun, bg):
        bl = D.blend_weight(w, bg)
        return D.compose_locked(raw_t, delta, bl, sky_t, tun)[0].numpy().transpose(1, 2, 0)

    zero_bg = torch.zeros(1, 1, H, W)
    full = comp(ones, zero_bg)
    resid = full - raw
    assert float(np.abs(resid[ns]).max()) > 0.01
    assert np.allclose((comp(ones * 0.5, zero_bg) - raw)[ns], 0.5 * resid[ns], atol=1e-6)
    assert np.allclose((comp(ones * 0.25, zero_bg) - raw)[ns], 0.25 * resid[ns], atol=1e-6)
    assert np.array_equal(comp(ones * 0.0, zero_bg), raw)
    assert np.array_equal(comp(ones * -4.0, zero_bg), raw)
    assert np.array_equal(comp(ones * 9.0, zero_bg), full)
    assert full[sky].tobytes() == raw[sky].tobytes()

    # blend = sigmoid(w) * (0.25 + 0.75 * bgfill)
    bg1 = comp(ones, ones) - raw
    bgh = comp(ones, ones * 0.5) - raw
    good = np.abs(bg1[ns]) > 1e-4
    assert good.sum() > 100
    r0 = resid[ns][good] / bg1[ns][good]
    rh = bgh[ns][good] / bg1[ns][good]
    assert np.allclose(r0, 0.25, atol=5e-4), (r0.min(), r0.max())
    assert np.allclose(rh, 0.625, atol=5e-4), (rh.min(), rh.max())
    sig = torch.sigmoid(w)[0, 0].numpy()
    exp = delta[0].numpy().transpose(1, 2, 0) * sig[..., None]
    assert np.allclose(bg1[ns], exp[ns], atol=1e-5)
    assert np.allclose(resid[ns], 0.25 * exp[ns], atol=1e-5)
    # bgfill outside [0, 1] clamps
    assert torch.equal(D.blend_weight(w, ones * 3.0), D.blend_weight(w, ones))
    assert torch.equal(D.blend_weight(w, ones * -2.0), D.blend_weight(w, zero_bg))

    # end-to-end: bgfill=1 gives more authority than bgfill=0 on the same frame
    s1 = _shader()
    _force_heads(s1)
    g_b1 = g.copy()
    g_b1[..., 8] = 1.0
    o_b1 = s1.shade(raw, g_b1)
    s0 = _shader()
    _force_heads(s0)
    o_b0 = s0.shade(raw, g)
    assert float(np.abs(o_b1 - raw)[ns].mean()) > float(np.abs(o_b0 - raw)[ns].mean())
    print("tunnel gate + blend formula OK")


def test_toggle_off_zero_copy() -> None:
    s = D.RVDeferNetLiveShader()
    assert s.config.enabled is False, "default must be OFF"
    g = _gbuf(seed=5)
    raw = g[..., 0:3]
    out = s.shade(raw, g)
    assert out is raw
    assert s.model is None, "model built while disabled"
    assert s.forward_count == 0
    raw2 = np.ascontiguousarray(raw)
    raw2.setflags(write=False)
    assert s(raw2, g) is raw2
    # hook path
    hook = D.RVDeferNetLiveHook()
    assert hook.enabled is False
    assert hook(raw, gbuffer=g) is raw
    assert D.apply_defernet_live(raw, hook, gbuffer=g) is raw
    assert D.apply_defernet_live(raw, None) is raw
    # enabled hook runs the shader
    hook.set_enabled(True)
    o = hook(raw, gbuffer=g)
    assert o is not raw and o.shape == raw.shape
    hook.set_enabled(False)
    assert hook(raw, gbuffer=g) is raw
    _expect_error(lambda: hook.set_enabled(1), "non-bool enable", exc=(D.RVDeferNetError, TypeError))
    # disabled hook never touches the shader, even with a broken gbuffer
    hook_off = D.RVDeferNetLiveHook()

    def _boom(*a, **k):
        raise AssertionError("disabled hook called the shader")

    hook_off.shader.shade = _boom  # type: ignore[method-assign]
    assert hook_off(raw, gbuffer="garbage") is raw
    assert hook_off(raw, None, gbuffer=g) is raw
    assert hook_off.shader.forward_count == 0 and hook_off.shader.model is None
    assert D.apply_defernet_live(raw, hook_off, gbuffer="garbage") is raw
    # enabled without gbuffer fails closed
    s_on = _shader()
    _expect_error(lambda: s_on.shade(raw, None), "enabled without gbuffer")
    print("toggle OFF zero-copy OK")


def test_recurrent_state_and_resets() -> None:
    s = _shader()
    _force_heads(s, hid_scale=3.0)
    g = _gbuf(seed=6)
    raw = g[..., 0:3].copy()
    s.shade(raw, g, clip_id="c1", frame_index=0, ego_pose=(0.0, 0.0, 0.0))
    assert s.state_valid and s.reset_count == 0
    h1 = s.prev_hidden.copy()
    assert h1.shape == (8, H, W) and np.abs(h1).max() > 0
    assert s.prev_rgb.shape == (3, H, W)
    # second consecutive frame uses previous state -> different hidden than a fresh start
    s.shade(raw, g, clip_id="c1", frame_index=1, ego_pose=(0.1, 0.0, 0.0))
    assert s.reset_count == 0 and s.last_reset_reason is None
    h2 = s.prev_hidden.copy()
    fresh = _shader()
    _force_heads(fresh, hid_scale=3.0)
    fresh.shade(raw, g, clip_id="c1", frame_index=1)
    assert not np.allclose(h2, fresh.prev_hidden), "recurrent state not carried"

    def seq_then(shader, **kw):
        shader.reset()
        shader.shade(raw, g, clip_id="c1", frame_index=0, ego_pose=(0.0, 0.0, 0.0))
        before = shader.reset_count
        shader.shade(raw, g, **kw)
        return shader.reset_count - before, shader.last_reset_reason, shader.prev_hidden.copy()

    for kw, why in [
        (dict(clip_id="c2", frame_index=1, ego_pose=(0.0, 0.0, 0.0)), "clip"),
        (dict(clip_id="c1", frame_index=5, ego_pose=(0.0, 0.0, 0.0)), "frame"),
        (dict(clip_id="c1", frame_index=0, ego_pose=(0.0, 0.0, 0.0)), "frame"),
        (dict(clip_id="c1", frame_index=1, ego_pose=(50.0, 0.0, 0.0)), "ego"),
        (dict(clip_id="c1", frame_index=1, ego_pose=(0.0, 0.0, 2.5)), "yaw"),
    ]:
        n, reason, hid = seq_then(s, **kw)
        assert n == 1, (why, n, reason)
        assert reason is not None and why in reason, (why, reason)
        assert np.allclose(hid, fresh.prev_hidden), f"{why}: state not cleared before forward"

    # resolution change resets
    s.reset()
    s.shade(raw, g, clip_id="c1", frame_index=0)
    g2 = _gbuf(h=H + 8, w=W, seed=6)
    s.shade(g2[..., 0:3].copy(), g2, clip_id="c1", frame_index=1)
    assert s.last_reset_reason is not None and "shape" in s.last_reset_reason

    # explicit reset clears
    s.reset()
    assert not s.state_valid and s.prev_hidden is None and s.prev_rgb is None

    # small ego motion does not reset
    n, reason, _ = seq_then(s, clip_id="c1", frame_index=1, ego_pose=(1.0, 0.5, 0.1))
    assert n == 0 and reason is None

    # flow warp: a shift flow changes the carried state vs no flow
    flow = np.zeros((H, W, 2), np.float32)
    flow[..., 0] = 6.0
    s.reset()
    s.shade(raw, g, clip_id="c1", frame_index=0)
    s.shade(raw, g, clip_id="c1", frame_index=1, flow_2d=flow)
    hf = s.prev_hidden.copy()
    s.reset()
    s.shade(raw, g, clip_id="c1", frame_index=0)
    s.shade(raw, g, clip_id="c1", frame_index=1)
    assert not np.allclose(hf, s.prev_hidden), "flow warp had no effect"

    # disocclusion: disocc_valid all zero == fresh state
    s.reset()
    s.shade(raw, g, clip_id="c1", frame_index=0)
    s.shade(raw, g, clip_id="c1", frame_index=1, disocc_valid=np.zeros((H, W), np.float32))
    assert np.allclose(s.prev_hidden, fresh.prev_hidden, atol=1e-6), "disoccluded state leaked"
    print("recurrent state + resets OK")


def test_fp32_guard_and_config_validation() -> None:
    for bad in ("fp16", "bf16", "fp8", "int8", "float16", "half", "auto", "", None, 32):
        _expect_error(lambda bad=bad: D.DeferNetLiveConfig(dtype=bad).validate(), f"dtype {bad!r}")
    D.DeferNetLiveConfig(dtype="fp32").validate()
    D.DeferNetLiveConfig(dtype="float32").validate()

    bad_vals = [True, False, float("nan"), float("inf"), float("-inf"), -1.0, 0.0, 10**400, "1.0", None]
    for field in ("max_shader_vram_gb", "live_vram_cap_gb", "ego_jump_m", "ego_yaw_jump_rad"):
        for v in bad_vals:
            _expect_error(lambda f=field, v=v: D.DeferNetLiveConfig(**{f: v}).validate(), f"{field}={v!r}")
    for v in [True, False, float("nan"), -1, 0, 1.5, 10**400, "5", None]:
        _expect_error(lambda v=v: D.DeferNetLiveConfig(max_params=v).validate(), f"max_params={v!r}")
    for v in [True, 0, -1, 1.0, "1"]:
        _expect_error(lambda v=v: D.DeferNetLiveConfig(max_frame_gap=v).validate(), f"max_frame_gap={v!r}")
    for v in (1, 0, "yes", None):
        _expect_error(lambda v=v: D.DeferNetLiveConfig(enabled=v).validate(), f"enabled={v!r}")
    _expect_error(lambda: D.DeferNetLiveConfig(live_vram_cap_gb=4.5).validate(), "live cap above 4.0")
    _expect_error(lambda: D.DeferNetLiveConfig(max_shader_vram_gb=4.5).validate(), "shader budget above live cap")
    D.DeferNetLiveConfig(live_vram_cap_gb=4.0, max_shader_vram_gb=1.0).validate()

    # non-fp32 inputs rejected
    s = _shader()
    g = _gbuf(seed=7)
    raw = g[..., 0:3].copy()
    _expect_error(lambda: s.shade(raw.astype(np.float16), g), "fp16 raw")
    _expect_error(lambda: s.shade(raw, g.astype(np.float16)), "fp16 gbuffer")
    _expect_error(lambda: s.shade(raw.astype(np.uint8), g), "uint8 raw")
    gnan = g.copy()
    gnan[5, 5, 3] = np.nan
    _expect_error(lambda: s.shade(raw, gnan), "nan gbuffer")
    ginf = g.copy()
    ginf[5, 5, 12] = np.inf
    _expect_error(lambda: s.shade(raw, ginf), "inf gbuffer")
    _expect_error(lambda: s.shade(raw, g[..., :14]), "14-ch gbuffer")
    _expect_error(lambda: s.shade(raw[: H // 2], g), "raw/gbuffer shape mismatch")
    _expect_error(lambda: s.shade(raw, g, frame_index=True), "bool frame_index")
    _expect_error(lambda: s.shade(raw, g, frame_index=1.5), "float frame_index")
    _expect_error(lambda: s.shade(raw, g, ego_pose=(0.0, float("nan"), 0.0)), "nan ego pose")
    _expect_error(lambda: s.shade(raw, g, flow_2d=np.zeros((H, W, 3), np.float32)), "bad flow shape")
    _expect_error(lambda: s.shade(raw, None), "enabled without gbuffer raises RVDeferNetError")
    try:
        s.shade(raw, None)
    except D.RVDeferNetError as e:
        assert "gbuffer is required" in str(e), str(e)
    # fp32 model weights guard
    s_half = _shader()
    s_half._ensure_model().half()
    _expect_error(lambda: s_half.shade(raw, g), "fp16 model weights")
    # odd dims are padded internally and cropped back
    go = _gbuf(h=H + 1, w=W + 1, seed=8)
    oo = s.shade(go[..., 0:3].copy(), go)
    assert oo.shape == (H + 1, W + 1, 3)
    print("fp32 guard + config validation OK")


def test_vram_and_param_budgets() -> None:
    est = D.estimate_shader_vram_gb(360, 640)
    assert 0.30 <= est <= 0.65, est
    assert D.estimate_shader_vram_gb(540, 960) > est
    rep = D.check_budgets(D.DeferNetLiveConfig(), height=360, width=640)
    assert rep["params"] == 1_027_780 and rep["estimated_vram_gb"] == est
    assert rep["ok"] is True
    _expect_error(lambda: D.check_budgets(D.DeferNetLiveConfig(max_shader_vram_gb=0.2), height=360, width=640), "vram budget")
    _expect_error(lambda: D.check_budgets(D.DeferNetLiveConfig(max_params=1_000_000), height=360, width=640), "param budget")
    _expect_error(lambda: D.check_budgets(D.DeferNetLiveConfig(), height=True, width=640), "bool height")
    _expect_error(lambda: D.check_budgets(D.DeferNetLiveConfig(), height=0, width=640), "zero height")
    # runtime enforcement: shader refuses a frame whose estimate exceeds its budget
    s = _shader(max_shader_vram_gb=0.2)
    g = _gbuf(h=360, w=640, seed=9)
    _expect_error(lambda: s.shade(g[..., 0:3].copy(), g), "runtime vram budget")
    assert s.forward_count == 0
    s2 = _shader(max_params=1_000_000)
    g2 = _gbuf(seed=9)
    _expect_error(lambda: s2.shade(g2[..., 0:3].copy(), g2), "runtime param budget")
    # 640x360 passes default budget
    s3 = _shader()
    o = s3.shade(g[..., 0:3].copy(), g)
    assert o.shape == (360, 640, 3) and s3.forward_count == 1
    print(f"vram/param budgets OK (est 640x360 = {est:.3f} GB)")


def test_hook_and_diffusion_toggle_compat() -> None:
    from python.viz.rv_clip_bundle import DiffusionToggle, apply_diffusion_toggle

    hook = D.RVDeferNetLiveHook(D.DeferNetLiveConfig(enabled=True))
    _force_heads(hook.shader, rgb_bias=20.0)
    g = _gbuf(seed=10)
    raw = g[..., 0:3].copy()
    state_off = DiffusionToggle(diffusion_enabled=False)
    assert apply_diffusion_toggle(raw, state_off, hook.as_diffuse_fn(), context={"gbuffer": g}) is raw
    state_on = DiffusionToggle(diffusion_enabled=True)
    out = apply_diffusion_toggle(raw, state_on, hook.as_diffuse_fn(), context={"gbuffer": g})
    assert out is not raw and out.shape == raw.shape
    sky = g[..., 9] >= 0.5
    assert out[sky].tobytes() == raw[sky].tobytes()
    hook.reset()
    direct = D.apply_defernet_live(raw, hook, gbuffer=g)
    fresh = D.RVDeferNetLiveHook(D.DeferNetLiveConfig(enabled=True))
    _force_heads(fresh.shader, rgb_bias=20.0)
    assert np.array_equal(direct, fresh(raw, gbuffer=g)), "apply_defernet_live differs from fresh hook"
    assert direct[sky].tobytes() == raw[sky].tobytes()
    # hook forwards reset
    hook.reset()
    assert not hook.shader.state_valid
    # module does not import rv_far_view / offline rerender / safety
    src = (REPO_ROOT / "python" / "viz" / "rv_defernet_live.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module)
    for m in mods:
        assert not m.startswith(("python.control", "python.runtime")), m
        assert "rv_far_view" not in m and "rv_offline_rerender" not in m and "bot_engage" not in m, m
    src.encode("ascii")
    (REPO_ROOT / "scripts" / "test_rv_defernet_live.py").read_text(encoding="utf-8").encode("ascii")
    print("hook + diffusion toggle compat + isolation OK")


TESTS = [
    test_lazy_import_and_architecture_parity,
    test_sky_lock_bit_exact,
    test_sky_lock_threshold_boundary_negative_zero,
    test_tunnel_gate_and_blend_formula,
    test_toggle_off_zero_copy,
    test_recurrent_state_and_resets,
    test_fp32_guard_and_config_validation,
    test_vram_and_param_budgets,
    test_hook_and_diffusion_toggle_compat,
]


def _peak_rss_mb() -> float:
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024.0 if sys.platform != "darwin" else rss / (1024.0 * 1024.0)


def _run_all() -> int:
    for fn in TESTS:
        fn()
    print(f"ALL {len(TESTS)} TESTS PASSED")
    print(f"PEAK_RSS_MB={_peak_rss_mb():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
