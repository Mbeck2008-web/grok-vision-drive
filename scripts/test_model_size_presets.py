# gvd-ci: requires torch
"""Stress-test SceneNet model-size presets (micro..xl + offline big_boy),
custom test sizes, head toggles, VRAM budget guards, ONNX canvas metadata,
and checkpoint preset roundtrips.

Standalone script (no pytest required).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from python.data.strip_writer import STRIP_ORDER  # noqa: E402
from python.train.epoch_ckpt import build_net, load_into_net, write_epoch_ckpt  # noqa: E402
from python.train.model_size import (  # noqa: E402
    LIVE_PRESET_ORDER,
    PRESETS,
    PRESET_ORDER,
    GpuFacts,
    PresetBudgetError,
    PresetMismatch,
    checkpoint_preset,
    checkpoint_scene_net_kwargs,
    estimate_ms,
    refuse_preset_mismatch,
    scene_net_kwargs,
    select_model,
    step_down_for_pressure,
    vram_cost,
)
from python.train.route_cond import ROUTE_COND_DIM  # noqa: E402
from python.train.scene_ckpt_runtime import SceneCkptRuntime  # noqa: E402
from python.train.scene_net import (  # noqa: E402
    CANVAS_H,
    SceneNet,
    export_scene_onnx,
    stem_spec,
)


def _weights(net: SceneNet) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def check_meta_param_ladder_and_fp32_math() -> None:
    """Verify exact param counts & FP32 weight MB on meta device for micro..xl + big_boy (0 real RAM)."""
    assert PRESET_ORDER == ("micro", "tiny", "small", "medium", "large", "xl", "big_boy")
    assert LIVE_PRESET_ORDER == ("tiny", "small", "medium", "large", "xl")

    # Target param bands (1-cam SceneNet): micro < 0.5M, tiny 1-2M, small 8-10M,
    # medium 20-25M, large 45-55M, xl 90-110M, big_boy 950M-1.05B.
    bands_1cam = {
        "micro": (100_000, 500_000),
        "tiny": (1_000_000, 2_000_000),
        "small": (8_000_000, 10_000_000),
        "medium": (20_000_000, 25_000_000),
        "large": (45_000_000, 55_000_000),
        "xl": (90_000_000, 110_000_000),
        "big_boy": (950_000_000, 1_050_000_000),
    }

    counts_1cam: list[int] = []
    counts_8cam: list[int] = []
    vram_ests: list[float] = []
    for name in PRESET_ORDER:
        p = PRESETS[name]
        with torch.device("meta"):
            net1 = SceneNet(cams=("main",), **scene_net_kwargs(name))
            net8 = SceneNet(cams=None, **scene_net_kwargs(name))
        n1 = sum(x.numel() for x in net1.parameters())
        n8 = sum(x.numel() for x in net8.parameters())
        fp32_mb_1 = n1 * 4 / (1024 ** 2)
        lo, hi = bands_1cam[name]
        assert lo <= n1 <= hi, f"{name}: 1-cam params {n1:,} outside [{lo:,}, {hi:,}]"
        assert n8 > n1, f"{name}: expected 8-cam params ({n8:,}) > 1-cam ({n1:,})"
        assert p.est_vram_gb * 1024.0 > fp32_mb_1, f"{name}: est_vram_gb must exceed raw FP32 weights"
        counts_1cam.append(n1)
        counts_8cam.append(n8)
        vram_ests.append(p.est_vram_gb)

        if name == "big_boy":
            assert p.offline_only is True
            assert p.est_vram_gb > 4.0
            assert 950_000_000 <= n8 <= 1_050_000_000
            assert str(net1.pause_arch).endswith(":preset=big_boy")
        else:
            assert p.offline_only is False
            assert p.est_vram_gb <= 4.0, f"{name}: live preset est_vram_gb {p.est_vram_gb} > 4.0"

    for left, right in zip(counts_1cam, counts_1cam[1:]):
        assert left < right, f"expected strictly monotonic 1-cam params, got {counts_1cam}"
    for left, right in zip(counts_8cam, counts_8cam[1:]):
        assert left < right, f"expected strictly monotonic 8-cam params, got {counts_8cam}"
    for left, right in zip(vram_ests, vram_ests[1:]):
        assert left < right, f"expected strictly monotonic est_vram_gb, got {vram_ests}"


def check_all_presets_and_custom_small_sizes() -> None:
    """Real forward / batch / window on micro/tiny/small + tiny custom sizes; default parity."""
    torch.set_num_threads(1)
    param_counts: list[int] = []
    for preset in ("micro", "tiny", "small"):
        net = SceneNet(cams=("main",), scale=0.5, **scene_net_kwargs(preset)).eval()
        param_counts.append(sum(p.numel() for p in net.parameters()))
        h, w = net.canvas_h, net.canvas_w
        strip = np.zeros((h, w, 3), dtype=np.uint8)
        with torch.inference_mode():
            pred, st = net.forward(strip, 0.1, net.initial_state())
            assert st.h.shape == (1, 1, net.gru_hidden)
            assert pred.lane_gt.ndim == 1 and pred.lane_gt.numel() > 0 and torch.isfinite(pred.lane_gt).all()

            batch_strips = np.zeros((2, h, w, 3), dtype=np.uint8)
            pred_b, st_b = net.forward_batch(batch_strips, [0.1, 0.1], net.initial_state(batch=2))
            assert st_b.h.shape == (1, 2, net.gru_hidden)
            assert pred_b.lane_gt.shape[0] == 2

            win_strips = np.zeros((1, 2, h, w, 3), dtype=np.uint8)
            pred_w, st_w, _ = net.forward_window(win_strips, [[0.1, 0.1]], net.initial_state(batch=1))
            assert st_w.h.shape == (1, 1, net.gru_hidden)
            assert pred_w.lane_gt.shape[0] == 2 and torch.isfinite(pred_w.lane_gt).all()

    for left, right in zip(param_counts, param_counts[1:]):
        assert left < right, f"expected monotonic params across micro/tiny/small, got {param_counts}"

    # Extreme small custom test sizes (1-stage and 4-stage micro).
    for stem_ch, gru_h in (((8,), 32), ((8, 16, 32, 32), 64)):
        custom = SceneNet(cams=("main",), scale=0.25, stem_channels=stem_ch, gru_hidden=gru_h).eval()
        assert hasattr(custom, "pause_arch") and f":gru={gru_h}" in custom.pause_arch
        strip = np.zeros((custom.canvas_h, custom.canvas_w, 3), dtype=np.uint8)
        with torch.inference_mode():
            pred, st = custom.forward(strip, 0.1, custom.initial_state())
            assert st.h.shape == (1, 1, gru_h)
            assert torch.isfinite(pred.lane_gt).all()

    # Default bare SceneNet() must still have NO pause_arch attribute (parity gate).
    default_net = SceneNet(cams=("main",))
    assert not hasattr(default_net, "pause_arch")
    assert default_net.gru_hidden == 512


def check_invalid_stem_and_gru_rejected() -> None:
    """Empty/non-positive/indivisible/non-int stem_channels and invalid gru_hidden raise ValueError."""
    for bad in ((), (0, 16), (-8, 16), (10, 16), (8.0,), ("8",), (True,), (False,)):
        try:
            stem_spec(bad)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for stem_spec({bad!r})")
        except ValueError:
            pass
        try:
            SceneNet(cams=("main",), stem_channels=bad)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for SceneNet(stem_channels={bad!r})")
        except ValueError:
            pass
    for bad_gru in (0, -64, True, False, 1.5, "64"):
        try:
            SceneNet(cams=("main",), gru_hidden=bad_gru)  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for gru_hidden={bad_gru!r}")
        except ValueError:
            pass


def check_all_heads_and_ckpt_runtime_roundtrip() -> None:
    """All opt-in heads together work across micro/tiny/small and roundtrip through epoch_ckpt + runtime."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for preset in ("micro", "tiny", "small"):
            net = SceneNet(
                cams=("main", "wide"),
                scale=0.5,
                aux_sensors=True,
                depth_hires=True,
                road_edge=True,
                stop_line=True,
                route_cond=True,
                sector_tokens="2x4",
                plan_head=True,
                plan_steps=8,
                laplace_uncert=True,
                lead_forecast=True,
                **scene_net_kwargs(preset),
            ).eval()
            w = _weights(net)
            meta = {
                "preset": preset,
                "cams": ["main", "wide"],
                "scale": 0.5,
                "arch": getattr(net, "pause_arch", ""),
            }
            ckpt = tmp_path / f"all_heads_{preset}.npz"
            write_epoch_ckpt(ckpt, w, meta, min_free_bytes=0, disk_free=lambda _p: 10**15)
            rt = SceneCkptRuntime(ckpt, requested_preset=preset)
            frames = {c: np.zeros((192, 256, 3), dtype=np.uint8) for c in STRIP_ORDER}
            out = rt.observe(frames, 0.1, route=np.zeros((ROUTE_COND_DIM,), dtype=np.float32))
            assert out.lane_gt is not None and out.canvas_shape == (net.canvas_h, net.canvas_w, 3)

            # Wrong requested preset must raise PresetMismatch.
            other = "large" if preset != "large" else "tiny"
            try:
                SceneCkptRuntime(ckpt, requested_preset=other)
                raise AssertionError(f"expected PresetMismatch for {preset} vs {other}")
            except PresetMismatch:
                pass


def check_checkpoint_preset_arch_fallback_and_conflict() -> None:
    """checkpoint_preset reads :preset=<name> (including micro and big_boy) and rejects conflicts."""
    assert checkpoint_preset({"arch": "groupnorm-stem:main:preset=tiny"}) == "tiny"
    assert checkpoint_preset({"arch": "groupnorm-stem:main:preset=micro"}) == "micro"
    assert checkpoint_preset({"arch": "groupnorm-stem:main:preset=big_boy"}) == "big_boy"
    assert checkpoint_preset({"preset": "", "arch": "groupnorm-stem:main:preset=big_boy"}) == "big_boy"
    assert checkpoint_preset({"preset": "big_boy", "arch": "groupnorm-stem:main:preset=big_boy"}) == "big_boy"
    assert checkpoint_preset({"preset": "", "arch": "groupnorm-stem:main:preset=tiny"}) == "tiny"
    assert checkpoint_preset({"preset": "tiny", "arch": "groupnorm-stem:main:preset=tiny"}) == "tiny"
    assert checkpoint_preset({"arch": "groupnorm-stem:main"}) == "small"
    assert checkpoint_preset(None) == "small"

    # Legacy bare small (no preset or stem/gru tag) vs explicit scaled small.
    assert checkpoint_scene_net_kwargs(None) == {}
    assert checkpoint_scene_net_kwargs({"cams": ["main"], "scale": 1.0}) == {}
    assert checkpoint_scene_net_kwargs({"preset": "small", "arch": "groupnorm-stem:2195486:cams=main"}) == {}
    assert checkpoint_scene_net_kwargs({"preset": "small"}) == scene_net_kwargs("small")
    assert checkpoint_scene_net_kwargs({"preset": "small", "arch": "groupnorm-stem:2195486:cams=main:preset=small"}) == scene_net_kwargs("small")
    assert checkpoint_scene_net_kwargs({"preset": "tiny", "arch": "groupnorm-stem:2195486:cams=main"}) == scene_net_kwargs("tiny")
    assert checkpoint_scene_net_kwargs({"preset": "small", "arch": "groupnorm-stem:2195486:cams=main:stem=8x16"}) == {
        "preset": "small",
        "stem_channels": (8, 16),
        "gru_hidden": 1280,
    }
    assert checkpoint_scene_net_kwargs({"preset": "small", "arch": "groupnorm-stem:2195486:cams=main:gru=256"}) == {
        "preset": "small",
        "stem_channels": (96, 192, 384, 384),
        "gru_hidden": 256,
    }
    assert checkpoint_scene_net_kwargs({"arch": "groupnorm-stem:main:preset=big_boy"}) == scene_net_kwargs("big_boy")

    # Meta-device build_net for big_boy (verifies arch-tag rebuild without allocating 4 GB on CPU).
    with torch.device("meta"):
        bb = build_net({"cams": ["main"], "scale": 1.0, "arch": "groupnorm-stem:main:preset=big_boy"})
    assert bb.preset == "big_boy" and bb.gru_hidden == 15616

    for bad_meta in (
        {"preset": "small", "arch": "groupnorm-stem:main:preset=tiny"},
        {"preset": "medium", "arch": "groupnorm-stem:main:preset=large"},
        {"preset": "xl", "arch": "groupnorm-stem:main:preset=big_boy"},
        {"arch": "groupnorm-stem:main:preset=mega"},
        {"arch": "groupnorm-stem:main:preset="},
        {"arch": "groupnorm-stem:main:preset=TINY"},
        {"arch": "groupnorm-stem:main:preset=BIG_BOY"},
        {"arch": "groupnorm-stem:main:preset=big_boy!"},
        {"arch": "groupnorm-stem:main:preset=tiny."},
        {"arch": "groupnorm-stem:main:preset=tiny:preset=large"},
        {"arch": "groupnorm-stem:main:preset=big_boy:preset=big_boy"},
        {"preset": "tiny", "arch": "groupnorm-stem:main:preset="},
        {"preset": "mega"},
    ):
        try:
            checkpoint_preset(bad_meta)
            raise AssertionError(f"expected PresetMismatch for {bad_meta!r}")
        except PresetMismatch:
            pass

    # M-A / m-B / M31 / M32: custom stem/gru tags work for small AND non-small presets.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        custom_cases = [
            ("small_both", dict(stem_channels=(8,), gru_hidden=32), "small"),
            ("small_stem_only", dict(stem_channels=(8, 16)), "small"),
            ("small_gru_only", dict(gru_hidden=256), "small"),
            ("micro_custom", dict(preset="micro", stem_channels=(8,), gru_hidden=32), "micro"),
            ("tiny_custom", dict(preset="tiny", stem_channels=(8,), gru_hidden=32), "tiny"),
            ("medium_gru_only", dict(preset="medium", gru_hidden=256), "medium"),
            ("xl_custom", dict(preset="xl", stem_channels=(8, 16), gru_hidden=64), "xl"),
        ]
        for label, kw, expected_preset in custom_cases:
            net = SceneNet(cams=("main",), scale=0.25, **kw).eval()
            assert hasattr(net, "pause_arch"), f"{label}: missing pause_arch"
            assert ":stem=" in net.pause_arch and f":gru={net.gru_hidden}" in net.pause_arch, (
                f"{label}: expected :stem= and :gru= in {net.pause_arch!r}"
            )
            if expected_preset != "small":
                assert f":preset={expected_preset}" in net.pause_arch
            w = _weights(net)
            meta = {"cams": ["main"], "scale": 0.25, "arch": net.pause_arch}
            if expected_preset != "small":
                meta["preset"] = expected_preset
            ckpt = tmp_path / f"{label}.npz"
            write_epoch_ckpt(ckpt, w, meta, min_free_bytes=0, disk_free=lambda _p: 10**15)
            rebuilt = build_net(meta, w)
            assert rebuilt.gru_hidden == net.gru_hidden and rebuilt.preset == expected_preset
            load_into_net(rebuilt, w)
            rt = SceneCkptRuntime(ckpt, requested_preset=expected_preset)
            frames = {c: np.zeros((192, 256, 3), dtype=np.uint8) for c in STRIP_ORDER}
            out = rt.observe(frames, 0.1)
            assert out.lane_gt is not None

    # Malformed or duplicate :stem= / :gru= arch tags must raise PresetMismatch.
    for bad_custom in (
        {"arch": "groupnorm-stem:main:stem="},
        {"arch": "groupnorm-stem:main:stem=10x16"},
        {"arch": "groupnorm-stem:main:stem=0"},
        {"arch": "groupnorm-stem:main:stem=8:stem=16"},
        {"arch": "groupnorm-stem:main:gru=0"},
        {"arch": "groupnorm-stem:main:gru=abc"},
        {"arch": "groupnorm-stem:main:gru=32:gru=64"},
    ):
        try:
            checkpoint_scene_net_kwargs(bad_custom)
            raise AssertionError(f"expected PresetMismatch for {bad_custom!r}")
        except PresetMismatch:
            pass

    # build_net must rebuild a micro net when only arch carries :preset=micro.
    micro = SceneNet(cams=("main",), scale=0.5, **scene_net_kwargs("micro")).eval()
    rebuilt = build_net({"cams": ["main"], "scale": 0.5, "arch": micro.pause_arch}, _weights(micro))
    assert rebuilt.preset == "micro" and rebuilt.gru_hidden == 128
    load_into_net(rebuilt, _weights(micro))

    # refuse_preset_mismatch also catches arch-only preset mismatch.
    try:
        refuse_preset_mismatch("small", {"arch": "groupnorm-stem:main:preset=tiny"})
        raise AssertionError("expected PresetMismatch")
    except PresetMismatch:
        pass


def check_export_scene_onnx_stamps_scaled_canvas_h() -> None:
    """export_scene_onnx stamps net.canvas_h (not hardcoded CANVAS_H) when scale < 1.0."""
    captured: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "micro_half.onnx"
        net = SceneNet(cams=("main",), scale=0.5, **scene_net_kwargs("micro")).eval()
        assert net.canvas_h == CANVAS_H // 2

        def _fake_trace(_model, args, path_str):
            assert tuple(args[0].shape) == (1, 3, net.canvas_h, net.canvas_w)
            Path(path_str).write_bytes(b"stub")

        import python.train.cam_strip as cam_strip

        orig_stamp = cam_strip.stamp_onnx_metadata
        try:
            def _capture_stamp(_path, props):
                captured.update(props)

            cam_strip.stamp_onnx_metadata = _capture_stamp  # type: ignore[assignment]
            export_scene_onnx(out, net, trace=_fake_trace)
        finally:
            cam_strip.stamp_onnx_metadata = orig_stamp  # type: ignore[assignment]

    assert int(captured["gvd_canvas_h"]) == net.canvas_h, f"got {captured.get('gvd_canvas_h')}, want {net.canvas_h}"
    assert int(captured["gvd_canvas_w"]) == net.canvas_w


def check_big_boy_live_guard_and_step_down() -> None:
    """big_boy is strictly refused by the 4 GB GTX 1080 Ti live budget guard and never picked by auto."""
    gtx1080ti = GpuFacts(name="NVIDIA GeForce GTX 1080 Ti", vram_gb=11.0, capability=(6, 1), ram_gb=32.0, cpu_count=16)
    h100 = GpuFacts(name="NVIDIA H100 80GB", vram_gb=80.0, capability=(9, 0), ram_gb=256.0, cpu_count=64)

    # 1. Live mode (default allow_offline=False) strictly refuses big_boy on GTX 1080 Ti AND on H100.
    for card in (gtx1080ti, h100):
        try:
            select_model("big_boy", card)
            raise AssertionError(f"expected PresetBudgetError for big_boy on {card.name}")
        except PresetBudgetError as exc:
            msg = str(exc)
            assert isinstance(exc, ValueError)
            assert "big_boy" in msg and "offline" in msg.lower(), msg

    # 2. Even with allow_offline=True, GTX 1080 Ti (4 GB cap) still refuses big_boy (~12 GB > 4 GB).
    try:
        select_model("big_boy", gtx1080ti, allow_offline=True)
        raise AssertionError("expected PresetBudgetError for big_boy on GTX 1080 Ti even with allow_offline=True")
    except PresetBudgetError as exc:
        assert "big_boy" in str(exc) and "4.00 GB" in str(exc), str(exc)

    # 3. With allow_offline=True and sufficient budget on a big GPU, big_boy succeeds.
    ok_bb = select_model("big_boy", h100, allow_offline=True, vram_budget_gb=16.0)
    assert ok_bb.preset == "big_boy" and ok_bb.est_vram_gb == 12.0

    # 4. auto NEVER picks big_boy (even on 80 GB GPU with allow_offline=True) and NEVER picks micro
    # even on tight budgets where micro (0.4 GB) would fit while tiny (0.8 GB) does not (kills M17).
    auto_h100 = select_model("auto", h100, allow_offline=True, vram_budget_gb=64.0)
    assert auto_h100.preset == "xl", auto_h100
    auto_cpu = select_model("auto", GpuFacts())
    assert auto_cpu.preset == "tiny", auto_cpu
    for tight_gb in (0.5, 0.6):
        auto_tight = select_model("auto", gtx1080ti, vram_budget_gb=tight_gb)
        assert auto_tight.preset == "tiny", f"budget {tight_gb} GB picked {auto_tight.preset!r}, want 'tiny'"

    # 5. step_down_for_pressure handles micro (floor) and big_boy (-> xl) cleanly.
    nxt, stepped, why = step_down_for_pressure("micro", free_vram_gb=0.1)
    assert nxt == "micro" and not stepped and "micro" in why
    nxt, stepped, why = step_down_for_pressure("big_boy", free_vram_gb=0.1)
    assert nxt == "xl" and stepped and "free VRAM" in why


def check_model_size_vram_cap_and_input_guards() -> None:
    """GTX 1080 Ti stays <= 4 GB vision cap; invalid long_side / non-finite budgets are rejected."""
    gtx1080ti = GpuFacts(name="NVIDIA GeForce GTX 1080 Ti", vram_gb=11.0, capability=(6, 1), ram_gb=32.0, cpu_count=16)
    plan = select_model("auto", gtx1080ti)
    assert plan.vision_budget_gb <= 4.0 + 1e-6
    assert plan.est_vram_gb <= plan.vision_budget_gb + 1e-6
    assert plan.preset in LIVE_PRESET_ORDER

    # Negative / zero / non-int (float, bool) long_side must raise ValueError everywhere.
    for bad_side in (0, -1, -640, 0.5, 640.0, True, False):
        for fn in (
            lambda s=bad_side: select_model("auto", gtx1080ti, long_side=s),  # type: ignore[arg-type]
            lambda s=bad_side: vram_cost(PRESETS["small"], batch=1, long_side=s),  # type: ignore[arg-type]
            lambda s=bad_side: estimate_ms(PRESETS["small"], (6, 1), "fp32", long_side=s),  # type: ignore[arg-type]
        ):
            try:
                fn()
                raise AssertionError(f"expected ValueError for long_side={bad_side!r}")
            except ValueError as exc:
                if not isinstance(bad_side, int) or isinstance(bad_side, bool):
                    assert "integer" in str(exc), f"misleading error for {bad_side!r}: {exc}"

    # Non-finite explicit budgets raise ValueError.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for kw in ({"vram_budget_gb": bad_val}, {"game_reserve_gb": bad_val}):
            try:
                select_model("auto", gtx1080ti, **kw)
                raise AssertionError(f"expected ValueError for {kw}")
            except ValueError:
                pass

    # M17 / M22: Non-finite probe readings (free_vram_gb, measured_beamng_vram_gb) are ignored cleanly.
    baseline_plan = select_model("auto", gtx1080ti)
    for bad_probe in (float("nan"), float("inf"), float("-inf")):
        p_res = select_model("auto", gtx1080ti, measured_beamng_vram_gb=bad_probe)
        assert p_res.reserve_source == "tier default"
        assert math.isfinite(p_res.game_reserve_gb) and p_res.vision_budget_gb == baseline_plan.vision_budget_gb

        p_free = select_model("auto", gtx1080ti, free_vram_gb=bad_probe)
        assert math.isfinite(p_free.vision_budget_gb) and p_free.vision_budget_gb == baseline_plan.vision_budget_gb

    # M18: Non-finite facts.vram_gb must collapse vision_budget_gb to 0.0 / tiny (never > 4 GB).
    for bad_vram in (float("inf"), float("nan"), float("-inf")):
        bad_gpu = GpuFacts(name="Broken GPU", vram_gb=bad_vram, capability=(6, 1), ram_gb=32.0, cpu_count=16)
        p_bad = select_model("auto", bad_gpu)
        assert p_bad.vision_budget_gb == 0.0 and p_bad.preset == "tiny", (
            f"expected 0.0/tiny for vram_gb={bad_vram}, got {p_bad.vision_budget_gb}/{p_bad.preset}"
        )
        # M18 (R2 m1): an explicit vram_budget_gb must not override a non-finite facts.vram_gb.
        for kw in ({"vram_budget_gb": 4.0}, {"vram_budget_gb": 3.0, "free_vram_gb": 6.0}):
            p_bad_explicit = select_model("auto", bad_gpu, **kw)
            assert p_bad_explicit.vision_budget_gb == 0.0 and p_bad_explicit.preset == "tiny", (
                f"expected 0.0/tiny for vram_gb={bad_vram} with {kw}, "
                f"got {p_bad_explicit.vision_budget_gb}/{p_bad_explicit.preset}"
            )

    plan_nan_probe = select_model(
        "auto",
        gtx1080ti,
        free_vram_gb=float("nan"),
        measured_beamng_vram_gb=float("nan"),
    )
    assert math.isfinite(plan_nan_probe.vision_budget_gb)
    assert math.isfinite(plan_nan_probe.est_vram_gb)
    assert plan_nan_probe.vision_budget_gb <= 4.0 + 1e-6


def check_live_runtime_refuses_big_boy_ckpt_and_cli() -> None:
    """Live SceneCkptRuntime and run_vision refuse big_boy before any weight allocation."""
    import json
    from unittest import mock
    import numpy as np
    import python.run_vision as run_vision
    import python.train.epoch_ckpt as epoch_ckpt
    import python.train.model_size as model_size_mod
    import python.train.scene_ckpt_runtime as scr_mod

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_explicit = Path(tmp) / "fake_big_boy.npz"
        meta_explicit = {
            "format": "gvd-epoch-ckpt-1",
            "preset": "big_boy",
            "arch": "groupnorm-stem:main:preset=big_boy:stem=1024x2048x4096x4096:gru=15616",
            "cams": ["main"],
            "weight_names": [],
        }
        np.savez(ckpt_explicit, meta=np.array(json.dumps(meta_explicit)))

        ckpt_arch_only = Path(tmp) / "fake_big_boy_arch.npz"
        meta_arch_only = {
            "format": "gvd-epoch-ckpt-1",
            "arch": "groupnorm-stem:main:preset=big_boy",
            "cams": ["main"],
            "weight_names": [],
        }
        np.savez(ckpt_arch_only, meta=np.array(json.dumps(meta_arch_only)))

        built: list[dict] = []

        def _forbid_build_net(m, _w):
            built.append(m)
            raise AssertionError("build_net must never be called for an offline_only checkpoint")

        # 1. SceneCkptRuntime refuses offline_only checkpoints for every requested_preset value before build_net.
        with mock.patch.object(epoch_ckpt, "build_net", side_effect=_forbid_build_net):
            for ckpt_path in (ckpt_explicit, ckpt_arch_only):
                for req in (None, "", "auto", "small", "big_boy"):
                    try:
                        SceneCkptRuntime(ckpt_path, requested_preset=req)
                        raise AssertionError(f"expected PresetBudgetError for {ckpt_path.name} req={req!r}")
                    except PresetBudgetError as exc:
                        assert "big_boy" in str(exc) and "offline" in str(exc).lower(), str(exc)
        assert built == [], f"build_net was called: {built}"

        # 2. run_vision --model-size big_boy exits rc=2 immediately on PresetBudgetError, never entering SceneCkptRuntime.
        scr_calls: list[tuple] = []

        def _record_scr(*args, **kwargs):
            scr_calls.append((args, kwargs))
            raise AssertionError("SceneCkptRuntime must not be reached when --model-size big_boy is refused")

        with (
            mock.patch.object(sys, "argv", ["run_vision.py", "--model-size", "big_boy", "--scene-ckpt", str(ckpt_explicit)]),
            mock.patch.object(scr_mod, "SceneCkptRuntime", side_effect=_record_scr),
        ):
            try:
                run_vision.main()
                raise AssertionError("expected SystemExit(2) for --model-size big_boy")
            except SystemExit as exc:
                assert exc.code == 2, f"expected rc=2, got {exc.code!r}"
        assert scr_calls == [], f"SceneCkptRuntime was called: {scr_calls}"

        # 3. If plan_from_namespace hits a non-budget error ("staying on small"), run_vision pins "small" (never None).
        pinned_seen: list[object] = []

        def _capture_pin(_path, requested_preset=None):
            pinned_seen.append(requested_preset)
            raise ValueError("stop_after_pin_check")

        with (
            mock.patch.object(sys, "argv", ["run_vision.py", "--scene-ckpt", str(ckpt_explicit)]),
            mock.patch.object(model_size_mod, "plan_from_namespace", side_effect=RuntimeError("probe boom")),
            mock.patch.object(scr_mod, "SceneCkptRuntime", side_effect=_capture_pin),
        ):
            try:
                run_vision.main()
                raise AssertionError("expected SystemExit(2)")
            except SystemExit as exc:
                assert exc.code == 2, f"expected rc=2, got {exc.code!r}"
        assert pinned_seen == ["small"], f"expected pinned=['small'], got {pinned_seen!r}"


def check_run_vision_pins_requested_preset_into_scene_ckpt_runtime() -> None:
    """run_vision passes the planned preset (not always "small") to SceneCkptRuntime.

    Kills mutant R27 (``pinned = "small"`` always), which would refuse a matching
    tiny/xl checkpoint as PresetMismatch.
    """
    import json
    from unittest import mock
    import python.run_vision as run_vision
    import python.train.model_size as model_size_mod
    import python.train.scene_ckpt_runtime as scr_mod

    # Mocked GTX 1080 Ti 11 GB: BeamNG reserve 6.0 GB, vision cap 4.0 GB, so xl (3.8 GB) fits.
    facts = GpuFacts(name="NVIDIA GeForce GTX 1080 Ti", vram_gb=11.0, capability=(6, 1))
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "pin_probe.npz"
        np.savez(ckpt, meta=np.array(json.dumps({
            "format": "gvd-epoch-ckpt-1", "arch": "pin-probe", "cams": ["main"], "weight_names": [],
        })))
        for model_size, expected in (("tiny", "tiny"), ("xl", "xl"), ("small", "small"), (None, "small")):
            seen: list[object] = []

            def _capture_pin(_path, requested_preset=None, _seen=seen):
                _seen.append(requested_preset)
                raise ValueError("stop_after_pin_check")

            argv = ["run_vision.py", "--scene-ckpt", str(ckpt)]
            if model_size is not None:
                argv += ["--model-size", model_size]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(model_size_mod, "detect_gpu", return_value=facts),
                mock.patch.object(scr_mod, "SceneCkptRuntime", side_effect=_capture_pin),
            ):
                try:
                    run_vision.main()
                    raise AssertionError(f"--model-size {model_size}: expected SystemExit after pin probe")
                except SystemExit as exc:
                    assert exc.code == 2, f"--model-size {model_size}: expected rc=2, got {exc.code!r}"
            assert seen == [expected], (
                f"--model-size {model_size}: SceneCkptRuntime got requested_preset={seen!r}, want [{expected!r}]"
            )


def main() -> int:
    checks = [
        check_meta_param_ladder_and_fp32_math,
        check_all_presets_and_custom_small_sizes,
        check_invalid_stem_and_gru_rejected,
        check_all_heads_and_ckpt_runtime_roundtrip,
        check_checkpoint_preset_arch_fallback_and_conflict,
        check_export_scene_onnx_stamps_scaled_canvas_h,
        check_big_boy_live_guard_and_step_down,
        check_model_size_vram_cap_and_input_guards,
        check_live_runtime_refuses_big_boy_ckpt_and_cli,
        check_run_vision_pins_requested_preset_into_scene_ckpt_runtime,
    ]
    for fn in checks:
        fn()
    print(f"test_model_size_presets: OK ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
