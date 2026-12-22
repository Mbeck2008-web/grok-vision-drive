# gvd-ci: requires torch
"""Stress-test SceneNet model-size presets, custom test sizes, head toggles,
VRAM budget guards, ONNX canvas metadata, and checkpoint preset roundtrips.

Standalone script (no pytest required).
"""

from __future__ import annotations

import json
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
    PRESETS,
    PRESET_ORDER,
    GpuFacts,
    PresetMismatch,
    checkpoint_preset,
    estimate_ms,
    refuse_preset_mismatch,
    scene_net_kwargs,
    select_model,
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


def check_all_presets_and_custom_small_sizes() -> None:
    """All 5 presets + tiny custom sizes run forward / batch / window cleanly."""
    torch.set_num_threads(1)
    param_counts: list[int] = []
    for preset in PRESET_ORDER:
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

    # Parameter counts must strictly increase from tiny -> xl.
    for left, right in zip(param_counts, param_counts[1:]):
        assert left < right, f"expected monotonic preset params, got {param_counts}"

    # Extreme small custom test sizes (1-stage and 4-stage micro).
    for stem_ch, gru_h in (((8,), 32), ((8, 16, 32, 32), 64)):
        micro = SceneNet(cams=("main",), scale=0.25, stem_channels=stem_ch, gru_hidden=gru_h).eval()
        assert hasattr(micro, "pause_arch") and f":gru={gru_h}" in micro.pause_arch
        strip = np.zeros((micro.canvas_h, micro.canvas_w, 3), dtype=np.uint8)
        with torch.inference_mode():
            pred, st = micro.forward(strip, 0.1, micro.initial_state())
            assert st.h.shape == (1, 1, gru_h)
            assert torch.isfinite(pred.lane_gt).all()

    # Default small must still have NO pause_arch attribute (parity gate).
    default_net = SceneNet(cams=("main",))
    assert not hasattr(default_net, "pause_arch")


def check_invalid_stem_and_gru_rejected() -> None:
    """Empty/non-positive/indivisible stem_channels and gru_hidden <= 0 raise ValueError."""
    for bad in ((), (0, 16), (-8, 16), (10, 16)):
        try:
            stem_spec(bad)
            raise AssertionError(f"expected ValueError for stem_spec({bad!r})")
        except ValueError:
            pass
    for bad_gru in (0, -64):
        try:
            SceneNet(cams=("main",), gru_hidden=bad_gru)
            raise AssertionError(f"expected ValueError for gru_hidden={bad_gru}")
        except ValueError:
            pass


def check_all_heads_and_ckpt_runtime_roundtrip() -> None:
    """All opt-in heads together work across presets and roundtrip through epoch_ckpt + runtime."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for preset in ("tiny", "small", "medium"):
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
    """checkpoint_preset reads :preset=<name> from meta['arch'] and rejects conflicts."""
    assert checkpoint_preset({"arch": "groupnorm-stem:main:preset=tiny"}) == "tiny"
    assert checkpoint_preset({"preset": "tiny", "arch": "groupnorm-stem:main:preset=tiny"}) == "tiny"
    assert checkpoint_preset({"arch": "groupnorm-stem:main"}) == "small"
    assert checkpoint_preset(None) == "small"

    for bad_meta in (
        {"preset": "small", "arch": "groupnorm-stem:main:preset=tiny"},
        {"preset": "medium", "arch": "groupnorm-stem:main:preset=large"},
        {"arch": "groupnorm-stem:main:preset=mega"},
        {"preset": "mega"},
    ):
        try:
            checkpoint_preset(bad_meta)
            raise AssertionError(f"expected PresetMismatch for {bad_meta!r}")
        except PresetMismatch:
            pass

    # build_net must rebuild a tiny net when only arch carries :preset=tiny.
    tiny = SceneNet(cams=("main",), scale=0.5, **scene_net_kwargs("tiny")).eval()
    rebuilt = build_net({"cams": ["main"], "scale": 0.5, "arch": tiny.pause_arch}, _weights(tiny))
    assert rebuilt.preset == "tiny" and rebuilt.gru_hidden == 256
    load_into_net(rebuilt, _weights(tiny))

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
        out = Path(tmp) / "tiny_half.onnx"
        net = SceneNet(cams=("main",), scale=0.5, **scene_net_kwargs("tiny")).eval()
        assert net.canvas_h == CANVAS_H // 2

        def _fake_trace(_model, args, path_str):
            # Verify traced input tensor matches net.canvas_h x net.canvas_w.
            assert tuple(args[0].shape) == (1, 3, net.canvas_h, net.canvas_w)
            Path(path_str).write_bytes(b"stub")

        # Monkey-patch stamp_onnx_metadata to capture the stamped properties dict.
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


def check_model_size_vram_cap_and_input_guards() -> None:
    """GTX 1080 Ti stays <= 4 GB vision cap; invalid long_side / non-finite budgets are rejected."""
    gtx1080ti = GpuFacts(name="NVIDIA GeForce GTX 1080 Ti", vram_gb=11.0, capability=(6, 1), ram_gb=32.0, cpu_count=16)
    plan = select_model("auto", gtx1080ti)
    assert plan.vision_budget_gb <= 4.0 + 1e-6
    assert plan.est_vram_gb <= plan.vision_budget_gb + 1e-6
    assert plan.preset in ("tiny", "small")

    # Negative / zero long_side must raise ValueError everywhere.
    for bad_side in (0, -1, -640):
        for fn in (
            lambda s=bad_side: select_model("auto", gtx1080ti, long_side=s),
            lambda s=bad_side: vram_cost(PRESETS["small"], batch=1, long_side=s),
            lambda s=bad_side: estimate_ms(PRESETS["small"], (6, 1), "fp32", long_side=s),
        ):
            try:
                fn()
                raise AssertionError(f"expected ValueError for long_side={bad_side}")
            except ValueError:
                pass

    # Non-finite explicit budgets raise ValueError.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for kw in ({"vram_budget_gb": bad_val}, {"game_reserve_gb": bad_val}):
            try:
                select_model("auto", gtx1080ti, **kw)
                raise AssertionError(f"expected ValueError for {kw}")
            except ValueError:
                pass

    # Non-finite probe readings (free_vram_gb, measured_beamng_vram_gb) are ignored cleanly.
    plan_nan_probe = select_model(
        "auto",
        gtx1080ti,
        free_vram_gb=float("nan"),
        measured_beamng_vram_gb=float("nan"),
    )
    assert math.isfinite(plan_nan_probe.vision_budget_gb)
    assert math.isfinite(plan_nan_probe.est_vram_gb)
    assert plan_nan_probe.vision_budget_gb <= 4.0 + 1e-6


def main() -> int:
    checks = [
        check_all_presets_and_custom_small_sizes,
        check_invalid_stem_and_gru_rejected,
        check_all_heads_and_ckpt_runtime_roundtrip,
        check_checkpoint_preset_arch_fallback_and_conflict,
        check_export_scene_onnx_stamps_scaled_canvas_h,
        check_model_size_vram_cap_and_input_guards,
    ]
    for fn in checks:
        fn()
    print(f"test_model_size_presets: OK ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
