#!/usr/bin/env python3
"""End-to-end all-heads-ON integration, Hypothesis property, and real-clip suite.

Tests ALL FOUR newly landed opt-in features enabled simultaneously on main:
  - #378: --sector-tokens (sector_tokens=True / "default" / custom grid)
  - #379: --canonical-warp (canonical_warp=True)
  - #380: --laplace-uncert + --lead-forecast (laplace_uncert=True, lead_forecast=True)
  - #381: --plan-head (plan_head=True, plan_steps=33 default and custom)

Checks:
  1. All-heads-ON forward, forward_batch, forward_window (fused vs step-by-step),
     full scene_loss + backward non-zero gradients into EVERY active head and trunk,
     edge cases (cam_age, ctl+cond, route_cond, missing cams, clip_qc_masked,
     driving_target_masked, 15s temporal state carry).
  2. epoch_ckpt save/reload across all 3 metadata forms (full, arch_only with/without
     weights, meta_flags_no_arch): bit-exact weights, 3-tick forward outputs, state.h/tokens.
  3. SceneCkptRuntime + _main_canvas + FrameCache(canonical_warp=True) parity with
     all-heads-ON checkpoints, plus train_scene CLI parser / _recipe_stage_kwargs /
     mini train_directory run.
  4. Exhaustive 2^5 = 32 flag-combo matrix + Hypothesis property tests over flag subsets,
     conditioning, batch/step counts, epoch_ckpt round-trip, pretrained backbone guard,
     and default-OFF bit-exact parity.
  5. Real BeamNG clip015 verification (frames + state.jsonl + plan_labels + canonical_warp
     + all-heads-ON forward/loss/backward/ckpt reload + peak RSS <= 12 GB + est VRAM <= 4 GB).
     clip015 part guarded with skip_check ONLY when clip015 is absent on CI runners.
  6. RSS <= 12 GB + est VRAM <= 4 GB budget check, always run (independent of clip015).
"""
# gvd-ci: requires torch

from __future__ import annotations

import itertools
import json
import os
try:
    import resource
except ImportError:
    resource = None  # Windows
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from python.data.strip_writer import STRIP_ORDER, compose_strip
from python.train.cam_strip import extract_cams
from python.train.epoch_ckpt import build_net, load_epoch_ckpt, load_into_net, serialise
from python.train.frame_cache import FrameCache, build_frame_cache
from python.train.laplace_loss import LEAD_FEAT, LEAD_K
from python.train.model_size import PRESETS, scene_net_kwargs
from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS, attach_plan_targets
from python.train.scene_ckpt_runtime import SceneCkptRuntime, _main_canvas
from python.train.scene_net import (
    LANE_GT_DIM,
    RESIDUAL_S,
    RESIDUAL_TOKENS,
    SceneNet,
    checkpoint_arch,
    labels_for_row,
    scene_loss,
)
from python.train.train_scene import (
    _as_target,
    _prediction_at,
    _recipe_stage_kwargs,
    build_parser,
    train_directory,
)

from gvd_test_env import skip_check  # noqa: E402

CLIP015_DIR = Path("/workspace/rv-preview/v2src/clip015")
LIVE_VRAM_BUDGET_GB = 4.0
SUPERVISOR_RSS_BUDGET_GB = 12.0


def _peak_rss_gb() -> float:
    if resource is not None and os.name != "nt":
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return raw / (1024.0**3)
        return raw / (1024.0**2)  # Linux reports KB
    # Windows: psapi GetProcessMemoryInfo -> PeakWorkingSetSize (bytes)
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0**3)
    except Exception:
        pass
    try:
        import psutil  # last-resort fallback
    except ImportError as exc:
        raise RuntimeError("peak RSS unavailable: no resource, GetProcessMemoryInfo or psutil") from exc

    return float(psutil.Process().memory_info().rss) / (1024.0**3)


def _synth_frames(seed: int = 0, h: int = 120, w: int = 160, cams: tuple[str, ...] = STRIP_ORDER) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for idx, cid in enumerate(cams):
        # Smooth structured gradient + texture so canonical warp changes pixels non-vacuously.
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.stack(
            [
                ((xx * 2 + idx * 29) % 256).astype(np.uint8),
                ((yy * 3 + idx * 17) % 256).astype(np.uint8),
                (((xx + yy) + int(rng.integers(0, 64))) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        out[cid] = img
    return out


def _strip_tensor(frames: dict[str, np.ndarray], net: SceneNet, *, canonical_warp: bool) -> torch.Tensor:
    strip = compose_strip(frames, canonical_warp=canonical_warp)
    cams = tuple(net.cams)
    if cams != tuple(STRIP_ORDER):
        strip = extract_cams(strip, cams)
    if strip.shape[0] != net.canvas_h or strip.shape[1] != net.canvas_w:
        strip = cv2.resize(strip, (net.canvas_w, net.canvas_h), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(strip)).unsqueeze(0)


def _full_target(row: dict[str, Any] | None = None, *, plan_steps: int = PLAN_STEPS) -> dict[str, Any]:
    lab = labels_for_row(row or {})
    # Populate valid lane/curb/object/sign/lane_gt/ctl/lead/plan targets so every head receives signal.
    lab["lane_valid"] = np.ones((6,), dtype=np.float32)
    lab["lanes"] = np.zeros((6, 16, 2), dtype=np.float32)
    lab["curb_valid"] = np.ones((2,), dtype=np.float32)
    lab["curbs"] = np.zeros((2, 16, 2), dtype=np.float32)
    lab["object_valid"] = np.ones((16,), dtype=np.float32)
    lab["objects"] = np.zeros((16, 8), dtype=np.float32)
    lab["object_class"] = np.ones((16,), dtype=np.int64)
    lab["sign_valid"] = np.ones((8,), dtype=np.float32)
    lab["signs"] = np.zeros((8, 4), dtype=np.float32)
    lab["sign_class"] = np.ones((8,), dtype=np.int64)
    lab["sign_state"] = np.ones((8,), dtype=np.int64)
    lab["lane_gt_valid"] = np.ones((LANE_GT_DIM,), dtype=np.float32)
    lab["lane_gt"] = np.zeros((LANE_GT_DIM,), dtype=np.float32)
    lab["ctl"] = np.zeros((3, 6), dtype=np.float32)
    lab["ctl"][1, :] = 0.25
    lab["ctl_valid"] = np.ones((3, 6), dtype=np.float32)
    lab["lead_valid"] = np.ones((LEAD_K,), dtype=np.float32)
    lab["lead_values"] = np.full((LEAD_K, LEAD_FEAT), 0.5, dtype=np.float32)
    lab["lead_mask"] = np.ones((LEAD_K, LEAD_FEAT), dtype=np.float32)
    if "plan_traj" not in lab or int(np.shape(lab["plan_traj"])[0]) != plan_steps:
        lab["plan_traj"] = np.full((plan_steps, PLAN_FEAT), 0.25, dtype=np.float32)
        lab["plan_mask"] = np.ones((plan_steps,), dtype=np.float32)
    if "plan_action" not in lab:
        lab["plan_action"] = np.array([0.1, 0.2], dtype=np.float32)
        lab["plan_action_valid"] = np.ones((2,), dtype=np.float32)
    return _as_target(lab, "cpu")


def _arch_of(net: SceneNet) -> str:
    return str(getattr(net, "pause_arch", checkpoint_arch(net.cams)))


def _meta_for_net(net: SceneNet, *, epoch: int = 1, step: int = 10) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "arch": _arch_of(net),
        "cams": list(net.cams),
        "scale": float(net.scale),
        "cam_age": bool(net.cam_age),
        "ctl": bool(net.ctl),
        "ctl_cond_dim": int(net.cond_dim),
        "route_cond": bool(net.route_cond),
        **({"preset": net.preset} if getattr(net, "preset", "small") not in ("", "small") else {}),
        "epoch": int(epoch),
        "step": int(step),
    }
    if net.sector_tokens_cfg is not None:
        meta["sector_tokens"] = net.sector_tokens_cfg.to_dict()
    if bool(net.laplace_uncert):
        meta["laplace_uncert"] = True
    if bool(net.lead_forecast):
        meta["lead_forecast"] = True
    if bool(net.plan_head):
        meta["plan_head"] = True
        meta["plan_steps"] = int(net.plan_steps)
    return meta


def check_all_heads_forward_backward_and_edges() -> None:
    """All 5 flags ON simultaneously: forward, forward_window, backward, edges, 15s carry."""
    torch.manual_seed(17)
    net = SceneNet(
        cams=None,
        scale=0.5,
        cam_age=True,
        ctl=True,
        cond_dim=5,
        route_cond=True,
        sector_tokens=True,
        laplace_uncert=True,
        lead_forecast=True,
        plan_head=True,
        plan_steps=10,
    )
    cams = tuple(net.cams)
    frames = _synth_frames(seed=1, cams=cams)
    raw_strip = compose_strip(frames, canonical_warp=False)
    warp_strip = compose_strip(frames, canonical_warp=True)
    assert raw_strip.tobytes() != warp_strip.tobytes(), "canonical_warp had no pixel effect"

    x1 = _strip_tensor(frames, net, canonical_warp=True)
    ages1 = torch.zeros(1, len(cams))
    cond1 = torch.randn(1, 5)
    route1 = torch.randn(1, 5)

    # 1a. forward_window vs step-by-step parity in eval mode across all heads + state.
    net.eval()
    B, T = 2, 4
    xs = torch.cat([x1, x1], dim=0).unsqueeze(1).repeat(1, T, 1, 1, 1)
    dts = torch.full((B, T), 0.1)
    ages_w = torch.zeros(B, T, len(cams))
    cond_w = torch.randn(B, T, 5)
    route_w = torch.randn(B, T, 5)
    with torch.no_grad():
        pred_w, st_w, _ = net.forward_window(xs, dts, net.initial_state(device="cpu", batch=B), ages=ages_w, cond=cond_w, route=route_w)
        st_u = net.initial_state(device="cpu", batch=B)
        for t in range(T):
            pred_u, st_u = net.forward_batch(
                xs[:, t], dts[:, t], st_u, ages=ages_w[:, t], cond=cond_w[:, t], route=route_w[:, t]
            )
    for field in (
        "lanes", "lanes_scale", "lane_gt", "lane_gt_scale", "objects", "objects_scale",
        "lead_prob", "lead_mu", "lead_scale", "plan_traj", "plan_action", "plan_curvature",
        "ctl_steer", "ctl_throttle", "ctl_brake",
    ):
        a = getattr(pred_w, field)[T - 1 :: T]
        b = getattr(pred_u, field)
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"non-finite {field}"
        diff = float((a - b).abs().max().item())
        assert diff <= 1e-5, f"forward_window vs step mismatch on {field}: {diff}"
    assert float((st_w.h - st_u.h).abs().max().item()) <= 1e-5
    assert float((st_w.tokens - st_u.tokens).abs().max().item()) <= 1e-5
    assert float((st_w.mask - st_u.mask).abs().max().item()) <= 1e-5

    # 1b. _prediction_at preserves every active head.
    one = _prediction_at(pred_w, 0)
    for field in (
        "lanes_scale", "lane_gt_scale", "objects_scale",
        "lead_prob", "lead_mu", "lead_scale",
        "plan_traj", "plan_action", "plan_curvature",
    ):
        assert getattr(one, field) is not None, f"_prediction_at dropped {field}"

    # 1c. Full backward: non-zero finite gradients into EVERY active head and shared trunk.
    net.train()
    net.zero_grad(set_to_none=True)
    pred, _ = net(x1, 0.1, net.initial_state(device="cpu", batch=1), ages=ages1, cond=cond1, route=route1)
    tgt = _full_target(plan_steps=10)
    losses = scene_loss(pred, tgt, heads=("lanes", "curbs", "objects", "signs", "lane_gt", "ctl"), laplace_uncert=True, lead_weight=1.0, plan_weight=1.0)
    assert torch.isfinite(losses["total"]), losses
    assert float(losses["lead_forecast"].detach()) > 0.0, losses
    assert float(losses["plan"].detach()) > 0.0, losses
    losses["total"].backward()

    required_modules = (
        "stem",
        "sector_token_proj",
        "gru",
        "route_proj",
        "lane_head",
        "lane_scale_head",
        "lane_gt_head",
        "lane_gt_scale_head",
        "object_head",
        "object_scale_head",
        "lead_forecast_head",
        "plan_traj_head",
        "plan_action_head",
        "ctl_head",
    )
    for mod_name in required_modules:
        mod = getattr(net, mod_name)
        grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
        assert grads, f"no gradients for {mod_name}"
        assert all(torch.isfinite(g).all() for g in grads), f"non-finite grad in {mod_name}"
        gmax = max(float(g.abs().max().item()) for g in grads)
        assert gmax > 0.0, f"zero gradient in {mod_name}"

    # 1d. Edge case: missing/masked cameras (only main present, high cam_age for others).
    partial_frames = {"main": frames["main"]}
    x_miss = _strip_tensor(partial_frames, net, canonical_warp=True)
    ages_miss = torch.full((1, len(cams)), 10.0)
    ages_miss[0, cams.index("main")] = 0.0
    net.eval()
    with torch.no_grad():
        pred_miss, st_miss = net(x_miss, 0.1, net.initial_state(device="cpu", batch=1), ages=ages_miss, cond=cond1, route=route1)
    for k, v in vars(pred_miss).items():
        if torch.is_tensor(v):
            assert torch.isfinite(v).all(), f"missing-cam non-finite {k}"

    # 1e. Edge case: clip_qc_masked & driving_target_masked zero plan loss while keeping finite total.
    base_plan_row = {
        "plan_traj": np.ones((10, PLAN_FEAT), dtype=np.float32),
        "plan_mask": np.ones((10,), dtype=np.float32),
        "plan_action": np.array([0.3, -0.2], dtype=np.float32),
        "plan_action_valid": np.ones((2,), dtype=np.float32),
    }
    for mask_key in ("clip_qc_masked", "driving_target_masked"):
        masked_row = dict(base_plan_row, **{mask_key: True})
        lab_m = labels_for_row(masked_row)
        assert float(np.sum(lab_m["plan_mask"])) == 0.0, f"{mask_key} did not zero plan_mask"
        assert float(np.sum(lab_m["plan_action_valid"])) == 0.0, f"{mask_key} did not zero plan_action_valid"
        net.train()
        net.zero_grad(set_to_none=True)
        pred_m, _ = net(x1, 0.1, net.initial_state(device="cpu", batch=1), ages=ages1, cond=cond1, route=route1)
        loss_m = scene_loss(pred_m, _as_target(lab_m, "cpu"), laplace_uncert=True, lead_weight=1.0, plan_weight=1.0)
        assert float(loss_m["plan"].detach()) == 0.0, f"{mask_key} plan loss non-zero"
        assert torch.isfinite(loss_m["total"])
        loss_m["total"].backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)

    # 1f. Multi-step temporal carry across 15s window (RESIDUAL_S).
    net.eval()
    st_carry = net.initial_state(device="cpu", batch=1)
    with torch.no_grad():
        for step_i in range(20):
            pred_c, st_carry = net(x1, 1.0, st_carry, ages=ages1, cond=cond1, route=route1)
    assert torch.isfinite(st_carry.h).all() and torch.isfinite(st_carry.tokens).all()
    assert float(st_carry.mask[0, -1].item()) == 0.0
    assert float(st_carry.mask[0, -2].item()) == 1.0
    assert int((st_carry.mask[0] <= float(RESIDUAL_S)).sum().item()) >= 1
    print("check_all_heads_forward_backward_and_edges: OK")


def check_epoch_ckpt_and_runtime_and_cli() -> None:
    """epoch_ckpt 3 metadata forms, SceneCkptRuntime(canonical_warp=True), CLI & train_directory."""
    torch.manual_seed(23)
    net = SceneNet(
        cams=None,
        scale=0.5,
        cam_age=False,
        ctl=False,
        cond_dim=0,
        route_cond=True,
        sector_tokens="default",
        laplace_uncert=True,
        lead_forecast=True,
        plan_head=True,
    ).eval()
    cams = tuple(net.cams)
    meta_full = _meta_for_net(net)
    weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}

    frames = _synth_frames(seed=2, cams=cams)
    x = _strip_tensor(frames, net, canonical_warp=True)
    route = torch.randn(1, 5)

    # 3-tick reference trajectory
    with torch.no_grad():
        st_ref = net.initial_state(device="cpu", batch=1)
        for _ in range(3):
            pred_ref, st_ref = net(x, 0.1, st_ref, route=route)

    # All 3 metadata forms (+ arch_only without weights)
    forms = [
        ("full", meta_full, weights),
        ("arch_only_with_weights", {"arch": _arch_of(net), "cams": list(cams), "scale": 0.5}, weights),
        ("arch_only_no_weights", {"arch": _arch_of(net), "cams": list(cams), "scale": 0.5}, None),
        ("meta_flags_no_arch", {k: v for k, v in meta_full.items() if k != "arch"}, weights),
    ]
    for label, m, w_arg in forms:
        net2 = build_net(m, weights=w_arg).eval()
        load_into_net(net2, weights)
        assert _arch_of(net2) == _arch_of(net), f"{label}: arch mismatch {_arch_of(net2)} != {_arch_of(net)}"
        for k, v in net.state_dict().items():
            assert torch.equal(v, net2.state_dict()[k]), f"{label}: weight mismatch on {k}"
        with torch.no_grad():
            st2 = net2.initial_state(device="cpu", batch=1)
            for _ in range(3):
                pred2, st2 = net2(x, 0.1, st2, route=route)
        for field in (
            "lanes", "lanes_scale", "lane_gt", "lane_gt_scale", "objects", "objects_scale",
            "lead_prob", "lead_mu", "lead_scale", "plan_traj", "plan_action", "plan_curvature",
        ):
            assert torch.equal(getattr(pred_ref, field), getattr(pred2, field)), f"{label}: 3-tick mismatch on {field}"
        assert torch.equal(st_ref.h, st2.h), f"{label}: state.h mismatch"
        assert torch.equal(st_ref.tokens, st2.tokens), f"{label}: state.tokens mismatch"

    # SceneCkptRuntime + _main_canvas + FrameCache parity with all-heads-ON ckpt
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ckpt_p = td_p / "rec0.run20261221T000000Z.ckpt_ep1_step10.npz"
        ckpt_p.write_bytes(serialise(weights, meta_full))
        loaded = load_epoch_ckpt(ckpt_p)
        assert loaded["meta"]["arch"] == _arch_of(net)

        rt_off = SceneCkptRuntime(ckpt_p)
        rt_on = SceneCkptRuntime(ckpt_p)
        r_off = rt_off.observe(frames, dt_s=0.1, route=np.zeros(5, dtype=np.float32), canonical_warp=False)
        r_on = rt_on.observe(frames, dt_s=0.1, route=np.zeros(5, dtype=np.float32), canonical_warp=True)
        assert np.isfinite(r_off.lane_x) and np.isfinite(r_on.lane_x)
        assert r_off.lane_x != r_on.lane_x, "canonical_warp=True had no effect on SceneCkptRuntime output"

        # _main_canvas parity with compose_strip and FrameCache
        want_on = compose_strip(frames, canonical_warp=True)
        h, w = want_on.shape[:2]
        assert _main_canvas(frames, cams, h, w, 1.0, canonical_warp=True).tobytes() == want_on.tobytes()

        # Mini train_directory end-to-end with FrameCache(canonical_warp=True) + all 4 model flags ON
        rec_dir = td_p / "rec0"
        cache_dir = td_p / "cache"
        ckpt_dir = td_p / "ckpts"
        ckpt_dir.mkdir()
        sub_cams = ("main", "wide")
        for cid in sub_cams:
            (rec_dir / "raw" / cid).mkdir(parents=True)
        s_rows = []
        g_rows = []
        for i in range(12):
            img = _synth_frames(seed=10 + i, h=64, w=96, cams=sub_cams)
            for cid in sub_cams:
                assert cv2.imwrite(str(rec_dir / "raw" / cid / f"{i:06d}.png"), img[cid])
            s_rows.append({
                "i": i,
                "t": 1000.0 + i * 0.25,
                "dt_s": 0.25 if i > 0 else None,
                "ego": {
                    "speed_mps": 8.0, "yaw_rate": 0.0,
                    "pos": [float(i * 2.0), 0.0, 0.0],
                    "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "vel": [8.0, 0.0, 0.0],
                },
                "wheel": {"steer": 0.0},
                "pedals": {"throttle": 0.2, "brake": 0.0},
            })
            g_rows.append({
                "i": i,
                "t": 1000.0 + i * 0.25,
                "tech": {
                    "lane_gt": [0.0] * LANE_GT_DIM,
                    "lane_gt_valid": [1.0] * LANE_GT_DIM,
                    "speed_mps": 8.0,
                },
            })
        (rec_dir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in s_rows) + "\n", encoding="utf-8")
        (rec_dir / "gt.jsonl").write_text("\n".join(json.dumps(r) for r in g_rows) + "\n", encoding="utf-8")
        manifest = build_frame_cache(rec_dir, cache_dir, ",".join(sub_cams), scale=0.5, canonical_warp=True)
        assert manifest.get("canonical_warp") is True and manifest.get("frames") == 12
        fc = FrameCache(cache_dir)
        train_res = train_directory(
            root=rec_dir,
            epochs=1,
            lr=1e-3,
            capability=None,
            export_path=None,
            cams=sub_cams,
            cache=fc,
            scale=0.5,
            batch_size=2,
            workers=0,
            open_panel=False,
            autostart=True,
            resume=False,
            ckpt_dir=ckpt_dir,
            ckpt_min_free_gb=0.0,
            sector_tokens=True,
            laplace_uncert=True,
            lead_forecast=True,
            plan_head=True,
            time_steps=2,
            seed=7,
            exact_epochs=1,
            holdout_blocks=1,
            min_valid=0.0,
        )
        assert int(train_res["strips"]) == 12 and int(train_res["windows"]) >= 1
        ckpts = sorted(ckpt_dir.glob("*.npz"))
        assert ckpts, f"train_directory wrote no epoch_ckpt: {train_res}"
        loaded_td = load_epoch_ckpt(ckpts[-1])
        m_td = loaded_td["meta"]
        assert m_td.get("sector_tokens") is not None
        assert m_td.get("laplace_uncert") is True
        assert m_td.get("lead_forecast") is True
        assert m_td.get("plan_head") is True
        net_td = build_net(m_td, weights=loaded_td["weights"])
        load_into_net(net_td, loaded_td["weights"])

    # CLI parser + _recipe_stage_kwargs with all 5 flags
    parser = build_parser()
    ns = parser.parse_args([
        "--strips", "/tmp/dummy", "--recipe", "trainer2",
        "--sector-tokens", "--canonical-warp", "--laplace-uncert", "--lead-forecast", "--plan-head",
    ])
    assert ns.sector_tokens == "default"
    assert ns.canonical_warp is True
    assert ns.laplace_uncert is True
    assert ns.lead_forecast is True
    assert ns.plan_head is True
    ctx = {"strip_roots": [Path("/tmp/dummy")], "holdout_root": None, "cam_names": list(cams), "frame_cache": None, "open_panel": False}
    kw = _recipe_stage_kwargs(ns, "2b", ctx)
    assert kw["sector_tokens"] == "default"
    assert kw["laplace_uncert"] is True
    assert kw["lead_forecast"] is True
    assert kw["plan_head"] is True
    print("check_epoch_ckpt_and_runtime_and_cli: OK")


def check_32_combos_and_hypothesis_properties() -> None:
    """Exhaustive 2^5=32 flag matrix + Hypothesis property tests + pretrained guard + default-OFF parity."""
    from hypothesis import given, settings, strategies as st

    sub_cams = ("main", "wide")
    frames = _synth_frames(seed=3, h=64, w=96, cams=sub_cams)

    # 3a. Exhaustive 2^5 = 32 combinations of (sector_tokens, canonical_warp, laplace_uncert, lead_forecast, plan_head).
    for st_on, cw_on, lap_on, lead_on, plan_on in itertools.product((False, True), repeat=5):
        torch.manual_seed(101)
        net = SceneNet(
            cams=sub_cams,
            scale=0.25,
            **scene_net_kwargs("tiny"),
            sector_tokens=st_on,
            laplace_uncert=lap_on,
            lead_forecast=lead_on,
            plan_head=plan_on,
            plan_steps=6 if plan_on else PLAN_STEPS,
        ).eval()
        assert (net.sector_tokens_cfg is not None) is st_on
        x = _strip_tensor(frames, net, canonical_warp=cw_on)
        with torch.no_grad():
            pred, st1 = net(x, 0.1, net.initial_state(device="cpu", batch=1))

        # Exact field presence invariants
        for f in ("lanes_scale", "lane_gt_scale", "objects_scale"):
            assert (getattr(pred, f) is not None) is lap_on, f"combo {(st_on, cw_on, lap_on, lead_on, plan_on)} field {f}"
        for f in ("lead_prob", "lead_mu", "lead_scale"):
            assert (getattr(pred, f) is not None) is lead_on, f"combo {(st_on, cw_on, lap_on, lead_on, plan_on)} field {f}"
        for f in ("plan_traj", "plan_action", "plan_curvature"):
            assert (getattr(pred, f) is not None) is plan_on, f"combo {(st_on, cw_on, lap_on, lead_on, plan_on)} field {f}"

        # epoch_ckpt build_net round-trip bit-exact for every combo
        meta = _meta_for_net(net)
        weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        net2 = build_net(meta, weights=weights).eval()
        load_into_net(net2, weights)
        with torch.no_grad():
            pred2, st2 = net2(x, 0.1, net2.initial_state(device="cpu", batch=1))
        assert torch.equal(pred.lanes, pred2.lanes)
        assert torch.equal(st1.h, st2.h)
        if plan_on:
            assert torch.equal(pred.plan_traj, pred2.plan_traj)
        if lap_on:
            assert torch.equal(pred.lanes_scale, pred2.lanes_scale)
        if lead_on:
            assert torch.equal(pred.lead_mu, pred2.lead_mu)

        # Pretrained backbone guard must reject every non-empty model-flag subset loudly.
        if st_on or lap_on or lead_on or plan_on:
            bad_meta = dict(meta, backbone="imagenet-resnet18")
            try:
                build_net(bad_meta, weights=weights)
                raise AssertionError(f"pretrained guard failed to reject {(st_on, lap_on, lead_on, plan_on)}")
            except ValueError:
                pass

    # 3b. Default-OFF (explicit False) is bit-exact with omitted flags.
    torch.manual_seed(55)
    net_omitted = SceneNet(cams=sub_cams, scale=0.5).eval()
    torch.manual_seed(55)
    net_explicit = SceneNet(
        cams=sub_cams,
        scale=0.5,
        sector_tokens=False,
        laplace_uncert=False,
        lead_forecast=False,
        plan_head=False,
    ).eval()
    assert _arch_of(net_omitted) == _arch_of(net_explicit)
    assert sum(p.numel() for p in net_omitted.parameters()) == sum(p.numel() for p in net_explicit.parameters())
    x_off = _strip_tensor(frames, net_omitted, canonical_warp=False)
    with torch.no_grad():
        s_a = net_omitted.initial_state(device="cpu", batch=1)
        s_b = net_explicit.initial_state(device="cpu", batch=1)
        for _ in range(3):
            p_a, s_a = net_omitted(x_off, 0.1, s_a)
            p_b, s_b = net_explicit(x_off, 0.1, s_b)
    assert torch.equal(p_a.lanes, p_b.lanes)
    assert torch.equal(p_a.lane_gt, p_b.lane_gt)
    assert torch.equal(p_a.objects, p_b.objects)
    assert torch.equal(s_a.h, s_b.h)

    # 3c. Hypothesis property test over random flag subsets + cam_age + route_cond + batch/steps.
    @settings(max_examples=12, deadline=None, derandomize=True)
    @given(
        st_on=st.booleans(),
        cw_on=st.booleans(),
        lap_on=st.booleans(),
        lead_on=st.booleans(),
        plan_on=st.booleans(),
        cam_age=st.booleans(),
        route_cond=st.booleans(),
        batch=st.integers(min_value=1, max_value=2),
        steps=st.integers(min_value=1, max_value=3),
    )
    def _prop_combo(st_on, cw_on, lap_on, lead_on, plan_on, cam_age, route_cond, batch, steps):
        torch.manual_seed(7)
        net = SceneNet(
            cams=sub_cams,
            scale=0.25,
            cam_age=cam_age,
            route_cond=route_cond,
            sector_tokens=st_on,
            laplace_uncert=lap_on,
            lead_forecast=lead_on,
            plan_head=plan_on,
            plan_steps=5 if plan_on else PLAN_STEPS,
        ).eval()
        x0 = _strip_tensor(frames, net, canonical_warp=cw_on).repeat(batch, 1, 1, 1)
        ages = torch.zeros(batch, len(STRIP_ORDER)) if cam_age else None
        route = torch.zeros(batch, 5) if route_cond else None
        st_cur = net.initial_state(device="cpu", batch=batch)
        with torch.no_grad():
            for _ in range(steps):
                pred, st_cur = net.forward_batch(x0, [0.1] * batch, st_cur, ages=ages, route=route)
        assert torch.isfinite(pred.lanes).all() and torch.isfinite(st_cur.h).all()
        assert (pred.lanes_scale is not None) is lap_on
        assert (pred.lead_mu is not None) is lead_on
        assert (pred.plan_traj is not None) is plan_on
        assert (net.sector_tokens_cfg is not None) is st_on
        # arch-only reload preserves exact arch string
        meta_arch = {"arch": _arch_of(net), "cams": list(sub_cams), "scale": 0.25, "cam_age": cam_age}
        w_np = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        net_re = build_net(meta_arch, weights=w_np)
        load_into_net(net_re, w_np)
        assert _arch_of(net_re) == _arch_of(net)

    _prop_combo()
    print("check_32_combos_and_hypothesis_properties: OK (32/32 matrix + 12 Hypothesis examples)")


def check_real_clip015() -> None:
    """Real BeamNG clip015 end-to-end all-heads-ON (skip_check ONLY when clip015 is absent)."""
    if not (CLIP015_DIR / "state.jsonl").exists():
        skip_check("real_clip015", f"{CLIP015_DIR} not present on this host")
        return

    rows = [json.loads(line) for line in (CLIP015_DIR / "state.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 50, len(rows)
    plan_stats = attach_plan_targets(rows, rows)
    assert plan_stats["attached"] == len(rows) and plan_stats["valid_steps"] > 0, plan_stats

    # Load real frames from clip015 (row 0 cams + first available PNG per remaining camera)
    row0 = rows[0]
    frames: dict[str, np.ndarray] = {}
    for cid in STRIP_ORDER:
        info = (row0.get("cams") or {}).get(cid)
        cand = (CLIP015_DIR / info["file"]) if (isinstance(info, dict) and info.get("file")) else None
        if cand is None or not cand.exists():
            pngs = sorted((CLIP015_DIR / "raw" / cid).rglob("*.png"))
            cand = pngs[0] if pngs else None
        if cand is not None:
            img = cv2.imread(str(cand))
            if img is not None:
                frames[cid] = img
    assert len(frames) == 8, f"expected 8 real cams in clip015, got {sorted(frames)}"

    raw_strip = compose_strip(frames, canonical_warp=False)
    warp_strip = compose_strip(frames, canonical_warp=True)
    assert raw_strip.shape == warp_strip.shape == (192, 2272, 3)
    assert raw_strip.tobytes() != warp_strip.tobytes(), "canonical_warp had no effect on real clip015"

    torch.manual_seed(31)
    net_all = SceneNet(
        cams=STRIP_ORDER,
        scale=1.0,
        sector_tokens=True,
        laplace_uncert=True,
        lead_forecast=True,
        plan_head=True,
    )
    x_real = torch.from_numpy(np.ascontiguousarray(warp_strip)).unsqueeze(0)

    # Forward + loss + backward on real clip015 frame + real plan target
    net_all.train()
    net_all.zero_grad(set_to_none=True)
    pred, st1 = net_all(x_real, 0.05, net_all.initial_state(device="cpu", batch=1))
    tgt = _full_target(row0, plan_steps=PLAN_STEPS)
    losses = scene_loss(pred, tgt, laplace_uncert=True, lead_weight=1.0, plan_weight=1.0)
    assert torch.isfinite(losses["total"]) and float(losses["plan"].detach()) > 0.0
    losses["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net_all.parameters() if p.grad is not None)

    # epoch_ckpt save/reload bit-exact parity on real clip015 strip
    net_all.eval()
    meta = _meta_for_net(net_all)
    w_np = {k: v.detach().cpu().numpy() for k, v in net_all.state_dict().items()}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clip015.run20261221T000000Z.ckpt_ep1_step10.npz"
        p.write_bytes(serialise(w_np, meta))
        loaded = load_epoch_ckpt(p)
        net_re = build_net(loaded["meta"], weights=loaded["weights"]).eval()
        load_into_net(net_re, loaded["weights"])
    with torch.no_grad():
        p1, s1 = net_all(x_real, 0.05, net_all.initial_state(device="cpu", batch=1))
        p2, s2 = net_re(x_real, 0.05, net_re.initial_state(device="cpu", batch=1))
    assert torch.equal(p1.plan_traj, p2.plan_traj)
    assert torch.equal(p1.lanes_scale, p2.lanes_scale)
    assert torch.equal(p1.lead_mu, p2.lead_mu)
    assert torch.equal(s1.h, s2.h)

    print(f"check_real_clip015: OK (rows={len(rows)} plan_steps={plan_stats['valid_steps']})")


def check_vram_and_rss_budgets() -> None:
    """RSS <= 12 GB + est VRAM <= 4 GB for all-heads-ON SceneNet; always runs (no clip015 needed)."""
    torch.manual_seed(31)
    net_base = SceneNet(cams=STRIP_ORDER, scale=1.0).eval()
    net_all = SceneNet(
        cams=STRIP_ORDER,
        scale=1.0,
        sector_tokens=True,
        laplace_uncert=True,
        lead_forecast=True,
        plan_head=True,
    )
    # VRAM & RSS budget checks (GTX 1080 Ti <= 4.0 GB VRAM, supervisor CPU RSS <= 12.0 GB)
    p_base = sum(int(p.numel()) for p in net_base.parameters())
    p_all = sum(int(p.numel()) for p in net_all.parameters())
    cfg = net_all.sector_tokens_cfg
    delta_weight_bytes = max(0, p_all - p_base) * 4
    delta_ring_bytes = max(0, net_all.token_dim - net_base.token_dim) * RESIDUAL_TOKENS * 4
    proj_act_bytes = (cfg.total_tokens * (net_all.stem.out_channels + 2 * cfg.token_dim)) * 4
    est_added_vram_gb = (delta_weight_bytes + delta_ring_bytes + proj_act_bytes) / (1024.0**3)
    est_total_vram_gb = float(PRESETS["small"].est_vram_gb) + est_added_vram_gb
    peak_rss_gb = _peak_rss_gb()
    assert est_total_vram_gb <= LIVE_VRAM_BUDGET_GB, f"est VRAM {est_total_vram_gb:.3f} GB > {LIVE_VRAM_BUDGET_GB} GB"
    assert peak_rss_gb <= SUPERVISOR_RSS_BUDGET_GB, f"peak RSS {peak_rss_gb:.3f} GB > {SUPERVISOR_RSS_BUDGET_GB} GB"
    print(
        f"check_vram_and_rss_budgets: OK "
        f"(params={p_all:,} est_vram={est_total_vram_gb:.3f}GB<={LIVE_VRAM_BUDGET_GB}GB "
        f"peak_rss={peak_rss_gb:.3f}GB<={SUPERVISOR_RSS_BUDGET_GB}GB)"
    )


def main() -> None:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    check_all_heads_forward_backward_and_edges()
    check_epoch_ckpt_and_runtime_and_cli()
    check_32_combos_and_hypothesis_properties()
    check_real_clip015()
    check_vram_and_rss_budgets()
    print("test_op_all_heads_combo: OK")


if __name__ == "__main__":
    main()
