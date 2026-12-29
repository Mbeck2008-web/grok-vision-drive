"""Tests for opt-in Reality View Sky & Forward-Blocking Overhead Ceiling-Fade Compositor."""
from __future__ import annotations

import ast
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz.rv_ceiling_fade import (
    CeilingFadeConfig,
    RvCeilingFadeError,
    build_synthetic_tunnel_points,
    _resolve_clip_file,
    composite_beamng_clip_frame,
    composite_sky_and_ceiling_if_enabled,
    compute_ceiling_alpha,
    compute_ceiling_alpha_if_enabled,
    render_sky_dome_gradient,
)

REAL_CLIP015 = Path("/workspace/rv-preview/v2src/clip015")


def test_default_off_passthrough() -> None:
    cfg = CeilingFadeConfig()
    assert cfg.enabled is False
    assert 0.0 < cfg.min_alpha < 1.0

    pts = build_synthetic_tunnel_points()
    alpha_none = compute_ceiling_alpha_if_enabled(pts, config=None)
    alpha_off = compute_ceiling_alpha_if_enabled(pts, config=cfg)
    assert alpha_none.shape == (len(pts),) and alpha_none.dtype == np.float32
    assert np.all(alpha_none == 1.0)
    assert np.all(alpha_off == 1.0)

    fg = np.full((64, 96, 3), 120, dtype=np.uint8)
    fg_a = np.ones((64, 96), dtype=np.float32)
    out_none = composite_sky_and_ceiling_if_enabled(fg, fg_a, config=None)
    out_off = composite_sky_and_ceiling_if_enabled(fg, fg_a, config=cfg)
    assert out_none is fg
    assert out_off is fg
    print("default-OFF toggle: all-1 alpha & zero-copy passthrough OK")


def test_tunnel_ceiling_alpha_invariants() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20, roof_clearance_m=2.3, ceiling_full_fade_z_m=3.2)
    pts = build_synthetic_tunnel_points()
    alphas = compute_ceiling_alpha(pts, cfg)

    assert alphas.shape == (len(pts),) and alphas.dtype == np.float32
    assert np.all(np.isfinite(alphas))
    # Core invariant: NEVER hard-deleted (strictly >= min_alpha > 0) and <= 1.0
    assert float(alphas.min()) >= cfg.min_alpha - 1e-6
    assert float(alphas.min()) > 0.0
    assert float(alphas.max()) <= 1.0 + 1e-6

    # Road / ego-level points (z <= roof_clearance_m) MUST remain completely opaque (1.0)
    road_mask = pts[:, 2] <= cfg.roof_clearance_m
    assert bool(np.any(road_mask))
    assert np.allclose(alphas[road_mask], 1.0, atol=1e-6)

    # Overhead tunnel ceiling directly in front of chase cam MUST fade down near min_alpha
    overhead_front = (
        (pts[:, 2] >= cfg.ceiling_full_fade_z_m)
        & (pts[:, 1] >= 8.0)
        & (pts[:, 1] <= 24.0)
        & (np.abs(pts[:, 0]) <= 3.0)
    )
    assert bool(np.any(overhead_front))
    assert float(alphas[overhead_front].max()) <= cfg.min_alpha + 0.02

    # Smoothness: linearly ascending z from roof_clearance_m to ceiling_full_fade_z_m
    # must be monotonically non-increasing in alpha with intermediate values strictly between min_alpha and 1.0
    z_ramp = np.linspace(2.0, 4.0, 41, dtype=np.float32)
    ramp_pts = np.stack([np.zeros_like(z_ramp), np.full_like(z_ramp, 15.0), z_ramp], axis=1)
    ramp_a = compute_ceiling_alpha(ramp_pts, cfg)
    assert np.all(np.diff(ramp_a) <= 1e-6)
    mid_vals = ramp_a[(ramp_a > cfg.min_alpha + 0.05) & (ramp_a < 0.95)]
    assert len(mid_vals) >= 5
    # Exact smoothstep midpoint: at z=(roof+full)/2, block_w=0.5 => alpha = 1 - 0.5*(1 - min_alpha)
    z_mid = 0.5 * (cfg.roof_clearance_m + cfg.ceiling_full_fade_z_m)
    mid_pt = np.array([[0.0, 15.0, z_mid]], dtype=np.float32)
    expected_mid_alpha = 1.0 - 0.5 * (1.0 - cfg.min_alpha)
    assert abs(float(compute_ceiling_alpha(mid_pt, cfg)[0]) - expected_mid_alpha) < 1e-5

    # Points behind ego (y <= frustum_near_m) or far laterally (|x| >= half_w + margin) stay opaque (1.0)
    behind_pt = np.array([[0.0, -5.0, 4.5]], dtype=np.float32)
    far_side_pt = np.array([[25.0, 15.0, 4.5]], dtype=np.float32)
    far_ahead_pt = np.array([[0.0, 80.0, 4.5]], dtype=np.float32)
    assert float(compute_ceiling_alpha(behind_pt, cfg)[0]) == 1.0
    assert float(compute_ceiling_alpha(far_side_pt, cfg)[0]) == 1.0
    assert float(compute_ceiling_alpha(far_ahead_pt, cfg)[0]) == 1.0

    # Empty point cloud returns empty float32 array cleanly
    empty_a = compute_ceiling_alpha(np.zeros((0, 3), dtype=np.float32), cfg)
    assert empty_a.shape == (0,) and empty_a.dtype == np.float32

    print("tunnel ceiling alpha: smooth [min_alpha, 1.0], never hard-deleted, road/behind/side opaque OK")


def test_sky_dome_and_compositor() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.22)
    h, w = 120, 180
    sky = render_sky_dome_gradient(h, w, cfg)
    assert sky.shape == (h, w, 3) and sky.dtype == np.uint8

    horizon_y = int(round(h * cfg.sky_horizon_ratio))
    sky_region = sky[:horizon_y, :, :]
    # Sky dome MUST NEVER be dropped to black
    assert int(sky_region.min()) > 0
    assert float(sky_region.mean()) > 80.0
    # Vertical gradient: horizon is brighter than zenith
    assert float(sky[horizon_y - 2, :, :].mean()) > float(sky[2, :, :].mean()) + 20.0

    # Composite with sky background + semi-transparent overhead ceiling
    fg = np.zeros((h, w, 3), dtype=np.uint8)
    fg[horizon_y:, :, :] = (70, 75, 80)  # road below horizon
    fg[10:40, 40:140, :] = (90, 90, 95)  # overhead bridge deck
    fg_alpha = np.zeros((h, w), dtype=np.float32)
    fg_alpha[horizon_y:, :] = 1.0
    fg_alpha[10:40, 40:140] = 1.0

    ceil_alpha = np.ones((h, w), dtype=np.float32)
    ceil_alpha[10:40, 40:140] = cfg.min_alpha

    out1 = composite_sky_and_ceiling_if_enabled(fg, fg_alpha, config=cfg, ceiling_alpha_map=ceil_alpha)
    out2 = composite_sky_and_ceiling_if_enabled(fg, fg_alpha, config=cfg, ceiling_alpha_map=ceil_alpha)
    assert np.array_equal(out1, out2)

    # Open sky pixels (fg_alpha == 0) must equal exact sky dome (never black)
    assert np.array_equal(out1[0:8, 0:30], sky[0:8, 0:30])
    # Road pixels (fg_alpha == 1, ceil_alpha == 1) must equal exact road fg
    assert np.array_equal(out1[horizon_y + 10 :, :], fg[horizon_y + 10 :, :])
    # Faded ceiling pixels must blend between bridge fg and sky bg (neither pure fg nor pure sky)
    patch_out = out1[15:35, 60:120].astype(np.float32).mean()
    patch_fg = fg[15:35, 60:120].astype(np.float32).mean()
    patch_sky = sky[15:35, 60:120].astype(np.float32).mean()
    lo, hi = min(patch_fg, patch_sky), max(patch_fg, patch_sky)
    assert lo + 5.0 < patch_out < hi - 5.0

    print("sky dome gradient & compositor: full sky preserved, smooth ceiling blend, deterministic OK")


def test_validation_guards() -> None:
    for bad_cfg in [
        CeilingFadeConfig(enabled=True, min_alpha=0.0),   # hard-delete forbidden
        CeilingFadeConfig(enabled=True, min_alpha=-0.1),
        CeilingFadeConfig(enabled=True, min_alpha=1.0),
        CeilingFadeConfig(enabled=True, roof_clearance_m=0.0),
        CeilingFadeConfig(enabled=True, roof_clearance_m=3.5, ceiling_full_fade_z_m=3.0),
        CeilingFadeConfig(enabled=True, frustum_near_m=10.0, frustum_far_m=5.0),
        CeilingFadeConfig(enabled=True, frustum_half_width_m=0.0),
        CeilingFadeConfig(enabled=True, lateral_margin_m=0.0),
        CeilingFadeConfig(enabled=True, sky_horizon_ratio=0.01),
        CeilingFadeConfig(enabled=True, sky_zenith_rgb=(0, 0, 0)),  # black sky forbidden
        CeilingFadeConfig(enabled=True, sky_horizon_rgb=(0, 0, 0)),
    ]:
        try:
            bad_cfg.validate()
            raise AssertionError(f"expected RvCeilingFadeError for {bad_cfg}")
        except RvCeilingFadeError:
            pass

    cfg = CeilingFadeConfig(enabled=True)
    # NaN point coordinates must raise
    bad_pts = np.array([[0.0, 10.0, np.nan]], dtype=np.float32)
    try:
        compute_ceiling_alpha(bad_pts, cfg)
        raise AssertionError("expected RvCeilingFadeError on NaN points")
    except RvCeilingFadeError:
        pass

    # Wrong point shape must raise
    try:
        compute_ceiling_alpha(np.zeros((4, 2), dtype=np.float32), cfg)
        raise AssertionError("expected RvCeilingFadeError on (N,2) points")
    except RvCeilingFadeError:
        pass

    # Zero-alpha in ceiling_alpha_map must raise (never hard-deleted)
    fg = np.full((32, 48, 3), 100, dtype=np.uint8)
    fg_a = np.ones((32, 48), dtype=np.float32)
    bad_ca = np.zeros((32, 48), dtype=np.float32)
    try:
        composite_sky_and_ceiling_if_enabled(fg, fg_a, config=cfg, ceiling_alpha_map=bad_ca)
        raise AssertionError("expected RvCeilingFadeError on zero ceiling_alpha_map")
    except RvCeilingFadeError:
        pass

    print("validation guards: min_alpha>0, black-sky ban, NaN/shape/range guards OK")


def test_safety_isolation() -> None:
    mod_path = REPO_ROOT / "python/viz/rv_ceiling_fade.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    forbidden_prefixes = (
        "torch",
        "python.control",
        "python.runtime",
        "python.run_vision",
        "python.viz.rv_clip_bundle",
        "python.viz.rv_model_tiers",
        "python.viz.rl_view",
        "python.viz.rv_offline_rerender",
    )
    bad = [m for m in imports if any(m == p or m.startswith(p + ".") for p in forbidden_prefixes)]
    assert not bad, f"forbidden imports found: {bad}"
    print("safety isolation: zero safety/actuation/heartbeat/torch/#389/#392/#393 imports OK")


def _expect_error(fn, what: str) -> None:
    try:
        fn()
    except RvCeilingFadeError:
        return
    raise AssertionError(f"expected RvCeilingFadeError: {what}")


def test_smoothstep_off_midpoint_and_lateral_symmetry() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    # Height ramp: roof 2.3 -> full 3.2. At t=0.25 smoothstep = 0.15625 (linear would be 0.25).
    for t in (0.25, 0.75):
        z = cfg.roof_clearance_m + t * (cfg.ceiling_full_fade_z_m - cfg.roof_clearance_m)
        s = t * t * (3.0 - 2.0 * t)
        expected = 1.0 - s * (1.0 - cfg.min_alpha)
        got = float(compute_ceiling_alpha(np.array([[0.0, 15.0, z]]), cfg)[0])
        assert abs(got - expected) < 1e-5, (t, got, expected)
        linear = 1.0 - t * (1.0 - cfg.min_alpha)
        assert abs(got - linear) > 0.05
    # Lateral ramp is symmetric in |x|: x in +/-(7.5, 11.0) partial, |x| >= 11 opaque.
    for ax in (8.0, 9.25, 10.5, 25.0):
        ap = float(compute_ceiling_alpha(np.array([[ax, 15.0, 4.5]]), cfg)[0])
        an = float(compute_ceiling_alpha(np.array([[-ax, 15.0, 4.5]]), cfg)[0])
        assert abs(ap - an) < 1e-6, (ax, ap, an)
    assert float(compute_ceiling_alpha(np.array([[-25.0, 15.0, 4.5]]), cfg)[0]) == 1.0
    assert float(compute_ceiling_alpha(np.array([[-9.25, 15.0, 4.5]]), cfg)[0]) > cfg.min_alpha + 0.05
    # Forward ramp-in partial zone and ramp-out partial zone are smooth too
    a_near = float(compute_ceiling_alpha(np.array([[0.0, 0.5 + 0.75, 4.5]]), cfg)[0])
    assert cfg.min_alpha < a_near < 1.0
    print("smoothstep off-midpoint values & left/right |x| symmetry OK")


def test_sky_dark_colors_and_zero_channels() -> None:
    # Dark but non-black sky stays dark (not lifted to >= 1 per channel by accident) and never black.
    cfg = CeilingFadeConfig(enabled=True, sky_zenith_rgb=(0, 0, 200), sky_horizon_rgb=(0, 100, 255))
    sky = render_sky_dome_gradient(60, 80, cfg)
    assert tuple(int(c) for c in sky[0, 0]) == (0, 0, 200), sky[0, 0]
    assert int(sky[:, :, :].max(axis=2).min()) >= 1
    cfg2 = CeilingFadeConfig(enabled=True, sky_zenith_rgb=(3, 0, 4), sky_horizon_rgb=(3, 0, 4))
    sky2 = render_sky_dome_gradient(40, 40, cfg2)
    assert tuple(int(c) for c in sky2[0, 0]) == (3, 0, 4), sky2[0, 0]
    # Every sky pixel (above horizon) has at least one non-zero channel.
    hz = int(round(40 * cfg2.sky_horizon_ratio))
    assert int(sky2[:hz].max(axis=2).min()) >= 1
    print("sky dome: zero channels preserved, every sky pixel non-black OK")


def test_validation_guards_extended() -> None:
    cfg = CeilingFadeConfig(enabled=True)
    _expect_error(lambda: render_sky_dome_gradient(1, 8, cfg), "h<2")
    _expect_error(lambda: render_sky_dome_gradient(8, 1, cfg), "w<2")
    _expect_error(lambda: render_sky_dome_gradient(0, 0, cfg), "0x0")

    fg = np.full((16, 24, 3), 100, dtype=np.uint8)
    fa = np.ones((16, 24), dtype=np.float32)
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg.astype(np.float32), fa, config=cfg), "fg float")
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg[:, :, 0], fa, config=cfg), "fg 2d")
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg[:, :, :2], fa[:, :], config=cfg), "fg 2ch")
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled([[1]], fa, config=cfg), "fg list")
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, np.ones((16, 23), dtype=np.float32), config=cfg), "fa shape")
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, np.ones((16,), dtype=np.float32), config=cfg), "fa 1d")
    bad_fa = fa.copy()
    bad_fa[3, 3] = np.nan
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, bad_fa, config=cfg), "fa nan")
    bad_fa[3, 3] = np.inf
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, bad_fa, config=cfg), "fa inf")

    hi_ca = np.full((16, 24), 1.5, dtype=np.float32)
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, fa, config=cfg, ceiling_alpha_map=hi_ca), "ca>1")
    _expect_error(
        lambda: composite_sky_and_ceiling_if_enabled(fg, fa, config=cfg, ceiling_alpha_map=np.ones((4, 4), np.float32)),
        "ca shape",
    )
    nan_ca = np.ones((16, 24), dtype=np.float32)
    nan_ca[0, 0] = np.nan
    _expect_error(lambda: composite_sky_and_ceiling_if_enabled(fg, fa, config=cfg, ceiling_alpha_map=nan_ca), "ca nan")
    # ceiling_alpha_map == 1 everywhere is a no-op vs no map
    assert np.array_equal(
        composite_sky_and_ceiling_if_enabled(fg, fa, config=cfg, ceiling_alpha_map=np.ones((16, 24), np.float32)),
        composite_sky_and_ceiling_if_enabled(fg, fa, config=cfg),
    )

    for bad in [
        CeilingFadeConfig(enabled=True, sky_zenith_rgb=(256, 10, 20)),
        CeilingFadeConfig(enabled=True, sky_horizon_rgb=(10, -1, 20)),
        CeilingFadeConfig(enabled=True, sky_zenith_rgb=(True, 10, 20)),
        CeilingFadeConfig(enabled=True, ground_fallback_rgb=(1.5, 10, 20)),
        CeilingFadeConfig(enabled=True, sky_zenith_rgb=(10, 20)),
        CeilingFadeConfig(enabled=True, sky_horizon_ratio=0.99),
        CeilingFadeConfig(enabled=True, sky_horizon_ratio=0.96),
        CeilingFadeConfig(enabled=True, frustum_near_m=0.0),
        CeilingFadeConfig(enabled=True, frustum_near_m=-1.0),
        CeilingFadeConfig(enabled=True, roof_clearance_m=True),
        CeilingFadeConfig(enabled=True, frustum_near_m=True),
        CeilingFadeConfig(enabled=True, min_alpha=True),
        CeilingFadeConfig(enabled=True, sky_horizon_ratio=False),
    ]:
        _expect_error(bad.validate, f"bad cfg {bad}")

    off = CeilingFadeConfig(enabled=False)
    _expect_error(lambda: compute_ceiling_alpha_if_enabled(np.zeros((4, 2)), off), "disabled (N,2)")
    _expect_error(lambda: compute_ceiling_alpha_if_enabled(np.zeros((4,)), None), "disabled 1d")
    _expect_error(lambda: compute_ceiling_alpha_if_enabled(np.zeros((2, 4, 3)), off), "disabled 3d")
    print("extended guards: size/dtype/shape/NaN/range/bool/disabled-shape OK")


_MAIN_K = [785.004628, 785.004628, 320.0, 240.0]


def _write_synth_clip(
    root: Path,
    *,
    ceiling: bool = True,
    with_depth: bool = True,
    depth_in_clip: bool = True,
    black_rgb: bool = False,
) -> None:
    """Write a tiny BeamNG-format clip: main RGB + main_depth (planar_z_cm) + state.jsonl.

    Camera = clip015 main mount (pos (0, 1.2, 1.26), pitch -6 deg). With ``ceiling`` the top rows
    see a tunnel roof ~5 m above the road; otherwise they see sky (no-return at far plane).
    """
    h, w = 120, 160
    pitch = math.radians(-6.0)
    fwd = np.array([0.0, math.cos(pitch), math.sin(pitch)])
    up = np.array([0.0, -math.sin(pitch), math.cos(pitch)])
    down = -up
    pos = np.array([0.0, 1.2, 1.26])
    fx, fy, cx, cy = 196.25, 196.25, 80.0, 60.0
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.zeros((h, w), dtype=np.uint16)
    for v in range(h):
        for u in range(w):
            yc = (v - cy) / fy
            d_cam = fwd + yc * down
            if d_cam[2] < -1e-6:  # ray going down: hit road plane z=0
                t = -pos[2] / d_cam[2]
                z_plan = t * float(np.dot(d_cam, fwd))
                if z_plan >= 300.0:  # beyond far plane: treat as no-return
                    depth[v, u] = 30000
                    rgb[v, u] = (150, 190, 240)
                    continue
                depth[v, u] = int(round(z_plan * 100.0))
                rgb[v, u] = (90, 90, 95)
            elif ceiling and d_cam[2] > 1e-6:  # ray going up: hit roof plane z=5.0
                t = (5.0 - pos[2]) / d_cam[2]
                z_plan = t * float(np.dot(d_cam, fwd))
                if z_plan >= 300.0:
                    depth[v, u] = 30000
                    rgb[v, u] = (150, 190, 240)
                    continue
                depth[v, u] = int(round(z_plan * 100.0))
                rgb[v, u] = (40, 38, 36)
            else:
                depth[v, u] = 30000  # sky no-return (far 300 m)
                rgb[v, u] = (150, 190, 240)
    if black_rgb:
        rgb[:] = 0
    (root / "raw" / "main" / "000").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "raw" / "main" / "000" / "000000.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if with_depth:
        droot = root if depth_in_clip else root.parent / "gt_eval_only"
        ddir = (droot / "raw" / "main_depth" / "000") if depth_in_clip else (droot / "main_depth" / "000")
        ddir.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(ddir / "000000.png"), depth)
    cam = {
        "file": "raw/main/000/000000.png",
        "pos_m": [0.0, 1.2, 1.26],
        "yaw_deg": 0.0,
        "pitch_deg": -6.0,
        "far_m": 300.0,
        "K": [fx, fy, cx, cy],
    }
    dep = dict(cam, file="raw/main_depth/000/000000.png")
    row = {"i": 0, "cams": {"main": cam, "main_depth": dep}}
    (root / "state.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_synth_clip_tempdir() -> None:
    """Always-runs CI test: real-format clip in a temp dir, with depth inside the clip."""
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip"
        _write_synth_clip(clip, ceiling=True)
        out, st = composite_beamng_clip_frame(clip, frame_idx=0, config=cfg)
        assert out.shape == (120, 160, 3) and out.dtype == np.uint8
        assert st["depth_file"] is not None and Path(st["depth_file"]).is_relative_to(clip.resolve())
        assert st["geometry_pixel_count"] > 0
        assert st["faded_point_count"] > 0, st
        assert abs(st["min_point_alpha"] - cfg.min_alpha) < 1e-5, st
        assert st["zero_alpha_count"] == 0
        rgb = cv2.cvtColor(cv2.imread(str(clip / "raw/main/000/000000.png")), cv2.COLOR_BGR2RGB)
        # Roof pixel near top centre (ego y ~ ahead, z ~5): must be brightened toward sky (blended),
        # which fails if ceiling_alpha_map is dropped.
        top = (2, 80)
        assert rgb[top].mean() < 60
        assert float(out[top].mean()) > float(rgb[top].mean()) + 25.0, (out[top], rgb[top])
        # Road pixel bottom centre must stay the road colour (opaque, below roof clearance).
        bot = (115, 80)
        assert np.array_equal(out[bot], rgb[bot]), (out[bot], rgb[bot])

        # enabled=False: unchanged RGB, zero faded points, neutral min alpha.
        out_off, st_off = composite_beamng_clip_frame(clip, frame_idx=0, config=CeilingFadeConfig(enabled=False))
        assert np.array_equal(out_off, rgb)
        assert st_off["faded_point_count"] == 0 and st_off["min_point_alpha"] == 1.0
        out_none, _ = composite_beamng_clip_frame(clip, frame_idx=0, config=None)
        assert out_none.shape == out.shape  # None => enabled verification (default min_alpha)

        # Black RGB with the SAME depth: geometry stats may match, but the output must not.
        clip_b = Path(td) / "clip_black"
        _write_synth_clip(clip_b, ceiling=True, black_rgb=True)
        out_b, st_b = composite_beamng_clip_frame(clip_b, frame_idx=0, config=cfg)
        assert not np.array_equal(out_b, out)
        assert abs(float(out_b[top].mean()) - float(out[top].mean())) > 3.0

        # Open-sky clip: sky pixels take the sky dome (never black), nothing overhead faded to 0.
        clip_s = Path(td) / "clip_sky"
        _write_synth_clip(clip_s, ceiling=False)
        out_s, st_s = composite_beamng_clip_frame(clip_s, frame_idx=0, config=cfg)
        assert st_s["sky_pixel_count"] > 0 and st_s["sky_mean_luma"] > 80.0
        assert st_s["zero_alpha_count"] == 0

        # Depth in sibling gt_eval_only/ (recorded-clip layout) is found.
        clip_g = Path(td) / "sub" / "clip_gt"
        _write_synth_clip(clip_g, ceiling=True, depth_in_clip=False)
        out_g, st_g = composite_beamng_clip_frame(clip_g, frame_idx=0, config=cfg)
        assert np.array_equal(out_g, out) and st_g["faded_point_count"] == st["faded_point_count"]

        # No depth anywhere: neutral stats, RGB unchanged (no synthetic stand-in).
        clip_n = Path(td) / "nod" / "clip_nodepth"
        _write_synth_clip(clip_n, ceiling=True, with_depth=False)
        out_n, st_n = composite_beamng_clip_frame(clip_n, frame_idx=0, config=cfg)
        assert st_n["depth_file"] is None and st_n["faded_point_count"] == 0
    print("synthetic temp-dir clip: depth-projected ceiling fade, enabled=False neutral, gt_eval_only fallback OK")


def test_clip_path_containment_and_errors() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        secret = tdp / "outside_secret.png"
        cv2.imwrite(str(secret), np.full((120, 160, 3), 77, dtype=np.uint8))
        assert cv2.imwrite(str(tdp / "outside_secret_depth.png"), np.full((120, 160), 1000, dtype=np.uint16))
        clip = tdp / "clip"
        _write_synth_clip(clip, ceiling=True)
        state = clip / "state.jsonl"
        orig = json.loads(state.read_text())

        def write_file_field(val: Any, key: str = "main") -> None:
            row = json.loads(json.dumps(orig))
            row["cams"][key]["file"] = val
            state.write_text(json.dumps(row) + "\n")

        for bad in ("../outside_secret.png", str(secret), "raw/../../outside_secret.png"):
            write_file_field(bad)
            _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), f"traversal {bad}")
        link = clip / "sym.png"
        link.symlink_to(secret)
        write_file_field("sym.png")
        _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), "symlink escape")
        # depth path traversal / symlink escape
        write_file_field("../outside_secret.png", key="main_depth")
        _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), "depth traversal")
        dlink = clip / "dsym.png"
        dlink.symlink_to(secret)
        write_file_field("dsym.png", key="main_depth")
        _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), "depth symlink escape")
        for bad_val in (123, ["raw/main/000/000000.png"], ""):
            write_file_field(bad_val)
            _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), f"non-str {bad_val!r}")
        state.write_text("{bad json\n")
        _expect_error(lambda: composite_beamng_clip_frame(clip, config=cfg), "corrupt json")
        state.write_text(json.dumps(orig) + "\n")
        _expect_error(lambda: composite_beamng_clip_frame(clip, frame_idx=5, config=cfg), "frame range")
        _expect_error(lambda: composite_beamng_clip_frame(clip, frame_idx=-1, config=cfg), "neg frame")
        _expect_error(lambda: composite_beamng_clip_frame(clip, camera="nope", config=cfg), "missing cam")
        _expect_error(lambda: composite_beamng_clip_frame(tdp / "missing_clip", config=cfg), "missing dir")
        # --- R3: containment must reject BEFORE any read; outside files are valid same-shape images ---
        out_rgb_ok = tdp / "outside_rgb.png"
        cv2.imwrite(str(out_rgb_ok), np.full((120, 160, 3), 77, dtype=np.uint8))
        out_depth_ok = tdp / "outside_depth.png"
        assert cv2.imwrite(str(out_depth_ok), np.full((120, 160), 1000, dtype=np.uint16))
        for bad in ("../outside_rgb.png", str(out_rgb_ok), "raw/../../outside_rgb.png"):
            write_file_field(bad)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "clip dir", f"rgb traversal {bad}")
        (clip / "sym_rgb.png").symlink_to(out_rgb_ok)
        write_file_field("sym_rgb.png")
        _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "escapes", "rgb symlink escape")
        for bad in ("../outside_depth.png", str(out_depth_ok)):
            write_file_field(bad, key="main_depth")
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "clip dir", f"depth traversal {bad}")
        (clip / "sym_depth.png").symlink_to(out_depth_ok)
        write_file_field("sym_depth.png", key="main_depth")
        _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "escapes", "depth symlink escape")

        # Windows drive paths: rejected as non-relative even if a same-named relative file exists in-clip
        (clip / "C:" / "Windows").mkdir(parents=True, exist_ok=True)
        shutil.copy(clip / "raw/main/000/000000.png", clip / "C:" / "Windows" / "win.png")
        for bad in ("C:/Windows/win.png", "C:\\Windows\\win.png", "C:raw/main/000/000000.png"):
            write_file_field(bad)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "relative", f"win drive {bad}")
        # "." resolves to the clip root itself
        for key in ("main", "main_depth"):
            write_file_field(".", key=key)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "escapes", f"dot path {key}")
        # NUL byte in path -> RvCeilingFadeError (not raw ValueError)
        for key in ("main", "main_depth"):
            write_file_field("raw/a\x00b.png", key=key)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "NUL", f"nul path {key}")
        try:
            _resolve_clip_file(clip.resolve(), "raw/\x00.png", "probe")
            raise AssertionError("NUL path accepted")
        except RvCeilingFadeError:
            pass
        state.write_text(json.dumps(orig) + "\n")

        # sibling gt_eval_only/: symlink inside it pointing outside gt_eval_only must be rejected
        gclip = tdp / "gsub" / "gclip"
        _write_synth_clip(gclip, ceiling=True, with_depth=False)
        gdir = tdp / "gsub" / "gt_eval_only" / "main_depth" / "000"
        gdir.mkdir(parents=True)
        (gdir / "000000.png").symlink_to(out_depth_ok)
        _expect_error_msg(lambda: composite_beamng_clip_frame(gclip, config=cfg), "escapes", "gt_eval_only symlink escape")
        (gdir / "000000.png").unlink()
        shutil.copy(clip / "raw/main_depth/000/000000.png", gdir / "000000.png")
        _, st_g = composite_beamng_clip_frame(gclip, config=cfg)
        assert st_g["depth_file"] is not None and st_g["faded_point_count"] > 0
        # in-clip symlink to an in-clip file is fine
        (clip / "ok_link.png").symlink_to(clip / "raw/main/000/000000.png")
        write_file_field("ok_link.png")
        out, _ = composite_beamng_clip_frame(clip, config=cfg)
        assert out.shape == (120, 160, 3)
    print("clip path containment: ../, absolute, symlink escape (RGB+depth), malformed inputs OK")


def test_real_beamng_clip015() -> None:
    if not REAL_CLIP015.is_dir():
        skip_check("real_beamng_clip015", f"{REAL_CLIP015} not present on this runner")
        return

    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    # Frame 61 is inside the clip015 tunnel: the roof overhead must fade from real depth + camera.
    out_rgb, stats = composite_beamng_clip_frame(REAL_CLIP015, frame_idx=61, config=cfg)
    assert out_rgb.ndim == 3 and out_rgb.shape[2] == 3 and out_rgb.dtype == np.uint8
    assert stats["depth_file"] is not None, "real clip verification must use clip015 GT depth"
    assert stats["geometry_pixel_count"] > 100000
    assert stats["zero_alpha_count"] == 0
    assert stats["min_point_alpha"] >= cfg.min_alpha - 1e-6
    assert stats["faded_point_count"] > 10000, stats
    src = cv2.cvtColor(cv2.imread(str(REAL_CLIP015 / "raw/main/000/000061.png")), cv2.COLOR_BGR2RGB)
    roof = (slice(0, 30), slice(280, 360))
    assert float(out_rgb[roof].mean()) > float(src[roof].mean()) + 20.0, "tunnel roof must blend toward sky"
    road = (slice(420, 470), slice(200, 440))
    assert np.array_equal(out_rgb[road], src[road]), "road must stay opaque"

    out_off, st_off = composite_beamng_clip_frame(
        REAL_CLIP015, frame_idx=61, config=CeilingFadeConfig(enabled=False, min_alpha=0.20)
    )
    assert np.array_equal(out_off, src)
    assert st_off["faded_point_count"] == 0 and st_off["min_point_alpha"] == 1.0

    # Replacing the real RGB with an all-black PNG must change the composited output.
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "clip015"
        (fake / "raw" / "main" / "000").mkdir(parents=True)
        shutil.copy(REAL_CLIP015 / "state.jsonl", fake / "state.jsonl")
        depth_src = Path(stats["depth_file"])
        gt = fake.parent / "gt_eval_only" / "main_depth" / "000"
        gt.mkdir(parents=True)
        shutil.copy(depth_src, gt / depth_src.name)
        cv2.imwrite(str(fake / "raw/main/000/000061.png"), np.zeros_like(src))
        out_b, st_b = composite_beamng_clip_frame(fake, frame_idx=61, config=cfg)
        assert not np.array_equal(out_b, out_rgb)
        assert abs(float(out_b[roof].mean()) - float(out_rgb[roof].mean())) > 3.0
    print(
        f"real BeamNG clip015 f0061 (tunnel): faded_pts={stats['faded_point_count']}, "
        f"min_alpha={stats['min_point_alpha']:.2f}, sky_px={stats['sky_pixel_count']}, "
        f"sky_luma={stats['sky_mean_luma']:.1f}, depth={stats['depth_file']} OK"
    )



def _expect_error_msg(fn, needle: str, what: str) -> None:
    try:
        fn()
    except RvCeilingFadeError as exc:
        assert needle in str(exc), f"{what}: expected {needle!r} in error, got {exc}"
        return
    raise AssertionError(f"expected RvCeilingFadeError: {what}")


def _write_oriented_clip(root: Path, yaw_deg: float, pitch_deg: float, depth_cm: int) -> None:
    """Clip whose depth is a constant planar depth (fronto-parallel plane w.r.t. the camera)."""
    h, w = 120, 160
    (root / "raw" / "main" / "000").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "main_depth" / "000").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "raw/main/000/000000.png"), np.full((h, w, 3), (40, 38, 36), dtype=np.uint8))
    assert cv2.imwrite(str(root / "raw/main_depth/000/000000.png"), np.full((h, w), depth_cm, dtype=np.uint16))
    cam = {
        "file": "raw/main/000/000000.png",
        "pos_m": [0.0, 0.0, 1.26],
        "yaw_deg": float(yaw_deg),
        "pitch_deg": float(pitch_deg),
        "far_m": 300.0,
        "K": [196.25, 196.25, 80.0, 60.0],
    }
    row = {"i": 0, "cams": {"main": cam, "main_depth": dict(cam, file="raw/main_depth/000/000000.png")}}
    (root / "state.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def _changed_mask(root: Path, cfg: CeilingFadeConfig) -> np.ndarray:
    out, _ = composite_beamng_clip_frame(root, frame_idx=0, config=cfg)
    rgb = cv2.cvtColor(cv2.imread(str(root / "raw/main/000/000000.png")), cv2.COLOR_BGR2RGB)
    return np.any(out != rgb, axis=2)


def test_sky_round_half_even_black_row() -> None:
    # Skeptic 2 counterexample: t_sky == 0.5 exactly at row 2143 -> rint([0.5, 0.5, 0]) == [0, 0, 0].
    cfg = CeilingFadeConfig(enabled=True, sky_zenith_rgb=(1, 0, 0), sky_horizon_rgb=(0, 1, 0))
    sky = render_sky_dome_gradient(5942, 4, cfg, horizon_row=5940)
    assert int(sky[2143, 0].sum()) > 0, f"sky row 2143 dropped to black: {sky[2143, 0]}"
    assert int(sky[:5940].max(axis=2).min()) >= 1
    print("sky dome: round-half-even all-zero row lifted to non-black OK")


def test_camera_yaw_pitch_orientation() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    with tempfile.TemporaryDirectory() as td:
        # yaw=+90 (CW right): camera looks along ego +X; image LEFT columns see ego +Y (ahead),
        # image RIGHT columns see ego -Y (behind). Overhead plane at 6 m planar depth.
        left = Path(td) / "yaw_p90"
        _write_oriented_clip(left, 90.0, 0.0, 600)
        fm = _changed_mask(left, cfg)
        l_cnt, r_cnt = int(fm[:, :80].sum()), int(fm[:, 80:].sum())
        assert l_cnt > 500 and r_cnt == 0, f"yaw=+90: faded left={l_cnt} right={r_cnt}"

        right = Path(td) / "yaw_m90"
        _write_oriented_clip(right, -90.0, 0.0, 600)
        fm = _changed_mask(right, cfg)
        l_cnt, r_cnt = int(fm[:, :80].sum()), int(fm[:, 80:].sum())
        assert r_cnt > 500 and l_cnt == 0, f"yaw=-90: faded left={l_cnt} right={r_cnt}"

        # pitch=+20 (looking up): centre ray hits the plane above the roof -> faded.
        up = Path(td) / "pitch_p20"
        _write_oriented_clip(up, 0.0, 20.0, 1500)
        assert int(_changed_mask(up, cfg).sum()) > 5000, "pitch=+20 should see overhead structure"
        # pitch=-20 (looking down): same plane distance is below -> road level -> opaque.
        down = Path(td) / "pitch_m20"
        _write_oriented_clip(down, 0.0, -20.0, 1500)
        assert int(_changed_mask(down, cfg).sum()) == 0, "pitch=-20 should see road-level structure"
    print("camera yaw (CW-right) and pitch (+up) unprojection orientation OK")


def test_clip_guard_errors_extended() -> None:
    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        clip = tdp / "clip"
        _write_synth_clip(clip, ceiling=True)
        state = clip / "state.jsonl"
        orig = json.loads(state.read_text())

        def write_row(mut) -> None:
            row = json.loads(json.dumps(orig))
            mut(row)
            state.write_text(json.dumps(row) + "\n")

        # frame_idx=True must be rejected (bool is an int subclass; True would silently mean frame 1)
        _expect_error(lambda: composite_beamng_clip_frame(clip, frame_idx=True, config=cfg), "frame_idx True")
        _expect_error(lambda: composite_beamng_clip_frame(clip, frame_idx=0.0, config=cfg), "frame_idx float")

        for fx, fy in ((0.0, 196.25), (-196.25, 196.25), (196.25, 0.0), (196.25, -1.0)):
            def mut(row, fx=fx, fy=fy):
                row["cams"]["main"]["K"] = [fx, fy, 80.0, 60.0]
            write_row(mut)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "focal", f"K fx={fx} fy={fy}")
        for far in (0.0, -300.0):
            def mut(row, far=far):
                row["cams"]["main"]["far_m"] = far
            write_row(mut)
            _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "far_m", f"far_m={far}")
        state.write_text(json.dumps(orig) + "\n")

        # in-clip uint16 depth with mismatched shape
        bad_depth = clip / "raw" / "main_depth" / "000" / "bad.png"
        assert cv2.imwrite(str(bad_depth), np.full((60, 80), 1000, dtype=np.uint16))
        write_row(lambda row: row["cams"]["main_depth"].__setitem__("file", "raw/main_depth/000/bad.png"))
        _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "depth shape", "mismatched depth shape")
        bad_dtype = clip / "raw" / "main_depth" / "000" / "u8.png"
        cv2.imwrite(str(bad_dtype), np.full((120, 160), 10, dtype=np.uint8))
        write_row(lambda row: row["cams"]["main_depth"].__setitem__("file", "raw/main_depth/000/u8.png"))
        _expect_error_msg(lambda: composite_beamng_clip_frame(clip, config=cfg), "uint16", "uint8 depth")
    print("clip guards: bool frame_idx, fx/fy>0, far_m>0, depth shape/dtype OK")

def main() -> int:
    test_default_off_passthrough()
    test_tunnel_ceiling_alpha_invariants()
    test_smoothstep_off_midpoint_and_lateral_symmetry()
    test_sky_dome_and_compositor()
    test_sky_dark_colors_and_zero_channels()
    test_validation_guards()
    test_validation_guards_extended()
    test_safety_isolation()
    test_synth_clip_tempdir()
    test_clip_path_containment_and_errors()
    test_clip_guard_errors_extended()
    test_camera_yaw_pitch_orientation()
    test_sky_round_half_even_black_row()
    test_real_beamng_clip015()
    print("test_rv_ceiling_fade: all OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
