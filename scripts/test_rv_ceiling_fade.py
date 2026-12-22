"""Tests for opt-in Reality View Sky & Forward-Blocking Overhead Ceiling-Fade Compositor."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

from python.viz.rv_ceiling_fade import (
    CeilingFadeConfig,
    RvCeilingFadeError,
    build_synthetic_tunnel_points,
    composite_beamng_clip_frame,
    composite_sky_and_ceiling_if_enabled,
    compute_ceiling_alpha,
    compute_ceiling_alpha_if_enabled,
    render_sky_dome_gradient,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def test_real_beamng_clip015() -> None:
    if not REAL_CLIP015.is_dir():
        print("real BeamNG clip015 not present on runner; skipped")
        return

    cfg = CeilingFadeConfig(enabled=True, min_alpha=0.20)
    out_rgb, stats = composite_beamng_clip_frame(REAL_CLIP015, frame_idx=80, config=cfg)
    assert out_rgb.ndim == 3 and out_rgb.shape[2] == 3 and out_rgb.dtype == np.uint8
    assert stats["zero_alpha_count"] == 0
    assert stats["min_point_alpha"] >= cfg.min_alpha - 1e-6
    assert stats["faded_point_count"] > 0
    assert stats["sky_mean_luma"] > 80.0
    print(
        f"real BeamNG clip015: shape={out_rgb.shape}, faded_pts={stats['faded_point_count']}, "
        f"min_alpha={stats['min_point_alpha']:.2f}, sky_luma={stats['sky_mean_luma']:.1f} OK"
    )


def main() -> int:
    test_default_off_passthrough()
    test_tunnel_ceiling_alpha_invariants()
    test_sky_dome_and_compositor()
    test_validation_guards()
    test_safety_isolation()
    test_real_beamng_clip015()
    print("test_rv_ceiling_fade: all OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
