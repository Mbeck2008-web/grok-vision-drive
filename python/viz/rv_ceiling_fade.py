"""Opt-in Reality View Sky & Forward-Blocking Overhead Ceiling-Fade Compositor.

Default OFF (`CeilingFadeConfig.enabled=False`). Pure OpenCV + NumPy + stdlib.
Zero torch, zero VRAM, zero safety/actuation/heartbeat imports, zero `#389`/`#392`/`#393` imports.

Core guarantees (Michael's Dec 9 Reality View spec):
1. Overhead structures (tunnels, overpasses, bridge decks above ego roof height blocking
   the chase-cam forward view frustum) receive a smooth C^1 per-point alpha fade bounded
   strictly in `[min_alpha, 1.0]` with `0 < min_alpha < 1.0` — NEVER hard-deleted (`alpha > 0`).
2. Road, vehicles, barriers at/below ego roof height (`z <= roof_clearance_m`), structures
   behind ego, or structures outside the forward corridor remain completely opaque (`alpha == 1.0`).
3. Full sky dome / horizon atmospheric gradient is always rendered and preserved behind
   unoccupied sky pixels and faded overhead structures — NEVER dropped to black.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class RvCeilingFadeError(ValueError):
    """Raised on invalid ceiling-fade configuration, point cloud, or compositor input."""


def _validate_rgb_tuple(name: str, val: tuple[int, int, int], *, forbid_black: bool = False) -> None:
    if not isinstance(val, (tuple, list)) or len(val) != 3:
        raise RvCeilingFadeError(f"{name} must be a 3-tuple of ints in [0, 255], got {val!r}")
    for c in val:
        if isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not (0 <= int(c) <= 255):
            raise RvCeilingFadeError(f"{name} channel must be int in [0, 255], got {c!r}")
    if forbid_black and (int(val[0]) + int(val[1]) + int(val[2])) == 0:
        raise RvCeilingFadeError(f"{name} cannot be pure black (0, 0, 0); sky must never drop to black")


@dataclass(frozen=True)
class CeilingFadeConfig:
    """Configuration for overhead ceiling-fade & sky dome compositor (default OFF)."""

    enabled: bool = False
    min_alpha: float = 0.18
    roof_clearance_m: float = 2.3
    ceiling_full_fade_z_m: float = 3.2
    frustum_near_m: float = 0.5
    frustum_far_m: float = 35.0
    frustum_half_width_m: float = 7.5
    lateral_margin_m: float = 3.5
    sky_horizon_ratio: float = 0.48
    sky_zenith_rgb: tuple[int, int, int] = (62, 118, 198)
    sky_horizon_rgb: tuple[int, int, int] = (196, 222, 246)
    ground_fallback_rgb: tuple[int, int, int] = (46, 52, 60)

    def validate(self) -> None:
        if not math.isfinite(float(self.min_alpha)) or not (0.0 < float(self.min_alpha) < 1.0):
            raise RvCeilingFadeError(
                f"min_alpha must be finite and strictly in (0, 1) so overhead structures are never hard-deleted; got {self.min_alpha!r}"
            )
        if not math.isfinite(float(self.roof_clearance_m)) or float(self.roof_clearance_m) <= 0.0:
            raise RvCeilingFadeError(f"roof_clearance_m must be finite and > 0, got {self.roof_clearance_m!r}")
        if (
            not math.isfinite(float(self.ceiling_full_fade_z_m))
            or float(self.ceiling_full_fade_z_m) <= float(self.roof_clearance_m)
        ):
            raise RvCeilingFadeError(
                f"ceiling_full_fade_z_m ({self.ceiling_full_fade_z_m!r}) must be > roof_clearance_m ({self.roof_clearance_m!r})"
            )
        if not math.isfinite(float(self.frustum_near_m)) or float(self.frustum_near_m) <= 0.0:
            raise RvCeilingFadeError(f"frustum_near_m must be finite and > 0, got {self.frustum_near_m!r}")
        if not math.isfinite(float(self.frustum_far_m)) or float(self.frustum_far_m) <= float(self.frustum_near_m):
            raise RvCeilingFadeError(
                f"frustum_far_m ({self.frustum_far_m!r}) must be > frustum_near_m ({self.frustum_near_m!r})"
            )
        if not math.isfinite(float(self.frustum_half_width_m)) or float(self.frustum_half_width_m) <= 0.0:
            raise RvCeilingFadeError(f"frustum_half_width_m must be > 0, got {self.frustum_half_width_m!r}")
        if not math.isfinite(float(self.lateral_margin_m)) or float(self.lateral_margin_m) <= 0.0:
            raise RvCeilingFadeError(f"lateral_margin_m must be > 0, got {self.lateral_margin_m!r}")
        if not math.isfinite(float(self.sky_horizon_ratio)) or not (0.05 <= float(self.sky_horizon_ratio) <= 0.95):
            raise RvCeilingFadeError(f"sky_horizon_ratio must be in [0.05, 0.95], got {self.sky_horizon_ratio!r}")
        _validate_rgb_tuple("sky_zenith_rgb", self.sky_zenith_rgb, forbid_black=True)
        _validate_rgb_tuple("sky_horizon_rgb", self.sky_horizon_rgb, forbid_black=True)
        _validate_rgb_tuple("ground_fallback_rgb", self.ground_fallback_rgb, forbid_black=False)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = max(float(edge1) - float(edge0), 1e-6)
    t = np.clip((x - float(edge0)) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_ceiling_alpha(
    points_ego_xyz: np.ndarray,
    config: CeilingFadeConfig,
) -> np.ndarray:
    """Compute smooth C^1 per-point alpha in `[min_alpha, 1.0]` for ego-frame 3D points `(N, 3)`.

    Ego frame: `+x` right, `+y` forward, `+z` up from ground.
    """
    config.validate()
    pts = np.asarray(points_ego_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise RvCeilingFadeError(f"points_ego_xyz must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if not np.all(np.isfinite(pts)):
        raise RvCeilingFadeError("points_ego_xyz contains non-finite values (NaN/Inf)")

    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    # 1. Height above ego roof clearance: 0 below roof_clearance_m, smoothly 1 at ceiling_full_fade_z_m
    h_w = _smoothstep(config.roof_clearance_m, config.ceiling_full_fade_z_m, z)

    # 2. Forward frustum window: smooth ramp-in after frustum_near_m, smooth ramp-out before frustum_far_m
    near_ramp = min(3.0, 0.25 * (config.frustum_far_m - config.frustum_near_m))
    far_ramp = min(6.0, 0.25 * (config.frustum_far_m - config.frustum_near_m))
    y_in = _smoothstep(config.frustum_near_m, config.frustum_near_m + near_ramp, y)
    y_out = 1.0 - _smoothstep(config.frustum_far_m - far_ramp, config.frustum_far_m, y)
    y_w = y_in * y_out

    # 3. Lateral corridor: 1 inside [-frustum_half_width_m, +frustum_half_width_m], smoothly 0 past +lateral_margin_m
    x_w = 1.0 - _smoothstep(
        config.frustum_half_width_m,
        config.frustum_half_width_m + config.lateral_margin_m,
        np.abs(x),
    )

    block_w = np.clip(h_w * y_w * x_w, 0.0, 1.0)
    alpha = 1.0 - block_w * (1.0 - float(config.min_alpha))
    return np.clip(alpha, float(config.min_alpha), 1.0).astype(np.float32)


def compute_ceiling_alpha_if_enabled(
    points_ego_xyz: np.ndarray,
    config: CeilingFadeConfig | None = None,
) -> np.ndarray:
    """Default-OFF wrapper: returns all-ones `(N,) float32` when disabled."""
    pts = np.asarray(points_ego_xyz)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise RvCeilingFadeError(f"points_ego_xyz must have shape (N, 3), got {pts.shape}")
    if config is None or not config.enabled:
        return np.ones((pts.shape[0],), dtype=np.float32)
    return compute_ceiling_alpha(pts, config)


def render_sky_dome_gradient(
    height: int,
    width: int,
    config: CeilingFadeConfig,
    *,
    horizon_row: int | None = None,
) -> np.ndarray:
    """Render full non-black sky dome + horizon atmospheric gradient `(H, W, 3)` uint8 RGB."""
    config.validate()
    h = int(height)
    w = int(width)
    if h < 2 or w < 2:
        raise RvCeilingFadeError(f"sky dome height/width must be >= 2, got ({h}, {w})")

    hz = int(round(h * float(config.sky_horizon_ratio))) if horizon_row is None else int(horizon_row)
    hz = max(1, min(h - 1, hz))

    zen = np.array(config.sky_zenith_rgb, dtype=np.float32)
    hor = np.array(config.sky_horizon_rgb, dtype=np.float32)
    gnd = np.array(config.ground_fallback_rgb, dtype=np.float32)

    out = np.empty((h, w, 3), dtype=np.uint8)

    # Sky dome above horizon: smooth zenith -> horizon atmospheric curve
    y_sky = np.linspace(0.0, 1.0, hz, dtype=np.float32)
    t_sky = np.power(y_sky, 0.68)[:, None]
    sky_col = zen[None, :] * (1.0 - t_sky) + hor[None, :] * t_sky
    # Guarantee strictly non-black sky pixels (>= 1 in at least one channel; clamp >= 1)
    sky_u8 = np.rint(sky_col).clip(1.0, 255.0).astype(np.uint8)
    out[:hz, :, :] = sky_u8[:, None, :]

    # Ground fallback below horizon: horizon haze -> ground base
    g_rows = h - hz
    y_gnd = np.linspace(0.0, 1.0, g_rows, dtype=np.float32)
    t_gnd = np.power(y_gnd, 0.45)[:, None]
    gnd_col = (0.55 * hor + 0.45 * gnd)[None, :] * (1.0 - t_gnd) + gnd[None, :] * t_gnd
    out[hz:, :, :] = np.rint(gnd_col).clip(0.0, 255.0).astype(np.uint8)[:, None, :]
    return out


def composite_sky_and_ceiling_if_enabled(
    fg_rgb: np.ndarray,
    fg_alpha: np.ndarray,
    config: CeilingFadeConfig | None = None,
    *,
    ceiling_alpha_map: np.ndarray | None = None,
    horizon_row: int | None = None,
) -> np.ndarray:
    """Composite Reality View foreground + faded overhead ceiling over full sky dome.

    Default OFF: returns exact `fg_rgb` object (`is fg_rgb`, zero copy).
    """
    if config is None or not config.enabled:
        return fg_rgb
    config.validate()

    if not isinstance(fg_rgb, np.ndarray) or fg_rgb.ndim != 3 or fg_rgb.shape[2] != 3 or fg_rgb.dtype != np.uint8:
        raise RvCeilingFadeError(
            f"fg_rgb must be (H, W, 3) uint8, got {getattr(fg_rgb, 'shape', None)} {getattr(fg_rgb, 'dtype', None)}"
        )
    h, w = fg_rgb.shape[:2]
    fa = np.asarray(fg_alpha, dtype=np.float32)
    if fa.shape != (h, w) or not np.all(np.isfinite(fa)):
        raise RvCeilingFadeError(f"fg_alpha must be finite ({h}, {w}), got {fa.shape}")
    fa = np.clip(fa, 0.0, 1.0)

    if ceiling_alpha_map is not None:
        ca = np.asarray(ceiling_alpha_map, dtype=np.float32)
        if ca.shape != (h, w) or not np.all(np.isfinite(ca)):
            raise RvCeilingFadeError(f"ceiling_alpha_map must be finite ({h}, {w}), got {ca.shape}")
        if float(ca.min()) < float(config.min_alpha) - 1e-5 or float(ca.max()) > 1.0 + 1e-5:
            raise RvCeilingFadeError(
                f"ceiling_alpha_map must lie in [min_alpha={config.min_alpha}, 1.0] (never hard-deleted); "
                f"got [{float(ca.min()):.4f}, {float(ca.max()):.4f}]"
            )
        eff_alpha = fa * ca
    else:
        eff_alpha = fa

    sky_bg = render_sky_dome_gradient(h, w, config, horizon_row=horizon_row)
    a3 = eff_alpha[:, :, None]
    comp = a3 * fg_rgb.astype(np.float32) + (1.0 - a3) * sky_bg.astype(np.float32)
    return np.rint(comp).clip(0.0, 255.0).astype(np.uint8)


def build_synthetic_tunnel_points() -> np.ndarray:
    """Build deterministic ego-frame 3D tunnel + road point cloud `(N, 3)` float32."""
    xs_road = np.linspace(-6.0, 6.0, 13, dtype=np.float32)
    ys_road = np.linspace(2.0, 30.0, 15, dtype=np.float32)
    xx, yy = np.meshgrid(xs_road, ys_road)
    road = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size, dtype=np.float32)], axis=1)

    xs_ceil = np.linspace(-7.0, 7.0, 15, dtype=np.float32)
    ys_ceil = np.linspace(4.0, 28.0, 13, dtype=np.float32)
    cx, cy = np.meshgrid(xs_ceil, ys_ceil)
    ceil_pts = np.stack([cx.ravel(), cy.ravel(), np.full(cx.size, 4.4, dtype=np.float32)], axis=1)

    # Transition arch pillars from z=1.5 to z=4.0
    zs_arch = np.linspace(1.5, 4.0, 11, dtype=np.float32)
    arch_l = np.stack([np.full_like(zs_arch, -5.0), np.full_like(zs_arch, 15.0), zs_arch], axis=1)
    arch_r = np.stack([np.full_like(zs_arch, 5.0), np.full_like(zs_arch, 15.0), zs_arch], axis=1)
    return np.concatenate([road, ceil_pts, arch_l, arch_r], axis=0).astype(np.float32)


def composite_beamng_clip_frame(
    clip_dir: str | Path,
    *,
    frame_idx: int = 0,
    camera: str = "main",
    config: CeilingFadeConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify sky dome + overhead tunnel ceiling fade on a real BeamNG clip frame."""
    cfg = config if config is not None else CeilingFadeConfig(enabled=True)
    cfg.validate()
    root = Path(clip_dir)
    state_path = root / "state.jsonl"
    if not state_path.is_file():
        raise RvCeilingFadeError(f"missing state.jsonl in {root}")

    rows = [json.loads(line) for line in state_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or not (0 <= int(frame_idx) < len(rows)):
        raise RvCeilingFadeError(f"frame_idx {frame_idx} out of range for {len(rows)} rows")
    cam_entry = (rows[int(frame_idx)].get("cams") or {}).get(camera)
    if not isinstance(cam_entry, dict) or not cam_entry.get("file"):
        raise RvCeilingFadeError(f"camera {camera!r} missing in frame {frame_idx}")
    bgr = cv2.imread(str(root / cam_entry["file"]), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RvCeilingFadeError(f"failed to read {root / cam_entry['file']}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    # Compute smooth per-point alphas on synthetic overhead tunnel geometry in ego frame
    tunnel_pts = build_synthetic_tunnel_points()
    pt_alphas = compute_ceiling_alpha(tunnel_pts, cfg)

    # Build foreground alpha (open sky band in top 15% + real BeamNG road/scene + faded bridge band)
    fg_alpha = np.ones((h, w), dtype=np.float32)
    sky_band_h = max(4, int(round(h * 0.14)))
    fg_alpha[:sky_band_h, :] = 0.0

    ceil_map = np.ones((h, w), dtype=np.float32)
    bridge_y0, bridge_y1 = sky_band_h, min(h, sky_band_h + int(round(h * 0.16)))
    bridge_x0, bridge_x1 = int(round(w * 0.18)), int(round(w * 0.82))
    ceil_map[bridge_y0:bridge_y1, bridge_x0:bridge_x1] = float(pt_alphas.min())

    out_rgb = composite_sky_and_ceiling_if_enabled(rgb, fg_alpha, config=cfg, ceiling_alpha_map=ceil_map)
    stats = {
        "frame_index": int(frame_idx),
        "min_point_alpha": float(pt_alphas.min()),
        "max_point_alpha": float(pt_alphas.max()),
        "faded_point_count": int(np.count_nonzero(pt_alphas < 0.999)),
        "zero_alpha_count": int(np.count_nonzero(pt_alphas <= 0.0)),
        "sky_mean_luma": float(out_rgb[:sky_band_h, :, :].mean()),
    }
    return out_rgb, stats
