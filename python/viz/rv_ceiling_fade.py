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
from pathlib import Path, PureWindowsPath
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
        for _name in (
            "min_alpha",
            "roof_clearance_m",
            "ceiling_full_fade_z_m",
            "frustum_near_m",
            "frustum_far_m",
            "frustum_half_width_m",
            "lateral_margin_m",
            "sky_horizon_ratio",
        ):
            if isinstance(getattr(self, _name), bool):
                raise RvCeilingFadeError(f"{_name} must be a real number, not bool: {getattr(self, _name)!r}")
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
    # Guarantee strictly non-black sky PIXELS: keep true zero channels (e.g. (0, 0, 200)),
    # and only lift pixels whose every channel rounds to 0.
    sky_u8 = np.rint(sky_col).clip(1.0, 255.0).astype(np.uint8)
    # Per pixel: restore true zero channels where the pixel is non-black anyway,
    # so e.g. zenith (0, 0, 200) stays (0, 0, 200) while an all-zero pixel stays lifted to 1.
    sky_zero_ch = np.rint(sky_col) <= 0.0
    sky_keep = sky_zero_ch & np.any(~sky_zero_ch, axis=1, keepdims=True)
    sky_u8[sky_keep] = 0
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


# Depth sources for a BeamNG clip, in priority order. Recorded clips keep GT depth in the
# sibling ``gt_eval_only/`` folder (``raw/<cam>_depth/...`` -> ``gt_eval_only/<cam>_depth/...``).
_DEPTH_FALLBACK_DIRS = ("gt_eval_only",)
_SKY_DEPTH_FRAC = 0.999  # depth >= 0.999 * far_m is a sensor no-return (sky)


def _finite_floats(name: str, val: Any, n: int) -> list[float]:
    if isinstance(val, (str, bytes)) or not isinstance(val, (tuple, list, np.ndarray)) or len(val) != n:
        raise RvCeilingFadeError(f"{name} must be {n} finite numbers, got {val!r}")
    out: list[float] = []
    for c in val:
        if isinstance(c, bool) or not isinstance(c, (int, float, np.integer, np.floating)) or not math.isfinite(float(c)):
            raise RvCeilingFadeError(f"{name} must be {n} finite numbers, got {val!r}")
        out.append(float(c))
    return out


def _resolve_clip_file(clip_root: Path, rel: Any, what: str) -> Path:
    """Resolve ``rel`` (from state.jsonl) and require it to stay strictly inside ``clip_root``.

    ``clip_root`` must already be resolved. Rejects non-str, absolute paths, ``..`` traversal
    and symlinks whose target lies outside the clip.
    """
    if not isinstance(rel, str) or not rel:
        raise RvCeilingFadeError(f"{what} file must be a non-empty relative path string, got {rel!r}")
    if "\x00" in rel:
        raise RvCeilingFadeError(f"{what} file contains a NUL byte: {rel!r}")
    if Path(rel).is_absolute() or PureWindowsPath(rel).is_absolute() or PureWindowsPath(rel).drive:
        raise RvCeilingFadeError(f"{what} file must be relative to the clip dir, got {rel!r}")
    try:
        target = (clip_root / rel).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise RvCeilingFadeError(f"cannot resolve {what} file {rel!r}: {exc}") from exc
    if target == clip_root or not target.is_relative_to(clip_root):
        raise RvCeilingFadeError(f"{what} file {rel!r} escapes clip dir {clip_root}")
    return target


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ego-frame (right, down, forward) of a camera. Matches cameras.json / yaw_pitch_to_dir_up:
    +yaw turns right (CW from above), +pitch looks up. Ego frame +X right, +Y forward, +Z up."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    up = np.array([-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch)])
    right = np.cross(fwd, up)
    return right, -up, fwd


def _find_depth_file(clip_root: Path, depth_entry: Any, camera: str) -> Path | None:
    if not isinstance(depth_entry, dict) or not depth_entry.get("file"):
        return None
    rel = depth_entry["file"]
    inside = _resolve_clip_file(clip_root, rel, f"{camera}_depth")
    if inside.is_file():
        return inside
    parts = Path(rel).parts
    if len(parts) >= 2 and parts[0] == "raw":
        for sub in _DEPTH_FALLBACK_DIRS:
            base = clip_root.parent / sub
            cand = _resolve_clip_file(base.resolve(), str(Path(*parts[1:])), f"{camera}_depth")
            if cand.is_file():
                return cand
    return None


def composite_beamng_clip_frame(
    clip_dir: str | Path,
    *,
    frame_idx: int = 0,
    camera: str = "main",
    config: CeilingFadeConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite sky dome + overhead ceiling fade on one real BeamNG clip frame.

    Uses the frame's real RGB, the camera's real GT depth (``<camera>_depth``, uint16
    ``planar_z_cm``) and the camera mount/intrinsics from ``state.jsonl``. Every depth pixel
    is unprojected to an ego-frame 3D point (+X right, +Y forward, +Z up); ``compute_ceiling_alpha``
    gives its overhead-fade alpha, which becomes that pixel's ``ceiling_alpha_map`` value.
    No-return (sky) pixels get foreground alpha 0 so the sky dome shows through. Nothing is
    synthetic: stats are computed from this frame's own pixels/points.

    ``config=None`` means enabled (this is an explicit offline verification entry point).
    With ``enabled=False`` the RGB frame is returned unchanged and all fade stats are neutral
    (``faded_point_count == 0``, ``min_point_alpha == 1.0``).

    Depth lookup: ``<clip>/<depth file>``; if missing and the path starts with ``raw/``,
    ``<clip>/../gt_eval_only/<rest>``. All manifest paths must resolve inside their root.
    """
    cfg = config if config is not None else CeilingFadeConfig(enabled=True)
    if not isinstance(cfg, CeilingFadeConfig):
        raise RvCeilingFadeError(f"config must be CeilingFadeConfig or None, got {type(cfg).__name__}")
    cfg.validate()
    root = Path(clip_dir)
    try:
        clip_root = root.resolve()
    except (OSError, RuntimeError) as exc:
        raise RvCeilingFadeError(f"cannot resolve clip dir {root}: {exc}") from exc
    if not clip_root.is_dir():
        raise RvCeilingFadeError(f"clip dir not found: {root}")
    state_path = _resolve_clip_file(clip_root, "state.jsonl", "state")
    if not state_path.is_file():
        raise RvCeilingFadeError(f"missing state.jsonl in {root}")

    try:
        text = state_path.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RvCeilingFadeError(f"cannot parse {state_path}: {exc}") from exc
    if isinstance(frame_idx, bool) or not isinstance(frame_idx, (int, np.integer)):
        raise RvCeilingFadeError(f"frame_idx must be an int, got {frame_idx!r}")
    if not rows or not (0 <= int(frame_idx) < len(rows)):
        raise RvCeilingFadeError(f"frame_idx {frame_idx} out of range for {len(rows)} rows")
    row = rows[int(frame_idx)]
    if not isinstance(row, dict):
        raise RvCeilingFadeError(f"state.jsonl row {frame_idx} must be an object")
    cams = row.get("cams")
    cam_entry = cams.get(camera) if isinstance(cams, dict) else None
    if not isinstance(cam_entry, dict) or not cam_entry.get("file"):
        raise RvCeilingFadeError(f"camera {camera!r} missing in frame {frame_idx}")
    rgb_path = _resolve_clip_file(clip_root, cam_entry["file"], f"camera {camera!r}")
    if not rgb_path.is_file():
        raise RvCeilingFadeError(f"missing RGB frame {rgb_path}")
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3:
        raise RvCeilingFadeError(f"failed to read {rgb_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    depth_entry = cams.get(f"{camera}_depth")
    depth_path = _find_depth_file(clip_root, depth_entry, camera)
    if depth_path is None:
        # No depth => no 3D geometry => nothing can be classified as overhead or sky.
        # Report neutral stats derived from this frame's own RGB (never synthetic points).
        out_rgb = rgb if not cfg.enabled else rgb.copy()
        stats = {
            "frame_index": int(frame_idx),
            "camera": str(camera),
            "enabled": bool(cfg.enabled),
            "depth_file": None,
            "geometry_pixel_count": 0,
            "sky_pixel_count": 0,
            "min_point_alpha": 1.0,
            "max_point_alpha": 1.0,
            "faded_point_count": 0,
            "zero_alpha_count": 0,
            "faded_pixel_count": 0,
            "sky_mean_luma": 0.0,
            "output_mean_luma": float(out_rgb.mean()),
        }
        return out_rgb, stats
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None or depth_raw.ndim != 2 or depth_raw.dtype != np.uint16:
        raise RvCeilingFadeError(f"depth {depth_path} must be a uint16 single-channel image")
    if depth_raw.shape != (h, w):
        raise RvCeilingFadeError(f"depth shape {depth_raw.shape} != RGB shape {(h, w)}")

    # Camera model: prefer the per-frame state entry, fall back to the depth entry.
    src = cam_entry if "K" in cam_entry else depth_entry
    fx, fy, cx, cy = _finite_floats("camera K", src.get("K"), 4)
    if fx <= 0.0 or fy <= 0.0:
        raise RvCeilingFadeError(f"camera K focal lengths must be > 0, got {src.get('K')!r}")
    pos = np.array(_finite_floats("camera pos_m", src.get("pos_m"), 3))
    yaw_deg = _finite_floats("camera yaw_deg", [src.get("yaw_deg", 0.0)], 1)[0]
    pitch_deg = _finite_floats("camera pitch_deg", [src.get("pitch_deg", 0.0)], 1)[0]
    far_m = _finite_floats("camera far_m", [src.get("far_m", 300.0)], 1)[0]
    if far_m <= 0.0:
        raise RvCeilingFadeError(f"camera far_m must be > 0, got {far_m!r}")

    # Unproject planar depth (cm along the optical axis) to ego-frame points.
    z_cam = depth_raw.astype(np.float64) / 100.0
    vv, uu = np.mgrid[0:h, 0:w]
    x_cam = (uu.astype(np.float64) - cx) * z_cam / fx
    y_cam = (vv.astype(np.float64) - cy) * z_cam / fy
    right, down, fwd = _camera_basis(yaw_deg, pitch_deg)
    ego = (
        pos[None, None, :]
        + x_cam[..., None] * right[None, None, :]
        + y_cam[..., None] * down[None, None, :]
        + z_cam[..., None] * fwd[None, None, :]
    )
    sky_mask = (depth_raw == 0) | (z_cam >= _SKY_DEPTH_FRAC * far_m)
    geom_mask = ~sky_mask

    pts = ego[geom_mask].reshape(-1, 3)
    pt_alphas = compute_ceiling_alpha_if_enabled(pts, cfg)

    fg_alpha = np.ones((h, w), dtype=np.float32)
    fg_alpha[sky_mask] = 0.0
    ceil_map = np.ones((h, w), dtype=np.float32)
    ceil_map[geom_mask] = pt_alphas

    out_rgb = composite_sky_and_ceiling_if_enabled(rgb, fg_alpha, config=cfg, ceiling_alpha_map=ceil_map)
    if not cfg.enabled:
        out_rgb = rgb

    faded = pt_alphas < 0.999
    if not cfg.enabled:
        faded = np.zeros_like(faded)
    stats = {
        "frame_index": int(frame_idx),
        "camera": str(camera),
        "enabled": bool(cfg.enabled),
        "depth_file": str(depth_path),
        "geometry_pixel_count": int(geom_mask.sum()),
        "sky_pixel_count": int(sky_mask.sum()),
        "min_point_alpha": float(pt_alphas.min()) if pt_alphas.size else 1.0,
        "max_point_alpha": float(pt_alphas.max()) if pt_alphas.size else 1.0,
        "faded_point_count": int(np.count_nonzero(faded)),
        "zero_alpha_count": int(np.count_nonzero(pt_alphas <= 0.0)),
        "faded_pixel_count": int(np.count_nonzero(faded)),
        "sky_mean_luma": float(out_rgb[sky_mask].mean()) if bool(sky_mask.any()) else 0.0,
        "output_mean_luma": float(out_rgb.mean()),
    }
    if not cfg.enabled:
        stats["min_point_alpha"] = 1.0
        stats["max_point_alpha"] = 1.0
    return out_rgb, stats
